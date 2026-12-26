use crate::ai::models::{DENOISE_OUTPUT, INVALID_OUTPUT, ModelSession};
use anyhow::{Result, ensure};
use image::{DynamicImage, Rgb32FImage};
use ndarray::Array4;
use ort::session::{OutputSelector, RunOptions};
use ort::value::Tensor;
use rayon::prelude::*;
use std::sync::Mutex;

#[derive(Clone, Copy)]
struct TileParams {
    cs: usize,
    margin: usize,
    overlap: usize,
    output: &'static str,
}

const DENOISE_TILE: TileParams = TileParams {
    cs: 504,
    margin: 40,
    overlap: 56,
    output: DENOISE_OUTPUT,
};

pub const UPSCALE_TILE_SIZE: usize = 544;

const UPSCALE_TILE: TileParams = TileParams {
    cs: UPSCALE_TILE_SIZE,
    margin: 16,
    overlap: 16,
    output: "output",
};

const SHAKE_REDUCTION_TILE: TileParams = TileParams {
    cs: 384,
    margin: 16,
    overlap: 32,
    output: "output",
};

/// The four-times model takes a square of exactly this size.
pub const UPSCALE4_TILE_SIZE: usize = 256;

const UPSCALE4_TILE: TileParams = TileParams {
    cs: UPSCALE4_TILE_SIZE,
    margin: 16,
    overlap: 16,
    output: "output",
};

#[inline]
fn mirror_coord(c: i32, size: i32) -> i32 {
    if c < 0 {
        (-c).min(size - 1)
    } else if c >= size {
        (2 * size - 1 - c).max(0)
    } else {
        c
    }
}

fn extract_tile_mirror(img: &Rgb32FImage, x0: i32, y0: i32, cs: usize) -> Array4<f32> {
    let (w, h) = (img.width() as i32, img.height() as i32);
    let src = img.as_raw();
    let plane = cs * cs;
    let mut data = vec![0.0f32; 3 * plane];
    let (r, rest) = data.split_at_mut(plane);
    let (g, b) = rest.split_at_mut(plane);
    r.par_chunks_exact_mut(cs)
        .zip(g.par_chunks_exact_mut(cs))
        .zip(b.par_chunks_exact_mut(cs))
        .enumerate()
        .for_each(|(dy, ((r, g), b))| {
            let sy = mirror_coord(y0 + dy as i32, h) as usize;
            let row = &src[sy * w as usize * 3..(sy + 1) * w as usize * 3];
            for dx in 0..cs {
                let sx = mirror_coord(x0 + dx as i32, w) as usize * 3;
                r[dx] = row[sx];
                g[dx] = row[sx + 1];
                b[dx] = row[sx + 2];
            }
        });
    Array4::from_shape_vec((1, 3, cs, cs), data).expect("tile buffer matches its shape")
}

fn tile_origins(len: usize, params: TileParams) -> Vec<i32> {
    let valid = params.cs - 2 * params.margin;
    let step = (valid - params.overlap).max(1);
    let mut origins = Vec::new();
    let mut start = 0;
    loop {
        origins.push(start as i32 - params.margin as i32);
        if start + valid >= len {
            break;
        }
        start += step;
    }
    origins
}

fn tile_blend_weights(params: TileParams) -> Vec<f32> {
    let valid = params.cs - 2 * params.margin;
    let ramp = |d: usize| ((d as f32 + 0.5) / params.overlap.max(1) as f32).min(1.0);
    (0..valid)
        .map(|i| {
            let t = ramp(i).min(ramp(valid - 1 - i));
            t * t * (3.0 - 2.0 * t)
        })
        .collect()
}

/// Runs a network on one tile (1Ã—3Ã—csÃ—cs, floats) and returns its picture of the same or scaled size.
type Infer<'a> = &'a (dyn Fn(Array4<f32>) -> Result<Array4<f32>> + Sync);

/// One tile through a network, whose picture is the output named `output`. A picture with values that are not
/// numbers is an error, so that the network is run again on the CPU.
fn run_network(
    session: &Mutex<ModelSession>,
    tile: Array4<f32>,
    output: &'static str,
) -> Result<Array4<f32>> {
    run_unchecked(session, tile, output, |tile| {
        ensure!(tile.iter().all(|v| v.is_finite()), INVALID_OUTPUT);
        Ok(())
    })
}

fn run_unchecked(
    session: &Mutex<ModelSession>,
    tile: Array4<f32>,
    output: &'static str,
    check: impl Fn(&Array4<f32>) -> Result<()>,
) -> Result<Array4<f32>> {
    let input = Tensor::from_array(tile)?;
    let options = RunOptions::new()?.with_outputs(OutputSelector::no_default().with(output));
    session.lock().unwrap().run(|session| {
        let outputs = session.run_with_options(ort::inputs![&input], &options)?;
        let picture = outputs[0]
            .try_extract_array::<f32>()?
            .as_standard_layout()
            .into_owned()
            .into_dimensionality::<ndarray::Ix4>()
            .map_err(|e| anyhow::anyhow!("Unexpected output shape: {}", e))?;
        check(&picture)?;
        Ok(picture)
    })
}

fn run_tiled(
    img: &Rgb32FImage,
    infer: Infer,
    params: TileParams,
    scale: u32,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage> {
    let s = scale as usize;
    let (width, height) = (img.width() as usize, img.height() as usize);
    let (out_w, out_h) = (width * s, height * s);
    let valid = params.cs - 2 * params.margin;
    let weights = tile_blend_weights(TileParams {
        cs: params.cs * s,
        margin: params.margin * s,
        overlap: params.overlap * s,
        ..params
    });
    let xs = tile_origins(width, params);
    let ys = tile_origins(height, params);
    let total = xs.len() * ys.len();

    let mut accumulator = vec![0.0f32; out_w * out_h * 3];
    let mut weight_sum = vec![0.0f32; out_w * out_h];
    let origins: Vec<(i32, i32)> = ys
        .iter()
        .flat_map(|&y| xs.iter().map(move |&x| (y, x)))
        .collect();

    std::thread::scope(|scope| -> Result<()> {
        let (sender, receiver) = std::sync::mpsc::sync_channel::<Result<Array4<f32>>>(1);
        let origins_ref = &origins;
        scope.spawn(move || {
            for (i, &(y0, x0)) in origins_ref.iter().enumerate() {
                let tile = if on_progress(i as f32 / total as f32) {
                    infer(extract_tile_mirror(img, x0, y0, params.cs))
                } else {
                    Err(anyhow::anyhow!("Generation was cancelled"))
                };
                let failed = tile.is_err();
                if sender.send(tile).is_err() || failed {
                    break;
                }
            }
        });

        for (&(y0, x0), tile) in origins.iter().zip(receiver) {
            let tile = tile?;
            let (tile_h, tile_w) = (tile.dim().2, tile.dim().3);
            if tile_h < params.cs * s || tile_w < params.cs * s {
                return Err(anyhow::anyhow!(
                    "Unexpected output tile size {:?} for a {} px input",
                    tile.dim(),
                    params.cs
                ));
            }
            let data = tile
                .as_slice()
                .ok_or_else(|| anyhow::anyhow!("Output tile is not contiguous"))?;
            let plane = tile_h * tile_w;

            let (ox, oy, om) = (x0 * scale as i32, y0 * scale as i32, params.margin * s);
            let top = oy + om as i32;
            let first = top.max(0) as usize;
            let last = (top + (valid * s) as i32).clamp(0, out_h as i32) as usize;
            if first >= last {
                continue;
            }
            accumulator[first * out_w * 3..last * out_w * 3]
                .par_chunks_exact_mut(out_w * 3)
                .zip(weight_sum[first * out_w..last * out_w].par_chunks_exact_mut(out_w))
                .enumerate()
                .for_each(|(row, (acc, wsum))| {
                    let ty = (first + row) as i32 - top;
                    let ty = ty as usize;
                    let line = (om + ty) * tile_w + om;
                    for tx in 0..valid * s {
                        let gx = ox + (om + tx) as i32;
                        if gx < 0 || gx >= out_w as i32 {
                            continue;
                        }
                        let w = weights[ty] * weights[tx];
                        let gx = gx as usize;
                        for c in 0..3 {
                            let v = data[c * plane + line + tx].clamp(0.0, 1.0);
                            acc[gx * 3 + c] += v * w;
                        }
                        wsum[gx] += w;
                    }
                });
        }
        Ok(())
    })?;

    accumulator
        .par_chunks_exact_mut(3)
        .zip(weight_sum.par_iter())
        .for_each(|(px, &w)| {
            let inv = if w > 0.0 { 1.0 / w } else { 0.0 };
            for v in px {
                *v = (*v * inv).clamp(0.0, 1.0);
            }
        });
    Rgb32FImage::from_raw(out_w as u32, out_h as u32, accumulator)
        .ok_or_else(|| anyhow::anyhow!("Tiled output does not match its dimensions"))
}

pub fn run_ai_denoise(
    rgb_img: &Rgb32FImage,
    session: &Mutex<ModelSession>,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<DynamicImage> {
    let infer = |tile| run_network(session, tile, DENOISE_TILE.output);
    let out = run_tiled(rgb_img, &infer, DENOISE_TILE, 1, on_progress)?;
    Ok(DynamicImage::ImageRgb32F(out))
}

pub fn run_ai_upscale(
    rgb_img: &Rgb32FImage,
    session: &Mutex<ModelSession>,
    scale: u32,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage> {
    let params = if scale == 4 {
        UPSCALE4_TILE
    } else {
        UPSCALE_TILE
    };
    let infer = |tile| run_network(session, tile, params.output);
    run_tiled(rgb_img, &infer, params, scale, on_progress)
}

const DEBLUR_TILE: TileParams = TileParams {
    cs: 384,
    margin: 32,
    overlap: 32,
    output: "output",
};

/// How far outside the range of the picture around it a deblurred pixel may be, and how many of a tile may
/// be farther. A sharpened edge overshoots a little; a network that has gone wrong does it on whole areas.
const DEBLUR_OVERSHOOT: f32 = 0.35;
const DEBLUR_BROKEN_PIXELS: usize = 64;

/// The tile a deblurring network made, or the picture itself where the network went wrong: now and then
/// one answers with noise many times brighter than any picture can be.
fn kept_if_sound(source: Array4<f32>, output: Array4<f32>) -> Array4<f32> {
    if source.dim() != output.dim() {
        return output;
    }
    let (_, _, h, w) = source.dim();
    let interleaved = |tile: &Array4<f32>| -> Vec<f32> {
        (0..w * h * 3)
            .map(|i| tile[[0, i % 3, i / 3 / w, i / 3 % w]])
            .collect()
    };
    let broken = crate::ai::shake_reduction::broken_pixels(
        &interleaved(&source),
        &interleaved(&output),
        w,
        h,
        DEBLUR_OVERSHOOT,
    );
    let count = broken.iter().filter(|b| **b > 0.0).count();
    if count > DEBLUR_BROKEN_PIXELS {
        log::warn!("Deblur: the network went wrong on a tile ({count} pixels), left as it was");
        return source;
    }
    output
}

pub fn run_ai_deblur(
    rgb_img: &Rgb32FImage,
    session: &Mutex<ModelSession>,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage> {
    let infer = |tile: Array4<f32>| {
        // a tile the network broke is replaced by the picture, so it is not an error here
        let output = run_unchecked(session, tile.clone(), DEBLUR_TILE.output, |_| Ok(()))?;
        Ok(kept_if_sound(tile, output))
    };
    run_tiled(rgb_img, &infer, DEBLUR_TILE, 1, on_progress)
}

pub const RAWFORGE_TILE_SIZE: usize = 256;

const RAWFORGE_TILE: TileParams = TileParams {
    cs: RAWFORGE_TILE_SIZE,
    margin: 8,
    overlap: 48,
    output: "output",
};

/// RawForge's networks were trained on linear Rec. 2020 pictures, which is the develop pipeline's own working
/// space: the picture goes in as it is, kept inside 0..1 as the network learned it.
/// The ISO is passed to the network as ISO / 6400, in half precision, as RawForge does.
pub fn run_rawforge_denoise(
    rgb_img: &Rgb32FImage,
    session: &Mutex<ModelSession>,
    iso: u32,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<DynamicImage> {
    use half::f16;

    let cond = ndarray::Array2::from_elem((1, 1), f16::from_f32(iso as f32 / 6400.0));
    let infer = |mut tile: Array4<f32>| -> Result<Array4<f32>> {
        tile.mapv_inplace(|v| v.clamp(0.0, 1.0));
        let input = Tensor::from_array(tile.mapv(f16::from_f32))?;
        let cond = Tensor::from_array(cond.clone())?;
        session.lock().unwrap().run(|session| {
            let outputs = session.run(ort::inputs!["input" => &input, "cond" => &cond])?;
            let out = outputs[0].try_extract_array::<f16>()?.mapv(|v| v.to_f32());
            ensure!(out.iter().all(|v| v.is_finite()), INVALID_OUTPUT);
            out.as_standard_layout()
                .into_owned()
                .into_dimensionality::<ndarray::Ix4>()
                .map_err(|e| anyhow::anyhow!("Unexpected output shape: {}", e))
        })
    };
    let out = run_tiled(rgb_img, &infer, RAWFORGE_TILE, 1, on_progress)?;
    Ok(DynamicImage::ImageRgb32F(out))
}

pub fn run_ai_shake_reduction(
    rgb_img: &Rgb32FImage,
    session: &Mutex<ModelSession>,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage> {
    let infer = |tile| run_network(session, tile, SHAKE_REDUCTION_TILE.output);
    run_tiled(rgb_img, &infer, SHAKE_REDUCTION_TILE, 1, on_progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn srgb_to_linear(v: f32) -> f32 {
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    }

    fn linear_to_srgb(v: f32) -> f32 {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.003_130_8 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    }

    /// Runs RawForge on a PNG (RRAW_PHOTO, sRGB) with the model RRAW_MODEL at the ISO RRAW_ISO and writes
    /// the result to RRAW_OUT. Needs the ONNX runtime library (ORT_DYLIB_PATH).
    #[test]
    #[ignore]
    fn rawforge_on_a_picture() {
        let photo = std::env::var("RRAW_PHOTO").expect("RRAW_PHOTO");
        let out = std::env::var("RRAW_OUT").expect("RRAW_OUT");
        let model = std::env::var("RRAW_MODEL").expect("RRAW_MODEL");
        let iso: u32 = std::env::var("RRAW_ISO")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(6400);

        let mut img = image::open(&photo).expect("open picture").to_rgb32f();
        img.iter_mut().for_each(|v| *v = srgb_to_linear(*v));

        let session = Mutex::new(
            crate::ai::models::prepared_session(std::path::Path::new(&model), false)
                .expect("load model"),
        );
        let start = std::time::Instant::now();
        let result = run_rawforge_denoise(&img, &session, iso, &|_| true)
            .expect("denoise")
            .into_rgb32f();
        println!("rawforge took {:.1}s", start.elapsed().as_secs_f32());

        let bytes: Vec<u8> = result
            .iter()
            .map(|v| (linear_to_srgb(*v) * 255.0 + 0.5) as u8)
            .collect();
        image::RgbImage::from_raw(result.width(), result.height(), bytes)
            .unwrap()
            .save(&out)
            .unwrap();
    }

    #[test]
    fn deblur_tiles_give_the_picture_back_whole() {
        let img = Rgb32FImage::from_fn(700, 450, |x, y| {
            let v = 0.5 + 0.4 * ((x as f32 * 0.05).sin() * (y as f32 * 0.07).cos());
            image::Rgb([v, 1.0 - v, v * 0.5])
        });
        let same = |tile: Array4<f32>| -> Result<Array4<f32>> { Ok(tile) };
        let out = run_tiled(&img, &same, DEBLUR_TILE, 1, &|_| true).unwrap();
        let worst = out
            .as_raw()
            .iter()
            .zip(img.as_raw())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-4, "the tiles changed the picture by {worst}");
    }

    // A deblurred tile is kept, one the network filled with noise is left as it was.
    #[test]
    fn a_tile_the_network_broke_is_left_as_it_was() {
        let source = Array4::from_shape_fn((1, 3, 64, 64), |(_, c, y, x)| {
            0.1 + 0.02 * c as f32 + 0.001 * (x + y) as f32
        });
        let sharpened = source.mapv(|v| v * 1.2);
        assert_eq!(kept_if_sound(source.clone(), sharpened.clone()), sharpened);
        let mut broken = sharpened;
        for y in 0..20 {
            for x in 0..20 {
                broken[[0, 1, y, x]] = if (x + y) % 2 == 0 { 50.0 } else { -50.0 };
            }
        }
        assert_eq!(kept_if_sound(source.clone(), broken), source);
    }
}
