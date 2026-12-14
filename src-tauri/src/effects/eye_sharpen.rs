// Eye sharpening, for the portrait tools: brightness-only sharpening inside the eye map the face
// landmarks give, and nowhere else. See shaders/eye_sharpen.wgsl for why it is a plain sharpening and
// not a face restorer.
//
// The size of the detail it brings out follows the face, not the pixels: an eye is a fixed share of a
// face, so a small face in a big picture and a large one are looked at the same way, and the result
// does not change with the zoom.

use std::sync::Arc;

use image::GrayImage;

use crate::render::adjustment_utils::is_effect_enabled;
use crate::render::geometry::GeometryParams;
use crate::render::gpu::compute::{Bind, ComputeEncoder, Grid, Group, Out, RGB_MODE, Slot};

/// The blur the detail is taken against, as a share of the face's width, at the middle of the radius
/// slider.
const DETAIL_SHARE: f32 = 0.0020;
/// What the slider's 100 comes to: the amount of the detail added back.
const MAX_AMOUNT: f32 = 2.5;
/// Detail below this (on the square-root brightness scale) is grain, and is left alone.
const GRAIN_GUARD: f32 = 0.006;

#[repr(C)]
#[derive(Debug, Default, Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    grid: Grid,
    amount: f32,
    guard: f32,
    map_size: [u32; 2],
}

pub struct EyeSharpen {
    eyes: Arc<GrayImage>,
    map_key: u64,
    /// the face's width as a share of the picture's width
    face_fraction: f32,
    amount: f32,
    /// the radius slider as a factor on the usual size of the detail
    size_factor: f32,
}

pub fn prepare(
    adjustments: &serde_json::Value,
    geometry: Option<&GeometryParams>,
    (w, h): (u32, u32),
) -> Option<EyeSharpen> {
    if !is_effect_enabled(adjustments, "skin", "skinEnabled") || w < 8 || h < 8 {
        return None;
    }
    let slider = |key: &str, default: f64| adjustments[key].as_f64().unwrap_or(default);
    let amount = (slider("skinEyeSharpen", 0.0) as f32 / 100.0).clamp(0.0, 1.0) * MAX_AMOUNT;
    if amount <= 0.0 {
        return None;
    }
    // an edit made before the eye map existed has none: nothing to sharpen until it is found again
    let eye_data = adjustments["skinEyeMap"]
        .as_str()
        .filter(|map| !map.is_empty())?;
    let eyes = crate::effects::maps::resolve_luma_map(eye_data, adjustments, geometry)?;
    if eyes.width() < 2 || eyes.height() < 2 {
        return None;
    }
    let face_fraction = adjustments["skinFaceMap"]
        .as_str()
        .filter(|map| !map.is_empty())
        .and_then(|data| crate::effects::maps::resolve_luma_map(data, adjustments, geometry))
        .map_or(0.2, |map| crate::effects::skin::face_fraction(&map));
    // the radius slider runs from half to twice the usual size, 50 being the usual
    let size_factor =
        2.0f32.powf((slider("skinEyeRadius", 50.0).clamp(0.0, 100.0) as f32 - 50.0) / 50.0);
    Some(EyeSharpen {
        map_key: crate::effects::maps::effect_map_key(eye_data, adjustments),
        eyes,
        face_fraction,
        amount,
        size_factor,
    })
}

/// The radius of the box blur (two passes of it) whose spread is a Gaussian's `sigma`: two passes of a
/// box of radius r have the variance 2r(r+1)/3.
fn box_radius(sigma: f32) -> u32 {
    (((1.0 + 6.0 * sigma * sigma).sqrt() - 1.0) / 2.0)
        .round()
        .max(1.0) as u32
}

pub fn encode(enc: &mut ComputeEncoder, job: &EyeSharpen, src: &Slot, dst: &Slot) {
    let size = src.size;
    let face_px = (job.face_fraction * size.0 as f32).max(24.0);
    let sigma = DETAIL_SHARE * face_px * job.size_factor;
    let copy = enc.area_down(src, size, RGB_MODE);
    let blurred = enc.blur(copy, box_radius(sigma), 2, 0);

    let (mw, mh) = job.eyes.dimensions();
    let eyes = enc.cached_map(
        "Eye Map",
        job.map_key,
        (mw, mh),
        wgpu::TextureFormat::R32Float,
        || job.eyes.pixels().map(|p| p[0] as f32 / 255.0).collect(),
    );
    let params = Params {
        grid: Grid::new(size),
        amount: job.amount,
        guard: GRAIN_GUARD,
        map_size: [mw, mh],
    };
    enc.run(
        Group::Eye,
        "es_apply",
        &params,
        size,
        &[&src.view, &blurred.view, &eyes.view],
        Out::F16(&dst.view),
        Bind::default(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn the_box_radius_follows_the_spread() {
        // never less than one pixel, and growing with the spread
        assert_eq!(box_radius(0.3), 1);
        assert_eq!(box_radius(2.0), 2);
        assert!(box_radius(6.0) > box_radius(3.0));
    }

    #[test]
    fn nothing_is_done_until_the_slider_is_up_and_the_eyes_are_found() {
        let eyes = format!("data:image/png;base64,{}", {
            use base64::Engine as _;
            let mut png = std::io::Cursor::new(Vec::new());
            image::GrayImage::from_pixel(16, 16, image::Luma([255]))
                .write_to(&mut png, image::ImageFormat::Png)
                .unwrap();
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        });
        let on = |extra: serde_json::Value| {
            let mut v = json!({ "skinEnabled": true, "skinEyeMap": eyes });
            for (k, val) in extra.as_object().unwrap() {
                v[k] = val.clone();
            }
            prepare(&v, None, (64, 64))
        };
        assert!(on(json!({})).is_none(), "slider at 0");
        assert!(on(json!({ "skinEyeSharpen": 40 })).is_some());
        assert!(on(json!({ "skinEyeSharpen": 40, "skinEnabled": false })).is_none());
        let mut no_map = json!({ "skinEnabled": true, "skinEyeSharpen": 40 });
        assert!(prepare(&no_map, None, (64, 64)).is_none(), "no eye map yet");
        no_map["skinEyeMap"] = json!("");
        assert!(prepare(&no_map, None, (64, 64)).is_none());
    }

    // ---- the shader, run on a real device ----

    use std::sync::{Arc, Mutex, OnceLock};

    use half::f16;
    use image::{DynamicImage, Rgb32FImage};

    use crate::render::gpu::compute::{self, Slot};
    use crate::render::gpu::context::GpuContext;
    use crate::render::source::{RenderSource, SourceTransform};

    const N: u32 = 256;

    fn gpu() -> GpuContext {
        let instance =
            wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle_from_env());
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))
            .expect("no wgpu adapter (install a Vulkan driver, e.g. mesa lavapipe)");
        let limits = adapter.limits();
        let backend = adapter.get_info().backend;
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits.clone(),
            ..Default::default()
        }))
        .expect("device");
        GpuContext {
            instance,
            adapter,
            backend,
            device: Arc::new(device),
            queue: Arc::new(queue),
            limits,
            display: Arc::new(Mutex::new(None)),
            viewer_display: Arc::new(Mutex::new(None)),
            pipelines: Arc::new(OnceLock::new()),
            compute: Arc::new(OnceLock::new()),
        }
    }

    fn read(context: &GpuContext, slot: &Slot) -> Vec<[f32; 3]> {
        let (w, h) = slot.size;
        let row = (w * 8).next_multiple_of(256);
        let buffer = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = context.device.create_command_encoder(&Default::default());
        enc.copy_texture_to_buffer(
            slot.texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: Some(h),
                },
            },
            wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
        );
        context.queue.submit(Some(enc.finish()));
        let slice = buffer.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        context
            .device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let data = slice.get_mapped_range();
        let mut out = Vec::with_capacity((w * h) as usize);
        for y in 0..h {
            let line = &data[(y * row) as usize..(y * row + w * 8) as usize];
            for px in line.as_chunks::<8>().0.iter() {
                let c = |i: usize| f16::from_le_bytes([px[i * 2], px[i * 2 + 1]]).to_f32();
                out.push([c(0), c(1), c(2)]);
            }
        }
        out
    }

    // an eye in miniature: skin, a soft dark iris and a few thin dark lashes, all of it a little soft
    fn picture() -> Rgb32FImage {
        Rgb32FImage::from_fn(N, N, |x, y| {
            let (fx, fy) = (x as f32, y as f32);
            let d = ((fx - 128.0).powi(2) + (fy - 128.0).powi(2)).sqrt();
            let iris = 1.0 / (1.0 + ((d - 22.0) / 2.5).exp());
            let mut dark = 0.55 * iris;
            for k in 0..6 {
                let line_x = 70.0 + k as f32 * 24.0;
                let across = ((fx - line_x) / 1.6).abs();
                if (80.0..100.0).contains(&fy) {
                    dark += 0.25 * (-across * across).exp();
                }
            }
            let v = 0.55 - dark;
            image::Rgb([v * 1.1, v * 0.85, v * 0.7])
        })
    }

    fn eye_map() -> String {
        // the eye and its lashes, soft at the edge; the skin round it is outside
        let map = image::GrayImage::from_fn(N, N, |x, y| {
            let (dx, dy) = ((x as f32 - 128.0) / 100.0, (y as f32 - 100.0) / 50.0);
            let d = (dx * dx + dy * dy).sqrt();
            image::Luma([((1.0 - ((d - 0.8) / 0.2).clamp(0.0, 1.0)) * 255.0) as u8])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        map.write_to(&mut png, image::ImageFormat::Png).unwrap();
        use base64::Engine as _;
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(png.into_inner())
        )
    }

    fn render(
        context: &GpuContext,
        img: &Rgb32FImage,
        adjustments: serde_json::Value,
    ) -> Vec<[f32; 3]> {
        let dynamic = DynamicImage::ImageRgb32F(img.clone());
        let slot = compute::upload_image(context, &dynamic);
        let source = RenderSource::new(
            &dynamic,
            1,
            &adjustments,
            SourceTransform {
                effects: true,
                ..Default::default()
            },
        );
        let out = source.render(context, &slot).expect("render");
        read(context, &out)
    }

    fn contrast(px: &[[f32; 3]], inside: impl Fn(u32, u32) -> bool) -> f32 {
        let l = |p: [f32; 3]| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2];
        let (mut sum, mut n) = (0.0, 0.0);
        for y in 1..N - 1 {
            for x in 1..N - 1 {
                if !inside(x, y) {
                    continue;
                }
                let at = |x: u32, y: u32| l(px[(y * N + x) as usize]);
                sum += (at(x - 1, y) + at(x + 1, y) + at(x, y - 1) + at(x, y + 1) - 4.0 * at(x, y))
                    .abs();
                n += 1.0;
            }
        }
        sum / n
    }

    #[test]
    fn sharpens_the_eye_and_nothing_else_and_leaves_colour_alone() {
        let context = gpu();
        let img = picture();
        let input: Vec<[f32; 3]> = img.pixels().map(|p| p.0).collect();
        let adjustments = json!({
            "skinEnabled": true,
            "skinEyeMap": eye_map(),
            "skinEyeSharpen": 50,
        });
        let out = render(&context, &img, adjustments);

        // far from the eye: the picture as it was (to the half-float's rounding)
        let far = |x: u32, y: u32| {
            ((x as f32 - 128.0) / 100.0).powi(2) + ((y as f32 - 100.0) / 50.0).powi(2) > 1.6
        };
        let mut worst = 0.0f32;
        for y in 0..N {
            for x in 0..N {
                if far(x, y) {
                    let i = (y * N + x) as usize;
                    for c in 0..3 {
                        worst = worst.max((out[i][c] - input[i][c]).abs());
                    }
                }
            }
        }
        assert!(
            worst < 2e-3,
            "the picture changed away from the eye by {worst}"
        );

        // in the eye: finer contrast, clearly
        let inside = |x: u32, y: u32| {
            !far(x, y)
                && ((x as f32 - 128.0) / 100.0).powi(2) + ((y as f32 - 100.0) / 50.0).powi(2) < 0.5
        };
        let (before, after) = (contrast(&input, inside), contrast(&out, inside));
        eprintln!("eye contrast {before:.5} -> {after:.5}");
        assert!(after > before * 1.15, "not sharper: {before} -> {after}");

        // colour: the same change in all three channels, so the differences between them stay
        let mut drift = 0.0f32;
        for y in 0..N {
            for x in 0..N {
                if inside(x, y) {
                    let i = (y * N + x) as usize;
                    let (a, b) = (input[i], out[i]);
                    // pixels pushed to black by the change lose their differences; skip those
                    if b.iter().all(|&v| v > 0.01) {
                        drift = drift.max(((a[0] - a[1]) - (b[0] - b[1])).abs());
                        drift = drift.max(((a[1] - a[2]) - (b[1] - b[2])).abs());
                    }
                }
            }
        }
        assert!(drift < 3e-3, "colour moved by {drift}");
    }
}
