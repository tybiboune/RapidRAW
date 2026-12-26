use crate::ai::base_cache::{BaseCache, CachedBase, entry_key, source_string};
use crate::ai::guided_filter::box_mean;
use crate::app::state::{AppState, LoadedImage};
use crate::decode::formats::is_raw_file;
use crate::render::adjustment_utils::is_effect_enabled;
use crate::render::color_space::working_luma;
use crate::render::image_processing::{apply_linear_to_srgb, apply_srgb_to_linear};
use image::{DynamicImage, GenericImageView, Rgb32FImage, imageops};
use rayon::prelude::*;
use std::borrow::Cow;
use std::path::Path;
use std::sync::{Arc, Mutex};
use tauri::Manager;

pub const SHARPEN_RADIUS: f32 = 1.0;

const MODEL_TAG: &str = "fftformer-v13";
const GAMMA: f32 = 2.2;
const COLOUR_RADIUS: usize = 2;
const CONTRAST_RADIUS: usize = 8;
const HIGHLIGHT: f32 = 0.89;
const HIGHLIGHT_REACH: usize = 3;
const HIGHLIGHT_FEATHER: usize = 2;
const GUARD_RADIUS: usize = 3;
const GUARD_SLACK: f32 = 0.15;
const GUARD_REACH: usize = 8;
const GUARD_FEATHER: usize = 2;
const GUARD_MATCH: usize = 32;
const CATMULL_ROM: [f32; 4] = [-0.0703125, 0.8671875, 0.2265625, -0.0234375];
const WHITE: f32 = 0.4;
const WHITE_SHARE: f32 = 0.999;
const MIN_GAIN: f32 = 0.25;
const MAX_GAIN: f32 = 64.0;
const SAMPLE_STEP: usize = 7;

static CACHE: BaseCache = BaseCache::new(
    "ai_shake_reduction",
    "rrsr",
    b"RRSR0001",
    b"RRSR0000",
    "ai-shake-reduction",
    "Shake reduction",
);

type Session = Mutex<crate::ai::models::ModelSession>;

pub fn initialize_cache_dir(cache_dir: &Path) {
    CACHE.initialize_dir(cache_dir);
}

pub fn set_disk_cache_limit_gb(limit_gb: u32) {
    CACHE.set_disk_limit_gb(limit_gb);
}

pub fn cache_epoch() -> u64 {
    CACHE.epoch()
}

pub fn is_enabled(adjustments: &serde_json::Value) -> bool {
    is_effect_enabled(adjustments, "shakeReduction", "shakeReductionEnabled")
}

pub fn tag(input: &str, steady: bool) -> Cow<'_, str> {
    if steady {
        Cow::Owned(format!("{input}+{MODEL_TAG}"))
    } else {
        Cow::Borrowed(input)
    }
}

fn key(path: &str) -> String {
    entry_key(&source_string(path), MODEL_TAG)
}

fn full_strength(path: &str) -> Option<Arc<CachedBase>> {
    CACHE.load(&key(path), &source_string(path))
}

pub fn apply_shake_reduction<'a>(
    base: &'a DynamicImage,
    path: &str,
    adjustments: &serde_json::Value,
) -> Cow<'a, DynamicImage> {
    if !is_enabled(adjustments) {
        return Cow::Borrowed(base);
    }
    let Some(entry) = full_strength(path) else {
        return Cow::Borrowed(base);
    };
    let (w, h) = base.dimensions();
    let steadied = DynamicImage::ImageRgb32F(entry.to_rgb32f());
    if steadied.dimensions() == (w, h) {
        return Cow::Owned(steadied);
    }
    Cow::Owned(crate::export::geometry::resize_unclamped(
        steadied,
        |image| image.resize_exact(w, h, imageops::FilterType::Triangle),
    ))
}

pub fn steadied<'a>(
    base: &'a DynamicImage,
    path: &str,
    steady: bool,
) -> Result<Cow<'a, DynamicImage>, String> {
    if !steady {
        return Ok(Cow::Borrowed(base));
    }
    full_strength(path)
        .filter(|entry| (entry.width, entry.height) == base.dimensions())
        .map(|entry| Cow::Owned(DynamicImage::ImageRgb32F(entry.to_rgb32f())))
        .ok_or_else(|| "Shake reduction result is not available".to_string())
}

pub fn is_waiting(path: &str, steady: bool) -> bool {
    steady && (is_generating(path) || !has_cached_entry(path))
}

pub fn wait(path: &str, steady: bool) -> Option<Result<bool, String>> {
    is_waiting(path, steady).then(|| {
        if is_generating(path) {
            Ok(false)
        } else {
            Err("Shake reduction result is not available".to_string())
        }
    })
}

fn exposure_gain(image: &Rgb32FImage) -> f32 {
    let mut peaks: Vec<f32> = image
        .as_raw()
        .par_chunks_exact(3)
        .step_by(SAMPLE_STEP)
        .map(|px| px[0].max(px[1]).max(px[2]))
        .collect();
    if peaks.is_empty() {
        return 1.0;
    }
    let at = ((peaks.len() - 1) as f32 * WHITE_SHARE) as usize;
    let (_, white, _) = peaks.select_nth_unstable_by(at, f32::total_cmp);
    (WHITE / white.max(f32::EPSILON)).clamp(MIN_GAIN, MAX_GAIN)
}

pub(crate) fn halve(image: &Rgb32FImage) -> Rgb32FImage {
    let (w, h) = (image.width() as usize, image.height() as usize);
    let (half_w, half_h) = (w.div_ceil(2), h.div_ceil(2));
    let src = image.as_raw();
    let mut out = vec![0.0f32; half_w * half_h * 3];
    out.par_chunks_exact_mut(half_w * 3)
        .enumerate()
        .for_each(|(y, row)| {
            let rows = [(2 * y).min(h - 1), (2 * y + 1).min(h - 1)];
            for (x, px) in row.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                for sy in rows {
                    for sx in [(2 * x).min(w - 1), (2 * x + 1).min(w - 1)] {
                        let at = (sy * w + sx) * 3;
                        for c in 0..3 {
                            px[c] += src[at + c] * 0.25;
                        }
                    }
                }
            }
        });
    Rgb32FImage::from_raw(half_w as u32, half_h as u32, out)
        .expect("halved buffer matches its shape")
}

fn doubling_taps(o: usize, len: usize) -> [(usize, f32); 4] {
    let i = (o / 2) as isize;
    let (start, flip) = if o.is_multiple_of(2) {
        (i - 2, true)
    } else {
        (i - 1, false)
    };
    std::array::from_fn(|k| {
        let at = (start + k as isize).clamp(0, len as isize - 1) as usize;
        (at, CATMULL_ROM[if flip { 3 - k } else { k }])
    })
}

fn add_doubled(dst: &mut [f32], src: &[f32], w: usize, (half_w, half_h): (usize, usize)) {
    let columns: Vec<_> = (0..w).map(|x| doubling_taps(x, half_w)).collect();
    let mut wide = vec![0.0f32; w * half_h * 3];
    wide.par_chunks_exact_mut(w * 3)
        .zip(src.par_chunks_exact(half_w * 3))
        .for_each(|(out, row)| {
            for (px, taps) in out.as_chunks_mut::<3>().0.iter_mut().zip(&columns) {
                for &(x, k) in taps {
                    for c in 0..3 {
                        px[c] += row[x * 3 + c] * k;
                    }
                }
            }
        });
    dst.par_chunks_exact_mut(w * 3)
        .enumerate()
        .for_each(|(y, out)| {
            for (row, k) in doubling_taps(y, half_h) {
                for (v, &add) in out.iter_mut().zip(&wide[row * w * 3..(row + 1) * w * 3]) {
                    *v += add * k;
                }
            }
        });
}

fn highlight_trust(small: &[f32], gain: f32, w: usize, h: usize) -> Vec<f32> {
    let clipped: Vec<f32> = small
        .par_chunks_exact(3)
        .map(|px| {
            ((px[0].max(px[1]).max(px[2]) * gain - HIGHLIGHT) / (1.0 - HIGHLIGHT)).clamp(0.0, 1.0)
        })
        .collect();
    let window = ((2 * HIGHLIGHT_REACH + 1) * (2 * HIGHLIGHT_REACH + 1)) as f32;
    let near: Vec<f32> = box_mean(&clipped, w, h, HIGHLIGHT_REACH)
        .par_iter()
        .map(|v| (v * window).min(1.0))
        .collect();
    box_mean(&near, w, h, HIGHLIGHT_FEATHER)
        .par_iter()
        .map(|v| 1.0 - v)
        .collect()
}

fn local_extreme(
    plane: &[f32],
    w: usize,
    h: usize,
    radius: usize,
    pick: fn(f32, f32) -> f32,
) -> Vec<f32> {
    let mut rows = vec![0.0f32; plane.len()];
    rows.par_chunks_exact_mut(w)
        .zip(plane.par_chunks_exact(w))
        .for_each(|(out, row)| {
            for (x, v) in out.iter_mut().enumerate() {
                let span = &row[x.saturating_sub(radius)..(x + radius + 1).min(w)];
                *v = span.iter().copied().reduce(pick).unwrap_or(row[x]);
            }
        });
    let mut out = vec![0.0f32; plane.len()];
    out.par_chunks_exact_mut(w)
        .enumerate()
        .for_each(|(y, line)| {
            let (top, bottom) = (y.saturating_sub(radius), (y + radius + 1).min(h));
            line.copy_from_slice(&rows[top * w..(top + 1) * w]);
            for r in top + 1..bottom {
                for (v, &o) in line.iter_mut().zip(&rows[r * w..(r + 1) * w]) {
                    *v = pick(*v, o);
                }
            }
        });
    out
}

/// The network can return garbage 8 px patches around small dark details when
/// its input is out of the ordinary: black or coloured blocks far outside
/// anything the blurred input holds nearby. A real deblur stays close to its
/// neighbourhood's range, so those patches are found that way.
pub(crate) fn broken_pixels(
    source: &[f32],
    steadied: &[f32],
    w: usize,
    h: usize,
    slack: f32,
) -> Vec<f32> {
    let mut broken = vec![0.0f32; w * h];
    for c in 0..3 {
        let plane: Vec<f32> = source.par_chunks_exact(3).map(|px| px[c]).collect();
        let lo = local_extreme(&plane, w, h, GUARD_RADIUS, f32::min);
        let hi = local_extreme(&plane, w, h, GUARD_RADIUS, f32::max);
        broken
            .par_iter_mut()
            .zip(steadied.par_chunks_exact(3))
            .enumerate()
            .for_each(|(i, (b, px))| {
                let v = px[c];
                if !v.is_finite() || v < lo[i] - slack || v > hi[i] + slack {
                    *b = 1.0;
                }
            });
    }
    broken
}

/// Replaces whatever the network still got wrong by the input.
fn guard_broken_patches(source: &[f32], steadied: &mut [f32], w: usize, h: usize) {
    let broken = broken_pixels(source, steadied, w, h, GUARD_SLACK);
    let count = broken.iter().filter(|b| **b > 0.0).count();
    if count > 0 {
        log::warn!("Shake reduction: {count} broken network pixels replaced by the input");
        fall_back_to_source(source, steadied, &broken, w, h);
    }
}

/// Last resort for whatever is still broken: the input, toned like the
/// healthy output around it.
fn fall_back_to_source(source: &[f32], steadied: &mut [f32], broken: &[f32], w: usize, h: usize) {
    let window = ((2 * GUARD_REACH + 1) * (2 * GUARD_REACH + 1)) as f32;
    let near: Vec<f32> = box_mean(broken, w, h, GUARD_REACH)
        .par_iter()
        .map(|v| (v * window).min(1.0))
        .collect();
    let keep_source = box_mean(&near, w, h, GUARD_FEATHER);
    // the network shifts tones a little everywhere: the input put back in a
    // patch gets the same shift as the healthy output around it, so it does
    // not show as a lighter block
    let healthy: Vec<f32> = keep_source
        .par_iter()
        .map(|k| if *k > 0.0 { 0.0 } else { 1.0 })
        .collect();
    let coverage = box_mean(&healthy, w, h, GUARD_MATCH);
    let shift: Vec<Vec<f32>> = (0..3)
        .map(|c| {
            let drift: Vec<f32> = steadied
                .par_chunks_exact(3)
                .zip(source.par_chunks_exact(3))
                .zip(healthy.par_iter())
                .map(|((o, i), &g)| if g > 0.0 { o[c] - i[c] } else { 0.0 })
                .collect();
            box_mean(&drift, w, h, GUARD_MATCH)
                .par_iter()
                .zip(&coverage)
                .map(|(d, n)| if *n > 1e-3 { d / n } else { 0.0 })
                .collect()
        })
        .collect();
    steadied
        .par_chunks_exact_mut(3)
        .zip(source.par_chunks_exact(3))
        .zip(keep_source.par_iter())
        .enumerate()
        .for_each(|(i, ((px, src), &k))| {
            if k > 0.0 {
                for (c, (v, &s)) in px.iter_mut().zip(src).enumerate() {
                    let s = s + shift[c][i];
                    *v = if v.is_finite() {
                        *v + (s - *v) * k.min(1.0)
                    } else {
                        s
                    };
                }
            }
        });
}

fn restore_colour(source: &[f32], steadied: &mut [f32], w: usize, h: usize) {
    let [lr, lg, lb] = working_luma();
    let luma = |px: &[f32]| lr * px[0] + lg * px[1] + lb * px[2];
    let drift: Vec<Vec<f32>> = (0..3)
        .map(|c| {
            let plane: Vec<f32> = source
                .par_chunks_exact(3)
                .zip(steadied.par_chunks_exact(3))
                .map(|(i, o)| (o[c] - luma(o)) - (i[c] - luma(i)))
                .collect();
            box_mean(&box_mean(&plane, w, h, COLOUR_RADIUS), w, h, COLOUR_RADIUS)
        })
        .collect();
    steadied
        .par_chunks_exact_mut(3)
        .enumerate()
        .for_each(|(i, px)| {
            for (v, drift) in px.iter_mut().zip(&drift) {
                *v = (*v - drift[i]).clamp(0.0, 1.0);
            }
        });
}

fn local_contrast(plane: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mean = box_mean(plane, w, h, CONTRAST_RADIUS);
    let detail: Vec<f32> = plane
        .par_iter()
        .zip(&mean)
        .map(|(v, m)| (v - m) * (v - m))
        .collect();
    box_mean(&detail, w, h, CONTRAST_RADIUS)
}

fn keep_contrast(source: &[f32], steadied: &mut [f32], w: usize, h: usize) {
    let [lr, lg, lb] = working_luma();
    let luma = |px: &[f32]| lr * px[0] + lg * px[1] + lb * px[2];
    let before: Vec<f32> = source.par_chunks_exact(3).map(luma).collect();
    let after: Vec<f32> = steadied.par_chunks_exact(3).map(luma).collect();
    let (before, after) = (local_contrast(&before, w, h), local_contrast(&after, w, h));
    steadied
        .par_chunks_exact_mut(3)
        .zip(source.par_chunks_exact(3))
        .enumerate()
        .for_each(|(i, (px, src))| {
            let trust = (after[i] / before[i].max(1e-10)).min(1.0);
            for (v, &s) in px.iter_mut().zip(src) {
                *v = s + (*v - s) * trust;
            }
        });
}

/// The network was trained on ordinary photos: it needs linear light, which is
/// encoded once on its way in. Only raw files are developed to linear light. The
/// others are still sRGB-encoded here and would be encoded twice: washed out, an
/// input on which the network breaks around small dark details.
fn run_shake_reduction(
    base: &DynamicImage,
    is_linear: bool,
    session: &Session,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage, String> {
    let source = base.to_rgb32f();
    if is_linear {
        return steady_linear(source, session, on_progress);
    }
    let linear = apply_srgb_to_linear(DynamicImage::ImageRgb32F(source)).into_rgb32f();
    let steadied = steady_linear(linear, session, on_progress)?;
    Ok(apply_linear_to_srgb(DynamicImage::ImageRgb32F(steadied)).into_rgb32f())
}

fn steady_linear(
    mut source: Rgb32FImage,
    session: &Session,
    on_progress: &(dyn Fn(f32) -> bool + Sync),
) -> Result<Rgb32FImage, String> {
    let full_width = source.width() as usize;
    let gain = exposure_gain(&source);
    let small = halve(&source);
    let (half_w, half_h) = small.dimensions();
    let encoded: Vec<f32> = small
        .as_raw()
        .par_iter()
        .map(|&v| (v * gain).clamp(0.0, 1.0).powf(1.0 / GAMMA))
        .collect();
    let encoded = Rgb32FImage::from_raw(half_w, half_h, encoded)
        .ok_or_else(|| "Shake reduction input does not match its dimensions".to_string())?;

    let mut steadied = crate::ai::tiling::run_ai_shake_reduction(&encoded, session, on_progress)
        .map_err(|e| e.to_string())?;
    let half = (half_w as usize, half_h as usize);
    guard_broken_patches(encoded.as_raw(), &mut steadied, half.0, half.1);
    restore_colour(encoded.as_raw(), &mut steadied, half.0, half.1);
    crate::ai::denoise::restore_low_frequencies(&mut steadied, &encoded);
    keep_contrast(encoded.as_raw(), &mut steadied, half.0, half.1);
    drop(encoded);

    let ceiling = 1.0 / gain;
    steadied
        .par_iter_mut()
        .zip(small.as_raw().par_iter())
        .for_each(|(v, &src)| *v = v.max(0.0).powf(GAMMA) * ceiling + (src - ceiling).max(0.0));
    crate::ai::denoise::restore_low_frequencies(&mut steadied, &small);
    let trust = highlight_trust(small.as_raw(), gain, half.0, half.1);
    let correction: Vec<f32> = steadied
        .as_raw()
        .par_chunks_exact(3)
        .zip(small.as_raw().par_chunks_exact(3))
        .zip(trust.par_iter())
        .flat_map_iter(|((s, b), &t)| (0..3).map(move |c| (s[c] - b[c]) * t))
        .collect();
    drop(steadied);
    add_doubled(&mut source, &correction, full_width, half);
    Ok(source)
}

async fn load_session(app_handle: tauri::AppHandle) -> Result<Session, String> {
    let state = app_handle.state::<AppState>();
    crate::ai::models::load_shake_reduction_model(&app_handle, &state.ai_init_lock)
        .await
        .map(Mutex::new)
        .map_err(|e| e.to_string())
}

pub fn ensure_generated(
    app_handle: &tauri::AppHandle,
    loaded_image: &LoadedImage,
    adjustments: &serde_json::Value,
) {
    if !is_enabled(adjustments) {
        return;
    }
    let source = source_string(&loaded_image.path);
    let Some(job) = CACHE.job(entry_key(&source, MODEL_TAG), &loaded_image.image, source) else {
        return;
    };
    let is_linear = loaded_image.is_raw;
    CACHE.spawn(
        app_handle,
        loaded_image,
        job,
        true,
        load_session(app_handle.clone()),
        move |session, base, progress| run_shake_reduction(base, is_linear, &session, progress),
    );
}

pub fn has_cached_entry(path: &str) -> bool {
    CACHE.has_entry(&key(path), &source_string(path))
}

pub fn is_generating(path: &str) -> bool {
    CACHE.is_pending(&key(path))
}

pub fn wanted_keys(path: &str, adjustments: &serde_json::Value) -> Vec<String> {
    is_enabled(adjustments)
        .then(|| key(path))
        .into_iter()
        .collect()
}

pub fn cancel(path: &str, keys: Option<&[String]>) {
    CACHE.cancel(path, keys);
}

pub fn generate_for_base(
    app_handle: &tauri::AppHandle,
    path: &str,
    base: &DynamicImage,
) -> Result<bool, String> {
    let is_linear = is_raw_file(source_string(path));
    CACHE.generate_blocking(
        app_handle,
        path,
        base,
        key(path),
        load_session(app_handle.clone()),
        move |session, base, progress| run_shake_reduction(base, is_linear, &session, progress),
    )
}

#[tauri::command]
pub fn clear_ai_shake_reduction_cache() -> Result<(), String> {
    CACHE.clear()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn skin(w: usize, h: usize) -> Vec<f32> {
        (0..w * h)
            .flat_map(|i| {
                let x = (i % w) as f32 / w as f32;
                [0.6 + 0.05 * x, 0.45 + 0.05 * x, 0.38]
            })
            .collect()
    }

    #[test]
    fn broken_patch_falls_back_to_the_input() {
        let (w, h) = (64, 64);
        let source = skin(w, h);
        let mut steadied = source.clone();
        for y in 20..28 {
            for x in 30..38 {
                steadied[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0.02, 0.0, 0.1]);
            }
        }
        steadied[(5 * w + 5) * 3] = f32::NAN;
        guard_broken_patches(&source, &mut steadied, w, h);
        for (a, b) in steadied.iter().zip(&source) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
    }

    #[test]
    fn a_patch_takes_the_tone_shift_of_its_surroundings() {
        let (w, h) = (96, 96);
        let source = skin(w, h);
        let mut steadied: Vec<f32> = source.iter().map(|v| v - 0.04).collect();
        for y in 40..48 {
            for x in 40..48 {
                steadied[(y * w + x) * 3..(y * w + x) * 3 + 3].copy_from_slice(&[0.02, 0.0, 0.1]);
            }
        }
        guard_broken_patches(&source, &mut steadied, w, h);
        for (a, b) in steadied.iter().zip(&source) {
            assert!((a - (b - 0.04)).abs() < 2e-3, "{a} vs {}", b - 0.04);
        }
    }

    #[test]
    fn a_normal_deblur_is_left_alone() {
        let (w, h) = (64, 64);
        let source = skin(w, h);
        let steadied: Vec<f32> = source
            .iter()
            .enumerate()
            .map(|(i, v)| v + if i % 7 == 0 { 0.08 } else { -0.03 })
            .collect();
        let mut guarded = steadied.clone();
        guard_broken_patches(&source, &mut guarded, w, h);
        assert_eq!(guarded, steadied);
    }
}
