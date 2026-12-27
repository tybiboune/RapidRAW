//! The "repairs" DNG of an export: the photo as it stands just before its adjustments, its repairs
//! done (shake reduction, capture sharpening, AI denoise, Superfocus, skin renewal, healing), with the rest
//! of its edits in a RapiderRaw sidecar next to it. Opened here with that sidecar it looks as the
//! photo it came from; its crop, masks and adjustments stay editable.
//!
//! The DNG holds the working space's linear light, tagged with the photo's as-shot white and
//! baseline exposure, so the white balance and exposure of the sidecar mean what they meant for the
//! raw file.

use crate::adjustments::negative_conversion;
use crate::app::settings::AppSettings;
use crate::decode::as_shot::{AsShot, as_shot};
use crate::decode::baseline_exposure::BaselineOptions;
use crate::decode::formats::is_raw_file;
use crate::decode::image_loader::prepare_base_image;
use crate::decode::white_balance::{WhiteBalance, camera_to_working};
use crate::library::sidecars::parse_virtual_path;
use crate::merge::dng::{
    DngCompression, DngContent, DngDescription, color_matrix, encode_linear_dng,
};
use crate::merge::raster::Raster;
use crate::render::gpu::context::GpuContext;
use glam::{DVec3, Mat3, Vec3};
use image::DynamicImage;
use little_exif::metadata::Metadata;
use rayon::prelude::*;
use serde_json::{Value, json};

/// The tools done in the DNG's pixels, switched off in its sidecar.
const BAKED_TOOLS: [&str; 2] = ["shakeReductionEnabled", "aiDenoiseEnabled"];
/// The strength of the skin retouch done before the adjustments (renewal, dodge and burn or AI, see
/// effects::skin_method), in the DNG's pixels: none in its sidecar. The skin tool's other sliders
/// (spots, redness, lines, shine, under the eyes) work on the developed picture and stay.
const SKIN_RETOUCH: &str = "skinRenewal";
const UPSCALE: &str = "aiUpscaleEnabled";
const SUPERFOCUS: &str = "superfocusEnabled";
const NEGATIVE: &str = "negativeConversionEnabled";

/// Whether a photo can be exported as a repairs DNG: a raw file, so its pixels are scene light.
pub fn applies_to(path: &str, adjustments: &Value) -> bool {
    let source = parse_virtual_path(path).0;
    negative_conversion::effective_is_raw(
        is_raw_file(source.to_string_lossy().as_ref()),
        adjustments,
    )
}

/// The adjustments the DNG's pixels are made with: the photo's, without the tools that change its
/// size (the AI upscaler) or what its colours are (the negative conversion), which the sidecar keeps.
pub fn baked_adjustments(adjustments: &Value) -> Value {
    let mut baked = adjustments.clone();
    if let Some(object) = baked.as_object_mut() {
        if crate::ai::upscale::enlarges(adjustments) {
            // Superfocus only runs without the upscaler; it stays off
            object.insert(SUPERFOCUS.to_string(), Value::Bool(false));
        }
        object.insert(UPSCALE.to_string(), Value::Bool(false));
        object.insert(NEGATIVE.to_string(), Value::Bool(false));
    }
    baked
}

/// The adjustments of the DNG's sidecar: the photo's, without the tools already done in its pixels.
pub fn sidecar_adjustments(adjustments: &Value) -> Value {
    let mut rest = adjustments.clone();
    let Some(object) = rest.as_object_mut() else {
        return rest;
    };
    for key in BAKED_TOOLS {
        object.insert(key.to_string(), Value::Bool(false));
    }
    if object.contains_key(SKIN_RETOUCH) {
        object.insert(SKIN_RETOUCH.to_string(), json!(0));
    }
    if !crate::ai::upscale::enlarges(adjustments) {
        object.insert(SUPERFOCUS.to_string(), Value::Bool(false));
    }
    let kept: Vec<Value> = crate::retouch::live::patches_of(adjustments)
        .iter()
        .filter(|patch| !crate::retouch::live::renders(patch))
        .cloned()
        .collect();
    object.insert("aiPatches".to_string(), json!(kept));
    rest
}

/// The camera neutral of a white in the DNG's camera space, CIE XYZ (Y one).
pub fn as_shot_neutral(white: WhiteBalance) -> [f64; 3] {
    let (x, y) = white.to_xy();
    let xyz = DVec3::new(x / y, 1.0, (1.0 - x - y) / y);
    [xyz.x, xyz.y, xyz.z]
}

/// What the raw develop does to the DNG's pixels (its camera-to-working matrix for that neutral),
/// undone: the pixels written are those that develop into the picture given.
fn camera_from_working(neutral: [f64; 3]) -> Result<Mat3, String> {
    let matrix: Vec<f32> = color_matrix(DngContent::Repairs)
        .iter()
        .map(|&v| v as f32)
        .collect();
    let columns = camera_to_working(&matrix, &neutral.map(|v| v as f32))
        .ok_or("The as-shot white balance has no camera matrix")?;
    let to_working = Mat3::from_cols(
        Vec3::from_array(columns[0]),
        Vec3::from_array(columns[1]),
        Vec3::from_array(columns[2]),
    );
    (to_working.determinant().abs() > f32::EPSILON)
        .then(|| to_working.inverse())
        .ok_or_else(|| "The as-shot white balance cannot be undone".to_string())
}

/// The picture (working-space linear light, as developed and white balanced) as a DNG whose raw
/// develop gives it back, with the photo's as-shot white, exposure and match to its camera's JPEG.
pub fn encode_scene_dng(
    picture: &DynamicImage,
    shot: &AsShot,
    baseline_exposure: f32,
    metadata: Option<&Metadata>,
    compression: DngCompression,
) -> Result<Vec<u8>, String> {
    let neutral = as_shot_neutral(shot.white_balance);
    let to_camera = camera_from_working(neutral)?;
    let rgb = picture.to_rgb32f();
    let (width, height) = rgb.dimensions();
    let mut data = rgb.into_raw();
    data.par_chunks_exact_mut(3).for_each(|pixel| {
        let camera = to_camera * Vec3::new(pixel[0], pixel[1], pixel[2]);
        pixel.copy_from_slice(&camera.to_array());
    });
    let raster = Raster {
        width: width as usize,
        height: height as usize,
        channels: 3,
        data,
    };
    encode_linear_dng(
        &raster,
        &DngDescription {
            make: "",
            model: "",
            baseline_exposure,
            content: DngContent::Repairs,
            as_shot_neutral: neutral,
            metadata,
            camera_match: shot.camera_match,
            finished: shot.finished,
            compression,
        },
    )
}

/// The repairs DNG of a raw photo, from its developed picture and its adjustments.
pub fn encode_repairs_dng(
    context: &GpuContext,
    developed: &DynamicImage,
    path: &str,
    adjustments: &Value,
    settings: &AppSettings,
    metadata: Option<&Metadata>,
    compression: DngCompression,
) -> Result<Vec<u8>, String> {
    let baked = baked_adjustments(adjustments);
    let base = prepare_base_image(developed, path, &baked);
    let picture =
        match crate::retouch::inpainting::retouched_base(context, &base, path, &baked, true)? {
            Some(retouched) => retouched,
            None => base.into_owned(),
        };
    let shot = as_shot(path);
    encode_scene_dng(
        &picture,
        &shot,
        shot.exposure
            .compensation(BaselineOptions::from_settings(settings)),
        metadata,
        compression,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decode::camera_match::{CameraMatch, ColorMatch};
    use image::Rgb32FImage;

    #[test]
    fn the_sidecar_keeps_what_the_pixels_do_not_hold() {
        let adjustments = json!({
            "exposure": 0.7,
            "aiDenoiseEnabled": true,
            "shakeReductionEnabled": true,
            "skinEnabled": true,
            "skinRenewal": 70,
            "skinSpots": 80,
            "aiUpscaleEnabled": true,
            "superfocusEnabled": true,
            "negativeConversionEnabled": true,
            "aiPatches": [{ "id": "heal", "patchData": { "color": "data:image/png;base64,AAAA" } }],
        });
        let rest = sidecar_adjustments(&adjustments);
        assert_eq!(rest["exposure"], 0.7);
        for key in BAKED_TOOLS {
            assert_eq!(rest[key], false, "{key}");
        }
        assert_eq!(rest[SKIN_RETOUCH], 0);
        assert_eq!(rest["skinEnabled"], true);
        assert_eq!(rest["skinSpots"], 80);
        assert_eq!(rest[UPSCALE], true);
        assert_eq!(rest[SUPERFOCUS], true);
        assert_eq!(rest[NEGATIVE], true);
        assert_eq!(rest["aiPatches"], json!([]));

        let baked = baked_adjustments(&adjustments);
        assert_eq!(baked["aiDenoiseEnabled"], true);
        assert_eq!(baked[UPSCALE], false);
        assert_eq!(baked[SUPERFOCUS], false);
        assert_eq!(baked[NEGATIVE], false);
    }

    #[test]
    fn superfocus_without_the_upscaler_is_done_in_the_pixels() {
        let adjustments = json!({ "superfocusEnabled": true });
        assert_eq!(sidecar_adjustments(&adjustments)[SUPERFOCUS], false);
        assert_eq!(baked_adjustments(&adjustments)[SUPERFOCUS], true);
    }

    fn picture() -> DynamicImage {
        let colours = [
            [0.18, 0.18, 0.18],
            [0.6, 0.25, 0.1],
            [0.05, 0.3, 0.5],
            [1.4, 1.2, 0.9],
        ];
        DynamicImage::ImageRgb32F(Rgb32FImage::from_fn(64, 48, |x, y| {
            image::Rgb(colours[((x / 32) + 2 * (y / 24)) as usize])
        }))
    }

    #[test]
    fn the_raw_develop_gives_the_picture_back_and_reads_the_as_shot_white() {
        let white = WhiteBalance::from_xy(0.3609, 0.3685); // about 4500 K, a little green
        let color = ColorMatch {
            exposure: 0.4,
            matrix: [[1.1, -0.1, 0.0], [0.05, 0.9, 0.05], [0.0, -0.2, 1.2]],
        };
        let camera_match = CameraMatch {
            basic: color,
            agx: ColorMatch {
                exposure: 0.1,
                ..color
            },
            curve: std::array::from_fn(|knot| knot as f32 / 15.0),
        };
        let shot = AsShot {
            white_balance: white,
            camera_match: Some(camera_match),
            ..AsShot::reference()
        };
        let encode =
            |compression| encode_scene_dng(&picture(), &shot, 0.35, None, compression).unwrap();
        let expected = picture().to_rgb32f();
        for (compression, tolerance) in [
            (DngCompression::Deflate, 0.002),
            (DngCompression::JpegXl, 0.002),
            (DngCompression::JpegXlLossy, 0.03),
        ] {
            let developed = crate::decode::raw_processing::develop_raw_image(
                &encode(compression),
                false,
                0.0,
                0.0,
                false,
                true,
                None,
            )
            .expect("the DNG develops");
            assert_eq!(developed.camera_match, Some(camera_match));
            let developed = developed.image.to_rgb32f();
            for (x, y) in [(10, 10), (40, 10), (10, 30), (40, 30)] {
                let (got, want) = (developed.get_pixel(x, y).0, expected.get_pixel(x, y).0);
                for c in 0..3 {
                    assert!(
                        (got[c] - want[c]).abs() < tolerance * want[c].max(0.1),
                        "{compression:?} ({x},{y}) {got:?} should be {want:?}"
                    );
                }
            }
        }
        let bytes = encode(DngCompression::default());

        let source = std::path::Path::new("photo.dng");
        let stored = crate::decode::raw_processing::read_camera_match(&bytes, source);
        assert_eq!(stored, Some(camera_match));
        let (shot, _) = crate::decode::raw_processing::read_as_shot(&bytes, source).unwrap();
        let (x, y) = shot.white_balance.to_xy();
        assert!(
            (x - 0.3609).abs() < 1e-3 && (y - 0.3685).abs() < 1e-3,
            "{x} {y}"
        );
        assert!(
            shot.exposure
                .dng_baseline
                .is_some_and(|baseline| (baseline - 0.35).abs() < 1e-4)
        );
    }

    #[test]
    fn the_repairs_of_a_finished_photo_stay_finished() {
        for finished in [false, true] {
            let shot = AsShot {
                finished,
                ..AsShot::reference()
            };
            let bytes =
                encode_scene_dng(&picture(), &shot, 0.0, None, DngCompression::default()).unwrap();
            let path = std::path::Path::new("finished.dng");
            let (read, _) = crate::decode::raw_processing::read_as_shot(&bytes, path).unwrap();
            assert_eq!(read.finished, finished);
        }
    }
}
