use crate::decode::camera_match::CameraMatch;
use crate::merge::dng_jxl;
use crate::merge::raster::Raster;
use crate::metadata::tiff_metadata::tags_of_group;
use crate::render::color_space::WORKING;
use flate2::Compression;
use flate2::write::ZlibEncoder;
use half::f16;
use little_exif::endian::Endian;
use little_exif::exif_tag_format::ExifTagFormat;
use little_exif::ifd::ExifTagGroup;
use little_exif::metadata::Metadata;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Write;

const TILE_SIZE: usize = 256;
const CHANNELS: usize = 3;
const FLOATING_POINT_PREDICTOR: u16 = 3;
const DEFLATE: u16 = 8;
const JPEG_XL: u16 = 52546;
const LINEAR_RAW: u16 = 34892;
const ILLUMINANT_D65: u16 = 21;
const RATIONAL_DENOMINATOR: i32 = 1_000_000;
const DEFAULT_BLACK_RENDER_NONE: u32 = 1;
const RENDERED_PROFILE: &str = "RapiderRaw rendering";
const RENDERED_HEADROOM: u32 = 2;
const RENDERED_CURVE_STEPS: u32 = 128;
const EXIF_IFD: u16 = 34665;
const GPS_IFD: u16 = 34853;
const MAKE: u16 = 271;
const MODEL: u16 = 272;
const PRIVATE_DATA: u16 = 50740;

const BYTE: u16 = 1;
const ASCII: u16 = 2;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const RATIONAL: u16 = 5;
const SRATIONAL: u16 = 10;
const FLOAT: u16 = 11;

/// What a DNG written here holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DngContent {
    /// Scene light from a merge, for the raw developer to render as it would a raw.
    Merge,
    /// The finished photo of an export: raw developers are told to add no tone curve, black
    /// clipping, highlight rolloff, sharpening or noise reduction of their own, so Lightroom or
    /// Camera Raw shows it as RapiderRaw rendered it.
    Rendered,
    /// The photo of an export as it stands before the adjustments, with its repairs (AI denoise,
    /// shake reduction, healing...) done; its adjustments go in a RapiderRaw sidecar next to it.
    Repairs,
}

/// How a DNG's pixels are compressed.
#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub enum DngCompression {
    /// Exact, and read by everything that reads linear DNGs (DNG 1.4).
    #[default]
    Deflate,
    /// Exact and about a third smaller, for software that reads DNG 1.7.
    JpegXl,
    /// Several times smaller still, with a loss too small to see. DNG 1.7 as well.
    JpegXlLossy,
}

pub struct DngDescription<'a> {
    pub make: &'a str,
    pub model: &'a str,
    pub baseline_exposure: f32,
    pub content: DngContent,
    /// The camera neutral, in the DNG's own colour space (see `color_matrix`): the as-shot white.
    pub as_shot_neutral: [f64; 3],
    /// The source photo's EXIF (camera, lens, exposure, date), written into the DNG's own
    /// Exif and GPS directories.
    pub metadata: Option<&'a Metadata>,
    /// How the photo is matched to its camera's own JPEG. A repairs DNG carries no camera JPEG to match
    /// again, so it keeps the photo's match for its sidecar's Match Camera to mean the same.
    pub camera_match: Option<CameraMatch>,
    /// The photo already has its look (see `AsShot::finished`): raw developers are told to add none. Always so
    /// for `Rendered`; for `Repairs`, when the photo repaired was itself a finished one.
    pub finished: bool,
    pub compression: DngCompression,
}

impl DngDescription<'_> {
    pub const NEUTRAL: [f64; 3] = [1.0; 3];
}

/// The Software tag of the DNGs exports write. Their pixels have been through the raw develop
/// already (colour noise reduction, hot pixels, capture sharpening), which is not done twice when
/// one of them is opened here.
pub const EXPORT_SOFTWARE: &str = "RapiderRaw";
const MERGE_SOFTWARE: &str = "RapidRAW";

fn root_tags(file_bytes: &[u8]) -> Option<std::sync::Arc<rawler::formats::tiff::IFD>> {
    use rawler::decoders::{RawDecodeParams, WellKnownIFD};
    let source = rawler::rawsource::RawSource::new_from_slice(file_bytes);
    rawler::get_decoder(&source)
        .ok()?
        .ifd(&source, &RawDecodeParams::default(), WellKnownIFD::Root)
        .ok()?
}

/// The camera match a repairs DNG keeps of the photo it was made of (see `DngDescription`).
pub fn stored_camera_match(file_bytes: &[u8]) -> Option<CameraMatch> {
    let tags = root_tags(file_bytes)?;
    let private = &tags.get_entry(rawler::tags::DngTag::DNGPrivateData)?.value;
    let data = private.get_data().ok()?;
    let json = data
        .strip_prefix(EXPORT_SOFTWARE.as_bytes())?
        .strip_prefix(b"\0")?;
    serde_json::from_slice(json).ok()
}

/// Whether a DNG was written by a RapiderRaw export (see `EXPORT_SOFTWARE`).
pub fn is_export_dng(file_bytes: &[u8]) -> bool {
    root_text(file_bytes, rawler::tags::TiffCommonTag::Software)
        .is_some_and(|software| software == EXPORT_SOFTWARE)
}

/// Whether a DNG holds a finished photo exported here, which is shown as it is (see `AsShot::finished`). Known
/// by the name of its camera profile, which the exports have written from the start.
pub fn is_finished_dng(file_bytes: &[u8]) -> bool {
    root_text(file_bytes, rawler::tags::DngTag::ProfileName)
        .is_some_and(|profile| profile == RENDERED_PROFILE)
}

/// What the samples of a DNG exported here are multiplied by, from its white level: the lossy ones
/// are stored larger (see `dng_jxl::LOSSY_SCALE`).
pub fn sample_scale(white_level: u32) -> u32 {
    let lossy = u32::from(dng_jxl::LOSSY_SCALE);
    if white_level >= lossy { lossy } else { 1 }
}

fn root_text(file_bytes: &[u8], tag: impl rawler::tags::TiffTag) -> Option<String> {
    let tags = root_tags(file_bytes)?;
    let text = tags.get_entry(tag)?.value.as_string()?;
    Some(text.trim_end_matches(char::from(0)).to_string())
}

struct Entry {
    tag: u16,
    kind: u16,
    count: u32,
    data: Vec<u8>,
}

impl Entry {
    fn shorts(tag: u16, values: &[u16]) -> Self {
        Entry {
            tag,
            kind: SHORT,
            count: values.len() as u32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn longs(tag: u16, values: &[u32]) -> Self {
        Entry {
            tag,
            kind: LONG,
            count: values.len() as u32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn bytes(tag: u16, values: &[u8]) -> Self {
        Entry {
            tag,
            kind: BYTE,
            count: values.len() as u32,
            data: values.to_vec(),
        }
    }

    fn ascii(tag: u16, text: &str) -> Self {
        let mut data: Vec<u8> = text.bytes().filter(|b| *b != 0).collect();
        data.push(0);
        Entry {
            tag,
            kind: ASCII,
            count: data.len() as u32,
            data,
        }
    }

    fn rationals(tag: u16, values: &[f64]) -> Self {
        Entry {
            tag,
            kind: RATIONAL,
            count: values.len() as u32,
            data: values
                .iter()
                .flat_map(|v| {
                    let n = (v.max(0.0) * RATIONAL_DENOMINATOR as f64).round() as u32;
                    [n.to_le_bytes(), (RATIONAL_DENOMINATOR as u32).to_le_bytes()].concat()
                })
                .collect(),
        }
    }

    fn floats(tag: u16, values: &[f32]) -> Self {
        Entry {
            tag,
            kind: FLOAT,
            count: values.len() as u32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    fn exif(tag: &little_exif::exif_tag::ExifTag) -> Option<Self> {
        let format = tag.format();
        let mut data = tag.value_as_u8_vec(&Endian::Little);
        if format == ExifTagFormat::STRING {
            let end = data.iter().position(|&b| b == 0).unwrap_or(data.len());
            data.truncate(end);
            if data.trim_ascii().is_empty() {
                return None;
            }
            data.push(0);
        }
        let size = format.bytes_per_component() as usize;
        if data.is_empty() || !data.len().is_multiple_of(size) {
            return None;
        }
        Some(Entry {
            tag: tag.as_u16(),
            kind: format.as_u16(),
            count: (data.len() / size) as u32,
            data,
        })
    }

    fn signed_rationals(tag: u16, values: &[f64]) -> Self {
        Entry {
            tag,
            kind: SRATIONAL,
            count: values.len() as u32,
            data: values
                .iter()
                .flat_map(|v| {
                    let n = (v * RATIONAL_DENOMINATOR as f64).round() as i32;
                    [n.to_le_bytes(), RATIONAL_DENOMINATOR.to_le_bytes()].concat()
                })
                .collect(),
        }
    }
}

/// The tile's samples, its edge pixels repeated past the picture's own.
fn tile_samples(raster: &Raster, tile_x: usize, tile_y: usize) -> Vec<f32> {
    let mut samples = Vec::with_capacity(TILE_SIZE * TILE_SIZE * CHANNELS);
    for ty in 0..TILE_SIZE {
        let y = (tile_y * TILE_SIZE + ty).min(raster.height - 1);
        for tx in 0..TILE_SIZE {
            let x = (tile_x * TILE_SIZE + tx).min(raster.width - 1);
            let pixel = raster.pixel(x, y);
            samples.extend((0..CHANNELS).map(|c| {
                if pixel[c].is_finite() {
                    pixel[c].max(0.0)
                } else {
                    0.0
                }
            }));
        }
    }
    samples
}

fn encode_tile(
    raster: &Raster,
    tile_x: usize,
    tile_y: usize,
    compression: DngCompression,
) -> Result<Vec<u8>, String> {
    let samples = tile_samples(raster, tile_x, tile_y);
    match compression {
        DngCompression::Deflate => deflate_tile(&samples),
        DngCompression::JpegXl => dng_jxl::encode_exact(&samples, TILE_SIZE as u32),
        DngCompression::JpegXlLossy => dng_jxl::encode_lossy(&samples, TILE_SIZE as u32),
    }
}

fn deflate_tile(samples: &[f32]) -> Result<Vec<u8>, String> {
    let row_samples = TILE_SIZE * CHANNELS;
    let mut halves = vec![0u16; row_samples];
    let mut row = vec![0u8; row_samples * 2];
    let mut encoder = ZlibEncoder::new(
        Vec::with_capacity(row_samples * TILE_SIZE),
        Compression::new(6),
    );
    for sample_row in samples.chunks_exact(row_samples) {
        for (half, &sample) in halves.iter_mut().zip(sample_row) {
            *half = f16::from_f32(sample).to_bits();
        }
        for (i, half) in halves.iter().enumerate() {
            row[i] = (half >> 8) as u8;
            row[row_samples + i] = (half & 0xff) as u8;
        }
        for i in (CHANNELS..row.len()).rev() {
            row[i] = row[i].wrapping_sub(row[i - CHANNELS]);
        }
        encoder
            .write_all(&row)
            .map_err(|e| format!("Failed to compress DNG data: {}", e))?;
    }
    encoder
        .finish()
        .map_err(|e| format!("Failed to compress DNG data: {}", e))
}

/// The DNG's ColorMatrix1 (XYZ to its camera space): the working space, or for a repairs DNG CIE XYZ
/// itself, where every real colour stays positive once its white balance is undone.
pub(crate) fn color_matrix(content: DngContent) -> Vec<f64> {
    match content {
        DngContent::Repairs => vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        DngContent::Merge | DngContent::Rendered => xyz_to_working(),
    }
}

fn xyz_to_working() -> Vec<f64> {
    let matrix = WORKING.to_xyz().inverse();
    (0..3)
        .flat_map(|row| (0..3).map(move |col| matrix.col(col)[row]))
        .collect()
}

fn rendered_curve() -> Vec<f32> {
    (0..=RENDERED_CURVE_STEPS)
        .flat_map(|step| {
            let input = step as f32 / RENDERED_CURVE_STEPS as f32;
            [input, (input * RENDERED_HEADROOM as f32).min(1.0)]
        })
        .collect()
}

fn rendered_xmp() -> String {
    format!(
        r#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:crs="http://ns.adobe.com/camera-raw-settings/1.0/" crs:Version="15.4" crs:ProcessVersion="11.0" crs:WhiteBalance="As Shot" crs:Sharpness="0" crs:LuminanceSmoothing="0" crs:ColorNoiseReduction="0" crs:LensProfileEnable="0" crs:CameraProfile="{RENDERED_PROFILE}" crs:HasSettings="True"/></rdf:RDF></x:xmpmeta>"#
    )
}

fn exif_entries(metadata: &Metadata, group: ExifTagGroup) -> Vec<Entry> {
    tags_of_group(metadata, group)
        .filter_map(Entry::exif)
        .collect()
}

fn exif_text(metadata: Option<&Metadata>, tag: u16) -> Option<String> {
    let entry = exif_entries(metadata?, ExifTagGroup::GENERIC)
        .into_iter()
        .find(|entry| entry.tag == tag)?;
    let text = String::from_utf8_lossy(&entry.data);
    let text = text.trim_matches(char::from(0)).trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// Writes one directory at the end of `out` (word aligned), its values after it, and returns
/// where it starts. When two entries share a tag the first one given wins.
fn write_ifd(out: &mut Vec<u8>, mut entries: Vec<Entry>) -> u32 {
    entries.sort_by_key(|entry| entry.tag);
    entries.dedup_by_key(|entry| entry.tag);
    if out.len() % 2 == 1 {
        out.push(0);
    }
    let ifd_offset = out.len();
    let data_start = ifd_offset + 2 + entries.len() * 12 + 4;
    let mut directory = Vec::with_capacity(entries.len() * 12);
    let mut extra = Vec::new();
    for entry in &entries {
        directory.extend_from_slice(&entry.tag.to_le_bytes());
        directory.extend_from_slice(&entry.kind.to_le_bytes());
        directory.extend_from_slice(&entry.count.to_le_bytes());
        if entry.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..entry.data.len()].copy_from_slice(&entry.data);
            directory.extend_from_slice(&inline);
        } else {
            directory.extend_from_slice(&((data_start + extra.len()) as u32).to_le_bytes());
            extra.extend_from_slice(&entry.data);
            if extra.len() % 2 == 1 {
                extra.push(0);
            }
        }
    }
    out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
    out.extend_from_slice(&directory);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&extra);
    ifd_offset as u32
}

pub fn encode_linear_dng(raster: &Raster, description: &DngDescription) -> Result<Vec<u8>, String> {
    assert_eq!(raster.channels, CHANNELS, "DNG export expects RGB data");
    assert!(
        raster.width > 0 && raster.height > 0,
        "DNG export expects a non-empty image"
    );
    let tiles_across = raster.width.div_ceil(TILE_SIZE);
    let tiles_down = raster.height.div_ceil(TILE_SIZE);
    let mut out = Vec::with_capacity(raster.width * raster.height * CHANNELS);
    out.extend_from_slice(b"II");
    out.extend_from_slice(&42u16.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    let mut offsets = Vec::with_capacity(tiles_across * tiles_down);
    let mut counts = Vec::with_capacity(tiles_across * tiles_down);
    for tile_y in 0..tiles_down {
        let row: Vec<Vec<u8>> = (0..tiles_across)
            .into_par_iter()
            .map(|tile_x| encode_tile(raster, tile_x, tile_y, description.compression))
            .collect::<Result<_, _>>()?;
        for tile in row {
            offsets.push(out.len() as u32);
            counts.push(tile.len() as u32);
            out.extend_from_slice(&tile);
            if out.len() % 2 == 1 {
                out.push(0);
            }
        }
    }

    let metadata = description.metadata;
    let make = match description.make.trim() {
        "" => exif_text(metadata, MAKE).unwrap_or_default(),
        make => make.to_string(),
    };
    let model = match description.model.trim() {
        "" => exif_text(metadata, MODEL).unwrap_or_default(),
        model => model.to_string(),
    };
    let merge = description.content == DngContent::Merge;
    let rendered = description.content == DngContent::Rendered;
    let white_level = if rendered { RENDERED_HEADROOM } else { 1 };
    let headroom_stops = f64::from(white_level).log2();
    let baseline_exposure = f64::from(description.baseline_exposure) + headroom_stops;
    let compression = description.compression;
    let (method, version, scale) = match compression {
        DngCompression::Deflate => (DEFLATE, [1, 4, 0, 0], 1),
        DngCompression::JpegXl => (JPEG_XL, [1, 7, 0, 0], 1),
        DngCompression::JpegXlLossy => (JPEG_XL, [1, 7, 0, 0], u32::from(dng_jxl::LOSSY_SCALE)),
    };
    let mut entries = vec![
        Entry::longs(254, &[0]),
        Entry::longs(256, &[raster.width as u32]),
        Entry::longs(257, &[raster.height as u32]),
        Entry::shorts(258, &[16; CHANNELS]),
        Entry::shorts(259, &[method]),
        Entry::shorts(262, &[LINEAR_RAW]),
        Entry::ascii(MAKE, &make),
        Entry::ascii(MODEL, &model),
        Entry::shorts(274, &[1]),
        Entry::shorts(277, &[CHANNELS as u16]),
        Entry::shorts(284, &[1]),
        Entry::ascii(
            305,
            if merge {
                MERGE_SOFTWARE
            } else {
                EXPORT_SOFTWARE
            },
        ),
        Entry::longs(322, &[TILE_SIZE as u32]),
        Entry::longs(323, &[TILE_SIZE as u32]),
        Entry::longs(324, &offsets),
        Entry::longs(325, &counts),
        Entry::shorts(339, &[3; CHANNELS]),
        Entry::bytes(50706, &version),
        Entry::bytes(50707, &version),
        Entry::ascii(
            50708,
            if merge {
                "RapidRAW Merge"
            } else {
                EXPORT_SOFTWARE
            },
        ),
        Entry::longs(50717, &[white_level * scale; CHANNELS]),
        Entry::signed_rationals(50721, &color_matrix(description.content)),
        Entry::rationals(50728, &description.as_shot_neutral),
        Entry::signed_rationals(50730, &[baseline_exposure]),
        Entry::shorts(50778, &[ILLUMINANT_D65]),
    ];
    match compression {
        DngCompression::Deflate => {
            entries.push(Entry::shorts(317, &[FLOATING_POINT_PREDICTOR]));
        }
        DngCompression::JpegXl | DngCompression::JpegXlLossy => {
            let distance = match compression {
                DngCompression::JpegXlLossy => dng_jxl::LOSSY_DISTANCE,
                _ => 0.0,
            };
            entries.extend([
                Entry::floats(52553, &[distance]),
                Entry::longs(52554, &[u32::from(dng_jxl::EFFORT)]),
            ]);
        }
    }
    if rendered {
        entries.extend([
            Entry::bytes(700, rendered_xmp().as_bytes()),
            Entry::floats(50940, &rendered_curve()),
            Entry::signed_rationals(51109, &[-headroom_stops]),
        ]);
    } else if description.finished {
        entries.push(Entry::floats(50940, &[0.0, 0.0, 1.0, 1.0]));
    }
    if rendered || description.finished {
        entries.extend([
            Entry::ascii(50936, RENDERED_PROFILE),
            Entry::longs(51110, &[DEFAULT_BLACK_RENDER_NONE]),
        ]);
    }
    if let Some(camera_match) = &description.camera_match {
        // DNGPrivateData starts with who wrote it, ended by a zero
        let mut data = [EXPORT_SOFTWARE.as_bytes(), b"\0"].concat();
        serde_json::to_writer(&mut data, camera_match)
            .map_err(|e| format!("Failed to store the camera match: {}", e))?;
        entries.push(Entry::bytes(PRIVATE_DATA, &data));
    }
    if let Some(metadata) = metadata {
        for (pointer, group) in [(EXIF_IFD, ExifTagGroup::EXIF), (GPS_IFD, ExifTagGroup::GPS)] {
            let sub = exif_entries(metadata, group);
            if !sub.is_empty() {
                entries.push(Entry::longs(pointer, &[write_ifd(&mut out, sub)]));
            }
        }
        entries.extend(exif_entries(metadata, ExifTagGroup::GENERIC));
    }

    let ifd_offset = write_ifd(&mut out, entries);
    out[4..8].copy_from_slice(&ifd_offset.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::color_space::OutputColorSpace;
    use image::{DynamicImage, Rgb32FImage};
    use little_exif::exif_tag::ExifTag;
    use little_exif::filetype::FileExtension;
    use little_exif::rational::uR64;
    use std::collections::HashMap;

    const ENCODED_GREY: f32 = 0.5;

    fn camera_metadata() -> Metadata {
        let mut metadata = Metadata::new();
        metadata.set_tag(ExifTag::Make("NIKON CORPORATION".to_string()));
        metadata.set_tag(ExifTag::Model("NIKON Z 8".to_string()));
        metadata.set_tag(ExifTag::ExposureTime(vec![uR64 {
            nominator: 1,
            denominator: 250,
        }]));
        metadata.set_tag(ExifTag::Orientation(vec![6]));
        metadata
    }

    /// The main directory's entries: tag to (type, raw value bytes).
    fn main_tags(bytes: &[u8]) -> HashMap<u16, (u16, Vec<u8>)> {
        let u16_at = |at: usize| u16::from_le_bytes([bytes[at], bytes[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        assert_eq!(&bytes[..4], b"II*\0");
        let ifd = u32_at(4) as usize;
        (0..u16_at(ifd) as usize)
            .map(|i| {
                let at = ifd + 2 + i * 12;
                let kind = u16_at(at + 2);
                let size = match kind {
                    1 | 2 | 6 | 7 => 1,
                    3 | 8 => 2,
                    4 | 9 | 11 => 4,
                    _ => 8,
                };
                let len = size * u32_at(at + 4) as usize;
                let value = if len <= 4 {
                    bytes[at + 8..at + 8 + len].to_vec()
                } else {
                    let offset = u32_at(at + 8) as usize;
                    bytes[offset..offset + len].to_vec()
                };
                (u16_at(at), (kind, value))
            })
            .collect()
    }

    fn text(tags: &HashMap<u16, (u16, Vec<u8>)>, tag: u16) -> String {
        String::from_utf8(tags[&tag].1.clone())
            .unwrap()
            .trim_end_matches(char::from(0))
            .to_string()
    }

    fn rendered_dng(metadata: Option<&Metadata>) -> Vec<u8> {
        let grey = Rgb32FImage::from_pixel(300, 200, image::Rgb([ENCODED_GREY; 3]));
        crate::export::encode::encode_rendered_dng(
            &DynamicImage::ImageRgb32F(grey),
            OutputColorSpace::Rec2020,
            metadata,
            DngCompression::default(),
        )
        .expect("the DNG encodes")
    }

    fn developed(bytes: &[u8]) -> Rgb32FImage {
        crate::decode::raw_processing::develop_raw_image(bytes, false, 0.0, 0.0, false, true, None)
            .expect("the DNG develops")
            .image
            .to_rgb32f()
    }

    #[test]
    fn a_jpeg_xl_dng_opens_as_the_deflate_one_does() {
        // black to white, in several tiles, the last ones cut by the picture's edges
        let picture = DynamicImage::ImageRgb32F(Rgb32FImage::from_fn(600, 300, |x, y| {
            if x < 50 {
                return image::Rgb([y as f32 * 1e-6, 0.0, 0.0]);
            }
            let level = x as f32 / 599.0;
            let texture = ((x * 7 + y * 13) % 17) as f32 / 400.0;
            image::Rgb([level, level * 0.8 + texture, 0.1 + y as f32 / 400.0])
        }));
        let encode = |compression| {
            crate::export::encode::encode_rendered_dng(
                &picture,
                OutputColorSpace::Srgb,
                None,
                compression,
            )
            .expect("the DNG encodes")
        };
        let deflate = encode(DngCompression::Deflate);
        let reference = developed(&deflate);

        let exact = encode(DngCompression::JpegXl);
        let tags = main_tags(&exact);
        assert_eq!(tags[&259].1, JPEG_XL.to_le_bytes().to_vec());
        assert_eq!(tags[&50707].1, vec![1, 7, 0, 0]);
        assert!(!tags.contains_key(&317));
        assert!(is_finished_dng(&exact));
        assert!(developed(&exact) == reference, "the exact DNG differs");

        let lossy = encode(DngCompression::JpegXlLossy);
        assert!(lossy.len() < exact.len());
        let opened = developed(&lossy);
        assert_eq!(opened.dimensions(), reference.dimensions());
        let samples = reference.as_raw().len() as f32;
        let error: f32 = opened
            .as_raw()
            .iter()
            .zip(reference.as_raw())
            .map(|(got, want)| (got - want).abs() / want.max(0.01))
            .sum::<f32>()
            / samples;
        assert!(error < 0.03, "the lossy DNG is off by {error} on average");
    }

    #[test]
    fn a_rendered_dng_tells_raw_developers_to_add_no_curve_of_their_own() {
        let tags = main_tags(&rendered_dng(None));
        let curve: Vec<f32> = tags[&50940]
            .1
            .chunks(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        assert_eq!((tags[&50940].0, curve), (FLOAT, rendered_curve()));
        assert_eq!(
            tags[&51110].1,
            DEFAULT_BLACK_RENDER_NONE.to_le_bytes().to_vec()
        );
        assert_eq!(text(&tags, 50708), "RapiderRaw");
        assert!(is_export_dng(&rendered_dng(None)));
        assert!(is_finished_dng(&rendered_dng(None)));
    }

    #[test]
    fn a_merge_dng_keeps_the_default_raw_rendering() {
        let raster = Raster {
            width: 8,
            height: 8,
            channels: 3,
            data: vec![0.2; 8 * 8 * 3],
        };
        let bytes = encode_linear_dng(
            &raster,
            &DngDescription {
                make: "",
                model: "",
                baseline_exposure: 0.0,
                content: DngContent::Merge,
                as_shot_neutral: DngDescription::NEUTRAL,
                metadata: None,
                camera_match: None,
                finished: false,
                compression: DngCompression::default(),
            },
        )
        .unwrap();
        let tags = main_tags(&bytes);
        assert!(!tags.contains_key(&50940) && !tags.contains_key(&51110));
        assert_eq!(text(&tags, 50708), "RapidRAW Merge");
        assert_eq!(text(&tags, 305), MERGE_SOFTWARE);
        assert!(!is_export_dng(&bytes) && !is_finished_dng(&bytes));
    }

    #[test]
    fn the_source_exif_goes_into_the_dng_but_not_its_orientation() {
        let metadata = camera_metadata();
        let bytes = rendered_dng(Some(&metadata));
        let tags = main_tags(&bytes);
        assert_eq!(text(&tags, MAKE), "NIKON CORPORATION");
        assert_eq!(text(&tags, 50708), "RapiderRaw");
        assert_eq!(tags[&274].1, 1u16.to_le_bytes().to_vec());
        assert!(tags.contains_key(&EXIF_IFD));

        let read =
            Metadata::new_from_vec(&bytes, FileExtension::TIFF).expect("the EXIF reads back");
        let exposure = read
            .get_tag(&ExifTag::ExposureTime(Vec::new()))
            .next()
            .expect("the exposure time is in the Exif directory");
        assert_eq!(
            exposure.value_as_u8_vec(&Endian::Little),
            [1u32.to_le_bytes(), 250u32.to_le_bytes()].concat()
        );
    }

    #[test]
    fn the_app_reads_a_rendered_dng_back_as_the_linear_light_it_holds() {
        let bytes = rendered_dng(None);
        let image = crate::decode::raw_processing::develop_raw_image(
            &bytes, false, 0.0, 0.0, false, true, None,
        )
        .expect("the DNG develops")
        .image;
        assert_eq!((image.width(), image.height()), (300, 200));
        let expected = OutputColorSpace::Rec2020.curve().decode(ENCODED_GREY);
        let pixel = image.to_rgb32f().get_pixel(150, 100).0;
        for channel in pixel {
            assert!(
                (channel - expected).abs() < 0.01,
                "{channel} should be {expected}"
            );
        }
    }
}
