//! A linear DNG written by another program (DxO PhotoLab) or an older export, made smaller: its main
//! image is compressed again as exact JPEG XL (see `dng_jxl`). Everything else in the file, its tags,
//! maker notes and previews, is kept byte for byte, so it opens, looks and is recognised as before.

use crate::merge::dng_jxl;
use half::f16;
use rawler::RawImageData;
use rawler::decoders::RawDecodeParams;
use rawler::rawsource::RawSource;
use rayon::prelude::*;
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Duration;

const TILE_SIZE: usize = 256;
const CHANNELS: usize = 3;
const JPEG_XL: u32 = 52546;
const LINEAR_RAW: u32 = 34892;
const VERSION: [u8; 4] = [1, 7, 0, 0];

const BYTE: u16 = 1;
const SHORT: u16 = 3;
const LONG: u16 = 4;
const FLOAT: u16 = 11;
const IFD: u16 = 13;

const SUBFILE_TYPE: u16 = 254;
const WIDTH: u16 = 256;
const HEIGHT: u16 = 257;
const BITS_PER_SAMPLE: u16 = 258;
const COMPRESSION: u16 = 259;
const PHOTOMETRIC: u16 = 262;
const SAMPLES_PER_PIXEL: u16 = 277;
const ROWS_PER_STRIP: u16 = 278;
const STRIPS: (u16, u16) = (273, 279);
const TILES: (u16, u16) = (324, 325);
const JPEG_STREAM: (u16, u16) = (513, 514);
const PREDICTOR: u16 = 317;
const TILE_WIDTH: u16 = 322;
const TILE_HEIGHT: u16 = 323;
const DNG_VERSION: u16 = 50706;
const DNG_BACKWARD_VERSION: u16 = 50707;
const JXL_DISTANCE: u16 = 52553;
const JXL_EFFORT: u16 = 52554;
/// The tags that point to other directories: the sub-images, Exif, GPS and Interoperability.
const DIRECTORIES: [u16; 4] = [330, 34665, 34853, 40965];
/// The orders pixels can be stored in within a tile. No program is known to use them for RGB.
const INTERLEAVING: [u16; 3] = [50971, 50975, 52547];

/// How long a program that still looks at a new file (PhotoLab, an antivirus) is waited for.
const REPLACE_ATTEMPTS: u32 = 20;
const REPLACE_WAIT: Duration = Duration::from_millis(250);

struct Tag {
    kind: u16,
    count: u32,
    data: Vec<u8>,
}

impl Tag {
    fn longs(values: &[u32]) -> Self {
        Tag {
            kind: LONG,
            count: values.len() as u32,
            data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        }
    }

    /// The values of a tag of whole numbers; none for other types.
    fn numbers(&self) -> Vec<u32> {
        match self.kind {
            BYTE => self.data.iter().map(|&b| u32::from(b)).collect(),
            SHORT => self
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| u32::from(u16::from_le_bytes(b)))
                .collect(),
            LONG | IFD => self
                .data
                .as_chunks()
                .0
                .iter()
                .map(|&b| u32::from_le_bytes(b))
                .collect(),
            _ => Vec::new(),
        }
    }
}

type Directory = BTreeMap<u16, Tag>;

fn numbers(directory: &Directory, tag: u16) -> Vec<u32> {
    directory.get(&tag).map(Tag::numbers).unwrap_or_default()
}

fn slice(bytes: &[u8], start: usize, len: usize) -> Result<&[u8], String> {
    start
        .checked_add(len)
        .and_then(|end| bytes.get(start..end))
        .ok_or_else(|| "The DNG is cut short".to_string())
}

fn u16_at(bytes: &[u8], at: usize) -> Result<u16, String> {
    slice(bytes, at, 2).map(|b| u16::from_le_bytes([b[0], b[1]]))
}

fn u32_at(bytes: &[u8], at: usize) -> Result<u32, String> {
    slice(bytes, at, 4).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn read_directory(bytes: &[u8], offset: usize) -> Result<Directory, String> {
    let entries = u16_at(bytes, offset)? as usize;
    let mut directory = Directory::new();
    for i in 0..entries {
        let at = offset + 2 + i * 12;
        let kind = u16_at(bytes, at + 2)?;
        let count = u32_at(bytes, at + 4)?;
        let size = match kind {
            1 | 2 | 6 | 7 => 1,
            3 | 8 => 2,
            4 | 9 | 11 | 13 => 4,
            5 | 10 | 12 => 8,
            _ => return Err(format!("The DNG has a tag of an unknown type, {kind}")),
        };
        let len = size * count as usize;
        let start = if len <= 4 {
            at + 8
        } else {
            u32_at(bytes, at + 8)? as usize
        };
        let data = slice(bytes, start, len)?.to_vec();
        directory.insert(u16_at(bytes, at)?, Tag { kind, count, data });
    }
    if u32_at(bytes, offset + 2 + entries * 12)? != 0 {
        return Err("The DNG has more than one main directory".to_string());
    }
    Ok(directory)
}

/// Adds data at the end of the file, word aligned, and returns where it starts.
fn append(out: &mut Vec<u8>, data: &[u8]) -> Result<u32, String> {
    if out.len() % 2 == 1 {
        out.push(0);
    }
    let offset = u32::try_from(out.len()).map_err(|_| "The DNG is over 4 GB".to_string())?;
    out.extend_from_slice(data);
    Ok(offset)
}

fn write_directory(out: &mut Vec<u8>, directory: &Directory) -> Result<u32, String> {
    let mut entries = (directory.len() as u16).to_le_bytes().to_vec();
    for (tag, value) in directory {
        entries.extend_from_slice(&tag.to_le_bytes());
        entries.extend_from_slice(&value.kind.to_le_bytes());
        entries.extend_from_slice(&value.count.to_le_bytes());
        if value.data.len() <= 4 {
            let mut inline = [0u8; 4];
            inline[..value.data.len()].copy_from_slice(&value.data);
            entries.extend_from_slice(&inline);
        } else {
            entries.extend_from_slice(&append(out, &value.data)?.to_le_bytes());
        }
    }
    entries.extend_from_slice(&0u32.to_le_bytes());
    append(out, &entries)
}

/// Puts right the darkest samples of an exact 16-bit float JPEG XL DNG. The decoder (jxl-oxide 0.12) takes
/// the floats below 2^-14, zero among them, for ones with a leading 1, so black comes out as 2^-15. What
/// it returns down there tells which float it was. Does nothing to any other file.
pub fn correct_smallest_floats(file_bytes: &[u8], data: &mut RawImageData) {
    const NORMAL: f32 = 1.0 / 16384.0;
    let RawImageData::Float(samples) = data else {
        return;
    };
    let is_exact_jpeg_xl = slice(file_bytes, 0, 4).is_ok_and(|head| head == b"II*\0")
        && u32_at(file_bytes, 4)
            .and_then(|root| main_images(file_bytes, root as usize, 0))
            .is_ok_and(|mains| {
                matches!(mains.as_slice(), [main] if numbers(main, COMPRESSION) == [JPEG_XL]
                    && numbers(main, BITS_PER_SAMPLE) == [16; CHANNELS]
                    && main.get(&JXL_DISTANCE).is_some_and(|tag| tag.data == [0; 4]))
            });
    if is_exact_jpeg_xl {
        samples.par_iter_mut().for_each(|v| {
            if v.abs() < NORMAL {
                *v = (2.0 * v.abs() - NORMAL).copysign(*v);
            }
        });
    }
}

/// The main image's samples as stored: 16-bit integers, or the bits of 16-bit floats.
#[derive(PartialEq)]
struct Pixels {
    width: usize,
    height: usize,
    float: bool,
    samples: Vec<u16>,
}

impl Pixels {
    fn read(bytes: &[u8]) -> Result<Self, String> {
        let source = RawSource::new_from_slice(bytes);
        let mut image = rawler::get_decoder(&source)
            .and_then(|decoder| decoder.raw_image(&source, &RawDecodeParams::default(), false))
            .map_err(|e| format!("The DNG cannot be read: {e}"))?;
        correct_smallest_floats(bytes, &mut image.data);
        let (samples, float) = match image.data {
            RawImageData::Integer(samples) => (samples, false),
            RawImageData::Float(samples) => {
                let bits = samples
                    .par_iter()
                    .map(|&v| {
                        let half = f16::from_f32(v);
                        (half.to_f32() == v).then(|| half.to_bits())
                    })
                    .collect::<Option<_>>()
                    .ok_or("The DNG's samples are not 16-bit floats")?;
                (bits, true)
            }
        };
        if image.cpp != CHANNELS || samples.len() != image.width * image.height * CHANNELS {
            return Err("The DNG's main image is not a plain RGB image".to_string());
        }
        Ok(Pixels {
            width: image.width,
            height: image.height,
            float,
            samples,
        })
    }

    fn tile(&self, tile_x: usize, tile_y: usize) -> Result<Vec<u8>, String> {
        let mut tile = Vec::with_capacity(TILE_SIZE * TILE_SIZE * CHANNELS);
        for ty in 0..TILE_SIZE {
            let y = (tile_y * TILE_SIZE + ty).min(self.height - 1);
            for tx in 0..TILE_SIZE {
                let x = (tile_x * TILE_SIZE + tx).min(self.width - 1);
                let at = (y * self.width + x) * CHANNELS;
                tile.extend_from_slice(&self.samples[at..at + CHANNELS]);
            }
        }
        dng_jxl::encode_exact_bits(&tile, TILE_SIZE as u32, self.float)
    }

    fn tiles(&self) -> Result<Vec<Vec<u8>>, String> {
        let across = self.width.div_ceil(TILE_SIZE);
        let down = self.height.div_ceil(TILE_SIZE);
        (0..across * down)
            .into_par_iter()
            .map(|i| self.tile(i % across, i / across))
            .collect()
    }
}

fn is_main_image(directory: &Directory) -> bool {
    numbers(directory, PHOTOMETRIC) == [LINEAR_RAW]
        && matches!(numbers(directory, SUBFILE_TYPE)[..], [] | [0])
}

/// The main images among a directory and those it points to.
fn main_images(bytes: &[u8], offset: usize, depth: usize) -> Result<Vec<Directory>, String> {
    if depth > 4 {
        return Err("The DNG's directories go in circles".to_string());
    }
    let directory = read_directory(bytes, offset)?;
    let mut found = Vec::new();
    for tag in DIRECTORIES {
        for sub in numbers(&directory, tag) {
            found.extend(main_images(bytes, sub as usize, depth + 1)?);
        }
    }
    if is_main_image(&directory) {
        found.push(directory);
    }
    Ok(found)
}

/// Copies a directory and all it points to, with the main image's data replaced by `tiles`.
fn copy_directory(
    bytes: &[u8],
    offset: usize,
    tiles: &[Vec<u8>],
    out: &mut Vec<u8>,
) -> Result<u32, String> {
    let mut directory = read_directory(bytes, offset)?;
    if is_main_image(&directory) {
        let offsets = tiles
            .iter()
            .map(|tile| append(out, tile))
            .collect::<Result<Vec<_>, _>>()?;
        let counts: Vec<u32> = tiles.iter().map(|tile| tile.len() as u32).collect();
        for tag in [STRIPS.0, STRIPS.1, ROWS_PER_STRIP, PREDICTOR] {
            directory.remove(&tag);
        }
        directory.insert(
            COMPRESSION,
            Tag {
                kind: SHORT,
                count: 1,
                data: (JPEG_XL as u16).to_le_bytes().to_vec(),
            },
        );
        directory.insert(TILE_WIDTH, Tag::longs(&[TILE_SIZE as u32]));
        directory.insert(TILE_HEIGHT, Tag::longs(&[TILE_SIZE as u32]));
        directory.insert(TILES.0, Tag::longs(&offsets));
        directory.insert(TILES.1, Tag::longs(&counts));
        directory.insert(
            JXL_DISTANCE,
            Tag {
                kind: FLOAT,
                count: 1,
                data: 0f32.to_le_bytes().to_vec(),
            },
        );
        directory.insert(JXL_EFFORT, Tag::longs(&[u32::from(dng_jxl::EFFORT)]));
    } else {
        for (offsets, counts) in [STRIPS, TILES, JPEG_STREAM] {
            let starts = numbers(&directory, offsets);
            if starts.is_empty() {
                continue;
            }
            let sizes = numbers(&directory, counts);
            if sizes.len() != starts.len() {
                return Err("The DNG has a preview without a size".to_string());
            }
            let moved = starts
                .iter()
                .zip(&sizes)
                .map(|(&start, &size)| append(out, slice(bytes, start as usize, size as usize)?))
                .collect::<Result<Vec<_>, _>>()?;
            directory.insert(offsets, Tag::longs(&moved));
        }
    }
    for tag in DIRECTORIES {
        let subs = numbers(&directory, tag);
        if !subs.is_empty() {
            let moved = subs
                .iter()
                .map(|&sub| copy_directory(bytes, sub as usize, tiles, out))
                .collect::<Result<Vec<_>, _>>()?;
            directory.insert(tag, Tag::longs(&moved));
        }
    }
    for tag in [DNG_VERSION, DNG_BACKWARD_VERSION] {
        if let Some(version) = directory.get_mut(&tag) {
            version.data = VERSION.to_vec();
        }
    }
    write_directory(out, &directory)
}

/// The DNG with its main image as exact JPEG XL, read back and compared with the original sample by
/// sample. None when it is JPEG XL already or would not get smaller.
pub fn recompress(bytes: &[u8]) -> Result<Option<Vec<u8>>, String> {
    if slice(bytes, 0, 4)? != b"II*\0" {
        return Err("Not a little-endian DNG".to_string());
    }
    let root = u32_at(bytes, 4)? as usize;
    let mains = main_images(bytes, root, 0)?;
    let [main] = mains.as_slice() else {
        return Err("Not a linear DNG with one main image".to_string());
    };
    if numbers(main, COMPRESSION) == [JPEG_XL] {
        return Ok(None);
    }
    if numbers(main, BITS_PER_SAMPLE) != [16; CHANNELS]
        || numbers(main, SAMPLES_PER_PIXEL) != [CHANNELS as u32]
        || INTERLEAVING.iter().any(|tag| main.contains_key(tag))
    {
        return Err("The DNG's main image is not a plain 16-bit RGB image".to_string());
    }

    let pixels = Pixels::read(bytes)?;
    if numbers(main, WIDTH) != [pixels.width as u32]
        || numbers(main, HEIGHT) != [pixels.height as u32]
    {
        return Err("The DNG's main image has another size than its tags tell".to_string());
    }
    let mut out = b"II*\0\0\0\0\0".to_vec();
    let root = copy_directory(bytes, root, &pixels.tiles()?, &mut out)?;
    out[4..8].copy_from_slice(&root.to_le_bytes());
    if out.len() >= bytes.len() {
        return Ok(None);
    }
    if Pixels::read(&out)? != pixels {
        return Err("The compressed DNG does not hold the same pixels".to_string());
    }
    Ok(Some(out))
}

/// Replaces a DNG file by its recompressed self, with the same modification time, and returns its size
/// before and after; None when there was nothing to gain. The file is only touched once the new one is
/// complete and checked: on any error it is still the original.
pub fn recompress_file(path: &Path) -> Result<Option<(u64, u64)>, String> {
    let failed = |what: &str, e: std::io::Error| format!("{what} '{}': {e}", path.display());
    let bytes = std::fs::read(path).map_err(|e| failed("Could not read", e))?;
    let modified = path
        .metadata()
        .and_then(|meta| meta.modified())
        .map_err(|e| failed("Could not read", e))?;
    let Some(smaller) = recompress(&bytes)? else {
        return Ok(None);
    };

    let folder = path.parent().unwrap_or(Path::new("."));
    let mut file = tempfile::Builder::new()
        .prefix(".rapiderraw-")
        .suffix(".tmp")
        .tempfile_in(folder)
        .map_err(|e| failed("Could not write next to", e))?;
    std::io::Write::write_all(&mut file, &smaller)
        .and_then(|()| file.as_file().set_modified(modified))
        .and_then(|()| file.as_file().sync_all())
        .map_err(|e| failed("Could not write next to", e))?;
    let mut attempt = 1;
    loop {
        match file.persist(path) {
            Ok(_) => return Ok(Some((bytes.len() as u64, smaller.len() as u64))),
            Err(e) if attempt < REPLACE_ATTEMPTS => {
                file = e.file;
                attempt += 1;
                std::thread::sleep(REPLACE_WAIT);
            }
            Err(e) => return Err(failed("Could not replace", e.error)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tag(kind: u16, count: u32, data: &[u8]) -> Tag {
        Tag {
            kind,
            count,
            data: data.to_vec(),
        }
    }

    fn shorts(values: &[u16]) -> Tag {
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        tag(SHORT, values.len() as u32, &data)
    }

    const PREVIEW: [u8; 12] = [9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 12];
    const NOTES: &[u8] = b"Adobe\0MakN some notes of the camera";

    /// A DNG built as PhotoLab does: a preview in the main directory, the photo in a sub-directory.
    fn photolab_dng(width: u32, height: u32) -> Vec<u8> {
        let samples: Vec<u16> = (0..width * height * 3)
            .map(|i| ((i / 3 % width) * 150 + i % 7 + (i % 3) * 9000) as u16)
            .collect();
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let photo: Vec<u8> = samples.iter().flat_map(|v| v.to_le_bytes()).collect();
        let strip = append(&mut out, &photo).unwrap();
        let photo = Directory::from([
            (SUBFILE_TYPE, Tag::longs(&[0])),
            (WIDTH, Tag::longs(&[width])),
            (HEIGHT, Tag::longs(&[height])),
            (BITS_PER_SAMPLE, shorts(&[16; 3])),
            (COMPRESSION, shorts(&[1])),
            (PHOTOMETRIC, shorts(&[LINEAR_RAW as u16])),
            (STRIPS.0, Tag::longs(&[strip])),
            (SAMPLES_PER_PIXEL, shorts(&[3])),
            (ROWS_PER_STRIP, Tag::longs(&[height])),
            (STRIPS.1, Tag::longs(&[photo.len() as u32])),
            (284, shorts(&[1])),
            (50717, shorts(&[65535; 3])),
        ]);
        let photo = write_directory(&mut out, &photo).unwrap();
        let exif = Directory::from([(37500, tag(7, NOTES.len() as u32, NOTES))]);
        let exif = write_directory(&mut out, &exif).unwrap();
        let preview = append(&mut out, &PREVIEW).unwrap();
        let matrix: Vec<u8> = [1i32, 0, 0, 0, 1, 0, 0, 0, 1]
            .iter()
            .flat_map(|v| [v.to_le_bytes(), 1i32.to_le_bytes()].concat())
            .collect();
        let root = Directory::from([
            (SUBFILE_TYPE, Tag::longs(&[1])),
            (WIDTH, Tag::longs(&[2])),
            (HEIGHT, Tag::longs(&[2])),
            (BITS_PER_SAMPLE, shorts(&[8; 3])),
            (COMPRESSION, shorts(&[1])),
            (PHOTOMETRIC, shorts(&[2])),
            (271, tag(2, 6, b"NIKON\0")),
            (272, tag(2, 11, b"NIKON Z6_3\0")),
            (STRIPS.0, Tag::longs(&[preview])),
            (SAMPLES_PER_PIXEL, shorts(&[3])),
            (ROWS_PER_STRIP, Tag::longs(&[2])),
            (STRIPS.1, Tag::longs(&[PREVIEW.len() as u32])),
            (305, tag(2, 19, b"DxO PhotoLab 8.7.1\0")),
            (330, Tag::longs(&[photo])),
            (34665, Tag::longs(&[exif])),
            (DNG_VERSION, tag(BYTE, 4, &[1, 4, 0, 0])),
            (DNG_BACKWARD_VERSION, tag(BYTE, 4, &[1, 1, 0, 0])),
            (50721, tag(10, 9, &matrix)),
        ]);
        let root = write_directory(&mut out, &root).unwrap();
        out[4..8].copy_from_slice(&root.to_le_bytes());
        out
    }

    #[test]
    fn the_photo_gets_smaller_and_nothing_else_changes() {
        let original = photolab_dng(300, 270);
        let smaller = recompress(&original).unwrap().expect("there is a gain");
        assert!(smaller.len() < original.len() / 2);
        let (before, after) = (
            Pixels::read(&original).unwrap(),
            Pixels::read(&smaller).unwrap(),
        );
        assert!(!after.float && before == after);

        let root = |bytes: &[u8]| {
            let at = u32_at(bytes, 4).unwrap() as usize;
            read_directory(bytes, at).unwrap()
        };
        let (old, new) = (root(&original), root(&smaller));
        assert!(old.keys().eq(new.keys()));
        for (id, value) in &old {
            if ![STRIPS.0, 330, 34665, DNG_VERSION, DNG_BACKWARD_VERSION].contains(id) {
                assert_eq!(new[id].data, value.data, "tag {id}");
            }
        }
        assert_eq!(new[&DNG_BACKWARD_VERSION].data, VERSION);
        let preview = numbers(&new, STRIPS.0)[0] as usize;
        assert_eq!(smaller[preview..preview + PREVIEW.len()], PREVIEW);
        let exif = read_directory(&smaller, numbers(&new, 34665)[0] as usize).unwrap();
        assert_eq!(exif[&37500].data, NOTES);

        assert!(recompress(&smaller).unwrap().is_none(), "it is done once");
    }

    #[test]
    fn a_file_is_replaced_whole_or_left_alone() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a_DxO.dng");
        std::fs::write(&path, photolab_dng(300, 270)).unwrap();
        let modified = path.metadata().unwrap().modified().unwrap();
        let (before, after) = recompress_file(&path).unwrap().unwrap();
        assert!(after < before);
        assert_eq!(path.metadata().unwrap().len(), after);
        assert_eq!(path.metadata().unwrap().modified().unwrap(), modified);
        assert!(recompress_file(&path).unwrap().is_none());

        let broken = dir.path().join("b_DxO.dng");
        let cut = &photolab_dng(300, 270)[..5000];
        std::fs::write(&broken, cut).unwrap();
        assert!(recompress_file(&broken).is_err());
        assert_eq!(std::fs::read(&broken).unwrap(), cut);
        let left = std::fs::read_dir(dir.path()).unwrap().count();
        assert_eq!(left, 2, "no temporary file stays behind");
    }

    #[test]
    fn an_older_export_keeps_its_float_samples() {
        let picture =
            image::DynamicImage::ImageRgb32F(image::Rgb32FImage::from_fn(300, 200, |x, y| {
                match x {
                    // black, and the darkest greys a 16-bit float holds
                    0..40 => image::Rgb([0.0; 3]),
                    40..80 => image::Rgb([y as f32 * 1e-6, x as f32 * 1e-7, 3e-5]),
                    _ => image::Rgb([x as f32 / 299.0, y as f32 / 199.0, 0.2]),
                }
            }));
        let original = crate::export::encode::encode_rendered_dng(
            &picture,
            crate::render::color_space::OutputColorSpace::Srgb,
            None,
            crate::merge::dng::DngCompression::Deflate,
        )
        .unwrap();
        // so smooth a picture may not gain; what matters is that it is read and written exactly
        let pixels = Pixels::read(&original).unwrap();
        assert!(pixels.float && pixels.samples.contains(&0));
        assert!(pixels.samples.iter().any(|bits| (1..0x400).contains(bits)));
        let mut out = b"II*\0\0\0\0\0".to_vec();
        let root = u32_at(&original, 4).unwrap() as usize;
        let root = copy_directory(&original, root, &pixels.tiles().unwrap(), &mut out).unwrap();
        out[4..8].copy_from_slice(&root.to_le_bytes());
        assert!(Pixels::read(&out).unwrap() == pixels);
        assert!(crate::merge::dng::is_finished_dng(&out));
    }

    /// RAPIDRAW_DNG_IN=photo.dng RAPIDRAW_DNG_OUT=smaller.dng
    #[test]
    #[ignore = "needs a DNG file"]
    fn a_real_file_gets_smaller() {
        let original = std::fs::read(std::env::var_os("RAPIDRAW_DNG_IN").unwrap()).unwrap();
        let started = std::time::Instant::now();
        let smaller = recompress(&original).unwrap().expect("there is a gain");
        println!(
            "{} to {} bytes in {:.1}s",
            original.len(),
            smaller.len(),
            started.elapsed().as_secs_f32()
        );
        std::fs::write(std::env::var_os("RAPIDRAW_DNG_OUT").unwrap(), smaller).unwrap();
    }
}
