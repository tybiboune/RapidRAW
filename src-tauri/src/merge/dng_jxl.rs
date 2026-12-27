//! The JPEG XL tiles of a linear DNG (DNG 1.7): 16-bit float samples, exact or lossy, as Adobe's own
//! DNG software writes them.
//!
//! The encoder has no 16-bit float layout. JPEG XL keeps lossless float samples as the integers their
//! bits spell, so an exact tile is encoded as 16-bit integers and its header then says float. A lossy
//! tile is encoded from 32-bit floats, and its header is made to say 16-bit float too: Adobe's
//! software refuses a tile whose depth is not the one of the DNG's own tags.
//!
//! Every tile is read back with the decoder that RapiderRaw opens DNGs with. That decoder (jxl-modular
//! 0.11.3) misreads a valid tile now and then: one whose decision tree is a plain table over the previous
//! channel. Such a tile is encoded again at another effort, which gives it another tree.

use half::f16;
use jxl_encoder::bit_writer::BitWriter;
use jxl_encoder::headers::file_header::{BitDepth, FileHeader};
use jxl_encoder::{ColorEncoding, LosslessConfig, LossyConfig, PixelLayout, RenderingIntent};
use jxl_oxide::{JxlImage, Render};

/// The effort of both modes. Exact tiles add tree learning, a tenth smaller for a few times the time;
/// the encoder's higher efforts gain well under a percent more for three times that.
pub const EFFORT: u8 = 5;
/// The efforts for a tile that did not read back at the first one.
const OTHER_EFFORTS: [u8; 2] = [4, 7];
pub const LOSSY_DISTANCE: f32 = 0.5;
/// Lossy samples are stored this many times larger. JPEG XL spends its bits for a screen, where one is
/// white and the shadows hardly show; a raw developer brightens them, and up here they keep the same
/// relative precision as the rest. Sixteen times white still fits a 16-bit float.
pub const LOSSY_SCALE: u16 = 4096;

fn header(
    size: u32,
    bit_depth: BitDepth,
    color: &ColorEncoding,
    lossy: bool,
) -> Result<Vec<u8>, String> {
    let mut header = if lossy {
        FileHeader::new_rgb_lossy(size, size)
    } else {
        FileHeader::new_rgb(size, size)
    };
    header.metadata.bit_depth = bit_depth;
    header.metadata.color_encoding = color.clone();
    let mut writer = BitWriter::new();
    header
        .write(&mut writer)
        .map_err(|e| format!("Failed to write the JPEG XL header: {}", e))?;
    writer.zero_pad_to_byte();
    Ok(writer.finish())
}

/// The tile with its header saying 16-bit float. The image data after the header starts on a byte.
fn as_half_float(
    tile: &[u8],
    size: u32,
    written: BitDepth,
    color: &ColorEncoding,
    lossy: bool,
) -> Result<Vec<u8>, String> {
    let image = tile
        .strip_prefix(header(size, written, color, lossy)?.as_slice())
        .ok_or("The JPEG XL encoder wrote an unexpected header")?;
    let mut out = header(size, BitDepth::float16(), color, lossy)?;
    out.extend_from_slice(image);
    Ok(out)
}

/// An exact tile of `size` by `size` RGB pixels.
pub fn encode_exact(samples: &[f32], size: u32) -> Result<Vec<u8>, String> {
    let bits: Vec<u16> = samples
        .iter()
        .map(|&v| f16::from_f32(v.min(f16::MAX.to_f32())).to_bits())
        .collect();
    encode_exact_bits(&bits, size, true)
}

/// An exact tile of 16-bit samples: integers, or the bits of 16-bit floats. The encoder's 16-bit
/// tiles only decode up to 256 pixels a side, one JPEG XL group.
pub fn encode_exact_bits(bits: &[u16], size: u32, float: bool) -> Result<Vec<u8>, String> {
    let color = ColorEncoding::linear_srgb();
    // without tree learning a tile is larger, but there is no tree to misread
    let settings = std::iter::once(EFFORT)
        .chain(OTHER_EFFORTS)
        .map(|effort| (effort, true))
        .chain(std::iter::once((EFFORT, false)));
    for (effort, tree_learning) in settings {
        let tile = LosslessConfig::new()
            .with_effort(effort)
            .with_tree_learning(tree_learning)
            .with_threads(1)
            .encode_request(size, size, PixelLayout::Rgb16)
            .with_color_encoding(color.clone())
            .encode(bytemuck::cast_slice(bits))
            .map_err(|e| format!("Failed to compress DNG data: {}", e))?;
        if !reads_back_as(&tile, bits) {
            continue;
        }
        return if float {
            as_half_float(&tile, size, BitDepth::uint16(), &color, false)
        } else {
            Ok(tile)
        };
    }
    Err("Failed to compress DNG data: a tile does not read back".to_string())
}

fn render(tile: &[u8]) -> Option<Render> {
    JxlImage::builder()
        .force_wide_buffers(true)
        .read(tile)
        .ok()?
        .render_frame(0)
        .ok()
}

fn reads_back_as(tile: &[u8], bits: &[u16]) -> bool {
    render(tile).is_some_and(|frame| {
        let mut read = vec![0u16; bits.len()];
        frame.stream_no_alpha().write_to_buffer(&mut read) == bits.len() && read == bits
    })
}

/// A lossy tile of `size` by `size` RGB pixels, its samples multiplied by `LOSSY_SCALE`.
pub fn encode_lossy(samples: &[f32], size: u32) -> Result<Vec<u8>, String> {
    // the intent the encoder writes for its lossy images
    let color = ColorEncoding {
        rendering_intent: RenderingIntent::Relative,
        ..ColorEncoding::linear_srgb()
    };
    let scaled: Vec<f32> = samples
        .iter()
        .map(|&v| (v * f32::from(LOSSY_SCALE)).min(f16::MAX.to_f32()))
        .collect();
    for effort in std::iter::once(EFFORT).chain(OTHER_EFFORTS) {
        let tile = LossyConfig::new(LOSSY_DISTANCE)
            .with_effort(effort)
            .with_threads(1)
            .encode_request(size, size, PixelLayout::RgbLinearF32)
            .with_color_encoding(color.clone())
            .encode(bytemuck::cast_slice(&scaled))
            .map_err(|e| format!("Failed to compress DNG data: {}", e))?;
        let tile = as_half_float(&tile, size, BitDepth::uint8(), &color, true)?;
        if render(&tile).is_some() {
            return Ok(tile);
        }
    }
    Err("Failed to compress DNG data: a tile does not read back".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Channels that follow each other closely, with noise: what makes the encoder learn trees over the
    /// previous channel.
    #[test]
    fn every_exact_tile_reads_back() {
        let size = 256u32;
        let mut seed = 1u32;
        let mut noise = |range: u32| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            (seed >> 16) % range
        };
        for strength in [1, 40, 900] {
            let bits: Vec<u16> = (0..size * size)
                .flat_map(|i| {
                    let light = 9000 + (i % size) * 60 + (i / size) * 20 + noise(strength);
                    [light, light / 2 + noise(strength), light / 3]
                })
                .map(|v| v as u16)
                .collect();
            let tile = encode_exact_bits(&bits, size, false).unwrap();
            assert!(reads_back_as(&tile, &bits));
            assert!(tile.len() < bits.len() * 2);
            assert!(!reads_back_as(&tile[..tile.len() / 2], &bits));
        }
    }
}
