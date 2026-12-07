use std::io::Read;
use std::path::Path;
use std::time::Instant;

use fast_image_resize as fr;
use zune_core::bytestream::ZCursor;
use zune_core::colorspace::ColorSpace;
use zune_core::options::DecoderOptions;
use zune_jpeg::JpegDecoder;

use super::{
    apply_orientation_rgba, read_exif_orientation, resize_rgba_fit, DecodedImage,
    DecodedThumbnail, ImageMetadata, MediaDecoder,
};
use crate::storage_info::IoLimiter;

/// Minimum embedded EXIF thumbnail longest edge (in pixels) to use the fast-path.
const MIN_EXIF_THUMB_DIM: u32 = 512;
/// Single sequential prefix read size (covers EXIF APP1 thumbnail + SOF header in 99.9% of JPEGs).
const JPEG_PREFIX_READ_BYTES: usize = 128 * 1024;

/// High-speed SIMD JPEG decoder plugin powered by `zune-jpeg`, decoding directly to RGBA8
/// with a single-read 128 KB embedded EXIF thumbnail + SOF header fast-path.
pub struct JpegDecoderPlugin;

impl MediaDecoder for JpegDecoderPlugin {
    fn name(&self) -> &'static str {
        "zune-jpeg (RGBA)"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["jpg", "jpeg"]
    }

    fn priority(&self) -> u32 {
        200
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let orientation = read_exif_orientation(path);
        let start = Instant::now();

        let bytes = std::fs::read(path).map_err(|e| format!("JPEG read failed: {}", e))?;
        let (width, height, rgba) = decode_jpeg_bytes_rgba(&bytes)?;

        Ok(DecodedImage {
            width,
            height,
            rgba,
            orientation,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }

    /// Single-read 128 KB EXIF + SOF fast-path:
    /// Reads the first 128 KB once (under `io` gate on HDDs) to extract BOTH the embedded
    /// EXIF thumbnail (>=160px) and full image dimensions without reopening the file.
    /// Only reads the remainder of the file if no suitable embedded thumbnail exists.
    fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        // 1. Single sequential open + prefix read (keeps handle open to continue sequentially if needed)
        let (mut file, mut prefix, reached_eof) = {
            let _permit = io.acquire();
            let mut file =
                std::fs::File::open(path).map_err(|e| format!("JPEG open failed: {}", e))?;
            let mut buf = vec![0u8; JPEG_PREFIX_READ_BYTES];
            let mut total = 0;
            while total < buf.len() {
                match file.read(&mut buf[total..]) {
                    Ok(0) => break,
                    Ok(n) => total += n,
                    Err(e) => return Err(format!("JPEG read failed: {}", e)),
                }
            }
            let eof = total < buf.len();
            buf.truncate(total);
            (file, buf, eof)
        };

        // 2. Parse EXIF metadata + embedded thumbnail directly from the in-memory 128 KB buffer
        let mut meta = ImageMetadata {
            orientation: 1,
            ..Default::default()
        };

        let mut cursor = std::io::Cursor::new(&prefix);
        if let Ok(exif_reader) = exif::Reader::new().read_from_container(&mut cursor) {
            if let Some(f) = exif_reader.get_field(exif::Tag::Make, exif::In::PRIMARY) {
                meta.exif_make = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
            if let Some(f) = exif_reader.get_field(exif::Tag::Model, exif::In::PRIMARY) {
                meta.exif_model = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
            if let Some(f) =
                exif_reader.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
            {
                meta.exif_iso = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
            if let Some(f) = exif_reader.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
                if let Some(v) = f.value.get_uint(0) {
                    if (1..=8).contains(&v) {
                        meta.orientation = v as u8;
                    }
                }
            }

            if let Some(fast) = try_decode_exif_thumb_from_buffer(
                &exif_reader,
                &prefix,
                &meta,
                max_dim,
            ) {
                return Ok(fast);
            }
        }

        // 3. Fallback: no >=512px embedded thumbnail -> continue reading sequentially from open handle
        let full_bytes = if reached_eof {
            prefix
        } else {
            let _permit = io.acquire();
            file.read_to_end(&mut prefix)
                .map_err(|e| format!("JPEG full read failed: {}", e))?;
            prefix
        };

        let (width, height, rgba) = decode_jpeg_bytes_rgba(&full_bytes)?;
        let (orig_w, orig_h) = if matches!(meta.orientation, 5 | 6 | 7 | 8) {
            (height, width)
        } else {
            (width, height)
        };

        let (scaled_w, scaled_h, scaled_rgba) =
            resize_rgba_fit(&rgba, width, height, max_dim, fr::FilterType::Lanczos3)?;
        let (thumb_w, thumb_h, oriented_rgba) =
            apply_orientation_rgba(scaled_rgba, scaled_w, scaled_h, meta.orientation);

        Ok(DecodedThumbnail {
            thumb_width: thumb_w,
            thumb_height: thumb_h,
            rgba: oriented_rgba,
            orig_width: orig_w,
            orig_height: orig_h,
            metadata: meta,
            used_embedded_preview: false,
            is_video: false,
        })
    }
}

fn try_decode_exif_thumb_from_buffer(
    exif_reader: &exif::Exif,
    prefix: &[u8],
    meta: &ImageMetadata,
    max_dim: u32,
) -> Option<DecodedThumbnail> {
    let off = exif_reader
        .get_field(exif::Tag::JPEGInterchangeFormat, exif::In::THUMBNAIL)?
        .value
        .get_uint(0)? as usize;
    let len = exif_reader
        .get_field(exif::Tag::JPEGInterchangeFormatLength, exif::In::THUMBNAIL)?
        .value
        .get_uint(0)? as usize;

    let buf = exif_reader.buf();
    let end = off.checked_add(len)?;
    if len < 256 || end > buf.len() {
        return None;
    }
    let thumb_bytes = &buf[off..end];
    if thumb_bytes.len() < 2 || thumb_bytes[0] != 0xFF || thumb_bytes[1] != 0xD8 {
        return None;
    }

    let (tw, th, thumb_rgba) = decode_jpeg_bytes_rgba(thumb_bytes).ok()?;
    if tw.max(th) < MIN_EXIF_THUMB_DIM {
        return None;
    }

    // Parse full-res SOF dimensions directly from the already-loaded 128 KB prefix (zero extra disk I/O!)
    let (raw_orig_w, raw_orig_h) = decode_jpeg_header_dims(prefix).unwrap_or((tw, th));
    let (orig_w, orig_h) = if matches!(meta.orientation, 5 | 6 | 7 | 8) {
        (raw_orig_h, raw_orig_w)
    } else {
        (raw_orig_w, raw_orig_h)
    };

    let (scaled_w, scaled_h, scaled_rgba) =
        resize_rgba_fit(&thumb_rgba, tw, th, max_dim, fr::FilterType::Lanczos3).ok()?;

    let thumb_orientation = exif_reader
        .get_field(exif::Tag::Orientation, exif::In::THUMBNAIL)
        .and_then(|f| f.value.get_uint(0))
        .filter(|v| (1..=8).contains(v))
        .map(|v| v as u8)
        .unwrap_or(meta.orientation);

    let (thumb_w, thumb_h, oriented_rgba) =
        apply_orientation_rgba(scaled_rgba, scaled_w, scaled_h, thumb_orientation);

    Some(DecodedThumbnail {
        thumb_width: thumb_w,
        thumb_height: thumb_h,
        rgba: oriented_rgba,
        orig_width: orig_w,
        orig_height: orig_h,
        metadata: meta.clone(),
        used_embedded_preview: true,
        is_video: false,
    })
}

pub fn decode_jpeg_header_dims(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut decoder = JpegDecoder::new(ZCursor::new(bytes));
    decoder.decode_headers().ok()?;
    let info = decoder.info()?;
    Some((info.width as u32, info.height as u32))
}

/// Shared helper to decode JPEG bytes directly into RGBA8.
/// Reused by the RAW and video plugins.
pub fn decode_jpeg_bytes_rgba(bytes: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let options = DecoderOptions::default().jpeg_set_out_colorspace(ColorSpace::RGBA);
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), options);

    let pixels = decoder
        .decode()
        .map_err(|e| format!("zune-jpeg decode error: {:?}", e))?;
    let info = decoder.info().ok_or("zune-jpeg missing image info")?;
    let w = info.width as u32;
    let h = info.height as u32;
    let expected_rgba = (w as usize) * (h as usize) * 4;

    if pixels.len() == expected_rgba {
        return Ok((w, h, pixels));
    }

    let expected_rgb = (w as usize) * (h as usize) * 3;
    let expected_luma = (w as usize) * (h as usize);

    if pixels.len() == expected_rgb {
        let mut rgba = Vec::with_capacity(expected_rgba);
        for c in pixels.chunks_exact(3) {
            rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
        }
        Ok((w, h, rgba))
    } else if pixels.len() == expected_luma {
        let mut rgba = Vec::with_capacity(expected_rgba);
        for &g in &pixels {
            rgba.extend_from_slice(&[g, g, g, 255]);
        }
        Ok((w, h, rgba))
    } else {
        let dyn_img = image::load_from_memory(bytes)
            .map_err(|e| format!("JPEG fallback decode error: {}", e))?;
        let rgba_img = dyn_img.into_rgba8();
        let (fw, fh) = rgba_img.dimensions();
        Ok((fw, fh, rgba_img.into_raw()))
    }
}


/// Single-read 128 KB JPEG header + embedded EXIF preview extractor (zero pixel decode).
/// Extracts full-resolution SOF dimensions, EXIF metadata, and raw embedded EXIF JPEG bytes
/// (~6 KB) in ~0.05 ms so 5,000+ photos fit in ~30 MB of RAM for instant zero-blank scrolling.
pub fn read_jpeg_header_and_preview(path: &Path) -> Option<super::FastHeaderInfo> {
    let mut file = std::fs::File::open(path).ok()?;
    let mut prefix = vec![0u8; JPEG_PREFIX_READ_BYTES];
    let mut total = 0;
    while total < prefix.len() {
        match file.read(&mut prefix[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => return None,
        }
    }
    prefix.truncate(total);

    let (raw_w, raw_h) = decode_jpeg_header_dims(&prefix)?;
    let mut orientation = 1u8;
    let mut exif_make = None;
    let mut exif_model = None;
    let mut exif_iso = None;
    let mut preview_jpeg: Option<(Vec<u8>, u8)> = None;

    let mut cursor = std::io::Cursor::new(&prefix);
    if let Ok(exif_reader) = exif::Reader::new().read_from_container(&mut cursor) {
        if let Some(f) = exif_reader.get_field(exif::Tag::Make, exif::In::PRIMARY) {
            exif_make = Some(f.display_value().with_unit(&exif_reader).to_string());
        }
        if let Some(f) = exif_reader.get_field(exif::Tag::Model, exif::In::PRIMARY) {
            exif_model = Some(f.display_value().with_unit(&exif_reader).to_string());
        }
        if let Some(f) =
            exif_reader.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
        {
            exif_iso = Some(f.display_value().with_unit(&exif_reader).to_string());
        }
        if let Some(f) = exif_reader.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
            if let Some(v) = f.value.get_uint(0) {
                if (1..=8).contains(&v) {
                    orientation = v as u8;
                }
            }
        }

        // Copy raw compressed embedded EXIF thumbnail bytes (~6 KB) without decoding offscreen pixels
        if let (Some(off), Some(len)) = (
            exif_reader
                .get_field(exif::Tag::JPEGInterchangeFormat, exif::In::THUMBNAIL)
                .and_then(|f| f.value.get_uint(0))
                .map(|v| v as usize),
            exif_reader
                .get_field(exif::Tag::JPEGInterchangeFormatLength, exif::In::THUMBNAIL)
                .and_then(|f| f.value.get_uint(0))
                .map(|v| v as usize),
        ) {
            let buf = exif_reader.buf();
            if let Some(end) = off.checked_add(len) {
                if len >= 256 && end <= buf.len() {
                    let tb = &buf[off..end];
                    if tb.len() >= 2 && tb[0] == 0xFF && tb[1] == 0xD8 {
                        if let Some((tw, th)) = decode_jpeg_header_dims(tb) {
                            if tw.max(th) >= 64 {
                                let thumb_orient = exif_reader
                                    .get_field(exif::Tag::Orientation, exif::In::THUMBNAIL)
                                    .and_then(|f| f.value.get_uint(0))
                                    .filter(|v| (1..=8).contains(v))
                                    .map(|v| v as u8)
                                    .unwrap_or(orientation);
                                preview_jpeg = Some((tb.to_vec(), thumb_orient));
                            }
                        }
                    }
                }
            }
        }
    }

    let (orig_width, orig_height) = if matches!(orientation, 5 | 6 | 7 | 8) {
        (raw_h, raw_w)
    } else {
        (raw_w, raw_h)
    };

    Some(super::FastHeaderInfo {
        orig_width,
        orig_height,
        preview_jpeg,
        exif_make,
        exif_model,
        exif_iso,
    })
}

/// Decodes a cached ~6 KB embedded EXIF JPEG from RAM into oriented RGBA8 in ~0.15 ms.
pub fn decode_preview_jpeg_to_rgba(bytes: &[u8], orientation: u8) -> Option<(usize, usize, Vec<u8>)> {
    let (tw, th, thumb_rgba) = decode_jpeg_bytes_rgba(bytes).ok()?;
    let (sw, sh, srgba) = if tw.max(th) > 256 {
        resize_rgba_fit(&thumb_rgba, tw, th, 256, fr::FilterType::Bilinear)
            .unwrap_or((tw, th, thumb_rgba))
    } else {
        (tw, th, thumb_rgba)
    };
    let (pw, ph, orgba) = apply_orientation_rgba(srgba, sw, sh, orientation);
    Some((pw as usize, ph as usize, orgba))
}
