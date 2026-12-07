use std::path::Path;
use std::time::Instant;

use fast_image_resize as fr;

use crate::storage_info::IoLimiter;

use super::jpeg::{decode_jpeg_bytes_rgba, decode_jpeg_header_dims};
use super::{
    apply_orientation_rgba, read_exif_metadata, resize_rgba_fit, DecodedImage, DecodedThumbnail,
    ImageMetadata, MediaDecoder,
};

/// Pure-Rust Camera RAW embedded-preview decoder plugin.
///
/// Supports Canon `.CR3` (ISOBMFF `PRVW` / `THMB` / `CMT1` / `mdat` full-res JPEG),
/// Fujifilm `.RAF` (direct header offset), and TIFF-based RAWs (`.CR2`, `.NEF`, `.ARW`,
/// `.DNG`, `.ORF`, `.RW2`, `.PEF`, `.SRW`) by extracting embedded full-res JPEG previews
/// in milliseconds and decoding them directly via `zune-jpeg` RGBA SIMD.
pub struct RawDecoderPlugin;

impl MediaDecoder for RawDecoderPlugin {
    fn name(&self) -> &'static str {
        "raw-preview (zune-jpeg)"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &[
            "cr3", "cr2", "nef", "nrw", "arw", "dng", "raf", "orf", "rw2", "pef", "srw",
        ]
    }

    fn priority(&self) -> u32 {
        220
    }

    fn read_metadata(&self, path: &Path) -> ImageMetadata {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if ext == "cr3" {
            if let Ok(bytes) = std::fs::read(path) {
                return extract_cr3_metadata(&bytes);
            }
        }
        read_exif_metadata(path)
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let start = Instant::now();
        let bytes = std::fs::read(path).map_err(|e| format!("RAW read failed: {}", e))?;

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let orientation = if ext == "cr3" {
            extract_cr3_metadata(&bytes).orientation
        } else {
            read_exif_metadata(path).orientation
        };

        let preview = select_raw_jpeg(&bytes, &ext, false)
            .ok_or_else(|| format!("No embedded JPEG preview found in {:?}", path))?;

        let (width, height, rgba) = decode_jpeg_bytes_rgba(preview)?;

        Ok(DecodedImage {
            width,
            height,
            rgba,
            orientation,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }

    /// Ultra-fast RAW thumbnailing: selects the smallest embedded preview >= 160px
    /// (e.g., CR3 `THMB` or `PRVW`) while reporting the full preview's dimensions.
    fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        let bytes = {
            let _permit = io.acquire();
            std::fs::read(path).map_err(|e| format!("RAW read failed: {}", e))?
        };
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        let meta = if ext == "cr3" {
            extract_cr3_metadata(&bytes)
        } else {
            read_exif_metadata(path)
        };

        let full_dims = select_raw_jpeg(&bytes, &ext, false)
            .and_then(decode_jpeg_header_dims);

        let thumb_jpeg = select_raw_jpeg(&bytes, &ext, true)
            .ok_or_else(|| format!("No embedded JPEG thumbnail found in {:?}", path))?;

        let (tw, th, thumb_rgba) = decode_jpeg_bytes_rgba(thumb_jpeg)?;
        let (raw_orig_w, raw_orig_h) = full_dims.unwrap_or((tw, th));
        let (orig_w, orig_h) = if matches!(meta.orientation, 5 | 6 | 7 | 8) {
            (raw_orig_h, raw_orig_w)
        } else {
            (raw_orig_w, raw_orig_h)
        };

        let (scaled_w, scaled_h, scaled_rgba) =
            resize_rgba_fit(&thumb_rgba, tw, th, max_dim, fr::FilterType::Lanczos3)?;
        let (thumb_w, thumb_h, oriented_rgba) =
            apply_orientation_rgba(scaled_rgba, scaled_w, scaled_h, meta.orientation);

        Ok(DecodedThumbnail {
            thumb_width: thumb_w,
            thumb_height: thumb_h,
            rgba: oriented_rgba,
            orig_width: orig_w,
            orig_height: orig_h,
            metadata: meta,
            used_embedded_preview: true,
            is_video: false,
        })
    }
}

/// Pick either the largest embedded JPEG (`prefer_small == false`) or the smallest
/// embedded JPEG with `max(w, h) >= 160` (`prefer_small == true`).
fn select_raw_jpeg<'a>(bytes: &'a [u8], ext: &str, prefer_small: bool) -> Option<&'a [u8]> {
    // 1. Fujifilm .RAF direct header fast-path
    if ext == "raf" && bytes.len() > 96 && &bytes[0..16] == b"FUJIFILMCCD-RAW " {
        let off = u32::from_be_bytes([bytes[84], bytes[85], bytes[86], bytes[87]]) as usize;
        let len = u32::from_be_bytes([bytes[88], bytes[89], bytes[90], bytes[91]]) as usize;
        if let Some(end) = off.checked_add(len) {
            if end <= bytes.len() && len > 256 && bytes[off] == 0xFF && bytes[off + 1] == 0xD8 {
                return Some(&bytes[off..end]);
            }
        }
    }

    // 2. Collect all valid embedded JPEG streams (ISOBMFF boxes for CR3 + structured JPEG scan)
    let mut candidates: Vec<(&'a [u8], u32, u32)> = Vec::new();

    if ext == "cr3" {
        collect_cr3_jpegs(bytes, &mut candidates);
    }

    if candidates.is_empty() {
        scan_embedded_jpegs(bytes, &mut candidates);
    }

    if candidates.is_empty() {
        return None;
    }

    if prefer_small {
        // Prefer smallest preview with longest edge >= 160px
        if let Some((slice, _, _)) = candidates
            .iter()
            .filter(|(_, w, h)| (*w).max(*h) >= 512)
            .min_by_key(|(_, w, h)| (*w as u64) * (*h as u64))
        {
            return Some(*slice);
        }
    }

    // Largest preview by pixel area (e.g., full 26 MP embedded JPEG on Canon EOS RP)
    candidates
        .iter()
        .max_by_key(|(_, w, h)| (*w as u64) * (*h as u64))
        .map(|(slice, _, _)| *slice)
}

/// Walk Canon `.CR3` ISO BMFF boxes to extract `THMB`, `PRVW`, and `mdat` full-res JPEGs.
fn collect_cr3_jpegs<'a>(bytes: &'a [u8], out: &mut Vec<(&'a [u8], u32, u32)>) {
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let (box_type, header_len, box_size) = match read_bmff_box(bytes, pos) {
            Some(v) => v,
            None => break,
        };
        let payload_start = pos + header_len;
        let box_end = (pos + box_size).min(bytes.len());
        let payload = &bytes[payload_start..box_end];

        match &box_type {
            b"moov" => {
                collect_cr3_jpegs(payload, out);
            }
            b"uuid" if payload.len() > 16 => {
                // Canon UUID boxes contain nested boxes (THMB, PRVW, CMT1, CMT2, etc.)
                collect_cr3_jpegs(&payload[16..], out);
            }
            b"THMB" | b"PRVW" => {
                // Locate SOI (0xFF 0xD8) inside the box payload (typically at offset 16)
                if let Some(rel) = find_soi(payload, 32) {
                    if let Some(jpeg) = extract_jpeg_stream(&payload[rel..]) {
                        if let Some((w, h)) = decode_jpeg_header_dims(jpeg) {
                            out.push((jpeg, w, h));
                        }
                    }
                }
            }
            b"mdat" => {
                // On Canon EOS RP / R-series, track 1 inside `mdat` is the full-res JPEG right near the start
                if let Some(rel) = find_soi(payload, 1024) {
                    if let Some(jpeg) = extract_jpeg_stream(&payload[rel..]) {
                        if let Some((w, h)) = decode_jpeg_header_dims(jpeg) {
                            out.push((jpeg, w, h));
                        }
                    }
                }
            }
            _ => {}
        }

        if box_size == 0 {
            break;
        }
        pos = box_end;
    }
}

/// Extract EXIF metadata (Make, Model, Orientation, ISO) from Canon `.CR3` `CMT1`/`CMT2` boxes.
fn extract_cr3_metadata(bytes: &[u8]) -> ImageMetadata {
    let mut meta = ImageMetadata {
        orientation: 1,
        ..Default::default()
    };

    let mut cmt1: Option<&[u8]> = None;
    let mut cmt2: Option<&[u8]> = None;
    find_cr3_cmt_boxes(bytes, &mut cmt1, &mut cmt2);

    if let Some(raw_tiff) = cmt1 {
        if let Ok(exif_reader) = exif::Reader::new().read_raw(raw_tiff.to_vec()) {
            if let Some(f) = exif_reader.get_field(exif::Tag::Make, exif::In::PRIMARY) {
                meta.exif_make = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
            if let Some(f) = exif_reader.get_field(exif::Tag::Model, exif::In::PRIMARY) {
                meta.exif_model = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
            if let Some(f) = exif_reader.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
                if let Some(v) = f.value.get_uint(0) {
                    if (1..=8).contains(&v) {
                        meta.orientation = v as u8;
                    }
                }
            }
        }
    }

    if let Some(raw_exif) = cmt2 {
        if let Ok(exif_reader) = exif::Reader::new().read_raw(raw_exif.to_vec()) {
            if let Some(f) =
                exif_reader.get_field(exif::Tag::PhotographicSensitivity, exif::In::PRIMARY)
            {
                meta.exif_iso = Some(f.display_value().with_unit(&exif_reader).to_string());
            }
        }
    }

    meta
}

fn find_cr3_cmt_boxes<'a>(
    bytes: &'a [u8],
    cmt1: &mut Option<&'a [u8]>,
    cmt2: &mut Option<&'a [u8]>,
) {
    let mut pos = 0usize;
    while pos + 8 <= bytes.len() {
        let (box_type, header_len, box_size) = match read_bmff_box(bytes, pos) {
            Some(v) => v,
            None => break,
        };
        let payload_start = pos + header_len;
        let box_end = (pos + box_size).min(bytes.len());
        let payload = &bytes[payload_start..box_end];

        match &box_type {
            b"moov" => find_cr3_cmt_boxes(payload, cmt1, cmt2),
            b"uuid" if payload.len() > 16 => find_cr3_cmt_boxes(&payload[16..], cmt1, cmt2),
            b"CMT1" if cmt1.is_none() => *cmt1 = Some(payload),
            b"CMT2" if cmt2.is_none() => *cmt2 = Some(payload),
            _ => {}
        }

        if box_size == 0 || (cmt1.is_some() && cmt2.is_some()) {
            break;
        }
        pos = box_end;
    }
}

fn read_bmff_box(bytes: &[u8], pos: usize) -> Option<([u8; 4], usize, usize)> {
    if pos + 8 > bytes.len() {
        return None;
    }
    let size32 = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]]) as usize;
    let box_type = [bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]];
    if size32 == 1 {
        if pos + 16 > bytes.len() {
            return None;
        }
        let size64 = u64::from_be_bytes([
            bytes[pos + 8],
            bytes[pos + 9],
            bytes[pos + 10],
            bytes[pos + 11],
            bytes[pos + 12],
            bytes[pos + 13],
            bytes[pos + 14],
            bytes[pos + 15],
        ]) as usize;
        if size64 < 16 {
            return None;
        }
        Some((box_type, 16, size64))
    } else if size32 == 0 {
        Some((box_type, 8, bytes.len() - pos))
    } else if size32 >= 8 {
        Some((box_type, 8, size32))
    } else {
        None
    }
}

fn find_soi(buf: &[u8], max_search: usize) -> Option<usize> {
    let limit = buf.len().min(max_search).saturating_sub(2);
    for i in 0..=limit {
        if buf[i] == 0xFF && buf[i + 1] == 0xD8 && buf[i + 2] == 0xFF {
            return Some(i);
        }
    }
    None
}

/// Structured scanner for embedded JPEG streams inside TIFF-based RAW files (`.CR2`, `.NEF`,
/// `.ARW`, `.DNG`, `.ORF`, `.RW2`, `.PEF`, `.SRW`).
fn scan_embedded_jpegs<'a>(bytes: &'a [u8], out: &mut Vec<(&'a [u8], u32, u32)>) {
    let mut i = 0usize;
    let len = bytes.len();
    while i + 4 < len {
        // Look for SOI followed immediately by a standard JPEG marker (APP0/APP1/DQT/DHT/SOF)
        if bytes[i] == 0xFF
            && bytes[i + 1] == 0xD8
            && bytes[i + 2] == 0xFF
            && matches!(bytes[i + 3], 0xE0..=0xEF | 0xDB | 0xC0 | 0xC2 | 0xC4)
        {
            if let Some(jpeg) = extract_jpeg_stream(&bytes[i..]) {
                if jpeg.len() >= 1024 {
                    if let Some((w, h)) = decode_jpeg_header_dims(jpeg) {
                        if w >= 120 && h >= 90 {
                            out.push((jpeg, w, h));
                        }
                    }
                }
                i += jpeg.len();
                continue;
            }
        }
        i += 1;
    }
}

/// Parse a valid JPEG stream from SOI (`0xFFD8`) through EOI (`0xFFD9`), properly walking
/// marker segment lengths and entropy-coded scan data.
fn extract_jpeg_stream(slice: &[u8]) -> Option<&[u8]> {
    if slice.len() < 4 || slice[0] != 0xFF || slice[1] != 0xD8 {
        return None;
    }
    let mut pos = 2usize;
    let len = slice.len();

    while pos + 2 <= len {
        if slice[pos] != 0xFF {
            return None;
        }
        while pos < len && slice[pos] == 0xFF {
            pos += 1;
        }
        if pos >= len {
            return None;
        }
        let marker = slice[pos];
        pos += 1;

        if marker == 0xD9 {
            // EOI reached
            return Some(&slice[..pos]);
        }
        if marker == 0x00 || (0xD0..=0xD8).contains(&marker) || marker == 0x01 {
            continue;
        }

        if pos + 2 > len {
            return None;
        }
        let seg_len = u16::from_be_bytes([slice[pos], slice[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > len {
            return None;
        }
        pos += seg_len;

        if marker == 0xDA {
            // Start of Scan: skip entropy-coded data until a real non-stuffed, non-RST marker
            while pos + 1 < len {
                if slice[pos] == 0xFF {
                    let next = slice[pos + 1];
                    if next == 0x00 || (0xD0..=0xD7).contains(&next) {
                        pos += 2;
                        continue;
                    }
                    if next == 0xFF {
                        pos += 1;
                        continue;
                    }
                    break;
                }
                pos += 1;
            }
        }
    }
    None
}
