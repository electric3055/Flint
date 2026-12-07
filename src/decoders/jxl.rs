use std::io::Read;
use std::path::Path;
use std::sync::Mutex;
use std::time::Instant;

use fast_image_resize as fr;
use jxl::api::{
    Event, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlParallelRunner, JxlParallelRunnerFun,
    JxlPixelFormat, Orientation,
};
use rayon::prelude::*;

use crate::storage_info::IoLimiter;

use super::{
    apply_orientation_rgba, read_exif_metadata, resize_rgba_fit, DecodedImage, DecodedThumbnail,
    FastHeaderInfo, MediaDecoder,
};

/// Serialize thumbnail decodes for huge (>35 MP) JXLs so 16 worker threads don't allocate
/// 16 × 300 MB = 4.8 GB simultaneously (jxl-rs already saturates all CPU cores via Rayon).
/// Gate + reusable scratch RGBA buffer for huge (>35 MP) JXL thumbnails.
/// Prevents 16 × 300 MB RAM spikes AND avoids ~75,000 Windows page faults per file.
static HUGE_JXL_THUMB_SCRATCH: Mutex<Vec<u8>> = Mutex::new(Vec::new());

/// Rayon-backed parallel runner for `jxl-rs` (`libjxl/jxl-rs`).
struct RayonParallelRunner;

impl JxlParallelRunner for RayonParallelRunner {
    fn run(&mut self, num: usize, fun: &JxlParallelRunnerFun<'_>) -> jxl::error::Result<()> {
        (0..num).into_par_iter().try_for_each(fun)
    }

    fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

fn orientation_to_u8(o: Orientation) -> u8 {
    match o {
        Orientation::Identity => 1,
        Orientation::FlipHorizontal => 2,
        Orientation::Rotate180 => 3,
        Orientation::FlipVertical => 4,
        Orientation::Transpose => 5,
        Orientation::Rotate90Cw => 6,
        Orientation::AntiTranspose => 7,
        Orientation::Rotate90Ccw => 8,
    }
}

/// Ultra-fast header-only JXL dimension probe (reads <=16 KB, zero pixel allocation).
pub fn read_jxl_header_dims(path: &Path) -> Option<(u32, u32)> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 16 * 1024];
    let n = f.read(&mut buf).ok()?;
    buf.truncate(n);
    parse_jxl_dims_from_slice(&buf).map(|(w, h, _)| (w, h))
}

fn parse_jxl_dims_from_slice(buf: &[u8]) -> Option<(u32, u32, u8)> {
    let mut opts = JxlDecoderOptions::default();
    opts.adjust_orientation = false;
    opts.skip_preview = true;

    let mut decoder = JxlDecoder::new(opts);
    let mut slice = buf;

    loop {
        match decoder.process(&mut slice, None, None).ok()? {
            Event::BasicInfo => break,
            Event::NeedMoreInput { .. } if slice.is_empty() => return None,
            Event::NeedMoreInput { .. } => continue,
            _ => return None,
        }
    }

    let info = decoder.basic_info()?;
    let w = u32::try_from(info.size.0).ok()?;
    let h = u32::try_from(info.size.1).ok()?;
    let orient = orientation_to_u8(info.orientation);
    if matches!(orient, 5 | 6 | 7 | 8) {
        Some((h, w, orient))
    } else {
        Some((w, h, orient))
    }
}

/// Single-read 128 KB JXL header + ISOBMFF `Exif` box preview extractor (zero pixel decode).
/// Extracts exact oriented dimensions, EXIF metadata, and any embedded JPEG EXIF thumbnail
/// inside a JXL container's `Exif` box in <0.5 ms.
pub fn read_jxl_header_and_preview(path: &Path) -> Option<FastHeaderInfo> {
    let mut f = std::fs::File::open(path).ok()?;
    let mut buf = vec![0u8; 128 * 1024];
    let mut total = 0;
    while total < buf.len() {
        match f.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => return None,
        }
    }
    buf.truncate(total);

    let (orig_width, orig_height, jxl_orient) = parse_jxl_dims_from_slice(&buf)?;
    let mut exif_make = None;
    let mut exif_model = None;
    let mut exif_iso = None;
    let mut preview_jpeg: Option<(Vec<u8>, u8)> = None;

    // Check ISOBMFF JXL container for an `Exif` or Brotli-compressed `brob (Exif)` box
    if let Some(tiff_bytes) = extract_jxl_exif_tiff_from_buffer(&buf) {
        if let Ok(exif_reader) = exif::Reader::new().read_raw(tiff_bytes) {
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
                let raw = exif_reader.buf();
                if let Some(end) = off.checked_add(len) {
                    if len >= 256 && end <= raw.len() {
                        let tb = &raw[off..end];
                        if tb.len() >= 2 && tb[0] == 0xFF && tb[1] == 0xD8 {
                            if let Some((tw, th)) = super::jpeg::decode_jpeg_header_dims(tb) {
                                if tw.max(th) >= 64 {
                                    let thumb_orient = exif_reader
                                        .get_field(exif::Tag::Orientation, exif::In::THUMBNAIL)
                                        .and_then(|f| f.value.get_uint(0))
                                        .filter(|v| (1..=8).contains(v))
                                        .map(|v| v as u8)
                                        .unwrap_or(jxl_orient);
                                    preview_jpeg = Some((tb.to_vec(), thumb_orient));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    Some(FastHeaderInfo {
        orig_width,
        orig_height,
        preview_jpeg,
        exif_make,
        exif_model,
        exif_iso,
    })
}

/// Walks top-level ISOBMFF boxes in a JXL container prefix to locate either an uncompressed
/// `Exif` box or a Brotli-compressed `brob (Exif)` box (used by `cjxl` lossless JPEG transcodes).
fn extract_jxl_exif_tiff_from_buffer(buf: &[u8]) -> Option<Vec<u8>> {
    // JXL ISOBMFF signature box: 00 00 00 0C 'J' 'X' 'L' ' ' 0D 0A 87 0A
    if buf.len() < 12 || &buf[4..8] != b"JXL " {
        return None;
    }
    let mut pos = 0usize;
    while pos + 8 <= buf.len() {
        let size32 = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
        let box_type = &buf[pos + 4..pos + 8];
        let (header_len, box_len) = if size32 == 1 {
            if pos + 16 > buf.len() {
                break;
            }
            let size64 = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]);
            (16usize, size64 as usize)
        } else if size32 == 0 {
            (8usize, buf.len() - pos)
        } else {
            (8usize, size32 as usize)
        };

        if box_len < header_len {
            break;
        }
        let payload_start = pos + header_len;
        let payload_end = pos.saturating_add(box_len).min(buf.len());

        if box_type == b"Exif" && payload_start + 8 <= payload_end {
            let tiff_off = u32::from_be_bytes([
                buf[payload_start],
                buf[payload_start + 1],
                buf[payload_start + 2],
                buf[payload_start + 3],
            ]) as usize;
            let tiff_start = payload_start + 4 + tiff_off;
            if tiff_start + 8 <= payload_end {
                return Some(buf[tiff_start..payload_end].to_vec());
            }
        } else if box_type == b"brob"
            && payload_start + 8 <= payload_end
            && &buf[payload_start..payload_start + 4] == b"Exif"
        {
            // Brotli-compressed `Exif` box: 4-byte inner type ("Exif") followed by Brotli stream.
            // Cap decompressed output at 512 KB for safety.
            let compressed = &buf[payload_start + 4..payload_end];
            let mut decompressor = brotli_decompressor::Decompressor::new(compressed, 4096);
            let mut raw = Vec::with_capacity(compressed.len().saturating_mul(2).min(64 * 1024));
            if (&mut decompressor).take(512 * 1024).read_to_end(&mut raw).is_ok() && raw.len() >= 12
            {
                let tiff_off = u32::from_be_bytes([raw[0], raw[1], raw[2], raw[3]]) as usize;
                let tiff_start = 4 + tiff_off;
                if tiff_start + 8 <= raw.len() {
                    return Some(raw[tiff_start..].to_vec());
                }
            }
        }

        if payload_end >= buf.len() {
            break;
        }
        pos = payload_end;
    }
    None
}

/// Official `libjxl/jxl-rs` v0.8 pure-Rust SIMD JPEG XL decoder plugin.
///
/// - **Thumbnails:** Streams 64 KB chunks directly from `std::fs::File` and stops immediately
///   after the first `flush_pixels() == true` (1/8x LF preview pass), skipping ~85–90% of disk
///   I/O on progressive JXLs and using fast `Box` downscaling on the LF buffer.
/// - **Cold Fullscreen Jumps (`decode_progressive`):** Emits ONE compact (<=2048px) LF preview
///   instead of cloning a 300 MB buffer, and checks `is_cancelled` between chunks on huge files
///   so skipping past a 75 MP JXL aborts immediately.
/// - **Read-Ahead (`decode_full`):** Decodes directly to RGBA8 in one shot with 0% progressive overhead.
pub struct JxlDecoderPlugin;

impl MediaDecoder for JxlDecoderPlugin {
    fn name(&self) -> &'static str {
        "jxl-rs (SIMD)"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["jxl"]
    }

    fn priority(&self) -> u32 {
        250
    }

    fn is_internally_multithreaded(&self) -> bool {
        true
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let start = Instant::now();
        let bytes = std::fs::read(path).map_err(|e| format!("JXL read failed: {}", e))?;
        let (width, height, orientation, rgba) = decode_jxl_single_shot(&bytes)?;

        Ok(DecodedImage {
            width,
            height,
            rgba,
            orientation,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }

    fn decode_progressive(
        &self,
        path: &Path,
        on_preview: &mut dyn FnMut(DecodedImage),
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<DecodedImage, String> {
        if is_cancelled() {
            return Err("JXL decode cancelled".to_string());
        }

        let start = Instant::now();
        let bytes = std::fs::read(path).map_err(|e| format!("JXL read failed: {}", e))?;

        // Small files (<512 KB) decode fast enough in one shot without progressive overhead.
        if bytes.len() < 512 * 1024 {
            let (width, height, orientation, rgba) = decode_jxl_single_shot(&bytes)?;
            return Ok(DecodedImage {
                width,
                height,
                rgba,
                orientation,
                decode_ms: start.elapsed().as_secs_f64() * 1000.0,
                decoder_name: self.name(),
            });
        }

        let (mut decoder, mut remaining, width, height, orientation) = init_decoder(&bytes)?;
        let pixels = (width as u64) * (height as u64);
        let is_huge = pixels > 35_000_000;
        let bytes_per_row = (width as usize) * 4;
        let mut rgba = vec![0u8; bytes_per_row * (height as usize)];
        let mut runner = RayonParallelRunner;

        let mut frame_started = false;
        let mut preview_emitted = false;
        let total_len = bytes.len();

        const LF_CHUNK_SIZE: usize = 128 * 1024;
        const HUGE_CANCEL_CHUNK_SIZE: usize = 512 * 1024;

        loop {
            if is_cancelled() {
                return Err("JXL decode cancelled".to_string());
            }

            let chunk_len = if !frame_started {
                remaining.len()
            } else if !preview_emitted {
                LF_CHUNK_SIZE.min(remaining.len())
            } else if is_huge {
                HUGE_CANCEL_CHUNK_SIZE.min(remaining.len())
            } else {
                remaining.len()
            };
            let mut slice = &remaining[..chunk_len];
            let before = slice.len();

            let event = {
                let mut out_buf = JxlOutputBuffer::new(&mut rgba, height as usize, bytes_per_row);
                decoder
                    .process(
                        &mut slice,
                        Some(std::slice::from_mut(&mut out_buf)),
                        Some(&mut runner),
                    )
                    .map_err(|e| format!("jxl-rs decode error: {:?}", e))?
            };

            let consumed = before - slice.len();
            remaining = &remaining[consumed..];

            match event {
                Event::FrameHeader => {
                    frame_started = true;
                }
                Event::FrameComplete { .. } | Event::Complete => break,
                Event::NeedMoreInput { .. } => {
                    if remaining.is_empty() {
                        let mut out_buf =
                            JxlOutputBuffer::new(&mut rgba, height as usize, bytes_per_row);
                        let _ = decoder.flush_pixels(
                            std::slice::from_mut(&mut out_buf),
                            Some(&mut runner),
                        );
                        break;
                    }

                    if frame_started && !preview_emitted && remaining.len() * 4 > total_len {
                        let changed = {
                            let mut out_buf =
                                JxlOutputBuffer::new(&mut rgba, height as usize, bytes_per_row);
                            decoder
                                .flush_pixels(
                                    std::slice::from_mut(&mut out_buf),
                                    Some(&mut runner),
                                )
                                .unwrap_or(false)
                        };
                        if changed {
                            preview_emitted = true;
                            let (pw, ph, preview_rgba) = if pixels > 12_000_000 {
                                resize_rgba_fit(
                                    &rgba,
                                    width,
                                    height,
                                    2048,
                                    fr::FilterType::Bilinear,
                                )
                                .unwrap_or_else(|_| (width, height, rgba.clone()))
                            } else {
                                (width, height, rgba.clone())
                            };
                            on_preview(DecodedImage {
                                width: pw,
                                height: ph,
                                rgba: preview_rgba,
                                orientation,
                                decode_ms: start.elapsed().as_secs_f64() * 1000.0,
                                decoder_name: "jxl-rs (LF Preview)",
                            });
                        }
                    }
                }
                Event::BasicInfo => {}
            }
        }

        if is_cancelled() {
            return Err("JXL decode cancelled".to_string());
        }

        Ok(DecodedImage {
            width,
            height,
            rgba,
            orientation,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }

    /// Streaming early-stop LF thumbnail decoder: reads 64 KB chunks from `File` and stops
    /// reading disk the instant `flush_pixels` renders the 1/8x LF preview (skipping ~85–90%
    /// of cold-HDD I/O on progressive JXLs), using fast `Box` downscaling for LF buffers.
    fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        let is_huge = read_jxl_header_dims(path)
            .map(|(w, h)| (w as u64) * (h as u64) > 35_000_000)
            .unwrap_or(false);
        let mut huge_scratch_guard = if is_huge {
            Some(HUGE_JXL_THUMB_SCRATCH.lock().unwrap_or_else(|e| e.into_inner()))
        } else {
            None
        };

        let mut file = {
            let _permit = io.acquire();
            std::fs::File::open(path).map_err(|e| format!("JXL open failed: {}", e))?
        };
        let mut meta = read_exif_metadata(path);

        let mut opts = JxlDecoderOptions::default();
        opts.adjust_orientation = false;
        opts.skip_preview = true;
        let mut decoder = JxlDecoder::new(opts);

        const CHUNK_SIZE: usize = 64 * 1024;
        let mut pending: Vec<u8> = Vec::with_capacity(CHUNK_SIZE * 2);
        let mut read_buf = [0u8; CHUNK_SIZE];
        let mut eof = false;

        // Helper closure to pull another 64 KB chunk under the HDD I/O gate
        let read_more = |file: &mut std::fs::File,
                         pending: &mut Vec<u8>,
                         read_buf: &mut [u8; CHUNK_SIZE],
                         eof: &mut bool|
         -> Result<bool, String> {
            if *eof {
                return Ok(false);
            }
            let n = {
                let _permit = io.acquire();
                file.read(read_buf)
                    .map_err(|e| format!("JXL read failed: {}", e))?
            };
            if n == 0 {
                *eof = true;
                return Ok(false);
            }
            pending.extend_from_slice(&read_buf[..n]);
            Ok(true)
        };

        // 1. Parse BasicInfo from streaming prefix
        loop {
            if pending.is_empty() && !read_more(&mut file, &mut pending, &mut read_buf, &mut eof)? {
                return Err("Truncated JXL header".to_string());
            }
            let mut slice = pending.as_slice();
            let before = slice.len();
            let ev = decoder
                .process(&mut slice, None, None)
                .map_err(|e| format!("jxl-rs header error: {:?}", e))?;
            let consumed = before - slice.len();
            pending.drain(..consumed);

            match ev {
                Event::BasicInfo => break,
                Event::NeedMoreInput { .. } => {
                    if !read_more(&mut file, &mut pending, &mut read_buf, &mut eof)? {
                        return Err("Truncated JXL header".to_string());
                    }
                }
                _ => return Err("Unexpected JXL event before BasicInfo".to_string()),
            }
        }

        let info = decoder
            .basic_info()
            .ok_or("jxl-rs missing basic_info")?
            .clone();
        let width = u32::try_from(info.size.0).map_err(|_| "JXL width overflow")?;
        let height = u32::try_from(info.size.1).map_err(|_| "JXL height overflow")?;
        let orientation = orientation_to_u8(info.orientation);
        meta.orientation = orientation;

        decoder
            .set_pixel_format(JxlPixelFormat::rgba8(info.extra_channels.len()))
            .map_err(|e| format!("jxl-rs set_pixel_format error: {:?}", e))?;

        let (orig_w, orig_h) = if matches!(orientation, 5 | 6 | 7 | 8) {
            (height, width)
        } else {
            (width, height)
        };

        let bytes_per_row = (width as usize) * 4;
        let needed_bytes = bytes_per_row * (height as usize);
        let mut local_rgba: Vec<u8> = Vec::new();
        let rgba: &mut [u8] = if let Some(ref mut scratch) = huge_scratch_guard {
            if scratch.len() < needed_bytes {
                scratch.resize(needed_bytes, 0);
            }
            &mut scratch[..needed_bytes]
        } else {
            local_rgba.resize(needed_bytes, 0);
            &mut local_rgba[..needed_bytes]
        };
        let mut runner = RayonParallelRunner;

        let mut frame_started = false;
        let mut used_lf_early_stop = false;
        let mut bytes_since_flush_probe: usize = 0;
        const FLUSH_PROBE_INTERVAL: usize = 512 * 1024;

        // 2. Stream chunks until LF flush succeeds or frame completes
        loop {
            if pending.is_empty() && !eof {
                let _ = read_more(&mut file, &mut pending, &mut read_buf, &mut eof)?;
            }

            let mut slice = pending.as_slice();
            let before = slice.len();
            let event = {
                let mut out_buf = JxlOutputBuffer::new(rgba, height as usize, bytes_per_row);
                decoder
                    .process(
                        &mut slice,
                        Some(std::slice::from_mut(&mut out_buf)),
                        Some(&mut runner),
                    )
                    .map_err(|e| format!("jxl-rs thumb decode error: {:?}", e))?
            };
            let consumed = before - slice.len();
            bytes_since_flush_probe += consumed;
            pending.drain(..consumed);

            match event {
                Event::FrameHeader => {
                    frame_started = true;
                }
                Event::FrameComplete { .. } | Event::Complete => break,
                Event::NeedMoreInput { .. } => {
                    // Only probe flush_pixels() every 512 KB (not every 64 KB) to avoid
                    // hundreds of redundant flush attempts on non-progressive 20–40 MB JXLs.
                    if frame_started && bytes_since_flush_probe >= FLUSH_PROBE_INTERVAL {
                        bytes_since_flush_probe = 0;
                        let got_lf = {
                            let mut out_buf =
                                JxlOutputBuffer::new(rgba, height as usize, bytes_per_row);
                            decoder
                                .flush_pixels(
                                    std::slice::from_mut(&mut out_buf),
                                    Some(&mut runner),
                                )
                                .unwrap_or(false)
                        };
                        if got_lf {
                            used_lf_early_stop = true;
                            break;
                        }
                    }
                    if !read_more(&mut file, &mut pending, &mut read_buf, &mut eof)? {
                        break;
                    }
                }
                Event::BasicInfo => {}
            }
        }

        // Fast `Box` filter on LF early-stop (4–5x faster over upsampled 26–75 MP LF buffers);
        // full `Lanczos3` when a non-progressive JXL decoded full detail.
        let filter = if used_lf_early_stop {
            fr::FilterType::Box
        } else {
            fr::FilterType::Lanczos3
        };
        let (scaled_w, scaled_h, scaled_rgba) =
            resize_rgba_fit(rgba, width, height, max_dim, filter)?;
        let (thumb_w, thumb_h, oriented_rgba) =
            apply_orientation_rgba(scaled_rgba, scaled_w, scaled_h, orientation);

        Ok(DecodedThumbnail {
            thumb_width: thumb_w,
            thumb_height: thumb_h,
            rgba: oriented_rgba,
            orig_width: orig_w,
            orig_height: orig_h,
            metadata: meta,
            used_embedded_preview: used_lf_early_stop,
            is_video: false,
        })
    }
}

/// Parse basic info, configure `adjust_orientation = false` (GPU handles EXIF orientation at 0 ms)
/// and direct RGBA8 output.
fn init_decoder(bytes: &[u8]) -> Result<(JxlDecoder, &[u8], u32, u32, u8), String> {
    let mut opts = JxlDecoderOptions::default();
    opts.adjust_orientation = false;
    opts.skip_preview = true;

    let mut decoder = JxlDecoder::new(opts);
    let mut slice = bytes;

    loop {
        match decoder
            .process(&mut slice, None, None)
            .map_err(|e| format!("jxl-rs header error: {:?}", e))?
        {
            Event::BasicInfo => break,
            Event::NeedMoreInput { .. } if slice.is_empty() => {
                return Err("Truncated JXL header".to_string());
            }
            Event::NeedMoreInput { .. } => continue,
            _ => return Err("Unexpected JXL event before BasicInfo".to_string()),
        }
    }

    let info = decoder
        .basic_info()
        .ok_or("jxl-rs missing basic_info")?
        .clone();
    let width = u32::try_from(info.size.0).map_err(|_| "JXL width overflow")?;
    let height = u32::try_from(info.size.1).map_err(|_| "JXL height overflow")?;
    let orientation = orientation_to_u8(info.orientation);

    decoder
        .set_pixel_format(JxlPixelFormat::rgba8(info.extra_channels.len()))
        .map_err(|e| format!("jxl-rs set_pixel_format error: {:?}", e))?;

    Ok((decoder, slice, width, height, orientation))
}

/// Maximum-throughput single-shot full-res RGBA8 decode (used for read-ahead neighbors).
fn decode_jxl_single_shot(bytes: &[u8]) -> Result<(u32, u32, u8, Vec<u8>), String> {
    let (mut decoder, mut slice, width, height, orientation) = init_decoder(bytes)?;
    let bytes_per_row = (width as usize) * 4;
    let mut rgba = vec![0u8; bytes_per_row * (height as usize)];
    let mut runner = RayonParallelRunner;

    let mut out_buf = JxlOutputBuffer::new(&mut rgba, height as usize, bytes_per_row);
    loop {
        match decoder
            .process(
                &mut slice,
                Some(std::slice::from_mut(&mut out_buf)),
                Some(&mut runner),
            )
            .map_err(|e| format!("jxl-rs decode error: {:?}", e))?
        {
            Event::FrameHeader => {}
            Event::FrameComplete { .. } | Event::Complete => break,
            Event::NeedMoreInput { .. } => {
                if slice.is_empty() {
                    let _ = decoder
                        .flush_pixels(std::slice::from_mut(&mut out_buf), Some(&mut runner));
                    break;
                }
            }
            Event::BasicInfo => {}
        }
    }

    Ok((width, height, orientation, rgba))
}
