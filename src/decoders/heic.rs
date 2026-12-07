use std::path::Path;
use std::time::Instant;

use fast_image_resize as fr;
use heic::{DecoderConfig, ImageInfo, PixelLayout};

use crate::storage_info::IoLimiter;

use super::{resize_rgba_fit, DecodedImage, DecodedThumbnail, ImageMetadata, MediaDecoder};

const MIN_EMBEDDED_THUMB_DIM: u32 = 160;

/// Pure-Rust SIMD HEIC / HEIF / Canon `.HIF` decoder plugin powered by `heic` (with Rayon tile parallelism).
/// Supports tiled iPhone HEIC grids, 10-bit HEVC, embedded thumbnails, and EXIF extraction with zero C deps.
pub struct HeicDecoderPlugin;

impl MediaDecoder for HeicDecoderPlugin {
    fn name(&self) -> &'static str {
        "heic-rs (SIMD)"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["heic", "heif", "hif"]
    }

    fn priority(&self) -> u32 {
        220
    }

    fn is_internally_multithreaded(&self) -> bool {
        true
    }

    fn read_metadata(&self, path: &Path) -> ImageMetadata {
        if let Ok(bytes) = std::fs::read(path) {
            return extract_heif_exif(&bytes);
        }
        ImageMetadata {
            orientation: 1,
            ..Default::default()
        }
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        decode_heif_full(path, self.name())
    }

    fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        decode_heif_thumbnail(path, max_dim, io)
    }
}

/// Shared pure-Rust HEIF/AVIF full-resolution RGBA8 decoder.
pub fn decode_heif_full(path: &Path, decoder_name: &'static str) -> Result<DecodedImage, String> {
    let start = Instant::now();
    let bytes = std::fs::read(path).map_err(|e| format!("HEIF/AVIF read failed: {}", e))?;

    let output = DecoderConfig::new()
        .decode(&bytes, PixelLayout::Rgba8)
        .map_err(|e| format!("heic-rs decode error: {:?}", e))?;

    Ok(DecodedImage {
        width: output.width,
        height: output.height,
        rgba: output.data,
        // `heic` applies container `irot`/`imir` orientation during decode
        orientation: 1,
        decode_ms: start.elapsed().as_secs_f64() * 1000.0,
        decoder_name,
    })
}

/// Shared pure-Rust HEIF/AVIF thumbnail decoder with embedded thumbnail fast-path (>= 160px).
pub fn decode_heif_thumbnail(
    path: &Path,
    max_dim: u32,
    io: &IoLimiter,
) -> Result<DecodedThumbnail, String> {
    let bytes = {
        let _permit = io.acquire();
        std::fs::read(path).map_err(|e| format!("HEIF/AVIF read failed: {}", e))?
    };
    let meta = extract_heif_exif(&bytes);
    let probed = ImageInfo::from_bytes(&bytes).ok();

    let cfg = DecoderConfig::new();

    // Fast-path: use embedded container thumbnail when present and >= 160px
    if let Ok(Some(thumb)) = cfg.decode_thumbnail(&bytes, PixelLayout::Rgba8) {
        if thumb.width.max(thumb.height) >= MIN_EMBEDDED_THUMB_DIM {
            let (orig_w, orig_h) = probed
                .as_ref()
                .map(|info| (info.width, info.height))
                .unwrap_or((thumb.width, thumb.height));

            let (thumb_w, thumb_h, rgba) = if thumb.width > max_dim || thumb.height > max_dim {
                resize_rgba_fit(
                    &thumb.data,
                    thumb.width,
                    thumb.height,
                    max_dim,
                    fr::FilterType::Lanczos3,
                )?
            } else {
                (thumb.width, thumb.height, thumb.data)
            };

            return Ok(DecodedThumbnail {
                thumb_width: thumb_w,
                thumb_height: thumb_h,
                rgba,
                orig_width: orig_w,
                orig_height: orig_h,
                metadata: meta,
                used_embedded_preview: true,
                is_video: false,
            });
        }
    }

    // Fallback: full pure-Rust SIMD decode + fast_image_resize
    let output = cfg
        .decode(&bytes, PixelLayout::Rgba8)
        .map_err(|e| format!("heic-rs thumb fallback error: {:?}", e))?;

    let (thumb_w, thumb_h, rgba) = resize_rgba_fit(
        &output.data,
        output.width,
        output.height,
        max_dim,
        fr::FilterType::Lanczos3,
    )?;

    Ok(DecodedThumbnail {
        thumb_width: thumb_w,
        thumb_height: thumb_h,
        rgba,
        orig_width: output.width,
        orig_height: output.height,
        metadata: meta,
        used_embedded_preview: false,
        is_video: false,
    })
}

/// Extract EXIF Make/Model/ISO from HEIC/AVIF container EXIF box using `kamadak-exif`.
pub fn extract_heif_exif(bytes: &[u8]) -> ImageMetadata {
    let mut meta = ImageMetadata {
        orientation: 1,
        ..Default::default()
    };

    if let Ok(Some(exif_bytes)) = DecoderConfig::new().extract_exif(bytes) {
        let raw = exif_bytes.as_ref();
        // HEIF Exif boxes may begin with "Exif\0\0" before the TIFF header ("II"/"MM")
        let tiff_slice = if raw.len() > 6 && &raw[..6] == b"Exif\0\0" {
            &raw[6..]
        } else {
            raw
        };

        if let Ok(exif_reader) = exif::Reader::new().read_raw(tiff_slice.to_vec()) {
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
        }
    }

    meta
}
