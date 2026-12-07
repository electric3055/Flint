use std::path::Path;

use super::heic::{decode_heif_full, decode_heif_thumbnail, extract_heif_exif};
use super::{DecodedImage, DecodedThumbnail, ImageMetadata, MediaDecoder};
use crate::storage_info::IoLimiter;

/// Pure-Rust SIMD AVIF decoder plugin powered by `heic` (`av1` feature -> `rav1d-safe`).
/// Supports 8-bit & 10-bit AVIF, tiled grids, embedded thumbnails, and EXIF with zero C/NASM deps.
pub struct AvifDecoderPlugin;

impl MediaDecoder for AvifDecoderPlugin {
    fn name(&self) -> &'static str {
        "rav1d-safe (AVIF)"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["avif"]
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
