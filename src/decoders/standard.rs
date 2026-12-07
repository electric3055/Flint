use std::path::Path;
use std::time::Instant;

use super::{read_exif_orientation, DecodedImage, MediaDecoder};

/// Generic fallback plugin powered by the `image` crate for PNG, WebP, BMP, GIF, TIFF, QOI, etc.
pub struct StandardImagePlugin;

impl MediaDecoder for StandardImagePlugin {
    fn name(&self) -> &'static str {
        "image-rs"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["png", "webp", "bmp", "gif", "tiff", "tif", "ico", "qoi", "tga"]
    }

    fn priority(&self) -> u32 {
        50
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let orientation = read_exif_orientation(path);
        let start = Instant::now();

        let dyn_img = image::open(path).map_err(|e| format!("image::open error: {}", e))?;
        let rgba_img = dyn_img.into_rgba8();
        let (width, height) = rgba_img.dimensions();

        Ok(DecodedImage {
            width,
            height,
            rgba: rgba_img.into_raw(),
            orientation,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }
}
