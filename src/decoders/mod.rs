pub mod avif;
pub mod heic;
pub mod jpeg;
pub mod jxl;
pub mod raw;
pub mod standard;
pub mod video;

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use fast_image_resize as fr;

use crate::storage_info::IoLimiter;

/// Metadata extracted quickly from a media file (without requiring a full pixel decode).
#[derive(Clone, Debug, Default)]
pub struct ImageMetadata {
    pub orientation: u8, // EXIF orientation 1..=8 (1 = normal)
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
}

/// Full-resolution (or progressive preview) RGBA8 image ready for direct zero-copy GPU upload.
/// Pixels remain in their raw decoded orientation; the GPU applies EXIF orientation
/// in the shader at zero CPU cost.
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub orientation: u8,
    pub decode_ms: f64,
    pub decoder_name: &'static str,
}

impl DecodedImage {
    /// Dimensions after EXIF orientation (swapped for orientations 5..=8).
    pub fn oriented_dimensions(&self) -> (u32, u32) {
        if matches!(self.orientation, 5 | 6 | 7 | 8) {
            (self.height, self.width)
        } else {
            (self.width, self.height)
        }
    }

    pub fn byte_size(&self) -> usize {
        self.rgba.len()
    }
}

/// Downscaled RGBA8 thumbnail + metadata for the browser grid.
pub struct DecodedThumbnail {
    pub thumb_width: u32,
    pub thumb_height: u32,
    pub rgba: Vec<u8>,
    pub orig_width: u32,
    pub orig_height: u32,
    pub metadata: ImageMetadata,
    pub used_embedded_preview: bool,
    pub is_video: bool,
}

/// Pluggable decoder trait.
///
/// To add a new image or video format, implement `MediaDecoder` in its own module under
/// `src/decoders/` and register it in `DecoderRegistry::with_defaults()`.
pub trait MediaDecoder: Send + Sync {
    /// Human-readable decoder identifier (shown in the viewer info overlay).
    fn name(&self) -> &'static str;

    /// Lowercase file extensions without leading dot (e.g., `["jpg", "jpeg"]`).
    fn extensions(&self) -> &'static [&'static str];

    /// Higher priority wins when multiple plugins claim the same extension.
    fn priority(&self) -> u32 {
        100
    }

    /// True if this plugin handles video containers.
    fn is_video(&self) -> bool {
        false
    }

    /// True if a single `decode_full()` call already saturates all CPU cores internally
    /// (e.g., `jxl-rs` using `RayonParallelRunner`).
    fn is_internally_multithreaded(&self) -> bool {
        false
    }

    /// Decode full-resolution RGBA8 pixels at maximum throughput (no progressive overhead).
    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String>;

    /// Decode with an optional early progressive preview callback (used ONLY for cold fullscreen
    /// jumps so background read-ahead stays at 100% peak throughput).
    fn decode_progressive(
        &self,
        path: &Path,
        _on_preview: &mut dyn FnMut(DecodedImage),
        _is_cancelled: &dyn Fn() -> bool,
    ) -> Result<DecodedImage, String> {
        self.decode_full(path)
    }

    /// Fast metadata extraction (defaults to standard EXIF parsing).
    fn read_metadata(&self, path: &Path) -> ImageMetadata {
        read_exif_metadata(path)
    }

    /// Decode a thumbnail (defaults to `decode_full` + SIMD downscale + EXIF orient).
    /// Specialized plugins override this for faster paths (EXIF thumbs, JXL LF stop, RAW THMB).
    fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        let (meta, decoded) = {
            let _permit = io.acquire();
            (self.read_metadata(path), self.decode_full(path)?)
        };
        let (orig_w, orig_h) = decoded.oriented_dimensions();

        let (scaled_w, scaled_h, scaled_rgba) = resize_rgba_fit(
            &decoded.rgba,
            decoded.width,
            decoded.height,
            max_dim,
            fr::FilterType::Lanczos3,
        )?;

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
            is_video: self.is_video(),
        })
    }
}

/// Central registry that routes files to the highest-priority registered `MediaDecoder`.
pub struct DecoderRegistry {
    ext_map: HashMap<String, Arc<dyn MediaDecoder>>,
}

impl DecoderRegistry {
    pub fn new() -> Self {
        Self {
            ext_map: HashMap::new(),
        }
    }

    /// Build the default registry with all built-in decoder plugins.
    pub fn with_defaults() -> Self {
        let mut reg = Self::new();
        reg.register(Arc::new(standard::StandardImagePlugin));
        reg.register(Arc::new(jpeg::JpegDecoderPlugin));
        reg.register(Arc::new(jxl::JxlDecoderPlugin));
        reg.register(Arc::new(raw::RawDecoderPlugin));
        reg.register(Arc::new(avif::AvifDecoderPlugin));
        reg.register(Arc::new(heic::HeicDecoderPlugin));
        reg.register(Arc::new(video::VideoDecoderPlugin));
        reg
    }

    /// Register a new format plugin. If another plugin already handles an extension,
    /// the plugin with the higher `priority()` wins.
    pub fn register(&mut self, plugin: Arc<dyn MediaDecoder>) {
        for &ext in plugin.extensions() {
            let key = ext.to_ascii_lowercase();
            let replace = match self.ext_map.get(&key) {
                Some(existing) => plugin.priority() >= existing.priority(),
                None => true,
            };
            if replace {
                self.ext_map.insert(key, Arc::clone(&plugin));
            }
        }
    }

    pub fn is_supported(&self, path: &Path) -> bool {
        self.find_for_path(path).is_some()
    }

    pub fn find_for_path(&self, path: &Path) -> Option<Arc<dyn MediaDecoder>> {
        let ext = path.extension()?.to_str()?.to_ascii_lowercase();
        self.ext_map.get(&ext).cloned()
    }

    pub fn is_internally_multithreaded(&self, path: &Path) -> bool {
        self.find_for_path(path)
            .map(|p| p.is_internally_multithreaded())
            .unwrap_or(false)
    }

    pub fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let plugin = self
            .find_for_path(path)
            .ok_or_else(|| format!("No decoder registered for {:?}", path))?;
        plugin.decode_full(path)
    }

    pub fn decode_progressive(
        &self,
        path: &Path,
        on_preview: &mut dyn FnMut(DecodedImage),
        is_cancelled: &dyn Fn() -> bool,
    ) -> Result<DecodedImage, String> {
        let dec = self
            .find_for_path(path)
            .ok_or_else(|| format!("Unsupported format: {:?}", path))?;
        dec.decode_progressive(path, on_preview, is_cancelled)
    }

    pub fn decode_thumbnail(
        &self,
        path: &Path,
        max_dim: u32,
        io: &IoLimiter,
    ) -> Result<DecodedThumbnail, String> {
        let plugin = self
            .find_for_path(path)
            .ok_or_else(|| format!("No decoder registered for {:?}", path))?;
        plugin.decode_thumbnail(path, max_dim, io)
    }
}

/// Shared fast EXIF reader for orientation + camera tags.
pub fn read_exif_metadata(path: &Path) -> ImageMetadata {
    let mut meta = ImageMetadata {
        orientation: 1,
        ..Default::default()
    };

    if let Ok(file) = std::fs::File::open(path) {
        let mut bufreader = std::io::BufReader::new(&file);
        if let Ok(exif_reader) = exif::Reader::new().read_from_container(&mut bufreader) {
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
        }
    }

    meta
}

/// Read only EXIF orientation (1..=8) quickly.
pub fn read_exif_orientation(path: &Path) -> u8 {
    if let Ok(file) = std::fs::File::open(path) {
        let mut bufreader = std::io::BufReader::new(&file);
        if let Ok(exif_reader) = exif::Reader::new().read_from_container(&mut bufreader) {
            if let Some(f) = exif_reader.get_field(exif::Tag::Orientation, exif::In::PRIMARY) {
                if let Some(v) = f.value.get_uint(0) {
                    if (1..=8).contains(&v) {
                        return v as u8;
                    }
                }
            }
        }
    }
    1
}

/// SIMD-accelerated RGBA8 downscale fitting within `max_dim x max_dim`.
pub fn resize_rgba_fit(
    rgba: &[u8],
    src_w: u32,
    src_h: u32,
    max_dim: u32,
    filter: fr::FilterType,
) -> Result<(u32, u32, Vec<u8>), String> {
    if src_w == 0 || src_h == 0 {
        return Err("Empty image dimensions".to_string());
    }
    if src_w <= max_dim && src_h <= max_dim {
        return Ok((src_w, src_h, rgba.to_vec()));
    }

    let ratio = (src_w as f32 / max_dim as f32).max(src_h as f32 / max_dim as f32);
    let dst_w = ((src_w as f32 / ratio).round() as u32).max(1);
    let dst_h = ((src_h as f32 / ratio).round() as u32).max(1);

    let src_image = fr::images::Image::from_vec_u8(src_w, src_h, rgba.to_vec(), fr::PixelType::U8x4)
        .map_err(|e| format!("fast_image_resize src error: {:?}", e))?;
    let mut dst_image = fr::images::Image::new(dst_w, dst_h, fr::PixelType::U8x4);
    let mut resizer = fr::Resizer::new();
    let options = fr::ResizeOptions::new().resize_alg(fr::ResizeAlg::Convolution(filter));
    resizer
        .resize(&src_image, &mut dst_image, &options)
        .map_err(|e| format!("fast_image_resize error: {:?}", e))?;

    Ok((dst_w, dst_h, dst_image.into_vec()))
}

/// Apply EXIF orientation (1..=8) to a small RGBA8 buffer (used for thumbnails only;
/// full-resolution viewer orientation runs at zero CPU cost in the GPU shader).
pub fn apply_orientation_rgba(rgba: Vec<u8>, w: u32, h: u32, orientation: u8) -> (u32, u32, Vec<u8>) {
    if orientation <= 1 || orientation > 8 {
        return (w, h, rgba);
    }
    let Some(img_buf) = image::RgbaImage::from_raw(w, h, rgba) else {
        return (w, h, Vec::new());
    };
    let dyn_img = image::DynamicImage::ImageRgba8(img_buf);
    let rotated = match orientation {
        2 => dyn_img.fliph(),
        3 => dyn_img.rotate180(),
        4 => dyn_img.flipv(),
        5 => dyn_img.flipv().rotate90(),
        6 => dyn_img.rotate90(),
        7 => dyn_img.fliph().rotate90(),
        8 => dyn_img.rotate270(),
        _ => dyn_img,
    };
    let out = rotated.into_rgba8();
    let (nw, nh) = out.dimensions();
    (nw, nh, out.into_raw())
}


/// Ultra-fast header-only dimension probe (zero pixel decoding, <0.05 ms/file).
/// Used to stabilize Resolution sorting and justified row aspect ratios across huge folders
/// without decoding offscreen thumbnails.
pub fn read_dimensions_fast(path: &Path) -> Option<(u32, u32)> {
    use std::io::Read;

    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;

    match ext.as_str() {
        "jpg" | "jpeg" => {
            let mut f = std::fs::File::open(path).ok()?;
            let mut buf = vec![0u8; 64 * 1024];
            let n = f.read(&mut buf).ok()?;
            buf.truncate(n);

            let (w, h) = jpeg::decode_jpeg_header_dims(&buf)?;
            let mut cursor = std::io::Cursor::new(&buf);
            let orient = exif::Reader::new()
                .read_from_container(&mut cursor)
                .ok()
                .and_then(|ex| ex.get_field(exif::Tag::Orientation, exif::In::PRIMARY)?.value.get_uint(0))
                .filter(|v| (1..=8).contains(v))
                .unwrap_or(1) as u8;
            Some(apply_orient_dims(w, h, orient))
        }
        "png" | "gif" | "bmp" | "webp" | "ico" | "tif" | "tiff" => {
            let (w, h) = image::image_dimensions(path).ok()?;
            if matches!(ext.as_str(), "tif" | "tiff" | "webp") {
                let orient = read_exif_orientation(path);
                Some(apply_orient_dims(w, h, orient))
            } else {
                Some((w, h))
            }
        }
        "heic" | "heif" | "hif" | "avif" | "cr3" => {
            // ISOBMFF containers store native pixel dimensions in `ispe` boxes near the start
            let mut f = std::fs::File::open(path).ok()?;
            let mut buf = vec![0u8; 64 * 1024];
            let n = f.read(&mut buf).ok()?;
            buf.truncate(n);
            if let Some((w, h)) = parse_isobmff_ispe_max_dims(&buf) {
                let orient = if ext == "cr3" {
                    read_exif_orientation(path)
                } else {
                    1
                };
                return Some(apply_orient_dims(w, h, orient));
            }
            read_exif_dims_fallback(path)
        }
        "jxl" => jxl::read_jxl_header_dims(path),
        "cr2" | "nef" | "nrw" | "arw" | "dng" | "raf" | "orf" | "rw2" | "pef" | "srw" => {
            read_exif_dims_fallback(path)
        }
        _ => None,
    }
}

#[inline]
fn apply_orient_dims(w: u32, h: u32, orientation: u8) -> (u32, u32) {
    if matches!(orientation, 5 | 6 | 7 | 8) {
        (h, w)
    } else {
        (w, h)
    }
}

/// Scans an ISOBMFF header buffer for `ispe` (Image Spatial Extents) boxes and returns the
/// largest `(width, height)` (selecting the main full-res image over any smaller thumbnail track).
fn parse_isobmff_ispe_max_dims(buf: &[u8]) -> Option<(u32, u32)> {
    let mut best: Option<(u32, u32)> = None;
    let mut best_area: u64 = 0;
    let mut i = 4usize;
    while i + 16 <= buf.len() {
        if &buf[i..i + 4] == b"ispe" {
            let box_size = u32::from_be_bytes([buf[i - 4], buf[i - 3], buf[i - 2], buf[i - 1]]);
            if box_size == 20 {
                let w = u32::from_be_bytes([buf[i + 8], buf[i + 9], buf[i + 10], buf[i + 11]]);
                let h = u32::from_be_bytes([buf[i + 12], buf[i + 13], buf[i + 14], buf[i + 15]]);
                if (64..=65535).contains(&w) && (64..=65535).contains(&h) {
                    let area = (w as u64) * (h as u64);
                    if area > best_area {
                        best_area = area;
                        best = Some((w, h));
                    }
                }
            }
        }
        i += 1;
    }
    best
}

fn read_exif_dims_fallback(path: &Path) -> Option<(u32, u32)> {
    let file = std::fs::File::open(path).ok()?;
    let mut reader = std::io::BufReader::new(file);
    let exif_data = exif::Reader::new().read_from_container(&mut reader).ok()?;
    let orient = exif_data
        .get_field(exif::Tag::Orientation, exif::In::PRIMARY)
        .and_then(|f| f.value.get_uint(0))
        .filter(|v| (1..=8).contains(v))
        .unwrap_or(1) as u8;

    let w = exif_data
        .get_field(exif::Tag::PixelXDimension, exif::In::PRIMARY)
        .or_else(|| exif_data.get_field(exif::Tag::ImageWidth, exif::In::PRIMARY))
        .and_then(|f| f.value.get_uint(0))?;
    let h = exif_data
        .get_field(exif::Tag::PixelYDimension, exif::In::PRIMARY)
        .or_else(|| exif_data.get_field(exif::Tag::ImageLength, exif::In::PRIMARY))
        .and_then(|f| f.value.get_uint(0))?;
    if w > 0 && h > 0 {
        Some(apply_orient_dims(w, h, orient))
    } else {
        None
    }
}


/// Result of a fast header-only scan: exact oriented dimensions plus optional lightweight
/// embedded preview (e.g. JPEG EXIF thumbnail) for instant zero-blank-tile directory browsing.
pub struct FastHeaderInfo {
    pub orig_width: u32,
    pub orig_height: u32,
    pub preview_jpeg: Option<(Vec<u8>, u8)>,
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
}

pub fn read_header_and_preview_fast(path: &Path) -> Option<FastHeaderInfo> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())?;

    if matches!(ext.as_str(), "jpg" | "jpeg") {
        return jpeg::read_jpeg_header_and_preview(path);
    }
    if ext == "jxl" {
        return jxl::read_jxl_header_and_preview(path);
    }

    let (orig_width, orig_height) = read_dimensions_fast(path)?;
    Some(FastHeaderInfo {
        orig_width,
        orig_height,
        preview_jpeg: None,
        exif_make: None,
        exif_model: None,
        exif_iso: None,
    })
}
