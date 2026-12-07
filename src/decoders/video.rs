use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::process::Command;
use std::time::Instant;

use super::jpeg::decode_jpeg_bytes_rgba;
use super::{DecodedImage, ImageMetadata, MediaDecoder};

/// Video frame extractor plugin powered by `ffprobe` + `ffmpeg` fast-seek piped to stdout,
/// decoded directly to RGBA8 via `zune-jpeg`.
pub struct VideoDecoderPlugin;

impl MediaDecoder for VideoDecoderPlugin {
    fn name(&self) -> &'static str {
        "ffmpeg + zune-jpeg"
    }

    fn extensions(&self) -> &'static [&'static str] {
        &["mp4", "mkv", "webm", "avi", "mov"]
    }

    fn priority(&self) -> u32 {
        200
    }

    fn is_video(&self) -> bool {
        true
    }

    fn read_metadata(&self, _path: &Path) -> ImageMetadata {
        // Video containers do not use EXIF orientation headers; ffmpeg outputs oriented frames.
        ImageMetadata {
            orientation: 1,
            ..Default::default()
        }
    }

    fn decode_full(&self, path: &Path) -> Result<DecodedImage, String> {
        let start = Instant::now();
        let mjpeg_bytes =
            extract_video_frame(path).ok_or_else(|| "FFmpeg frame extraction failed".to_string())?;
        let (width, height, rgba) = decode_jpeg_bytes_rgba(&mjpeg_bytes)?;

        Ok(DecodedImage {
            width,
            height,
            rgba,
            orientation: 1,
            decode_ms: start.elapsed().as_secs_f64() * 1000.0,
            decoder_name: self.name(),
        })
    }
}

fn extract_video_frame(path: &Path) -> Option<Vec<u8>> {
    let path_str = path.to_str()?;

    // 1. Get duration using ffprobe
    let probe = Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            path_str,
        ])
        .output()
        .ok()?;

    if !probe.status.success() {
        return None;
    }

    let duration: f64 = String::from_utf8_lossy(&probe.stdout)
        .trim()
        .parse()
        .unwrap_or(0.0);
    if duration <= 0.0 {
        return None;
    }

    // 2. Deterministic pseudo-random timestamp in the first minute, or midpoint if shorter
    let target_time = if duration > 60.0 {
        let mut hasher = DefaultHasher::new();
        path.hash(&mut hasher);
        (hasher.finish() % 60) as f64
    } else {
        duration / 2.0
    };

    // 3. Fast-seek before input and pipe a single MJPEG frame to stdout
    let ffmpeg = Command::new("ffmpeg")
        .args([
            "-ss",
            &format!("{:.3}", target_time),
            "-i",
            path_str,
            "-frames:v",
            "1",
            "-c:v",
            "mjpeg",
            "-q:v",
            "2",
            "-f",
            "image2pipe",
            "-",
        ])
        .output()
        .ok()?;

    if ffmpeg.status.success() && !ffmpeg.stdout.is_empty() {
        Some(ffmpeg.stdout)
    } else {
        None
    }
}
