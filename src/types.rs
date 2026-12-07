use eframe::egui;
use crate::thumbnail_worker::FileMeta;

#[derive(PartialEq, Clone, Copy)]
pub enum AppState {
    Browser,
    Viewer {
        displayed: usize,
        target: usize,
        is_loading_first_view: bool,
    },
}

#[derive(Debug, PartialEq, Clone, Copy)]
pub enum SortCriteria {
    Name,
    Type,
    Size,
    Created,
    Modified,
    Resolution,
}

pub struct PhotoInfo {
    pub meta: FileMeta,
    /// High-quality 768px Lanczos3 texture (lazily loaded near viewport, capped at 256 MB VRAM).
    pub texture: Option<egui::TextureHandle>,
    /// Lightweight embedded EXIF preview GPU texture (materialized on-demand from `preview_jpeg`
    /// in 0.15 ms with zero disk I/O so fast scrolling never shows blank/black tiles).
    pub preview_texture: Option<egui::TextureHandle>,
    /// Raw compressed embedded EXIF JPEG bytes (~6 KB in RAM) + EXIF orientation.
    /// 5,000 photos ≈ 30 MB RAM, enabling instant zero-disk-I/O GPU upload anywhere in the folder.
    pub preview_jpeg: Option<(Vec<u8>, u8)>,
    pub resolution_mp: Option<f32>,
    pub dimensions: Option<(u32, u32)>,
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
}

impl PhotoInfo {
    #[inline]
    pub fn display_texture(&self) -> Option<&egui::TextureHandle> {
        self.texture.as_ref().or(self.preview_texture.as_ref())
    }
}

#[derive(Clone, Default)]
pub struct RenderStats {
    pub decode_ms: f64,
    pub orig_dimensions: (u32, u32),
    pub orientation: u8,
    pub decoder_name: &'static str,
    pub is_preview: bool,
}
