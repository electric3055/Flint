#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod bidi;
mod cache;
mod config;
mod decoders;
mod file_ops;
mod gpu_pipeline;
mod storage_info;
mod thumbnail_worker;
mod types;
mod ui_browser;
mod ui_tree;
mod ui_viewer;
mod updater;
mod win_integration;
mod zoom_engine;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use eframe::egui;

use cache::ViewerCache;
use config::AppConfig;
use decoders::DecoderRegistry;
use file_ops::{ActiveFileOp, FileOpKind, FolderClipboard, FolderPropertiesTask};
use gpu_pipeline::GpuViewerResources;
use thumbnail_worker::{discover_media_files, ThumbnailLoader, WorkerMessage};
use types::*;
use ui_browser::JustifiedLayout;
use ui_tree::{DirectoryTree, FolderAction};
use zoom_engine::ZoomEngine;

pub const MIN_THUMB_SIZE: f32 = 60.0;
pub const MAX_THUMB_SIZE: f32 = 420.0;
/// Hard GPU VRAM cap for browser thumbnail textures (256 MB ≈ 160–220 768px thumbnails).
/// Far-offscreen textures are evicted while preserving dimensions/EXIF, preventing wgpu OOM
/// even in 10,000+ photo folders.
const MAX_GPU_THUMB_BYTES: usize = 256 * 1024 * 1024;
const TARGET_GPU_THUMB_BYTES: usize = 200 * 1024 * 1024;
/// Separate cap for tiny Tier-1 embedded EXIF previews (~75 KB each; 128 MB ≈ 1,700 previews).
const MAX_GPU_PREVIEW_BYTES: usize = 64 * 1024 * 1024;
const TARGET_GPU_PREVIEW_BYTES: usize = 48 * 1024 * 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SelectionFocus {
    Folder,
    File,
}

#[derive(Clone)]
pub struct FilePropertiesData {
    pub path: PathBuf,
    pub relative_subfolder: Option<String>,
    pub format: String,
    pub size: u64,
    pub created_str: String,
    pub modified_str: String,
    pub dimensions: Option<(u32, u32)>,
    pub resolution_mp: Option<f32>,
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
}

#[derive(Clone)]
pub struct MultiPropertiesData {
    pub count: usize,
    pub total_bytes: u64,
    pub format_counts: Vec<(String, usize)>,
}

pub enum FolderModal {
    NewFolder {
        parent: PathBuf,
        name_input: String,
        error: Option<String>,
        focus_requested: bool,
    },
    Rename {
        target: PathBuf,
        is_dir: bool,
        name_input: String,
        error: Option<String>,
        focus_requested: bool,
    },
    DeleteConfirm {
        paths: Vec<PathBuf>,
        permanent: bool,
    },
    CopyMovePicker {
        srcs: Vec<PathBuf>,
        is_move: bool,
        tree: DirectoryTree,
        dest_input: String,
        new_subfolder_input: String,
        error: Option<String>,
    },
    Properties(FolderPropertiesTask),
    FileProperties(FilePropertiesData),
    MultiProperties(MultiPropertiesData),
    FirstRunSetup {
        assoc_files: bool,
        explorer_menu: bool,
    },
    Settings,
    UpdateAvailable(updater::UpdateInfo),
}

pub struct PhotoViewerApp {
    pub state: AppState,
    pub decoders: Arc<DecoderRegistry>,
    pub config: AppConfig,
    pub dark_mode: bool,
    pub titlebar_synced: bool,
    pub current_directory: Option<PathBuf>,
    pub include_subfolders: bool,
    pub path_input: String,
    pub thumbnail_loader: Option<ThumbnailLoader>,
    pub viewer_cache: Option<ViewerCache>,
    pub photos: Vec<PhotoInfo>,
    pub photo_index: HashMap<PathBuf, usize>,
    pub selected_photos: HashSet<PathBuf>,
    pub selection_anchor: Option<usize>,
    pub active_focus: SelectionFocus,
    pub sort_by: SortCriteria,
    pub sort_asc: bool,
    pub is_scanning: bool,
    pub scan_start: Option<Instant>,
    pub scan_time: f32,
    pub processed_files: usize,
    pub processed_bytes: u64,
    pub total_bytes: u64,
    pub embedded_preview_count: usize,
    pub embedded_preview_total_ms: f64,
    pub full_decode_count: usize,
    pub full_decode_total_ms: f64,
    pub video_decode_count: usize,
    pub video_decode_total_ms: f64,
    pub show_info_overlay: bool,
    pub cas_sharpness: f32,
    pub cache_read_ahead: usize,
    pub zoom_engine: ZoomEngine,
    pub show_thumbnail_strip: bool,
    pub thumb_size: f32,
    pub layout_version: u64,
    pub justified_layout: JustifiedLayout,
    pub tile_anim_rects: HashMap<PathBuf, egui::Rect>,
    pub last_scroll_y: f32,
    pub last_zoom_anchor: Option<(usize, f32)>,
    pub last_centered_idx: Option<usize>,
    pub viewer_decode_debounce: Option<(usize, Instant)>,
    pub last_presented_image_id: Option<u64>,
    pub last_visible_range: Option<(usize, usize)>,
    pub gpu_thumb_bytes: usize,
    pub gpu_preview_bytes: usize,
    pub pending_sort: bool,
    pub directory_tree: DirectoryTree,
    pub clipboard: Option<FolderClipboard>,
    pub active_file_op: Option<ActiveFileOp>,
    pub status_toast: Option<(String, bool, Instant)>,
    pub active_modal: Option<FolderModal>,
    pub startup_open_file: Option<PathBuf>,
    pub active_update_check: Option<updater::ActiveUpdateCheck>,
    pub available_update: Option<updater::UpdateInfo>,
    pub active_update_download: Option<updater::ActiveUpdateDownload>,
}

pub fn apply_theme(ctx: &egui::Context, dark: bool) {
    if dark {
        let mut v = egui::Visuals::dark();
        v.panel_fill = egui::Color32::from_rgb(20, 22, 26);
        v.window_fill = egui::Color32::from_rgb(26, 29, 35);
        v.extreme_bg_color = egui::Color32::from_rgb(13, 15, 19);
        v.faint_bg_color = egui::Color32::from_rgb(30, 34, 41);
        v.selection.bg_fill = egui::Color32::from_rgb(45, 110, 200);
        v.selection.stroke = egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(115, 185, 255));
        v.widgets.noninteractive.bg_fill = egui::Color32::from_rgb(24, 27, 32);
        v.widgets.noninteractive.bg_stroke =
            egui::Stroke::new(1.0_f32, egui::Color32::from_rgb(42, 46, 54));
        v.widgets.inactive.bg_fill = egui::Color32::from_rgb(34, 38, 46);
        v.widgets.hovered.bg_fill = egui::Color32::from_rgb(46, 52, 64);
        v.widgets.active.bg_fill = egui::Color32::from_rgb(56, 66, 82);
        ctx.set_visuals_of(egui::Theme::Dark, v);
        ctx.set_theme(egui::Theme::Dark);
    } else {
        ctx.set_theme(egui::Theme::Light);
    }
    let _ = sync_windows_titlebar(dark);
}

/// Forces Windows 11 DWM to immediately paint the dark/light native titlebar and caption buttons
/// (`— □ ✕`). Returns `true` once our own thread's active HWND has been updated.
#[cfg(windows)]
fn sync_windows_titlebar(dark: bool) -> bool {
    #[link(name = "user32")]
    extern "system" {
        fn GetActiveWindow() -> isize;
        fn SendMessageW(hwnd: isize, msg: u32, wparam: usize, lparam: isize) -> isize;
        fn SetWindowPos(
            hwnd: isize,
            hwnd_insert_after: isize,
            x: i32,
            y: i32,
            cx: i32,
            cy: i32,
            flags: u32,
        ) -> i32;
    }
    #[link(name = "dwmapi")]
    extern "system" {
        fn DwmSetWindowAttribute(
            hwnd: isize,
            dw_attribute: u32,
            pv_attribute: *const u32,
            cb_attribute: u32,
        ) -> i32;
    }

    const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
    const DWMWA_CAPTION_COLOR: u32 = 35;
    const DWMWA_TEXT_COLOR: u32 = 36;
    const DWMWA_COLOR_DEFAULT: u32 = 0xFFFF_FFFF;
    const WM_NCACTIVATE: u32 = 0x0086;
    const SWP_NOSIZE: u32 = 0x0001;
    const SWP_NOMOVE: u32 = 0x0002;
    const SWP_NOZORDER: u32 = 0x0004;
    const SWP_NOACTIVATE: u32 = 0x0010;
    const SWP_FRAMECHANGED: u32 = 0x0020;

    unsafe {
        // GetActiveWindow() only returns our own thread's visible active window (never PowerShell).
        // Before winit makes the window visible on frame 1, this returns 0 so we retry once shown.
        let hwnd = GetActiveWindow();
        if hwnd == 0 {
            return false;
        }
        let dark_val: u32 = if dark { 1 } else { 0 };
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_USE_IMMERSIVE_DARK_MODE,
            &dark_val as *const u32,
            std::mem::size_of::<u32>() as u32,
        );
        // Explicitly set Windows 11 DWMWA_CAPTION_COLOR (0x00BBGGRR matching #14161A)
        // which forces an immediate titlebar repaint on Windows 11 without needing Alt-Tab.
        let caption_color: u32 = if dark { 0x001A_1614 } else { DWMWA_COLOR_DEFAULT };
        let text_color: u32 = if dark { 0x00F0_F0F0 } else { DWMWA_COLOR_DEFAULT };
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_CAPTION_COLOR,
            &caption_color as *const u32,
            std::mem::size_of::<u32>() as u32,
        );
        let _ = DwmSetWindowAttribute(
            hwnd,
            DWMWA_TEXT_COLOR,
            &text_color as *const u32,
            std::mem::size_of::<u32>() as u32,
        );
        let _ = SendMessageW(hwnd, WM_NCACTIVATE, 0, 0);
        let _ = SendMessageW(hwnd, WM_NCACTIVATE, 1, 0);
        let _ = SetWindowPos(
            hwnd,
            0,
            0,
            0,
            0,
            0,
            SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOACTIVATE | SWP_FRAMECHANGED,
        );
        true
    }
}

#[cfg(not(windows))]
fn sync_windows_titlebar(_dark: bool) -> bool {
    true
}

impl PhotoViewerApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        updater::cleanup_old_exe_on_startup();
        bidi::install_system_fonts(&cc.egui_ctx);
        apply_theme(&cc.egui_ctx, true);

        if let Some(wgpu_state) = &cc.wgpu_render_state {
            GpuViewerResources::init(wgpu_state);
        }

        let config = AppConfig::load();
        win_integration::refresh_paths_if_enabled(
            config.associate_files,
            config.explorer_context_menu,
        );

        // Parse optional CLI argument (file or folder passed from Explorer / Open With)
        let cli_arg = std::env::args_os().nth(1).map(PathBuf::from);
        let (startup_dir, startup_open_file) = match cli_arg {
            Some(p) if p.is_file() => (p.parent().map(|d| d.to_path_buf()), Some(p)),
            Some(p) if p.is_dir() => (Some(p), None),
            _ => (None, None),
        };

        let start_path = startup_dir
            .clone()
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")));

        let active_update_check = if config.auto_check_updates {
            Some(updater::start_update_check(true, cc.egui_ctx.clone()))
        } else {
            None
        };

        let initial_modal = if !config.first_run_done && startup_open_file.is_none() {
            Some(FolderModal::FirstRunSetup {
                assoc_files: true,
                explorer_menu: true,
            })
        } else {
            None
        };

        let mut app = Self {
            state: AppState::Browser,
            decoders: Arc::new(DecoderRegistry::with_defaults()),
            config,
            dark_mode: true,
            titlebar_synced: false,
            current_directory: None,
            include_subfolders: false,
            path_input: start_path.to_string_lossy().to_string(),
            thumbnail_loader: None,
            viewer_cache: None,
            photos: Vec::new(),
            photo_index: HashMap::new(),
            selected_photos: HashSet::new(),
            selection_anchor: None,
            active_focus: SelectionFocus::Folder,
            sort_by: SortCriteria::Name,
            sort_asc: true,
            is_scanning: false,
            scan_start: None,
            scan_time: 0.0,
            processed_files: 0,
            processed_bytes: 0,
            total_bytes: 0,
            embedded_preview_count: 0,
            embedded_preview_total_ms: 0.0,
            full_decode_count: 0,
            full_decode_total_ms: 0.0,
            video_decode_count: 0,
            video_decode_total_ms: 0.0,
            show_info_overlay: false,
            cas_sharpness: 0.35,
            cache_read_ahead: 6,
            zoom_engine: ZoomEngine::new(),
            show_thumbnail_strip: false,
            thumb_size: 160.0,
            layout_version: 0,
            justified_layout: JustifiedLayout::default(),
            tile_anim_rects: HashMap::new(),
            last_scroll_y: 0.0,
            last_zoom_anchor: None,
            last_centered_idx: None,
            viewer_decode_debounce: None,
            last_presented_image_id: None,
            last_visible_range: None,
            gpu_thumb_bytes: 0,
            gpu_preview_bytes: 0,
            pending_sort: false,
            directory_tree: DirectoryTree::new(start_path),
            clipboard: None,
            active_file_op: None,
            status_toast: None,
            active_modal: initial_modal,
            startup_open_file,
            active_update_check,
            available_update: None,
            active_update_download: None,
        };

        if let Some(dir) = startup_dir {
            app.navigate_to_folder(dir, false, cc.egui_ctx.clone());
        }

        app
    }

    pub fn set_toast(&mut self, msg: String, is_error: bool) {
        self.status_toast = Some((msg, is_error, Instant::now()));
    }

    fn calc_gpu_thumb_bytes(photos: &[PhotoInfo]) -> usize {
        photos
            .iter()
            .filter_map(|p| p.texture.as_ref())
            .map(|t| {
                let [w, h] = t.resolution();
                w * h * 4
            })
            .sum()
    }

    fn calc_gpu_preview_bytes(photos: &[PhotoInfo]) -> usize {
        photos
            .iter()
            .filter_map(|p| p.preview_texture.as_ref())
            .map(|t| {
                let [w, h] = t.resolution();
                w * h * 4
            })
            .sum()
    }

    /// Evict farthest offscreen GPU thumbnail textures when VRAM exceeds `MAX_GPU_THUMB_BYTES`
    /// and throttle offscreen background prefetching until headroom returns.
    pub fn enforce_thumb_vram_budget(&mut self, focus_range: Option<(usize, usize)>) {
        if self.gpu_thumb_bytes > MAX_GPU_THUMB_BYTES {
            let (vis_start, vis_end) = focus_range.unwrap_or((0, 0));
            let center = (vis_start + vis_end) / 2;

            let mut candidates: Vec<(usize, usize, usize)> = self
                .photos
                .iter()
                .enumerate()
                .filter_map(|(idx, p)| {
                    // Never evict tiles currently in or immediately adjacent to the viewport
                    if idx + 24 >= vis_start && idx <= vis_end + 24 {
                        return None;
                    }
                    let tex = p.texture.as_ref()?;
                    let [w, h] = tex.resolution();
                    let bytes = w * h * 4;
                    let dist = idx.abs_diff(center);
                    Some((dist, idx, bytes))
                })
                .collect();

            // Evict farthest textures first
            candidates.sort_by(|a, b| b.0.cmp(&a.0));

            let mut evicted_paths = Vec::new();
            for (_, idx, bytes) in candidates {
                if self.gpu_thumb_bytes <= TARGET_GPU_THUMB_BYTES {
                    break;
                }
                self.photos[idx].texture = None;
                self.gpu_thumb_bytes = self.gpu_thumb_bytes.saturating_sub(bytes);
                evicted_paths.push(self.photos[idx].meta.path.clone());
            }

            if !evicted_paths.is_empty() {
                if let Some(loader) = &self.thumbnail_loader {
                    loader.mark_evicted(&evicted_paths);
                }
            }
        }

        // Also guard tiny Tier-1 preview VRAM in massive 5,000+ photo directories
        if self.gpu_preview_bytes > MAX_GPU_PREVIEW_BYTES {
            let (vis_start, vis_end) = focus_range.unwrap_or((0, 0));
            let center = (vis_start + vis_end) / 2;
            let mut prev_cands: Vec<(usize, usize, usize)> = self
                .photos
                .iter()
                .enumerate()
                .filter_map(|(idx, p)| {
                    if idx + 120 >= vis_start && idx <= vis_end + 120 {
                        return None;
                    }
                    let tex = p.preview_texture.as_ref()?;
                    let [w, h] = tex.resolution();
                    Some((idx.abs_diff(center), idx, w * h * 4))
                })
                .collect();
            prev_cands.sort_by(|a, b| b.0.cmp(&a.0));
            for (_, idx, bytes) in prev_cands {
                if self.gpu_preview_bytes <= TARGET_GPU_PREVIEW_BYTES {
                    break;
                }
                self.photos[idx].preview_texture = None;
                self.gpu_preview_bytes = self.gpu_preview_bytes.saturating_sub(bytes);
            }
        }

        if let Some(loader) = &self.thumbnail_loader {
            // Once the HQ VRAM window is nearly full, pause offscreen HQ background prefetching;
            // Tier-1 embedded previews still cover the whole folder and HQ upgrades run lazily on scroll.
            loader.set_bg_throttled(self.gpu_thumb_bytes >= TARGET_GPU_THUMB_BYTES);
        }
    }

    /// Returns currently selected photos in current sorted grid order.
    pub fn selected_photos_in_order(&self) -> Vec<PathBuf> {
        if self.selected_photos.is_empty() {
            return Vec::new();
        }
        self.photos
            .iter()
            .filter(|p| self.selected_photos.contains(&p.meta.path))
            .map(|p| p.meta.path.clone())
            .collect()
    }

    /// Gentle discrete wheel-notch step (~7% per notch) for Ctrl+MouseWheel.
    pub fn adjust_thumb_size_step(&mut self, direction: f32) {
        if direction == 0.0 {
            return;
        }
        let factor = if direction > 0.0 { 1.07 } else { 1.0 / 1.07 };
        self.adjust_thumb_size_factor(factor);
    }

    /// Smooth multiplicative resize factor (used by both wheel steps and trackpad pinch).
    pub fn adjust_thumb_size_factor(&mut self, factor: f32) {
        let new_size = (self.thumb_size * factor).clamp(MIN_THUMB_SIZE, MAX_THUMB_SIZE);
        if (new_size - self.thumb_size).abs() > 0.1 {
            self.thumb_size = new_size;
            self.last_visible_range = None;
        }
    }

    fn rebuild_photo_index(photos: &[PhotoInfo], photo_index: &mut HashMap<PathBuf, usize>) {
        photo_index.clear();
        photo_index.reserve(photos.len());
        for (i, p) in photos.iter().enumerate() {
            photo_index.insert(p.meta.path.clone(), i);
        }
    }

    pub fn poll_background_workers(&mut self, ctx: &egui::Context) {
        // Poll GitHub Releases update check
        let mut update_outcome = None;
        let mut update_silent = true;
        if let Some(check) = &self.active_update_check {
            if let Ok(out) = check.receiver.try_recv() {
                update_outcome = Some(out);
                update_silent = check.silent;
            }
        }
        if let Some(outcome) = update_outcome {
            self.active_update_check = None;
            match outcome {
                updater::UpdateCheckOutcome::Available(info) => {
                    self.available_update = Some(info.clone());
                    if !update_silent {
                        self.active_modal = Some(FolderModal::UpdateAvailable(info));
                    }
                }
                updater::UpdateCheckOutcome::UpToDate => {
                    if !update_silent {
                        self.set_toast(
                            format!("Flint v{} is up to date.", updater::CURRENT_VERSION),
                            false,
                        );
                    }
                }
                updater::UpdateCheckOutcome::Error(err) => {
                    if !update_silent {
                        self.set_toast(err, true);
                    }
                }
            }
        }

        let mut finished_op = None;
        if let Some(op) = &self.active_file_op {
            if let Ok(res) = op.receiver.try_recv() {
                finished_op = Some(res);
            }
        }
        if let Some(res) = finished_op {
            self.active_file_op = None;
            self.set_toast(res.message, res.is_error);

            let removed_set: HashSet<PathBuf> = res.removed_srcs.iter().cloned().collect();

            if !removed_set.is_empty() {
                if let Some(FolderClipboard::Cut(cut_list)) = &self.clipboard {
                    if cut_list.iter().any(|p| removed_set.contains(p)) {
                        self.clipboard = None;
                    }
                }
            }

            if res.any_dir {
                for (old_p, new_p) in &res.moved_pairs {
                    self.config.rename_path_references(old_p, new_p);
                }
                let moved_olds: HashSet<&PathBuf> =
                    res.moved_pairs.iter().map(|(o, _)| o).collect();
                for removed in &res.removed_srcs {
                    if !moved_olds.contains(removed) {
                        self.config.remove_favorite(removed);
                    }
                }

                self.directory_tree.refresh(ctx);

                if let Some(cur) = self.current_directory.clone() {
                    if let Some((old_p, new_p)) = res
                        .moved_pairs
                        .iter()
                        .find(|(old_p, _)| cur == *old_p || cur.starts_with(old_p))
                    {
                        let target = if cur == *old_p {
                            new_p.clone()
                        } else {
                            cur.strip_prefix(old_p)
                                .map(|rel| new_p.join(rel))
                                .unwrap_or_else(|_| new_p.clone())
                        };
                        self.navigate_to_folder(target, self.include_subfolders, ctx.clone());
                    } else if let Some(removed) = res
                        .removed_srcs
                        .iter()
                        .find(|r| cur == **r || cur.starts_with(r))
                    {
                        if let Some(parent) = removed.parent() {
                            self.navigate_to_folder(parent.to_path_buf(), false, ctx.clone());
                        } else {
                            self.photos.clear();
                            self.photo_index.clear();
                            self.selected_photos.clear();
                            self.selection_anchor = None;
                            self.tile_anim_rects.clear();
        self.last_scroll_y = 0.0;
        self.last_zoom_anchor = None;
                            self.current_directory = None;
                            self.layout_version = self.layout_version.wrapping_add(1);
                        }
                    }
                }
            } else {
                if !removed_set.is_empty() {
                    let before_len = self.photos.len();
                    self.photos.retain(|p| !removed_set.contains(&p.meta.path));
                    if self.photos.len() != before_len {
                        self.total_bytes = self.photos.iter().map(|p| p.meta.size).sum();
                        Self::rebuild_photo_index(&self.photos, &mut self.photo_index);
                        for r in &removed_set {
                            self.selected_photos.remove(r);
                            self.tile_anim_rects.remove(r);
                        }
                        if self.selected_photos.is_empty() {
                            self.selection_anchor = None;
                        }
                        self.layout_version = self.layout_version.wrapping_add(1);
                        self.last_visible_range = None;
                    }
                }

                if let Some(cur_dir) = self.current_directory.clone() {
                    let any_into_current = res.new_paths.iter().any(|new_p| {
                        new_p.parent() == Some(cur_dir.as_path())
                            || (self.include_subfolders && new_p.starts_with(&cur_dir))
                    });
                    if any_into_current {
                        self.load_directory(cur_dir, self.include_subfolders, ctx.clone());
                    }
                }
            }
        }

        if let Some((_, is_err, ts)) = &self.status_toast {
            let ttl = if *is_err { 7.0 } else { 4.5 };
            if ts.elapsed().as_secs_f32() > ttl {
                self.status_toast = None;
            }
        }

        let mut needs_sorting = false;
        let mut sync_bg_order = false;
        let mut layout_dirty = false;

        if let Some(loader) = &self.thumbnail_loader {
            while let Ok(msg) = loader.receiver.try_recv() {
                match msg {
                    WorkerMessage::Discovery(metas) => {
                        self.scan_start = Some(Instant::now());
                        self.scan_time = 0.0;
                        self.is_scanning = true;
                        self.processed_files = 0;
                        self.processed_bytes = 0;
                        self.embedded_preview_count = 0;
                        self.embedded_preview_total_ms = 0.0;
                        self.full_decode_count = 0;
                        self.full_decode_total_ms = 0.0;
                        self.video_decode_count = 0;
                        self.video_decode_total_ms = 0.0;
                        self.total_bytes = metas.iter().map(|m| m.size).sum();

                        let mut existing: HashMap<PathBuf, PhotoInfo> = self
                            .photos
                            .drain(..)
                            .map(|p| (p.meta.path.clone(), p))
                            .collect();

                        self.photos = metas
                            .into_iter()
                            .map(|meta| {
                                if let Some(mut old) = existing.remove(&meta.path) {
                                    if old.meta.size == meta.size
                                        && old.meta.modified == meta.modified
                                        && old.texture.is_some()
                                    {
                                        old.meta = meta;
                                        return old;
                                    }
                                }
                                PhotoInfo {
                                    meta,
                                    texture: None,
                                    preview_texture: None,
                                    preview_jpeg: None,
                                    resolution_mp: None,
                                    dimensions: None,
                                    exif_make: None,
                                    exif_model: None,
                                    exif_iso: None,
                                }
                            })
                            .collect();
                        Self::rebuild_photo_index(&self.photos, &mut self.photo_index);
                        self.gpu_thumb_bytes = Self::calc_gpu_thumb_bytes(&self.photos);
                        self.gpu_preview_bytes = Self::calc_gpu_preview_bytes(&self.photos);
                        self.selected_photos
                            .retain(|p| self.photo_index.contains_key(p));
                        if self.selected_photos.is_empty() {
                            self.selection_anchor = None;
                        }
                        self.last_visible_range = None;
                        layout_dirty = true;
                        needs_sorting = true;
                        sync_bg_order = true;
                    }
                    WorkerMessage::HeaderPreviewBatch(batch) => {
                        let mut any_new_dims = false;
                        let mut any_new_preview = false;
                        for item in batch {
                            if let Some(&idx) = self.photo_index.get(&item.file_path) {
                                if let Some(photo) = self.photos.get_mut(idx) {
                                    if photo.dimensions.is_none() {
                                        photo.dimensions = Some((item.orig_width, item.orig_height));
                                        photo.resolution_mp = Some(
                                            (item.orig_width as f32 * item.orig_height as f32)
                                                / 1_000_000.0,
                                        );
                                        any_new_dims = true;
                                    }
                                    if photo.exif_make.is_none() {
                                        photo.exif_make = item.exif_make;
                                    }
                                    if photo.exif_model.is_none() {
                                        photo.exif_model = item.exif_model;
                                    }
                                    if photo.exif_iso.is_none() {
                                        photo.exif_iso = item.exif_iso;
                                    }
                                    if photo.preview_jpeg.is_none() {
                                        if let Some(pjpeg) = item.preview_jpeg {
                                            photo.preview_jpeg = Some(pjpeg);
                                            self.embedded_preview_count += 1;
                                            self.embedded_preview_total_ms += item.decode_ms;
                                            any_new_preview = true;
                                        }
                                    }
                                }
                            }
                        }
                        if any_new_dims || any_new_preview {
                            layout_dirty = true;
                            if any_new_dims && self.sort_by == SortCriteria::Resolution {
                                needs_sorting = true;
                                sync_bg_order = true;
                            }
                        }
                    }
                    WorkerMessage::Thumbnail(result) => {
                        if let Some(&idx) = self.photo_index.get(&result.file_path) {
                            if let Some(photo) = self.photos.get_mut(idx) {
                                let image = egui::ColorImage::from_rgba_unmultiplied(
                                    [result.thumb_width, result.thumb_height],
                                    &result.pixels,
                                );

                                if let Some(old_tex) = photo.texture.take() {
                                    let [ow, oh] = old_tex.resolution();
                                    self.gpu_thumb_bytes =
                                        self.gpu_thumb_bytes.saturating_sub(ow * oh * 4);
                                }
                                let new_tex = ctx.load_texture(
                                    result.file_path.to_string_lossy(),
                                    image,
                                    egui::TextureOptions::LINEAR,
                                );
                                let [nw, nh] = new_tex.resolution();
                                self.gpu_thumb_bytes += nw * nh * 4;
                                photo.texture = Some(new_tex);

                                photo.resolution_mp = Some(
                                    (result.orig_width as f32 * result.orig_height as f32)
                                        / 1_000_000.0,
                                );
                                photo.dimensions = Some((result.orig_width, result.orig_height));
                                photo.exif_make = result.exif_make;
                                photo.exif_model = result.exif_model;
                                photo.exif_iso = result.exif_iso;
                                self.processed_bytes += photo.meta.size;
                                layout_dirty = true;
                            }
                        }

                        self.processed_files += 1;
                        if result.is_video {
                            self.video_decode_count += 1;
                            self.video_decode_total_ms += result.decode_ms;
                        } else if result.used_embedded_preview {
                            self.embedded_preview_count += 1;
                            self.embedded_preview_total_ms += result.decode_ms;
                        } else {
                            self.full_decode_count += 1;
                            self.full_decode_total_ms += result.decode_ms;
                        }

                        if self.is_scanning {
                            self.scan_time = self
                                .scan_start
                                .map(|s| s.elapsed().as_secs_f32())
                                .unwrap_or(0.0);
                        }

                        if self.sort_by == SortCriteria::Resolution {
                            needs_sorting = true;
                        }
                    }
                    WorkerMessage::Finished => {
                        self.is_scanning = false;
                        if let Some(start) = self.scan_start {
                            self.scan_time = start.elapsed().as_secs_f32();
                        }
                    }
                }
            }
        }

        if layout_dirty {
            self.layout_version = self.layout_version.wrapping_add(1);
            self.enforce_thumb_vram_budget(self.last_visible_range);
        }

        if needs_sorting {
            if self.state == AppState::Browser {
                self.sort_photos(sync_bg_order);
            } else {
                self.pending_sort = true;
            }
        }

        // If launched by double-clicking a photo file in Explorer, jump straight into fullscreen!
        if !self.photos.is_empty() {
            if let Some(open_path) = self.startup_open_file.take() {
                let target_idx = self
                    .photo_index
                    .get(&open_path)
                    .copied()
                    .or_else(|| {
                        let canon = std::fs::canonicalize(&open_path).ok()?;
                        self.photos
                            .iter()
                            .position(|p| std::fs::canonicalize(&p.meta.path).ok() == Some(canon.clone()))
                    })
                    .unwrap_or(0);

                let is_hdd = if let Some(loader) = &self.thumbnail_loader {
                    loader.pause();
                    loader.is_hdd
                } else {
                    false
                };
                let paths: Vec<PathBuf> = self.photos.iter().map(|p| p.meta.path.clone()).collect();
                self.zoom_engine.reset();
                self.viewer_decode_debounce = None;
                self.last_presented_image_id = None;
                self.viewer_cache = Some(ViewerCache::new(
                    paths,
                    target_idx,
                    ctx.clone(),
                    Arc::clone(&self.decoders),
                    self.cache_read_ahead,
                    is_hdd,
                ));
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));
                self.state = AppState::Viewer {
                    displayed: target_idx,
                    target: target_idx,
                    is_loading_first_view: true,
                };
            }
        }
    }

    pub fn sort_photos(&mut self, update_worker_order: bool) {
        self.photos.sort_by(|a, b| {
            let cmp = match self.sort_by {
                SortCriteria::Name => a.meta.path.cmp(&b.meta.path),
                SortCriteria::Type => a.meta.format.cmp(&b.meta.format),
                SortCriteria::Size => a.meta.size.cmp(&b.meta.size),
                SortCriteria::Created => a.meta.created.cmp(&b.meta.created),
                SortCriteria::Modified => a.meta.modified.cmp(&b.meta.modified),
                SortCriteria::Resolution => {
                    let res_a = a.resolution_mp.unwrap_or(0.0);
                    let res_b = b.resolution_mp.unwrap_or(0.0);
                    res_a
                        .partial_cmp(&res_b)
                        .unwrap_or(std::cmp::Ordering::Equal)
                }
            };
            if self.sort_asc {
                cmp
            } else {
                cmp.reverse()
            }
        });
        Self::rebuild_photo_index(&self.photos, &mut self.photo_index);
        self.layout_version = self.layout_version.wrapping_add(1);
        self.last_visible_range = None;

        if update_worker_order && self.is_scanning {
            if let Some(loader) = &self.thumbnail_loader {
                let ordered: Vec<PathBuf> = self
                    .photos
                    .iter()
                    .filter(|p| p.texture.is_none())
                    .map(|p| p.meta.path.clone())
                    .collect();
                loader.set_background_order(ordered);
            }
        }
    }

    pub fn load_directory(&mut self, path: PathBuf, include_subfolders: bool, ctx: egui::Context) {
        if let Some(loader) = &self.thumbnail_loader {
            loader.cancel();
        }
        self.photos.clear();
        self.photo_index.clear();
        self.selected_photos.clear();
        self.gpu_thumb_bytes = 0;
        self.gpu_preview_bytes = 0;
        self.selection_anchor = None;
        self.tile_anim_rects.clear();
        self.layout_version = self.layout_version.wrapping_add(1);
        self.last_visible_range = None;
        self.embedded_preview_count = 0;
        self.embedded_preview_total_ms = 0.0;
        self.full_decode_count = 0;
        self.full_decode_total_ms = 0.0;
        self.video_decode_count = 0;
        self.video_decode_total_ms = 0.0;
        self.include_subfolders = include_subfolders;
        self.current_directory = Some(path.clone());
        self.path_input = path.to_string_lossy().to_string();
        self.thumbnail_loader = Some(ThumbnailLoader::new(
            path,
            include_subfolders,
            ctx,
            Arc::clone(&self.decoders),
        ));
    }

    pub fn navigate_to_folder(
        &mut self,
        path: PathBuf,
        include_subfolders: bool,
        ctx: egui::Context,
    ) {
        self.active_focus = SelectionFocus::Folder;
        self.directory_tree.expand_to_path(&ctx, &path);
        self.load_directory(path, include_subfolders, ctx);
    }

    pub fn refresh_browser(&mut self, ctx: egui::Context) {
        self.directory_tree.refresh(&ctx);
        if let Some(dir) = self.current_directory.clone() {
            if dir.exists() {
                self.load_directory(dir, self.include_subfolders, ctx);
            }
        }
        self.set_toast("Refreshed folders and files.".to_string(), false);
    }

    pub fn refresh_in_viewer(
        &mut self,
        ctx: egui::Context,
        displayed: &mut usize,
        target: &mut usize,
    ) {
        self.directory_tree.refresh(&ctx);
        let Some(dir) = self.current_directory.clone() else {
            return;
        };

        let current_path = self.photos.get(*target).map(|p| p.meta.path.clone());

        let (_, metas) = discover_media_files(&dir, self.include_subfolders, &self.decoders);

        let mut old_map: HashMap<PathBuf, PhotoInfo> = self
            .photos
            .drain(..)
            .map(|p| (p.meta.path.clone(), p))
            .collect();

        let mut has_new_untextured = false;
        self.total_bytes = metas.iter().map(|m| m.size).sum();
        self.photos = metas
            .into_iter()
            .map(|meta| {
                if let Some(mut old) = old_map.remove(&meta.path) {
                    if old.meta.size == meta.size
                        && old.meta.modified == meta.modified
                        && old.texture.is_some()
                    {
                        old.meta = meta;
                        return old;
                    }
                }
                has_new_untextured = true;
                PhotoInfo {
                    meta,
                    texture: None,
                    preview_texture: None,
                    preview_jpeg: None,
                    resolution_mp: None,
                    dimensions: None,
                    exif_make: None,
                    exif_model: None,
                    exif_iso: None,
                }
            })
            .collect();

        self.sort_photos(false);

        let new_idx = current_path
            .as_ref()
            .and_then(|p| self.photo_index.get(p).copied())
            .unwrap_or_else(|| (*target).min(self.photos.len().saturating_sub(1)));

        *displayed = new_idx;
        *target = new_idx;
        self.last_centered_idx = None;
        self.zoom_engine.reset();

        self.viewer_decode_debounce = None;
        self.last_presented_image_id = None;
        if !self.photos.is_empty() {
            let paths: Vec<PathBuf> = self.photos.iter().map(|p| p.meta.path.clone()).collect();
            let is_hdd = self
                .thumbnail_loader
                .as_ref()
                .map(|l| l.is_hdd)
                .unwrap_or(false);
            self.viewer_cache = Some(ViewerCache::new(
                paths,
                new_idx,
                ctx.clone(),
                Arc::clone(&self.decoders),
                self.cache_read_ahead,
                is_hdd,
            ));
        } else {
            self.viewer_cache = None;
        }

        if has_new_untextured {
            if let Some(loader) = &self.thumbnail_loader {
                loader.cancel();
            }
            let loader = ThumbnailLoader::new(
                dir,
                self.include_subfolders,
                ctx,
                Arc::clone(&self.decoders),
            );
            // Keep all thumbnail work paused while still inside fullscreen viewer
            loader.pause();
            self.thumbnail_loader = Some(loader);
        }
    }

    pub fn open_copy_move_picker(&mut self, srcs: Vec<PathBuf>, is_move: bool, ctx: &egui::Context) {
        if srcs.is_empty() {
            return;
        }
        let start = self
            .config
            .recent_destinations
            .first()
            .cloned()
            .or_else(|| srcs[0].parent().map(|p| p.to_path_buf()))
            .unwrap_or_else(|| srcs[0].clone());
        let dest_input = start.to_string_lossy().to_string();
        let mut tree = DirectoryTree::new_picker(start.clone());
        tree.expand_to_path(ctx, &start);
        self.active_modal = Some(FolderModal::CopyMovePicker {
            srcs,
            is_move,
            tree,
            dest_input,
            new_subfolder_input: String::new(),
            error: None,
        });
    }

    pub fn handle_folder_action(&mut self, action: FolderAction, ctx: egui::Context) {
        match action {
            FolderAction::ToggleFavorite(path) => {
                let added = self.config.toggle_favorite(path.clone());
                let name = path.file_name().unwrap_or_default().to_string_lossy();
                self.set_toast(
                    if added {
                        format!("Added '{}' to Favorites.", name)
                    } else {
                        format!("Removed '{}' from Favorites.", name)
                    },
                    false,
                );
            }
            FolderAction::Cut(paths) => {
                if paths.is_empty() {
                    return;
                }
                let msg = if paths.len() == 1 {
                    format!(
                        "Cut '{}'",
                        paths[0].file_name().unwrap_or_default().to_string_lossy()
                    )
                } else {
                    format!("Cut {} items", paths.len())
                };
                self.clipboard = Some(FolderClipboard::Cut(paths));
                self.set_toast(msg, false);
            }
            FolderAction::Copy(paths) => {
                if paths.is_empty() {
                    return;
                }
                let msg = if paths.len() == 1 {
                    format!(
                        "Copied '{}'",
                        paths[0].file_name().unwrap_or_default().to_string_lossy()
                    )
                } else {
                    format!("Copied {} items", paths.len())
                };
                self.clipboard = Some(FolderClipboard::Copy(paths));
                self.set_toast(msg, false);
            }
            FolderAction::PasteInto(dst_parent) => {
                if let Some(cb) = self.clipboard.clone() {
                    let op = match cb {
                        FolderClipboard::Copy(srcs) => FileOpKind::CopyEntries { srcs, dst_parent },
                        FolderClipboard::Cut(srcs) => FileOpKind::MoveEntries { srcs, dst_parent },
                    };
                    self.active_file_op = Some(ActiveFileOp::start(op, ctx));
                }
            }
            FolderAction::NewFolderIn(parent) => {
                self.active_modal = Some(FolderModal::NewFolder {
                    parent,
                    name_input: String::new(),
                    error: None,
                    focus_requested: true,
                });
            }
            FolderAction::CopyToDialog(srcs) => {
                self.open_copy_move_picker(srcs, false, &ctx);
            }
            FolderAction::MoveToDialog(srcs) => {
                self.open_copy_move_picker(srcs, true, &ctx);
            }
            FolderAction::RenameDialog(target) => {
                let is_dir = target.is_dir();
                let cur_name = target
                    .file_name()
                    .map(|n| n.to_string_lossy().to_string())
                    .unwrap_or_default();
                self.active_modal = Some(FolderModal::Rename {
                    target,
                    is_dir,
                    name_input: cur_name,
                    error: None,
                    focus_requested: true,
                });
            }
            FolderAction::DeleteDialog { paths, permanent } => {
                if !paths.is_empty() {
                    self.active_modal = Some(FolderModal::DeleteConfirm { paths, permanent });
                }
            }
            FolderAction::ShowSubfolders(path) => {
                self.navigate_to_folder(path, true, ctx);
            }
            FolderAction::OpenInFileManager(path) => {
                file_ops::open_in_file_manager(&path);
            }
            FolderAction::Properties(paths) => {
                if paths.len() == 1 {
                    let path = &paths[0];
                    if path.is_dir() {
                        let task = FolderPropertiesTask::start(
                            path.clone(),
                            Arc::clone(&self.decoders),
                            ctx,
                        );
                        self.active_modal = Some(FolderModal::Properties(task));
                    } else if let Some(&idx) = self.photo_index.get(path) {
                        let photo = &self.photos[idx];
                        let md = std::fs::metadata(path).ok();
                        let created_str = md
                            .as_ref()
                            .and_then(|m| m.created().ok())
                            .map(|t| {
                                let dt: chrono::DateTime<chrono::Local> = t.into();
                                dt.format("%Y-%m-%d %H:%M:%S").to_string()
                            })
                            .unwrap_or_else(|| "Unknown".to_string());
                        self.active_modal = Some(FolderModal::FileProperties(FilePropertiesData {
                            path: photo.meta.path.clone(),
                            relative_subfolder: photo.meta.relative_subfolder.clone(),
                            format: photo.meta.format.clone(),
                            size: photo.meta.size,
                            created_str,
                            modified_str: photo.meta.modified_str.clone(),
                            dimensions: photo.dimensions,
                            resolution_mp: photo.resolution_mp,
                            exif_make: photo.exif_make.clone(),
                            exif_model: photo.exif_model.clone(),
                            exif_iso: photo.exif_iso.clone(),
                        }));
                    }
                } else if paths.len() > 1 {
                    let mut total_bytes: u64 = 0;
                    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
                    for p in &paths {
                        if let Some(&idx) = self.photo_index.get(p) {
                            let photo = &self.photos[idx];
                            total_bytes += photo.meta.size;
                            *counts.entry(photo.meta.format.clone()).or_insert(0) += 1;
                        } else if let Ok(md) = std::fs::metadata(p) {
                            total_bytes += md.len();
                            *counts.entry("FILE".to_string()).or_insert(0) += 1;
                        }
                    }
                    let mut format_counts: Vec<(String, usize)> = counts.into_iter().collect();
                    format_counts.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    self.active_modal = Some(FolderModal::MultiProperties(MultiPropertiesData {
                        count: paths.len(),
                        total_bytes,
                        format_counts,
                    }));
                }
            }
        }
    }
}

impl eframe::App for PhotoViewerApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        if !self.titlebar_synced {
            if sync_windows_titlebar(self.dark_mode) {
                self.titlebar_synced = true;
            }
        }
        self.poll_background_workers(&ctx);

        let mut next_state = None;

        if self.state == AppState::Browser {
            next_state = ui_browser::render_browser(self, ui);
        } else if let AppState::Viewer {
            mut displayed,
            mut target,
            mut is_loading_first_view,
        } = self.state
        {
            let go_back = ui_viewer::render_viewer(
                self,
                ui,
                &mut displayed,
                &mut target,
                &mut is_loading_first_view,
            );

            if go_back {
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(false));
                next_state = Some(AppState::Browser);
                self.viewer_cache = None;
                self.viewer_decode_debounce = None;
                self.last_presented_image_id = None;
                if let Some(wgpu_state) = frame.wgpu_render_state() {
                    GpuViewerResources::clear_viewer_cache(wgpu_state);
                }
                self.zoom_engine.reset();
                self.last_visible_range = None;

                if let Some(loader) = &self.thumbnail_loader {
                    loader.resume();
                }
            } else {
                next_state = Some(AppState::Viewer {
                    displayed,
                    target,
                    is_loading_first_view,
                });
            }
        }

        if let Some(new_state) = next_state {
            self.state = new_state;

            if self.state == AppState::Browser && self.pending_sort {
                self.sort_photos(true);
                self.pending_sort = false;
            }
        }
    }
}

fn load_app_icon() -> Option<egui::IconData> {
    let png_bytes = include_bytes!("../assets/flint_64.png");
    let img = image::load_from_memory(png_bytes).ok()?.to_rgba8();
    let (width, height) = img.dimensions();
    Some(egui::IconData {
        rgba: img.into_raw(),
        width,
        height,
    })
}

fn main() -> eframe::Result<()> {
    let mut viewport = egui::ViewportBuilder::default().with_inner_size([1280.0, 800.0]);
    if let Some(icon) = load_app_icon() {
        viewport = viewport.with_icon(Arc::new(icon));
    }
    let options = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        viewport,
        ..Default::default()
    };
    eframe::run_native(
        "Flint",
        options,
        Box::new(|cc| Ok(Box::new(PhotoViewerApp::new(cc)))),
    )
}
