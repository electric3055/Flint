use std::collections::{HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::Instant;

use chrono::{DateTime, Local};
use crossbeam_channel::{unbounded, Receiver};
use eframe::egui;

use crate::decoders::DecoderRegistry;
use crate::storage_info::{is_hdd_path, IoLimiter};

/// 768px Lanczos3 thumbnails stay razor-sharp even on HiDPI screens at large row heights.
const THUMB_MAX_DIM: u32 = 768;

#[derive(Clone)]
pub struct FileMeta {
    pub path: PathBuf,
    pub relative_subfolder: Option<String>,
    pub format: String,
    pub size: u64,
    pub created: u64,
    pub modified: u64,
    pub modified_str: String,
}

pub struct ThumbnailResult {
    pub file_path: PathBuf,
    pub pixels: Vec<u8>,
    pub thumb_width: usize,
    pub thumb_height: usize,
    pub orig_width: u32,
    pub orig_height: u32,
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
    pub used_embedded_preview: bool,
    pub is_video: bool,
    pub decode_ms: f64,
}

pub struct HeaderPreviewResult {
    pub file_path: PathBuf,
    pub orig_width: u32,
    pub orig_height: u32,
    pub preview_jpeg: Option<(Vec<u8>, u8)>,
    pub exif_make: Option<String>,
    pub exif_model: Option<String>,
    pub exif_iso: Option<String>,
    pub decode_ms: f64,
}

pub enum WorkerMessage {
    Discovery(Vec<FileMeta>),
    HeaderPreviewBatch(Vec<HeaderPreviewResult>),
    Thumbnail(ThumbnailResult),
    Finished,
}

struct QueueState {
    visible_priority: VecDeque<PathBuf>,
    background_queue: VecDeque<PathBuf>,
    claimed: HashSet<PathBuf>,
    paused: bool,
    bg_throttled: bool,
    header_scan_active: bool,
    cancelled: bool,
    in_flight: usize,
    finished_sent: bool,
}

/// Viewport-prioritized, VRAM-budget-aware, HDD-aware multi-threaded thumbnail loader.
/// Workers stay alive until cancelled so scrolling back to VRAM-evicted thumbnails
/// immediately re-decodes them on demand without ever exceeding GPU VRAM limits.
pub struct ThumbnailLoader {
    pub receiver: Receiver<WorkerMessage>,
    pub is_hdd: bool,
    queue: Arc<(Mutex<QueueState>, Condvar)>,
}

impl ThumbnailLoader {
    pub fn new(
        folder_path: PathBuf,
        include_subfolders: bool,
        ctx: egui::Context,
        decoders: Arc<DecoderRegistry>,
    ) -> Self {
        let (tx, rx) = unbounded::<WorkerMessage>();
        let queue = Arc::new((
            Mutex::new(QueueState {
                visible_priority: VecDeque::new(),
                background_queue: VecDeque::new(),
                claimed: HashSet::new(),
                paused: false,
                bg_throttled: false,
                header_scan_active: false,
                cancelled: false,
                in_flight: 0,
                finished_sent: false,
            }),
            Condvar::new(),
        ));

        let is_hdd = is_hdd_path(&folder_path);
        let io_limiter = Arc::new(if is_hdd {
            IoLimiter::limited(2)
        } else {
            IoLimiter::unlimited()
        });

        let discovery_queue = Arc::clone(&queue);

        let thumb_threads = thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2).max(1))
            .unwrap_or(2);

        thread::spawn(move || {
            let (mut entries, meta_list) =
                discover_media_files(&folder_path, include_subfolders, &decoders);

            entries.sort();

            if tx.send(WorkerMessage::Discovery(meta_list)).is_err() {
                return;
            }
            ctx.request_repaint();

            if entries.is_empty() {
                let _ = tx.send(WorkerMessage::Finished);
                ctx.request_repaint();
                return;
            }

            let dim_entries = Arc::new(entries.clone());
            {
                let (lock, cvar) = &*discovery_queue;
                let mut guard = lock.lock().unwrap();
                if guard.cancelled {
                    return;
                }
                guard.background_queue = entries.into();
                // Pause offscreen Tier-2 HQ reads while Tier-1 scans 128 KB headers so cold HDDs
                // don't starve Tier-1 behind gigabytes of offscreen full-file reads.
                guard.header_scan_active = true;
                cvar.notify_all();
            }

            // Tier-1 parallel header+preview scanner (2 threads on HDD for NCQ, up to 6 on SSD).
            // Extracts exact dimensions (stabilizing Resolution sort & justified row ARs) and
            // raw ~6 KB embedded EXIF previews with uncontested disk throughput.
            {
                let scanner_threads = if is_hdd {
                    2
                } else {
                    thumb_threads.clamp(2, 6)
                };
                let next_idx = Arc::new(AtomicUsize::new(0));
                let remaining_scanners = Arc::new(AtomicUsize::new(scanner_threads));

                for sid in 0..scanner_threads {
                    let entries_s = Arc::clone(&dim_entries);
                    let cursor_s = Arc::clone(&next_idx);
                    let rem_s = Arc::clone(&remaining_scanners);
                    let q_dim = Arc::clone(&discovery_queue);
                    let tx_dim = tx.clone();
                    let ctx_dim = ctx.clone();
                    let io_dim = Arc::clone(&io_limiter);

                    let _ = thread::Builder::new()
                        .name(format!("header-preview-scanner-{}", sid))
                        .spawn(move || {
                            let mut batch: Vec<HeaderPreviewResult> = Vec::with_capacity(16);
                            loop {
                                {
                                    let (lock, cvar) = &*q_dim;
                                    let mut guard = lock.lock().unwrap();
                                    while guard.paused && !guard.cancelled {
                                        guard = cvar.wait(guard).unwrap();
                                    }
                                    if guard.cancelled {
                                        break;
                                    }
                                }
                                let idx = cursor_s.fetch_add(1, Ordering::Relaxed);
                                let Some(path) = entries_s.get(idx) else {
                                    break;
                                };
                                let (info, decode_ms) = {
                                    let _permit = io_dim.acquire();
                                    let t0 = Instant::now();
                                    let info = crate::decoders::read_header_and_preview_fast(path);
                                    (info, t0.elapsed().as_secs_f64() * 1000.0)
                                };
                                if let Some(h) = info {
                                    batch.push(HeaderPreviewResult {
                                        file_path: path.clone(),
                                        orig_width: h.orig_width,
                                        orig_height: h.orig_height,
                                        preview_jpeg: h.preview_jpeg,
                                        exif_make: h.exif_make,
                                        exif_model: h.exif_model,
                                        exif_iso: h.exif_iso,
                                        decode_ms,
                                    });
                                    if batch.len() >= 16 {
                                        let send_batch =
                                            std::mem::replace(&mut batch, Vec::with_capacity(16));
                                        if tx_dim
                                            .send(WorkerMessage::HeaderPreviewBatch(send_batch))
                                            .is_err()
                                        {
                                            break;
                                        }
                                        ctx_dim.request_repaint();
                                    }
                                }
                            }
                            if !batch.is_empty() {
                                if tx_dim
                                    .send(WorkerMessage::HeaderPreviewBatch(batch))
                                    .is_ok()
                                {
                                    ctx_dim.request_repaint();
                                }
                            }
                            if rem_s.fetch_sub(1, Ordering::AcqRel) == 1 {
                                let (lock, cvar) = &*q_dim;
                                if let Ok(mut guard) = lock.lock() {
                                    guard.header_scan_active = false;
                                    cvar.notify_all();
                                }
                            }
                        });
                }
            }

            let worker_count = thumb_threads.min(16);

            for worker_id in 0..worker_count {
                let q = Arc::clone(&discovery_queue);
                let tx_w = tx.clone();
                let ctx_w = ctx.clone();
                let dec_w = Arc::clone(&decoders);
                let io_w = Arc::clone(&io_limiter);

                let _ = thread::Builder::new()
                    .name(format!("thumb-worker-{}", worker_id))
                    .spawn(move || {
                        loop {
                            let next_path: Option<PathBuf> = {
                                let (lock, cvar) = &*q;
                                let mut guard = lock.lock().unwrap();

                                loop {
                                    if guard.cancelled {
                                        break None;
                                    }
                                    if guard.paused {
                                        guard = cvar.wait(guard).unwrap();
                                        continue;
                                    }

                                    let mut picked = None;
                                    while let Some(p) = guard.visible_priority.pop_front() {
                                        if !guard.claimed.contains(&p) {
                                            guard.claimed.insert(p.clone());
                                            picked = Some(p);
                                            break;
                                        }
                                    }

                                    if picked.is_none() && !guard.bg_throttled && !guard.header_scan_active {
                                        while let Some(p) = guard.background_queue.pop_front() {
                                            if !guard.claimed.contains(&p) {
                                                guard.claimed.insert(p.clone());
                                                picked = Some(p);
                                                break;
                                            }
                                        }
                                    }

                                    if let Some(p) = picked {
                                        guard.in_flight += 1;
                                        break Some(p);
                                    }

                                    // No immediate work: if all workers are idle and we haven't
                                    // notified Finished yet, send it once and sleep for on-demand scroll requests.
                                    if guard.in_flight == 0 && !guard.header_scan_active && !guard.finished_sent {
                                        guard.finished_sent = true;
                                        let _ = tx_w.send(WorkerMessage::Finished);
                                        ctx_w.request_repaint();
                                    }

                                    guard = cvar.wait(guard).unwrap();
                                }
                            };

                            let Some(path) = next_path else {
                                break;
                            };

                            let t0 = Instant::now();
                            if let Ok(thumb) = dec_w.decode_thumbnail(&path, THUMB_MAX_DIM, &io_w) {
                                let decode_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                let result = ThumbnailResult {
                                    file_path: path,
                                    pixels: thumb.rgba,
                                    thumb_width: thumb.thumb_width as usize,
                                    thumb_height: thumb.thumb_height as usize,
                                    orig_width: thumb.orig_width,
                                    orig_height: thumb.orig_height,
                                    exif_make: thumb.metadata.exif_make,
                                    exif_model: thumb.metadata.exif_model,
                                    exif_iso: thumb.metadata.exif_iso,
                                    used_embedded_preview: thumb.used_embedded_preview,
                                    is_video: thumb.is_video,
                                    decode_ms,
                                };

                                if tx_w.send(WorkerMessage::Thumbnail(result)).is_ok() {
                                    ctx_w.request_repaint();
                                }
                            }

                            let (lock, cvar) = &*q;
                            if let Ok(mut guard) = lock.lock() {
                                guard.in_flight = guard.in_flight.saturating_sub(1);
                                if guard.in_flight == 0 {
                                    cvar.notify_all();
                                }
                            }
                        }
                    });
            }
        });

        Self {
            receiver: rx,
            is_hdd,
            queue,
        }
    }

    pub fn set_visible_priority(&self, paths: Vec<PathBuf>) {
        let (lock, cvar) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            if guard.cancelled {
                return;
            }
            guard.visible_priority.clear();
            for p in paths {
                if !guard.claimed.contains(&p) {
                    guard.visible_priority.push_back(p);
                }
            }
            if !guard.visible_priority.is_empty() {
                cvar.notify_all();
            }
        }
    }

    /// Pause/resume offscreen background prefetching when GPU VRAM budget is full.
    /// Visible viewport thumbnails still decode immediately on scroll.
    pub fn set_bg_throttled(&self, throttled: bool) {
        let (lock, cvar) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            if guard.bg_throttled != throttled {
                guard.bg_throttled = throttled;
                if !throttled {
                    cvar.notify_all();
                }
            }
        }
    }

    /// Allow previously VRAM-evicted paths to be decoded again if scrolled back into view.
    pub fn mark_evicted(&self, paths: &[PathBuf]) {
        if paths.is_empty() {
            return;
        }
        let (lock, _) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            for p in paths {
                guard.claimed.remove(p);
            }
        }
    }

    pub fn set_background_order(&self, ordered_paths: Vec<PathBuf>) {
        let (lock, _) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            if guard.cancelled {
                return;
            }
            guard.background_queue.clear();
            for p in ordered_paths {
                if !guard.claimed.contains(&p) {
                    guard.background_queue.push_back(p);
                }
            }
        }
    }

    pub fn cancel(&self) {
        let (lock, cvar) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            guard.cancelled = true;
            cvar.notify_all();
        }
    }

    pub fn pause(&self) {
        let (lock, _) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            guard.paused = true;
        }
    }

    pub fn resume(&self) {
        let (lock, cvar) = &*self.queue;
        if let Ok(mut guard) = lock.lock() {
            guard.paused = false;
            cvar.notify_all();
        }
    }
}

impl Drop for ThumbnailLoader {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// Discover supported media files in `root` (and all nested subfolders if `include_subfolders`).
pub fn discover_media_files(
    root: &Path,
    include_subfolders: bool,
    decoders: &DecoderRegistry,
) -> (Vec<PathBuf>, Vec<FileMeta>) {
    let mut entries = Vec::new();
    let mut meta_list = Vec::new();
    let mut stack = vec![root.to_path_buf()];

    while let Some(dir_path) = stack.pop() {
        let Ok(dir) = std::fs::read_dir(&dir_path) else {
            continue;
        };
        let mut subdirs = Vec::new();

        for entry_res in dir.flatten() {
            let path = entry_res.path();
            let Ok(ft) = entry_res.file_type() else {
                continue;
            };
            if ft.is_dir() {
                if include_subfolders {
                    subdirs.push(path);
                }
            } else if ft.is_file() && decoders.is_supported(&path) {
                let ext = path
                    .extension()
                    .and_then(|e| e.to_str())
                    .unwrap_or("")
                    .to_ascii_uppercase();

                let md = entry_res.metadata().ok();
                let size = md.as_ref().map(|m| m.len()).unwrap_or(0);

                let created = md
                    .as_ref()
                    .and_then(|m| m.created().ok())
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);

                let modified_time = md.as_ref().and_then(|m| m.modified().ok());
                let modified = modified_time
                    .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
                    .map(|d| d.as_secs())
                    .unwrap_or(0);

                let modified_str = modified_time
                    .map(|t| {
                        let dt: DateTime<Local> = t.into();
                        dt.format("%Y-%m-%d %H:%M:%S").to_string()
                    })
                    .unwrap_or_else(|| "Unknown".to_string());

                let relative_subfolder = if include_subfolders {
                    path.parent()
                        .and_then(|p| p.strip_prefix(root).ok())
                        .filter(|rel| !rel.as_os_str().is_empty())
                        .map(|rel| rel.to_string_lossy().to_string())
                } else {
                    None
                };

                meta_list.push(FileMeta {
                    path: path.clone(),
                    relative_subfolder,
                    format: ext,
                    size,
                    created,
                    modified,
                    modified_str,
                });
                entries.push(path);
            }
        }

        if include_subfolders {
            subdirs.sort_by(|a, b| b.cmp(a));
            stack.extend(subdirs);
        }
    }

    (entries, meta_list)
}
