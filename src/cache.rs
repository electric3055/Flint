use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;

use crossbeam_channel::{unbounded, Receiver};
use eframe::egui;

use crate::decoders::{read_dimensions_fast, DecodedImage, DecoderRegistry};
use crate::types::RenderStats;

/// In-session RAM budget for decoded full-resolution images (1.5 GB).
/// Resets cleanly when the app exits (no cross-session disk persistence).
const MAX_RAM_BYTES: usize = 1536 * 1024 * 1024;

/// Images above 35 MP (>140 MB uncompressed RGBA8) use adaptive memory/concurrency limits:
/// 1 huge decode in flight, ±1 read-ahead window, and no synchronous GPU neighbor pre-upload.
const HUGE_PIXEL_THRESHOLD: u64 = 35_000_000;
const HUGE_GPU_PREFETCH_BYTES: usize = 150 * 1024 * 1024;

static NEXT_IMAGE_ID: AtomicU64 = AtomicU64::new(1);

pub struct CachedEntry {
    pub image_id: u64,
    pub image: Arc<DecodedImage>,
    pub stats: RenderStats,
}

struct WorkerState {
    target: usize,
    direction: isize,
    shutdown: bool,
    in_flight: usize,
    mt_in_flight: usize,
    huge_in_flight: usize,
    tracked: HashSet<usize>,
    full_ready: HashSet<usize>,
}

/// High-priority, session-only smart read-ahead decoder cache optimized for HDDs & SSDs.
///
/// - **Strict target-only barrier:** While the active `target` photo is still decoding its
///   full-resolution image, ZERO background read-ahead jobs are started — giving 100% of disk,
///   CPU, and GPU bandwidth exclusively to presenting the current photo as fast as possible.
/// - **HDD sequential read-ahead:** Once `target` is ready, HDDs read ahead strictly 1 file at
///   a time (peak sequential platter throughput, zero head thrashing), while SSDs use 2–4 threads.
/// - **Direction-aware read-ahead:** Automatically prefetches forward (`+1, +2, ...`) or backward
///   (`-1, -2, ...`) based on the user's browsing direction.
pub struct ViewerCache {
    receiver: Receiver<(usize, u64, Arc<DecodedImage>, RenderStats)>,
    state: Arc<(Mutex<WorkerState>, Condvar)>,
    shutdown_flag: Arc<AtomicBool>,
    entries: HashMap<usize, CachedEntry>,
    lru_order: VecDeque<usize>,
    current_ram_bytes: usize,
    read_ahead: usize,
    pub is_hdd: bool,
    current_target: Arc<AtomicUsize>,
    current_direction: Arc<AtomicIsize>,
}

fn in_directional_window(idx: usize, target: usize, dir: isize, read_ahead: usize) -> bool {
    if dir >= 0 {
        idx >= target.saturating_sub(2) && idx <= target.saturating_add(read_ahead)
    } else {
        idx >= target.saturating_sub(read_ahead) && idx <= target.saturating_add(2)
    }
}

impl ViewerCache {
    pub fn new(
        paths: Vec<PathBuf>,
        start_idx: usize,
        ctx: egui::Context,
        decoders: Arc<DecoderRegistry>,
        read_ahead: usize,
        is_hdd: bool,
    ) -> Self {
        let (tx, rx) = unbounded();
        let state = Arc::new((
            Mutex::new(WorkerState {
                target: start_idx,
                direction: 1,
                shutdown: false,
                in_flight: 0,
                mt_in_flight: 0,
                huge_in_flight: 0,
                tracked: HashSet::new(),
                full_ready: HashSet::new(),
            }),
            Condvar::new(),
        ));
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let current_target = Arc::new(AtomicUsize::new(start_idx));
        let current_direction = Arc::new(AtomicIsize::new(1));

        let paths = Arc::new(paths);
        let worker_state = Arc::clone(&state);
        let worker_shutdown = Arc::clone(&shutdown_flag);
        let worker_target = Arc::clone(&current_target);
        let worker_dir = Arc::clone(&current_direction);

        let decode_threads = if is_hdd {
            1
        } else {
            thread::available_parallelism()
                .map(|n| (n.get() / 2).clamp(2, 4))
                .unwrap_or(2)
        };

        thread::spawn(move || {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(decode_threads)
                .thread_name(|i| format!("viewer-decode-{}", i))
                .build()
                .expect("Failed to create viewer decode pool");

            let mut last_target = usize::MAX;
            let mut huge_cache: HashMap<usize, bool> = HashMap::new();

            let mut is_huge_idx = |idx: usize| -> bool {
                *huge_cache.entry(idx).or_insert_with(|| {
                    read_dimensions_fast(&paths[idx])
                        .map(|(w, h)| (w as u64) * (h as u64) > HUGE_PIXEL_THRESHOLD)
                        .unwrap_or(false)
                })
            };

            loop {
                let next_job: Option<(usize, bool, bool, bool)> = {
                    let (lock, cvar) = &*worker_state;
                    let mut guard = lock.lock().unwrap();

                    loop {
                        if guard.shutdown || worker_shutdown.load(Ordering::Relaxed) {
                            return;
                        }

                        let target = guard.target;
                        let dir = guard.direction;
                        if target != last_target {
                            guard
                                .tracked
                                .retain(|&i| in_directional_window(i, target, dir, read_ahead));
                            guard
                                .full_ready
                                .retain(|&i| in_directional_window(i, target, dir, read_ahead));
                            last_target = target;
                        }

                        let mut picked: Option<(usize, bool, bool, bool)> = None;
                        let target_ready = guard.full_ready.contains(&target);

                        if target < paths.len() && !target_ready {
                            // STRICT TARGET-ONLY BARRIER:
                            // Do NOT start any read-ahead job while `target` is still loading/decoding.
                            if !guard.tracked.contains(&target) && guard.in_flight < decode_threads {
                                let is_mt = decoders.is_internally_multithreaded(&paths[target]);
                                let is_huge = is_huge_idx(target);
                                if guard.mt_in_flight == 0 && (!is_mt || guard.in_flight == 0) {
                                    guard.tracked.insert(target);
                                    guard.in_flight += 1;
                                    if is_mt {
                                        guard.mt_in_flight += 1;
                                    }
                                    if is_huge {
                                        guard.huge_in_flight += 1;
                                    }
                                    picked = Some((target, is_mt, true, is_huge));
                                }
                            }
                        } else if guard.in_flight < decode_threads {
                            // `target` is already full-res ready -> run direction-aware read-ahead
                            let target_is_huge = target < paths.len() && is_huge_idx(target);
                            let eff_read_ahead = if target_is_huge {
                                read_ahead.min(1)
                            } else {
                                read_ahead
                            };

                            let mut priorities = Vec::with_capacity(eff_read_ahead + 2);
                            if dir >= 0 {
                                if eff_read_ahead > 0 {
                                    priorities.push(target.saturating_add(1));
                                }
                                if target > 0 {
                                    priorities.push(target - 1);
                                }
                                for offset in 2..=eff_read_ahead {
                                    priorities.push(target.saturating_add(offset));
                                }
                            } else {
                                if eff_read_ahead > 0 && target > 0 {
                                    priorities.push(target - 1);
                                }
                                priorities.push(target.saturating_add(1));
                                for offset in 2..=eff_read_ahead {
                                    if let Some(prev) = target.checked_sub(offset) {
                                        priorities.push(prev);
                                    }
                                }
                            }

                            for &idx in &priorities {
                                if idx >= paths.len() || idx == target || guard.tracked.contains(&idx)
                                {
                                    continue;
                                }

                                let is_huge = is_huge_idx(idx);
                                if is_huge && idx.abs_diff(target) > 1 {
                                    continue;
                                }
                                if is_huge && guard.huge_in_flight > 0 {
                                    continue;
                                }

                                let is_mt = decoders.is_internally_multithreaded(&paths[idx]);

                                if guard.mt_in_flight > 0 {
                                    break;
                                }
                                if is_mt && guard.in_flight > 0 {
                                    break;
                                }

                                guard.tracked.insert(idx);
                                guard.in_flight += 1;
                                if is_mt {
                                    guard.mt_in_flight += 1;
                                }
                                if is_huge {
                                    guard.huge_in_flight += 1;
                                }
                                picked = Some((idx, is_mt, false, is_huge));
                                break;
                            }
                        }

                        if picked.is_some() {
                            break picked;
                        }

                        guard = cvar.wait(guard).unwrap();
                    }
                };

                let Some((idx, is_mt, is_cold_target, is_huge)) = next_job else {
                    continue;
                };

                let tx_clone = tx.clone();
                let ctx_clone = ctx.clone();
                let decoders_clone = Arc::clone(&decoders);
                let paths_clone = Arc::clone(&paths);
                let shutdown_clone = Arc::clone(&worker_shutdown);
                let target_clone = Arc::clone(&worker_target);
                let dir_clone = Arc::clone(&worker_dir);
                let state_clone = Arc::clone(&worker_state);

                let run_decode = move || {
                    let is_relevant = || {
                        if shutdown_clone.load(Ordering::Relaxed) {
                            return false;
                        }
                        let latest = target_clone.load(Ordering::Relaxed);
                        let dir = dir_clone.load(Ordering::Relaxed);
                        if is_huge {
                            idx.abs_diff(latest) <= 1
                        } else {
                            in_directional_window(idx, latest, dir, read_ahead)
                        }
                    };

                    let still_relevant = is_relevant();
                    let mut completed_ok = false;

                    if still_relevant {
                        let is_cancelled = || !is_relevant();
                        let decode_result = if is_cold_target {
                            let mut on_preview = |preview: DecodedImage| {
                                if is_cancelled() {
                                    return;
                                }
                                let (ori_w, ori_h) = preview.oriented_dimensions();
                                let stats = RenderStats {
                                    decode_ms: preview.decode_ms,
                                    orig_dimensions: (ori_w, ori_h),
                                    orientation: preview.orientation,
                                    decoder_name: preview.decoder_name,
                                    is_preview: true,
                                };
                                let id = NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed);
                                if tx_clone.send((idx, id, Arc::new(preview), stats)).is_ok() {
                                    ctx_clone.request_repaint();
                                }
                            };
                            decoders_clone.decode_progressive(
                                &paths_clone[idx],
                                &mut on_preview,
                                &is_cancelled,
                            )
                        } else {
                            decoders_clone.decode_full(&paths_clone[idx])
                        };

                        if let Ok(decoded) = decode_result {
                            if is_relevant() {
                                let (ori_w, ori_h) = decoded.oriented_dimensions();
                                let stats = RenderStats {
                                    decode_ms: decoded.decode_ms,
                                    orig_dimensions: (ori_w, ori_h),
                                    orientation: decoded.orientation,
                                    decoder_name: decoded.decoder_name,
                                    is_preview: false,
                                };
                                let id = NEXT_IMAGE_ID.fetch_add(1, Ordering::Relaxed);
                                if tx_clone.send((idx, id, Arc::new(decoded), stats)).is_ok() {
                                    ctx_clone.request_repaint();
                                }
                                completed_ok = true;
                            }
                        }
                    }

                    let (lock, cvar) = &*state_clone;
                    if let Ok(mut guard) = lock.lock() {
                        guard.in_flight = guard.in_flight.saturating_sub(1);
                        if is_mt {
                            guard.mt_in_flight = guard.mt_in_flight.saturating_sub(1);
                        }
                        if is_huge {
                            guard.huge_in_flight = guard.huge_in_flight.saturating_sub(1);
                        }
                        if completed_ok {
                            guard.full_ready.insert(idx);
                        } else {
                            guard.tracked.remove(&idx);
                        }
                        cvar.notify_all();
                    }
                };

                if is_mt {
                    thread::spawn(run_decode);
                } else {
                    pool.spawn(run_decode);
                }
            }
        });

        Self {
            receiver: rx,
            state,
            shutdown_flag,
            entries: HashMap::new(),
            lru_order: VecDeque::new(),
            current_ram_bytes: 0,
            read_ahead,
            is_hdd,
            current_target,
            current_direction,
        }
    }

    pub fn set_target(&self, idx: usize) {
        let prev = self.current_target.swap(idx, Ordering::Relaxed);
        let dir = if idx > prev {
            1
        } else if idx < prev {
            -1
        } else {
            self.current_direction.load(Ordering::Relaxed)
        };
        self.current_direction.store(dir, Ordering::Relaxed);

        let (lock, cvar) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            guard.target = idx;
            guard.direction = dir;
            cvar.notify_all();
        }
    }

    pub fn poll_decoded(&mut self) {
        let target = self.current_target.load(Ordering::Relaxed);
        let dir = self.current_direction.load(Ordering::Relaxed);
        while let Ok((idx, image_id, image, stats)) = self.receiver.try_recv() {
            if !in_directional_window(idx, target, dir, self.read_ahead) {
                continue;
            }
            let bytes = image.byte_size();
            if let Some(old) = self.entries.remove(&idx) {
                self.current_ram_bytes =
                    self.current_ram_bytes.saturating_sub(old.image.byte_size());
                if let Some(pos) = self.lru_order.iter().position(|&k| k == idx) {
                    self.lru_order.remove(pos);
                }
            }
            self.entries.insert(
                idx,
                CachedEntry {
                    image_id,
                    image,
                    stats,
                },
            );
            self.lru_order.push_back(idx);
            self.current_ram_bytes += bytes;
        }
    }

    pub fn has_image(&self, idx: usize) -> bool {
        self.entries.contains_key(&idx)
    }

    pub fn get_entry(&self, idx: usize) -> Option<&CachedEntry> {
        self.entries.get(&idx)
    }

    pub fn ready_neighbors(&self, target: usize) -> Vec<(u64, Arc<DecodedImage>)> {
        let dir = self.current_direction.load(Ordering::Relaxed);
        let mut out = Vec::with_capacity(4);
        let candidates: [Option<usize>; 4] = if dir >= 0 {
            [
                Some(target.saturating_add(1)),
                target.checked_sub(1),
                Some(target.saturating_add(2)),
                Some(target.saturating_add(3)),
            ]
        } else {
            [
                target.checked_sub(1),
                Some(target.saturating_add(1)),
                target.checked_sub(2),
                target.checked_sub(3),
            ]
        };
        for cand in candidates.into_iter().flatten() {
            if cand != target {
                if let Some(entry) = self.entries.get(&cand) {
                    if !entry.stats.is_preview && entry.image.byte_size() <= HUGE_GPU_PREFETCH_BYTES
                    {
                        out.push((entry.image_id, Arc::clone(&entry.image)));
                    }
                }
            }
        }
        out
    }

    pub fn clean_memory(&mut self, target: usize, displayed: usize) {
        let read_ahead = self.read_ahead;
        let dir = self.current_direction.load(Ordering::Relaxed);

        let mut to_remove = Vec::new();
        for (&k, entry) in &self.entries {
            let is_huge = entry.image.byte_size() > HUGE_GPU_PREFETCH_BYTES;
            let in_window = if is_huge {
                k == displayed || k.abs_diff(target) <= 1
            } else {
                k == displayed || in_directional_window(k, target, dir, read_ahead)
            };
            if !in_window {
                to_remove.push(k);
            }
        }
        for k in to_remove {
            if let Some(removed) = self.entries.remove(&k) {
                self.current_ram_bytes =
                    self.current_ram_bytes.saturating_sub(removed.image.byte_size());
            }
            if let Some(pos) = self.lru_order.iter().position(|&x| x == k) {
                self.lru_order.remove(pos);
            }
        }

        while self.current_ram_bytes > MAX_RAM_BYTES {
            let candidate = self
                .lru_order
                .iter()
                .copied()
                .find(|&k| k != displayed && k != target);
            let Some(evict_k) = candidate else {
                break;
            };
            if let Some(removed) = self.entries.remove(&evict_k) {
                self.current_ram_bytes =
                    self.current_ram_bytes.saturating_sub(removed.image.byte_size());
            }
            if let Some(pos) = self.lru_order.iter().position(|&x| x == evict_k) {
                self.lru_order.remove(pos);
            }
        }
    }
}

impl Drop for ViewerCache {
    fn drop(&mut self) {
        self.shutdown_flag.store(true, Ordering::Relaxed);
        let (lock, cvar) = &*self.state;
        if let Ok(mut guard) = lock.lock() {
            guard.shutdown = true;
            cvar.notify_all();
        }
    }
}
