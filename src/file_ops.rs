use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;

use chrono::{DateTime, Local};
use crossbeam_channel::{unbounded, Receiver};
use eframe::egui;

use crate::decoders::DecoderRegistry;

/// Unified clipboard supporting single folders or multi-selected files.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FolderClipboard {
    Copy(Vec<PathBuf>),
    Cut(Vec<PathBuf>),
}

impl FolderClipboard {
    pub fn contains_cut(&self, path: &Path) -> bool {
        match self {
            FolderClipboard::Cut(list) => list.iter().any(|p| p == path),
            FolderClipboard::Copy(_) => false,
        }
    }
}

#[derive(Clone, Debug)]
pub enum FileOpKind {
    CopyEntries { srcs: Vec<PathBuf>, dst_parent: PathBuf },
    MoveEntries { srcs: Vec<PathBuf>, dst_parent: PathBuf },
    DeleteEntries { paths: Vec<PathBuf>, permanent: bool },
}

#[derive(Clone, Debug)]
pub struct FileOpResult {
    pub message: String,
    pub is_error: bool,
    pub any_dir: bool,
    pub removed_srcs: Vec<PathBuf>,
    pub new_paths: Vec<PathBuf>,
    /// Pairs of `(old_path, new_path)` for moved items so Favorites/history stay synced.
    pub moved_pairs: Vec<(PathBuf, PathBuf)>,
}

/// Runs single or batch file/folder operations (Copy, Move, Delete) on a background thread.
pub struct ActiveFileOp {
    pub label: String,
    pub receiver: Receiver<FileOpResult>,
}

impl ActiveFileOp {
    pub fn start(op: FileOpKind, ctx: egui::Context) -> Self {
        let label = match &op {
            FileOpKind::CopyEntries { srcs, .. } => {
                if srcs.len() == 1 {
                    format!(
                        "Copying '{}'...",
                        srcs[0].file_name().unwrap_or_default().to_string_lossy()
                    )
                } else {
                    format!("Copying {} items...", srcs.len())
                }
            }
            FileOpKind::MoveEntries { srcs, .. } => {
                if srcs.len() == 1 {
                    format!(
                        "Moving '{}'...",
                        srcs[0].file_name().unwrap_or_default().to_string_lossy()
                    )
                } else {
                    format!("Moving {} items...", srcs.len())
                }
            }
            FileOpKind::DeleteEntries { paths, permanent } => {
                let verb = if *permanent {
                    "Permanently deleting"
                } else {
                    "Moving to Recycle Bin"
                };
                if paths.len() == 1 {
                    format!(
                        "{} '{}'...",
                        verb,
                        paths[0].file_name().unwrap_or_default().to_string_lossy()
                    )
                } else {
                    format!("{} {} items...", verb, paths.len())
                }
            }
        };

        let (tx, rx) = unbounded();
        thread::spawn(move || {
            let res = execute_file_op(op);
            let _ = tx.send(res);
            ctx.request_repaint();
        });

        Self {
            label,
            receiver: rx,
        }
    }
}

fn execute_file_op(op: FileOpKind) -> FileOpResult {
    match op {
        FileOpKind::CopyEntries { srcs, dst_parent } => {
            let mut new_paths = Vec::new();
            let mut any_dir = false;
            let mut errors = Vec::new();

            for src in &srcs {
                let is_dir = src.is_dir();
                if is_dir {
                    any_dir = true;
                    if is_same_or_descendant(src, &dst_parent) {
                        errors.push("Cannot copy a folder into itself or its subfolder.".to_string());
                        continue;
                    }
                }
                let Some(name) = src.file_name() else {
                    errors.push("Invalid source name.".to_string());
                    continue;
                };
                let dest = unique_dest_path(&dst_parent, name, is_dir);
                let res = if is_dir {
                    copy_dir_recursive(src, &dest)
                } else {
                    fs::copy(src, &dest).map(|_| ())
                };
                match res {
                    Ok(()) => new_paths.push(dest),
                    Err(e) => errors.push(format!(
                        "{}: {}",
                        name.to_string_lossy(),
                        e
                    )),
                }
            }

            let is_error = !errors.is_empty();
            let message = if errors.is_empty() {
                if new_paths.len() == 1 {
                    format!(
                        "Copied to '{}'",
                        new_paths[0]
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    )
                } else {
                    format!("Copied {} items to '{}'", new_paths.len(), dst_parent.to_string_lossy())
                }
            } else {
                format!("Copied {} ({} failed: {})", new_paths.len(), errors.len(), errors[0])
            };

            FileOpResult {
                message,
                is_error,
                any_dir,
                removed_srcs: Vec::new(),
                new_paths,
                moved_pairs: Vec::new(),
            }
        }

        FileOpKind::MoveEntries { srcs, dst_parent } => {
            let mut removed_srcs = Vec::new();
            let mut new_paths = Vec::new();
            let mut moved_pairs = Vec::new();
            let mut any_dir = false;
            let mut errors = Vec::new();

            for src in &srcs {
                let is_dir = src.is_dir();
                if is_dir {
                    any_dir = true;
                    if is_same_or_descendant(src, &dst_parent) {
                        errors.push("Cannot move a folder into itself or its subfolder.".to_string());
                        continue;
                    }
                }
                let Some(name) = src.file_name() else {
                    errors.push("Invalid source name.".to_string());
                    continue;
                };
                let dest = unique_dest_path(&dst_parent, name, is_dir);
                let move_res = match fs::rename(src, &dest) {
                    Ok(()) => Ok(()),
                    Err(_) => {
                        if is_dir {
                            copy_dir_recursive(src, &dest).and_then(|()| fs::remove_dir_all(src))
                        } else {
                            fs::copy(src, &dest).and_then(|_| fs::remove_file(src))
                        }
                    }
                };
                match move_res {
                    Ok(()) => {
                        removed_srcs.push(src.clone());
                        new_paths.push(dest.clone());
                        moved_pairs.push((src.clone(), dest));
                    }
                    Err(e) => errors.push(format!("{}: {}", name.to_string_lossy(), e)),
                }
            }

            let is_error = !errors.is_empty();
            let message = if errors.is_empty() {
                if moved_pairs.len() == 1 {
                    format!("Moved to '{}'", moved_pairs[0].1.to_string_lossy())
                } else {
                    format!(
                        "Moved {} items to '{}'",
                        moved_pairs.len(),
                        dst_parent.to_string_lossy()
                    )
                }
            } else {
                format!(
                    "Moved {} ({} failed: {})",
                    moved_pairs.len(),
                    errors.len(),
                    errors[0]
                )
            };

            FileOpResult {
                message,
                is_error,
                any_dir,
                removed_srcs,
                new_paths,
                moved_pairs,
            }
        }

        FileOpKind::DeleteEntries { paths, permanent } => {
            let mut removed_srcs = Vec::new();
            let mut any_dir = false;
            let mut errors = Vec::new();

            if !permanent && paths.len() > 1 {
                // Batch Recycle Bin call is much faster on Windows than N individual SHFileOperation calls
                for p in &paths {
                    if p.is_dir() {
                        any_dir = true;
                    }
                }
                match trash::delete_all(&paths) {
                    Ok(()) => removed_srcs.extend(paths.iter().cloned()),
                    Err(e) => errors.push(e.to_string()),
                }
            } else {
                for p in &paths {
                    let is_dir = p.is_dir();
                    if is_dir {
                        any_dir = true;
                    }
                    let res = if permanent {
                        if is_dir {
                            fs::remove_dir_all(p).map_err(|e| e.to_string())
                        } else {
                            fs::remove_file(p).map_err(|e| e.to_string())
                        }
                    } else {
                        trash::delete(p).map_err(|e| e.to_string())
                    };
                    match res {
                        Ok(()) => removed_srcs.push(p.clone()),
                        Err(e) => errors.push(format!(
                            "{}: {}",
                            p.file_name().unwrap_or_default().to_string_lossy(),
                            e
                        )),
                    }
                }
            }

            let is_error = !errors.is_empty();
            let message = if errors.is_empty() {
                let verb = if permanent {
                    "Permanently deleted"
                } else {
                    "Moved to Recycle Bin"
                };
                if removed_srcs.len() == 1 {
                    format!(
                        "{}: '{}'",
                        verb,
                        removed_srcs[0]
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                    )
                } else {
                    format!("{}: {} items", verb, removed_srcs.len())
                }
            } else {
                format!(
                    "Deleted {} ({} failed: {})",
                    removed_srcs.len(),
                    errors.len(),
                    errors[0]
                )
            };

            FileOpResult {
                message,
                is_error,
                any_dir,
                removed_srcs,
                new_paths: Vec::new(),
                moved_pairs: Vec::new(),
            }
        }
    }
}

fn is_same_or_descendant(src: &Path, dst_parent: &Path) -> bool {
    let norm_src = fs::canonicalize(src).unwrap_or_else(|_| src.to_path_buf());
    let norm_dst = fs::canonicalize(dst_parent).unwrap_or_else(|_| dst_parent.to_path_buf());
    norm_dst == norm_src || norm_dst.starts_with(&norm_src)
}

fn unique_dest_path(parent: &Path, name: &std::ffi::OsStr, is_dir: bool) -> PathBuf {
    let candidate = parent.join(name);
    if !candidate.exists() {
        return candidate;
    }
    if is_dir {
        let base = name.to_string_lossy();
        for i in 2..=9999 {
            let alt = parent.join(format!("{} ({})", base, i));
            if !alt.exists() {
                return alt;
            }
        }
    } else {
        let p = Path::new(name);
        let stem = p.file_stem().unwrap_or(name).to_string_lossy();
        let ext = p.extension().map(|e| e.to_string_lossy());
        for i in 2..=9999 {
            let fname = match &ext {
                Some(e) => format!("{} ({}).{}", stem, i, e),
                None => format!("{} ({})", stem, i),
            };
            let alt = parent.join(fname);
            if !alt.exists() {
                return alt;
            }
        }
    }
    candidate
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dst)?;
    for entry in fs::read_dir(src)? {
        let entry = entry?;
        let file_type = entry.file_type()?;
        let dst_path = dst.join(entry.file_name());
        if file_type.is_dir() {
            copy_dir_recursive(&entry.path(), &dst_path)?;
        } else {
            fs::copy(entry.path(), dst_path)?;
        }
    }
    Ok(())
}

pub fn validate_entry_name(name: &str) -> Result<String, &'static str> {
    let trimmed = name.trim();
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        return Err("Name cannot be empty.");
    }
    if trimmed
        .chars()
        .any(|c| matches!(c, '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|'))
    {
        return Err("Name cannot contain \\ / : * ? \" < > |");
    }
    Ok(trimmed.to_string())
}

pub fn open_in_file_manager(path: &Path) {
    #[cfg(target_os = "windows")]
    {
        if path.is_file() {
            let _ = Command::new("explorer.exe")
                .arg(format!("/select,{}", path.to_string_lossy()))
                .spawn();
        } else {
            let _ = Command::new("explorer.exe").arg(path).spawn();
        }
    }
    #[cfg(target_os = "macos")]
    {
        let _ = Command::new("open").arg(path).spawn();
    }
    #[cfg(all(not(target_os = "windows"), not(target_os = "macos")))]
    {
        let _ = Command::new("xdg-open").arg(path).spawn();
    }
}

#[derive(Clone, Default)]
pub struct FolderPropertiesStats {
    pub total_bytes: u64,
    pub total_files: usize,
    pub total_subfolders: usize,
    pub media_files: usize,
    pub done: bool,
}

pub struct FolderPropertiesTask {
    pub path: PathBuf,
    pub created_str: String,
    pub modified_str: String,
    pub stats: Arc<Mutex<FolderPropertiesStats>>,
    cancel: Arc<AtomicBool>,
}

impl FolderPropertiesTask {
    pub fn start(path: PathBuf, decoders: Arc<DecoderRegistry>, ctx: egui::Context) -> Self {
        let md = fs::metadata(&path).ok();
        let created_str = md
            .as_ref()
            .and_then(|m| m.created().ok())
            .map(|t| {
                let dt: DateTime<Local> = t.into();
                dt.format("%Y-%m-%d %H:%M:%S").to_string()
            })
            .unwrap_or_else(|| "Unknown".to_string());
        let modified_str = md
            .as_ref()
            .and_then(|m| m.modified().ok())
            .map(|t| {
                let dt: DateTime<Local> = t.into();
                dt.format("%Y-%m-%d %H:%M:%S").to_string()
            })
            .unwrap_or_else(|| "Unknown".to_string());

        let stats = Arc::new(Mutex::new(FolderPropertiesStats::default()));
        let cancel = Arc::new(AtomicBool::new(false));

        let stats_bg = Arc::clone(&stats);
        let cancel_bg = Arc::clone(&cancel);
        let root = path.clone();

        thread::spawn(move || {
            let mut stack = vec![root];
            let mut local = FolderPropertiesStats::default();
            let mut ticks = 0usize;

            while let Some(dir) = stack.pop() {
                if cancel_bg.load(Ordering::Relaxed) {
                    return;
                }
                if let Ok(entries) = fs::read_dir(&dir) {
                    for entry in entries.flatten() {
                        if cancel_bg.load(Ordering::Relaxed) {
                            return;
                        }
                        if let Ok(ft) = entry.file_type() {
                            if ft.is_dir() {
                                local.total_subfolders += 1;
                                stack.push(entry.path());
                            } else if ft.is_file() {
                                local.total_files += 1;
                                if let Ok(m) = entry.metadata() {
                                    local.total_bytes += m.len();
                                }
                                if decoders.is_supported(&entry.path()) {
                                    local.media_files += 1;
                                }
                            }
                        }
                        ticks += 1;
                        if ticks % 256 == 0 {
                            if let Ok(mut guard) = stats_bg.lock() {
                                *guard = local.clone();
                            }
                            ctx.request_repaint();
                        }
                    }
                }
            }

            local.done = true;
            if let Ok(mut guard) = stats_bg.lock() {
                *guard = local;
            }
            ctx.request_repaint();
        });

        Self {
            path,
            created_str,
            modified_str,
            stats,
            cancel,
        }
    }
}

impl Drop for FolderPropertiesTask {
    fn drop(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
    }
}
