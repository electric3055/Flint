use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

pub const MAX_RECENT_DESTINATIONS: usize = 10;

fn default_true() -> bool {
    true
}

/// Persistent lightweight user preferences (Favorites, last 10 Copy/Move destinations,
/// Windows shell integration flags, and auto-update settings).
/// Image and thumbnail caches remain strictly in-memory / session-only.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default)]
    pub favorites: Vec<PathBuf>,
    /// Most-recent-first list of up to 10 Copy/Move target folders (hotkeys `1`..`9`, `0`).
    #[serde(default)]
    pub recent_destinations: Vec<PathBuf>,
    /// Whether the first-run Windows integration prompt has already been shown.
    #[serde(default)]
    pub first_run_done: bool,
    /// Whether file-type associations are registered in HKCU.
    #[serde(default)]
    pub associate_files: bool,
    /// Whether the "Open in Flint" Explorer folder context menu is registered in HKCU.
    #[serde(default)]
    pub explorer_context_menu: bool,
    /// Automatically check GitHub Releases for updates on startup.
    #[serde(default = "default_true")]
    pub auto_check_updates: bool,
    /// Optional override for GitHub `owner/repo` (defaults to `updater::DEFAULT_GITHUB_REPO`).
    #[serde(default)]
    pub github_repo: String,
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            favorites: Vec::new(),
            recent_destinations: Vec::new(),
            first_run_done: false,
            associate_files: false,
            explorer_context_menu: false,
            auto_check_updates: true,
            github_repo: String::new(),
        }
    }
}

impl AppConfig {
    /// Portable-first config resolution:
    /// 1. If `flint_config.json` or `portable.txt` exists beside `flint.exe`, use portable mode.
    /// 2. Otherwise store in `%APPDATA%\Flint\config.json` (auto-migrating from legacy
    ///    `%APPDATA%\RustPhotoViewer\config.json` if present so Favorites & history are preserved).
    pub fn config_path() -> PathBuf {
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                let portable_cfg = exe_dir.join("flint_config.json");
                let portable_flag = exe_dir.join("portable.txt");
                if portable_cfg.exists() || portable_flag.exists() {
                    return portable_cfg;
                }
            }
        }

        #[cfg(target_os = "windows")]
        {
            if let Ok(appdata) = std::env::var("APPDATA") {
                return PathBuf::from(appdata).join("Flint").join("config.json");
            }
        }
        #[cfg(not(target_os = "windows"))]
        {
            if let Ok(home) = std::env::var("HOME") {
                return PathBuf::from(home)
                    .join(".config")
                    .join("flint")
                    .join("config.json");
            }
        }
        PathBuf::from("flint_config.json")
    }

    pub fn load() -> Self {
        let path = Self::config_path();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<Self>(&raw) {
                cfg.recent_destinations.truncate(MAX_RECENT_DESTINATIONS);
                return cfg;
            }
        }

        // Seamless one-time migration from legacy RustPhotoViewer config if present
        #[cfg(target_os = "windows")]
        if let Ok(appdata) = std::env::var("APPDATA") {
            let legacy = PathBuf::from(appdata)
                .join("RustPhotoViewer")
                .join("config.json");
            if let Ok(raw) = fs::read_to_string(&legacy) {
                if let Ok(mut cfg) = serde_json::from_str::<Self>(&raw) {
                    cfg.recent_destinations.truncate(MAX_RECENT_DESTINATIONS);
                    cfg.save();
                    return cfg;
                }
            }
        }

        Self::default()
    }

    pub fn save(&self) {
        let path = Self::config_path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(path, json);
        }
    }

    pub fn is_favorite(&self, path: &PathBuf) -> bool {
        self.favorites.iter().any(|p| p == path)
    }

    pub fn toggle_favorite(&mut self, path: PathBuf) -> bool {
        if let Some(pos) = self.favorites.iter().position(|p| p == &path) {
            self.favorites.remove(pos);
            self.save();
            false
        } else {
            self.favorites.push(path);
            self.save();
            true
        }
    }

    pub fn remove_favorite(&mut self, path: &PathBuf) {
        if let Some(pos) = self.favorites.iter().position(|p| p == path) {
            self.favorites.remove(pos);
            self.save();
        }
    }

    pub fn rename_path_references(&mut self, old: &PathBuf, new: &PathBuf) {
        let mut changed = false;
        for p in &mut self.favorites {
            if p == old {
                *p = new.clone();
                changed = true;
            }
        }
        for p in &mut self.recent_destinations {
            if p == old {
                *p = new.clone();
                changed = true;
            }
        }
        if changed {
            self.save();
        }
    }

    pub fn record_destination(&mut self, dest: PathBuf) {
        if let Some(pos) = self.recent_destinations.iter().position(|p| p == &dest) {
            self.recent_destinations.remove(pos);
        }
        self.recent_destinations.insert(0, dest);
        self.recent_destinations.truncate(MAX_RECENT_DESTINATIONS);
        self.save();
    }
}
