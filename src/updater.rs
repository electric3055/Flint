//! Portable in-app GitHub Releases auto-updater with SHA-256 verification and
//! zero-installer Windows self-replace (`flint.exe` -> `flint.exe.old`, `flint.exe.new` -> `flint.exe`).

use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::thread;

use crossbeam_channel::{unbounded, Receiver};
use eframe::egui;
use serde::Deserialize;
use sha2::{Digest, Sha256};

/// Set this to `"your-github-username/flint"` before publishing your first GitHub Release,
/// or configure it inside Settings -> Auto-Update.
pub const DEFAULT_GITHUB_REPO: &str = "electric3055/Flint";
pub const CURRENT_VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Clone, Debug)]
pub struct UpdateInfo {
    pub version: String,
    pub release_url: String,
    pub download_url: String,
    pub checksums_url: Option<String>,
    pub notes: String,
}

#[derive(Clone, Debug)]
pub enum UpdateCheckOutcome {
    UpToDate,
    Available(UpdateInfo),
    Error(String),
}

#[derive(Clone, Debug)]
pub enum UpdateDownloadState {
    Downloading { downloaded: u64, total: Option<u64> },
    Verifying,
    Installing,
    Error(String),
}

pub struct ActiveUpdateCheck {
    pub receiver: Receiver<UpdateCheckOutcome>,
    pub silent: bool,
}

pub struct ActiveUpdateDownload {
    pub state: Arc<Mutex<UpdateDownloadState>>,
    pub version: String,
}

#[derive(Deserialize)]
struct GitHubRelease {
    tag_name: String,
    html_url: String,
    #[serde(default)]
    body: String,
    #[serde(default)]
    assets: Vec<GitHubAsset>,
}

#[derive(Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

/// Remove any leftover `flint.exe.old` from a previous portable self-update.
pub fn cleanup_old_exe_on_startup() {
    if let Ok(exe) = std::env::current_exe() {
        let old = exe.with_extension("exe.old");
        if old.exists() {
            let _ = fs::remove_file(old);
        }
    }
}

pub fn effective_repo(config_repo: &str) -> Option<String> {
    let trimmed = config_repo.trim().trim_matches('/');
    if !trimmed.is_empty() && trimmed.contains('/') {
        return Some(trimmed.to_string());
    }
    let def = DEFAULT_GITHUB_REPO.trim().trim_matches('/');
    if !def.is_empty() && def.contains('/') {
        return Some(def.to_string());
    }
    None
}

fn parse_semver(tag: &str) -> Option<(u64, u64, u64)> {
    let clean = tag.trim().trim_start_matches('v').trim_start_matches('V');
    let core = clean.split('-').next()?;
    let mut parts = core.split('.');
    let major = parts.next()?.parse().ok()?;
    let minor = parts.next().unwrap_or("0").parse().ok()?;
    let patch = parts.next().unwrap_or("0").parse().ok()?;
    Some((major, minor, patch))
}

fn is_newer_version(latest: &str, current: &str) -> bool {
    match (parse_semver(latest), parse_semver(current)) {
        (Some(l), Some(c)) => l > c,
        _ => false,
    }
}

pub fn start_update_check(repo: String, silent: bool, ctx: egui::Context) -> ActiveUpdateCheck {
    let (tx, rx) = unbounded();
    thread::spawn(move || {
        let outcome = check_github_release(&repo);
        let _ = tx.send(outcome);
        ctx.request_repaint();
    });
    ActiveUpdateCheck {
        receiver: rx,
        silent,
    }
}

fn check_github_release(repo: &str) -> UpdateCheckOutcome {
    let url = format!("https://api.github.com/repos/{}/releases/latest", repo);
    let resp = match ureq::get(&url)
        .header("User-Agent", &format!("Flint/{}", CURRENT_VERSION))
        .header("Accept", "application/vnd.github+json")
        .call()
    {
        Ok(r) => r,
        Err(e) => return UpdateCheckOutcome::Error(format!("Update check failed: {}", e)),
    };

    let body = match resp.into_body().read_to_string() {
        Ok(s) => s,
        Err(e) => return UpdateCheckOutcome::Error(format!("Failed to read release info: {}", e)),
    };

    let rel: GitHubRelease = match serde_json::from_str(&body) {
        Ok(r) => r,
        Err(e) => return UpdateCheckOutcome::Error(format!("Invalid GitHub JSON: {}", e)),
    };

    if !is_newer_version(&rel.tag_name, CURRENT_VERSION) {
        return UpdateCheckOutcome::UpToDate;
    }

    let exe_asset = rel
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("flint.exe"))
        .or_else(|| {
            rel.assets
                .iter()
                .find(|a| a.name.to_ascii_lowercase().ends_with(".exe"))
        });

    let Some(exe_asset) = exe_asset else {
        return UpdateCheckOutcome::Error(format!(
            "Release {} has no .exe asset attached.",
            rel.tag_name
        ));
    };

    let checksums_url = rel
        .assets
        .iter()
        .find(|a| a.name.eq_ignore_ascii_case("checksums.txt"))
        .map(|a| a.browser_download_url.clone());

    UpdateCheckOutcome::Available(UpdateInfo {
        version: rel.tag_name,
        release_url: rel.html_url,
        download_url: exe_asset.browser_download_url.clone(),
        checksums_url,
        notes: rel.body,
    })
}

pub fn start_update_download(
    info: UpdateInfo,
    reopen_dir: Option<PathBuf>,
    ctx: egui::Context,
) -> ActiveUpdateDownload {
    let state = Arc::new(Mutex::new(UpdateDownloadState::Downloading {
        downloaded: 0,
        total: None,
    }));
    let state_bg = Arc::clone(&state);
    let version = info.version.clone();

    thread::spawn(move || {
        if let Err(err) = download_and_replace(&info, reopen_dir, &state_bg, &ctx) {
            if let Ok(mut g) = state_bg.lock() {
                *g = UpdateDownloadState::Error(err);
            }
            ctx.request_repaint();
        }
    });

    ActiveUpdateDownload { state, version }
}

fn download_and_replace(
    info: &UpdateInfo,
    reopen_dir: Option<PathBuf>,
    state: &Arc<Mutex<UpdateDownloadState>>,
    ctx: &egui::Context,
) -> Result<(), String> {
    let current_exe =
        std::env::current_exe().map_err(|e| format!("Cannot locate current exe: {}", e))?;
    let new_exe = current_exe.with_extension("exe.new");
    let old_exe = current_exe.with_extension("exe.old");

    let resp = ureq::get(&info.download_url)
        .header("User-Agent", &format!("Flint/{}", CURRENT_VERSION))
        .call()
        .map_err(|e| format!("Download failed: {}", e))?;

    let total_len = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok());

    let mut reader = resp.into_body().into_reader();
    let mut out_file =
        File::create(&new_exe).map_err(|e| format!("Cannot create {:?}: {}", new_exe, e))?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut downloaded: u64 = 0;

    loop {
        let n = reader
            .read(&mut buf)
            .map_err(|e| format!("Download read error: {}", e))?;
        if n == 0 {
            break;
        }
        out_file
            .write_all(&buf[..n])
            .map_err(|e| format!("Write error: {}", e))?;
        hasher.update(&buf[..n]);
        downloaded += n as u64;

        if let Ok(mut g) = state.lock() {
            *g = UpdateDownloadState::Downloading {
                downloaded,
                total: total_len,
            };
        }
        ctx.request_repaint();
    }
    drop(out_file);

    // Verify SHA-256 checksum if the release provides `checksums.txt`
    if let Some(cs_url) = &info.checksums_url {
        if let Ok(mut g) = state.lock() {
            *g = UpdateDownloadState::Verifying;
        }
        ctx.request_repaint();

        let cs_resp = ureq::get(cs_url)
            .header("User-Agent", &format!("Flint/{}", CURRENT_VERSION))
            .call()
            .map_err(|e| format!("Checksum download failed: {}", e))?;
        let cs_text = cs_resp
            .into_body()
            .read_to_string()
            .map_err(|e| format!("Checksum read failed: {}", e))?;

        let actual_hex = format!("{:x}", hasher.finalize());
        let expected_hex = cs_text.lines().find_map(|line| {
            let mut parts = line.split_whitespace();
            let hash = parts.next()?;
            let name = parts.next()?.trim_start_matches('*');
            if name.eq_ignore_ascii_case("flint.exe") {
                Some(hash.to_ascii_lowercase())
            } else {
                None
            }
        });

        if let Some(expected) = expected_hex {
            if expected != actual_hex {
                let _ = fs::remove_file(&new_exe);
                return Err("SHA-256 checksum mismatch! Update aborted for safety.".to_string());
            }
        }
    }

    if let Ok(mut g) = state.lock() {
        *g = UpdateDownloadState::Installing;
    }
    ctx.request_repaint();

    // Windows allows renaming a running `.exe` even though it cannot be overwritten in-place.
    if old_exe.exists() {
        let _ = fs::remove_file(&old_exe);
    }
    fs::rename(&current_exe, &old_exe)
        .map_err(|e| format!("Failed to stage old executable: {}", e))?;

    if let Err(e) = fs::rename(&new_exe, &current_exe) {
        // Roll back if rename fails
        let _ = fs::rename(&old_exe, &current_exe);
        return Err(format!("Failed to install new executable: {}", e));
    }

    // Spawn updated `flint.exe` (reopening current folder if any) and exit old process
    let mut cmd = std::process::Command::new(&current_exe);
    if let Some(dir) = reopen_dir {
        cmd.arg(dir);
    }
    let _ = cmd.spawn();
    std::process::exit(0);
}
