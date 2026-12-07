use std::fs;
use std::path::{Path, PathBuf};

use eframe::egui;

use crate::bidi::visual_text;
use crate::config::AppConfig;
use crate::file_ops::FolderClipboard;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DriveKind {
    Fixed,
    Removable,
    Remote,
    CdRom,
    RamDisk,
    Folder,
}

#[derive(Clone, Debug)]
pub enum FolderAction {
    ToggleFavorite(PathBuf),
    Cut(Vec<PathBuf>),
    Copy(Vec<PathBuf>),
    PasteInto(PathBuf),
    NewFolderIn(PathBuf),
    CopyToDialog(Vec<PathBuf>),
    MoveToDialog(Vec<PathBuf>),
    RenameDialog(PathBuf),
    DeleteDialog { paths: Vec<PathBuf>, permanent: bool },
    ShowSubfolders(PathBuf),
    OpenInFileManager(PathBuf),
    Properties(Vec<PathBuf>),
}

#[derive(Default)]
pub struct TreeOutput {
    pub clicked_path: Option<PathBuf>,
    pub action: Option<FolderAction>,
}

#[derive(Clone)]
pub struct TreeNode {
    pub path: PathBuf,
    pub name: String,
    pub kind: DriveKind,
    pub has_subdirs: Option<bool>,
    pub children: Option<Vec<TreeNode>>,
}

impl TreeNode {
    pub fn new(path: PathBuf, probe_children: bool) -> Self {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .unwrap_or_else(|| path.to_string_lossy().to_string());

        let has_subdirs = if probe_children {
            Some(probe_has_subdirs(&path))
        } else {
            None
        };

        Self {
            path,
            name,
            kind: DriveKind::Folder,
            has_subdirs,
            children: None,
        }
    }

    pub fn new_drive(path: PathBuf, display_name: String, kind: DriveKind) -> Self {
        Self {
            path,
            name: display_name,
            kind,
            has_subdirs: Some(true),
            children: None,
        }
    }

    pub fn populate(&mut self) {
        if self.children.is_some() {
            return;
        }
        self.reload_children();
    }

    pub fn reload_children(&mut self) {
        let probe_children = self.kind != DriveKind::Remote;
        let mut dirs = Vec::new();
        if let Ok(entries) = fs::read_dir(&self.path) {
            for entry in entries.flatten() {
                if let Ok(file_type) = entry.file_type() {
                    if file_type.is_dir() {
                        dirs.push(TreeNode::new(entry.path(), probe_children));
                    }
                }
            }
        }

        dirs.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        self.has_subdirs = Some(!dirs.is_empty());
        self.children = Some(dirs);
    }

    pub fn refresh_expanded(&mut self, ctx: &egui::Context, id_salt: &str) {
        let id = egui::Id::unique((id_salt, &self.path));
        let is_open =
            egui::collapsing_header::CollapsingState::load_with_default_open(ctx, id, false)
                .is_open();

        if self.children.is_some() && (is_open || self.kind != DriveKind::Folder) {
            let old_children = self.children.take().unwrap_or_default();
            self.reload_children();
            if let Some(new_children) = &mut self.children {
                for new_child in new_children.iter_mut() {
                    if let Some(old_match) = old_children.iter().find(|o| o.path == new_child.path) {
                        if old_match.children.is_some() {
                            new_child.children = old_match.children.clone();
                            new_child.refresh_expanded(ctx, id_salt);
                        }
                    }
                }
            }
        } else if self.kind != DriveKind::Remote {
            self.has_subdirs = Some(probe_has_subdirs(&self.path));
        }
    }
}

fn probe_has_subdirs(path: &Path) -> bool {
    if let Ok(entries) = fs::read_dir(path) {
        for entry in entries.flatten() {
            if let Ok(ft) = entry.file_type() {
                if ft.is_dir() {
                    return true;
                }
            }
        }
    }
    false
}

fn norm_path_str(p: &Path) -> String {
    let s = p.to_string_lossy();
    #[cfg(target_os = "windows")]
    {
        let trimmed = s.trim_end_matches(['\\', '/']);
        if trimmed.len() == 2 && trimmed.ends_with(':') {
            format!("{}\\", trimmed.to_ascii_lowercase())
        } else {
            trimmed.to_ascii_lowercase()
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        s.to_string()
    }
}

fn paths_equal(a: &Path, b: &Path) -> bool {
    norm_path_str(a) == norm_path_str(b)
}

fn path_is_ancestor_or_same(ancestor: &Path, target: &Path) -> bool {
    let anc = norm_path_str(ancestor);
    let tgt = norm_path_str(target);
    if anc == tgt {
        return true;
    }
    if anc.ends_with('\\') || anc.ends_with('/') {
        tgt.starts_with(&anc)
    } else {
        tgt.starts_with(&anc)
            && tgt
                .as_bytes()
                .get(anc.len())
                .map(|&b| b == b'\\' || b == b'/')
                .unwrap_or(false)
    }
}

pub struct DirectoryTree {
    pub root_nodes: Vec<TreeNode>,
    pub selected_path: Option<PathBuf>,
    pub scroll_to_selected: bool,
    id_salt: &'static str,
}

impl DirectoryTree {
    pub fn new(current_path: PathBuf) -> Self {
        Self::new_with_salt(current_path, "main_tree")
    }

    pub fn new_picker(current_path: PathBuf) -> Self {
        Self::new_with_salt(current_path, "picker_tree")
    }

    fn new_with_salt(current_path: PathBuf, id_salt: &'static str) -> Self {
        let mut root_nodes = Vec::new();

        #[cfg(target_os = "windows")]
        {
            for (drive_path, label, kind) in win32_drives::enumerate_drives() {
                let mut node = TreeNode::new_drive(PathBuf::from(&drive_path), label, kind);
                if path_is_ancestor_or_same(&node.path, &current_path) {
                    node.populate();
                }
                root_nodes.push(node);
            }
        }

        #[cfg(not(target_os = "windows"))]
        {
            let mut root =
                TreeNode::new_drive(PathBuf::from("/"), "/".to_string(), DriveKind::Fixed);
            root.populate();
            root_nodes.push(root);
        }

        Self {
            root_nodes,
            selected_path: Some(current_path),
            scroll_to_selected: false,
            id_salt,
        }
    }

    pub fn expand_to_path(&mut self, ctx: &egui::Context, target: &Path) {
        self.selected_path = Some(target.to_path_buf());
        self.scroll_to_selected = true;
        for root in &mut self.root_nodes {
            if path_is_ancestor_or_same(&root.path, target) {
                expand_node_to_path(root, ctx, self.id_salt, target);
                break;
            }
        }
    }

    pub fn refresh(&mut self, ctx: &egui::Context) {
        for root in &mut self.root_nodes {
            root.refresh_expanded(ctx, self.id_salt);
        }
    }

    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        config: &AppConfig,
        clipboard: Option<&FolderClipboard>,
    ) -> TreeOutput {
        let mut out = TreeOutput::default();
        let salt = self.id_salt;
        let mut did_scroll = false;

        egui::ScrollArea::vertical()
            .id_salt((salt, "scroll"))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for node in &mut self.root_nodes {
                    render_node(
                        ui,
                        node,
                        &self.selected_path,
                        self.scroll_to_selected,
                        &mut did_scroll,
                        salt,
                        Some((config, clipboard)),
                        &mut out,
                    );
                }
            });

        if did_scroll {
            self.scroll_to_selected = false;
        }
        if out.clicked_path.is_some() {
            self.selected_path = out.clicked_path.clone();
        }

        out
    }

    pub fn ui_picker(&mut self, ui: &mut egui::Ui) -> Option<PathBuf> {
        let mut out = TreeOutput::default();
        let salt = self.id_salt;
        let mut did_scroll = false;

        egui::ScrollArea::vertical()
            .id_salt((salt, "scroll"))
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for node in &mut self.root_nodes {
                    render_node(
                        ui,
                        node,
                        &self.selected_path,
                        self.scroll_to_selected,
                        &mut did_scroll,
                        salt,
                        None,
                        &mut out,
                    );
                }
            });

        if did_scroll {
            self.scroll_to_selected = false;
        }
        if out.clicked_path.is_some() {
            self.selected_path = out.clicked_path.clone();
        }
        out.clicked_path
    }
}

fn expand_node_to_path(
    node: &mut TreeNode,
    ctx: &egui::Context,
    id_salt: &str,
    target: &Path,
) {
    if paths_equal(&node.path, target) {
        return;
    }
    if path_is_ancestor_or_same(&node.path, target) {
        let id = egui::Id::unique((id_salt, &node.path));
        let mut state =
            egui::collapsing_header::CollapsingState::load_with_default_open(ctx, id, false);
        state.set_open(true);
        state.store(ctx);

        node.populate();
        if let Some(children) = &mut node.children {
            for child in children.iter_mut() {
                if path_is_ancestor_or_same(&child.path, target) {
                    expand_node_to_path(child, ctx, id_salt, target);
                    break;
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_node(
    ui: &mut egui::Ui,
    node: &mut TreeNode,
    selected: &Option<PathBuf>,
    scroll_to_selected: bool,
    did_scroll: &mut bool,
    id_salt: &str,
    menu_ctx: Option<(&AppConfig, Option<&FolderClipboard>)>,
    out: &mut TreeOutput,
) {
    let is_selected = selected
        .as_ref()
        .map(|s| paths_equal(&node.path, s))
        .unwrap_or(false);
    let is_cut = menu_ctx
        .and_then(|(_, cb)| cb)
        .map(|cb| cb.contains_cut(&node.path))
        .unwrap_or(false);

    let icon = match node.kind {
        DriveKind::Fixed | DriveKind::RamDisk => "💾",
        DriveKind::Removable => "🔌",
        DriveKind::Remote => "🌐",
        DriveKind::CdRom => "💿",
        DriveKind::Folder => {
            if node.children.is_some() && node.has_subdirs == Some(true) {
                "📂"
            } else {
                "📁"
            }
        }
    };

    let display_name = visual_text(&node.name);
    let mut label_text = egui::RichText::new(format!("{} {}", icon, display_name));
    if is_selected {
        label_text = label_text.strong().color(egui::Color32::WHITE);
    } else if is_cut {
        label_text = label_text.color(egui::Color32::GRAY);
    }

    if node.has_subdirs == Some(false) && node.kind == DriveKind::Folder {
        ui.horizontal(|ui| {
            ui.add_space(18.0);
            let resp = ui.selectable_label(is_selected, label_text);
            if is_selected && scroll_to_selected {
                resp.scroll_to_me(Some(egui::Align::Center));
                *did_scroll = true;
            }
            if resp.clicked() {
                out.clicked_path = Some(node.path.clone());
            }
            if let Some((cfg, cb)) = menu_ctx {
                attach_folder_context_menu(&resp, &node.path, false, cfg, cb, &mut out.action);
            }
        });
        return;
    }

    let id = egui::Id::unique((id_salt, &node.path));
    let state =
        egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
    let is_open = state.is_open();
    let mut label_clicked = false;
    let is_drive = node.kind != DriveKind::Folder;

    state
        .show_header(ui, |ui| {
            let resp = ui.selectable_label(is_selected, label_text);
            if is_selected && scroll_to_selected {
                resp.scroll_to_me(Some(egui::Align::Center));
                *did_scroll = true;
            }
            if resp.clicked() {
                out.clicked_path = Some(node.path.clone());
                label_clicked = true;
            }
            if let Some((cfg, cb)) = menu_ctx {
                attach_folder_context_menu(&resp, &node.path, is_drive, cfg, cb, &mut out.action);
            }
        })
        .body(|ui| {
            node.populate();

            if let Some(children) = &mut node.children {
                for child in children {
                    render_node(
                        ui,
                        child,
                        selected,
                        scroll_to_selected,
                        did_scroll,
                        id_salt,
                        menu_ctx,
                        out,
                    );
                }
            }
        });

    if label_clicked && !is_open {
        let mut post_state =
            egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
        post_state.set_open(true);
        post_state.store(ui.ctx());
    }
}

fn attach_folder_context_menu(
    resp: &egui::Response,
    path: &PathBuf,
    is_drive: bool,
    config: &AppConfig,
    clipboard: Option<&FolderClipboard>,
    out_action: &mut Option<FolderAction>,
) {
    resp.context_menu(|ui| {
        ui.set_min_width(210.0);

        let is_fav = config.is_favorite(path);
        let fav_label = if is_fav {
            "★ Remove from Favorites"
        } else {
            "☆ Add to Favorites"
        };
        if ui.button(fav_label).clicked() {
            *out_action = Some(FolderAction::ToggleFavorite(path.clone()));
            ui.close();
        }

        ui.separator();

        if !is_drive {
            if ui.button("✂ Cut  (Ctrl+X)").clicked() {
                *out_action = Some(FolderAction::Cut(vec![path.clone()]));
                ui.close();
            }
            if ui.button("📋 Copy  (Ctrl+C)").clicked() {
                *out_action = Some(FolderAction::Copy(vec![path.clone()]));
                ui.close();
            }
        }
        if ui
            .add_enabled(clipboard.is_some(), egui::Button::new("📥 Paste  (Ctrl+V)"))
            .clicked()
        {
            *out_action = Some(FolderAction::PasteInto(path.clone()));
            ui.close();
        }

        ui.separator();

        if ui.button("📁 New Folder...").clicked() {
            *out_action = Some(FolderAction::NewFolderIn(path.clone()));
            ui.close();
        }
        if !is_drive {
            if ui.button("📤 Copy to Folder...  (C)").clicked() {
                *out_action = Some(FolderAction::CopyToDialog(vec![path.clone()]));
                ui.close();
            }
            if ui.button("📦 Move to Folder...  (M)").clicked() {
                *out_action = Some(FolderAction::MoveToDialog(vec![path.clone()]));
                ui.close();
            }
        }

        if !is_drive {
            ui.separator();
            if ui.button("✏ Rename...  (F2)").clicked() {
                *out_action = Some(FolderAction::RenameDialog(path.clone()));
                ui.close();
            }
            let shift_held = ui.input(|i| i.modifiers.shift);
            let del_label = if shift_held {
                "⚠ Delete Permanently  (Shift+Del)"
            } else {
                "🗑 Delete  (Del / Shift+Del)"
            };
            if ui.button(del_label).clicked() {
                *out_action = Some(FolderAction::DeleteDialog {
                    paths: vec![path.clone()],
                    permanent: shift_held,
                });
                ui.close();
            }
        }

        ui.separator();

        if ui.button("🔍 Show Files in Subfolders").clicked() {
            *out_action = Some(FolderAction::ShowSubfolders(path.clone()));
            ui.close();
        }
        if ui.button("🗂 Open in File Manager").clicked() {
            *out_action = Some(FolderAction::OpenInFileManager(path.clone()));
            ui.close();
        }
        if ui.button("ℹ Folder Properties").clicked() {
            *out_action = Some(FolderAction::Properties(vec![path.clone()]));
            ui.close();
        }
    });
}

#[cfg(target_os = "windows")]
mod win32_drives {
    use super::DriveKind;

    const DRIVE_REMOVABLE: u32 = 2;
    const DRIVE_FIXED: u32 = 3;
    const DRIVE_REMOTE: u32 = 4;
    const DRIVE_CDROM: u32 = 5;
    const DRIVE_RAMDISK: u32 = 6;
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;

    #[link(name = "kernel32")]
    extern "system" {
        fn GetLogicalDrives() -> u32;
        fn GetDriveTypeW(lp_root_path_name: *const u16) -> u32;
        fn SetErrorMode(u_mode: u32) -> u32;
        fn GetVolumeInformationW(
            lp_root_path_name: *const u16,
            lp_volume_name_buffer: *mut u16,
            n_volume_name_size: u32,
            lp_volume_serial_number: *mut u32,
            lp_maximum_component_length: *mut u32,
            lp_file_system_flags: *mut u32,
            lp_file_system_name_buffer: *mut u16,
            n_file_system_name_size: u32,
        ) -> i32;
    }

    pub fn enumerate_drives() -> Vec<(String, String, DriveKind)> {
        let mut drives = Vec::new();
        let mask = unsafe { GetLogicalDrives() };
        let prev_mode = unsafe { SetErrorMode(SEM_FAILCRITICALERRORS) };

        for bit in 0..26u32 {
            if (mask & (1 << bit)) == 0 {
                continue;
            }
            let letter = (b'A' + bit as u8) as char;
            let drive_path = format!("{}:\\", letter);
            let wide_root: Vec<u16> = drive_path.encode_utf16().chain(std::iter::once(0)).collect();

            let dtype = unsafe { GetDriveTypeW(wide_root.as_ptr()) };
            let kind = match dtype {
                DRIVE_FIXED => DriveKind::Fixed,
                DRIVE_REMOVABLE => DriveKind::Removable,
                DRIVE_REMOTE => DriveKind::Remote,
                DRIVE_CDROM => DriveKind::CdRom,
                DRIVE_RAMDISK => DriveKind::RamDisk,
                _ => continue,
            };

            let label = if matches!(
                kind,
                DriveKind::Fixed | DriveKind::RamDisk | DriveKind::Removable
            ) {
                query_volume_label(&wide_root)
            } else {
                None
            };

            let display_name = match (label, kind) {
                (Some(vol), _) if !vol.is_empty() => format!("{} ({}:)", vol, letter),
                (_, DriveKind::Fixed) => format!("Local Disk ({}:)", letter),
                (_, DriveKind::Removable) => format!("Removable ({}:)", letter),
                (_, DriveKind::Remote) => format!("Network ({}:)", letter),
                (_, DriveKind::CdRom) => format!("Optical ({}:)", letter),
                (_, DriveKind::RamDisk) => format!("RAM Disk ({}:)", letter),
                _ => format!("{}:", letter),
            };

            drives.push((drive_path, display_name, kind));
        }

        unsafe {
            SetErrorMode(prev_mode);
        }

        drives
    }

    fn query_volume_label(wide_root: &[u16]) -> Option<String> {
        let mut vol_buf = [0u16; 261];
        let ok = unsafe {
            GetVolumeInformationW(
                wide_root.as_ptr(),
                vol_buf.as_mut_ptr(),
                vol_buf.len() as u32,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        if ok == 0 {
            return None;
        }
        let end = vol_buf.iter().position(|&c| c == 0).unwrap_or(vol_buf.len());
        Some(String::from_utf16_lossy(&vol_buf[..end]))
    }
}
