use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use eframe::egui;

use crate::bidi::visual_text;
use crate::cache::ViewerCache;
use crate::file_ops::{validate_entry_name, ActiveFileOp, FileOpKind};
use crate::types::*;
use crate::ui_tree::FolderAction;
use crate::{apply_theme, FolderModal, PhotoViewerApp, SelectionFocus};

/// Subtle Lap-style gap between photos (in logical pixels) and soft tile corner rounding.
const TILE_GAP: f32 = 4.0;
const WALL_PADDING: f32 = 4.0;
const TILE_RADIUS: f32 = 8.0;

#[derive(Clone, Debug)]
pub struct JustifiedRow {
    pub y_start: f32,
    pub height: f32,
    pub start_idx: usize,
    pub end_idx: usize,
    pub widths: Vec<f32>,
}

/// Cached virtualized justified-row layout (preserves exact portrait/landscape/panorama aspect ratios
/// with Lap-style 4px gaps and instant O(log N) viewport culling).
#[derive(Default)]
pub struct JustifiedLayout {
    pub rows: Vec<JustifiedRow>,
    pub total_height: f32,
    cached_width: f32,
    cached_target_h: f32,
    cached_version: u64,
    cached_count: usize,
    cached_rigid: bool,
}

impl JustifiedLayout {
    pub fn ensure_updated(
        &mut self,
        photos: &[PhotoInfo],
        avail_w: f32,
        target_h: f32,
        version: u64,
        rigid_mode: bool,
    ) {
        let inner_w = (avail_w - WALL_PADDING * 2.0).max(64.0);
        if (self.cached_width - inner_w).abs() < 1.0
            && (self.cached_target_h - target_h).abs() < 0.1
            && self.cached_version == version
            && self.cached_count == photos.len()
            && self.cached_rigid == rigid_mode
        {
            return;
        }

        self.rows.clear();
        self.cached_width = inner_w;
        self.cached_target_h = target_h;
        self.cached_version = version;
        self.cached_count = photos.len();
        self.cached_rigid = rigid_mode;

        if photos.is_empty() {
            self.total_height = 0.0;
            return;
        }

        if rigid_mode {
            // Rigid uniform cards grid (square image box + compact 24px filename bar below)
            let card_gap = 8.0_f32;
            let card_w = (target_h + 12.0).max(80.0);
            let card_h = target_h + 30.0;
            let cols = ((inner_w + card_gap) / (card_w + card_gap))
                .floor()
                .max(1.0) as usize;
            let mut y = WALL_PADDING;
            let mut idx = 0usize;
            while idx < photos.len() {
                let end = (idx + cols).min(photos.len());
                let widths = vec![card_w; end - idx];
                self.rows.push(JustifiedRow {
                    y_start: y,
                    height: card_h,
                    start_idx: idx,
                    end_idx: end,
                    widths,
                });
                y += card_h + card_gap;
                idx = end;
            }
            self.total_height = y + WALL_PADDING;
            return;
        }

        let mut y = WALL_PADDING;
        let mut row_start = 0usize;
        let mut row_ars: Vec<f32> = Vec::with_capacity(16);
        let mut sum_ar = 0.0_f32;

        for (i, photo) in photos.iter().enumerate() {
            let ar = photo_aspect_ratio(photo);
            let prev_sum_ar = sum_ar;
            let new_sum_ar = sum_ar + ar;

            let n_new = row_ars.len() + 1;
            let gaps_new = TILE_GAP * (n_new.saturating_sub(1) as f32);
            let width_at_target = new_sum_ar * target_h + gaps_new;

            if width_at_target >= inner_w && !row_ars.is_empty() {
                let gaps_prev = TILE_GAP * (row_ars.len().saturating_sub(1) as f32);
                let h_without = ((inner_w - gaps_prev) / prev_sum_ar).max(24.0);
                let h_with = ((inner_w - gaps_new) / new_sum_ar).max(24.0);

                if (h_with - target_h).abs() <= (h_without - target_h).abs() {
                    row_ars.push(ar);
                    self.push_justified_row(
                        &mut y,
                        row_start,
                        i + 1,
                        &row_ars,
                        h_with,
                        inner_w,
                        true,
                    );
                    row_ars.clear();
                    sum_ar = 0.0;
                    row_start = i + 1;
                } else {
                    self.push_justified_row(
                        &mut y,
                        row_start,
                        i,
                        &row_ars,
                        h_without,
                        inner_w,
                        true,
                    );
                    row_ars.clear();
                    row_ars.push(ar);
                    sum_ar = ar;
                    row_start = i;
                }
            } else {
                row_ars.push(ar);
                sum_ar = new_sum_ar;
            }
        }

        if !row_ars.is_empty() {
            let gaps = TILE_GAP * (row_ars.len().saturating_sub(1) as f32);
            let natural_w = sum_ar * target_h + gaps;
            let justify_last = natural_w >= inner_w * 0.82;
            let row_h = if justify_last {
                ((inner_w - gaps) / sum_ar).max(24.0)
            } else {
                target_h
            };
            self.push_justified_row(
                &mut y,
                row_start,
                photos.len(),
                &row_ars,
                row_h,
                inner_w,
                justify_last,
            );
        }

        self.total_height = y + WALL_PADDING;
    }

    #[allow(clippy::too_many_arguments)]
    fn push_justified_row(
        &mut self,
        y: &mut f32,
        start_idx: usize,
        end_idx: usize,
        ars: &[f32],
        row_h: f32,
        inner_w: f32,
        flush_right: bool,
    ) {
        let mut widths = Vec::with_capacity(ars.len());
        let mut used_w = 0.0_f32;
        let last = ars.len().saturating_sub(1);

        for (k, &ar) in ars.iter().enumerate() {
            let w = if flush_right && k == last {
                (inner_w - used_w).max(1.0)
            } else {
                (ar * row_h).max(1.0)
            };
            widths.push(w);
            used_w += w + TILE_GAP;
        }

        self.rows.push(JustifiedRow {
            y_start: *y,
            height: row_h,
            start_idx,
            end_idx,
            widths,
        });
        *y += row_h + TILE_GAP;
    }
}

fn photo_aspect_ratio(photo: &PhotoInfo) -> f32 {
    let raw = if let Some((w, h)) = photo.dimensions {
        if h > 0 {
            w as f32 / h as f32
        } else {
            1.5
        }
    } else if let Some(tex) = photo.display_texture() {
        let [w, h] = tex.resolution();
        if h > 0 {
            w as f32 / h as f32
        } else {
            1.5
        }
    } else {
        1.5
    };
    raw.clamp(0.35, 3.5)
}

#[inline]
fn lerp_f32(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn lerp_rect(a: egui::Rect, b: egui::Rect, t: f32) -> egui::Rect {
    egui::Rect::from_min_max(
        egui::pos2(lerp_f32(a.min.x, b.min.x, t), lerp_f32(a.min.y, b.min.y, t)),
        egui::pos2(lerp_f32(a.max.x, b.max.x, t), lerp_f32(a.max.y, b.max.y, t)),
    )
}

#[inline]
fn rect_max_delta(a: egui::Rect, b: egui::Rect) -> f32 {
    (a.min.x - b.min.x)
        .abs()
        .max((a.min.y - b.min.y).abs())
        .max((a.max.x - b.max.x).abs())
        .max((a.max.y - b.max.y).abs())
}

pub fn render_browser(app: &mut PhotoViewerApp, ui: &mut egui::Ui) -> Option<AppState> {
    let ctx = ui.ctx().clone();
    let mut next_state = None;
    let mut pending_action: Option<FolderAction> = None;

    // Global Browser hotkeys (only when no modal and no text box has focus)
    if app.active_modal.is_none() && !ctx.egui_wants_keyboard_input() {
        let (f5, f2, del, shift, ctrl_a, esc, ctrl_x, ctrl_c, ctrl_v, key_m, key_c) =
            ctx.input(|i| {
                let ctrl = i.modifiers.ctrl || i.modifiers.command;
                let shift = i.modifiers.shift;
                let raw_del = i.key_pressed(egui::Key::Delete)
                    || i.events.iter().any(|e| {
                        matches!(
                            e,
                            egui::Event::Key {
                                key: egui::Key::Delete,
                                pressed: true,
                                ..
                            }
                        )
                    });
                let cut_ev = i.events.iter().any(|e| matches!(e, egui::Event::Cut));
                let copy_ev = i.events.iter().any(|e| matches!(e, egui::Event::Copy));
                let paste_ev = i
                    .events
                    .iter()
                    .any(|e| matches!(e, egui::Event::Paste(_)));

                let del_triggered = raw_del || (cut_ev && shift && !ctrl);
                let ctrl_x_triggered = (ctrl && i.key_pressed(egui::Key::X)) || (cut_ev && !shift);
                let ctrl_c_triggered = (ctrl && i.key_pressed(egui::Key::C)) || copy_ev;
                let ctrl_v_triggered = (ctrl && i.key_pressed(egui::Key::V)) || paste_ev;

                (
                    i.key_pressed(egui::Key::F5),
                    i.key_pressed(egui::Key::F2),
                    del_triggered,
                    shift,
                    ctrl && i.key_pressed(egui::Key::A),
                    i.key_pressed(egui::Key::Escape),
                    ctrl_x_triggered,
                    ctrl_c_triggered,
                    ctrl_v_triggered,
                    !ctrl && !i.modifiers.alt && i.key_pressed(egui::Key::M),
                    !ctrl && !i.modifiers.alt && i.key_pressed(egui::Key::C),
                )
            });

        if f5 {
            app.refresh_browser(ctx.clone());
        } else if ctrl_a && !app.photos.is_empty() {
            app.selected_photos = app.photos.iter().map(|p| p.meta.path.clone()).collect();
            app.selection_anchor = Some(0);
            app.active_focus = SelectionFocus::File;
        } else if esc && !app.selected_photos.is_empty() {
            app.selected_photos.clear();
            app.selection_anchor = None;
        } else {
            let active_targets: Vec<PathBuf> = match app.active_focus {
                SelectionFocus::File => {
                    let sel = app.selected_photos_in_order();
                    if !sel.is_empty() {
                        sel
                    } else {
                        app.directory_tree
                            .selected_path
                            .clone()
                            .into_iter()
                            .collect()
                    }
                }
                SelectionFocus::Folder => app
                    .directory_tree
                    .selected_path
                    .clone()
                    .into_iter()
                    .collect(),
            };

            if !active_targets.is_empty() {
                let any_drive = active_targets.iter().any(|p| p.parent().is_none());
                if f2 && active_targets.len() == 1 && !any_drive {
                    pending_action = Some(FolderAction::RenameDialog(active_targets[0].clone()));
                } else if del && !any_drive {
                    pending_action = Some(FolderAction::DeleteDialog {
                        paths: active_targets,
                        permanent: shift,
                    });
                } else if key_m && !any_drive {
                    pending_action = Some(FolderAction::MoveToDialog(active_targets));
                } else if key_c && !any_drive {
                    pending_action = Some(FolderAction::CopyToDialog(active_targets));
                } else if ctrl_x && !any_drive {
                    pending_action = Some(FolderAction::Cut(active_targets));
                } else if ctrl_c && !any_drive {
                    pending_action = Some(FolderAction::Copy(active_targets));
                } else if ctrl_v && app.clipboard.is_some() {
                    let paste_dir = if active_targets.len() == 1 && active_targets[0].is_dir() {
                        Some(active_targets[0].clone())
                    } else {
                        app.current_directory.clone()
                    };
                    if let Some(dir) = paste_dir {
                        pending_action = Some(FolderAction::PasteInto(dir));
                    }
                }
            }
        }
    }

    // --- TOP TOOLBAR ---
    egui::Panel::top("toolbar").show(ui, |ui| {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.label("📁 Path:");
            let path_response =
                ui.add(egui::TextEdit::singleline(&mut app.path_input).desired_width(300.0));

            if path_response.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                let p = PathBuf::from(&app.path_input);
                app.navigate_to_folder(p, false, ctx.clone());
            }

            if let Some(cur_dir) = app.current_directory.clone() {
                let is_fav = app.config.is_favorite(&cur_dir);
                let star = if is_fav { "★" } else { "☆" };
                let tip = if is_fav {
                    "Remove current folder from Favorites"
                } else {
                    "Add current folder to Favorites"
                };
                if ui.button(star).on_hover_text(tip).clicked() {
                    pending_action = Some(FolderAction::ToggleFavorite(cur_dir));
                }
            }

            if ui
                .button("🔄")
                .on_hover_text("Refresh directory tree and files (F5)")
                .clicked()
            {
                app.refresh_browser(ctx.clone());
            }

            if app.include_subfolders {
                if let Some(cur_dir) = app.current_directory.clone() {
                    if ui
                        .small_button("📂 Subfolders ✕")
                        .on_hover_text(
                            "Showing files in all subfolders — click to show only this folder",
                        )
                        .clicked()
                    {
                        app.load_directory(cur_dir, false, ctx.clone());
                    }
                }
            }

            ui.separator();
            ui.label("Sort by:");
            let mut sort_changed = false;
            let prev_sort = app.sort_by;

            egui::ComboBox::from_id_salt("sort_combo")
                .selected_text(format!("{:?}", app.sort_by))
                .show_ui(ui, |ui| {
                    ui.selectable_value(&mut app.sort_by, SortCriteria::Name, "Name");
                    ui.selectable_value(&mut app.sort_by, SortCriteria::Type, "Type");
                    ui.selectable_value(&mut app.sort_by, SortCriteria::Created, "Date Created");
                    ui.selectable_value(&mut app.sort_by, SortCriteria::Modified, "Date Modified");
                    ui.selectable_value(&mut app.sort_by, SortCriteria::Size, "File Size");
                    ui.selectable_value(
                        &mut app.sort_by,
                        SortCriteria::Resolution,
                        "Resolution (MP)",
                    );
                });

            if app.sort_by != prev_sort {
                sort_changed = true;
            }

            let order_text = if app.sort_asc { "⬆ Asc" } else { "⬇ Desc" };
            if ui.button(order_text).clicked() {
                app.sort_asc = !app.sort_asc;
                sort_changed = true;
            }
            if sort_changed {
                app.sort_photos(true);
            }

            ui.separator();
            let layout_btn_text = if app.config.rigid_grid_mode {
                "⊞ Cards"
            } else {
                "▤ Flow"
            };
            let layout_tip = if app.config.rigid_grid_mode {
                "Rigid Cards view — click to switch to dynamic Flow wall"
            } else {
                "Dynamic Flow wall — click to switch to Rigid Cards view"
            };
            if ui.button(layout_btn_text).on_hover_text(layout_tip).clicked() {
                app.config.rigid_grid_mode = !app.config.rigid_grid_mode;
                app.config.save();
                app.tile_anim_rects.clear();
                app.last_visible_range = None;
            }
            ui.label(
                egui::RichText::new(format!("Size: {:.0}px (Ctrl+Wheel)", app.thumb_size))
                    .size(11.0)
                    .color(egui::Color32::GRAY),
            );

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if ui
                    .button("⚙")
                    .on_hover_text("Flint Settings (Windows Integration & Auto-Update)")
                    .clicked()
                {
                    app.active_modal = Some(FolderModal::Settings);
                }

                let theme_icon = if app.dark_mode { "☀" } else { "🌙" };
                let theme_tip = if app.dark_mode {
                    "Switch to Light Theme"
                } else {
                    "Switch to Dark Theme"
                };
                if ui.button(theme_icon).on_hover_text(theme_tip).clicked() {
                    app.dark_mode = !app.dark_mode;
                    apply_theme(&ctx, app.dark_mode);
                }

                if let Some(upd) = app.available_update.clone() {
                    let btn = egui::Button::new(
                        egui::RichText::new(format!("⬆ Update {}", upd.version))
                            .color(egui::Color32::WHITE)
                            .strong()
                            .size(11.5),
                    )
                    .fill(egui::Color32::from_rgb(35, 135, 75));
                    if ui
                        .add(btn)
                        .on_hover_text("A newer version of Flint is available on GitHub")
                        .clicked()
                    {
                        app.active_modal = Some(FolderModal::UpdateAvailable(upd));
                    }
                }
            });
        });
        ui.add_space(4.0);
    });

    // --- BOTTOM STATUS BAR ---
    egui::Panel::bottom("status_bar").show(ui, |ui| {
        ui.vertical(|ui| {
            ui.add_space(4.0);
            ui.horizontal(|ui| {
                let progress = if app.total_bytes > 0 {
                    app.processed_bytes as f32 / app.total_bytes as f32
                } else {
                    0.0
                };
                ui.add(
                    egui::ProgressBar::new(progress)
                        .show_percentage()
                        .desired_width(180.0),
                );
                let tpt = if app.processed_files > 0 {
                    app.scan_time / app.processed_files as f32
                } else {
                    0.0
                };
                let is_hdd_now = app.thumbnail_loader.as_ref().map(|l| l.is_hdd);
                let drive_mode = match is_hdd_now {
                    Some(true) => "HDD (2x I/O)",
                    Some(false) => "SSD (Full I/O)",
                    None => "--",
                };
                if let Some(currently_hdd) = is_hdd_now {
                    let btn = ui
                        .small_button(drive_mode)
                        .on_hover_text(
                            "Click to toggle HDD (2x I/O) / SSD (Full I/O) for this drive",
                        );
                    if btn.clicked() {
                        if let Some(dir) = app.current_directory.clone() {
                            crate::storage_info::set_hdd_override(&dir, !currently_hdd);
                            app.load_directory(dir, app.include_subfolders, ctx.clone());
                        }
                    }
                }
                ui.label(format!(
                    "Elapsed: {:.2}s | Wall Avg: {:.3}s / thumb",
                    app.scan_time, tpt
                ));
                ui.separator();
                let emb_avg = if app.embedded_preview_count > 0 {
                    format!(
                        "{:.1} ms/thr",
                        app.embedded_preview_total_ms / app.embedded_preview_count as f64
                    )
                } else {
                    "--".to_string()
                };
                let full_avg = if app.full_decode_count > 0 {
                    format!(
                        "{:.1} ms/thr",
                        app.full_decode_total_ms / app.full_decode_count as f64
                    )
                } else {
                    "--".to_string()
                };
                ui.label(format!(
                    "Embedded: {} ({})",
                    app.embedded_preview_count, emb_avg
                ));
                ui.separator();
                ui.label(format!(
                    "Full Photo: {} ({})",
                    app.full_decode_count, full_avg
                ));
                if app.video_decode_count > 0 {
                    let vid_avg = format!(
                        "{:.1} ms/thr",
                        app.video_decode_total_ms / app.video_decode_count as f64
                    );
                    ui.separator();
                    ui.label(format!("Video: {} ({})", app.video_decode_count, vid_avg));
                }
            });
            ui.separator();
            ui.horizontal(|ui| {
                let total_mb = app.total_bytes as f64 / 1_048_576.0;
                ui.label(format!("Total Items: {}", app.photos.len()));
                ui.separator();
                let sel_count = app.selected_photos.len();
                if sel_count > 0 {
                    let sel_bytes: u64 = app
                        .photos
                        .iter()
                        .filter(|p| app.selected_photos.contains(&p.meta.path))
                        .map(|p| p.meta.size)
                        .sum();
                    ui.label(format!(
                        "Selected: {} ({:.2} MB)",
                        sel_count,
                        sel_bytes as f64 / 1_048_576.0
                    ));
                } else {
                    ui.label("Selected: 0");
                }
                ui.separator();
                ui.label(format!("Total Size: {:.2} MB", total_mb));

                if let Some(op) = &app.active_file_op {
                    ui.separator();
                    ui.spinner();
                    ui.label(egui::RichText::new(&op.label).strong());
                } else if let Some((msg, is_err, _)) = &app.status_toast {
                    ui.separator();
                    let col = if *is_err {
                        egui::Color32::from_rgb(235, 80, 70)
                    } else {
                        egui::Color32::from_rgb(80, 190, 120)
                    };
                    ui.label(egui::RichText::new(visual_text(msg)).color(col).strong());
                }
            });
            ui.add_space(4.0);
        });
    });

    // --- LEFT SIDEBAR: FAVORITES + DIRECTORY TREE ---
    egui::Panel::left("tree_panel")
        .resizable(true)
        .default_size(270.0)
        .show(ui, |ui| {
            ui.add_space(4.0);

            egui::CollapsingHeader::new(egui::RichText::new("★ Favorites").strong())
                .default_open(true)
                .show(ui, |ui| {
                    if app.config.favorites.is_empty() {
                        ui.label(
                            egui::RichText::new("Right-click any folder to pin it here")
                                .italics()
                                .size(11.0)
                                .color(egui::Color32::GRAY),
                        );
                    } else {
                        let favs = app.config.favorites.clone();
                        let mut jump_to: Option<PathBuf> = None;
                        let mut remove_fav: Option<PathBuf> = None;

                        for fav in favs {
                            let is_cur = app.current_directory.as_ref() == Some(&fav);
                            let name = fav
                                .file_name()
                                .map(|n| n.to_string_lossy().to_string())
                                .unwrap_or_else(|| fav.to_string_lossy().to_string());
                            let disp = visual_text(&name);
                            let txt = if is_cur {
                                egui::RichText::new(format!("★ {}", disp))
                                    .strong()
                                    .color(egui::Color32::WHITE)
                            } else {
                                egui::RichText::new(format!("★ {}", disp))
                            };
                            let resp = ui
                                .selectable_label(is_cur, txt)
                                .on_hover_text(visual_text(&fav.to_string_lossy()));
                            if resp.clicked() {
                                jump_to = Some(fav.clone());
                            }
                            resp.context_menu(|ui| {
                                if ui.button("★ Remove from Favorites").clicked() {
                                    remove_fav = Some(fav.clone());
                                    ui.close();
                                }
                                if ui.button("🗂 Open in File Manager").clicked() {
                                    crate::file_ops::open_in_file_manager(&fav);
                                    ui.close();
                                }
                            });
                        }

                        if let Some(target) = jump_to {
                            app.navigate_to_folder(target, false, ctx.clone());
                        }
                        if let Some(rem) = remove_fav {
                            app.config.remove_favorite(&rem);
                        }
                    }
                });

            ui.separator();
            ui.heading("Folders");
            ui.separator();

            let tree_out = app
                .directory_tree
                .ui(ui, &app.config, app.clipboard.as_ref());
            if let Some(new_path) = tree_out.clicked_path {
                app.active_focus = SelectionFocus::Folder;
                app.load_directory(new_path, false, ctx.clone());
            }
            if let Some(act) = tree_out.action {
                pending_action = Some(act);
            }
        });

    // --- CENTRAL VIRTUALIZED JUSTIFIED PHOTO WALL (4px Lap gap + card-glide reflow animation) ---
    let canvas_bg = if app.dark_mode {
        egui::Color32::from_rgb(13, 15, 19)
    } else {
        egui::Color32::from_rgb(240, 242, 245)
    };

    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(canvas_bg))
        .show(ui, |ui| {
            // Gentle discrete Ctrl + Mouse Wheel resizing (1 notch = ~7% step, no multi-frame runaway)
            let grid_rect = ui.available_rect_before_wrap();
            let prev_thumb_size = app.thumb_size;
            if app.active_modal.is_none() && ui.rect_contains_pointer(grid_rect) {
                let (ctrl, wheel_y, zoom_delta) = ctx.input(|i| {
                    let ctrl = i.modifiers.ctrl || i.modifiers.command;
                    let wheel_y: f32 = i
                        .events
                        .iter()
                        .filter_map(|e| match e {
                            egui::Event::MouseWheel { delta, .. } => Some(delta.y),
                            _ => None,
                        })
                        .sum();
                    (ctrl, wheel_y, i.zoom_delta())
                });
                if ctrl && wheel_y != 0.0 {
                    app.adjust_thumb_size_step(wheel_y.signum());
                } else if !ctrl && (zoom_delta - 1.0).abs() > 0.002 {
                    // Trackpad pinch-to-zoom fallback
                    app.adjust_thumb_size_factor(zoom_delta.powf(0.4));
                }
            }

            let scrollbar_reserve =
                ui.spacing().scroll.bar_width + ui.spacing().scroll.bar_outer_margin + 4.0;
            let avail_w = (ui.available_width() - scrollbar_reserve).max(64.0);
            let total_photos = app.photos.len();

            let rigid_mode = app.config.rigid_grid_mode;
            app.justified_layout.ensure_updated(
                &app.photos,
                avail_w,
                app.thumb_size,
                app.layout_version,
                rigid_mode,
            );

            // Cursor-anchored scroll compensation: keep the photo under the mouse cursor in place
            // while surrounding photos glide smoothly around it during Ctrl+Wheel resize!
            let mut scroll_override_y: Option<f32> = None;
            if (app.thumb_size - prev_thumb_size).abs() > 0.05 {
                if let Some((anchor_idx, desired_rel_y)) = app.last_zoom_anchor {
                    let row_pos = app
                        .justified_layout
                        .rows
                        .partition_point(|r| r.end_idx <= anchor_idx);
                    if let Some(row) = app.justified_layout.rows.get(row_pos) {
                        let new_center_y = row.y_start + row.height * 0.5;
                        let max_scroll =
                            (app.justified_layout.total_height - grid_rect.height()).max(0.0);
                        let new_scroll_y = (new_center_y - desired_rel_y).clamp(0.0, max_scroll);
                        let delta_scroll_y = new_scroll_y - app.last_scroll_y;
                        if delta_scroll_y.abs() > 0.1 {
                            for rect in app.tile_anim_rects.values_mut() {
                                *rect = rect.translate(egui::vec2(0.0, delta_scroll_y));
                            }
                        }
                        scroll_override_y = Some(new_scroll_y);
                        app.last_scroll_y = new_scroll_y;
                    }
                }
            }

            let dt = ctx.input(|i| i.stable_dt).clamp(0.001, 0.05);
            let anim_t = 1.0 - (-6.5 * dt).exp();
            let mut any_animating = false;

            let mut open_idx: Option<usize> = None;
            let mut click_event: Option<(usize, bool, bool, bool)> = None;
            let mut visible_range: Option<(usize, usize)> = None;
            let cur_dir_for_paste = app.current_directory.clone();
            let has_clipboard = app.clipboard.is_some();
            let current_selected_ordered = app.selected_photos_in_order();
            let dark_mode = app.dark_mode;

            let mut scroll_area = egui::ScrollArea::vertical().auto_shrink([false, false]);
            if let Some(y) = scroll_override_y {
                scroll_area = scroll_area.vertical_scroll_offset(y);
            }

            scroll_area.show_viewport(ui, |ui, viewport| {
                    app.last_scroll_y = viewport.min.y;
                    let (_, full_rect) =
                        ui.allocate_space(egui::vec2(avail_w, app.justified_layout.total_height));

                    let rows = &app.justified_layout.rows;
                    if rows.is_empty() {
                        return;
                    }

                    let first_vis_row =
                        rows.partition_point(|r| r.y_start + r.height < viewport.min.y);
                    let mut last_vis_row = first_vis_row;
                    while last_vis_row < rows.len() && rows[last_vis_row].y_start <= viewport.max.y
                    {
                        last_vis_row += 1;
                    }

                    // Overscan 2 rows above & below so cards gliding between rows animate smoothly into view
                    let render_start = first_vis_row.saturating_sub(2);
                    let render_end = (last_vis_row + 2).min(rows.len());

                    // Instant zero-disk-I/O GPU materialization of visible embedded EXIF previews
                    // from RAM (~0.15 ms each) so fast scrolling NEVER shows blank/black tiles!
                    for row in &rows[render_start..render_end] {
                        for idx in row.start_idx..row.end_idx {
                            let photo = &mut app.photos[idx];
                            if photo.texture.is_none() && photo.preview_texture.is_none() {
                                if let Some((ref bytes, orient)) = photo.preview_jpeg {
                                    if let Some((pw, ph, rgba)) =
                                        crate::decoders::jpeg::decode_preview_jpeg_to_rgba(
                                            bytes, orient,
                                        )
                                    {
                                        let img = egui::ColorImage::from_rgba_unmultiplied(
                                            [pw, ph],
                                            &rgba,
                                        );
                                        let tex = ctx.load_texture(
                                            format!("prev:{}", photo.meta.path.to_string_lossy()),
                                            img,
                                            egui::TextureOptions::LINEAR,
                                        );
                                        let [tw, th] = tex.resolution();
                                        app.gpu_preview_bytes += tw * th * 4;
                                        photo.preview_texture = Some(tex);
                                    }
                                }
                            }
                        }
                    }

                    let mut vis_min = usize::MAX;
                    let mut vis_max = 0usize;
                    let mut hovered_anchor: Option<(usize, f32)> = None;
                    let mut center_anchor: Option<(usize, f32)> = None;
                    let mut best_center_dist = f32::MAX;
                    let viewport_center_y = viewport.center().y;
                    let pointer_pos = ctx.pointer_latest_pos();

                    for (row_idx, row) in rows[render_start..render_end].iter().enumerate() {
                        let actual_row_idx = render_start + row_idx;
                        let is_strictly_visible =
                            actual_row_idx >= first_vis_row && actual_row_idx < last_vis_row;
                        if is_strictly_visible {
                            vis_min = vis_min.min(row.start_idx);
                            vis_max = vis_max.max(row.end_idx);
                        }

                        let mut x = WALL_PADDING;
                        for (offset, &tile_w) in row.widths.iter().enumerate() {
                            let idx = row.start_idx + offset;
                            let photo = &app.photos[idx];
                            let is_selected = app.selected_photos.contains(&photo.meta.path);
                            let is_cut = app
                                .clipboard
                                .as_ref()
                                .map(|cb| cb.contains_cut(&photo.meta.path))
                                .unwrap_or(false);

                            // Target rectangle in scroll-content coordinates (scroll-independent!)
                            let target_layout_rect = egui::Rect::from_min_size(
                                egui::pos2(x, row.y_start),
                                egui::vec2(tile_w, row.height),
                            );
                            let gap_x = if rigid_mode { 8.0 } else { TILE_GAP };
                            x += tile_w + gap_x;

                            // Smooth card-glide interpolation from previous layout rect to new row/position
                            let draw_layout_rect =
                                if let Some(&prev_rect) = app.tile_anim_rects.get(&photo.meta.path)
                                {
                                    if rect_max_delta(prev_rect, target_layout_rect) > 0.5 {
                                        let next = lerp_rect(prev_rect, target_layout_rect, anim_t);
                                        any_animating = true;
                                        app.tile_anim_rects.insert(photo.meta.path.clone(), next);
                                        next
                                    } else {
                                        app.tile_anim_rects
                                            .insert(photo.meta.path.clone(), target_layout_rect);
                                        target_layout_rect
                                    }
                                } else {
                                    app.tile_anim_rects
                                        .insert(photo.meta.path.clone(), target_layout_rect);
                                    target_layout_rect
                                };

                            // Convert to screen-space rect for painting & hit-testing
                            let tile_rect =
                                draw_layout_rect.translate(full_rect.min.to_vec2());

                            // Skip painting if completely outside the clipped viewport
                            if !tile_rect.intersects(ui.clip_rect().expand(24.0)) {
                                continue;
                            }

                            let card_response = ui.interact(
                                tile_rect,
                                ui.scope_id().with(("tile", idx)),
                                egui::Sense::click(),
                            );

                            // Track hovered tile (or viewport-center fallback) for cursor-anchored zoom
                            let rel_center_y = (row.y_start + row.height * 0.5) - viewport.min.y;
                            if pointer_pos
                                .map(|p| tile_rect.expand(TILE_GAP * 0.5).contains(p))
                                .unwrap_or(false)
                            {
                                hovered_anchor = Some((idx, rel_center_y));
                            }
                            if is_strictly_visible {
                                let d = ((row.y_start + row.height * 0.5) - viewport_center_y).abs();
                                if d < best_center_dist {
                                    best_center_dist = d;
                                    center_anchor = Some((idx, rel_center_y));
                                }
                            }

                            let img_box_rect = if rigid_mode {
                                let card_bg = if dark_mode {
                                    egui::Color32::from_rgb(22, 25, 31)
                                } else {
                                    egui::Color32::from_rgb(248, 249, 251)
                                };
                                ui.painter().rect_filled(tile_rect, TILE_RADIUS, card_bg);
                                egui::Rect::from_min_max(
                                    tile_rect.min + egui::vec2(5.0, 5.0),
                                    egui::pos2(tile_rect.max.x - 5.0, tile_rect.max.y - 24.0),
                                )
                            } else {
                                tile_rect
                            };

                            // Paint HQ 768px texture if ready, else instant embedded EXIF preview
                            if let Some(texture) = photo.display_texture() {
                                let tint = if is_cut {
                                    egui::Color32::from_white_alpha(115)
                                } else {
                                    egui::Color32::WHITE
                                };
                                let paint_rect = if rigid_mode {
                                    let [tw, th] = texture.resolution();
                                    let ar = tw as f32 / th.max(1) as f32;
                                    let bw = img_box_rect.width().max(1.0);
                                    let bh = img_box_rect.height().max(1.0);
                                    let fit_size = if bw / bh > ar {
                                        egui::vec2(bh * ar, bh)
                                    } else {
                                        egui::vec2(bw, bw / ar.max(0.01))
                                    };
                                    egui::Rect::from_center_size(img_box_rect.center(), fit_size)
                                } else {
                                    img_box_rect
                                };
                                egui::Image::new(texture)
                                    .corner_radius(TILE_RADIUS)
                                    .tint(tint)
                                    .paint_at(ui, paint_rect);
                            } else {
                                let painter = ui.painter();
                                let placeholder_bg = if dark_mode {
                                    egui::Color32::from_rgb(26, 29, 36)
                                } else {
                                    egui::Color32::from_gray(225)
                                };
                                painter.rect_filled(img_box_rect, TILE_RADIUS, placeholder_bg);
                                painter.text(
                                    img_box_rect.center(),
                                    egui::Align2::CENTER_CENTER,
                                    "⏳",
                                    egui::FontId::proportional(14.0),
                                    egui::Color32::GRAY,
                                );
                            }

                            if rigid_mode {
                                let painter = ui.painter();
                                let filename = visual_text(
                                    &photo
                                        .meta
                                        .path
                                        .file_name()
                                        .unwrap_or_default()
                                        .to_string_lossy(),
                                );
                                let text_col = if dark_mode {
                                    egui::Color32::from_gray(205)
                                } else {
                                    egui::Color32::from_gray(40)
                                };
                                let label_rect = egui::Rect::from_min_max(
                                    egui::pos2(tile_rect.min.x + 6.0, tile_rect.max.y - 21.0),
                                    egui::pos2(tile_rect.max.x - 6.0, tile_rect.max.y - 3.0),
                                );
                                let clipped = painter.with_clip_rect(label_rect);
                                clipped.text(
                                    egui::pos2(label_rect.min.x, label_rect.center().y),
                                    egui::Align2::LEFT_CENTER,
                                    filename,
                                    egui::FontId::proportional(11.0),
                                    text_col,
                                );
                            }

                            let painter = ui.painter();

                            // Subtle format badge (always for RAW/JXL/HEIC/AVIF/Video; on hover for JPG/PNG)
                            let is_special_fmt =
                                !matches!(photo.meta.format.as_str(), "JPG" | "JPEG" | "PNG");
                            if (is_special_fmt || card_response.hovered())
                                && tile_rect.width() >= 48.0
                                && tile_rect.height() >= 36.0
                            {
                                let badge_color = match photo.meta.format.as_str() {
                                    "JXL" => {
                                        egui::Color32::from_rgba_unmultiplied(0, 145, 255, 215)
                                    }
                                    "PNG" => {
                                        egui::Color32::from_rgba_unmultiplied(145, 50, 245, 215)
                                    }
                                    "WEBP" => {
                                        egui::Color32::from_rgba_unmultiplied(0, 165, 115, 215)
                                    }
                                    "AVIF" => {
                                        egui::Color32::from_rgba_unmultiplied(0, 175, 180, 215)
                                    }
                                    "HEIC" | "HEIF" | "HIF" => {
                                        egui::Color32::from_rgba_unmultiplied(60, 125, 220, 215)
                                    }
                                    "CR3" | "CR2" | "NEF" | "NRW" | "ARW" | "DNG" | "RAF"
                                    | "ORF" | "RW2" | "PEF" | "SRW" => {
                                        egui::Color32::from_rgba_unmultiplied(205, 50, 40, 220)
                                    }
                                    "MP4" | "MKV" | "WEBM" | "AVI" | "MOV" => {
                                        egui::Color32::from_rgba_unmultiplied(185, 40, 110, 220)
                                    }
                                    _ => egui::Color32::from_rgba_unmultiplied(20, 22, 28, 195),
                                };
                                let galley = painter.layout_no_wrap(
                                    photo.meta.format.clone(),
                                    egui::FontId::proportional(9.5),
                                    egui::Color32::WHITE,
                                );
                                let pad = egui::vec2(4.0, 1.5);
                                let badge_size = galley.size() + pad * 2.0;
                                let badge_min = egui::pos2(
                                    img_box_rect.left() + 5.0,
                                    img_box_rect.bottom() - badge_size.y - 5.0,
                                );
                                let badge_rect = egui::Rect::from_min_size(badge_min, badge_size);
                                painter.rect_filled(badge_rect, 3.0, badge_color);
                                painter.galley(badge_min + pad, galley, egui::Color32::WHITE);
                            }

                            // Hover highlight or clean blue-outline-only Selection highlight
                            if is_selected {
                                painter.rect_stroke(
                                    tile_rect,
                                    TILE_RADIUS,
                                    egui::Stroke::new(
                                        3.0_f32,
                                        egui::Color32::from_rgb(75, 165, 255),
                                    ),
                                    egui::StrokeKind::Inside,
                                );
                            } else if card_response.hovered() {
                                painter.rect_stroke(
                                    tile_rect,
                                    TILE_RADIUS,
                                    egui::Stroke::new(
                                        1.5_f32,
                                        egui::Color32::from_white_alpha(190),
                                    ),
                                    egui::StrokeKind::Inside,
                                );
                            }

                            if card_response.clicked() {
                                let (ctrl, shift) = ui.input(|i| {
                                    (i.modifiers.ctrl || i.modifiers.command, i.modifiers.shift)
                                });
                                click_event = Some((idx, false, ctrl, shift));
                            } else if card_response.secondary_clicked() {
                                click_event = Some((idx, true, false, false));
                            }
                            if card_response.double_clicked() {
                                open_idx = Some(idx);
                            }

                            // File / Multi-File Right-Click Context Menu
                            let file_path = photo.meta.path.clone();
                            let paste_dir = cur_dir_for_paste.clone();
                            let menu_targets: Vec<PathBuf> =
                                if is_selected && current_selected_ordered.len() > 1 {
                                    current_selected_ordered.clone()
                                } else {
                                    vec![file_path.clone()]
                                };
                            let count = menu_targets.len();
                            let is_multi = count > 1;

                            card_response.context_menu(|ui| {
                                ui.set_min_width(230.0);
                                if is_multi {
                                    ui.label(
                                        egui::RichText::new(format!("{} items selected", count))
                                            .strong()
                                            .color(egui::Color32::from_rgb(130, 185, 255)),
                                    );
                                    ui.separator();
                                }

                                let cut_lbl = if is_multi {
                                    format!("✂ Cut {} items  (Ctrl+X)", count)
                                } else {
                                    "✂ Cut  (Ctrl+X)".to_string()
                                };
                                if ui.button(cut_lbl).clicked() {
                                    pending_action = Some(FolderAction::Cut(menu_targets.clone()));
                                    ui.close();
                                }

                                let copy_lbl = if is_multi {
                                    format!("📋 Copy {} items  (Ctrl+C)", count)
                                } else {
                                    "📋 Copy  (Ctrl+C)".to_string()
                                };
                                if ui.button(copy_lbl).clicked() {
                                    pending_action = Some(FolderAction::Copy(menu_targets.clone()));
                                    ui.close();
                                }

                                if ui
                                    .add_enabled(
                                        has_clipboard && paste_dir.is_some(),
                                        egui::Button::new("📥 Paste  (Ctrl+V)"),
                                    )
                                    .clicked()
                                {
                                    if let Some(dir) = paste_dir.clone() {
                                        pending_action = Some(FolderAction::PasteInto(dir));
                                    }
                                    ui.close();
                                }
                                ui.separator();

                                let copy_to_lbl = if is_multi {
                                    format!("📤 Copy {} items to Folder...  (C)", count)
                                } else {
                                    "📤 Copy to Folder...  (C)".to_string()
                                };
                                if ui.button(copy_to_lbl).clicked() {
                                    pending_action =
                                        Some(FolderAction::CopyToDialog(menu_targets.clone()));
                                    ui.close();
                                }

                                let move_to_lbl = if is_multi {
                                    format!("📦 Move {} items to Folder...  (M)", count)
                                } else {
                                    "📦 Move to Folder...  (M)".to_string()
                                };
                                if ui.button(move_to_lbl).clicked() {
                                    pending_action =
                                        Some(FolderAction::MoveToDialog(menu_targets.clone()));
                                    ui.close();
                                }
                                ui.separator();

                                if !is_multi && ui.button("✏ Rename...  (F2)").clicked() {
                                    pending_action =
                                        Some(FolderAction::RenameDialog(file_path.clone()));
                                    ui.close();
                                }

                                let shift_held = ui.input(|i| i.modifiers.shift);
                                let del_label = match (is_multi, shift_held) {
                                    (true, true) => {
                                        format!("⚠ Delete {} items Permanently  (Shift+Del)", count)
                                    }
                                    (true, false) => {
                                        format!("🗑 Delete {} items  (Del / Shift+Del)", count)
                                    }
                                    (false, true) => {
                                        "⚠ Delete Permanently  (Shift+Del)".to_string()
                                    }
                                    (false, false) => "🗑 Delete  (Del / Shift+Del)".to_string(),
                                };
                                if ui.button(del_label).clicked() {
                                    pending_action = Some(FolderAction::DeleteDialog {
                                        paths: menu_targets.clone(),
                                        permanent: shift_held,
                                    });
                                    ui.close();
                                }

                                ui.separator();
                                if !is_multi && ui.button("🗂 Show in File Manager").clicked() {
                                    pending_action =
                                        Some(FolderAction::OpenInFileManager(file_path.clone()));
                                    ui.close();
                                }
                                let prop_lbl = if is_multi {
                                    "ℹ Selection Properties"
                                } else {
                                    "ℹ File Properties"
                                };
                                if ui.button(prop_lbl).clicked() {
                                    pending_action =
                                        Some(FolderAction::Properties(menu_targets.clone()));
                                    ui.close();
                                }
                            });

                            card_response.on_hover_ui(|ui| {
                                let filename = visual_text(
                                    &photo
                                        .meta
                                        .path
                                        .file_name()
                                        .unwrap_or_default()
                                        .to_string_lossy(),
                                );
                                ui.label(egui::RichText::new(filename).strong().size(14.0));
                                if let Some(sub) = &photo.meta.relative_subfolder {
                                    ui.label(
                                        egui::RichText::new(format!(
                                            "Subfolder: {}",
                                            visual_text(sub)
                                        ))
                                        .size(11.5)
                                        .color(egui::Color32::from_rgb(130, 185, 255)),
                                    );
                                }
                                ui.separator();
                                ui.label(format!(
                                    "Size: {:.2} MB",
                                    photo.meta.size as f32 / 1_048_576.0
                                ));
                                ui.label(format!("Modified: {}", photo.meta.modified_str));
                                if let Some((w, h)) = photo.dimensions {
                                    ui.label(format!("Dimensions: {} x {} px", w, h));
                                    if let Some(mp) = photo.resolution_mp {
                                        ui.label(format!("Resolution: {:.2} MP", mp));
                                    }
                                    if photo.exif_make.is_some()
                                        || photo.exif_model.is_some()
                                        || photo.exif_iso.is_some()
                                    {
                                        ui.separator();
                                        if let Some(make) = &photo.exif_make {
                                            ui.label(format!("Camera: {}", make.trim_matches('"')));
                                        }
                                        if let Some(model) = &photo.exif_model {
                                            ui.label(format!("Model: {}", model.trim_matches('"')));
                                        }
                                        if let Some(iso) = &photo.exif_iso {
                                            ui.label(format!("ISO: {}", iso));
                                        }
                                    }
                                }
                            });
                        }
                    }

                    if vis_min < vis_max {
                        visible_range = Some((vis_min, vis_max));
                    }
                    if let Some(anchor) = hovered_anchor.or(center_anchor) {
                        app.last_zoom_anchor = Some(anchor);
                    }

                    // Keep animation cache bounded in huge 10,000+ photo folders
                    if app.tile_anim_rects.len() > 600 && !any_animating {
                        let min_y = viewport.min.y - 1200.0;
                        let max_y = viewport.max.y + 1200.0;
                        app.tile_anim_rects
                            .retain(|_, r| r.max.y >= min_y && r.min.y <= max_y);
                    }
                });

            if any_animating {
                ctx.request_repaint();
            }

            // Apply multi-select click semantics
            if let Some((idx, is_right, ctrl, shift)) = click_event {
                if let Some(photo) = app.photos.get(idx) {
                    let path = photo.meta.path.clone();
                    app.active_focus = SelectionFocus::File;
                    if is_right {
                        if !app.selected_photos.contains(&path) {
                            app.selected_photos.clear();
                            app.selected_photos.insert(path);
                            app.selection_anchor = Some(idx);
                        }
                    } else if shift {
                        let anchor = app
                            .selection_anchor
                            .unwrap_or(idx)
                            .min(app.photos.len().saturating_sub(1));
                        let (lo, hi) = if anchor <= idx {
                            (anchor, idx)
                        } else {
                            (idx, anchor)
                        };
                        if !ctrl {
                            app.selected_photos.clear();
                        }
                        for i in lo..=hi {
                            app.selected_photos.insert(app.photos[i].meta.path.clone());
                        }
                    } else if ctrl {
                        if !app.selected_photos.remove(&path) {
                            app.selected_photos.insert(path);
                        }
                        app.selection_anchor = Some(idx);
                    } else {
                        app.selected_photos.clear();
                        app.selected_photos.insert(path);
                        app.selection_anchor = Some(idx);
                    }
                }
            }

            // Viewport-prioritized thumbnail loading (also re-decodes VRAM-evicted tiles on scroll)
            if visible_range != app.last_visible_range {
                if let (Some((vis_start, vis_end)), Some(loader)) =
                    (visible_range, &app.thumbnail_loader)
                {
                    let pad = 24usize;
                    let mut priority_paths = Vec::with_capacity((vis_end - vis_start) + pad * 2);

                    for idx in vis_start..vis_end {
                        if app.photos[idx].texture.is_none() {
                            priority_paths.push(app.photos[idx].meta.path.clone());
                        }
                    }
                    let below_end = (vis_end + pad).min(total_photos);
                    for idx in vis_end..below_end {
                        if app.photos[idx].texture.is_none() {
                            priority_paths.push(app.photos[idx].meta.path.clone());
                        }
                    }
                    let above_start = vis_start.saturating_sub(pad);
                    for idx in above_start..vis_start {
                        if app.photos[idx].texture.is_none() {
                            priority_paths.push(app.photos[idx].meta.path.clone());
                        }
                    }

                    if !priority_paths.is_empty() {
                        loader.set_visible_priority(priority_paths);
                    }
                    app.last_visible_range = visible_range;
                    app.enforce_thumb_vram_budget(visible_range);
                }
            }

            if let Some(idx) = open_idx {
                // Pause ALL thumbnail work (Tier-1 + Tier-2) BEFORE starting fullscreen decode
                let is_hdd = if let Some(loader) = &app.thumbnail_loader {
                    loader.pause();
                    loader.is_hdd
                } else {
                    false
                };
                let paths: Vec<PathBuf> = app.photos.iter().map(|p| p.meta.path.clone()).collect();
                app.zoom_engine.reset();
                app.viewer_decode_debounce = None;
                app.last_presented_image_id = None;
                app.viewer_cache = Some(ViewerCache::new(
                    paths,
                    idx,
                    ctx.clone(),
                    Arc::clone(&app.decoders),
                    app.cache_read_ahead,
                    is_hdd,
                ));
                ctx.send_viewport_cmd(egui::ViewportCommand::Fullscreen(true));

                next_state = Some(AppState::Viewer {
                    displayed: idx,
                    target: idx,
                    is_loading_first_view: true,
                });
            }
        });

    if let Some(action) = pending_action {
        app.handle_folder_action(action, ctx.clone());
    }

    render_folder_modals(app, &ctx);

    next_state
}

fn render_folder_modals(app: &mut PhotoViewerApp, ctx: &egui::Context) {
    let mut modal = match app.active_modal.take() {
        Some(m) => m,
        None => return,
    };

    let mut keep_open = true;

    match &mut modal {
        FolderModal::NewFolder {
            parent,
            name_input,
            error,
            focus_requested,
        } => {
            egui::Window::new("New Folder")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(340.0);
                    ui.label(format!(
                        "Parent: {}",
                        visual_text(&parent.to_string_lossy())
                    ));
                    ui.add_space(6.0);
                    let resp = ui.add(
                        egui::TextEdit::singleline(name_input)
                            .hint_text("Enter new folder name...")
                            .desired_width(320.0),
                    );
                    if *focus_requested {
                        resp.request_focus();
                        *focus_requested = false;
                    }
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                    if let Some(err) = error {
                        ui.label(egui::RichText::new(err.as_str()).color(egui::Color32::RED));
                    }
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Create").clicked() || enter {
                            match validate_entry_name(name_input) {
                                Ok(valid) => {
                                    let new_path = parent.join(valid);
                                    match fs::create_dir(&new_path) {
                                        Ok(()) => {
                                            app.directory_tree.refresh(ctx);
                                            app.directory_tree.expand_to_path(ctx, &new_path);
                                            app.set_toast(
                                                format!("Created '{}'", name_input.trim()),
                                                false,
                                            );
                                            keep_open = false;
                                        }
                                        Err(e) => *error = Some(format!("Failed: {}", e)),
                                    }
                                }
                                Err(msg) => *error = Some(msg.to_string()),
                            }
                        }
                        if ui.button("Cancel").clicked() || esc {
                            keep_open = false;
                        }
                    });
                });
        }

        FolderModal::Rename {
            target,
            is_dir,
            name_input,
            error,
            focus_requested,
        } => {
            let title = if *is_dir {
                "Rename Folder"
            } else {
                "Rename File"
            };
            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(340.0);
                    let resp = ui.add(egui::TextEdit::singleline(name_input).desired_width(320.0));
                    if *focus_requested {
                        resp.request_focus();
                        *focus_requested = false;
                    }
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));

                    if let Some(err) = error {
                        ui.label(egui::RichText::new(err.as_str()).color(egui::Color32::RED));
                    }
                    ui.add_space(8.0);
                    ui.horizontal(|ui| {
                        if ui.button("Rename").clicked() || enter {
                            match validate_entry_name(name_input) {
                                Ok(valid) => {
                                    if let Some(parent) = target.parent() {
                                        let new_path = parent.join(valid);
                                        if new_path == *target {
                                            keep_open = false;
                                        } else {
                                            match fs::rename(&target, &new_path) {
                                                Ok(()) => {
                                                    if *is_dir {
                                                        app.config.rename_path_references(
                                                            target, &new_path,
                                                        );
                                                        app.directory_tree.refresh(ctx);
                                                        if app.current_directory.as_ref()
                                                            == Some(target)
                                                        {
                                                            app.navigate_to_folder(
                                                                new_path,
                                                                app.include_subfolders,
                                                                ctx.clone(),
                                                            );
                                                        } else {
                                                            app.directory_tree
                                                                .expand_to_path(ctx, &new_path);
                                                        }
                                                    } else if let Some(&idx) =
                                                        app.photo_index.get(target)
                                                    {
                                                        app.photos[idx].meta.path =
                                                            new_path.clone();
                                                        if app.selected_photos.remove(target) {
                                                            app.selected_photos
                                                                .insert(new_path.clone());
                                                        }
                                                        if let Some(r) =
                                                            app.tile_anim_rects.remove(target)
                                                        {
                                                            app.tile_anim_rects
                                                                .insert(new_path, r);
                                                        }
                                                        app.sort_photos(false);
                                                    }
                                                    app.set_toast(
                                                        format!(
                                                            "Renamed to '{}'",
                                                            name_input.trim()
                                                        ),
                                                        false,
                                                    );
                                                    keep_open = false;
                                                }
                                                Err(e) => *error = Some(format!("Failed: {}", e)),
                                            }
                                        }
                                    }
                                }
                                Err(msg) => *error = Some(msg.to_string()),
                            }
                        }
                        if ui.button("Cancel").clicked() || esc {
                            keep_open = false;
                        }
                    });
                });
        }

        FolderModal::DeleteConfirm { paths, permanent } => {
            let single = paths.len() == 1;
            let is_dir = single && paths[0].is_dir();
            let noun = if single {
                if is_dir {
                    "Folder".to_string()
                } else {
                    "File".to_string()
                }
            } else {
                format!("{} Items", paths.len())
            };
            let title = if *permanent {
                format!("⚠ Permanently Delete {}", noun)
            } else {
                format!("Move {} to Recycle Bin", noun)
            };
            egui::Window::new(title)
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(380.0);
                    if single {
                        let target = &paths[0];
                        let name = target
                            .file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .to_string();
                        if *permanent {
                            ui.label(
                                egui::RichText::new(format!(
                                    "PERMANENTLY delete '{}'{}?",
                                    visual_text(&name),
                                    if is_dir {
                                        " and all of its contents"
                                    } else {
                                        ""
                                    }
                                ))
                                .strong()
                                .color(egui::Color32::from_rgb(240, 80, 70)),
                            );
                            ui.label("This cannot be undone (bypasses Recycle Bin).");
                        } else {
                            ui.label(format!(
                                "Move '{}' to the Recycle Bin?",
                                visual_text(&name)
                            ));
                        }
                        ui.label(
                            egui::RichText::new(visual_text(&target.to_string_lossy()))
                                .size(11.0)
                                .color(egui::Color32::GRAY),
                        );
                    } else {
                        if *permanent {
                            ui.label(
                                egui::RichText::new(format!(
                                    "PERMANENTLY delete {} selected items?",
                                    paths.len()
                                ))
                                .strong()
                                .color(egui::Color32::from_rgb(240, 80, 70)),
                            );
                            ui.label("This cannot be undone (bypasses Recycle Bin).");
                        } else {
                            ui.label(format!(
                                "Move {} selected items to the Recycle Bin?",
                                paths.len()
                            ));
                        }
                        ui.add_space(4.0);
                        for p in paths.iter().take(5) {
                            let n = p.file_name().unwrap_or_default().to_string_lossy();
                            ui.label(
                                egui::RichText::new(format!("• {}", visual_text(&n)))
                                    .size(11.5)
                                    .color(egui::Color32::GRAY),
                            );
                        }
                        if paths.len() > 5 {
                            ui.label(
                                egui::RichText::new(format!("...and {} more", paths.len() - 5))
                                    .italics()
                                    .size(11.5)
                                    .color(egui::Color32::GRAY),
                            );
                        }
                    }

                    ui.add_space(10.0);
                    let enter = ui.input(|i| i.key_pressed(egui::Key::Enter));
                    let esc = ui.input(|i| i.key_pressed(egui::Key::Escape));
                    ui.horizontal(|ui| {
                        let btn_text = if *permanent {
                            "Delete Permanently"
                        } else {
                            "Move to Recycle Bin"
                        };
                        if ui.button(btn_text).clicked() || enter {
                            app.active_file_op = Some(ActiveFileOp::start(
                                FileOpKind::DeleteEntries {
                                    paths: paths.clone(),
                                    permanent: *permanent,
                                },
                                ctx.clone(),
                            ));
                            keep_open = false;
                        }
                        if ui.button("Cancel").clicked() || esc {
                            keep_open = false;
                        }
                    });
                });
        }

        FolderModal::CopyMovePicker {
            srcs,
            is_move,
            tree,
            dest_input,
            new_subfolder_input,
            error,
        } => {
            let verb = if *is_move { "Move" } else { "Copy" };
            let title = if srcs.len() == 1 {
                format!(
                    "{} '{}' to Folder",
                    verb,
                    visual_text(&srcs[0].file_name().unwrap_or_default().to_string_lossy())
                )
            } else {
                format!("{} {} Items to Folder", verb, srcs.len())
            };

            let mut hotkey_idx: Option<usize> = None;
            if !ctx.egui_wants_keyboard_input() {
                ctx.input(|i| {
                    let keys = [
                        (egui::Key::Num1, 0),
                        (egui::Key::Num2, 1),
                        (egui::Key::Num3, 2),
                        (egui::Key::Num4, 3),
                        (egui::Key::Num5, 4),
                        (egui::Key::Num6, 5),
                        (egui::Key::Num7, 6),
                        (egui::Key::Num8, 7),
                        (egui::Key::Num9, 8),
                        (egui::Key::Num0, 9),
                    ];
                    for (k, idx) in keys {
                        if i.key_pressed(k) {
                            hotkey_idx = Some(idx);
                            break;
                        }
                    }
                });
            }

            if let Some(idx) = hotkey_idx {
                if let Some(dest) = app.config.recent_destinations.get(idx) {
                    *dest_input = dest.to_string_lossy().to_string();
                    tree.expand_to_path(ctx, dest);
                    *error = None;
                }
            }

            let mut confirm_now = false;
            let esc = ui_key_escape(ctx);

            egui::Window::new(title)
                .collapsible(false)
                .resizable(true)
                .default_size([560.0, 520.0])
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.label(
                        egui::RichText::new(
                            "Recent Destinations (press 1–9, 0 to select, Enter to confirm):",
                        )
                        .strong(),
                    );
                    if app.config.recent_destinations.is_empty() {
                        ui.label(
                            egui::RichText::new("No recent destinations yet.")
                                .italics()
                                .color(egui::Color32::GRAY),
                        );
                    } else {
                        egui::Frame::group(ui.style())
                            .inner_margin(egui::Margin::same(6))
                            .show(ui, |ui| {
                                let recents = app.config.recent_destinations.clone();
                                for (idx, dest) in recents.iter().enumerate() {
                                    let key_label = if idx == 9 {
                                        "0".to_string()
                                    } else {
                                        format!("{}", idx + 1)
                                    };
                                    let is_sel =
                                        dest_input.as_str() == dest.to_string_lossy().as_ref();
                                    let label = format!(
                                        "[{}]  {}",
                                        key_label,
                                        visual_text(&dest.to_string_lossy())
                                    );
                                    let resp = ui.selectable_label(is_sel, label);
                                    if resp.clicked() {
                                        *dest_input = dest.to_string_lossy().to_string();
                                        tree.expand_to_path(ctx, dest);
                                        *error = None;
                                    }
                                    if resp.double_clicked() {
                                        *dest_input = dest.to_string_lossy().to_string();
                                        confirm_now = true;
                                    }
                                }
                            });
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        ui.label("Destination:");
                        let resp =
                            ui.add(egui::TextEdit::singleline(dest_input).desired_width(420.0));
                        if resp.lost_focus() && ui.input(|i| i.key_pressed(egui::Key::Enter)) {
                            confirm_now = true;
                        }
                    });

                    ui.horizontal(|ui| {
                        ui.label("New subfolder:");
                        ui.add(
                            egui::TextEdit::singleline(new_subfolder_input)
                                .hint_text("Optional subfolder inside destination...")
                                .desired_width(280.0),
                        );
                        if ui.button("Create").clicked() {
                            match validate_entry_name(new_subfolder_input) {
                                Ok(valid) => {
                                    let new_dir = PathBuf::from(dest_input.trim()).join(valid);
                                    match fs::create_dir_all(&new_dir) {
                                        Ok(()) => {
                                            *dest_input = new_dir.to_string_lossy().to_string();
                                            tree.refresh(ctx);
                                            tree.expand_to_path(ctx, &new_dir);
                                            new_subfolder_input.clear();
                                            *error = None;
                                        }
                                        Err(e) => *error = Some(format!("Create failed: {}", e)),
                                    }
                                }
                                Err(msg) => *error = Some(msg.to_string()),
                            }
                        }
                    });

                    ui.add_space(4.0);
                    ui.separator();

                    egui::Frame::group(ui.style())
                        .inner_margin(egui::Margin::same(4))
                        .show(ui, |ui| {
                            ui.set_min_height(190.0);
                            ui.set_max_height(240.0);
                            if let Some(picked) = tree.ui_picker(ui) {
                                *dest_input = picked.to_string_lossy().to_string();
                                *error = None;
                            }
                        });

                    if let Some(err) = error {
                        ui.label(egui::RichText::new(err.as_str()).color(egui::Color32::RED));
                    }

                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        if ui.button(format!("{} Here (Enter)", verb)).clicked()
                            || (!ctx.egui_wants_keyboard_input()
                                && ctx.input(|i| i.key_pressed(egui::Key::Enter)))
                        {
                            confirm_now = true;
                        }
                        if ui.button("Cancel").clicked() || esc {
                            keep_open = false;
                        }
                    });
                });

            if confirm_now {
                let dst_parent = PathBuf::from(dest_input.trim());
                if !dst_parent.is_dir() {
                    *error = Some("Destination folder does not exist.".to_string());
                } else {
                    app.config.record_destination(dst_parent.clone());
                    let op = if *is_move {
                        FileOpKind::MoveEntries {
                            srcs: srcs.clone(),
                            dst_parent,
                        }
                    } else {
                        FileOpKind::CopyEntries {
                            srcs: srcs.clone(),
                            dst_parent,
                        }
                    };
                    app.active_file_op = Some(ActiveFileOp::start(op, ctx.clone()));
                    keep_open = false;
                }
            }
        }

        FolderModal::Properties(task) => {
            let esc = ui_key_escape(ctx);
            egui::Window::new("Folder Properties")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(380.0);
                    let name = task
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| task.path.to_string_lossy().to_string());
                    ui.label(egui::RichText::new(visual_text(&name)).strong().size(16.0));
                    ui.label(
                        egui::RichText::new(visual_text(&task.path.to_string_lossy()))
                            .size(11.5)
                            .color(egui::Color32::GRAY),
                    );
                    ui.separator();

                    let stats = task.stats.lock().unwrap().clone();
                    ui.label(format!("Total Size: {}", format_bytes(stats.total_bytes)));
                    ui.label(format!("Supported Media Files: {}", stats.media_files));
                    ui.label(format!("Total Files: {}", stats.total_files));
                    ui.label(format!("Subfolders: {}", stats.total_subfolders));
                    if !stats.done {
                        ui.horizontal(|ui| {
                            ui.spinner();
                            ui.label("Calculating...");
                        });
                    }

                    ui.separator();
                    ui.label(format!("Created: {}", task.created_str));
                    ui.label(format!("Modified: {}", task.modified_str));

                    ui.add_space(8.0);
                    if ui.button("Close").clicked() || esc {
                        keep_open = false;
                    }
                });
        }

        FolderModal::FileProperties(info) => {
            let esc = ui_key_escape(ctx);
            egui::Window::new("File Properties")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(380.0);
                    let name = info
                        .path
                        .file_name()
                        .map(|n| n.to_string_lossy().to_string())
                        .unwrap_or_else(|| info.path.to_string_lossy().to_string());
                    ui.label(egui::RichText::new(visual_text(&name)).strong().size(16.0));
                    ui.label(
                        egui::RichText::new(visual_text(&info.path.to_string_lossy()))
                            .size(11.5)
                            .color(egui::Color32::GRAY),
                    );
                    if let Some(sub) = &info.relative_subfolder {
                        ui.label(
                            egui::RichText::new(format!("Subfolder: {}", visual_text(sub)))
                                .size(11.5)
                                .color(egui::Color32::from_rgb(130, 185, 255)),
                        );
                    }
                    ui.separator();
                    ui.label(format!("Format: {}", info.format));
                    ui.label(format!("Size: {}", format_bytes(info.size)));
                    if let Some((w, h)) = info.dimensions {
                        let mp_str = info
                            .resolution_mp
                            .map(|mp| format!(" ({:.2} MP)", mp))
                            .unwrap_or_default();
                        ui.label(format!("Dimensions: {} x {} px{}", w, h, mp_str));
                    }
                    ui.separator();
                    ui.label(format!("Created: {}", info.created_str));
                    ui.label(format!("Modified: {}", info.modified_str));

                    if info.exif_make.is_some()
                        || info.exif_model.is_some()
                        || info.exif_iso.is_some()
                    {
                        ui.separator();
                        if let Some(make) = &info.exif_make {
                            ui.label(format!("Camera: {}", make.trim_matches('"')));
                        }
                        if let Some(model) = &info.exif_model {
                            ui.label(format!("Model: {}", model.trim_matches('"')));
                        }
                        if let Some(iso) = &info.exif_iso {
                            ui.label(format!("ISO: {}", iso));
                        }
                    }

                    ui.add_space(8.0);
                    if ui.button("Close").clicked() || esc {
                        keep_open = false;
                    }
                });
        }

        FolderModal::MultiProperties(info) => {
            let esc = ui_key_escape(ctx);
            egui::Window::new("Selection Properties")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(360.0);
                    ui.label(
                        egui::RichText::new(format!("{} Items Selected", info.count))
                            .strong()
                            .size(16.0),
                    );
                    ui.separator();
                    ui.label(format!("Total Size: {}", format_bytes(info.total_bytes)));
                    if !info.format_counts.is_empty() {
                        ui.add_space(4.0);
                        ui.label(egui::RichText::new("By Format:").strong());
                        for (fmt, cnt) in &info.format_counts {
                            ui.label(format!("  • {}: {}", fmt, cnt));
                        }
                    }
                    ui.add_space(8.0);
                    if ui.button("Close").clicked() || esc {
                        keep_open = false;
                    }
                });
        }

        FolderModal::FirstRunSetup {
            assoc_files,
            explorer_menu,
        } => {
            let esc = ui_key_escape(ctx);
            egui::Window::new("Welcome to Flint")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(430.0);
                    ui.label(
                        egui::RichText::new("Portable Windows Integration (No Admin Required)")
                            .strong()
                            .size(15.0),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        "Flint can integrate with Windows Explorer for your user account only. You can change or remove this anytime in Settings (⚙).",
                    );
                    ui.add_space(8.0);
                    ui.checkbox(
                        assoc_files,
                        "Register Flint for supported image formats (JPG, JXL, PNG, WebP, HEIC, AVIF, RAW)",
                    );
                    ui.checkbox(
                        explorer_menu,
                        "Add 'Open in Flint' to Windows Explorer folder right-click menu",
                    );
                    ui.add_space(12.0);
                    ui.horizontal(|ui| {
                        if ui.button("Apply Selected").clicked() {
                            let mut errs = Vec::new();
                            if *assoc_files {
                                match crate::win_integration::register_file_associations() {
                                    Ok(()) => app.config.associate_files = true,
                                    Err(e) => errs.push(e),
                                }
                            }
                            if *explorer_menu {
                                match crate::win_integration::register_folder_context_menu() {
                                    Ok(()) => app.config.explorer_context_menu = true,
                                    Err(e) => errs.push(e),
                                }
                            }
                            app.config.first_run_done = true;
                            app.config.save();
                            if errs.is_empty() {
                                app.set_toast(
                                    "Windows integration applied! (Use Settings -> Default Apps to override Photos)".to_string(),
                                    false,
                                );
                            } else {
                                app.set_toast(errs.join(" | "), true);
                            }
                            keep_open = false;
                        }
                        if ui.button("Not Now").clicked() || esc {
                            app.config.first_run_done = true;
                            app.config.save();
                            keep_open = false;
                        }
                    });
                });
        }

        FolderModal::Settings => {
            let esc = ui_key_escape(ctx);
            egui::Window::new("Flint Settings")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(440.0);
                    ui.label(
                        egui::RichText::new(format!("Flint v{}", crate::updater::CURRENT_VERSION))
                            .strong()
                            .size(15.0),
                    );
                    ui.label(
                        egui::RichText::new(format!(
                            "Config: {}",
                            crate::config::AppConfig::config_path().to_string_lossy()
                        ))
                        .size(11.0)
                        .color(egui::Color32::GRAY),
                    );
                    ui.separator();

                    ui.label(egui::RichText::new("Windows Explorer Integration (HKCU)").strong());
                    let mut assoc = app.config.associate_files;
                    if ui
                        .checkbox(&mut assoc, "Register supported image file types")
                        .changed()
                    {
                        let res = if assoc {
                            crate::win_integration::register_file_associations()
                        } else {
                            crate::win_integration::unregister_file_associations()
                        };
                        match res {
                            Ok(()) => {
                                app.config.associate_files = assoc;
                                app.config.save();
                                app.set_toast(
                                    if assoc {
                                        "Registered Flint file associations.".to_string()
                                    } else {
                                        "Removed Flint file associations.".to_string()
                                    },
                                    false,
                                );
                            }
                            Err(e) => app.set_toast(e, true),
                        }
                    }

                    let mut ctx_menu = app.config.explorer_context_menu;
                    if ui
                        .checkbox(
                            &mut ctx_menu,
                            "Add 'Open in Flint' to Explorer folder right-click menu",
                        )
                        .changed()
                    {
                        let res = if ctx_menu {
                            crate::win_integration::register_folder_context_menu()
                        } else {
                            crate::win_integration::unregister_folder_context_menu()
                        };
                        match res {
                            Ok(()) => {
                                app.config.explorer_context_menu = ctx_menu;
                                app.config.save();
                                app.set_toast(
                                    if ctx_menu {
                                        "Added 'Open in Flint' to Explorer menu.".to_string()
                                    } else {
                                        "Removed 'Open in Flint' from Explorer menu.".to_string()
                                    },
                                    false,
                                );
                            }
                            Err(e) => app.set_toast(e, true),
                        }
                    }

                    if ui.button("Open Windows Default Apps...").clicked() {
                        crate::win_integration::open_windows_default_apps();
                    }

                    ui.separator();
                    ui.label(egui::RichText::new("GitHub Auto-Update").strong());
                    if ui
                        .checkbox(
                            &mut app.config.auto_check_updates,
                            "Automatically check for updates on startup",
                        )
                        .changed()
                    {
                        app.config.save();
                    }
                    ui.horizontal(|ui| {
                        let checking = app.active_update_check.is_some();
                        if ui
                            .add_enabled(!checking, egui::Button::new("Check for Updates Now"))
                            .clicked()
                        {
                            app.active_update_check =
                                Some(crate::updater::start_update_check(false, ctx.clone()));
                        }
                        if checking {
                            ui.spinner();
                            ui.label("Checking...");
                        }
                    });

                    ui.add_space(10.0);
                    if ui.button("Close").clicked() || esc {
                        keep_open = false;
                    }
                });
        }

        FolderModal::UpdateAvailable(info) => {
            let esc = ui_key_escape(ctx);
            egui::Window::new(format!("Update Available: {}", info.version))
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
                .show(ctx, |ui| {
                    ui.set_min_width(420.0);
                    ui.label(
                        egui::RichText::new(format!(
                            "Flint {} is available (current: v{}).",
                            info.version,
                            crate::updater::CURRENT_VERSION
                        ))
                        .strong(),
                    );
                    if !info.notes.trim().is_empty() {
                        ui.add_space(6.0);
                        egui::ScrollArea::vertical()
                            .max_height(140.0)
                            .show(ui, |ui| {
                                ui.label(info.notes.trim());
                            });
                    }
                    ui.add_space(8.0);

                    if let Some(dl) = &app.active_update_download {
                        let st = dl.state.lock().unwrap().clone();
                        match st {
                            crate::updater::UpdateDownloadState::Downloading { downloaded, total } => {
                                let frac = total
                                    .filter(|&t| t > 0)
                                    .map(|t| downloaded as f32 / t as f32)
                                    .unwrap_or(0.0);
                                ui.add(
                                    egui::ProgressBar::new(frac)
                                        .show_percentage()
                                        .text(format!(
                                            "Downloading {:.1} MB...",
                                            downloaded as f64 / 1_048_576.0
                                        )),
                                );
                            }
                            crate::updater::UpdateDownloadState::Verifying => {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label("Verifying SHA-256 checksum...");
                                });
                            }
                            crate::updater::UpdateDownloadState::Installing => {
                                ui.horizontal(|ui| {
                                    ui.spinner();
                                    ui.label("Installing and restarting Flint...");
                                });
                            }
                            crate::updater::UpdateDownloadState::Error(err) => {
                                ui.label(
                                    egui::RichText::new(err)
                                        .color(egui::Color32::from_rgb(240, 80, 70)),
                                );
                                if ui.button("Close").clicked() {
                                    app.active_update_download = None;
                                    keep_open = false;
                                }
                            }
                        }
                    } else {
                        ui.horizontal(|ui| {
                            if ui.button("Download & Restart").clicked() {
                                app.active_update_download =
                                    Some(crate::updater::start_update_download(
                                        info.clone(),
                                        app.current_directory.clone(),
                                        ctx.clone(),
                                    ));
                            }
                            if ui.button("Later").clicked() || esc {
                                keep_open = false;
                            }
                        });
                    }
                });
        }
    }

    if keep_open {
        app.active_modal = Some(modal);
    }
}

fn ui_key_escape(ctx: &egui::Context) -> bool {
    ctx.input(|i| i.key_pressed(egui::Key::Escape))
}

fn format_bytes(bytes: u64) -> String {
    const KB: f64 = 1024.0;
    const MB: f64 = KB * 1024.0;
    const GB: f64 = MB * 1024.0;
    let b = bytes as f64;
    if b >= GB {
        format!("{:.2} GB ({} bytes)", b / GB, bytes)
    } else if b >= MB {
        format!("{:.2} MB ({} bytes)", b / MB, bytes)
    } else if b >= KB {
        format!("{:.1} KB ({} bytes)", b / KB, bytes)
    } else {
        format!("{} bytes", bytes)
    }
}
