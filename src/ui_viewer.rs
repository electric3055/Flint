use std::sync::Arc;
use std::time::{Duration, Instant};

use eframe::egui;
use eframe::egui_wgpu;

use crate::bidi::visual_text;
use crate::gpu_pipeline::GpuViewerCallback;
use crate::PhotoViewerApp;

pub fn render_viewer(
    app: &mut PhotoViewerApp,
    ui: &mut egui::Ui,
    displayed: &mut usize,
    target: &mut usize,
    is_loading_first_view: &mut bool,
) -> bool {
    let ctx = ui.ctx().clone();
    let mut go_back = false;
    let mut trigger_f5 = false;
    let mut active_stats = None;
    let mut active_zoom_scale: f32 = 1.0;

    // Hotkeys: Esc (zoom out first if zoomed, else back), Enter (back), F5 (refresh strip & files),
    // I (info), [ / ] (CAS sharpness)
    ctx.input(|i| {
        if i.key_pressed(egui::Key::Enter) {
            go_back = true;
        } else if i.key_pressed(egui::Key::Escape) {
            if app.zoom_engine.is_zoomed {
                app.zoom_engine.reset();
            } else {
                go_back = true;
            }
        }
        if i.key_pressed(egui::Key::F5) {
            trigger_f5 = true;
        }
        if i.key_pressed(egui::Key::I) {
            app.show_info_overlay = !app.show_info_overlay;
        }
        if i.key_pressed(egui::Key::OpenBracket) {
            app.cas_sharpness = (app.cas_sharpness - 0.05).clamp(0.0, 1.0);
        }
        if i.key_pressed(egui::Key::CloseBracket) {
            app.cas_sharpness = (app.cas_sharpness + 0.05).clamp(0.0, 1.0);
        }
    });

    if trigger_f5 {
        app.refresh_in_viewer(ctx.clone(), displayed, target);
    }

    let mut new_target = *target;
    let max_idx = app.photos.len().saturating_sub(1);

    let pointer_in_strip = app.show_thumbnail_strip
        && ctx
            .pointer_latest_pos()
            .map(|p| p.y <= app.thumb_size + 28.0)
            .unwrap_or(false);
    let pointer_over_overlay = pointer_in_strip
        || ctx
            .pointer_latest_pos()
            .and_then(|pos| ctx.layer_id_at(pos))
            .map(|id| id.order != egui::Order::Background)
            .unwrap_or(false);

    // Always allow instant skipping (even while a huge 75 MP photo is still decoding)
    if !app.zoom_engine.is_zoomed {
        if ctx.input(|i| i.key_pressed(egui::Key::Space) || i.key_pressed(egui::Key::ArrowRight)) {
            new_target = new_target.saturating_add(1).min(max_idx);
        }
        if ctx.input(|i| i.key_pressed(egui::Key::Backspace) || i.key_pressed(egui::Key::ArrowLeft))
        {
            new_target = new_target.saturating_sub(1);
        }

        let ctrl_held = ctx.input(|i| i.modifiers.ctrl || i.modifiers.command);
        if !pointer_over_overlay && !ctrl_held {
            let wheel_y: f32 = ctx.input(|i| {
                i.events
                    .iter()
                    .filter_map(|e| match e {
                        egui::Event::MouseWheel { delta, .. } => Some(delta.y),
                        _ => None,
                    })
                    .sum()
            });
            if wheel_y > 0.0 {
                new_target = new_target.saturating_sub(1);
            } else if wheel_y < 0.0 {
                new_target = new_target.saturating_add(1).min(max_idx);
            }
        }
    }

    if new_target != *target {
        *target = new_target;
        app.zoom_engine.reset();
        if let Some(loader) = &app.thumbnail_loader {
            loader.pause();
        }
        if let Some(cache) = &app.viewer_cache {
            if cache.has_image(*target) || !cache.is_hdd {
                // Already in RAM or on SSD -> start/display immediately (0 ms delay)
                app.viewer_decode_debounce = None;
                cache.set_target(*target);
            } else {
                // On HDD: 60 ms wheel-skip debounce so rapid multi-notch scrolling doesn't
                // trigger wasted spinning-disk seeks for intermediate skipped photos.
                app.viewer_decode_debounce = Some((*target, Instant::now()));
                ctx.request_repaint_after(Duration::from_millis(65));
            }
        }
    }

    // Fire debounced HDD target decode once the wheel settles for 60 ms
    if let Some((deb_idx, ts)) = app.viewer_decode_debounce {
        let elapsed = ts.elapsed();
        if elapsed >= Duration::from_millis(60) {
            app.viewer_decode_debounce = None;
            if let Some(cache) = &app.viewer_cache {
                cache.set_target(deb_idx);
            }
        } else {
            ctx.request_repaint_after(Duration::from_millis(60) - elapsed);
        }
    }

    let ppp = ctx.pixels_per_point();

    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(egui::Color32::BLACK))
        .show(ui, |ui| {
            let viewport_rect = ui.available_rect_before_wrap();

            if let Some(cache) = &mut app.viewer_cache {
                cache.poll_decoded();
                if cache.has_image(*target) {
                    *displayed = *target;
                }
                cache.clean_memory(*target, *displayed);

                // Defer GPU neighbor pre-uploads until the active full-res `target` has already
                // been uploaded and presented on screen at least once (zero stall on target frame).
                let target_already_presented = *displayed == *target
                    && cache
                        .get_entry(*displayed)
                        .map(|e| !e.stats.is_preview && app.last_presented_image_id == Some(e.image_id))
                        .unwrap_or(false);
                let prefetch = if target_already_presented {
                    cache.ready_neighbors(*target)
                } else {
                    Vec::new()
                };

                let show_target_thumb_fallback = *displayed != *target
                    && app
                        .photos
                        .get(*target)
                        .and_then(|p| p.display_texture())
                        .is_some();

                if show_target_thumb_fallback {
                    // Instant 768px thumbnail preview while a huge full-res photo decodes in the background
                    if let Some(tex) = app.photos.get(*target).and_then(|p| p.display_texture()) {
                        let [tw, th] = tex.resolution();
                        let aspect = tw as f32 / th.max(1) as f32;
                        let vp_size = viewport_rect.size();
                        let draw_size = if vp_size.x / vp_size.y.max(1.0) > aspect {
                            egui::vec2(vp_size.y * aspect, vp_size.y)
                        } else {
                            egui::vec2(vp_size.x, vp_size.x / aspect.max(0.01))
                        };
                        let draw_rect =
                            egui::Rect::from_center_size(viewport_rect.center(), draw_size);
                        ui.painter().image(
                            tex.id(),
                            draw_rect,
                            egui::Rect::from_min_max(
                                egui::pos2(0.0, 0.0),
                                egui::pos2(1.0, 1.0),
                            ),
                            egui::Color32::WHITE,
                        );
                    }
                    // Subtle non-blocking loading pill in bottom-center
                    egui::Area::new(egui::Id::unique("viewer_loading_pill"))
                        .anchor(egui::Align2::CENTER_BOTTOM, [0.0, -24.0])
                        .show(&ctx, |ui| {
                            egui::Frame::popup(ui.style())
                                .fill(egui::Color32::from_black_alpha(190))
                                .corner_radius(14.0)
                                .inner_margin(egui::Margin::symmetric(12, 6))
                                .show(ui, |ui| {
                                    ui.horizontal(|ui| {
                                        ui.spinner();
                                        let mp_txt = app
                                            .photos
                                            .get(*target)
                                            .and_then(|p| p.resolution_mp)
                                            .map(|mp| format!("Loading full-res ({:.0} MP)...", mp))
                                            .unwrap_or_else(|| "Loading full-res...".to_string());
                                        ui.label(
                                            egui::RichText::new(mp_txt)
                                                .color(egui::Color32::WHITE)
                                                .size(12.0),
                                        );
                                    });
                                });
                        });
                } else if let Some(entry) = cache.get_entry(*displayed) {
                    let (real_w, real_h) = entry.stats.orig_dimensions;
                    let orig_size = egui::vec2(real_w as f32, real_h as f32);

                    if let Some(photo) = app.photos.get_mut(*displayed) {
                        if photo.dimensions.is_none() {
                            photo.dimensions = Some((real_w, real_h));
                            photo.resolution_mp =
                                Some((real_w as f32 * real_h as f32) / 1_000_000.0);
                        }
                    }

                    if *is_loading_first_view && *displayed == *target {
                        *is_loading_first_view = false;
                    }

                    let alpha = 1.0_f32;

                    let mapping = app
                        .zoom_engine
                        .compute_mapping(viewport_rect, ppp, orig_size);
                    active_zoom_scale = mapping.effective_scale;

                    let gpu_cb = GpuViewerCallback {
                        image_id: entry.image_id,
                        image: Arc::clone(&entry.image),
                        prefetch,
                        ctx: ctx.clone(),
                        src_rect: mapping.src_rect,
                        out_size_px: mapping.out_size_px,
                        sharpness: app.cas_sharpness,
                        alpha,
                        nearest_mode: mapping.effective_scale >= 4.0,
                    };

                    ui.painter().add(egui_wgpu::Callback::new_paint_callback(
                        mapping.draw_rect_points,
                        gpu_cb,
                    ));

                    let interact_rect = if app.zoom_engine.is_zoomed {
                        viewport_rect
                    } else {
                        mapping.draw_rect_points
                    };
                    let sense = if app.zoom_engine.is_zoomed {
                        egui::Sense::drag().union(egui::Sense::click())
                    } else {
                        egui::Sense::click()
                    };
                    let response = ui.interact(interact_rect, ui.scope_id().with("gpu_zoom_area"), sense);
                    if !pointer_over_overlay {
                        app.zoom_engine
                            .handle_input(&ctx, &response, viewport_rect, ppp, orig_size);
                    }

                    if *displayed == *target && !entry.stats.is_preview {
                        app.last_presented_image_id = Some(entry.image_id);
                    }
                    active_stats = Some(entry.stats.clone());

                    if *displayed != *target {
                        ui.centered_and_justified(|ui| {
                            ui.spinner();
                        });
                    }
                } else {
                    ui.centered_and_justified(|ui| {
                        ui.spinner();
                    });
                }
            }

            // Floating top info bar
            egui::Window::new("viewer_info_bar")
                .title_bar(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_TOP, [0.0, 10.0])
                .frame(egui::Frame::popup(ui.style()).fill(egui::Color32::from_black_alpha(180)))
                .show(&ctx, |ui| {
                    ui.horizontal(|ui| {
                        if ui.button("⬅ Back (Esc)").clicked() {
                            go_back = true;
                        }
                        let filename = visual_text(
                            &app.photos
                                .get(*target)
                                .map(|p| {
                                    p.meta
                                        .path
                                        .file_name()
                                        .unwrap_or_default()
                                        .to_string_lossy()
                                        .to_string()
                                })
                                .unwrap_or_default(),
                        );
                        let zoom_label = if app.zoom_engine.is_zoomed {
                            format!("{:.0}%", active_zoom_scale * 100.0)
                        } else {
                            format!("Fit ({:.0}%)", active_zoom_scale * 100.0)
                        };
                        ui.label(
                            egui::RichText::new(format!(
                                "{} / {} - {}  [{}]",
                                (*target + 1).min(app.photos.len()),
                                app.photos.len(),
                                filename,
                                zoom_label
                            ))
                            .color(egui::Color32::WHITE),
                        );
                    });
                });
        });

    // Top-left stats & live FidelityFX CAS sharpness control overlay (toggle with 'I' or click)
    egui::Area::new(egui::Id::unique("stats_overlay_area"))
        .fixed_pos(egui::pos2(20.0, 20.0))
        .show(&ctx, |ui| {
            let info_btn = ui.add(
                egui::Button::new(egui::RichText::new("ℹ").color(egui::Color32::WHITE).size(18.0))
                    .fill(egui::Color32::from_black_alpha(180))
                    .corner_radius(20.0)
                    .frame(true),
            );

            if info_btn.clicked() {
                app.show_info_overlay = !app.show_info_overlay;
            }

            if app.show_info_overlay {
                if let Some(photo) = app.photos.get(*displayed) {
                    ui.add_space(8.0);
                    egui::Frame::popup(ui.style())
                        .fill(egui::Color32::from_black_alpha(225))
                        .corner_radius(6.0)
                        .inner_margin(egui::Margin::same(12))
                        .show(ui, |ui| {
                            ui.set_max_width(290.0);
                            let filename = visual_text(
                                &photo
                                    .meta
                                    .path
                                    .file_name()
                                    .unwrap_or_default()
                                    .to_string_lossy(),
                            );
                            let size_mb = photo.meta.size as f32 / 1_048_576.0;
                            let dim_str = photo
                                .dimensions
                                .map(|(w, h)| format!("{} x {}", w, h))
                                .unwrap_or_else(|| "Unknown".to_string());

                            ui.label(
                                egui::RichText::new(format!("File: {}", filename))
                                    .color(egui::Color32::WHITE)
                                    .strong(),
                            );
                            if let Some(sub) = &photo.meta.relative_subfolder {
                                ui.label(
                                    egui::RichText::new(format!(
                                        "Subfolder: {}",
                                        visual_text(sub)
                                    ))
                                    .color(egui::Color32::from_rgb(130, 185, 255))
                                    .size(11.5),
                                );
                            }
                            ui.label(
                                egui::RichText::new(format!("Size: {:.2} MB", size_mb))
                                    .color(egui::Color32::WHITE),
                            );
                            ui.label(
                                egui::RichText::new(format!(
                                    "Resolution: {}  (DPI: {:.2}x)",
                                    dim_str, ppp
                                ))
                                .color(egui::Color32::WHITE),
                            );

                            ui.add_space(8.0);

                            if let Some(stats) = active_stats {
                                ui.label(
                                    egui::RichText::new(format!("Decoder: {}", stats.decoder_name))
                                        .color(egui::Color32::LIGHT_BLUE)
                                        .strong(),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "┣ Decode (RGBA): {:.1} ms",
                                        stats.decode_ms
                                    ))
                                    .color(egui::Color32::WHITE),
                                );
                                ui.label(
                                    egui::RichText::new(format!(
                                        "┣ EXIF Orient ({}): 0.0 ms (GPU)",
                                        stats.orientation
                                    ))
                                    .color(egui::Color32::WHITE),
                                );
                                ui.label(
                                    egui::RichText::new("┗ Linear Lanczos3 + CAS: GPU")
                                        .color(egui::Color32::LIGHT_GREEN),
                                );
                            }

                            ui.add_space(8.0);
                            ui.separator();
                            ui.label(
                                egui::RichText::new("FidelityFX CAS Sharpness ([ / ]):")
                                    .color(egui::Color32::WHITE),
                            );
                            ui.add(
                                egui::Slider::new(&mut app.cas_sharpness, 0.0..=1.0)
                                    .fixed_decimals(2),
                            );
                            ui.label(
                                egui::RichText::new("Zoom: Click=100%, RClick=Fit, Wheel, 0/1/+/-")
                                    .color(egui::Color32::GRAY)
                                    .size(11.0),
                            );
                        });
                }
            }
        });

    // Hover-activated top thumbnail filmstrip (dynamically sized to match `app.thumb_size`)
    let strip_thumb_h = app.thumb_size;
    let strip_height = strip_thumb_h + 24.0;
    let hide_threshold = strip_height + 40.0;

    if let Some(pos) = ctx.pointer_latest_pos() {
        if pos.y <= 10.0 {
            app.show_thumbnail_strip = true;
        } else if pos.y > hide_threshold {
            app.show_thumbnail_strip = false;
        }
    }

    if app.show_thumbnail_strip {
        let screen_width = ctx.content_rect().width();

        egui::Window::new("Thumbnail Strip")
            .title_bar(false)
            .resizable(false)
            .movable(false)
            .fixed_pos(egui::pos2(0.0, 0.0))
            .fixed_size(egui::vec2(screen_width, strip_height))
            .frame(
                egui::Frame::NONE
                    .fill(egui::Color32::from_black_alpha(240))
                    .inner_margin(egui::Margin::same(10))
                    .corner_radius(egui::CornerRadius {
                        nw: 0,
                        ne: 0,
                        sw: 8,
                        se: 8,
                    }),
            )
            .show(&ctx, |ui| {
                ui.set_width(screen_width);
                ui.set_height(strip_height);

                // Gentle discrete Ctrl + Mouse Wheel resizing over the top strip
                let (zoom_delta, ctrl_held, wheel_y, scroll_y) = ctx.input(|i| {
                    let wheel_y: f32 = i
                        .events
                        .iter()
                        .filter_map(|e| match e {
                            egui::Event::MouseWheel { delta, .. } => Some(delta.y),
                            _ => None,
                        })
                        .sum();
                    (
                        i.zoom_delta(),
                        i.modifiers.ctrl || i.modifiers.command,
                        wheel_y,
                        i.smooth_scroll_delta.y,
                    )
                });
                let pointer_over_strip = ui.rect_contains_pointer(ui.max_rect());
                let has_ctrl_zoom = (zoom_delta - 1.0).abs() > 0.002;
                if pointer_over_strip {
                    if ctrl_held && wheel_y != 0.0 {
                        app.adjust_thumb_size_step(wheel_y.signum());
                    } else if !ctrl_held && has_ctrl_zoom {
                        app.adjust_thumb_size_factor(zoom_delta.powf(0.4));
                    }
                }

                egui::ScrollArea::horizontal()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        if scroll_y != 0.0
                            && !ctrl_held
                            && !has_ctrl_zoom
                            && ui.rect_contains_pointer(ui.clip_rect())
                        {
                            ui.scroll_with_delta(egui::vec2(scroll_y, 0.0));
                        }

                        ui.horizontal(|ui| {
                            for (idx, photo) in app.photos.iter().enumerate() {
                                if let Some(texture) = photo.display_texture() {
                                    let [tw, th] = texture.resolution();
                                    let aspect = tw as f32 / th.max(1) as f32;
                                    let draw_size =
                                        egui::vec2(strip_thumb_h * aspect, strip_thumb_h);

                                    let (rect, response) =
                                        ui.allocate_exact_size(draw_size, egui::Sense::click());

                                    if idx == *displayed {
                                        ui.painter().rect_stroke(
                                            rect.expand(3.0),
                                            2.0,
                                            egui::Stroke::new(3.0_f32, egui::Color32::WHITE),
                                            egui::StrokeKind::Outside,
                                        );

                                        if app.last_centered_idx != Some(*displayed) {
                                            response.scroll_to_me(Some(egui::Align::Center));
                                        }
                                    }

                                    ui.painter().image(
                                        texture.id(),
                                        rect,
                                        egui::Rect::from_min_max(
                                            egui::pos2(0.0, 0.0),
                                            egui::pos2(1.0, 1.0),
                                        ),
                                        egui::Color32::WHITE,
                                    );

                                    if response.hovered() {
                                        ctx.set_cursor_icon(egui::CursorIcon::PointingHand);
                                    }

                                    let response = response.on_hover_ui(|ui| {
                                        let file_name = visual_text(
                                            &photo
                                                .meta
                                                .path
                                                .file_name()
                                                .unwrap_or_default()
                                                .to_string_lossy(),
                                        );
                                        ui.label(file_name);
                                        if let Some(sub) = &photo.meta.relative_subfolder {
                                            ui.label(
                                                egui::RichText::new(format!(
                                                    "Subfolder: {}",
                                                    visual_text(sub)
                                                ))
                                                .size(11.0)
                                                .color(egui::Color32::from_rgb(130, 185, 255)),
                                            );
                                        }
                                        if let Some((w, h)) = photo.dimensions {
                                            ui.label(format!("Dimensions: {}x{}", w, h));
                                        }
                                    });

                                    if response.clicked() {
                                        *target = idx;
                                        app.zoom_engine.reset();
                                        app.viewer_decode_debounce = None;

                                        if let Some(cache) = &app.viewer_cache {
                                            cache.set_target(*target);
                                        }

                                        *is_loading_first_view = true;
                                        if let Some(loader) = &app.thumbnail_loader {
                                            loader.pause();
                                        }
                                    }
                                }
                            }
                        });
                    });
            });

        if app.last_centered_idx != Some(*displayed) {
            app.last_centered_idx = Some(*displayed);
        }
    } else {
        app.last_centered_idx = None;
    }

    go_back
}
