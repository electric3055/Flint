use eframe::egui;

/// Instant 0 ms VRAM-backed zoom & pan controller operating in **physical display pixels**.
///
/// - `scale == 1.0` means exact 1:1 physical pixels (1 image pixel = 1 monitor pixel).
/// - No background threads or disk re-reads: zooming and panning simply update the
///   source viewport rectangle fed to the GPU linear-light Lanczos3 + CAS shader.
pub struct ZoomEngine {
    pub is_zoomed: bool,
    /// Physical screen pixels per oriented source image pixel (`1.0` = true 100% 1:1).
    pub scale: f32,
    /// Oriented source-pixel coordinate currently centered in the viewport.
    pub center_px: egui::Vec2,
}

/// Computed draw geometry for the current frame.
pub struct ViewportMapping {
    /// Clipped screen rectangle in egui logical points where the GPU callback draws.
    pub draw_rect_points: egui::Rect,
    /// Exact physical pixel dimensions `[width, height]` of `draw_rect_points`.
    pub out_size_px: [u32; 2],
    /// Corresponding region in oriented source image pixels `[x0, y0, x1, y1]`.
    pub src_rect: [f32; 4],
    /// Effective physical scale (`1.0` = 1:1 physical pixels).
    pub effective_scale: f32,
}

impl ZoomEngine {
    pub fn new() -> Self {
        Self {
            is_zoomed: false,
            scale: 1.0,
            center_px: egui::vec2(0.0, 0.0),
        }
    }

    pub fn reset(&mut self) {
        self.is_zoomed = false;
        self.scale = 1.0;
    }

    /// Physical fit-to-viewport scale (upscales smaller images cleanly via GPU so they fill
    /// the screen initially, capped at 8.0x for tiny icons).
    pub fn fit_scale_px(viewport_px: egui::Vec2, orig_size: egui::Vec2) -> f32 {
        if orig_size.x <= 0.0 || orig_size.y <= 0.0 {
            return 1.0;
        }
        (viewport_px.x / orig_size.x)
            .min(viewport_px.y / orig_size.y)
            .clamp(0.01, 8.0)
    }

    /// Compute the exact 1:1 physical-pixel mapping between screen and oriented source image.
    pub fn compute_mapping(
        &self,
        viewport_points: egui::Rect,
        ppp: f32,
        orig_size: egui::Vec2,
    ) -> ViewportMapping {
        let vp_px = viewport_points.size() * ppp;
        let fit_scale = Self::fit_scale_px(vp_px, orig_size);
        let eff_scale = if self.is_zoomed { self.scale } else { fit_scale };
        let center = if self.is_zoomed {
            self.center_px
        } else {
            orig_size * 0.5
        };

        // Full image extent in physical pixels relative to viewport top-left
        let img_w_px = orig_size.x * eff_scale;
        let img_h_px = orig_size.y * eff_scale;

        let img_left_px = vp_px.x * 0.5 - center.x * eff_scale;
        let img_top_px = vp_px.y * 0.5 - center.y * eff_scale;
        let img_right_px = img_left_px + img_w_px;
        let img_bottom_px = img_top_px + img_h_px;

        // Intersect with viewport bounds in integer physical pixels for razor-sharp 1:1 alignment
        let clip_left_px = img_left_px.max(0.0).floor();
        let clip_top_px = img_top_px.max(0.0).floor();
        let clip_right_px = img_right_px.min(vp_px.x).ceil();
        let clip_bottom_px = img_bottom_px.min(vp_px.y).ceil();

        let out_w = (clip_right_px - clip_left_px).max(1.0) as u32;
        let out_h = (clip_bottom_px - clip_top_px).max(1.0) as u32;

        // Map clipped physical pixels back into continuous oriented source coordinates
        let src_x0 = ((clip_left_px - img_left_px) / eff_scale).clamp(0.0, orig_size.x);
        let src_y0 = ((clip_top_px - img_top_px) / eff_scale).clamp(0.0, orig_size.y);
        let src_x1 = ((clip_right_px - img_left_px) / eff_scale).clamp(0.0, orig_size.x);
        let src_y1 = ((clip_bottom_px - img_top_px) / eff_scale).clamp(0.0, orig_size.y);

        let draw_rect_points = egui::Rect::from_min_max(
            egui::pos2(
                viewport_points.left() + clip_left_px / ppp,
                viewport_points.top() + clip_top_px / ppp,
            ),
            egui::pos2(
                viewport_points.left() + clip_right_px / ppp,
                viewport_points.top() + clip_bottom_px / ppp,
            ),
        );

        ViewportMapping {
            draw_rect_points,
            out_size_px: [out_w, out_h],
            src_rect: [src_x0, src_y0, src_x1, src_y1],
            effective_scale: eff_scale,
        }
    }

    /// Handle click-to-100%, right-click-to-Fit, smooth wheel zoom, drag pan, and arrow pan.
    pub fn handle_input(
        &mut self,
        ctx: &egui::Context,
        response: &egui::Response,
        viewport_points: egui::Rect,
        ppp: f32,
        orig_size: egui::Vec2,
    ) {
        let vp_px = viewport_points.size() * ppp;
        let fit_scale = Self::fit_scale_px(vp_px, orig_size);

        // High-contrast custom vector magnifying-glass cursor (preserved from v0.1)
        if response.hovered() || response.dragged() {
            ctx.set_cursor_icon(egui::CursorIcon::None);
            if let Some(mouse_pos) = ctx.pointer_latest_pos() {
                let painter = ctx.layer_painter(egui::LayerId::new(
                    egui::Order::Tooltip,
                    egui::Id::unique("mag_glass"),
                ));
                let glass_center = mouse_pos - egui::vec2(2.0, 2.0);
                let radius = 6.0;
                let handle_start = glass_center + egui::vec2(4.2, 4.2);
                let handle_end = glass_center + egui::vec2(12.0, 12.0);

                painter.circle_stroke(
                    glass_center,
                    radius + 1.0,
                    egui::Stroke::new(3.0_f32, egui::Color32::BLACK),
                );
                painter.line_segment(
                    [handle_start, handle_end],
                    egui::Stroke::new(5.0_f32, egui::Color32::BLACK),
                );
                painter.circle_stroke(
                    glass_center,
                    radius,
                    egui::Stroke::new(2.0_f32, egui::Color32::WHITE),
                );
                painter.line_segment(
                    [handle_start, handle_end],
                    egui::Stroke::new(3.0_f32, egui::Color32::WHITE),
                );
            }
        }

        // Helper: convert a pointer position (logical points) into oriented source image coords
        let pointer_to_src = |pos: egui::Pos2, scale: f32, center: egui::Vec2| -> egui::Vec2 {
            let rel_px = (pos - viewport_points.center()) * ppp;
            center + rel_px / scale
        };

        // --- 1. LEFT CLICK: Instant 1:1 (100% physical pixels) anchored at cursor ---
        if !self.is_zoomed && response.clicked() {
            if let Some(pos) = response.interact_pointer_pos() {
                let anchor_src = pointer_to_src(pos, fit_scale, orig_size * 0.5);
                let target_scale = if fit_scale < 0.99 { 1.0 } else { (fit_scale * 1.5).min(8.0) };
                let rel_px = (pos - viewport_points.center()) * ppp;
                self.scale = target_scale;
                self.center_px = anchor_src - rel_px / target_scale;
                self.is_zoomed = true;
                self.clamp_center(vp_px, orig_size);
                ctx.request_repaint();
            }
        }

        // --- 2. RIGHT CLICK: Instant zoom back to Fit ---
        if self.is_zoomed && response.secondary_clicked() {
            self.reset();
            ctx.request_repaint();
        }

        // --- 3. KEYBOARD ZOOM SHORTCUTS (0 = Fit, 1 = 100%, + / -) ---
        let (key_fit, key_100, key_in, key_out) = ctx.input(|i| {
            (
                i.key_pressed(egui::Key::Num0),
                i.key_pressed(egui::Key::Num1),
                i.key_pressed(egui::Key::Plus) || i.key_pressed(egui::Key::Equals),
                i.key_pressed(egui::Key::Minus),
            )
        });

        if key_fit {
            self.reset();
            ctx.request_repaint();
        } else if key_100 {
            if !self.is_zoomed {
                self.center_px = orig_size * 0.5;
            }
            self.scale = 1.0;
            self.is_zoomed = true;
            self.clamp_center(vp_px, orig_size);
            ctx.request_repaint();
        } else if key_in || key_out {
            let factor = if key_in { 1.25 } else { 0.8 };
            let cur_scale = if self.is_zoomed { self.scale } else { fit_scale };
            let cur_center = if self.is_zoomed {
                self.center_px
            } else {
                orig_size * 0.5
            };
            let min_scale = fit_scale.min(1.0);
            let new_scale = (cur_scale * factor).clamp(min_scale, 8.0);
            if (new_scale - fit_scale).abs() <= fit_scale * 0.02 && !key_in {
                self.reset();
            } else {
                self.scale = new_scale;
                self.center_px = cur_center;
                self.is_zoomed = true;
                self.clamp_center(vp_px, orig_size);
            }
            ctx.request_repaint();
        }

        // --- 4. SMOOTH CURSOR-ANCHORED WHEEL ZOOM (while zoomed, or Ctrl+Wheel anytime) ---
        let (scroll_y, zoom_delta, ctrl_held, pointer_pos) = ctx.input(|i| {
            (
                i.smooth_scroll_delta.y,
                i.zoom_delta(),
                i.modifiers.ctrl || i.modifiers.command,
                i.pointer.hover_pos(),
            )
        });
        let has_ctrl_zoom = (zoom_delta - 1.0).abs() > 0.001;
        let has_wheel_zoom = scroll_y != 0.0 && (self.is_zoomed || ctrl_held);
        let pointer_over_overlay = pointer_pos
            .and_then(|pos| ctx.layer_id_at(pos))
            .map(|id| id.order != egui::Order::Background)
            .unwrap_or(false);
        if (has_ctrl_zoom || has_wheel_zoom) && !pointer_over_overlay {
            let cur_scale = if self.is_zoomed { self.scale } else { fit_scale };
            let cur_center = if self.is_zoomed {
                self.center_px
            } else {
                orig_size * 0.5
            };
            let factor = if has_ctrl_zoom {
                zoom_delta.clamp(0.7, 1.4)
            } else {
                (1.0 + scroll_y * 0.0025).clamp(0.7, 1.4)
            };
            let zooming_out = factor < 1.0;
            let new_scale = (cur_scale * factor).clamp(fit_scale, 8.0);

            if new_scale <= fit_scale * 1.01 && zooming_out {
                self.reset();
            } else {
                if let Some(pos) = pointer_pos {
                    let anchor_src = pointer_to_src(pos, cur_scale, cur_center);
                    let rel_px = (pos - viewport_points.center()) * ppp;
                    self.center_px = anchor_src - rel_px / new_scale;
                } else {
                    self.center_px = cur_center;
                }
                self.scale = new_scale;
                self.is_zoomed = true;
                self.clamp_center(vp_px, orig_size);
            }
            ctx.request_repaint();
        }

        // --- 5. INSTANT 120 FPS PANNING (Mouse Drag + Arrow Keys) ---
        if self.is_zoomed {
            if response.dragged() {
                let delta_px = response.drag_delta() * ppp;
                self.center_px -= delta_px / self.scale;
                self.clamp_center(vp_px, orig_size);
                ctx.request_repaint();
            }

            let mut pan_px = egui::vec2(0.0, 0.0);
            let pan_speed_px = 45.0 * ppp;
            ctx.input(|i| {
                if i.key_down(egui::Key::ArrowLeft) {
                    pan_px.x -= pan_speed_px;
                }
                if i.key_down(egui::Key::ArrowRight) {
                    pan_px.x += pan_speed_px;
                }
                if i.key_down(egui::Key::ArrowUp) {
                    pan_px.y -= pan_speed_px;
                }
                if i.key_down(egui::Key::ArrowDown) {
                    pan_px.y += pan_speed_px;
                }
            });

            if pan_px != egui::vec2(0.0, 0.0) {
                self.center_px += pan_px / self.scale;
                self.clamp_center(vp_px, orig_size);
                ctx.request_repaint();
            }
        }
    }

    fn clamp_center(&mut self, vp_px: egui::Vec2, orig_size: egui::Vec2) {
        let half_vis_x = (vp_px.x * 0.5) / self.scale;
        let half_vis_y = (vp_px.y * 0.5) / self.scale;

        if orig_size.x <= half_vis_x * 2.0 {
            self.center_px.x = orig_size.x * 0.5;
        } else {
            self.center_px.x = self.center_px.x.clamp(half_vis_x, orig_size.x - half_vis_x);
        }

        if orig_size.y <= half_vis_y * 2.0 {
            self.center_px.y = orig_size.y * 0.5;
        } else {
            self.center_px.y = self.center_px.y.clamp(half_vis_y, orig_size.y - half_vis_y);
        }
    }
}
