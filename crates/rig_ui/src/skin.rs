//! Photorealistic 8×8 Atlas & Skin Engine for `CleanRoom Guitar Rig v3.1` (`egui 0.31`).
//!
//! Host-agnostic: driven entirely through `rig_state::ParamBridge` (zero `nih_plug` coupling).
//! Supports both:
//! - **Desktop Studio Mode (`1120 × 680`+):** exact 40 px single-row studio top bar, Shift fine drag,
//!   mouse-wheel nudge, double/Ctrl-click reset, hover tooltips.
//! - **Touch / Compact Mode (`< 960 px` or Android / RPi 5 touchscreen):** 44 px touch-friendly
//!   top bar, enlarged touch hitboxes, touch-drag floating value pills, overflow utilities & presets
//!   inside the collapsible Studio Extras drawer.

use crate::RigUiState;
use egui::{
    pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, FontId, LayerId, Order, Pos2, Rect,
    Response, RichText, Sense, Stroke, StrokeKind, TextureId,
};
use rig_state::{
    presets_dir, save_preset_to_path, AmpChoice, AudioControllerBridge, BoolParamId, CabChoice,
    FloatParamId, InputStreamState, OutputStreamState, ParamBridge, PreFxChoice, QualityChoice,
    RigPreset, SafeAreaInsets, UiTelemetry,
};
use std::sync::atomic::Ordering;

/// Canonical plugin window width in logical pixels (`1120 × 680`).
pub const WINDOW_WIDTH: f32 = 1120.0;
/// Canonical plugin window height in logical pixels (`40 px` top bar + `640 px` amp/cab canvas).
pub const WINDOW_HEIGHT: f32 = 680.0;
/// Exact height of the desktop top studio utility bar in logical pixels.
pub const TOP_BAR_HEIGHT: f32 = 40.0;
/// Height of the touch/compact top utility bar on Android & RPi 5 touchscreens.
pub const TOUCH_TOP_BAR_HEIGHT: f32 = 36.0;
/// Canonical width of the photorealistic amp + cabinet canvas.
pub const CANVAS_WIDTH: f32 = 1120.0;
/// Canonical height of the photorealistic amp + cabinet canvas.
pub const CANVAS_HEIGHT: f32 = 640.0;

/// Ordered faceplate knob labels matching `AmpLayoutSpec::knobs`.
pub const KNOB_LABELS: [&str; 8] = [
    "Gain",
    "Bass",
    "Mid",
    "Treble",
    "Presence",
    "Resonance",
    "Master",
    "Output",
];

// --- Studio Color Palette (shared with `audio_panel`) ---
pub(crate) const BAR_BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x1A);
pub(crate) const BAR_BORDER: Color32 = Color32::from_rgb(0x2A, 0x2F, 0x3D);
pub(crate) const PILL_BG: Color32 = Color32::from_rgb(0x1B, 0x1E, 0x28);
pub(crate) const PILL_BG_HOVER: Color32 = Color32::from_rgb(0x25, 0x2A, 0x38);
pub(crate) const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub(crate) const ACCENT_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
pub(crate) const LED_GREEN: Color32 = Color32::from_rgb(0x10, 0xB9, 0x81);
pub(crate) const LED_RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
pub(crate) const LED_SCAN: Color32 = Color32::from_rgb(0x60, 0xA5, 0xFA);
pub(crate) const LED_DIM: Color32 = Color32::from_rgb(0x46, 0x4C, 0x5C);
pub(crate) const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xF0, 0xF8);
pub(crate) const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0x9E, 0xB2);
pub(crate) const VECTOR_ACTIVE: Color32 = Color32::from_rgb(0xF4, 0xF6, 0xFA);
pub(crate) const VECTOR_INACTIVE: Color32 = Color32::from_rgb(0x8C, 0x92, 0xA0);

const KNOB_DRAG_SWEEP_PX: f32 = 200.0;
const KNOB_FINE_SWEEP_PX: f32 = 800.0;
const KNOB_WHEEL_STEP: f32 = 0.02;
const KNOB_WHEEL_FINE_STEP: f32 = 0.005;

/// Compute the safe drawable screen rect excluding punch-hole display cutouts and gesture zones.
#[inline]
pub(crate) fn safe_screen_rect(ctx: &egui::Context, safe: SafeAreaInsets) -> Rect {
    let s = ctx.screen_rect();
    Rect::from_min_max(
        pos2(
            (s.left() + safe.left).min(s.right() - 10.0),
            (s.top() + safe.top).min(s.bottom() - 10.0),
        ),
        pos2(
            (s.right() - safe.right).max(s.left() + 10.0),
            (s.bottom() - safe.bottom).max(s.top() + 10.0),
        ),
    )
}

// ============================================================================
// 1. Zero-Runtime-Alloc GPU Texture Loader & Layout Geometry
// ============================================================================

/// Decode an in-memory PNG byte slice into an unmultiplied RGBA `egui::ColorImage`.
pub fn decode_png_rgba(png_bytes: &[u8]) -> Result<egui::ColorImage, image::ImageError> {
    let dyn_img = image::load_from_memory_with_format(png_bytes, image::ImageFormat::Png)?;
    let rgba = dyn_img.to_rgba8();
    let (w, h) = rgba.dimensions();
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [w as usize, h as usize],
        rgba.as_raw(),
    ))
}

/// Decode an embedded PNG and upload it once to the GPU with linear filtering.
pub fn load_png_texture(
    ctx: &egui::Context,
    name: &str,
    png_bytes: &[u8],
) -> egui::TextureHandle {
    let color_img = decode_png_rgba(png_bytes)
        .unwrap_or_else(|err| panic!("failed to decode PNG texture `{name}`: {err}"));
    ctx.load_texture(name, color_img, egui::TextureOptions::LINEAR)
}

/// Pixel-space rectangle in the canonical `1120 × 640` photorealistic amp canvas.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpriteRect {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
}

impl SpriteRect {
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    #[inline]
    pub fn to_egui_rect(&self, origin: Pos2, scale: f32) -> Rect {
        Rect::from_min_size(
            pos2(origin.x + self.x * scale, origin.y + self.y * scale),
            vec2(self.w * scale, self.h * scale),
        )
    }
}

/// Exact orthographic faceplate control rectangles for an amp skin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmpLayoutSpec {
    pub toggle_boost: SpriteRect,
    pub knobs: [SpriteRect; 8],
    pub switch_power: SpriteRect,
    pub cab_bar_y: f32,
}

impl Default for AmpLayoutSpec {
    fn default() -> Self {
        const KNOB_W: f32 = 84.0;
        const KNOB_H: f32 = 84.0;
        const KNOB_Y: f32 = 342.0;
        const KNOB_XS: [f32; 8] = [208.0, 294.0, 380.0, 466.0, 552.0, 638.0, 724.0, 810.0];
        Self {
            toggle_boost: SpriteRect::new(140.0, 354.0, 54.0, 54.0),
            knobs: [
                SpriteRect::new(KNOB_XS[0], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[1], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[2], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[3], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[4], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[5], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[6], KNOB_Y, KNOB_W, KNOB_H),
                SpriteRect::new(KNOB_XS[7], KNOB_Y, KNOB_W, KNOB_H),
            ],
            switch_power: SpriteRect::new(902.0, 342.0, 58.0, 78.0),
            cab_bar_y: 598.0,
        }
    }
}

/// Fit the canonical `1120 × 640` amp canvas inside `available` while preserving aspect ratio.
#[inline]
pub fn compute_canvas_viewport(available: Rect) -> (Pos2, f32, Rect) {
    let sx = (available.width() / CANVAS_WIDTH).max(0.01);
    let sy = (available.height() / CANVAS_HEIGHT).max(0.01);
    let scale = sx.min(sy);
    let w = CANVAS_WIDTH * scale;
    let h = CANVAS_HEIGHT * scale;
    let origin = pos2(
        available.center().x - w * 0.5,
        available.center().y - h * 0.5,
    );
    (origin, scale, Rect::from_min_size(origin, vec2(w, h)))
}

/// Widescreen-aware aspect-preserving viewport fit.
///
/// - On standard `<= 1.78` aspect windows (including canonical Desktop `1120 × 640` = `1.75`),
///   this is 100% identical to [`compute_canvas_viewport`] (zero crop, exact `1.0` scale).
/// - On ultrawide displays (e.g. Xiaomi 14 `20:9` OLED `890 × 364 dp` = `2.45:1`), smoothly trims
///   only the unused empty studio backdrop above the amp chassis (`y = 0..46`), excess lower cab
///   grille (`y = 546..640`), and outer black edge (`24 px/side`) while keeping 100% of the amp
///   head, tubes, faceplate, all 8 circular knobs, feet, and cabinet ledge dramatically enlarged
///   (~2.1× larger screen area on Xiaomi 14) with zero aspect distortion!
#[inline]
pub fn compute_canvas_viewport_widescreen(available: Rect) -> (Pos2, f32, Rect) {
    let avail_w = available.width().max(1.0);
    let avail_h = available.height().max(1.0);
    let aspect = avail_w / avail_h;
    if aspect <= 1.78 {
        return compute_canvas_viewport(available);
    }

    let t = ((aspect - 1.75) / (2.25 - 1.75)).clamp(0.0, 1.0);
    let crop_top = 46.0 * t;
    let crop_bot_trim = 94.0 * t;
    let crop_x = 24.0 * t;

    let active_w = CANVAS_WIDTH - 2.0 * crop_x;
    let active_h = CANVAS_HEIGHT - crop_top - crop_bot_trim;
    let sx = (avail_w / active_w).max(0.01);
    let sy = (avail_h / active_h).max(0.01);
    let scale = sx.min(sy);

    let full_w = CANVAS_WIDTH * scale;
    let full_h = CANVAS_HEIGHT * scale;
    let active_h_px = active_h * scale;
    let origin = pos2(
        available.center().x - full_w * 0.5,
        available.top() + (avail_h - active_h_px) * 0.5 - crop_top * scale,
    );
    (origin, scale, Rect::from_min_size(origin, vec2(full_w, full_h)))
}

// ============================================================================
// 2. 61-Frame 8×8 Atlas Rotary Knob Widget (GLES/Mobile/RPi5 Safe)
// ============================================================================

/// Convert a normalized `[0.0, 1.0]` parameter value into a frame index.
#[inline]
pub fn filmstrip_frame_index(norm: f32, num_frames: usize) -> usize {
    if num_frames <= 1 || !norm.is_finite() {
        return 0;
    }
    let clamped = norm.clamp(0.0, 1.0);
    let max_idx = (num_frames - 1) as f32;
    (clamped * max_idx).round().clamp(0.0, max_idx) as usize
}

/// Compute normalized UV rectangle (`0.0..=1.0`) for `frame` inside a 1D vertical strip.
#[inline]
pub fn filmstrip_uv_rect(frame: usize, num_frames: usize) -> Rect {
    let n = num_frames.max(1);
    let f = frame.min(n - 1);
    let nf = n as f32;
    Rect::from_min_max(pos2(0.0, f as f32 / nf), pos2(1.0, (f + 1) as f32 / nf))
}

/// Compute normalized UV rectangle (`0.0..=1.0`) for `frame` inside a 2D `cols × rows` grid atlas.
#[inline]
pub fn atlas_uv_rect(frame: usize, cols: usize, rows: usize) -> Rect {
    let c = cols.max(1);
    let r = rows.max(1);
    let f = frame.min(c * r - 1);
    let col = f % c;
    let row = f / c;
    let cf = c as f32;
    let rf = r as f32;
    Rect::from_min_max(
        pos2(col as f32 / cf, row as f32 / rf),
        pos2((col + 1) as f32 / cf, (row + 1) as f32 / rf),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn draw_atlas_knob(
    ui: &mut egui::Ui,
    rect: Rect,
    label: &str,
    param_id: FloatParamId,
    bridge: &dyn ParamBridge,
    tex_id: TextureId,
    num_frames: usize,
    atlas_cols: usize,
    atlas_rows: usize,
    touch_mode: bool,
) -> Response {
    let spec = param_id.spec();
    let id = ui.id().with(("atlas_knob", label, spec.id));
    let drag_mem_id = id.with("drag_norm");

    // In desktop mode shrink hitbox slightly so adjacent knobs spaced 84 px apart never overlap;
    // in touch mode keep vertical padding slightly taller for comfortable finger grabs.
    let hit_rect = if touch_mode {
        rect.shrink2(vec2(rect.width() * 0.11, -rect.height() * 0.06))
    } else {
        rect.shrink2(vec2(rect.width() * 0.135, rect.height() * 0.135))
    };
    let mut response = ui.interact(hit_rect, id, Sense::click_and_drag());
    if response.dragged() {
        response = response.on_hover_cursor(CursorIcon::Grabbing);
    } else if response.hovered() {
        response = response.on_hover_cursor(CursorIcon::ResizeVertical);
    }

    let (shift, ctrl_or_cmd, scroll_y) = ui.input(|i| {
        (
            i.modifiers.shift,
            i.modifiers.ctrl || i.modifiers.command,
            if response.hovered() {
                i.raw_scroll_delta.y
            } else {
                0.0
            },
        )
    });

    if response.drag_started() {
        bridge.begin_float(param_id);
        let start_norm = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
        ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, start_norm));
    }

    if response.dragged() {
        let dy = response.drag_delta().y;
        if dy != 0.0 {
            let sweep_px = if shift {
                KNOB_FINE_SWEEP_PX
            } else if touch_mode {
                // High-DPI 20:9 phone adaptation (e.g. Xiaomi 14 ~400 dp landscape height):
                // keep full 0..100% drag within ~36% of screen height so fingers never hit edge gestures.
                (ui.ctx().screen_rect().height() * 0.36).clamp(115.0, 165.0)
            } else {
                KNOB_DRAG_SWEEP_PX
            };
            let current = ui
                .memory(|m| m.data.get_temp::<f32>(drag_mem_id))
                .unwrap_or_else(|| bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0));
            let next = (current - dy / sweep_px).clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
            bridge.set_float_norm(param_id, next);
            response.mark_changed();
        }
    }

    if response.drag_stopped() {
        bridge.end_float(param_id);
        ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
    }

    // Double-click/tap or Ctrl/Cmd+click reset to default
    if !response.dragged()
        && !response.drag_started()
        && !response.drag_stopped()
        && (response.double_clicked() || (response.clicked() && ctrl_or_cmd))
    {
        let def = bridge.float_default_norm(param_id);
        bridge.begin_float(param_id);
        bridge.set_float_norm(param_id, def);
        bridge.end_float(param_id);
        response.mark_changed();
    }

    // Mouse-wheel nudge
    if response.hovered() && !response.dragged() && scroll_y.abs() > 0.0 {
        let step = if shift {
            KNOB_WHEEL_FINE_STEP
        } else {
            KNOB_WHEEL_STEP
        };
        let cur = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
        let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
        bridge.begin_float(param_id);
        bridge.set_float_norm(param_id, next);
        bridge.end_float(param_id);
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let norm = bridge.float_norm(param_id).clamp(0.0, 1.0);
        let frame = filmstrip_frame_index(norm, num_frames);
        let uv = atlas_uv_rect(frame, atlas_cols, atlas_rows);
        ui.painter().image(tex_id, rect, uv, Color32::WHITE);
    }

    // Floating value pill while hovered (desktop) or actively dragged (desktop + touch)
    if response.dragged() || (!touch_mode && response.hovered()) {
        let pill_text = format!("{}: {}", label, bridge.float_display(param_id));
        draw_floating_value_pill(ui, id.with("pill"), rect, &pill_text);
    }

    response
}

fn draw_floating_value_pill(
    ui: &egui::Ui,
    layer_id_salt: egui::Id,
    anchor_rect: Rect,
    text: &str,
) {
    let painter = ui
        .ctx()
        .layer_painter(LayerId::new(Order::Tooltip, layer_id_salt));
    let galley = painter.layout_no_wrap(text.to_owned(), FontId::proportional(11.5), TEXT_PRIMARY);
    let pad = vec2(8.0, 3.5);
    let pill_size = galley.size() + pad * 2.0;

    let screen = ui.ctx().screen_rect().shrink(4.0);
    let cx = anchor_rect
        .center()
        .x
        .clamp(screen.left() + pill_size.x * 0.5, screen.right() - pill_size.x * 0.5);
    let mut bottom_y = anchor_rect.top() - 6.0;
    if bottom_y - pill_size.y < screen.top() {
        bottom_y = (anchor_rect.bottom() + 6.0 + pill_size.y).min(screen.bottom());
    }
    let pill_rect = Rect::from_min_size(
        pos2(cx - pill_size.x * 0.5, bottom_y - pill_size.y),
        pill_size,
    );

    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        CornerRadius::same(4),
        Color32::from_black_alpha(150),
    );
    painter.rect_filled(
        pill_rect,
        CornerRadius::same(4),
        Color32::from_rgba_unmultiplied(16, 18, 24, 242),
    );
    painter.rect_stroke(
        pill_rect,
        CornerRadius::same(4),
        Stroke::new(1.0_f32, ACCENT_AMBER),
        StrokeKind::Inside,
    );

    let text_pos = pos2(
        pill_rect.center().x - galley.size().x * 0.5,
        pill_rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, TEXT_PRIMARY);
}

// ============================================================================
// 3. 2-Frame Hardware Switch Widget
// ============================================================================

pub fn draw_sprite_switch(
    ui: &mut egui::Ui,
    rect: Rect,
    id_salt: &str,
    is_on: bool,
    tex_id: TextureId,
    tooltip: &str,
    touch_mode: bool,
) -> Response {
    let id = ui.id().with(("sprite_switch", id_salt));
    let hit = if touch_mode { rect.expand(6.0) } else { rect };
    let response = ui
        .interact(hit, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let uv = filmstrip_uv_rect(usize::from(is_on), 2);
        ui.painter().image(tex_id, rect, uv, Color32::WHITE);
    }

    if !touch_mode && response.hovered() && !tooltip.is_empty() {
        draw_floating_value_pill(ui, id.with("tip"), rect, tooltip);
    }

    response
}

// ============================================================================
// 4. Sleek Top Studio Utility Bar (Desktop Full + Touch Compact)
// ============================================================================

pub fn top_studio_bar_frame() -> egui::Frame {
    egui::Frame::NONE.fill(BAR_BG)
}

/// Returns `true` if any interactive widget was actively dragged or clicked this frame.
pub fn draw_top_studio_bar(
    ui: &mut egui::Ui,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    audio: Option<&dyn AudioControllerBridge>,
    audio_panel_open: &mut bool,
    touch_mode: bool,
    safe: SafeAreaInsets,
) -> bool {
    let bar_h = if touch_mode {
        TOUCH_TOP_BAR_HEIGHT
    } else {
        TOP_BAR_HEIGHT
    };
    let avail_w = if touch_mode {
        ui.available_width().max(320.0)
    } else {
        ui.available_width().max(WINDOW_WIDTH)
    };
    let (full_rect, _) = ui.allocate_exact_size(vec2(avail_w, bar_h + safe.top), Sense::empty());
    let bar_rect = Rect::from_min_max(
        pos2(full_rect.left(), full_rect.top() + safe.top),
        full_rect.max,
    );

    let painter = ui.painter();
    painter.rect_filled(full_rect, CornerRadius::ZERO, BAR_BG);
    painter.line_segment(
        [
            pos2(full_rect.left(), full_rect.bottom() - 0.5),
            pos2(full_rect.right(), full_rect.bottom() - 0.5),
        ],
        Stroke::new(1.0_f32, BAR_BORDER),
    );

    let mut active = false;
    let pad_l = if touch_mode {
        safe.left.max(8.0)
    } else {
        safe.left.max(10.0)
    };
    let pad_r = if touch_mode {
        safe.right.max(8.0)
    } else {
        safe.right.max(10.0)
    };
    let inner = Rect::from_min_max(
        pos2(
            (bar_rect.left() + pad_l).min(bar_rect.right() - 10.0),
            bar_rect.top(),
        ),
        pos2(
            (bar_rect.right() - pad_r).max(bar_rect.left() + 10.0),
            bar_rect.bottom(),
        ),
    );
    let inner_w = inner.width();
    let pill_h = if touch_mode { 26.0 } else { 22.0 };

    ui.allocate_new_ui(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.spacing_mut().item_spacing = vec2(if touch_mode { 5.0 } else { 6.0 }, 0.0);

            if touch_mode {
                // Compact touch-friendly top bar (Xiaomi 14 20:9 OLED & RPi 5 touchscreen)
                draw_brand_badge(ui, true);
                draw_bar_divider(ui);
                active |= draw_calib_button(ui, telemetry, pill_h, true);
                if inner_w >= 680.0 {
                    let in_resp = draw_compact_float_drag(
                        ui,
                        "touch_bar_input_gain",
                        "IN",
                        FloatParamId::InputGainDb,
                        bridge,
                        72.0,
                        pill_h,
                        "Input Gain (-12..+12 dB) — Drag vertically, Double-tap to reset",
                        false,
                    );
                    active |= in_resp.dragged() || in_resp.changed();
                }
                active |= draw_transpose_stepper(ui, bridge, pill_h, true);
                if inner_w >= 760.0 {
                    active |= draw_gate_control(ui, bridge, telemetry, pill_h, true);
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing = vec2(5.0, 0.0);
                    draw_compact_dual_meters(ui, telemetry.in_peak(), telemetry.out_peak(), pill_h);
                    active |= draw_quality_pill(ui, bridge, pill_h);
                    if let Some(audio_ctrl) = audio {
                        active |= draw_audio_button(ui, audio_ctrl, audio_panel_open, pill_h);
                    }
                });
            } else {
                // Canonical Desktop 1120×40 studio utility bar (100% layout parity with v3.0!)
                draw_brand_badge(ui, audio.is_some());
                draw_bar_divider(ui);

                active |= draw_calib_button(ui, telemetry, pill_h, false);

                let in_resp = draw_compact_float_drag(
                    ui,
                    "bar_input_gain",
                    "IN",
                    FloatParamId::InputGainDb,
                    bridge,
                    74.0,
                    pill_h,
                    "Input Gain (-12..+12 dB) — Drag vertically, Shift for fine, Double-click to reset",
                    false,
                );
                active |= in_resp.dragged() || in_resp.changed();

                draw_bar_divider(ui);

                active |= draw_auto_hum_pill(ui, bridge, telemetry, pill_h);
                active |= draw_gate_control(ui, bridge, telemetry, pill_h, false);

                draw_bar_divider(ui);

                active |= draw_transpose_stepper(ui, bridge, pill_h, false);

                draw_bar_divider(ui);

                active |= draw_prefx_strip(ui, bridge, pill_h);

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.spacing_mut().item_spacing = vec2(6.0, 0.0);

                    draw_compact_dual_meters(ui, telemetry.in_peak(), telemetry.out_peak(), 24.0);
                    draw_pdc_readout(ui, telemetry, pill_h);
                    active |= draw_quality_pill(ui, bridge, pill_h);

                    if let Some(audio_ctrl) = audio {
                        active |= draw_audio_button(ui, audio_ctrl, audio_panel_open, pill_h);
                    }
                });
            }
        },
    );

    active
}

fn draw_brand_badge(ui: &mut egui::Ui, compact: bool) {
    let (accent_rect, _) = ui.allocate_exact_size(vec2(3.0, 16.0), Sense::empty());
    ui.painter()
        .rect_filled(accent_rect, CornerRadius::same(1), ACCENT_AMBER);
    let title = if compact {
        "CLEANROOM v3"
    } else {
        "CLEANROOM RIG v3.0"
    };
    ui.label(
        RichText::new(title)
            .size(11.0)
            .strong()
            .color(TEXT_PRIMARY),
    );
}

fn draw_bar_divider(ui: &mut egui::Ui) {
    let (rect, _) = ui.allocate_exact_size(vec2(1.0, 18.0), Sense::empty());
    ui.painter().line_segment(
        [
            pos2(rect.center().x, rect.top()),
            pos2(rect.center().x, rect.bottom()),
        ],
        Stroke::new(1.0_f32, BAR_BORDER),
    );
}

fn draw_audio_button(
    ui: &mut egui::Ui,
    audio: &dyn AudioControllerBridge,
    panel_open: &mut bool,
    pill_h: f32,
) -> bool {
    let snap = audio.snapshot();
    let (led_col, label, tip) = match (&snap.output_state, &snap.input_state) {
        (OutputStreamState::Error(e), _) => (
            LED_RED,
            "Audio!",
            format!("Audio Output Error: {e}\nClick to configure Audio Input / Output"),
        ),
        (OutputStreamState::NoDevicesAvailable, _) => (
            LED_RED,
            "No Out",
            "No audio output device available\nClick to open Audio Settings".to_owned(),
        ),
        (OutputStreamState::Active(out_name), InputStreamState::Active(in_name)) => {
            let drv = snap.active_driver_kind.label();
            let rt_note = if snap.reported_rt_latency_samples > 0 {
                format!(
                    " · RT {:.1} ms",
                    snap.reported_rt_latency_samples as f32 * 1000.0
                        / snap.active_sample_rate.max(1) as f32
                )
            } else {
                String::new()
            };
            (
                LED_GREEN,
                drv,
                format!(
                    "Audio I/O Active ({drv} · {} Hz{rt_note})\nIN:  {in_name} ({})\nOUT: {out_name}\nClick to configure Driver / Latency / Input",
                    snap.active_sample_rate,
                    snap.config.input_channel.label()
                ),
            )
        }
        (OutputStreamState::Active(out_name), InputStreamState::PermissionRequired) => (
            LED_RED,
            "Mic?",
            format!("Microphone permission required by OS\nOUT: {out_name}\nGrant audio input permission in System Settings"),
        ),
        (OutputStreamState::Active(out_name), InputStreamState::MissingSaved(saved)) => (
            ACCENT_AMBER,
            "No In",
            format!("Saved Input offline: {saved}\nOUT: {out_name}\nClick to select Input or Refresh"),
        ),
        (OutputStreamState::Active(out_name), InputStreamState::Disabled) => (
            ACCENT_AMBER,
            "No In",
            format!("Audio Input: None (Disabled)\nOUT: {out_name}\nClick to pick your guitar interface"),
        ),
        (OutputStreamState::Active(out_name), InputStreamState::NoDevicesAvailable) => (
            ACCENT_AMBER,
            "No In",
            format!("No audio input devices found\nOUT: {out_name}\nPlug in an interface and click Refresh"),
        ),
        (OutputStreamState::Active(out_name), InputStreamState::Error(e)) => (
            LED_RED,
            "In Err",
            format!("Input Error: {e}\nOUT: {out_name}\nClick to reconfigure Audio Input"),
        ),
    };

    let btn_w = if pill_h > 25.0 { 76.0 } else { 64.0 };
    let (rect, resp) = ui.allocate_exact_size(vec2(btn_w, pill_h), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if *panel_open {
            Color32::from_rgb(0x2B, 0x31, 0x42)
        } else if resp.hovered() {
            PILL_BG_HOVER
        } else {
            PILL_BG
        };
        let border = if *panel_open {
            ACCENT_AMBER
        } else if matches!(snap.input_state, InputStreamState::Active(_)) {
            Color32::from_rgba_unmultiplied(16, 185, 129, 130)
        } else {
            Color32::from_rgba_unmultiplied(245, 158, 11, 140)
        };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let led_c = pos2(rect.left() + 9.5, rect.center().y);
        p.circle_filled(
            led_c,
            5.2,
            Color32::from_rgba_unmultiplied(led_col.r(), led_col.g(), led_col.b(), 52),
        );
        p.circle_filled(led_c, 3.1, led_col);

        p.text(
            pos2(rect.left() + 17.5, rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(10.5),
            if *panel_open {
                ACCENT_AMBER
            } else {
                TEXT_PRIMARY
            },
        );
    }

    if resp.on_hover_text(tip).clicked() {
        *panel_open = !*panel_open;
        return true;
    }
    false
}

fn draw_calib_button(
    ui: &mut egui::Ui,
    telemetry: &UiTelemetry,
    pill_h: f32,
    compact: bool,
) -> bool {
    let calibrating = telemetry.calibrating.load(Ordering::Relaxed);
    let (bg, border, text_col, label) = if calibrating {
        let t = ui.ctx().input(|i| i.time) as f32;
        let pulse = 0.5 + 0.5 * (t * 7.0).sin();
        let r = (210.0 + 45.0 * pulse) as u8;
        let g = (125.0 + 55.0 * pulse) as u8;
        let b = (10.0 + 20.0 * pulse) as u8;
        (
            Color32::from_rgb(r, g, b),
            Color32::from_rgb(255, 215, 110),
            Color32::from_rgb(16, 18, 24),
            "Calib...",
        )
    } else if compact {
        (PILL_BG, BAR_BORDER, TEXT_PRIMARY, "Calib")
    } else {
        (PILL_BG, BAR_BORDER, TEXT_PRIMARY, "1-Click Calib")
    };

    let btn_w = if compact { 58.0 } else { 78.0 };
    let btn = egui::Button::new(RichText::new(label).size(10.5).strong().color(text_col))
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(4))
        .min_size(vec2(btn_w, pill_h));

    let resp = ui.add(btn).on_hover_text(format!(
        "1-Click Pickup Calibration — strum open chords for 1.5s\nLast Calib: {:+.1} dB  |  Noise Floor: {:.0} dBFS",
        telemetry.calib_gain_db(),
        telemetry.calib_floor_dbfs()
    ));

    if resp.clicked() && !calibrating {
        telemetry.calib_request.store(true, Ordering::Relaxed);
        return true;
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn draw_compact_float_drag(
    ui: &mut egui::Ui,
    id_salt: &str,
    prefix: &str,
    param_id: FloatParamId,
    bridge: &dyn ParamBridge,
    width: f32,
    height: f32,
    tooltip: &str,
    dimmed: bool,
) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, height), Sense::click_and_drag());
    let drag_mem_id = ui.id().with(("compact_drag", id_salt));

    if response.dragged() {
        response = response.on_hover_cursor(CursorIcon::Grabbing);
    } else if response.hovered() {
        response = response.on_hover_cursor(CursorIcon::ResizeVertical);
    }

    let (shift, ctrl_or_cmd, scroll_y) = ui.input(|i| {
        (
            i.modifiers.shift,
            i.modifiers.ctrl || i.modifiers.command,
            if response.hovered() {
                i.raw_scroll_delta.y
            } else {
                0.0
            },
        )
    });

    if response.drag_started() {
        bridge.begin_float(param_id);
        let start = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
        ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, start));
    }

    if response.dragged() {
        let delta = response.drag_delta();
        let combined = -delta.y + delta.x * 0.5;
        if combined != 0.0 {
            let sweep = if shift {
                KNOB_FINE_SWEEP_PX
            } else {
                KNOB_DRAG_SWEEP_PX
            };
            let cur = ui
                .memory(|m| m.data.get_temp::<f32>(drag_mem_id))
                .unwrap_or_else(|| bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0));
            let next = (cur + combined / sweep).clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
            bridge.set_float_norm(param_id, next);
            response.mark_changed();
        }
    }

    if response.drag_stopped() {
        bridge.end_float(param_id);
        ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
    }

    if !response.dragged()
        && !response.drag_started()
        && !response.drag_stopped()
        && (response.double_clicked() || (response.clicked() && ctrl_or_cmd))
    {
        let def = bridge.float_default_norm(param_id);
        bridge.begin_float(param_id);
        bridge.set_float_norm(param_id, def);
        bridge.end_float(param_id);
        response.mark_changed();
    }

    if response.hovered() && !response.dragged() && scroll_y.abs() > 0.0 {
        let step = if shift {
            KNOB_WHEEL_FINE_STEP
        } else {
            KNOB_WHEEL_STEP
        };
        let cur = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
        let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
        bridge.begin_float(param_id);
        bridge.set_float_norm(param_id, next);
        bridge.end_float(param_id);
        response.mark_changed();
    }

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let active = response.hovered() || response.dragged();
        let bg = if active { PILL_BG_HOVER } else { PILL_BG };
        let border = if response.dragged() {
            ACCENT_AMBER
        } else if response.hovered() {
            Color32::from_rgb(0x46, 0x4F, 0x66)
        } else {
            BAR_BORDER
        };

        painter.rect_filled(rect, CornerRadius::same(4), bg);

        let norm = bridge.float_norm(param_id).clamp(0.0, 1.0);
        if norm > 0.002 {
            let bar_w = (rect.width() - 4.0) * norm;
            let bar_col = if dimmed {
                Color32::from_rgba_unmultiplied(245, 158, 11, 75)
            } else {
                ACCENT_AMBER
            };
            painter.rect_filled(
                Rect::from_min_size(
                    pos2(rect.left() + 2.0, rect.bottom() - 2.5),
                    vec2(bar_w, 1.8),
                ),
                CornerRadius::same(1),
                bar_col,
            );
        }

        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let prefix_col = if dimmed { LED_DIM } else { TEXT_MUTED };
        let val_col = if dimmed { TEXT_MUTED } else { TEXT_PRIMARY };

        painter.text(
            pos2(rect.left() + 5.0, rect.center().y - 0.5),
            Align2::LEFT_CENTER,
            prefix,
            FontId::proportional(9.5),
            prefix_col,
        );
        let val_str = bridge.float_compact_display(param_id);
        painter.text(
            pos2(rect.right() - 5.0, rect.center().y - 0.5),
            Align2::RIGHT_CENTER,
            val_str,
            FontId::monospace(10.0),
            val_col,
        );
    }

    response.on_hover_text(tooltip)
}

fn draw_auto_hum_pill(
    ui: &mut egui::Ui,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    pill_h: f32,
) -> bool {
    let hum_enabled = bridge.get_bool(BoolParamId::AutoHum);
    let hum_active = telemetry.hum_active.load(Ordering::Relaxed);
    let grid_hz = telemetry.hum_grid_hz.load(Ordering::Relaxed);

    let (led_col, text, tip) = if !hum_enabled {
        (
            LED_DIM,
            "Hum".to_owned(),
            "Auto-Hum 50/60 Hz Notch: OFF (click to enable)".to_owned(),
        )
    } else if hum_active && (grid_hz == 50 || grid_hz == 60) {
        (
            LED_GREEN,
            format!("Hum {}Hz", grid_hz),
            format!("Auto-Hum locked on {grid_hz} Hz mains fundamental & harmonics"),
        )
    } else {
        (
            LED_SCAN,
            "Hum 50/60".to_owned(),
            "Auto-Hum ON — scanning for 50/60 Hz mains interference".to_owned(),
        )
    };

    let (rect, response) = ui.allocate_exact_size(vec2(78.0, pill_h), Sense::click());
    let response = response.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let painter = ui.painter();
        let bg = if response.hovered() {
            PILL_BG_HOVER
        } else {
            PILL_BG
        };
        let border = if hum_enabled && hum_active && (grid_hz == 50 || grid_hz == 60) {
            Color32::from_rgba_unmultiplied(16, 185, 129, 140)
        } else if hum_enabled {
            Color32::from_rgb(0x36, 0x40, 0x56)
        } else {
            BAR_BORDER
        };
        painter.rect_filled(rect, CornerRadius::same(4), bg);
        painter.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let led_center = pos2(rect.left() + 9.5, rect.center().y);
        if hum_enabled && hum_active {
            painter.circle_filled(
                led_center,
                5.5,
                Color32::from_rgba_unmultiplied(16, 185, 129, 55),
            );
        }
        painter.circle_filled(led_center, 3.2, led_col);

        painter.text(
            pos2(rect.left() + 17.5, rect.center().y),
            Align2::LEFT_CENTER,
            text,
            FontId::proportional(10.5),
            if hum_enabled { TEXT_PRIMARY } else { TEXT_MUTED },
        );
    }

    if response.on_hover_text(tip).clicked() {
        bridge.set_bool(BoolParamId::AutoHum, !hum_enabled);
        return true;
    }
    false
}

fn draw_gate_control(
    ui: &mut egui::Ui,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    pill_h: f32,
    touch_mode: bool,
) -> bool {
    let gate_open = telemetry.gate_open.load(Ordering::Relaxed);
    let led_col = if gate_open { LED_GREEN } else { ACCENT_AMBER };
    let led_tip = if gate_open {
        "Noise Gate: OPEN (signal passing)"
    } else {
        "Noise Gate: CLOSED (clamping noise floor)"
    };

    let (led_rect, led_resp) = ui.allocate_exact_size(vec2(10.0, pill_h), Sense::hover());
    if ui.is_rect_visible(led_rect) {
        let p = ui.painter();
        p.circle_filled(
            led_rect.center(),
            5.0,
            Color32::from_rgba_unmultiplied(led_col.r(), led_col.g(), led_col.b(), 48),
        );
        p.circle_filled(led_rect.center(), 3.2, led_col);
    }
    led_resp.on_hover_text(led_tip);

    let r = draw_compact_float_drag(
        ui,
        "bar_gate_amount",
        "GATE",
        FloatParamId::GateAmount,
        bridge,
        if touch_mode { 80.0 } else { 74.0 },
        pill_h,
        "Noise Gate (0..100%) — Drag vertically, Shift for fine, Double-click to reset",
        false,
    );
    r.dragged() || r.changed()
}

fn draw_transpose_stepper(
    ui: &mut egui::Ui,
    bridge: &dyn ParamBridge,
    pill_h: f32,
    touch_mode: bool,
) -> bool {
    let cur = bridge.get_semitones();
    let total_w = if touch_mode { 102.0 } else { 84.0 };
    let btn_w = if touch_mode { 28.0 } else { 19.0 };
    let (rect, _) = ui.allocate_exact_size(vec2(total_w, pill_h), Sense::empty());
    let minus_rect = Rect::from_min_size(rect.min, vec2(btn_w, rect.height()));
    let center_rect = Rect::from_min_max(
        pos2(rect.left() + btn_w, rect.top()),
        pos2(rect.right() - btn_w, rect.bottom()),
    );
    let plus_rect = Rect::from_min_size(
        pos2(rect.right() - btn_w, rect.top()),
        vec2(btn_w, rect.height()),
    );

    let minus_resp = ui
        .interact(minus_rect, ui.id().with("tr_minus"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);
    let center_resp = ui.interact(center_rect, ui.id().with("tr_center"), Sense::click());
    let plus_resp = ui
        .interact(plus_rect, ui.id().with("tr_plus"), Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);

    let (ctrl_or_cmd, scroll_y) = ui.input(|i| {
        (
            i.modifiers.ctrl || i.modifiers.command,
            if center_resp.hovered() {
                i.raw_scroll_delta.y
            } else {
                0.0
            },
        )
    });

    let mut target: Option<i32> = None;
    if minus_resp.clicked() && cur > -12 {
        target = Some(cur - 1);
    } else if plus_resp.clicked() && cur < 12 {
        target = Some(cur + 1);
    } else if center_resp.double_clicked() || (center_resp.clicked() && ctrl_or_cmd) {
        if cur != 0 {
            target = Some(0);
        }
    } else if scroll_y.abs() > 0.0 {
        let next = (cur + scroll_y.signum() as i32).clamp(-12, 12);
        if next != cur {
            target = Some(next);
        }
    }

    let mut changed = false;
    if let Some(next) = target {
        bridge.set_semitones(next);
        changed = true;
    }

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), PILL_BG);
        if minus_resp.hovered() {
            p.rect_filled(
                minus_rect,
                CornerRadius {
                    nw: 4,
                    sw: 4,
                    ne: 0,
                    se: 0,
                },
                PILL_BG_HOVER,
            );
        }
        if plus_resp.hovered() {
            p.rect_filled(
                plus_rect,
                CornerRadius {
                    nw: 0,
                    sw: 0,
                    ne: 4,
                    se: 4,
                },
                PILL_BG_HOVER,
            );
        }

        let border = if cur != 0 {
            Color32::from_rgba_unmultiplied(245, 158, 11, 150)
        } else {
            BAR_BORDER
        };
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        p.line_segment(
            [
                pos2(minus_rect.right(), rect.top() + 3.0),
                pos2(minus_rect.right(), rect.bottom() - 3.0),
            ],
            Stroke::new(1.0_f32, BAR_BORDER),
        );
        p.line_segment(
            [
                pos2(plus_rect.left(), rect.top() + 3.0),
                pos2(plus_rect.left(), rect.bottom() - 3.0),
            ],
            Stroke::new(1.0_f32, BAR_BORDER),
        );

        p.text(
            minus_rect.center(),
            Align2::CENTER_CENTER,
            "−",
            FontId::proportional(13.0),
            if cur > -12 { TEXT_PRIMARY } else { LED_DIM },
        );
        p.text(
            plus_rect.center(),
            Align2::CENTER_CENTER,
            "+",
            FontId::proportional(13.0),
            if cur < 12 { TEXT_PRIMARY } else { LED_DIM },
        );

        let val_text = if cur == 0 {
            "0 st".to_owned()
        } else {
            format!("{cur:+} st")
        };
        p.text(
            center_rect.center(),
            Align2::CENTER_CENTER,
            val_text,
            FontId::monospace(10.5),
            if cur != 0 { ACCENT_AMBER } else { TEXT_PRIMARY },
        );
    }

    center_resp.on_hover_text(
        "Polyphonic Pitch Transpose (-12..+12 st)\n0 st = 0.00 ms zero-latency bypass; double-click to reset",
    );
    changed
}

fn draw_prefx_strip(ui: &mut egui::Ui, bridge: &dyn ParamBridge, pill_h: f32) -> bool {
    let cur = bridge.get_prefx();
    let choices = [
        (PreFxChoice::Off, "Off", 28.0_f32),
        (PreFxChoice::TsOverdrive, "TS", 26.0_f32),
        (PreFxChoice::TightBoost, "Boost", 40.0_f32),
    ];
    let total_w: f32 = choices.iter().map(|c| c.2).sum();
    let (seg_rect, _) = ui.allocate_exact_size(vec2(total_w, pill_h), Sense::empty());

    if ui.is_rect_visible(seg_rect) {
        ui.painter()
            .rect_filled(seg_rect, CornerRadius::same(4), PILL_BG);
    }

    let mut changed = false;
    let mut x = seg_rect.left();
    for (idx, &(choice, label, w)) in choices.iter().enumerate() {
        let r = Rect::from_min_size(pos2(x, seg_rect.top()), vec2(w, seg_rect.height()));
        x += w;
        let resp = ui
            .interact(r, ui.id().with(("prefx_seg", idx)), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        let selected = cur == choice;

        if ui.is_rect_visible(r) {
            let p = ui.painter();
            let cr = match idx {
                0 => CornerRadius {
                    nw: 4,
                    sw: 4,
                    ne: 0,
                    se: 0,
                },
                2 => CornerRadius {
                    nw: 0,
                    sw: 0,
                    ne: 4,
                    se: 4,
                },
                _ => CornerRadius::ZERO,
            };
            if selected {
                p.rect_filled(
                    r,
                    cr,
                    if choice == PreFxChoice::Off {
                        Color32::from_rgb(0x30, 0x36, 0x47)
                    } else {
                        ACCENT_AMBER
                    },
                );
            } else if resp.hovered() {
                p.rect_filled(r, cr, PILL_BG_HOVER);
            }
            if idx > 0 {
                p.line_segment(
                    [pos2(r.left(), r.top() + 3.0), pos2(r.left(), r.bottom() - 3.0)],
                    Stroke::new(1.0_f32, BAR_BORDER),
                );
            }
            let text_col = if selected && choice != PreFxChoice::Off {
                Color32::from_rgb(16, 18, 24)
            } else if selected {
                TEXT_PRIMARY
            } else {
                TEXT_MUTED
            };
            p.text(
                r.center(),
                Align2::CENTER_CENTER,
                label,
                FontId::proportional(10.5),
                text_col,
            );
        }

        if resp
            .on_hover_text("Pre-FX Stompbox: Off / Tube Screamer Overdrive / Clean Tight Boost")
            .clicked()
            && !selected
        {
            bridge.set_prefx(choice);
            changed = true;
        }
    }

    if ui.is_rect_visible(seg_rect) {
        ui.painter().rect_stroke(
            seg_rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, BAR_BORDER),
            StrokeKind::Inside,
        );
    }

    let drv_resp = draw_compact_float_drag(
        ui,
        "bar_prefx_drive",
        "DRV",
        FloatParamId::PreFxDrive,
        bridge,
        64.0,
        pill_h,
        "Pre-FX Drive (0..100%) — Drag vertically, Shift for fine, Double-click to reset",
        cur == PreFxChoice::Off,
    );
    changed || drv_resp.dragged() || drv_resp.changed()
}

fn draw_quality_pill(ui: &mut egui::Ui, bridge: &dyn ParamBridge, pill_h: f32) -> bool {
    let is_full = bridge.get_quality() == QualityChoice::Full;
    let (label, fill) = if is_full {
        ("A2-Full", ACCENT_AMBER)
    } else {
        ("A2-Lite", ACCENT_CYAN)
    };
    let btn = egui::Button::new(
        RichText::new(label)
            .size(10.5)
            .strong()
            .color(Color32::from_rgb(16, 18, 24)),
    )
    .fill(fill)
    .stroke(Stroke::new(1.0_f32, fill))
    .corner_radius(CornerRadius::same(4))
    .min_size(vec2(56.0, pill_h));

    if ui
        .add(btn)
        .on_hover_text(
            "Slimmable NAM A2+ Quality\nA2-Full: 8ch Studio (~2.5% CPU)  |  A2-Lite: 3ch Ultra-Low CPU (~0.9% CPU)",
        )
        .clicked()
    {
        let next = if is_full {
            QualityChoice::Lite
        } else {
            QualityChoice::Full
        };
        bridge.set_quality(next);
        return true;
    }
    false
}

fn draw_pdc_readout(ui: &mut egui::Ui, telemetry: &UiTelemetry, pill_h: f32) {
    let lat_smp = telemetry.latency_samples.load(Ordering::Relaxed);
    let sr = telemetry.sample_rate();
    let lat_ms = (lat_smp as f32) * 1000.0 / sr;
    let accent = if lat_smp <= 8 {
        LED_GREEN
    } else {
        ACCENT_AMBER
    };

    let (rect, resp) = ui.allocate_exact_size(vec2(76.0, pill_h), Sense::hover());
    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), PILL_BG);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, BAR_BORDER),
            StrokeKind::Inside,
        );
        p.text(
            rect.center(),
            Align2::CENTER_CENTER,
            format!("PDC {lat_ms:.2}ms"),
            FontId::monospace(10.0),
            accent,
        );
    }
    resp.on_hover_text(format!(
        "Plugin Delay Compensation: {lat_smp} samples ({lat_ms:.2} ms @ {:.0} Hz)",
        sr
    ));
}

fn draw_compact_dual_meters(ui: &mut egui::Ui, in_peak: f32, out_peak: f32, height: f32) {
    let (rect, resp) = ui.allocate_exact_size(vec2(106.0, height), Sense::hover());

    let in_db = linear_to_dbfs(in_peak);
    let out_db = linear_to_dbfs(out_peak);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        p.rect_filled(rect, CornerRadius::same(4), PILL_BG);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, BAR_BORDER),
            StrokeKind::Inside,
        );

        let top_bar = Rect::from_min_max(
            pos2(rect.left() + 26.0, rect.top() + 4.0),
            pos2(rect.right() - 5.0, rect.center().y - 1.5),
        );
        let bot_bar = Rect::from_min_max(
            pos2(rect.left() + 26.0, rect.center().y + 1.5),
            pos2(rect.right() - 5.0, rect.bottom() - 4.0),
        );

        p.text(
            pos2(rect.left() + 4.5, top_bar.center().y),
            Align2::LEFT_CENTER,
            "IN",
            FontId::monospace(8.5),
            TEXT_MUTED,
        );
        p.text(
            pos2(rect.left() + 4.5, bot_bar.center().y),
            Align2::LEFT_CENTER,
            "OUT",
            FontId::monospace(8.5),
            TEXT_MUTED,
        );

        paint_segmented_meter_bar(p, top_bar, in_db);
        paint_segmented_meter_bar(p, bot_bar, out_db);
    }

    resp.on_hover_text(format!(
        "Peak Level Meters\nIN:  {}\nOUT: {}",
        format_db_readout(in_db),
        format_db_readout(out_db),
    ));
}

#[inline]
pub(crate) fn linear_to_dbfs(peak_lin: f32) -> f32 {
    if peak_lin > 1e-5 {
        20.0 * peak_lin.log10()
    } else {
        -60.0
    }
}

fn format_db_readout(db: f32) -> String {
    if db <= -59.5 {
        "-inf dBFS".to_owned()
    } else {
        format!("{db:+5.1} dBFS")
    }
}

pub(crate) fn paint_segmented_meter_bar(painter: &egui::Painter, bar: Rect, db: f32) {
    painter.rect_filled(bar, CornerRadius::same(1), Color32::from_rgb(10, 12, 16));
    let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    if norm <= 0.002 {
        return;
    }

    let w = bar.width();
    let g_end = norm.min(0.8);
    if g_end > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(bar.min, vec2(w * g_end, bar.height())),
            CornerRadius::same(1),
            LED_GREEN,
        );
    }
    if norm > 0.8 {
        let a_end = norm.min(0.95);
        painter.rect_filled(
            Rect::from_min_size(
                pos2(bar.left() + w * 0.8, bar.top()),
                vec2(w * (a_end - 0.8), bar.height()),
            ),
            CornerRadius::ZERO,
            ACCENT_AMBER,
        );
    }
    if norm > 0.95 {
        painter.rect_filled(
            Rect::from_min_size(
                pos2(bar.left() + w * 0.95, bar.top()),
                vec2(w * (norm - 0.95), bar.height()),
            ),
            CornerRadius::ZERO,
            LED_RED,
        );
    }
}

// ============================================================================
// 5. Minimalist White Vector Cab-Cloth Selector Bar + Studio Extras / Presets Drawer
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub fn draw_cab_selector_overlay(
    ui: &mut egui::Ui,
    available: Rect,
    origin: Pos2,
    scale: f32,
    layout: &AmpLayoutSpec,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    state: &mut RigUiState,
    touch_mode: bool,
    safe: SafeAreaInsets,
) -> bool {
    let center_x = origin.x + CANVAS_WIDTH * 0.5 * scale;
    let raw_bar_center_y = origin.y + layout.cab_bar_y * scale;
    let raw_half_h = (30.0 + 12.0 + 12.0) * 0.5 * scale;
    let bottom_pad = if touch_mode {
        safe.bottom.clamp(4.0, 12.0)
    } else {
        4.0
    };
    let max_bar_bottom = available.bottom() - bottom_pad;
    let needs_bottom_clamp = raw_bar_center_y + raw_half_h > max_bar_bottom;

    // On widescreen full-bleed (Xiaomi 14 20:9), use a sleek compact bar scale nestled cleanly
    // across the dark cabinet strip right below the amp head chassis (never clipping off bottom!).
    let bar_scale = if needs_bottom_clamp {
        (scale * 0.84).clamp(0.56, 0.78)
    } else {
        scale
    };

    let amp_w = 48.0 * bar_scale;
    let amp_h = 30.0 * bar_scale;
    let cab_w = 42.0 * bar_scale;
    let cab_h = 30.0 * bar_scale;
    let byp_w = 34.0 * bar_scale;
    let extras_w = 112.0 * bar_scale;
    let label_h = 12.0 * bar_scale;
    let item_h = amp_h + label_h;
    let gap = 10.0 * bar_scale;
    let div_gap = 14.0 * bar_scale;

    let total_w = 4.0 * amp_w
        + 3.0 * gap
        + div_gap
        + 2.0 * cab_w
        + gap
        + byp_w
        + gap
        + div_gap
        + extras_w;

    let pad_x = 14.0 * bar_scale;
    let pad_y = 5.5 * bar_scale;
    let bar_h = item_h + pad_y * 2.0;
    let bar_center_y = if needs_bottom_clamp {
        (max_bar_bottom - bar_h * 0.5).max(available.top() + bar_h * 0.5 + 4.0)
    } else {
        raw_bar_center_y
    };
    let bar_rect = Rect::from_center_size(
        pos2(center_x, bar_center_y),
        vec2(total_w + pad_x * 2.0, bar_h),
    );
    let scale = bar_scale;

    let painter = ui.painter();
    painter.rect_filled(
        bar_rect,
        CornerRadius::same((8.0 * scale).round().clamp(4.0, 12.0) as u8),
        Color32::from_rgba_unmultiplied(10, 12, 16, 132),
    );
    painter.rect_stroke(
        bar_rect,
        CornerRadius::same((8.0 * scale).round().clamp(4.0, 12.0) as u8),
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(244, 246, 250, 28)),
        StrokeKind::Inside,
    );

    let mut changed = false;
    let mut x = bar_rect.left() + pad_x;
    let item_top = bar_rect.top() + pad_y;

    let current_amp = bridge.get_amp();
    let amps = [
        (AmpChoice::Clean, "CLEAN", "Clean (Fender) — Glassy boutique clean"),
        (AmpChoice::Crunch, "CRUNCH", "Crunch (Marshall) — Dynamic British Plexi grind"),
        (AmpChoice::Rhythm, "RHYTHM", "Rhythm (Modern) — Tight modern high-gain"),
        (AmpChoice::Lead, "LEAD", "Lead (Liquid) — Singing harmonic sustain"),
    ];

    for (idx, &(choice, short_label, tip)) in amps.iter().enumerate() {
        let hit_rect = Rect::from_min_size(pos2(x, item_top), vec2(amp_w, item_h));
        let icon_rect = Rect::from_min_size(pos2(x, item_top), vec2(amp_w, amp_h));
        x += amp_w + gap;

        let resp = ui
            .interact(hit_rect, ui.id().with(("vec_amp_head", idx)), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        let selected = current_amp == choice;

        if ui.is_rect_visible(hit_rect) {
            paint_amp_head_vector(ui.painter(), icon_rect, choice, selected, resp.hovered(), scale);
            paint_vector_micro_label(
                ui.painter(),
                pos2(hit_rect.center().x, icon_rect.bottom() + 6.5 * scale),
                short_label,
                selected,
                resp.hovered(),
                scale,
            );
        }

        if resp.clicked() && !selected {
            bridge.set_amp(choice);
            changed = true;
        }
        if !touch_mode && resp.hovered() {
            draw_floating_value_pill(ui, ui.id().with(("vec_amp_tip", idx)), hit_rect, tip);
        }
    }

    x -= gap;
    let div1_x = x + div_gap * 0.5;
    painter.line_segment(
        [
            pos2(div1_x, bar_rect.top() + 8.0 * scale),
            pos2(div1_x, bar_rect.bottom() - 8.0 * scale),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(244, 246, 250, 48)),
    );
    x += div_gap;

    let current_cab = bridge.get_cab();
    let cab_bypassed = bridge.get_bool(BoolParamId::CabBypass);
    let cabs = [
        (CabChoice::Modern4x12, "4×12", "Modern 4×12 Living Cab (0-smp 8192 NUPC)"),
        (CabChoice::Open2x12, "2×12", "Open 2×12 Living Cab (0-smp 8192 NUPC)"),
    ];

    for (idx, &(choice, short_label, tip)) in cabs.iter().enumerate() {
        let hit_rect = Rect::from_min_size(pos2(x, item_top), vec2(cab_w, item_h));
        let icon_rect = Rect::from_min_size(pos2(x, item_top), vec2(cab_w, cab_h));
        x += cab_w + gap;

        let resp = ui
            .interact(hit_rect, ui.id().with(("vec_cab", idx)), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);
        let selected = current_cab == choice && !cab_bypassed;

        if ui.is_rect_visible(hit_rect) {
            paint_cab_vector(
                ui.painter(),
                icon_rect,
                choice,
                selected,
                cab_bypassed,
                resp.hovered(),
                scale,
            );
            paint_vector_micro_label(
                ui.painter(),
                pos2(hit_rect.center().x, icon_rect.bottom() + 6.5 * scale),
                short_label,
                selected,
                resp.hovered(),
                scale,
            );
        }

        if resp.clicked() {
            if cab_bypassed {
                bridge.set_bool(BoolParamId::CabBypass, false);
            }
            if current_cab != choice {
                bridge.set_cab(choice);
            }
            changed = true;
        }
        if !touch_mode && resp.hovered() {
            draw_floating_value_pill(ui, ui.id().with(("vec_cab_tip", idx)), hit_rect, tip);
        }
    }

    // Cab Bypass toggle
    {
        let hit_rect = Rect::from_min_size(pos2(x, item_top), vec2(byp_w, item_h));
        let icon_rect = Rect::from_min_size(pos2(x, item_top), vec2(byp_w, cab_h));
        x += byp_w + gap;

        let resp = ui
            .interact(hit_rect, ui.id().with("vec_cab_bypass"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);

        if ui.is_rect_visible(hit_rect) {
            paint_cab_bypass_vector(ui.painter(), icon_rect, cab_bypassed, resp.hovered(), scale);
            paint_vector_micro_label(
                ui.painter(),
                pos2(hit_rect.center().x, icon_rect.bottom() + 6.5 * scale),
                if cab_bypassed { "BYP" } else { "CAB" },
                cab_bypassed,
                resp.hovered(),
                scale,
            );
        }

        if resp.clicked() {
            bridge.set_bool(BoolParamId::CabBypass, !cab_bypassed);
            changed = true;
        }
        if !touch_mode && resp.hovered() {
            let tip = if cab_bypassed {
                "Cabinet IR: BYPASSED — Click to engage Living Cab"
            } else {
                "Cabinet IR: ACTIVE — Click to bypass cab for external IR loader"
            };
            draw_floating_value_pill(ui, ui.id().with("vec_byp_tip"), hit_rect, tip);
        }
    }

    x -= gap;
    let div2_x = x + div_gap * 0.5;
    painter.line_segment(
        [
            pos2(div2_x, bar_rect.top() + 8.0 * scale),
            pos2(div2_x, bar_rect.bottom() - 8.0 * scale),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(244, 246, 250, 48)),
    );
    x += div_gap;

    // STUDIO EXTRAS & PRESETS toggle button
    {
        let btn_rect = Rect::from_min_size(
            pos2(x, bar_rect.center().y - 14.0 * scale),
            vec2(extras_w, 28.0 * scale),
        );
        let resp = ui
            .interact(btn_rect, ui.id().with("studio_extras_btn"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);

        let any_addon_active = bridge.float_plain(FloatParamId::Clarity) > 0.005
            || bridge.float_plain(FloatParamId::SpeakerDrive) > 0.005
            || bridge.float_plain(FloatParamId::ImpedanceDepth) > 0.005
            || bridge.float_plain(FloatParamId::RoomMix) > 0.005;

        if ui.is_rect_visible(btn_rect) {
            let p = ui.painter();
            let cr = CornerRadius::same((5.0 * scale).round().clamp(3.0, 8.0) as u8);
            if state.extras_open {
                p.rect_stroke(
                    btn_rect.expand(1.5 * scale),
                    cr,
                    Stroke::new(2.0 * scale, Color32::from_rgba_unmultiplied(245, 195, 110, 58)),
                    StrokeKind::Outside,
                );
            }

            let fill = if state.extras_open {
                Color32::from_rgba_unmultiplied(244, 246, 250, 26)
            } else if resp.hovered() {
                Color32::from_rgba_unmultiplied(244, 246, 250, 18)
            } else {
                Color32::from_rgba_unmultiplied(20, 23, 30, 150)
            };
            let fg = if state.extras_open || resp.hovered() {
                VECTOR_ACTIVE
            } else {
                VECTOR_INACTIVE
            };
            let border = if state.extras_open {
                ACCENT_AMBER
            } else if resp.hovered() {
                VECTOR_ACTIVE
            } else {
                Color32::from_rgba_unmultiplied(140, 146, 160, 140)
            };

            p.rect_filled(btn_rect, cr, fill);
            p.rect_stroke(btn_rect, cr, Stroke::new(1.1 * scale, border), StrokeKind::Inside);

            let ico_x = btn_rect.left() + 9.0 * scale;
            let ico_cy = btn_rect.center().y;
            for (i, knob_off) in [-2.5_f32, 2.0, -1.0].iter().enumerate() {
                let lx = ico_x + (i as f32) * 3.8 * scale;
                p.line_segment(
                    [
                        pos2(lx, ico_cy - 5.0 * scale),
                        pos2(lx, ico_cy + 5.0 * scale),
                    ],
                    Stroke::new(1.0 * scale, fg),
                );
                p.circle_filled(pos2(lx, ico_cy + knob_off * scale), 1.4 * scale, fg);
            }

            p.text(
                pos2(btn_rect.left() + 23.0 * scale, btn_rect.center().y),
                Align2::LEFT_CENTER,
                "STUDIO EXTRAS",
                FontId::proportional((9.5 * scale).clamp(8.0, 13.0)),
                fg,
            );
            let chev_cx = btn_rect.right() - 10.5 * scale;
            let chev_cy = btn_rect.center().y;
            let chev_hw = 3.2 * scale;
            let chev_hh = 2.0 * scale;
            let chev_stroke = Stroke::new(1.25 * scale, fg);
            if state.extras_open {
                p.line_segment(
                    [pos2(chev_cx - chev_hw, chev_cy - chev_hh), pos2(chev_cx, chev_cy + chev_hh)],
                    chev_stroke,
                );
                p.line_segment(
                    [pos2(chev_cx, chev_cy + chev_hh), pos2(chev_cx + chev_hw, chev_cy - chev_hh)],
                    chev_stroke,
                );
            } else {
                p.line_segment(
                    [pos2(chev_cx - chev_hw, chev_cy + chev_hh), pos2(chev_cx, chev_cy - chev_hh)],
                    chev_stroke,
                );
                p.line_segment(
                    [pos2(chev_cx, chev_cy - chev_hh), pos2(chev_cx + chev_hw, chev_cy + chev_hh)],
                    chev_stroke,
                );
            }

            if any_addon_active {
                p.circle_filled(
                    pos2(btn_rect.right() - 5.0 * scale, btn_rect.top() + 5.0 * scale),
                    2.4 * scale,
                    ACCENT_AMBER,
                );
            }
        }

        if resp.clicked() {
            state.extras_open = !state.extras_open;
            changed = true;
        }
        if !touch_mode && resp.hovered() {
            draw_floating_value_pill(
                ui,
                ui.id().with("extras_btn_tip"),
                btn_rect,
                "Toggle Studio Extras & Presets Drawer",
            );
        }
    }

    if state.extras_open {
        changed |= draw_studio_extras_drawer(
            ui,
            center_x,
            bar_rect.top() - 10.0 * scale,
            scale,
            bridge,
            telemetry,
            state,
            touch_mode,
            safe,
        );
    }

    changed
}

fn paint_amp_head_vector(
    painter: &egui::Painter,
    rect: Rect,
    choice: AmpChoice,
    selected: bool,
    hovered: bool,
    scale: f32,
) {
    let fg = if selected {
        VECTOR_ACTIVE
    } else if hovered {
        Color32::from_rgb(0xD4, 0xD9, 0xE4)
    } else {
        VECTOR_INACTIVE
    };
    let sw = (if selected { 1.6 } else { 1.25 }) * scale;
    let body = Rect::from_min_max(
        pos2(rect.left() + 2.0 * scale, rect.top() + 4.0 * scale),
        pos2(rect.right() - 2.0 * scale, rect.bottom() - 2.0 * scale),
    );
    let cr = CornerRadius::same((2.5 * scale).round().clamp(1.0, 5.0) as u8);

    if selected {
        painter.rect_stroke(
            body.expand(2.0 * scale),
            cr,
            Stroke::new(2.5 * scale, Color32::from_rgba_unmultiplied(245, 200, 120, 48)),
            StrokeKind::Outside,
        );
    }

    let handle_w = body.width() * 0.34;
    let handle_rect = Rect::from_min_max(
        pos2(body.center().x - handle_w * 0.5, rect.top() + 1.2 * scale),
        pos2(body.center().x + handle_w * 0.5, body.top() + 0.5 * scale),
    );
    painter.rect_stroke(
        handle_rect,
        CornerRadius::same(1),
        Stroke::new(1.1 * scale, fg),
        StrokeKind::Middle,
    );
    painter.rect_filled(
        Rect::from_min_size(
            pos2(body.left() + 4.0 * scale, body.bottom()),
            vec2(4.5 * scale, 1.8 * scale),
        ),
        CornerRadius::ZERO,
        fg,
    );
    painter.rect_filled(
        Rect::from_min_size(
            pos2(body.right() - 8.5 * scale, body.bottom()),
            vec2(4.5 * scale, 1.8 * scale),
        ),
        CornerRadius::ZERO,
        fg,
    );

    painter.rect_stroke(body, cr, Stroke::new(sw, fg), StrokeKind::Inside);

    let split_y = body.top() + body.height() * 0.62;
    let grille = Rect::from_min_max(
        pos2(body.left() + 2.5 * scale, body.top() + 2.5 * scale),
        pos2(body.right() - 2.5 * scale, split_y - 1.0 * scale),
    );
    let faceplate = Rect::from_min_max(
        pos2(body.left() + 1.5 * scale, split_y),
        pos2(body.right() - 1.5 * scale, body.bottom() - 1.5 * scale),
    );

    match choice {
        AmpChoice::Clean => {
            painter.rect_stroke(
                grille,
                CornerRadius::ZERO,
                Stroke::new(0.9 * scale, fg),
                StrokeKind::Inside,
            );
            painter.line_segment(
                [
                    pos2(grille.left() + 2.0 * scale, grille.center().y),
                    pos2(grille.right() - 2.0 * scale, grille.center().y),
                ],
                Stroke::new(
                    0.75 * scale,
                    Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 145),
                ),
            );
        }
        AmpChoice::Crunch => {
            painter.rect_stroke(
                grille,
                CornerRadius::ZERO,
                Stroke::new(0.9 * scale, fg),
                StrokeKind::Inside,
            );
            let step = 5.5 * scale;
            let mut gx = grille.left() + 2.0 * scale;
            while gx < grille.right() - 2.0 * scale {
                let x2 = (gx + grille.height()).min(grille.right() - 1.0 * scale);
                let y2 = grille.top() + (x2 - gx);
                painter.line_segment(
                    [
                        pos2(gx, grille.top() + 1.0 * scale),
                        pos2(x2, y2.min(grille.bottom() - 1.0 * scale)),
                    ],
                    Stroke::new(
                        0.8 * scale,
                        Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 170),
                    ),
                );
                gx += step;
            }
        }
        AmpChoice::Rhythm => {
            painter.rect_stroke(
                grille,
                CornerRadius::ZERO,
                Stroke::new(0.9 * scale, fg),
                StrokeKind::Inside,
            );
            let cols = 5;
            let cell_w = grille.width() / cols as f32;
            let mid_y = grille.center().y;
            for i in 0..cols {
                let x0 = grille.left() + i as f32 * cell_w;
                let xm = x0 + cell_w * 0.5;
                let x1 = x0 + cell_w;
                let top = grille.top() + 1.2 * scale;
                let bot = grille.bottom() - 1.2 * scale;
                let s = Stroke::new(0.85 * scale, fg);
                painter.line_segment([pos2(x0, mid_y), pos2(xm, top)], s);
                painter.line_segment([pos2(xm, top), pos2(x1, mid_y)], s);
                painter.line_segment([pos2(x1, mid_y), pos2(xm, bot)], s);
                painter.line_segment([pos2(xm, bot), pos2(x0, mid_y)], s);
            }
        }
        AmpChoice::Lead => {
            painter.rect_stroke(
                grille,
                CornerRadius::ZERO,
                Stroke::new(0.9 * scale, fg),
                StrokeKind::Inside,
            );
            for row in 0..3 {
                let ry = grille.top() + grille.height() * (0.25 + 0.25 * row as f32);
                painter.line_segment(
                    [
                        pos2(grille.left() + 3.0 * scale, ry),
                        pos2(grille.right() - 3.0 * scale, ry),
                    ],
                    Stroke::new(1.0 * scale, fg),
                );
            }
        }
    }

    if selected {
        painter.rect_filled(faceplate, CornerRadius::ZERO, fg);
        let num_dots = 6;
        let dx = faceplate.width() / (num_dots as f32 + 1.0);
        for i in 1..=num_dots {
            painter.circle_filled(
                pos2(faceplate.left() + dx * i as f32, faceplate.center().y),
                1.05 * scale,
                BAR_BG,
            );
        }
    } else {
        painter.line_segment(
            [pos2(body.left(), split_y), pos2(body.right(), split_y)],
            Stroke::new(0.95 * scale, fg),
        );
        let num_dots = 5;
        let dx = faceplate.width() / (num_dots as f32 + 1.0);
        for i in 1..=num_dots {
            painter.circle_filled(
                pos2(faceplate.left() + dx * i as f32, faceplate.center().y),
                0.9 * scale,
                fg,
            );
        }
    }
}

fn paint_cab_vector(
    painter: &egui::Painter,
    rect: Rect,
    choice: CabChoice,
    selected: bool,
    bypassed: bool,
    hovered: bool,
    scale: f32,
) {
    let fg = if selected {
        VECTOR_ACTIVE
    } else if bypassed {
        Color32::from_rgba_unmultiplied(140, 146, 160, 115)
    } else if hovered {
        Color32::from_rgb(0xD4, 0xD9, 0xE4)
    } else {
        VECTOR_INACTIVE
    };

    let body = match choice {
        CabChoice::Modern4x12 => Rect::from_min_max(
            pos2(rect.left() + 4.0 * scale, rect.top() + 2.0 * scale),
            pos2(rect.right() - 4.0 * scale, rect.bottom() - 1.5 * scale),
        ),
        CabChoice::Open2x12 => Rect::from_min_max(
            pos2(rect.left() + 2.0 * scale, rect.top() + 7.0 * scale),
            pos2(rect.right() - 2.0 * scale, rect.bottom() - 1.5 * scale),
        ),
    };
    let cr = CornerRadius::same((2.5 * scale).round().clamp(1.0, 5.0) as u8);

    if selected {
        painter.rect_stroke(
            body.expand(2.0 * scale),
            cr,
            Stroke::new(2.5 * scale, Color32::from_rgba_unmultiplied(245, 200, 120, 48)),
            StrokeKind::Outside,
        );
        painter.rect_filled(body, cr, fg);
    } else {
        painter.rect_stroke(body, cr, Stroke::new(1.3 * scale, fg), StrokeKind::Inside);
    }

    let cone_col = if selected { BAR_BG } else { fg };
    let cone_stroke = Stroke::new((if selected { 1.4 } else { 1.15 }) * scale, cone_col);

    match choice {
        CabChoice::Modern4x12 => {
            let r = (body.height() * 0.19).min(body.width() * 0.19);
            let xs = [
                body.left() + body.width() * 0.30,
                body.left() + body.width() * 0.70,
            ];
            let ys = [
                body.top() + body.height() * 0.30,
                body.top() + body.height() * 0.70,
            ];
            for &cy in &ys {
                for &cx in &xs {
                    let c = pos2(cx, cy);
                    painter.circle_stroke(c, r, cone_stroke);
                    painter.circle_filled(c, (r * 0.28).max(1.0), cone_col);
                }
            }
        }
        CabChoice::Open2x12 => {
            let r = (body.height() * 0.32).min(body.width() * 0.21);
            let cy = body.center().y;
            for &cx in &[
                body.left() + body.width() * 0.29,
                body.left() + body.width() * 0.71,
            ] {
                let c = pos2(cx, cy);
                painter.circle_stroke(c, r, cone_stroke);
                painter.circle_filled(c, (r * 0.28).max(1.0), cone_col);
            }
        }
    }
}

fn paint_cab_bypass_vector(
    painter: &egui::Painter,
    rect: Rect,
    bypassed: bool,
    hovered: bool,
    scale: f32,
) {
    let center = rect.center();
    let r = 9.5 * scale;
    let col = if bypassed {
        LED_RED
    } else if hovered {
        VECTOR_ACTIVE
    } else {
        VECTOR_INACTIVE
    };

    if bypassed {
        painter.circle_stroke(
            center,
            r + 2.0 * scale,
            Stroke::new(2.0 * scale, Color32::from_rgba_unmultiplied(239, 68, 68, 55)),
        );
    }

    painter.circle_stroke(center, r, Stroke::new(1.3 * scale, col));
    painter.circle_filled(center, 2.4 * scale, col);

    if bypassed {
        let d = r * 0.88;
        painter.line_segment(
            [
                pos2(center.x - d, center.y + d),
                pos2(center.x + d, center.y - d),
            ],
            Stroke::new(1.8 * scale, LED_RED),
        );
    } else {
        painter.circle_filled(
            pos2(center.x + r * 0.78, center.y - r * 0.78),
            2.2 * scale,
            LED_GREEN,
        );
    }
}

fn paint_vector_micro_label(
    painter: &egui::Painter,
    pos: Pos2,
    text: &str,
    active: bool,
    hovered: bool,
    scale: f32,
) {
    let col = if active {
        VECTOR_ACTIVE
    } else if hovered {
        Color32::from_rgb(0xD4, 0xD9, 0xE4)
    } else {
        VECTOR_INACTIVE
    };
    painter.text(
        pos,
        Align2::CENTER_CENTER,
        text,
        FontId::proportional((8.5 * scale).clamp(7.5, 11.5)),
        col,
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_studio_extras_drawer(
    ui: &egui::Ui,
    center_x: f32,
    bottom_y: f32,
    scale: f32,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    state: &mut RigUiState,
    touch_mode: bool,
    safe: SafeAreaInsets,
) -> bool {
    let screen = safe_screen_rect(ui.ctx(), safe).shrink(8.0);
    let drawer_w = (560.0 * scale).clamp(340.0, (screen.width() - 12.0).clamp(320.0, 640.0));
    let max_drawer_h = (screen.height() - TOUCH_TOP_BAR_HEIGHT - 44.0).max(180.0);
    let mut changed = false;

    egui::Area::new(ui.id().with("studio_extras_drawer"))
        .order(Order::Foreground)
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(pos2(center_x, bottom_y))
        .constrain_to(screen)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 18, 24, 240))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(14, 10))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(245, 158, 11, 130),
                ))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 4],
                    blur: 14,
                    spread: 2,
                    color: Color32::from_black_alpha(150),
                })
                .show(ui, |ui| {
                    ui.set_width(drawer_w);
                    ui.spacing_mut().item_spacing = vec2(12.0, 7.0);

                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("STUDIO EXTRAS & PRESETS")
                                .size(11.0)
                                .strong()
                                .color(ACCENT_AMBER),
                        );
                        ui.label(
                            RichText::new("·  Power Amp, HD Clarity & Living Cab v3")
                                .size(10.5)
                                .color(TEXT_MUTED),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                RichText::new("×").size(14.0).color(TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .min_size(vec2(26.0, 26.0));
                            if ui.add(close_btn).on_hover_text("Close Studio Extras").clicked() {
                                state.extras_open = false;
                                changed = true;
                            }
                        });
                    });

                    let (sep_rect, _) = ui.allocate_exact_size(vec2(drawer_w, 1.0), Sense::hover());
                    ui.painter().line_segment(
                        [sep_rect.left_center(), sep_rect.right_center()],
                        Stroke::new(1.0_f32, BAR_BORDER),
                    );

                    egui::ScrollArea::vertical()
                        .id_salt("studio_extras_scroll")
                        .max_height(max_drawer_h)
                        .auto_shrink([false, true])
                        .show(ui, |ui| {
                            // Touch-mode overflow strip (Input Gain, Auto-Hum, Pre-FX mode/drive)
                            if touch_mode {
                                ui.horizontal_wrapped(|ui| {
                                    ui.spacing_mut().item_spacing = vec2(6.0, 6.0);
                                    let in_r = draw_compact_float_drag(
                                        ui,
                                        "touch_input_gain",
                                        "IN",
                                        FloatParamId::InputGainDb,
                                        bridge,
                                        86.0,
                                        28.0,
                                        "Input Gain (-12..+12 dB)",
                                        false,
                                    );
                                    changed |= in_r.dragged() || in_r.changed();
                                    changed |= draw_auto_hum_pill(ui, bridge, telemetry, 28.0);
                                    changed |= draw_prefx_strip(ui, bridge, 28.0);
                                });
                            }

                            // 2-column boutique horizontal slider grid
                            ui.columns(2, |cols| {
                                cols[0].spacing_mut().item_spacing.y = 7.0;
                                cols[1].spacing_mut().item_spacing.y = 7.0;

                                changed |= draw_drawer_slider(
                                    &mut cols[0],
                                    "drawer_tight",
                                    "Tight",
                                    FloatParamId::Tight,
                                    bridge,
                                    "Pre-amp low-end tightening filter",
                                    touch_mode,
                                );
                                changed |= draw_drawer_slider(
                                    &mut cols[0],
                                    "drawer_clarity",
                                    "HD Clarity",
                                    FloatParamId::Clarity,
                                    bridge,
                                    "Studio HD Clarity high-harmonic sheen (0% = Pure Dry)",
                                    touch_mode,
                                );
                                changed |= draw_drawer_slider(
                                    &mut cols[0],
                                    "drawer_room",
                                    "Room",
                                    FloatParamId::RoomMix,
                                    bridge,
                                    "True-Stereo Studio Room ambience mix (0% = Pure Dry)",
                                    touch_mode,
                                );

                                changed |= draw_drawer_slider(
                                    &mut cols[1],
                                    "drawer_spk_dyn",
                                    "Speaker Dyn",
                                    FloatParamId::SpeakerDrive,
                                    bridge,
                                    "Klippel speaker cone compression & excursion drive",
                                    touch_mode,
                                );
                                changed |= draw_drawer_slider(
                                    &mut cols[1],
                                    "drawer_impedance",
                                    "Impedance",
                                    FloatParamId::ImpedanceDepth,
                                    bridge,
                                    "Reactive tube power-amp ↔ speaker impedance interaction",
                                    touch_mode,
                                );
                            });

                            // Quick Factory & User Presets bar
                            let (sep2, _) = ui.allocate_exact_size(vec2(drawer_w - 8.0, 1.0), Sense::empty());
                            ui.painter().line_segment(
                                [sep2.left_center(), sep2.right_center()],
                                Stroke::new(1.0_f32, BAR_BORDER),
                            );

                            let preset_btn_h = if touch_mode { 28.0 } else { 22.0 };
                            ui.horizontal_wrapped(|ui| {
                                ui.spacing_mut().item_spacing = vec2(5.0, 4.0);
                                ui.label(
                                    RichText::new("PRESETS")
                                        .size(9.5)
                                        .strong()
                                        .color(TEXT_MUTED),
                                );
                                for preset in &state.factory_presets {
                                    let short = preset
                                        .name
                                        .strip_prefix("Factory: ")
                                        .unwrap_or(&preset.name);
                                    let btn = egui::Button::new(
                                        RichText::new(short).size(10.0).color(TEXT_PRIMARY),
                                    )
                                    .fill(PILL_BG)
                                    .stroke(Stroke::new(1.0_f32, BAR_BORDER))
                                    .corner_radius(CornerRadius::same(4))
                                    .min_size(vec2(48.0, preset_btn_h));
                                    if ui.add(btn).clicked() {
                                        preset.apply_to_bridge(bridge);
                                        state.preset_status = Some(format!("Loaded '{}'", preset.name));
                                        changed = true;
                                    }
                                }
                                for (_, preset) in &state.user_presets {
                                    let btn = egui::Button::new(
                                        RichText::new(&preset.name).size(10.0).color(ACCENT_AMBER),
                                    )
                                    .fill(PILL_BG)
                                    .stroke(Stroke::new(
                                        1.0_f32,
                                        Color32::from_rgba_unmultiplied(245, 158, 11, 110),
                                    ))
                                    .corner_radius(CornerRadius::same(4))
                                    .min_size(vec2(48.0, preset_btn_h));
                                    if ui.add(btn).clicked() {
                                        preset.apply_to_bridge(bridge);
                                        state.preset_status = Some(format!("Loaded '{}'", preset.name));
                                        changed = true;
                                    }
                                }
                            });

                            ui.horizontal(|ui| {
                                ui.add(
                                    egui::TextEdit::singleline(&mut state.preset_name_draft)
                                        .desired_width(160.0)
                                        .hint_text("Preset name..."),
                                );
                                let save_btn = egui::Button::new(
                                    RichText::new("Save Preset")
                                        .size(10.0)
                                        .strong()
                                        .color(Color32::from_rgb(16, 18, 24)),
                                )
                                .fill(ACCENT_AMBER)
                                .corner_radius(CornerRadius::same(4))
                                .min_size(vec2(78.0, preset_btn_h));
                                if ui.add(save_btn).clicked() {
                                    let name = state.preset_name_draft.trim().to_owned();
                                    if !name.is_empty() {
                                        let preset = RigPreset::from_bridge(name.clone(), bridge);
                                        let filename = format!(
                                            "{}.json",
                                            rig_state::preset::sanitize_preset_filename(&name)
                                        );
                                        let path = presets_dir().join(filename);
                                        match save_preset_to_path(&path, &preset) {
                                            Ok(()) => {
                                                state.refresh_user_presets();
                                                state.preset_status = Some(format!("Saved '{name}'"));
                                            }
                                            Err(e) => {
                                                state.preset_status = Some(format!("Save failed: {e}"));
                                            }
                                        }
                                        changed = true;
                                    }
                                }
                                if let Some(msg) = &state.preset_status {
                                    ui.label(RichText::new(msg).size(9.5).color(TEXT_MUTED));
                                }
                            });
                        });
                });
        });

    changed
}

fn draw_drawer_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    label: &str,
    param_id: FloatParamId,
    bridge: &dyn ParamBridge,
    tooltip: &str,
    touch_mode: bool,
) -> bool {
    let mut changed = false;
    let slider_h = if touch_mode { 28.0 } else { 22.0 };
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;

        let (lbl_rect, _) = ui.allocate_exact_size(vec2(76.0, slider_h), Sense::empty());
        ui.painter().text(
            pos2(lbl_rect.left(), lbl_rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.0),
            TEXT_MUTED,
        );

        let track_w = (ui.available_width() - 44.0).max(72.0);
        let (track_rect, mut resp) =
            ui.allocate_exact_size(vec2(track_w, slider_h), Sense::click_and_drag());
        let drag_mem_id = ui.id().with(("drawer_slider", id_salt));

        if resp.dragged() {
            resp = resp.on_hover_cursor(CursorIcon::Grabbing);
        } else if resp.hovered() {
            resp = resp.on_hover_cursor(CursorIcon::PointingHand);
        }

        let (shift, ctrl_or_cmd, scroll_y) = ui.input(|i| {
            (
                i.modifiers.shift,
                i.modifiers.ctrl || i.modifiers.command,
                if resp.hovered() {
                    i.raw_scroll_delta.y
                } else {
                    0.0
                },
            )
        });

        if resp.drag_started() {
            bridge.begin_float(param_id);
            let start = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, start));
        }

        if resp.dragged() {
            if shift {
                let dx = resp.drag_delta().x;
                if dx != 0.0 {
                    let cur = ui
                        .memory(|m| m.data.get_temp::<f32>(drag_mem_id))
                        .unwrap_or_else(|| bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0));
                    let next = (cur + dx / KNOB_FINE_SWEEP_PX).clamp(0.0, 1.0);
                    ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
                    bridge.set_float_norm(param_id, next);
                    resp.mark_changed();
                }
            } else if let Some(pos) = resp.interact_pointer_pos() {
                let next =
                    ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
                bridge.set_float_norm(param_id, next);
                resp.mark_changed();
            }
            changed = true;
        }

        if resp.drag_stopped() {
            bridge.end_float(param_id);
            ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
        }

        if !resp.dragged()
            && !resp.drag_started()
            && !resp.drag_stopped()
            && (resp.double_clicked() || (resp.clicked() && ctrl_or_cmd))
        {
            let def = bridge.float_default_norm(param_id);
            bridge.begin_float(param_id);
            bridge.set_float_norm(param_id, def);
            bridge.end_float(param_id);
            resp.mark_changed();
            changed = true;
        } else if !resp.dragged() && !resp.drag_started() && !resp.drag_stopped() && resp.clicked()
        {
            if let Some(pos) = resp.interact_pointer_pos() {
                let next =
                    ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                bridge.begin_float(param_id);
                bridge.set_float_norm(param_id, next);
                bridge.end_float(param_id);
                resp.mark_changed();
                changed = true;
            }
        }

        if resp.hovered() && !resp.dragged() && scroll_y.abs() > 0.0 {
            let step = if shift {
                KNOB_WHEEL_FINE_STEP
            } else {
                KNOB_WHEEL_STEP
            };
            let cur = bridge.float_unmodulated_norm(param_id).clamp(0.0, 1.0);
            let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
            bridge.begin_float(param_id);
            bridge.set_float_norm(param_id, next);
            bridge.end_float(param_id);
            resp.mark_changed();
            changed = true;
        }

        if ui.is_rect_visible(track_rect) {
            let p = ui.painter();
            let norm = bridge.float_norm(param_id).clamp(0.0, 1.0);
            let rail = Rect::from_center_size(track_rect.center(), vec2(track_rect.width(), 5.0));
            p.rect_filled(rail, CornerRadius::same(2), Color32::from_rgb(28, 32, 44));
            if norm > 0.002 {
                let fill = Rect::from_min_size(rail.min, vec2(rail.width() * norm, rail.height()));
                p.rect_filled(fill, CornerRadius::same(2), ACCENT_AMBER);
            }
            p.rect_stroke(
                rail,
                CornerRadius::same(2),
                Stroke::new(1.0_f32, BAR_BORDER),
                StrokeKind::Inside,
            );

            let thumb_x = rail.left() + rail.width() * norm;
            let thumb_r = if touch_mode {
                if resp.dragged() { 8.5 } else { 7.5 }
            } else if resp.hovered() || resp.dragged() {
                6.0
            } else {
                5.0
            };
            p.circle_filled(pos2(thumb_x, rail.center().y), thumb_r, VECTOR_ACTIVE);
            p.circle_stroke(
                pos2(thumb_x, rail.center().y),
                thumb_r,
                Stroke::new(1.2_f32, ACCENT_AMBER),
            );
        }

        resp.on_hover_text(tooltip);

        let (val_rect, _) = ui.allocate_exact_size(vec2(34.0, 22.0), Sense::empty());
        ui.painter().text(
            pos2(val_rect.right(), val_rect.center().y),
            Align2::RIGHT_CENTER,
            format!("{:.0}%", (bridge.float_plain(param_id) * 100.0).round()),
            FontId::monospace(10.5),
            TEXT_PRIMARY,
        );
    });
    changed
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn make_test_rgba_png(width: u32, height: u32) -> Vec<u8> {
        let mut img = image::RgbaImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let r = ((x * 50) % 256) as u8;
                let g = ((y * 70) % 256) as u8;
                let b = (((x + y) * 35) % 256) as u8;
                let a = if (x + y) % 2 == 0 { 255 } else { 128 };
                img.put_pixel(x, y, image::Rgba([r, g, b, a]));
            }
        }
        let mut png_bytes = Vec::new();
        image::DynamicImage::ImageRgba8(img)
            .write_to(&mut Cursor::new(&mut png_bytes), image::ImageFormat::Png)
            .expect("encode programmatic test PNG");
        png_bytes
    }

    #[test]
    fn test_programmatic_rgba_png_decode_and_gpu_texture_load() {
        let png_bytes = make_test_rgba_png(4, 3);
        let color_img = decode_png_rgba(&png_bytes).expect("decode valid RGBA PNG");
        assert_eq!(color_img.size, [4, 3]);
        assert_eq!(color_img.pixels.len(), 12);
        assert_eq!(
            color_img.pixels[0],
            Color32::from_rgba_unmultiplied(0, 0, 0, 255)
        );
        assert_eq!(
            color_img.pixels[1],
            Color32::from_rgba_unmultiplied(50, 0, 35, 128)
        );

        let ctx = egui::Context::default();
        let tex = load_png_texture(&ctx, "test_rgba_4x3", &png_bytes);
        assert_eq!(tex.size(), [4, 3]);
        assert!(decode_png_rgba(b"not a png").is_err());
    }

    #[test]
    fn test_atlas_8x8_and_filmstrip_uv_bounds() {
        const FRAMES: usize = 61;
        assert_eq!(filmstrip_frame_index(0.0, FRAMES), 0);
        assert_eq!(filmstrip_frame_index(0.5, FRAMES), 30);
        assert_eq!(filmstrip_frame_index(1.0, FRAMES), 60);
        assert_eq!(filmstrip_frame_index(-0.5, FRAMES), 0);
        assert_eq!(filmstrip_frame_index(1.75, FRAMES), 60);
        assert_eq!(filmstrip_frame_index(f32::NAN, FRAMES), 0);

        // Verify every frame in the 8x8 atlas lands strictly inside its 1/8 x 1/8 cell
        for frame in 0..FRAMES {
            let uv = atlas_uv_rect(frame, 8, 8);
            let col = (frame % 8) as f32;
            let row = (frame / 8) as f32;
            assert!((uv.min.x - col / 8.0).abs() < 1e-6);
            assert!((uv.max.x - (col + 1.0) / 8.0).abs() < 1e-6);
            assert!((uv.min.y - row / 8.0).abs() < 1e-6);
            assert!((uv.max.y - (row + 1.0) / 8.0).abs() < 1e-6);
            assert!(uv.min.x >= 0.0 && uv.max.x <= 1.0);
            assert!(uv.min.y >= 0.0 && uv.max.y <= 1.0);
        }

        // Verify 2-frame hardware switches
        assert_eq!(
            filmstrip_uv_rect(0, 2),
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 0.5))
        );
        assert_eq!(
            filmstrip_uv_rect(1, 2),
            Rect::from_min_max(pos2(0.0, 0.5), pos2(1.0, 1.0))
        );
    }

    #[test]
    fn test_sprite_rect_scaling_and_viewport_fit() {
        let sr = SpriteRect::new(100.0, 200.0, 104.0, 104.0);
        let r1 = sr.to_egui_rect(pos2(0.0, TOP_BAR_HEIGHT), 1.0);
        assert_eq!(r1.min, pos2(100.0, 240.0));
        assert_eq!(r1.max, pos2(204.0, 344.0));

        let wide = Rect::from_min_size(pos2(0.0, 40.0), vec2(1600.0, 640.0));
        let (origin, scale, canvas_rect) = compute_canvas_viewport(wide);
        assert!((scale - 1.0).abs() < 1e-5);
        assert!((origin.x - 240.0).abs() < 1e-4);
        assert!((canvas_rect.width() - CANVAS_WIDTH).abs() < 1e-4);

        // Desktop canonical 1120x640 -> zero crop, exact 1.0 scale
        let desktop = Rect::from_min_size(pos2(0.0, 40.0), vec2(1120.0, 640.0));
        let (d_orig, d_scale, d_rect) = compute_canvas_viewport_widescreen(desktop);
        assert!((d_scale - 1.0).abs() < 1e-5);
        assert_eq!(d_orig, pos2(0.0, 40.0));
        assert_eq!(d_rect.size(), vec2(1120.0, 640.0));

        // Xiaomi 14 20:9 OLED (890x364 below 36dp top bar) -> dramatically wider full-bleed scale!
        let xiaomi14 = Rect::from_min_size(pos2(0.0, 36.0), vec2(890.0, 364.0));
        let (x_orig, x_scale, x_rect) = compute_canvas_viewport_widescreen(xiaomi14);
        assert!(x_scale > 0.70, "Xiaomi 14 scale should be > 0.70, got {x_scale}");
        assert!(x_rect.width() > 800.0, "Amp canvas should fill >90% of 890dp width, got {}", x_rect.width());
        // Verify amp head top (y=53) sits cleanly below 36dp top bar and bottom (y=483) leaves room for cab bar
        let chassis_top = x_orig.y + 53.0 * x_scale;
        let chassis_bot = x_orig.y + 483.0 * x_scale;
        assert!(chassis_top >= 36.0, "chassis top {chassis_top} must not clip into top bar");
        assert!(chassis_bot <= 362.0, "chassis bottom {chassis_bot} must leave >=38dp for cab selector bar");
    }
}
