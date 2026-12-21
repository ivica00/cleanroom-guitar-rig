//! Photorealistic Filmstrip & Skin Engine for `CleanRoom Guitar Rig v3.0` (`nih_plug_egui`).
//!
//! Provides:
//! - Zero-runtime-allocation GPU texture loading from embedded RGBA PNG bytes
//! - Resolution-independent orthographic `SpriteRect` / `AmpLayoutSpec` geometry mapping
//! - Tactile 61-frame 3D filmstrip knob widget with vertical drag, Shift 4× precision,
//!   mouse-wheel nudge, double/Ctrl-click reset, and hover-only floating value pills
//! - 2-frame hardware sprite switch widget (chrome toggle & illuminated rocker)
//! - Single-row `40 px` dark anodized top studio utility bar
//! - Minimalist white vector cab-cloth amp/cab selector bar + collapsible `Studio Extras` drawer

use crate::standalone_audio::{
    AudioDriverKind, BufferSizePref, InputChannelMode, InputStreamState, OutputStreamState,
    StandaloneAudioController,
};
use crate::{AmpChoice, CabChoice, PreFxChoice, QualityChoice, RigPluginParams, UiTelemetry};
use nih_plug::prelude::*;
use nih_plug_egui::egui::{
    self, pos2, vec2, Align2, Color32, CornerRadius, CursorIcon, FontId, LayerId, Order, Pos2,
    Rect, Response, RichText, Sense, Stroke, StrokeKind,
};
use std::sync::atomic::Ordering;
use std::sync::Arc;

/// Canonical plugin window width in logical pixels (`1120 × 680`).
pub const WINDOW_WIDTH: f32 = 1120.0;
/// Canonical plugin window height in logical pixels (`40 px` top bar + `640 px` amp/cab canvas).
pub const WINDOW_HEIGHT: f32 = 680.0;
/// Exact height of the top studio utility bar in logical pixels.
pub const TOP_BAR_HEIGHT: f32 = 40.0;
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

// --- Studio Color Palette ---
const BAR_BG: Color32 = Color32::from_rgb(0x12, 0x14, 0x1A); // #12141A
const BAR_BORDER: Color32 = Color32::from_rgb(0x2A, 0x2F, 0x3D); // #2A2F3D
const PILL_BG: Color32 = Color32::from_rgb(0x1B, 0x1E, 0x28);
const PILL_BG_HOVER: Color32 = Color32::from_rgb(0x25, 0x2A, 0x38);
const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
const ACCENT_CYAN: Color32 = Color32::from_rgb(0x38, 0xBD, 0xF8);
const LED_GREEN: Color32 = Color32::from_rgb(0x10, 0xB9, 0x81);
const LED_RED: Color32 = Color32::from_rgb(0xEF, 0x44, 0x44);
const LED_SCAN: Color32 = Color32::from_rgb(0x60, 0xA5, 0xFA);
const LED_DIM: Color32 = Color32::from_rgb(0x46, 0x4C, 0x5C);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xF0, 0xF8);
const TEXT_MUTED: Color32 = Color32::from_rgb(0x94, 0x9E, 0xB2);
const VECTOR_ACTIVE: Color32 = Color32::from_rgb(0xF4, 0xF6, 0xFA); // #F4F6FA
const VECTOR_INACTIVE: Color32 = Color32::from_rgb(0x8C, 0x92, 0xA0); // #8C92A0

/// Vertical drag distance (in points) for a full 0..1 parameter sweep.
const KNOB_DRAG_SWEEP_PX: f32 = 200.0;
/// Precision vertical drag distance (4× finer) when holding Shift.
const KNOB_FINE_SWEEP_PX: f32 = 800.0;
/// Standard mouse-wheel normalized nudge step.
const KNOB_WHEEL_STEP: f32 = 0.02;
/// Fine mouse-wheel normalized nudge step when holding Shift.
const KNOB_WHEEL_FINE_STEP: f32 = 0.005;

// ============================================================================
// 1. Zero-Runtime-Alloc GPU Texture Loader & Layout Geometry
// ============================================================================

/// Decode an in-memory PNG byte slice into an unmultiplied RGBA `egui::ColorImage`.
///
/// Intended to be invoked once at UI initialization (never per-frame or on the audio thread).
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
///
/// Panics if `png_bytes` is not a valid PNG image (embedded compile-time assets are guaranteed valid).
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
    /// Construct a new `SpriteRect` in canonical `1120 × 640` canvas coordinates.
    pub const fn new(x: f32, y: f32, w: f32, h: f32) -> Self {
        Self { x, y, w, h }
    }

    /// Map this canvas-space rectangle into screen-space `egui::Rect` given canvas `origin`
    /// and uniform aspect-preserving `scale`.
    #[inline]
    pub fn to_egui_rect(&self, origin: Pos2, scale: f32) -> Rect {
        Rect::from_min_size(
            pos2(origin.x + self.x * scale, origin.y + self.y * scale),
            vec2(self.w * scale, self.h * scale),
        )
    }
}

/// Exact orthographic faceplate control rectangles for an amp skin (populated from `layout.json`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmpLayoutSpec {
    /// Chrome Pre-FX / Boost toggle switch rectangle.
    pub toggle_boost: SpriteRect,
    /// 8 faceplate rotary knobs in left-to-right order:
    /// `[gain, bass, mid, treble, presence, resonance, master, output]`.
    pub knobs: [SpriteRect; 8],
    /// Illuminated red Power / Bypass rocker switch rectangle.
    pub switch_power: SpriteRect,
    /// Y coordinate (in `1120 × 640` canvas space) for centering the minimalist cab-cloth selector bar.
    pub cab_bar_y: f32,
}

impl Default for AmpLayoutSpec {
    fn default() -> Self {
        // Clean orthographic placeholder coordinates matching the 1120×640 studio faceplate proportions;
        // Wave 2 replaces these with exact numbers exported from Blender's `layout.json`.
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
/// Returns `(origin, scale, canvas_rect)`.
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

// ============================================================================
// 2. 61-Frame 3D Filmstrip Knob Widget
// ============================================================================

/// Convert a normalized `[0.0, 1.0]` parameter value into a vertical filmstrip frame index.
#[inline]
pub fn filmstrip_frame_index(norm: f32, num_frames: usize) -> usize {
    if num_frames <= 1 || !norm.is_finite() {
        return 0;
    }
    let clamped = norm.clamp(0.0, 1.0);
    let max_idx = (num_frames - 1) as f32;
    (clamped * max_idx).round().clamp(0.0, max_idx) as usize
}

/// Compute the normalized UV rectangle (`0.0..=1.0`) for `frame` inside a vertical strip of `num_frames`.
#[inline]
pub fn filmstrip_uv_rect(frame: usize, num_frames: usize) -> Rect {
    let n = num_frames.max(1);
    let f = frame.min(n - 1);
    let nf = n as f32;
    Rect::from_min_max(pos2(0.0, f as f32 / nf), pos2(1.0, (f + 1) as f32 / nf))
}

/// Draw a 3D vertical-filmstrip rotary knob bound to a `FloatParam` with boutique tactile controls:
/// - Vertical drag: `200 px` full sweep (`800 px` / 4× precision while holding `Shift`)
/// - Mouse wheel nudge: `±0.02` (`±0.005` while holding `Shift`)
/// - Double-click or Ctrl/Cmd+click: reset to `param.default_normalized_value()`
/// - Hover/drag floating dark amber-bordered value pill drawn cleanly above the knob (zero clutter at rest)
pub fn draw_filmstrip_knob(
    ui: &mut egui::Ui,
    rect: Rect,
    label: &str,
    param: &FloatParam,
    setter: &ParamSetter,
    tex: &egui::TextureHandle,
    num_frames: usize,
) -> Response {
    let id = ui.id().with(("filmstrip_knob", label, param.name()));
    let drag_mem_id = id.with("drag_norm");

    // Paint the full 104×104 3D shadow-catcher sprite in `rect`, but interact on the centered
    // inner knob cap (~76×76) so adjacent knobs spaced 84 px apart NEVER overlap hitboxes.
    let hit_rect = rect.shrink2(vec2(rect.width() * 0.135, rect.height() * 0.135));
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

    // Paired DAW automation gesture lifecycle for drag
    if response.drag_started() {
        setter.begin_set_parameter(param);
        let start_norm = param.unmodulated_normalized_value().clamp(0.0, 1.0);
        ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, start_norm));
    }

    if response.dragged() {
        let dy = response.drag_delta().y;
        if dy != 0.0 {
            let sweep_px = if shift {
                KNOB_FINE_SWEEP_PX
            } else {
                KNOB_DRAG_SWEEP_PX
            };
            let current = ui
                .memory(|m| m.data.get_temp::<f32>(drag_mem_id))
                .unwrap_or_else(|| param.unmodulated_normalized_value().clamp(0.0, 1.0));
            let next = (current - dy / sweep_px).clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
            setter.set_parameter_normalized(param, next);
            response.mark_changed();
        }
    }

    if response.drag_stopped() {
        setter.end_set_parameter(param);
        ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
    }

    // Double-click or Ctrl/Cmd+click reset to default
    if !response.dragged()
        && !response.drag_started()
        && !response.drag_stopped()
        && (response.double_clicked() || (response.clicked() && ctrl_or_cmd))
    {
        let def = param.default_normalized_value();
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, def);
        setter.end_set_parameter(param);
        response.mark_changed();
    }

    // Mouse-wheel nudge when hovered and not dragging
    if response.hovered() && !response.dragged() && scroll_y.abs() > 0.0 {
        let step = if shift {
            KNOB_WHEEL_FINE_STEP
        } else {
            KNOB_WHEEL_STEP
        };
        let cur = param.unmodulated_normalized_value().clamp(0.0, 1.0);
        let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, next);
        setter.end_set_parameter(param);
        response.mark_changed();
    }

    // Render exact vertical filmstrip UV slice
    if ui.is_rect_visible(rect) {
        let norm = param.modulated_normalized_value().clamp(0.0, 1.0);
        let frame = filmstrip_frame_index(norm, num_frames);
        let uv = filmstrip_uv_rect(frame, num_frames);
        ui.painter().image(tex.id(), rect, uv, Color32::WHITE);
    }

    // Floating dark amber-bordered value pill ONLY while hovered or actively dragged
    if response.hovered() || response.dragged() {
        let pill_text = format!("{}: {}", label, param);
        draw_floating_value_pill(ui, id.with("pill"), rect, &pill_text);
    }

    response
}

/// Paint a crisp floating dark amber-bordered value pill centered cleanly above `anchor_rect`.
fn draw_floating_value_pill(ui: &egui::Ui, layer_id_salt: egui::Id, anchor_rect: Rect, text: &str) {
    let painter = ui
        .ctx()
        .layer_painter(LayerId::new(Order::Tooltip, layer_id_salt));
    let galley = painter.layout_no_wrap(
        text.to_owned(),
        FontId::proportional(11.5),
        TEXT_PRIMARY,
    );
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

    // Subtle soft drop shadow
    painter.rect_filled(
        pill_rect.translate(vec2(0.0, 2.0)),
        CornerRadius::same(4),
        Color32::from_black_alpha(150),
    );
    // Dark translucent pill body + crisp amber border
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

/// Draw a 2-frame vertical-strip hardware switch (`frame 0 = OFF`, `frame 1 = ON`)
/// with click interaction and a cohesive floating tooltip pill on hover.
pub fn draw_sprite_switch(
    ui: &mut egui::Ui,
    rect: Rect,
    id_salt: &str,
    is_on: bool,
    tex: &egui::TextureHandle,
    tooltip: &str,
) -> Response {
    let id = ui.id().with(("sprite_switch", id_salt));
    let response = ui
        .interact(rect, id, Sense::click())
        .on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let uv = filmstrip_uv_rect(usize::from(is_on), 2);
        ui.painter().image(tex.id(), rect, uv, Color32::WHITE);
    }

    if response.hovered() && !tooltip.is_empty() {
        draw_floating_value_pill(ui, id.with("tip"), rect, tooltip);
    }

    response
}

// ============================================================================
// 4. Sleek 40 px Top Studio Utility Bar
// ============================================================================

/// Recommended `egui::Frame` for hosting `draw_top_studio_bar` inside a `TopBottomPanel`.
pub fn top_studio_bar_frame() -> egui::Frame {
    egui::Frame::NONE.fill(BAR_BG)
}

/// Render the sleek single-row `40 px` dark anodized top studio utility bar (`#12141A` fill,
/// `#2A2F3D` bottom border) containing brand badge, 1-Click Calib, Input Gain, Auto-Hum + LED,
/// Gate + LED, Transpose stepper, Pre-FX selector + Drive, A2-Full/Lite toggle, PDC readout,
/// and compact stereo IN / OUT peak meters.
pub fn draw_top_studio_bar(
    ui: &mut egui::Ui,
    params: &RigPluginParams,
    setter: &ParamSetter,
    telemetry: &UiTelemetry,
    standalone_audio: Option<&Arc<StandaloneAudioController>>,
    audio_panel_open: &mut bool,
) {
    let avail_w = ui.available_width().max(WINDOW_WIDTH);
    let (bar_rect, _) = ui.allocate_exact_size(vec2(avail_w, TOP_BAR_HEIGHT), Sense::empty());

    // Anodized dark background + subtle 1 px bottom hairline border
    let painter = ui.painter();
    painter.rect_filled(bar_rect, CornerRadius::ZERO, BAR_BG);
    painter.line_segment(
        [
            pos2(bar_rect.left(), bar_rect.bottom() - 0.5),
            pos2(bar_rect.right(), bar_rect.bottom() - 0.5),
        ],
        Stroke::new(1.0_f32, BAR_BORDER),
    );

    let inner = bar_rect.shrink2(vec2(10.0, 0.0));
    ui.allocate_new_ui(
        egui::UiBuilder::new()
            .max_rect(inner)
            .layout(egui::Layout::left_to_right(egui::Align::Center)),
        |ui| {
            ui.spacing_mut().item_spacing = vec2(6.0, 0.0);

            // 1. Brand badge (slightly shorter in Standalone so the AUDIO button fits cleanly)
            draw_brand_badge(ui, standalone_audio.is_some());
            draw_bar_divider(ui);

            // 2. 1-Click Calib button (amber pulse when calibrating)
            draw_calib_button(ui, telemetry);

            // 3. Compact Input drag-value (-12..+12 dB)
            draw_compact_float_drag(
                ui,
                "bar_input_gain",
                "IN",
                &params.input_gain_db,
                setter,
                74.0,
                "Input Gain (-12..+12 dB) — Drag vertically, Shift for fine, Double-click to reset",
                false,
            );

            draw_bar_divider(ui);

            // 4. Auto-Hum toggle pill + live 50/60 Hz green/dim LED
            draw_auto_hum_pill(ui, params, setter, telemetry);

            // 5. Gate compact drag-value (0..100%) + live OPEN/CLOSED LED
            draw_gate_control(ui, params, setter, telemetry);

            draw_bar_divider(ui);

            // 6. Transpose compact - | 0 st | + stepper (-12..+12 st)
            draw_transpose_stepper(ui, &params.semitones, setter);

            draw_bar_divider(ui);

            // 7. Pre-FX compact selector (Off / TS / Boost) + Drive
            draw_prefx_strip(ui, params, setter);

            // Right-pinned studio telemetry, quality & Standalone Audio I/O cluster
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.spacing_mut().item_spacing = vec2(6.0, 0.0);

                // 10. Compact stereo horizontal IN & OUT peak meter bars
                draw_compact_dual_meters(ui, telemetry.in_peak(), telemetry.out_peak());

                // 9. Live PDC ms readout (0.00 ms / 5.08 ms)
                draw_pdc_readout(ui, telemetry);

                // 8. A2-Full / A2-Lite quality toggle pill
                draw_quality_pill(ui, params, setter);

                // 7b. Standalone-only Audio Device selector button with live input LED
                if let Some(audio_ctrl) = standalone_audio {
                    draw_audio_button(ui, audio_ctrl, audio_panel_open);
                }
            });
        },
    );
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
    audio: &Arc<StandaloneAudioController>,
    panel_open: &mut bool,
) {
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
        (OutputStreamState::Active(out_name), InputStreamState::MissingSaved(saved)) => (
            ACCENT_AMBER,
            "No In",
            format!(
                "Saved Input offline: {saved}\nOUT: {out_name}\nClick to select Input or Refresh"
            ),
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

    let (rect, resp) = ui.allocate_exact_size(vec2(64.0, 22.0), Sense::click());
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
    }
}

fn draw_calib_button(ui: &mut egui::Ui, telemetry: &UiTelemetry) {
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
    } else {
        (PILL_BG, BAR_BORDER, TEXT_PRIMARY, "1-Click Calib")
    };

    let btn = egui::Button::new(RichText::new(label).size(10.5).strong().color(text_col))
        .fill(bg)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(4))
        .min_size(vec2(78.0, 22.0));

    let resp = ui.add(btn).on_hover_text(format!(
        "1-Click Pickup Calibration — strum open chords for 1.5s\nLast Calib: {:+.1} dB  |  Noise Floor: {:.0} dBFS",
        telemetry.calib_gain_db(),
        telemetry.calib_floor_dbfs()
    ));

    if resp.clicked() && !calibrating {
        telemetry.calib_request.store(true, Ordering::Relaxed);
    }
}

#[allow(clippy::too_many_arguments)]
fn draw_compact_float_drag(
    ui: &mut egui::Ui,
    id_salt: &str,
    prefix: &str,
    param: &FloatParam,
    setter: &ParamSetter,
    width: f32,
    tooltip: &str,
    dimmed: bool,
) -> Response {
    let (rect, mut response) = ui.allocate_exact_size(vec2(width, 22.0), Sense::click_and_drag());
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
        setter.begin_set_parameter(param);
        let start = param.unmodulated_normalized_value().clamp(0.0, 1.0);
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
                .unwrap_or_else(|| param.unmodulated_normalized_value().clamp(0.0, 1.0));
            let next = (cur + combined / sweep).clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
            setter.set_parameter_normalized(param, next);
            response.mark_changed();
        }
    }

    if response.drag_stopped() {
        setter.end_set_parameter(param);
        ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
    }

    if !response.dragged()
        && !response.drag_started()
        && !response.drag_stopped()
        && (response.double_clicked() || (response.clicked() && ctrl_or_cmd))
    {
        let def = param.default_normalized_value();
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, def);
        setter.end_set_parameter(param);
        response.mark_changed();
    }

    if response.hovered() && !response.dragged() && scroll_y.abs() > 0.0 {
        let step = if shift {
            KNOB_WHEEL_FINE_STEP
        } else {
            KNOB_WHEEL_STEP
        };
        let cur = param.unmodulated_normalized_value().clamp(0.0, 1.0);
        let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
        setter.begin_set_parameter(param);
        setter.set_parameter_normalized(param, next);
        setter.end_set_parameter(param);
        response.mark_changed();
    }

    // Visual rendering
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

        // Subtle 2 px bottom progress indicator
        let norm = param.modulated_normalized_value().clamp(0.0, 1.0);
        if norm > 0.002 {
            let bar_w = (rect.width() - 4.0) * norm;
            let bar_col = if dimmed {
                Color32::from_rgba_unmultiplied(245, 158, 11, 75)
            } else {
                ACCENT_AMBER
            };
            painter.rect_filled(
                Rect::from_min_size(pos2(rect.left() + 2.0, rect.bottom() - 2.5), vec2(bar_w, 1.8)),
                CornerRadius::same(1),
                bar_col,
            );
        }

        painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, border), StrokeKind::Inside);

        let prefix_col = if dimmed { LED_DIM } else { TEXT_MUTED };
        let val_col = if dimmed { TEXT_MUTED } else { TEXT_PRIMARY };

        // Prefix left-aligned, value right-aligned
        painter.text(
            pos2(rect.left() + 5.0, rect.center().y - 0.5),
            Align2::LEFT_CENTER,
            prefix,
            FontId::proportional(9.5),
            prefix_col,
        );
        let val_str = format_compact_param_value(param);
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

fn format_compact_param_value(param: &FloatParam) -> String {
    let raw = param.to_string();
    // Keep unit-formatted strings (e.g., "-3.5 dB", "35%") compact; format unitless 0..1 params as percent.
    if raw.contains('%') || raw.contains("dB") {
        raw
    } else {
        format!("{:.0}%", (param.modulated_plain_value() * 100.0).round())
    }
}

fn draw_auto_hum_pill(
    ui: &mut egui::Ui,
    params: &RigPluginParams,
    setter: &ParamSetter,
    telemetry: &UiTelemetry,
) {
    let hum_enabled = params.auto_hum.value();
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

    let (rect, response) = ui.allocate_exact_size(vec2(78.0, 22.0), Sense::click());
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
        painter.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, border), StrokeKind::Inside);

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
        setter.begin_set_parameter(&params.auto_hum);
        setter.set_parameter(&params.auto_hum, !hum_enabled);
        setter.end_set_parameter(&params.auto_hum);
    }
}

fn draw_gate_control(
    ui: &mut egui::Ui,
    params: &RigPluginParams,
    setter: &ParamSetter,
    telemetry: &UiTelemetry,
) {
    let gate_open = telemetry.gate_open.load(Ordering::Relaxed);
    let led_col = if gate_open { LED_GREEN } else { ACCENT_AMBER };
    let led_tip = if gate_open {
        "Noise Gate: OPEN (signal passing)"
    } else {
        "Noise Gate: CLOSED (clamping noise floor)"
    };

    // Tiny status LED right before Gate drag-value
    let (led_rect, led_resp) = ui.allocate_exact_size(vec2(10.0, 22.0), Sense::hover());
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

    draw_compact_float_drag(
        ui,
        "bar_gate_amount",
        "GATE",
        &params.gate_amount,
        setter,
        74.0,
        "Noise Gate (0..100%) — Drag vertically, Shift for fine, Double-click to reset",
        false,
    );
}

fn draw_transpose_stepper(ui: &mut egui::Ui, param: &IntParam, setter: &ParamSetter) {
    let cur = param.value();
    let (rect, _) = ui.allocate_exact_size(vec2(84.0, 22.0), Sense::empty());
    let btn_w = 19.0;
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

    if let Some(next) = target {
        setter.begin_set_parameter(param);
        setter.set_parameter(param, next);
        setter.end_set_parameter(param);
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
        p.rect_stroke(rect, CornerRadius::same(4), Stroke::new(1.0_f32, border), StrokeKind::Inside);

        // Internal separators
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
            FontId::proportional(12.0),
            if cur > -12 { TEXT_PRIMARY } else { LED_DIM },
        );
        p.text(
            plus_rect.center(),
            Align2::CENTER_CENTER,
            "+",
            FontId::proportional(12.0),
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
}

fn draw_prefx_strip(ui: &mut egui::Ui, params: &RigPluginParams, setter: &ParamSetter) {
    let cur = params.prefx_mode.value();
    let choices = [
        (PreFxChoice::Off, "Off", 28.0_f32),
        (PreFxChoice::TsOverdrive, "TS", 26.0_f32),
        (PreFxChoice::TightBoost, "Boost", 40.0_f32),
    ];
    let total_w: f32 = choices.iter().map(|c| c.2).sum();
    let (seg_rect, _) = ui.allocate_exact_size(vec2(total_w, 22.0), Sense::empty());

    if ui.is_rect_visible(seg_rect) {
        ui.painter()
            .rect_filled(seg_rect, CornerRadius::same(4), PILL_BG);
    }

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
            setter.begin_set_parameter(&params.prefx_mode);
            setter.set_parameter(&params.prefx_mode, choice);
            setter.end_set_parameter(&params.prefx_mode);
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

    // Compact Pre-FX Drive drag-value
    draw_compact_float_drag(
        ui,
        "bar_prefx_drive",
        "DRV",
        &params.prefx_drive,
        setter,
        64.0,
        "Pre-FX Drive (0..100%) — Drag vertically, Shift for fine, Double-click to reset",
        cur == PreFxChoice::Off,
    );
}

fn draw_quality_pill(ui: &mut egui::Ui, params: &RigPluginParams, setter: &ParamSetter) {
    let is_full = params.amp_quality.value() == QualityChoice::Full;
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
    .min_size(vec2(56.0, 22.0));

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
        setter.begin_set_parameter(&params.amp_quality);
        setter.set_parameter(&params.amp_quality, next);
        setter.end_set_parameter(&params.amp_quality);
    }
}

fn draw_pdc_readout(ui: &mut egui::Ui, telemetry: &UiTelemetry) {
    let lat_smp = telemetry.latency_samples.load(Ordering::Relaxed);
    let sr = telemetry.sample_rate();
    let lat_ms = (lat_smp as f32) * 1000.0 / sr;
    let accent = if lat_smp <= 8 {
        LED_GREEN
    } else {
        ACCENT_AMBER
    };

    let (rect, resp) = ui.allocate_exact_size(vec2(76.0, 22.0), Sense::hover());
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

fn draw_compact_dual_meters(ui: &mut egui::Ui, in_peak: f32, out_peak: f32) {
    let (rect, resp) = ui.allocate_exact_size(vec2(106.0, 24.0), Sense::hover());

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
            pos2(rect.right() - 5.0, rect.top() + 10.5),
        );
        let bot_bar = Rect::from_min_max(
            pos2(rect.left() + 26.0, rect.bottom() - 10.5),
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
fn linear_to_dbfs(peak_lin: f32) -> f32 {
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

fn paint_segmented_meter_bar(painter: &egui::Painter, bar: Rect, db: f32) {
    painter.rect_filled(bar, CornerRadius::same(1), Color32::from_rgb(10, 12, 16));
    let norm = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    if norm <= 0.002 {
        return;
    }

    let w = bar.width();
    // Green zone: -60..-12 dB (0.0..0.8)
    let g_end = norm.min(0.8);
    if g_end > 0.0 {
        painter.rect_filled(
            Rect::from_min_size(bar.min, vec2(w * g_end, bar.height())),
            CornerRadius::same(1),
            LED_GREEN,
        );
    }
    // Amber zone: -12..-3 dB (0.8..0.95)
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
    // Red zone: -3..0 dB (0.95..1.0)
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
// 5. Minimalist White Vector Cab-Cloth Selector Bar + Collapsible Studio Extras Drawer
// ============================================================================

/// Overlay the minimalist white vector amp-head / cabinet selector bar cleanly along the bottom
/// cabinet grille cloth (`y = origin.y + layout.cab_bar_y * scale`), plus the collapsible
/// semi-transparent floating `Studio Extras` drawer (`Tight`, `HD Clarity`, `Speaker Dyn`,
/// `Impedance`, `Room`) anchored cleanly above the bar.
pub fn draw_cab_selector_overlay(
    ui: &mut egui::Ui,
    origin: Pos2,
    scale: f32,
    layout: &AmpLayoutSpec,
    params: &RigPluginParams,
    setter: &ParamSetter,
    extras_open: &mut bool,
) {
    let center_x = origin.x + CANVAS_WIDTH * 0.5 * scale;
    let bar_center_y = origin.y + layout.cab_bar_y * scale;

    // Proportional dimensions scaled cleanly with viewport
    let amp_w = 48.0 * scale;
    let amp_h = 30.0 * scale;
    let cab_w = 42.0 * scale;
    let cab_h = 30.0 * scale;
    let byp_w = 34.0 * scale;
    let extras_w = 112.0 * scale;
    let label_h = 12.0 * scale;
    let item_h = amp_h + label_h;
    let gap = 10.0 * scale;
    let div_gap = 14.0 * scale;

    let total_w = 4.0 * amp_w
        + 3.0 * gap
        + div_gap
        + 2.0 * cab_w
        + gap
        + byp_w
        + gap
        + div_gap
        + extras_w;

    let pad_x = 14.0 * scale;
    let pad_y = 6.0 * scale;
    let bar_rect = Rect::from_center_size(
        pos2(center_x, bar_center_y),
        vec2(total_w + pad_x * 2.0, item_h + pad_y * 2.0),
    );

    // Subtle dark scrim so crisp white vector icons pop against woven herringbone cab cloth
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

    let mut x = bar_rect.left() + pad_x;
    let item_top = bar_rect.top() + pad_y;

    // --- 4 Minimalist White Vector Amp Head Silhouettes ---
    let current_amp = params.amp_type.value();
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
            setter.begin_set_parameter(&params.amp_type);
            setter.set_parameter(&params.amp_type, choice);
            setter.end_set_parameter(&params.amp_type);
        }
        if resp.hovered() {
            draw_floating_value_pill(ui, ui.id().with(("vec_amp_tip", idx)), hit_rect, tip);
        }
    }

    // Vertical subtle divider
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

    // --- 2 Minimalist White Vector Cab Silhouettes + Cab Bypass Toggle ---
    let current_cab = params.cab_preset.value();
    let cab_bypassed = params.cab_bypass.value();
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
                setter.begin_set_parameter(&params.cab_bypass);
                setter.set_parameter(&params.cab_bypass, false);
                setter.end_set_parameter(&params.cab_bypass);
            }
            if current_cab != choice {
                setter.begin_set_parameter(&params.cab_preset);
                setter.set_parameter(&params.cab_preset, choice);
                setter.end_set_parameter(&params.cab_preset);
            }
        }
        if resp.hovered() {
            draw_floating_value_pill(ui, ui.id().with(("vec_cab_tip", idx)), hit_rect, tip);
        }
    }

    // Cab Bypass minimalist toggle icon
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
            setter.begin_set_parameter(&params.cab_bypass);
            setter.set_parameter(&params.cab_bypass, !cab_bypassed);
            setter.end_set_parameter(&params.cab_bypass);
        }
        if resp.hovered() {
            let tip = if cab_bypassed {
                "Cabinet IR: BYPASSED — Click to engage Living Cab"
            } else {
                "Cabinet IR: ACTIVE — Click to bypass cab for external IR loader"
            };
            draw_floating_value_pill(ui, ui.id().with("vec_byp_tip"), hit_rect, tip);
        }
    }

    // Vertical subtle divider before STUDIO EXTRAS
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

    // --- STUDIO EXTRAS toggle button ---
    {
        let btn_rect = Rect::from_min_size(
            pos2(x, bar_rect.center().y - 14.0 * scale),
            vec2(extras_w, 28.0 * scale),
        );
        let resp = ui
            .interact(btn_rect, ui.id().with("studio_extras_btn"), Sense::click())
            .on_hover_cursor(CursorIcon::PointingHand);

        let any_addon_active = params.clarity.modulated_plain_value() > 0.005
            || params.speaker_drive.modulated_plain_value() > 0.005
            || params.impedance_depth.modulated_plain_value() > 0.005
            || params.room_mix.modulated_plain_value() > 0.005;

        if ui.is_rect_visible(btn_rect) {
            let p = ui.painter();
            let cr = CornerRadius::same((5.0 * scale).round().clamp(3.0, 8.0) as u8);
            if *extras_open {
                // Subtle warm glow halo
                p.rect_stroke(
                    btn_rect.expand(1.5 * scale),
                    cr,
                    Stroke::new(2.0 * scale, Color32::from_rgba_unmultiplied(245, 195, 110, 58)),
                    StrokeKind::Outside,
                );
            }

            let fill = if *extras_open {
                Color32::from_rgba_unmultiplied(244, 246, 250, 26)
            } else if resp.hovered() {
                Color32::from_rgba_unmultiplied(244, 246, 250, 18)
            } else {
                Color32::from_rgba_unmultiplied(20, 23, 30, 150)
            };
            let fg = if *extras_open || resp.hovered() {
                VECTOR_ACTIVE
            } else {
                VECTOR_INACTIVE
            };
            let border = if *extras_open {
                ACCENT_AMBER
            } else if resp.hovered() {
                VECTOR_ACTIVE
            } else {
                Color32::from_rgba_unmultiplied(140, 146, 160, 140)
            };

            p.rect_filled(btn_rect, cr, fill);
            p.rect_stroke(btn_rect, cr, Stroke::new(1.1 * scale, border), StrokeKind::Inside);

            // Mini 3-bar fader vector icon on left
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

            // Label + crisp vector chevron (avoids missing Unicode triangle glyph in default font)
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
            if *extras_open {
                // Downward chevron
                p.line_segment(
                    [pos2(chev_cx - chev_hw, chev_cy - chev_hh), pos2(chev_cx, chev_cy + chev_hh)],
                    chev_stroke,
                );
                p.line_segment(
                    [pos2(chev_cx, chev_cy + chev_hh), pos2(chev_cx + chev_hw, chev_cy - chev_hh)],
                    chev_stroke,
                );
            } else {
                // Upward chevron
                p.line_segment(
                    [pos2(chev_cx - chev_hw, chev_cy + chev_hh), pos2(chev_cx, chev_cy - chev_hh)],
                    chev_stroke,
                );
                p.line_segment(
                    [pos2(chev_cx, chev_cy - chev_hh), pos2(chev_cx + chev_hw, chev_cy + chev_hh)],
                    chev_stroke,
                );
            }

            // Tiny amber dot if any studio addon is engaged above 0%
            if any_addon_active {
                p.circle_filled(
                    pos2(btn_rect.right() - 5.0 * scale, btn_rect.top() + 5.0 * scale),
                    2.4 * scale,
                    ACCENT_AMBER,
                );
            }
        }

        if resp.clicked() {
            *extras_open = !*extras_open;
        }
        if resp.hovered() {
            draw_floating_value_pill(
                ui,
                ui.id().with("extras_btn_tip"),
                btn_rect,
                "Toggle Studio Extras Drawer (Tight · HD Clarity · Speaker Dyn · Impedance · Room)",
            );
        }
    }

    // --- Collapsible Semi-Transparent Floating Studio Extras Drawer ---
    if *extras_open {
        draw_studio_extras_drawer(ui, center_x, bar_rect.top() - 10.0 * scale, scale, params, setter, extras_open);
    }
}

/// Paint one of the 4 minimalist white vector amp head silhouettes (matching the clean line-art aesthetic).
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

    // Subtle warm outer glow when selected
    if selected {
        painter.rect_stroke(
            body.expand(2.0 * scale),
            cr,
            Stroke::new(2.5 * scale, Color32::from_rgba_unmultiplied(245, 200, 120, 48)),
            StrokeKind::Outside,
        );
    }

    // Tiny carry handle on top + rubber feet underneath
    let handle_w = body.width() * 0.34;
    let handle_rect = Rect::from_min_max(
        pos2(body.center().x - handle_w * 0.5, rect.top() + 1.2 * scale),
        pos2(body.center().x + handle_w * 0.5, body.top() + 0.5 * scale),
    );
    painter.rect_stroke(handle_rect, CornerRadius::same(1), Stroke::new(1.1 * scale, fg), StrokeKind::Middle);
    painter.rect_filled(
        Rect::from_min_size(pos2(body.left() + 4.0 * scale, body.bottom()), vec2(4.5 * scale, 1.8 * scale)),
        CornerRadius::ZERO,
        fg,
    );
    painter.rect_filled(
        Rect::from_min_size(pos2(body.right() - 8.5 * scale, body.bottom()), vec2(4.5 * scale, 1.8 * scale)),
        CornerRadius::ZERO,
        fg,
    );

    // Outer head enclosure
    painter.rect_stroke(body, cr, Stroke::new(sw, fg), StrokeKind::Inside);

    // Split into upper grille window + lower faceplate bar
    let split_y = body.top() + body.height() * 0.62;
    let grille = Rect::from_min_max(
        pos2(body.left() + 2.5 * scale, body.top() + 2.5 * scale),
        pos2(body.right() - 2.5 * scale, split_y - 1.0 * scale),
    );
    let faceplate = Rect::from_min_max(
        pos2(body.left() + 1.5 * scale, split_y),
        pos2(body.right() - 1.5 * scale, body.bottom() - 1.5 * scale),
    );

    // Distinct minimalist grille pattern per amp archetype
    match choice {
        AmpChoice::Clean => {
            // Classic Fender silverface open rectangle with crisp inner trim frame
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
                Stroke::new(0.75 * scale, Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 145)),
            );
        }
        AmpChoice::Crunch => {
            // British Plexi woven diagonal cross-mesh grille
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
                    [pos2(gx, grille.top() + 1.0 * scale), pos2(x2, y2.min(grille.bottom() - 1.0 * scale))],
                    Stroke::new(0.8 * scale, Color32::from_rgba_unmultiplied(fg.r(), fg.g(), fg.b(), 170)),
                );
                gx += step;
            }
        }
        AmpChoice::Rhythm => {
            // Hero Boutique Geometric Diamond/Hex Lattice Grille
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
            // Modern Liquid Lead horizontal louvered vents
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

    // Faceplate strip: solid inverted white when selected (classic inverted boutique indicator), outlined when inactive
    if selected {
        painter.rect_filled(faceplate, CornerRadius::ZERO, fg);
        // Dark micro-knob dots punched cleanly out of the bright faceplate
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

/// Paint minimalist white vector speaker cabinet silhouette (`Modern 4×12` or `Open 2×12`).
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
        // Bright white solid-inverted cabinet frame (clean minimalist studio look)
        painter.rect_filled(body, cr, fg);
    } else {
        painter.rect_stroke(body, cr, Stroke::new(1.3 * scale, fg), StrokeKind::Inside);
    }

    let cone_col = if selected { BAR_BG } else { fg };
    let cone_stroke = Stroke::new((if selected { 1.4 } else { 1.15 }) * scale, cone_col);

    match choice {
        CabChoice::Modern4x12 => {
            // 2×2 speaker cone circles with tiny center dust caps
            let r = (body.height() * 0.19).min(body.width() * 0.19);
            let xs = [body.left() + body.width() * 0.30, body.left() + body.width() * 0.70];
            let ys = [body.top() + body.height() * 0.30, body.top() + body.height() * 0.70];
            for &cy in &ys {
                for &cx in &xs {
                    let c = pos2(cx, cy);
                    painter.circle_stroke(c, r, cone_stroke);
                    painter.circle_filled(c, (r * 0.28).max(1.0), cone_col);
                }
            }
        }
        CabChoice::Open2x12 => {
            // Side-by-side twin 12" speaker cones
            let r = (body.height() * 0.32).min(body.width() * 0.21);
            let cy = body.center().y;
            for &cx in &[body.left() + body.width() * 0.29, body.left() + body.width() * 0.71] {
                let c = pos2(cx, cy);
                painter.circle_stroke(c, r, cone_stroke);
                painter.circle_filled(c, (r * 0.28).max(1.0), cone_col);
            }
        }
    }
}

/// Paint compact minimalist Cab Bypass vector icon (speaker cone with slash when bypassed).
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
            [pos2(center.x - d, center.y + d), pos2(center.x + d, center.y - d)],
            Stroke::new(1.8 * scale, LED_RED),
        );
    } else {
        // Tiny green active dot at top-right of icon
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

/// Sleek semi-transparent floating `Studio Extras` drawer anchored cleanly above the bottom bar.
fn draw_studio_extras_drawer(
    ui: &egui::Ui,
    center_x: f32,
    bottom_y: f32,
    scale: f32,
    params: &RigPluginParams,
    setter: &ParamSetter,
    extras_open: &mut bool,
) {
    let drawer_w = (540.0 * scale).clamp(420.0, 620.0);
    let screen = ui.ctx().screen_rect().shrink(8.0);

    egui::Area::new(ui.id().with("studio_extras_drawer"))
        .order(Order::Foreground)
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(pos2(center_x, bottom_y))
        .constrain_to(screen)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(16, 18, 24, 236))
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

                    // Drawer header bar
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("STUDIO EXTRAS")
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
                                RichText::new("×").size(13.0).color(TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .min_size(vec2(18.0, 18.0));
                            if ui.add(close_btn).on_hover_text("Close Studio Extras").clicked() {
                                *extras_open = false;
                            }
                        });
                    });

                    // Subtle hairline separator
                    let (sep_rect, _) = ui.allocate_exact_size(vec2(drawer_w, 1.0), Sense::hover());
                    ui.painter().line_segment(
                        [sep_rect.left_center(), sep_rect.right_center()],
                        Stroke::new(1.0_f32, BAR_BORDER),
                    );

                    // 2-column boutique horizontal slider grid (5 studio extras)
                    ui.columns(2, |cols| {
                        cols[0].spacing_mut().item_spacing.y = 7.0;
                        cols[1].spacing_mut().item_spacing.y = 7.0;

                        draw_drawer_slider(
                            &mut cols[0],
                            "drawer_tight",
                            "Tight",
                            &params.tight,
                            setter,
                            "Pre-amp low-end tightening filter",
                        );
                        draw_drawer_slider(
                            &mut cols[0],
                            "drawer_clarity",
                            "HD Clarity",
                            &params.clarity,
                            setter,
                            "Studio HD Clarity high-harmonic sheen (0% = Pure Dry)",
                        );
                        draw_drawer_slider(
                            &mut cols[0],
                            "drawer_room",
                            "Room",
                            &params.room_mix,
                            setter,
                            "True-Stereo Studio Room ambience mix (0% = Pure Dry)",
                        );

                        draw_drawer_slider(
                            &mut cols[1],
                            "drawer_spk_dyn",
                            "Speaker Dyn",
                            &params.speaker_drive,
                            setter,
                            "Klippel speaker cone compression & excursion drive",
                        );
                        draw_drawer_slider(
                            &mut cols[1],
                            "drawer_impedance",
                            "Impedance",
                            &params.impedance_depth,
                            setter,
                            "Reactive tube power-amp ↔ speaker impedance interaction",
                        );
                    });
                });
        });
}

/// Boutique dark-amber horizontal parameter slider used inside the `Studio Extras` drawer.
fn draw_drawer_slider(
    ui: &mut egui::Ui,
    id_salt: &str,
    label: &str,
    param: &FloatParam,
    setter: &ParamSetter,
    tooltip: &str,
) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 8.0;

        // Fixed-width muted label
        let (lbl_rect, _) = ui.allocate_exact_size(vec2(76.0, 20.0), Sense::empty());
        ui.painter().text(
            pos2(lbl_rect.left(), lbl_rect.center().y),
            Align2::LEFT_CENTER,
            label,
            FontId::proportional(11.0),
            TEXT_MUTED,
        );

        // Horizontal slider track + thumb
        let track_w = (ui.available_width() - 44.0).max(80.0);
        let (track_rect, mut resp) =
            ui.allocate_exact_size(vec2(track_w, 20.0), Sense::click_and_drag());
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
            setter.begin_set_parameter(param);
            let start = param.unmodulated_normalized_value().clamp(0.0, 1.0);
            ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, start));
        }

        if resp.dragged() {
            if shift {
                let dx = resp.drag_delta().x;
                if dx != 0.0 {
                    let cur = ui
                        .memory(|m| m.data.get_temp::<f32>(drag_mem_id))
                        .unwrap_or_else(|| param.unmodulated_normalized_value().clamp(0.0, 1.0));
                    let next = (cur + dx / KNOB_FINE_SWEEP_PX).clamp(0.0, 1.0);
                    ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
                    setter.set_parameter_normalized(param, next);
                    resp.mark_changed();
                }
            } else if let Some(pos) = resp.interact_pointer_pos() {
                let next = ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                ui.memory_mut(|m| m.data.insert_temp(drag_mem_id, next));
                setter.set_parameter_normalized(param, next);
                resp.mark_changed();
            }
        }

        if resp.drag_stopped() {
            setter.end_set_parameter(param);
            ui.memory_mut(|m| m.data.remove::<f32>(drag_mem_id));
        }

        if !resp.dragged()
            && !resp.drag_started()
            && !resp.drag_stopped()
            && (resp.double_clicked() || (resp.clicked() && ctrl_or_cmd))
        {
            let def = param.default_normalized_value();
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, def);
            setter.end_set_parameter(param);
            resp.mark_changed();
        } else if !resp.dragged() && !resp.drag_started() && !resp.drag_stopped() && resp.clicked()
        {
            if let Some(pos) = resp.interact_pointer_pos() {
                let next = ((pos.x - track_rect.left()) / track_rect.width().max(1.0)).clamp(0.0, 1.0);
                setter.begin_set_parameter(param);
                setter.set_parameter_normalized(param, next);
                setter.end_set_parameter(param);
                resp.mark_changed();
            }
        }

        if resp.hovered() && !resp.dragged() && scroll_y.abs() > 0.0 {
            let step = if shift {
                KNOB_WHEEL_FINE_STEP
            } else {
                KNOB_WHEEL_STEP
            };
            let cur = param.unmodulated_normalized_value().clamp(0.0, 1.0);
            let next = (cur + scroll_y.signum() * step).clamp(0.0, 1.0);
            setter.begin_set_parameter(param);
            setter.set_parameter_normalized(param, next);
            setter.end_set_parameter(param);
            resp.mark_changed();
        }

        if ui.is_rect_visible(track_rect) {
            let p = ui.painter();
            let norm = param.modulated_normalized_value().clamp(0.0, 1.0);
            let rail = Rect::from_center_size(track_rect.center(), vec2(track_rect.width(), 5.0));
            p.rect_filled(rail, CornerRadius::same(2), Color32::from_rgb(28, 32, 44));
            if norm > 0.002 {
                let fill = Rect::from_min_size(rail.min, vec2(rail.width() * norm, rail.height()));
                p.rect_filled(fill, CornerRadius::same(2), ACCENT_AMBER);
            }
            p.rect_stroke(rail, CornerRadius::same(2), Stroke::new(1.0_f32, BAR_BORDER), StrokeKind::Inside);

            let thumb_x = rail.left() + rail.width() * norm;
            let thumb_r = if resp.hovered() || resp.dragged() {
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

        // Monospace percentage readout
        let (val_rect, _) = ui.allocate_exact_size(vec2(34.0, 20.0), Sense::empty());
        ui.painter().text(
            pos2(val_rect.right(), val_rect.center().y),
            Align2::RIGHT_CENTER,
            format!("{:.0}%", (param.modulated_plain_value() * 100.0).round()),
            FontId::monospace(10.5),
            TEXT_PRIMARY,
        );
    });
}

// ============================================================================
// 6. Standalone Floating Audio I/O Device Selector Panel
// ============================================================================

/// Render the sleek dark-anodized floating **Audio I/O Settings** panel (Standalone-only)
/// allowing persistent selection of Input Device (with `"None (No Input)"`), Input Channel
/// (`Ch 1 / Ch 2 / Sum L+R`), Output Device, Sample Rate, and Buffer Size, plus a live raw DI
/// hardware input level meter and one-click device refresh.
pub fn draw_audio_settings_panel(
    ui: &egui::Ui,
    audio: &Arc<StandaloneAudioController>,
    panel_open: &mut bool,
) {
    let snap = audio.snapshot();
    let raw_in_db = linear_to_dbfs(audio.raw_input_peak());
    let actual_blk = audio.actual_output_block_frames();
    let sr = snap.active_sample_rate.max(1);
    let blk_ms = (actual_blk as f32) * 1000.0 / (sr as f32);

    let screen = ui.ctx().screen_rect().shrink(10.0);
    let anchor = pos2(screen.right() - 8.0, TOP_BAR_HEIGHT + 8.0);
    let panel_w = 468.0_f32.min(screen.width() - 16.0);

    egui::Area::new(ui.id().with("standalone_audio_panel"))
        .order(Order::Foreground)
        .pivot(Align2::RIGHT_TOP)
        .fixed_pos(anchor)
        .constrain_to(screen)
        .interactable(true)
        .show(ui.ctx(), |ui| {
            egui::Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(15, 17, 23, 246))
                .corner_radius(CornerRadius::same(8))
                .inner_margin(egui::Margin::symmetric(14, 12))
                .stroke(Stroke::new(
                    1.0_f32,
                    Color32::from_rgba_unmultiplied(245, 158, 11, 145),
                ))
                .shadow(egui::epaint::Shadow {
                    offset: [0, 6],
                    blur: 18,
                    spread: 2,
                    color: Color32::from_black_alpha(175),
                })
                .show(ui, |ui| {
                    ui.set_width(panel_w);
                    ui.spacing_mut().item_spacing = vec2(8.0, 8.0);

                    // --- Header ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("AUDIO I/O SETTINGS")
                                .size(11.5)
                                .strong()
                                .color(ACCENT_AMBER),
                        );
                        ui.label(
                            RichText::new("·  Saved automatically")
                                .size(10.0)
                                .color(TEXT_MUTED),
                        );
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let close_btn = egui::Button::new(
                                RichText::new("×").size(14.0).color(TEXT_MUTED),
                            )
                            .fill(Color32::TRANSPARENT)
                            .stroke(Stroke::NONE)
                            .min_size(vec2(20.0, 20.0));
                            if ui.add(close_btn).on_hover_text("Close Audio Settings").clicked() {
                                *panel_open = false;
                            }

                            let refresh_btn = egui::Button::new(
                                RichText::new("Refresh").size(10.5).color(TEXT_PRIMARY),
                            )
                            .fill(PILL_BG)
                            .stroke(Stroke::new(1.0_f32, BAR_BORDER))
                            .corner_radius(CornerRadius::same(4))
                            .min_size(vec2(62.0, 20.0));
                            if ui
                                .add(refresh_btn)
                                .on_hover_text("Re-scan USB audio interfaces & reconnect saved input")
                                .clicked()
                            {
                                audio.refresh_devices();
                            }
                        });
                    });

                    // Hairline divider
                    let (sep, _) = ui.allocate_exact_size(vec2(panel_w, 1.0), Sense::empty());
                    ui.painter().line_segment(
                        [sep.left_center(), sep.right_center()],
                        Stroke::new(1.0_f32, BAR_BORDER),
                    );

                    // --- Live Status Banner ---
                    let (status_col, status_text) = match (&snap.output_state, &snap.input_state) {
                        (OutputStreamState::Error(e), _) => (LED_RED, format!("Output error: {e}")),
                        (OutputStreamState::NoDevicesAvailable, _) => (
                            LED_RED,
                            "No audio output device available (UI remains active)".to_owned(),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Active(in_dev)) => {
                            let drv = snap.active_driver_kind.label();
                            let rate_note = if snap.active_driver_kind == AudioDriverKind::Wasapi
                                && snap.active_input_sample_rate != snap.active_sample_rate
                            {
                                format!(
                                    "{} Hz (in {} Hz resampled)",
                                    snap.active_sample_rate, snap.active_input_sample_rate
                                )
                            } else {
                                format!("{} Hz", snap.active_sample_rate)
                            };
                            let lat_note = if snap.reported_rt_latency_samples > 0 {
                                let rt_ms = snap.reported_rt_latency_samples as f32 * 1000.0
                                    / (sr as f32);
                                format!(" · {actual_blk} smp · RT {rt_ms:.1} ms")
                            } else if actual_blk > 0 {
                                format!(" · {actual_blk} smp ({blk_ms:.1} ms)")
                            } else {
                                String::new()
                            };
                            (
                                LED_GREEN,
                                format!("{drv}: {in_dev} · {rate_note}{lat_note}"),
                            )
                        }
                        (OutputStreamState::Active(_), InputStreamState::MissingSaved(saved)) => (
                            ACCENT_AMBER,
                            format!("Saved input '{saved}' offline — running safely with no input"),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Disabled) => (
                            ACCENT_AMBER,
                            format!(
                                "No Input ({}) — output active ({} Hz, silence fed safely)",
                                snap.active_driver_kind.label(),
                                snap.active_sample_rate
                            ),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::NoDevicesAvailable) => (
                            ACCENT_AMBER,
                            "No input devices detected — running safely without input".to_owned(),
                        ),
                        (OutputStreamState::Active(_), InputStreamState::Error(e)) => {
                            (LED_RED, format!("Input error: {e}"))
                        }
                    };

                    egui::Frame::NONE
                        .fill(Color32::from_rgb(22, 25, 34))
                        .corner_radius(CornerRadius::same(5))
                        .inner_margin(egui::Margin::symmetric(9, 6))
                        .stroke(Stroke::new(
                            1.0_f32,
                            Color32::from_rgba_unmultiplied(
                                status_col.r(),
                                status_col.g(),
                                status_col.b(),
                                110,
                            ),
                        ))
                        .show(ui, |ui| {
                            ui.set_width(panel_w - 20.0);
                            ui.horizontal(|ui| {
                                let (dot_r, _) =
                                    ui.allocate_exact_size(vec2(8.0, 12.0), Sense::empty());
                                ui.painter().circle_filled(dot_r.center(), 3.5, status_col);
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(status_text).size(10.5).color(TEXT_PRIMARY),
                                    )
                                    .truncate(),
                                );
                            });
                        });

                    if let Some(notice) = &snap.last_notice {
                        ui.label(RichText::new(notice).size(9.5).color(ACCENT_AMBER));
                    }

                    // --- 0. DRIVER ARCHITECTURE SELECTOR (ASIO Ultra-Low Latency vs WASAPI Shared) ---
                    if snap.asio_available {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new("DRIVER")
                                    .size(10.0)
                                    .strong()
                                    .color(TEXT_MUTED),
                            );
                            if draw_audio_option_pill(
                                ui,
                                "ASIO (Lowest Latency)",
                                snap.config.driver_kind == AudioDriverKind::Asio,
                            ) {
                                audio.set_driver_kind(AudioDriverKind::Asio);
                            }
                            if draw_audio_option_pill(
                                ui,
                                "WASAPI (Shared)",
                                snap.config.driver_kind == AudioDriverKind::Wasapi,
                            ) {
                                audio.set_driver_kind(AudioDriverKind::Wasapi);
                            }

                            if snap.active_driver_kind == AudioDriverKind::Asio {
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        let cp_btn = egui::Button::new(
                                            RichText::new("ASIO Panel")
                                                .size(10.0)
                                                .color(TEXT_PRIMARY),
                                        )
                                        .fill(PILL_BG)
                                        .stroke(Stroke::new(1.0_f32, BAR_BORDER))
                                        .corner_radius(CornerRadius::same(4))
                                        .min_size(vec2(72.0, 20.0));
                                        if ui
                                            .add(cp_btn)
                                            .on_hover_text(
                                                "Open native hardware ASIO Control Panel",
                                            )
                                            .clicked()
                                        {
                                            audio.open_asio_control_panel();
                                        }
                                    },
                                );
                            }
                        });
                    }

                    if snap.config.driver_kind == AudioDriverKind::Asio && snap.asio_available {
                        // --- ASIO DRIVER LIST ---
                        ui.label(
                            RichText::new("ASIO HARDWARE DRIVER (Full-Duplex)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_asio_list")
                            .max_height(132.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                // Explicit "No Input (Safe Offline)" toggle row in ASIO mode too
                                let no_in = !snap.config.asio_enable_input;
                                if draw_audio_device_row(
                                    ui,
                                    "Mute / Disable Hardware Input (Output Only)",
                                    no_in,
                                    false,
                                ) {
                                    audio.set_asio_enable_input(false);
                                }

                                for drv_name in &snap.asio_drivers {
                                    let selected = snap.config.asio_enable_input
                                        && snap.config.asio_driver.as_deref()
                                            == Some(drv_name.as_str());
                                    if draw_audio_device_row(ui, drv_name, selected, false) {
                                        audio.set_asio_driver(Some(drv_name.clone()));
                                    }
                                }
                            });
                    } else {
                        // --- 1. WASAPI INPUT DEVICE SELECTOR ---
                        ui.label(
                            RichText::new("AUDIO INPUT DEVICE (Guitar / Interface)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_in_list")
                            .max_height(142.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                let none_selected = snap.config.input_device.is_none();
                                if draw_audio_device_row(
                                    ui,
                                    "None (No Input — Safe Offline / Output Only)",
                                    none_selected,
                                    false,
                                ) {
                                    audio.set_input_device(None);
                                }

                                if let Some(saved_in) = &snap.config.input_device {
                                    let online = snap.input_devices.iter().any(|d| d == saved_in);
                                    if online {
                                        draw_audio_device_row(ui, saved_in, true, false);
                                    } else {
                                        draw_audio_device_row(
                                            ui,
                                            &format!("{saved_in}  [Saved · Offline]"),
                                            true,
                                            true,
                                        );
                                    }
                                }

                                for dev_name in &snap.input_devices {
                                    if snap.config.input_device.as_deref()
                                        == Some(dev_name.as_str())
                                    {
                                        continue;
                                    }
                                    if draw_audio_device_row(ui, dev_name, false, false) {
                                        audio.set_input_device(Some(dev_name.clone()));
                                    }
                                }
                            });
                    }

                    // --- 2. INPUT CHANNEL ROUTING + LIVE HARDWARE DI METER ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("INPUT CH")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for mode in [
                            InputChannelMode::Ch1,
                            InputChannelMode::Ch2,
                            InputChannelMode::SumLR,
                        ] {
                            let active = snap.config.input_channel == mode;
                            if draw_audio_option_pill(ui, mode.label(), active) {
                                audio.set_input_channel(mode);
                            }
                        }

                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            let (m_rect, _) =
                                ui.allocate_exact_size(vec2(104.0, 14.0), Sense::empty());
                            paint_segmented_meter_bar(ui.painter(), m_rect, raw_in_db);
                            ui.label(
                                RichText::new("DI")
                                    .size(9.5)
                                    .monospace()
                                    .color(TEXT_MUTED),
                            );
                        });
                    });

                    // --- 3. WASAPI OUTPUT DEVICE SELECTOR (ASIO uses same hardware interface) ---
                    if snap.config.driver_kind == AudioDriverKind::Wasapi || !snap.asio_available {
                        ui.label(
                            RichText::new("AUDIO OUTPUT DEVICE (Monitors / Headphones)")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        egui::ScrollArea::vertical()
                            .id_salt("audio_out_list")
                            .max_height(96.0)
                            .auto_shrink([false, true])
                            .show(ui, |ui| {
                                ui.spacing_mut().item_spacing.y = 3.0;

                                let def_label = match &snap.default_output_name {
                                    Some(n) => format!("System Default ({n})"),
                                    None => "System Default".to_owned(),
                                };
                                if draw_audio_device_row(
                                    ui,
                                    &def_label,
                                    snap.config.output_device.is_none(),
                                    false,
                                ) {
                                    audio.set_output_device(None);
                                }

                                for dev_name in &snap.output_devices {
                                    let selected = snap.config.output_device.as_deref()
                                        == Some(dev_name.as_str());
                                    if draw_audio_device_row(ui, dev_name, selected, false) {
                                        audio.set_output_device(Some(dev_name.clone()));
                                    }
                                }
                            });
                    }

                    // --- 4. SAMPLE RATE & LOW-LATENCY BUFFER SIZE ---
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("RATE")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for &(rate, lbl) in &[
                            (44_100_u32, "44.1k"),
                            (48_000_u32, "48k"),
                            (96_000_u32, "96k"),
                        ] {
                            if draw_audio_option_pill(ui, lbl, snap.config.sample_rate == rate) {
                                audio.set_sample_rate(rate);
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("LATENCY BUF")
                                .size(10.0)
                                .strong()
                                .color(TEXT_MUTED),
                        );
                        for pref in [
                            BufferSizePref::Auto,
                            BufferSizePref::Fixed(16),
                            BufferSizePref::Fixed(32),
                            BufferSizePref::Fixed(64),
                            BufferSizePref::Fixed(128),
                            BufferSizePref::Fixed(256),
                            BufferSizePref::Fixed(512),
                        ] {
                            let lbl = if pref == BufferSizePref::Auto {
                                "Auto (Min)".to_owned()
                            } else {
                                pref.label()
                            };
                            if draw_audio_option_pill(ui, &lbl, snap.config.buffer_size == pref) {
                                audio.set_buffer_size(pref);
                            }
                        }
                    });
                });
        });
}

fn draw_audio_device_row(ui: &mut egui::Ui, label: &str, selected: bool, offline: bool) -> bool {
    let w = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(vec2(w, 22.0), Sense::click());
    let resp = resp.on_hover_cursor(CursorIcon::PointingHand);

    if ui.is_rect_visible(rect) {
        let p = ui.painter();
        let bg = if selected {
            if offline {
                Color32::from_rgba_unmultiplied(245, 158, 11, 32)
            } else {
                Color32::from_rgba_unmultiplied(245, 158, 11, 44)
            }
        } else if resp.hovered() {
            PILL_BG_HOVER
        } else {
            PILL_BG
        };
        let border = if selected {
            ACCENT_AMBER
        } else if resp.hovered() {
            Color32::from_rgb(0x46, 0x4F, 0x66)
        } else {
            BAR_BORDER
        };
        p.rect_filled(rect, CornerRadius::same(4), bg);
        p.rect_stroke(
            rect,
            CornerRadius::same(4),
            Stroke::new(1.0_f32, border),
            StrokeKind::Inside,
        );

        let dot_col = if selected && !offline {
            LED_GREEN
        } else if offline {
            ACCENT_AMBER
        } else {
            LED_DIM
        };
        p.circle_filled(pos2(rect.left() + 10.0, rect.center().y), 3.0, dot_col);

        let text_col = if selected {
            VECTOR_ACTIVE
        } else {
            TEXT_PRIMARY
        };
        let galley = p.layout_no_wrap(label.to_owned(), FontId::proportional(10.5), text_col);
        let text_clip = Rect::from_min_max(
            pos2(rect.left() + 19.0, rect.top()),
            pos2(rect.right() - 6.0, rect.bottom()),
        );
        p.with_clip_rect(text_clip).galley(
            pos2(rect.left() + 20.0, rect.center().y - galley.size().y * 0.5),
            galley,
            text_col,
        );
    }

    resp.clicked()
}

fn draw_audio_option_pill(ui: &mut egui::Ui, label: &str, active: bool) -> bool {
    let fill = if active { ACCENT_AMBER } else { PILL_BG };
    let text_col = if active {
        Color32::from_rgb(16, 18, 24)
    } else {
        TEXT_PRIMARY
    };
    let border = if active { ACCENT_AMBER } else { BAR_BORDER };
    let btn = egui::Button::new(RichText::new(label).size(10.0).strong().color(text_col))
        .fill(fill)
        .stroke(Stroke::new(1.0_f32, border))
        .corner_radius(CornerRadius::same(4))
        .min_size(vec2(32.0, 20.0));
    ui.add(btn).clicked()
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

        // Verify exact pixel RGBA preservation at (0,0) and (1,0)
        assert_eq!(color_img.pixels[0], Color32::from_rgba_unmultiplied(0, 0, 0, 255));
        assert_eq!(
            color_img.pixels[1],
            Color32::from_rgba_unmultiplied(50, 0, 35, 128)
        );

        // Verify headless egui::Context texture upload succeeds with exact dimensions
        let ctx = egui::Context::default();
        let tex = load_png_texture(&ctx, "test_rgba_4x3", &png_bytes);
        assert_eq!(tex.size(), [4, 3]);

        // Verify corrupt bytes fail cleanly
        assert!(decode_png_rgba(b"not a png").is_err());
    }

    #[test]
    fn test_filmstrip_frame_index_and_uv_bounds() {
        const FRAMES: usize = 61;

        // Exact boundary and midpoint checks: norm = 0.0, 0.5, 1.0
        let f0 = filmstrip_frame_index(0.0, FRAMES);
        let f_mid = filmstrip_frame_index(0.5, FRAMES);
        let f1 = filmstrip_frame_index(1.0, FRAMES);
        assert_eq!(f0, 0);
        assert_eq!(f_mid, 30);
        assert_eq!(f1, 60);

        let uv0 = filmstrip_uv_rect(f0, FRAMES);
        let uv_mid = filmstrip_uv_rect(f_mid, FRAMES);
        let uv1 = filmstrip_uv_rect(f1, FRAMES);

        assert!((uv0.min.x - 0.0).abs() < 1e-6);
        assert!((uv0.max.x - 1.0).abs() < 1e-6);
        assert!((uv0.min.y - 0.0).abs() < 1e-6);
        assert!((uv0.max.y - (1.0 / 61.0)).abs() < 1e-6);

        assert!((uv_mid.min.y - (30.0 / 61.0)).abs() < 1e-6);
        assert!((uv_mid.max.y - (31.0 / 61.0)).abs() < 1e-6);

        assert!((uv1.min.y - (60.0 / 61.0)).abs() < 1e-6);
        assert!((uv1.max.y - 1.0).abs() < 1e-6);

        // Every frame stays strictly inside 0.0..=1.0 and tiles contiguously
        for frame in 0..FRAMES {
            let uv = filmstrip_uv_rect(frame, FRAMES);
            assert!(uv.min.x >= 0.0 && uv.max.x <= 1.0);
            assert!(uv.min.y >= 0.0 && uv.max.y <= 1.0);
            assert!(uv.min.y < uv.max.y);
            if frame > 0 {
                let prev = filmstrip_uv_rect(frame - 1, FRAMES);
                assert!((uv.min.y - prev.max.y).abs() < 1e-6);
            }
        }

        // Clamping & NaN safety
        assert_eq!(filmstrip_frame_index(-0.5, FRAMES), 0);
        assert_eq!(filmstrip_frame_index(1.75, FRAMES), 60);
        assert_eq!(filmstrip_frame_index(f32::NAN, FRAMES), 0);

        // 2-frame hardware switch strip bounds
        let sw_off = filmstrip_uv_rect(0, 2);
        let sw_on = filmstrip_uv_rect(1, 2);
        assert_eq!(sw_off, Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 0.5)));
        assert_eq!(sw_on, Rect::from_min_max(pos2(0.0, 0.5), pos2(1.0, 1.0)));
    }

    #[test]
    fn test_sprite_rect_scaling_and_viewport_fit() {
        let sr = SpriteRect::new(100.0, 200.0, 104.0, 104.0);

        // 1:1 native window with 40 px top bar
        let r1 = sr.to_egui_rect(pos2(0.0, TOP_BAR_HEIGHT), 1.0);
        assert_eq!(r1.min, pos2(100.0, 240.0));
        assert_eq!(r1.max, pos2(204.0, 344.0));
        assert!((r1.width() - 104.0).abs() < 1e-5);
        assert!((r1.height() - 104.0).abs() < 1e-5);

        // 0.5× scaled with offset origin
        let r_half = sr.to_egui_rect(pos2(20.0, 50.0), 0.5);
        assert_eq!(r_half.min, pos2(70.0, 150.0));
        assert_eq!(r_half.max, pos2(122.0, 202.0));

        // 1.5× HiDPI / enlarged viewport
        let r_big = sr.to_egui_rect(pos2(10.0, 40.0), 1.5);
        assert_eq!(r_big.min, pos2(160.0, 340.0));
        assert_eq!(r_big.max, pos2(316.0, 496.0));

        // Aspect-preserving canvas fit on wider viewport
        let wide = Rect::from_min_size(pos2(0.0, 40.0), vec2(1600.0, 640.0));
        let (origin, scale, canvas_rect) = compute_canvas_viewport(wide);
        assert!((scale - 1.0).abs() < 1e-5);
        assert!((origin.x - 240.0).abs() < 1e-4);
        assert!((origin.y - 40.0).abs() < 1e-4);
        assert!((canvas_rect.width() - CANVAS_WIDTH).abs() < 1e-4);
        assert!((canvas_rect.height() - CANVAS_HEIGHT).abs() < 1e-4);

        // Default layout sanity
        let layout = AmpLayoutSpec::default();
        for w in layout.knobs.windows(2) {
            assert!(w[0].x < w[1].x);
            assert!(w[0].w > 0.0 && w[0].h > 0.0);
        }
        assert!(layout.cab_bar_y > 500.0 && layout.cab_bar_y < CANVAS_HEIGHT);
    }
}
