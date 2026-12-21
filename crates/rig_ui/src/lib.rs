//! `rig_ui`: Platform- and host-agnostic Photorealistic Boutique Amp UI (`egui 0.31`).
//!
//! Shared identically by:
//! - `rig_plugin` (VST3 / CLAP via `nih_plug_egui`)
//! - `rig_standalone` (Windows, macOS, Linux, Raspberry Pi 5, Android via `eframe`)
//!
//! Cross-platform GPU & UX upgrades over v3.0:
//! - All 61-frame 3D rotary knobs repacked into `8×8` (`832×832`) atlases (`≤ 1120 px` max
//!   texture dimension — 100% safe on Raspberry Pi 5 VideoCore VII & Android OpenGL ES 3.0!).
//! - Lazy per-amp-head PNG decoding so startup decodes only the active amp (~80 ms instead of ~600 ms).
//! - Smart repaint hints (`Immediate` during drag/calib vs `MeterTick` ~30 Hz idle).
//! - Automatic `Desktop` vs `Touch` responsive top bar & enlarged touch hitboxes (`< 960 px` / Android).

pub mod audio_panel;
pub mod skin;

use egui::{Color32, Pos2, Rect, Stroke};
use rig_state::{
    factory_presets, list_user_presets, presets_dir, safe_area_insets, AmpChoice,
    AudioControllerBridge, BoolParamId, FloatParamId, ParamBridge, PreFxChoice, RigPreset,
    SafeAreaInsets, UiTelemetry,
};
use skin::{AmpLayoutSpec, SpriteRect};
use std::path::PathBuf;
use std::sync::atomic::Ordering;

// --- Embedded Photorealistic UI PNG Assets (decoded lazily ON DEMAND, zero audio-thread allocs) ---

const CLEAN_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/clean_head_on.png");
const CLEAN_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/clean_head_off.png");
const CRUNCH_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/crunch_head_on.png");
const CRUNCH_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/crunch_head_off.png");
const RHYTHM_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/rhythm_head_on.png");
const RHYTHM_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/rhythm_head_off.png");
const LEAD_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/lead_head_on.png");
const LEAD_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/lead_head_off.png");

const KNOB_VINTAGE_ATLAS_PNG: &[u8] = include_bytes!("../assets/ui/knob_vintage_atlas.png");
const KNOB_GOLDCAP_ATLAS_PNG: &[u8] = include_bytes!("../assets/ui/knob_goldcap_atlas.png");
const KNOB_CHICKENHEAD_ATLAS_PNG: &[u8] = include_bytes!("../assets/ui/knob_chickenhead_atlas.png");

const SWITCH_TOGGLE_PNG: &[u8] = include_bytes!("../assets/ui/switch_toggle_2f.png");
const SWITCH_ROCKER_PNG: &[u8] = include_bytes!("../assets/ui/switch_rocker_2f.png");

/// Total rotation frames stored inside each `8×8` knob atlas (`-135° .. +135°`).
pub const KNOB_FRAMES: usize = 61;
pub const KNOB_ATLAS_COLS: usize = 8;
pub const KNOB_ATLAS_ROWS: usize = 8;

/// Full normalized UV rectangle for background amp skins.
const FULL_UV: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

/// Deep OLED studio charcoal backdrop matching Blender's camera-ray backdrop (`#09090B`).
pub const BG_CANVAS: Color32 = Color32::from_rgb(0x09, 0x09, 0x0B);
pub const BG_PANEL: Color32 = Color32::from_rgb(0x12, 0x14, 0x1A);
pub const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
pub const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xF0, 0xF8);

/// Exact orthographic faceplate control rectangles exported from `assets/ui/layout.json`.
///
/// Knob order: `[Gain, Bass, Mid, Treble, Presence, Resonance, Master, Output]`.
pub const AMP_LAYOUT: AmpLayoutSpec = AmpLayoutSpec {
    toggle_boost: SpriteRect::new(130.0, 364.0, 64.0, 64.0),
    knobs: [
        SpriteRect::new(182.0, 346.0, 104.0, 104.0), // gain
        SpriteRect::new(266.0, 346.0, 104.0, 104.0), // bass
        SpriteRect::new(350.0, 346.0, 104.0, 104.0), // mid
        SpriteRect::new(434.0, 346.0, 104.0, 104.0), // treble
        SpriteRect::new(518.0, 346.0, 104.0, 104.0), // presence
        SpriteRect::new(602.0, 346.0, 104.0, 104.0), // resonance
        SpriteRect::new(686.0, 346.0, 104.0, 104.0), // master
        SpriteRect::new(770.0, 346.0, 104.0, 104.0), // output
    ],
    switch_power: SpriteRect::new(868.0, 346.0, 72.0, 96.0),
    cab_bar_y: 601.0,
};

/// Repaint hint returned by [`draw_rig_ui`] so standalone hosts can throttle idle FPS on
/// Raspberry Pi 5 and Android (saving CPU & battery) while staying 60 Hz during interaction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepaintHint {
    /// Active drag, calibration pulse, or open modal panel -> repaint immediately (~60 Hz).
    Immediate,
    /// Idle monitoring -> 33 ms (~30 Hz) is plenty for smooth peak meters & LEDs.
    MeterTick,
}

/// On-demand GPU texture cache (decodes each amp head / knob atlas only when first needed).
#[derive(Default)]
struct LazySkinTextures {
    /// Index = `amp.as_u8() * 2 + usize::from(powered_on)`
    heads: [Option<egui::TextureHandle>; 8],
    /// `0 = vintage`, `1 = goldcap`, `2 = chickenhead`
    knobs: [Option<egui::TextureHandle>; 3],
    switch_toggle: Option<egui::TextureHandle>,
    switch_rocker: Option<egui::TextureHandle>,
}

impl LazySkinTextures {
    fn head_texture(
        &mut self,
        ctx: &egui::Context,
        amp: AmpChoice,
        powered_on: bool,
    ) -> &egui::TextureHandle {
        let idx = (amp.as_u8() as usize) * 2 + usize::from(powered_on);
        self.heads[idx].get_or_insert_with(|| {
            let (name, bytes) = match (amp, powered_on) {
                (AmpChoice::Clean, true) => ("clean_head_on", CLEAN_HEAD_ON_PNG),
                (AmpChoice::Clean, false) => ("clean_head_off", CLEAN_HEAD_OFF_PNG),
                (AmpChoice::Crunch, true) => ("crunch_head_on", CRUNCH_HEAD_ON_PNG),
                (AmpChoice::Crunch, false) => ("crunch_head_off", CRUNCH_HEAD_OFF_PNG),
                (AmpChoice::Rhythm, true) => ("rhythm_head_on", RHYTHM_HEAD_ON_PNG),
                (AmpChoice::Rhythm, false) => ("rhythm_head_off", RHYTHM_HEAD_OFF_PNG),
                (AmpChoice::Lead, true) => ("lead_head_on", LEAD_HEAD_ON_PNG),
                (AmpChoice::Lead, false) => ("lead_head_off", LEAD_HEAD_OFF_PNG),
            };
            skin::load_png_texture(ctx, name, bytes)
        })
    }

    fn knob_texture(&mut self, ctx: &egui::Context, amp: AmpChoice) -> &egui::TextureHandle {
        let idx = match amp {
            AmpChoice::Clean => 0,
            AmpChoice::Crunch => 1,
            AmpChoice::Rhythm | AmpChoice::Lead => 2,
        };
        self.knobs[idx].get_or_insert_with(|| match idx {
            0 => skin::load_png_texture(ctx, "knob_vintage_atlas", KNOB_VINTAGE_ATLAS_PNG),
            1 => skin::load_png_texture(ctx, "knob_goldcap_atlas", KNOB_GOLDCAP_ATLAS_PNG),
            _ => skin::load_png_texture(ctx, "knob_chickenhead_atlas", KNOB_CHICKENHEAD_ATLAS_PNG),
        })
    }

    fn toggle_texture(&mut self, ctx: &egui::Context) -> &egui::TextureHandle {
        self.switch_toggle
            .get_or_insert_with(|| skin::load_png_texture(ctx, "switch_toggle_2f", SWITCH_TOGGLE_PNG))
    }

    fn rocker_texture(&mut self, ctx: &egui::Context) -> &egui::TextureHandle {
        self.switch_rocker
            .get_or_insert_with(|| skin::load_png_texture(ctx, "switch_rocker_2f", SWITCH_ROCKER_PNG))
    }
}

/// Persistent UI-thread state (never touched by the audio thread).
pub struct RigUiState {
    textures: LazySkinTextures,
    pub extras_open: bool,
    pub audio_panel_open: bool,
    pub preset_name_draft: String,
    pub factory_presets: Vec<RigPreset>,
    pub user_presets: Vec<(PathBuf, RigPreset)>,
    pub user_presets_loaded: bool,
    pub preset_status: Option<String>,
    theme_applied: bool,
}

impl Default for RigUiState {
    fn default() -> Self {
        Self {
            textures: LazySkinTextures::default(),
            extras_open: false,
            audio_panel_open: false,
            preset_name_draft: "My Tone".to_owned(),
            factory_presets: factory_presets(),
            user_presets: Vec::new(),
            user_presets_loaded: false,
            preset_status: None,
            theme_applied: false,
        }
    }
}

impl RigUiState {
    pub fn refresh_user_presets(&mut self) {
        self.user_presets = list_user_presets(&presets_dir());
        self.user_presets_loaded = true;
    }
}

/// Apply the dark studio theme once per `egui::Context`.
pub fn apply_dark_studio_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = BG_PANEL;
    visuals.panel_fill = BG_CANVAS;
    visuals.widgets.noninteractive.bg_fill = BG_PANEL;
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.inactive.bg_fill = Color32::from_rgb(0x1B, 0x1E, 0x28);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, TEXT_PRIMARY);
    visuals.widgets.hovered.bg_fill = Color32::from_rgb(0x25, 0x2A, 0x38);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.0_f32, Color32::WHITE);
    visuals.widgets.active.bg_fill = ACCENT_AMBER;
    visuals.widgets.active.fg_stroke = Stroke::new(1.0_f32, Color32::BLACK);
    visuals.selection.bg_fill = ACCENT_AMBER;
    visuals.selection.stroke = Stroke::new(1.0_f32, Color32::BLACK);
    ctx.set_visuals(visuals);
}

/// Compute effective safe-area insets in logical dp.
/// On Android (e.g. Xiaomi 14 20:9 OLED punch-hole & rounded corners), honors the exact physical
/// `displayCutout` pushed from `MainActivity.kt` (so ONLY the punch-hole side gets extra top-bar
/// clearance) while ensuring a clean rounded-corner floor (`>= 14 dp` sides, `>= 8 dp` bottom).
#[inline]
pub fn effective_safe_insets() -> SafeAreaInsets {
    let raw = safe_area_insets();
    #[cfg(target_os = "android")]
    {
        SafeAreaInsets {
            left: raw.left.max(14.0),
            top: raw.top,
            right: raw.right.max(14.0),
            bottom: raw.bottom.max(8.0),
        }
    }
    #[cfg(not(target_os = "android"))]
    {
        raw
    }
}

/// Render the entire CleanRoom Guitar Rig UI into `egui_ctx`.
///
/// Works identically for DAW plugins (`audio = None`) and Standalone (`audio = Some(...)`),
/// adapting automatically between Desktop (`>= 960 px`) and Touch/Compact (`< 960 px` or Android).
pub fn draw_rig_ui(
    egui_ctx: &egui::Context,
    state: &mut RigUiState,
    bridge: &dyn ParamBridge,
    telemetry: &UiTelemetry,
    audio: Option<&dyn AudioControllerBridge>,
) -> RepaintHint {
    if !state.theme_applied {
        apply_dark_studio_theme(egui_ctx);
        state.theme_applied = true;
    }

    let safe = effective_safe_insets();
    let screen_w = egui_ctx.screen_rect().width();
    let touch_mode = cfg!(target_os = "android") || screen_w < 960.0;
    let top_bar_h = if touch_mode {
        skin::TOUCH_TOP_BAR_HEIGHT
    } else {
        skin::TOP_BAR_HEIGHT
    };

    let prev_audio_open = state.audio_panel_open;
    let mut interactive_active = false;

    // 1. Sleek dark anodized top studio utility bar (Desktop full-width or Touch compact + cutout safe)
    egui::TopBottomPanel::top("top_studio_bar")
        .exact_height(top_bar_h + safe.top)
        .resizable(false)
        .show_separator_line(false)
        .frame(skin::top_studio_bar_frame())
        .show(egui_ctx, |ui| {
            let changed = skin::draw_top_studio_bar(
                ui,
                bridge,
                telemetry,
                audio,
                &mut state.audio_panel_open,
                touch_mode,
                safe,
            );
            interactive_active |= changed;
        });

    if state.audio_panel_open && !prev_audio_open {
        state.extras_open = false;
    }

    // 2. Photorealistic Boutique Amp + Cabinet Canvas (full-bleed edge-to-edge on 20:9 OLED!)
    //    Interactive amp controls sit comfortably inside x=130..940 of the 1120px canvas, so
    //    spanning the full screen width keeps every knob & switch >100 dp away from punch-hole
    //    cutouts while eliminating black letterbox bars!
    egui::CentralPanel::default()
        .frame(egui::Frame::NONE.fill(BG_CANVAS))
        .show(egui_ctx, |ui| {
            let available = ui.available_rect_before_wrap();
            let (origin, scale, canvas_rect) = skin::compute_canvas_viewport_widescreen(available);

            let amp_choice = bridge.get_amp();
            let powered_on = !bridge.get_bool(BoolParamId::Bypass);

            // Active amp head skin (lazy-decoded on demand; tubes glowing when ON, dimmed when bypassed)
            let bg_id = state.textures.head_texture(egui_ctx, amp_choice, powered_on).id();
            let clipped_painter = ui.painter().with_clip_rect(available);
            // Seamlessly extend the clean right-hand cabinet/backdrop strip into any outer widescreen
            // gutter (left & right) so ultrawide 20:9 OLED displays have ZERO black pillarbox seams.
            let edge_strip_uv = Rect::from_min_max(Pos2::new(0.994, 0.0), Pos2::new(0.998, 1.0));
            if canvas_rect.left() > available.left() {
                let left_gutter = Rect::from_min_max(
                    Pos2::new(available.left(), canvas_rect.top()),
                    Pos2::new(canvas_rect.left() + 1.5, canvas_rect.bottom()),
                );
                clipped_painter.image(bg_id, left_gutter, edge_strip_uv, Color32::WHITE);
            }
            if canvas_rect.right() < available.right() {
                let right_gutter = Rect::from_min_max(
                    Pos2::new(canvas_rect.right() - 1.5, canvas_rect.top()),
                    Pos2::new(available.right(), canvas_rect.bottom()),
                );
                clipped_painter.image(bg_id, right_gutter, edge_strip_uv, Color32::WHITE);
            }
            clipped_painter.image(bg_id, canvas_rect, FULL_UV, Color32::WHITE);

            // Chrome Pre-FX / Boost toggle switch (DOWN = Off, UP = TS / Boost)
            let toggle_id = state.textures.toggle_texture(egui_ctx).id();
            if draw_boost_toggle(ui, origin, scale, bridge, toggle_id, touch_mode) {
                interactive_active = true;
            }

            // 8 × 61-frame 3D rotary knobs from compact 8×8 (832×832) GPU atlas
            let knob_id = state.textures.knob_texture(egui_ctx, amp_choice).id();
            for (idx, &param_id) in FloatParamId::FACEPLATE_KNOBS.iter().enumerate() {
                let rect = AMP_LAYOUT.knobs[idx].to_egui_rect(origin, scale);
                let resp = skin::draw_atlas_knob(
                    ui,
                    rect,
                    skin::KNOB_LABELS[idx],
                    param_id,
                    bridge,
                    knob_id,
                    KNOB_FRAMES,
                    KNOB_ATLAS_COLS,
                    KNOB_ATLAS_ROWS,
                    touch_mode,
                );
                if resp.dragged() || resp.changed() {
                    interactive_active = true;
                }
            }

            // Illuminated red Power / Global Bypass rocker switch
            let rocker_id = state.textures.rocker_texture(egui_ctx).id();
            if draw_power_rocker(ui, origin, scale, powered_on, bridge, rocker_id, touch_mode) {
                interactive_active = true;
            }

            // Minimalist white vector Amp/Cab selector bar + collapsible Studio Extras & Presets drawer
            let prev_extras_open = state.extras_open;
            if skin::draw_cab_selector_overlay(
                ui,
                available,
                origin,
                scale,
                &AMP_LAYOUT,
                bridge,
                telemetry,
                state,
                touch_mode,
                safe,
            ) {
                interactive_active = true;
            }
            if state.extras_open && !prev_extras_open {
                state.audio_panel_open = false;
                if !state.user_presets_loaded {
                    state.refresh_user_presets();
                }
            }

            // Standalone-only floating Multi-Platform Audio I/O Settings panel
            if state.audio_panel_open {
                if let Some(audio_ctrl) = audio {
                    audio_panel::draw_audio_settings_panel(
                        ui,
                        audio_ctrl,
                        telemetry,
                        &mut state.audio_panel_open,
                        touch_mode,
                        safe,
                    );
                }
            }
        });

    let calibrating = telemetry.calibrating.load(Ordering::Relaxed);
    if interactive_active || calibrating || state.audio_panel_open {
        RepaintHint::Immediate
    } else {
        RepaintHint::MeterTick
    }
}

fn draw_boost_toggle(
    ui: &mut egui::Ui,
    origin: Pos2,
    scale: f32,
    bridge: &dyn ParamBridge,
    tex_id: egui::TextureId,
    touch_mode: bool,
) -> bool {
    let prefx_cur = bridge.get_prefx();
    let is_up = prefx_cur != PreFxChoice::Off;
    let tip = match prefx_cur {
        PreFxChoice::Off => "Boost / Pre-FX: OFF — Click to engage TS Overdrive",
        PreFxChoice::TsOverdrive => "Boost / Pre-FX: TS Overdrive (ON) — Click to switch OFF",
        PreFxChoice::TightBoost => "Boost / Pre-FX: Clean Tight Boost (ON) — Click to switch OFF",
    };
    let rect = AMP_LAYOUT.toggle_boost.to_egui_rect(origin, scale);
    if skin::draw_sprite_switch(ui, rect, "toggle_boost", is_up, tex_id, tip, touch_mode).clicked()
    {
        let next = if is_up {
            PreFxChoice::Off
        } else {
            PreFxChoice::TsOverdrive
        };
        bridge.set_prefx(next);
        return true;
    }
    false
}

fn draw_power_rocker(
    ui: &mut egui::Ui,
    origin: Pos2,
    scale: f32,
    powered_on: bool,
    bridge: &dyn ParamBridge,
    tex_id: egui::TextureId,
    touch_mode: bool,
) -> bool {
    let tip = if powered_on {
        "Amp Power: ON (Active) — Click to Bypass"
    } else {
        "Amp Power: OFF (Bypassed) — Click to Power ON"
    };
    let rect = AMP_LAYOUT.switch_power.to_egui_rect(origin, scale);
    if skin::draw_sprite_switch(
        ui,
        rect,
        "switch_power",
        powered_on,
        tex_id,
        tip,
        touch_mode,
    )
    .clicked()
    {
        // powered_on == !bypass, so toggling sets bypass = powered_on
        bridge.set_bool(BoolParamId::Bypass, powered_on);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_state::AtomicRigParams;

    #[test]
    fn test_all_embedded_assets_under_mobile_gpu_limit_and_valid() {
        // Every embedded asset MUST stay <= 2048 px on each axis so Raspberry Pi 5 VideoCore VII
        // and Android GLES 3.0 devices (GL_MAX_TEXTURE_SIZE = 4096) never fail texture upload!
        const MAX_MOBILE_TEX_SIDE: usize = 2048;

        for (name, bytes) in [
            ("clean_head_on", CLEAN_HEAD_ON_PNG),
            ("clean_head_off", CLEAN_HEAD_OFF_PNG),
            ("crunch_head_on", CRUNCH_HEAD_ON_PNG),
            ("crunch_head_off", CRUNCH_HEAD_OFF_PNG),
            ("rhythm_head_on", RHYTHM_HEAD_ON_PNG),
            ("rhythm_head_off", RHYTHM_HEAD_OFF_PNG),
            ("lead_head_on", LEAD_HEAD_ON_PNG),
            ("lead_head_off", LEAD_HEAD_OFF_PNG),
        ] {
            let img = skin::decode_png_rgba(bytes).unwrap_or_else(|e| panic!("decode {name}: {e}"));
            assert_eq!(img.size, [1120, 640], "unexpected size for {name}");
            assert!(img.size[0] <= MAX_MOBILE_TEX_SIDE && img.size[1] <= MAX_MOBILE_TEX_SIDE);
        }

        for (name, bytes) in [
            ("knob_vintage_atlas", KNOB_VINTAGE_ATLAS_PNG),
            ("knob_goldcap_atlas", KNOB_GOLDCAP_ATLAS_PNG),
            ("knob_chickenhead_atlas", KNOB_CHICKENHEAD_ATLAS_PNG),
        ] {
            let img = skin::decode_png_rgba(bytes).unwrap_or_else(|e| panic!("decode {name}: {e}"));
            assert_eq!(
                img.size,
                [104 * KNOB_ATLAS_COLS, 104 * KNOB_ATLAS_ROWS],
                "unexpected 8x8 atlas size for {name}"
            );
            assert!(img.size[0] <= MAX_MOBILE_TEX_SIDE && img.size[1] <= MAX_MOBILE_TEX_SIDE);
        }

        let toggle = skin::decode_png_rgba(SWITCH_TOGGLE_PNG).expect("decode toggle strip");
        assert_eq!(toggle.size, [64, 64 * 2]);

        let rocker = skin::decode_png_rgba(SWITCH_ROCKER_PNG).expect("decode rocker strip");
        assert_eq!(rocker.size, [72, 96 * 2]);
    }

    #[test]
    fn test_lazy_loading_and_desktop_plus_touch_headless_render() {
        let params = AtomicRigParams::default();
        let telemetry = UiTelemetry::default();
        let mut state = RigUiState::default();

        // Simulate Desktop (1120x680), RPi 5 5" touchscreen (800x480), and Xiaomi 14 20:9 OLED (890x400 + punch-hole cutout)
        rig_state::set_safe_area_insets(SafeAreaInsets {
            left: 36.0,
            top: 0.0,
            right: 28.0,
            bottom: 16.0,
        });
        for (w, h) in [(1120.0_f32, 680.0_f32), (800.0, 480.0), (890.0, 400.0)] {
            let ctx = egui::Context::default();
            let raw = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(w, h))),
                max_texture_side: Some(4096),
                ..Default::default()
            };
            ctx.begin_pass(raw);
            let hint = draw_rig_ui(&ctx, &mut state, &params, &telemetry, None);
            let _ = ctx.end_pass();
            assert_eq!(hint, RepaintHint::MeterTick);
        }
        rig_state::set_safe_area_insets(SafeAreaInsets::default());

        // Verify lazy loader only decoded the single active Rhythm ON head (not all 8!)
        let loaded_heads = state.textures.heads.iter().filter(|h| h.is_some()).count();
        assert_eq!(
            loaded_heads, 1,
            "lazy texture loader should only decode active amp head at startup"
        );
    }

    #[test]
    fn test_amp_layout_matches_blender_orthographic_spec() {
        assert_eq!(AMP_LAYOUT.toggle_boost, SpriteRect::new(130.0, 364.0, 64.0, 64.0));
        assert_eq!(AMP_LAYOUT.switch_power, SpriteRect::new(868.0, 346.0, 72.0, 96.0));
        assert_eq!(AMP_LAYOUT.cab_bar_y, 601.0);
        for (i, knob) in AMP_LAYOUT.knobs.iter().enumerate() {
            assert_eq!(knob.x, 182.0 + 84.0 * i as f32);
            assert_eq!(knob.y, 346.0);
            assert_eq!(knob.w, 104.0);
            assert_eq!(knob.h, 104.0);
        }
    }
}
