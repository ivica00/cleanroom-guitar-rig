//! Photorealistic Boutique Amp UI (`nih_plug_egui`) for CleanRoom Guitar Rig v3.0.
//!
//! Layout (`1120 × 680` logical pixels):
//! - Top `40 px`: dark anodized studio utility bar (`draw_top_studio_bar`)
//! - Main `1120 × 640`: photorealistic orthographic amp head + cab canvas with
//!   lazy once-per-context GPU texture upload (zero audio-thread allocs, zero per-frame decoding),
//!   chrome Boost toggle, 8 × 61-frame 3D filmstrip rotary knobs, illuminated red Power/Bypass
//!   rocker, and minimalist white vector cab-cloth selector + collapsible `Studio Extras` drawer.

use crate::skin::{self, AmpLayoutSpec, SpriteRect};
use crate::standalone_audio::StandaloneAudioController;
use crate::{AmpChoice, PreFxChoice, RigPluginParams, UiTelemetry};
use nih_plug::prelude::*;
use nih_plug_egui::{
    create_egui_editor,
    egui::{self, Color32, Pos2, Rect, Stroke},
};
use std::sync::Arc;

// --- Embedded Photorealistic UI PNG Assets (decoded lazily ONCE on first UI frame) ---

const CLEAN_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/clean_head_on.png");
const CLEAN_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/clean_head_off.png");
const CRUNCH_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/crunch_head_on.png");
const CRUNCH_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/crunch_head_off.png");
const RHYTHM_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/rhythm_head_on.png");
const RHYTHM_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/rhythm_head_off.png");
const LEAD_HEAD_ON_PNG: &[u8] = include_bytes!("../assets/ui/lead_head_on.png");
const LEAD_HEAD_OFF_PNG: &[u8] = include_bytes!("../assets/ui/lead_head_off.png");

const KNOB_VINTAGE_PNG: &[u8] = include_bytes!("../assets/ui/knob_vintage_strip.png");
const KNOB_GOLDCAP_PNG: &[u8] = include_bytes!("../assets/ui/knob_goldcap_strip.png");
const KNOB_CHICKENHEAD_PNG: &[u8] = include_bytes!("../assets/ui/knob_chickenhead_strip.png");

const SWITCH_TOGGLE_PNG: &[u8] = include_bytes!("../assets/ui/switch_toggle_2f.png");
const SWITCH_ROCKER_PNG: &[u8] = include_bytes!("../assets/ui/switch_rocker_2f.png");

/// Vertical filmstrip frame count for all 3D rotary knob strips (`-135° .. +135°`).
const KNOB_FRAMES: usize = 61;

/// Full normalized UV rectangle for background amp skins.
const FULL_UV: Rect = Rect::from_min_max(Pos2::new(0.0, 0.0), Pos2::new(1.0, 1.0));

/// Studio charcoal backdrop matching Blender's camera-ray backdrop (`#141517`).
const BG_CANVAS: Color32 = Color32::from_rgb(0x14, 0x15, 0x17);
const BG_PANEL: Color32 = Color32::from_rgb(0x12, 0x14, 0x1A);
const ACCENT_AMBER: Color32 = Color32::from_rgb(0xF5, 0x9E, 0x0B);
const TEXT_PRIMARY: Color32 = Color32::from_rgb(0xEC, 0xF0, 0xF8);

/// Exact orthographic faceplate control rectangles exported from `assets/ui/layout.json`.
///
/// Knob order: `[Gain, Bass, Mid, Treble, Presence, Resonance, Master, Output]`.
const AMP_LAYOUT: AmpLayoutSpec = AmpLayoutSpec {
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

/// GPU-resident photorealistic amp skins and 3D hardware sprite strips.
struct AmpSkinTextures {
    clean_on: egui::TextureHandle,
    clean_off: egui::TextureHandle,
    crunch_on: egui::TextureHandle,
    crunch_off: egui::TextureHandle,
    rhythm_on: egui::TextureHandle,
    rhythm_off: egui::TextureHandle,
    lead_on: egui::TextureHandle,
    lead_off: egui::TextureHandle,
    knob_vintage: egui::TextureHandle,
    knob_goldcap: egui::TextureHandle,
    knob_chickenhead: egui::TextureHandle,
    switch_toggle: egui::TextureHandle,
    switch_rocker: egui::TextureHandle,
}

impl AmpSkinTextures {
    /// Decode all 13 embedded PNG assets and upload them once to the active `egui::Context`.
    fn load(ctx: &egui::Context) -> Self {
        Self {
            clean_on: skin::load_png_texture(ctx, "clean_head_on", CLEAN_HEAD_ON_PNG),
            clean_off: skin::load_png_texture(ctx, "clean_head_off", CLEAN_HEAD_OFF_PNG),
            crunch_on: skin::load_png_texture(ctx, "crunch_head_on", CRUNCH_HEAD_ON_PNG),
            crunch_off: skin::load_png_texture(ctx, "crunch_head_off", CRUNCH_HEAD_OFF_PNG),
            rhythm_on: skin::load_png_texture(ctx, "rhythm_head_on", RHYTHM_HEAD_ON_PNG),
            rhythm_off: skin::load_png_texture(ctx, "rhythm_head_off", RHYTHM_HEAD_OFF_PNG),
            lead_on: skin::load_png_texture(ctx, "lead_head_on", LEAD_HEAD_ON_PNG),
            lead_off: skin::load_png_texture(ctx, "lead_head_off", LEAD_HEAD_OFF_PNG),
            knob_vintage: skin::load_png_texture(ctx, "knob_vintage_strip", KNOB_VINTAGE_PNG),
            knob_goldcap: skin::load_png_texture(ctx, "knob_goldcap_strip", KNOB_GOLDCAP_PNG),
            knob_chickenhead: skin::load_png_texture(
                ctx,
                "knob_chickenhead_strip",
                KNOB_CHICKENHEAD_PNG,
            ),
            switch_toggle: skin::load_png_texture(ctx, "switch_toggle_2f", SWITCH_TOGGLE_PNG),
            switch_rocker: skin::load_png_texture(ctx, "switch_rocker_2f", SWITCH_ROCKER_PNG),
        }
    }

    #[inline]
    fn head_texture(&self, amp: AmpChoice, powered_on: bool) -> &egui::TextureHandle {
        match (amp, powered_on) {
            (AmpChoice::Clean, true) => &self.clean_on,
            (AmpChoice::Clean, false) => &self.clean_off,
            (AmpChoice::Crunch, true) => &self.crunch_on,
            (AmpChoice::Crunch, false) => &self.crunch_off,
            (AmpChoice::Rhythm, true) => &self.rhythm_on,
            (AmpChoice::Rhythm, false) => &self.rhythm_off,
            (AmpChoice::Lead, true) => &self.lead_on,
            (AmpChoice::Lead, false) => &self.lead_off,
        }
    }

    #[inline]
    fn knob_texture(&self, amp: AmpChoice) -> &egui::TextureHandle {
        match amp {
            AmpChoice::Clean => &self.knob_vintage,
            AmpChoice::Crunch => &self.knob_goldcap,
            AmpChoice::Rhythm | AmpChoice::Lead => &self.knob_chickenhead,
        }
    }
}

/// Editor-local UI state stored inside `create_egui_editor` (never touched by the audio thread).
#[derive(Default)]
struct UiSkinState {
    textures: Option<AmpSkinTextures>,
    extras_open: bool,
    audio_panel_open: bool,
}

pub fn create_editor(
    params: Arc<RigPluginParams>,
    telemetry: Arc<UiTelemetry>,
    standalone_audio: Option<Arc<StandaloneAudioController>>,
) -> Option<Box<dyn Editor>> {
    let egui_state = params.editor_state.clone();
    create_egui_editor(
        egui_state,
        UiSkinState::default(),
        |egui_ctx, _state| {
            apply_dark_studio_theme(egui_ctx);
        },
        move |egui_ctx, setter, state| {
            // Keep live meters, Gate/Hum LEDs, PDC readout, and Calib pulse responsive while open
            egui_ctx.request_repaint();

            // Lazily upload all embedded photorealistic PNG textures ONCE on the first frame
            let textures = state
                .textures
                .get_or_insert_with(|| AmpSkinTextures::load(egui_ctx));

            let prev_audio_open = state.audio_panel_open;

            // 1. Sleek 40 px dark anodized top studio utility bar
            egui::TopBottomPanel::top("top_studio_bar")
                .exact_height(skin::TOP_BAR_HEIGHT)
                .resizable(false)
                .show_separator_line(false)
                .frame(skin::top_studio_bar_frame())
                .show(egui_ctx, |ui| {
                    skin::draw_top_studio_bar(
                        ui,
                        &params,
                        setter,
                        &telemetry,
                        standalone_audio.as_ref(),
                        &mut state.audio_panel_open,
                    );
                });

            // Keep floating Audio I/O panel and Studio Extras mutually exclusive
            if state.audio_panel_open && !prev_audio_open {
                state.extras_open = false;
            }

            // 2. Photorealistic 1120 × 640 Boutique Amp + Cabinet Canvas
            egui::CentralPanel::default()
                .frame(egui::Frame::NONE.fill(BG_CANVAS))
                .show(egui_ctx, |ui| {
                    let available = ui.available_rect_before_wrap();
                    let (origin, scale, canvas_rect) = skin::compute_canvas_viewport(available);

                    let amp_choice = params.amp_type.value();
                    let powered_on = !params.bypass.value();

                    // Active amp head skin (tubes glowing when ON, dimmed when bypassed)
                    let bg_tex = textures.head_texture(amp_choice, powered_on);
                    ui.painter()
                        .image(bg_tex.id(), canvas_rect, FULL_UV, Color32::WHITE);

                    // Chrome Pre-FX / Boost toggle switch (DOWN = Off, UP = TS / Boost)
                    draw_boost_toggle(ui, origin, scale, &params, setter, &textures.switch_toggle);

                    // 8 × 61-frame 3D filmstrip rotary knobs matching active amp archetype
                    let knob_tex = textures.knob_texture(amp_choice);
                    let knob_params: [&FloatParam; 8] = [
                        &params.gain,
                        &params.bass,
                        &params.mid,
                        &params.treble,
                        &params.presence,
                        &params.resonance,
                        &params.master,
                        &params.output,
                    ];
                    for (idx, param) in knob_params.iter().enumerate() {
                        let rect = AMP_LAYOUT.knobs[idx].to_egui_rect(origin, scale);
                        skin::draw_filmstrip_knob(
                            ui,
                            rect,
                            skin::KNOB_LABELS[idx],
                            param,
                            setter,
                            knob_tex,
                            KNOB_FRAMES,
                        );
                    }

                    // Illuminated red Power / Global Bypass rocker switch
                    draw_power_rocker(
                        ui,
                        origin,
                        scale,
                        powered_on,
                        &params,
                        setter,
                        &textures.switch_rocker,
                    );

                    // Minimalist white vector Amp/Cab selector bar + collapsible Studio Extras drawer
                    let prev_extras_open = state.extras_open;
                    skin::draw_cab_selector_overlay(
                        ui,
                        origin,
                        scale,
                        &AMP_LAYOUT,
                        &params,
                        setter,
                        &mut state.extras_open,
                    );
                    if state.extras_open && !prev_extras_open {
                        state.audio_panel_open = false;
                    }

                    // Standalone-only floating Audio I/O Device Selector panel
                    if state.audio_panel_open {
                        if let Some(audio_ctrl) = standalone_audio.as_ref() {
                            skin::draw_audio_settings_panel(
                                ui,
                                audio_ctrl,
                                &mut state.audio_panel_open,
                            );
                        }
                    }
                });
        },
    )
}

fn draw_boost_toggle(
    ui: &mut egui::Ui,
    origin: Pos2,
    scale: f32,
    params: &RigPluginParams,
    setter: &ParamSetter,
    tex: &egui::TextureHandle,
) {
    let prefx_cur = params.prefx_mode.value();
    let is_up = prefx_cur != PreFxChoice::Off;
    let tip = match prefx_cur {
        PreFxChoice::Off => "Boost / Pre-FX: OFF — Click to engage TS Overdrive",
        PreFxChoice::TsOverdrive => "Boost / Pre-FX: TS Overdrive (ON) — Click to switch OFF",
        PreFxChoice::TightBoost => "Boost / Pre-FX: Clean Tight Boost (ON) — Click to switch OFF",
    };
    let rect = AMP_LAYOUT.toggle_boost.to_egui_rect(origin, scale);
    if skin::draw_sprite_switch(ui, rect, "toggle_boost", is_up, tex, tip).clicked() {
        let next = if is_up {
            PreFxChoice::Off
        } else {
            PreFxChoice::TsOverdrive
        };
        setter.begin_set_parameter(&params.prefx_mode);
        setter.set_parameter(&params.prefx_mode, next);
        setter.end_set_parameter(&params.prefx_mode);
    }
}

fn draw_power_rocker(
    ui: &mut egui::Ui,
    origin: Pos2,
    scale: f32,
    powered_on: bool,
    params: &RigPluginParams,
    setter: &ParamSetter,
    tex: &egui::TextureHandle,
) {
    let tip = if powered_on {
        "Amp Power: ON (Active) — Click to Bypass"
    } else {
        "Amp Power: OFF (Bypassed) — Click to Power ON"
    };
    let rect = AMP_LAYOUT.switch_power.to_egui_rect(origin, scale);
    if skin::draw_sprite_switch(ui, rect, "switch_power", powered_on, tex, tip).clicked() {
        // powered_on == !bypass, so toggling sets bypass = powered_on
        setter.begin_set_parameter(&params.bypass);
        setter.set_parameter(&params.bypass, powered_on);
        setter.end_set_parameter(&params.bypass);
    }
}

fn apply_dark_studio_theme(ctx: &egui::Context) {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_embedded_ui_assets_decode_and_match_layout_dimensions() {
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
        }

        for (name, bytes) in [
            ("knob_vintage_strip", KNOB_VINTAGE_PNG),
            ("knob_goldcap_strip", KNOB_GOLDCAP_PNG),
            ("knob_chickenhead_strip", KNOB_CHICKENHEAD_PNG),
        ] {
            let img = skin::decode_png_rgba(bytes).unwrap_or_else(|e| panic!("decode {name}: {e}"));
            assert_eq!(img.size, [104, 104 * KNOB_FRAMES], "unexpected size for {name}");
        }

        let toggle = skin::decode_png_rgba(SWITCH_TOGGLE_PNG).expect("decode toggle strip");
        assert_eq!(toggle.size, [64, 64 * 2]);

        let rocker = skin::decode_png_rgba(SWITCH_ROCKER_PNG).expect("decode rocker strip");
        assert_eq!(rocker.size, [72, 96 * 2]);

        // Verify lazy GPU texture loading of all 13 distinct textures on a headless egui::Context
        let ctx = egui::Context::default();
        ctx.begin_pass(egui::RawInput {
            max_texture_side: Some(8192),
            ..Default::default()
        });
        let textures = AmpSkinTextures::load(&ctx);
        for amp in [
            AmpChoice::Clean,
            AmpChoice::Crunch,
            AmpChoice::Rhythm,
            AmpChoice::Lead,
        ] {
            let on = textures.head_texture(amp, true);
            let off = textures.head_texture(amp, false);
            assert_eq!(on.size(), [1120, 640]);
            assert_eq!(off.size(), [1120, 640]);
            assert_ne!(on.id(), off.id(), "ON/OFF skins must be distinct for {amp:?}");
            assert_eq!(textures.knob_texture(amp).size(), [104, 6344]);
        }
        // Confirm all 4 amp heads and 3 knob styles resolve to distinct GPU textures
        assert_ne!(
            textures.head_texture(AmpChoice::Clean, true).id(),
            textures.head_texture(AmpChoice::Rhythm, true).id()
        );
        assert_ne!(
            textures.head_texture(AmpChoice::Crunch, true).id(),
            textures.head_texture(AmpChoice::Rhythm, true).id()
        );
        assert_ne!(
            textures.head_texture(AmpChoice::Lead, true).id(),
            textures.head_texture(AmpChoice::Rhythm, true).id()
        );
        assert_ne!(
            textures.knob_texture(AmpChoice::Clean).id(),
            textures.knob_texture(AmpChoice::Rhythm).id()
        );
        assert_ne!(
            textures.knob_texture(AmpChoice::Crunch).id(),
            textures.knob_texture(AmpChoice::Rhythm).id()
        );
        assert_eq!(
            textures.knob_texture(AmpChoice::Lead).id(),
            textures.knob_texture(AmpChoice::Rhythm).id()
        );
        let _ = ctx.end_pass();

        // Verify default plugin window size matches canonical 1120 × 680 layout
        let params = RigPluginParams::default();
        assert_eq!(params.editor_state.size(), (1120, 680));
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
