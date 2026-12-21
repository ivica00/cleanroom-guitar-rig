//! Unified `eframe::App` hosting `rig_ui` and `StandaloneAudioController` on all 5 platforms.

use rig_audio::StandaloneAudioController;
use rig_state::{AtomicRigParams, UiTelemetry};
use rig_ui::{RepaintHint, RigUiState};
use std::sync::Arc;
use std::time::Duration;

pub struct CleanRoomStandaloneApp {
    params: Arc<AtomicRigParams>,
    telemetry: Arc<UiTelemetry>,
    audio: Arc<StandaloneAudioController>,
    ui_state: RigUiState,
    #[cfg(feature = "midi")]
    _midi: Option<rig_audio::midi::MidiFootswitchController>,
}

impl CleanRoomStandaloneApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        params: Arc<AtomicRigParams>,
        telemetry: Arc<UiTelemetry>,
        audio: Arc<StandaloneAudioController>,
    ) -> Self {
        rig_ui::apply_dark_studio_theme(&cc.egui_ctx);
        #[cfg(feature = "midi")]
        let midi = Some(rig_audio::midi::MidiFootswitchController::connect_all(
            params.clone(),
        ));
        Self {
            params,
            telemetry,
            audio,
            ui_state: RigUiState::default(),
            #[cfg(feature = "midi")]
            _midi: midi,
        }
    }
}

impl Drop for CleanRoomStandaloneApp {
    fn drop(&mut self) {
        self.audio.shutdown();
    }
}

impl eframe::App for CleanRoomStandaloneApp {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let hint = rig_ui::draw_rig_ui(
            ctx,
            &mut self.ui_state,
            self.params.as_ref(),
            self.telemetry.as_ref(),
            Some(self.audio.as_ref()),
        );
        match hint {
            RepaintHint::Immediate => ctx.request_repaint(),
            RepaintHint::MeterTick => ctx.request_repaint_after(Duration::from_millis(33)),
        }
    }

    fn on_exit(&mut self, _gl: Option<&eframe::glow::Context>) {
        self.audio.shutdown();
    }
}
