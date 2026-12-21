//! Standalone host binary (`CleanRoom Guitar Rig.exe`) with persistent, crash-proof CPAL Audio I/O.
//!
//! Uses `nih_plug`'s lightweight dummy backend exclusively for GUI window hosting and parameter
//! queue flushing (`~5.3 ms` tick, 0% DSP load, works even with zero audio devices installed),
//! while [`StandaloneAudioController`] manages real-time WASAPI/CoreAudio/ALSA audio I/O,
//! handles variable buffer sizes (e.g. Windows shared-mode 1056-sample bursts without panicking),
//! auto-detects & remembers USB audio interfaces (e.g. Arturia MiniFuse 1), and degrades cleanly
//! when no audio input device is connected.

use nih_plug::prelude::*;
use nih_plug::wrapper::standalone::nih_export_standalone_with_args;
use rig_plugin::standalone_audio::StandaloneAudioController;
use rig_plugin::{ui, RigPluginParams, UiTelemetry};
use std::sync::Arc;

struct StandaloneRigApp {
    params: Arc<RigPluginParams>,
    telemetry: Arc<UiTelemetry>,
    audio: Arc<StandaloneAudioController>,
}

impl Default for StandaloneRigApp {
    fn default() -> Self {
        let params = Arc::new(RigPluginParams::default());
        let telemetry = Arc::new(UiTelemetry::default());
        let audio = StandaloneAudioController::start(params.clone(), telemetry.clone());
        Self {
            params,
            telemetry,
            audio,
        }
    }
}

impl Drop for StandaloneRigApp {
    fn drop(&mut self) {
        self.audio.shutdown();
    }
}

impl Plugin for StandaloneRigApp {
    const NAME: &'static str = "CleanRoom Guitar Rig";
    const VENDOR: &'static str = "CleanRoom DSP";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        ui::create_editor(
            self.params.clone(),
            self.telemetry.clone(),
            Some(self.audio.clone()),
        )
    }

    fn deactivate(&mut self) {
        self.audio.shutdown();
    }

    fn process(
        &mut self,
        _buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        // Real-time DSP runs directly inside `StandaloneAudioController`'s CPAL output callback.
        // This dummy tick only allows `nih-plug` to flush GUI parameter edits immediately even when
        // no audio interface is plugged in.
        ProcessStatus::Normal
    }
}

fn main() {
    nih_export_standalone_with_args::<StandaloneRigApp, _>([
        "CleanRoom Guitar Rig".to_owned(),
        "--backend".to_owned(),
        "dummy".to_owned(),
        "--sample-rate".to_owned(),
        "48000".to_owned(),
        "--period-size".to_owned(),
        "256".to_owned(),
    ]);
}
