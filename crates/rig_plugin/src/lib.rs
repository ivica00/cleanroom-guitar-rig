//! `rig_plugin`: Real-Time VST3 / CLAP / Standalone Wrapper for `dsp_core` v3.0 via `nih-plug`.
//! Zero heap allocations in the audio callback (`assert_process_allocs` enabled!).

#![allow(semicolon_in_expressions_from_non_local_macros)]

#[cfg(all(target_os = "windows", target_arch = "x86_64"))]
pub mod asio_host;
pub mod skin;
pub mod standalone_audio;
pub mod ui;

use dsp_core::amp_genome::{AmpArchetype, AmpParams};
use dsp_core::living_cab::CabPreset;
use dsp_core::nam_a2::NamA2Quality;
use dsp_core::prefx::PreFxMode;
use dsp_core::{GuitarRig, RigParams};
use nih_plug::prelude::*;
use nih_plug_egui::EguiState;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::Arc;

const PROCESS_BLOCK_SIZE: usize = 32;

/// Lock-free audio -> UI telemetry (updated once per audio callback with `Ordering::Relaxed`).
pub struct UiTelemetry {
    pub hum_active: AtomicBool,
    pub gate_open: AtomicBool,
    pub calibrating: AtomicBool,
    pub calib_request: AtomicBool,
    pub hum_grid_hz: AtomicU32,
    pub in_peak_bits: AtomicU32,
    pub out_peak_bits: AtomicU32,
    pub latency_samples: AtomicU32,
    pub sample_rate_bits: AtomicU32,
    pub calib_gain_bits: AtomicU32,
    pub calib_floor_bits: AtomicU32,
}

impl Default for UiTelemetry {
    fn default() -> Self {
        Self {
            hum_active: AtomicBool::new(false),
            gate_open: AtomicBool::new(true),
            calibrating: AtomicBool::new(false),
            calib_request: AtomicBool::new(false),
            hum_grid_hz: AtomicU32::new(0),
            in_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            out_peak_bits: AtomicU32::new(0.0_f32.to_bits()),
            latency_samples: AtomicU32::new(0),
            sample_rate_bits: AtomicU32::new(48000.0_f32.to_bits()),
            calib_gain_bits: AtomicU32::new(0.0_f32.to_bits()),
            calib_floor_bits: AtomicU32::new((-72.0_f32).to_bits()),
        }
    }
}

impl UiTelemetry {
    #[inline]
    pub fn in_peak(&self) -> f32 {
        f32::from_bits(self.in_peak_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn out_peak(&self) -> f32 {
        f32::from_bits(self.out_peak_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn sample_rate(&self) -> f32 {
        f32::from_bits(self.sample_rate_bits.load(Ordering::Relaxed)).max(1.0)
    }

    #[inline]
    pub fn calib_gain_db(&self) -> f32 {
        f32::from_bits(self.calib_gain_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn calib_floor_dbfs(&self) -> f32 {
        f32::from_bits(self.calib_floor_bits.load(Ordering::Relaxed))
    }
}

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum AmpChoice {
    #[id = "clean"]
    #[name = "Clean (Fender)"]
    Clean,
    #[id = "crunch"]
    #[name = "Crunch (Marshall)"]
    Crunch,
    #[id = "rhythm"]
    #[name = "Rhythm (Modern)"]
    Rhythm,
    #[id = "lead"]
    #[name = "Lead (Liquid)"]
    Lead,
}

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum QualityChoice {
    #[id = "full"]
    #[name = "A2-Full"]
    Full,
    #[id = "lite"]
    #[name = "A2-Lite"]
    Lite,
}

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum PreFxChoice {
    #[id = "off"]
    #[name = "Off"]
    Off,
    #[id = "ts"]
    #[name = "TS Overdrive"]
    TsOverdrive,
    #[id = "boost"]
    #[name = "Clean Tight Boost"]
    TightBoost,
}

#[derive(Enum, PartialEq, Eq, Clone, Copy, Debug)]
pub enum CabChoice {
    #[id = "rhythm_4x12"]
    #[name = "Modern 4x12"]
    Modern4x12,
    #[id = "clean_2x12"]
    #[name = "Open 2x12"]
    Open2x12,
}

#[derive(Params)]
pub struct RigPluginParams {
    #[persist = "editor-state"]
    pub editor_state: Arc<EguiState>,

    #[id = "bypass"]
    pub bypass: BoolParam,

    #[id = "pickup_calib"]
    pub pickup_calib: BoolParam,

    #[id = "input_gain"]
    pub input_gain_db: FloatParam,

    #[id = "auto_hum"]
    pub auto_hum: BoolParam,

    #[id = "gate_amount"]
    pub gate_amount: FloatParam,

    #[id = "transpose"]
    pub semitones: IntParam,

    #[id = "prefx_mode"]
    pub prefx_mode: EnumParam<PreFxChoice>,

    #[id = "prefx_drive"]
    pub prefx_drive: FloatParam,

    #[id = "amp_type"]
    pub amp_type: EnumParam<AmpChoice>,

    #[id = "amp_quality"]
    pub amp_quality: EnumParam<QualityChoice>,

    #[id = "gain"]
    pub gain: FloatParam,

    #[id = "bass"]
    pub bass: FloatParam,

    #[id = "mid"]
    pub mid: FloatParam,

    #[id = "treble"]
    pub treble: FloatParam,

    #[id = "tight"]
    pub tight: FloatParam,

    #[id = "master"]
    pub master: FloatParam,

    #[id = "resonance"]
    pub resonance: FloatParam,

    #[id = "presence"]
    pub presence: FloatParam,

    #[id = "clarity"]
    pub clarity: FloatParam,

    #[id = "output"]
    pub output: FloatParam,

    #[id = "cab_preset"]
    pub cab_preset: EnumParam<CabChoice>,

    #[id = "cab_bypass"]
    pub cab_bypass: BoolParam,

    #[id = "impedance"]
    pub impedance_depth: FloatParam,

    #[id = "spk_drive"]
    pub speaker_drive: FloatParam,

    #[id = "room_mix"]
    pub room_mix: FloatParam,
}

impl Default for RigPluginParams {
    fn default() -> Self {
        Self {
            editor_state: EguiState::from_size(
                skin::WINDOW_WIDTH as u32,
                skin::WINDOW_HEIGHT as u32,
            ),

            // Tier 3: Discrete / Stepped controls
            bypass: BoolParam::new("Bypass", false).make_bypass(),
            pickup_calib: BoolParam::new("1-Click Pickup Calib", false),
            auto_hum: BoolParam::new("Auto-Hum (50/60Hz)", false),
            semitones: IntParam::new("Transpose", 0, IntRange::Linear { min: -12, max: 12 })
                .with_unit(" st"),
            prefx_mode: EnumParam::new("Pre-FX", PreFxChoice::Off),
            amp_type: EnumParam::new("Amp Model", AmpChoice::Rhythm),
            amp_quality: EnumParam::new("Amp Quality", QualityChoice::Full),
            cab_preset: EnumParam::new("Cabinet", CabChoice::Modern4x12),
            cab_bypass: BoolParam::new("Cab Bypass", false),

            // Tier 1: Fast 5 ms linear smoother (gain / drive / level parameters)
            input_gain_db: FloatParam::new(
                "Input Gain",
                0.0,
                FloatRange::Linear {
                    min: -12.0,
                    max: 12.0,
                },
            )
            .with_smoother(SmoothingStyle::Linear(5.0))
            .with_unit(" dB")
            .with_step_size(0.1),
            prefx_drive: FloatParam::new(
                "Pre-FX Drive",
                0.25,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(5.0)),
            gain: FloatParam::new("Gain", 0.437, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(5.0)),
            master: FloatParam::new("Master", 0.356, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(5.0)),
            output: FloatParam::new("Output", 0.864, FloatRange::Linear { min: 0.0, max: 1.2 })
                .with_smoother(SmoothingStyle::Linear(5.0)),

            // Tier 2: Smooth 15 ms linear smoother (tone stack / dynamics / cab / room)
            gate_amount: FloatParam::new(
                "Noise Gate",
                0.35,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0))
            .with_unit("%")
            .with_value_to_string(formatters::v2s_f32_percentage(0)),
            bass: FloatParam::new("Bass", 0.629, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
            mid: FloatParam::new("Mid", 0.387, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
            treble: FloatParam::new("Treble", 0.539, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
            tight: FloatParam::new("Tight", 0.55, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
            resonance: FloatParam::new(
                "Resonance",
                0.681,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0)),
            presence: FloatParam::new(
                "Presence",
                0.421,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0)),
            clarity: FloatParam::new("HD Clarity", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
            impedance_depth: FloatParam::new(
                "Speaker Impedance",
                0.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0)),
            speaker_drive: FloatParam::new(
                "Speaker Dynamics",
                0.0,
                FloatRange::Linear { min: 0.0, max: 1.0 },
            )
            .with_smoother(SmoothingStyle::Linear(15.0)),
            room_mix: FloatParam::new("Room Mix", 0.0, FloatRange::Linear { min: 0.0, max: 1.0 })
                .with_smoother(SmoothingStyle::Linear(15.0)),
        }
    }
}

pub struct GuitarRigPlugin {
    params: Arc<RigPluginParams>,
    telemetry: Arc<UiTelemetry>,
    rig: Box<GuitarRig>,
    prev_calib_btn: bool,
    last_reported_latency: u32,
    in_peak_env: f32,
    out_peak_env: f32,
    peak_decay_per_block: f32,
}

/// Construct `GuitarRig` directly on the heap via a dedicated 4 MiB builder stack so hosts
/// (and Windows standalone `exe` with a 1 MiB default main-thread stack) never overflow while
/// initializing embedded NAM A2+ weight tables and 8192-sample LivingCab NUPC state.
/// Only ever invoked during non-realtime `Default::default()` and `Plugin::initialize()`.
pub(crate) fn build_rig_boxed(sample_rate: f32) -> Box<GuitarRig> {
    std::thread::Builder::new()
        .name("rig-dsp-init".to_owned())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || Box::new(GuitarRig::new(sample_rate)))
        .expect("spawn DSP init thread")
        .join()
        .expect("initialize GuitarRig DSP")
}

impl Default for GuitarRigPlugin {
    fn default() -> Self {
        let rig = build_rig_boxed(48000.0);
        let init_lat = rig.latency_samples();
        let telemetry = Arc::new(UiTelemetry::default());
        telemetry.latency_samples.store(init_lat, Ordering::Relaxed);
        Self {
            params: Arc::new(RigPluginParams::default()),
            telemetry,
            rig,
            prev_calib_btn: false,
            last_reported_latency: init_lat,
            in_peak_env: 0.0,
            out_peak_env: 0.0,
            peak_decay_per_block: (-32.0_f32 / (0.150 * 48000.0)).exp(),
        }
    }
}

impl Plugin for GuitarRigPlugin {
    const NAME: &'static str = "CleanRoom Guitar Rig";
    const VENDOR: &'static str = "CleanRoom DSP";
    const URL: &'static str = "";
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(2),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(2),
            ..AudioIOLayout::const_default()
        },
        AudioIOLayout {
            main_input_channels: NonZeroU32::new(1),
            main_output_channels: NonZeroU32::new(1),
            ..AudioIOLayout::const_default()
        },
    ];

    const MIDI_INPUT: MidiConfig = MidiConfig::None;
    const SAMPLE_ACCURATE_AUTOMATION: bool = false;

    type SysExMessage = ();
    type BackgroundTask = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Box<dyn Editor>> {
        ui::create_editor(self.params.clone(), self.telemetry.clone(), None)
    }

    fn initialize(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl InitContext<Self>,
    ) -> bool {
        let sr = buffer_config.sample_rate.max(1.0);
        self.rig = build_rig_boxed(sr);
        let lat = self.rig.latency_samples();
        self.last_reported_latency = lat;
        context.set_latency_samples(lat);

        self.in_peak_env = 0.0;
        self.out_peak_env = 0.0;
        self.peak_decay_per_block = (-(PROCESS_BLOCK_SIZE as f32) / (0.150 * sr)).exp();

        self.telemetry.latency_samples.store(lat, Ordering::Relaxed);
        self.telemetry
            .sample_rate_bits
            .store(sr.to_bits(), Ordering::Relaxed);
        true
    }

    fn reset(&mut self) {
        self.rig.reset();
        self.in_peak_env = 0.0;
        self.out_peak_env = 0.0;
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let calib_now = self.params.pickup_calib.value();
        let ui_calib_req = self.telemetry.calib_request.swap(false, Ordering::Relaxed);
        if (calib_now && !self.prev_calib_btn) || ui_calib_req {
            self.rig.start_pickup_calibration();
        }
        self.prev_calib_btn = calib_now;

        let bypass = self.params.bypass.value();
        let auto_hum = self.params.auto_hum.value();
        let cab_bypass = self.params.cab_bypass.value();
        let st = self.params.semitones.value() as f32;

        let arch = match self.params.amp_type.value() {
            AmpChoice::Clean => AmpArchetype::Clean,
            AmpChoice::Crunch => AmpArchetype::Crunch,
            AmpChoice::Rhythm => AmpArchetype::Rhythm,
            AmpChoice::Lead => AmpArchetype::Lead,
        };
        let amp_quality = match self.params.amp_quality.value() {
            QualityChoice::Full => NamA2Quality::Full,
            QualityChoice::Lite => NamA2Quality::Lite,
        };
        let prefx_mode = match self.params.prefx_mode.value() {
            PreFxChoice::Off => PreFxMode::Off,
            PreFxChoice::TsOverdrive => PreFxMode::TsOverdrive,
            PreFxChoice::TightBoost => PreFxMode::TightBoost,
        };
        let cab_preset = match self.params.cab_preset.value() {
            CabChoice::Modern4x12 => CabPreset::ModernRhythm4x12,
            CabChoice::Open2x12 => CabPreset::CleanOpen2x12,
        };

        let mut in_mono = [0.0_f32; PROCESS_BLOCK_SIZE];
        let mut out_l = [0.0_f32; PROCESS_BLOCK_SIZE];
        let mut out_r = [0.0_f32; PROCESS_BLOCK_SIZE];

        for (_, mut block) in buffer.iter_blocks(PROCESS_BLOCK_SIZE) {
            let n = block.samples();
            let n_ch = block.channels();
            if n == 0 || n_ch == 0 {
                continue;
            }
            let step = n as u32;

            // Advance 3-tier smoothers once per 32-sample sub-block (0.67 ms @ 48 kHz)
            let input_gain_raw = self.params.input_gain_db.smoothed.next_step(step);
            let prefx_drive = self.params.prefx_drive.smoothed.next_step(step);
            let gain = self.params.gain.smoothed.next_step(step);
            let master = self.params.master.smoothed.next_step(step);
            let output = self.params.output.smoothed.next_step(step);

            let gate_amount = self.params.gate_amount.smoothed.next_step(step);
            let bass = self.params.bass.smoothed.next_step(step);
            let mid = self.params.mid.smoothed.next_step(step);
            let treble = self.params.treble.smoothed.next_step(step);
            let tight = self.params.tight.smoothed.next_step(step);
            let resonance = self.params.resonance.smoothed.next_step(step);
            let presence = self.params.presence.smoothed.next_step(step);
            let clarity = self.params.clarity.smoothed.next_step(step);
            let impedance_depth = self.params.impedance_depth.smoothed.next_step(step);
            let speaker_drive = self.params.speaker_drive.smoothed.next_step(step);
            let room_mix = self.params.room_mix.smoothed.next_step(step);

            let p = RigParams {
                bypass,
                input_gain_db: if self.rig.is_calibrating() {
                    input_gain_raw
                } else {
                    input_gain_raw + self.rig.last_calib_gain_db
                },
                auto_hum,
                gate_amount,
                semitones: st,
                prefx_mode,
                prefx_drive,
                amp: AmpParams {
                    archetype: arch,
                    quality: amp_quality,
                    gain,
                    bass,
                    mid,
                    treble,
                    master,
                    resonance,
                    presence,
                    output,
                    tight,
                    clarity,
                    semitones: st,
                },
                cab_preset,
                cab_bypass,
                impedance_depth,
                speaker_drive,
                room_mix,
            };
            self.rig.update_params(p);

            // Dynamic PDC latency reporting (0 smp @ 0 st, 244 smp @ shifted)
            let lat = self.rig.latency_samples();
            if lat != self.last_reported_latency {
                self.last_reported_latency = lat;
                context.set_latency_samples(lat);
            }

            let mut blk_in_peak = 0.0_f32;
            if let Some(ch0) = block.get_mut(0) {
                for i in 0..n {
                    let s = ch0[i];
                    in_mono[i] = s;
                    let a = s.abs();
                    if a > blk_in_peak {
                        blk_in_peak = a;
                    }
                }
            }

            self.rig
                .process_block(&in_mono[..n], &mut out_l[..n], &mut out_r[..n]);

            let mut blk_out_peak = 0.0_f32;
            for i in 0..n {
                let a = out_l[i].abs().max(out_r[i].abs());
                if a > blk_out_peak {
                    blk_out_peak = a;
                }
            }

            if let Some(ch0) = block.get_mut(0) {
                ch0[..n].copy_from_slice(&out_l[..n]);
            }
            if n_ch >= 2 {
                if let Some(ch1) = block.get_mut(1) {
                    ch1[..n].copy_from_slice(&out_r[..n]);
                }
            }

            self.in_peak_env = blk_in_peak.max(self.in_peak_env * self.peak_decay_per_block);
            self.out_peak_env = blk_out_peak.max(self.out_peak_env * self.peak_decay_per_block);
        }

        // Publish lock-free UI telemetry once per callback
        self.telemetry
            .hum_active
            .store(self.rig.hum_is_active(), Ordering::Relaxed);
        self.telemetry
            .hum_grid_hz
            .store(self.rig.hum_grid_hz().unwrap_or(0), Ordering::Relaxed);
        self.telemetry
            .gate_open
            .store(self.rig.gate_is_open(), Ordering::Relaxed);
        self.telemetry
            .calibrating
            .store(self.rig.is_calibrating(), Ordering::Relaxed);
        self.telemetry
            .latency_samples
            .store(self.last_reported_latency, Ordering::Relaxed);
        self.telemetry
            .in_peak_bits
            .store(self.in_peak_env.to_bits(), Ordering::Relaxed);
        self.telemetry
            .out_peak_bits
            .store(self.out_peak_env.to_bits(), Ordering::Relaxed);
        self.telemetry
            .calib_gain_bits
            .store(self.rig.last_calib_gain_db.to_bits(), Ordering::Relaxed);
        self.telemetry.calib_floor_bits.store(
            self.rig.gate.noise_floor_dbfs.to_bits(),
            Ordering::Relaxed,
        );

        ProcessStatus::Normal
    }
}

impl ClapPlugin for GuitarRigPlugin {
    const CLAP_ID: &'static str = "com.cleanroom-dsp.guitar-rig";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Zero-latency Slimmable Parametric NAM A2+ Guitar Rig v3.0");
    const CLAP_MANUAL_URL: Option<&'static str> = None;
    const CLAP_SUPPORT_URL: Option<&'static str> = None;
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Stereo,
        ClapFeature::Distortion,
    ];
}

impl Vst3Plugin for GuitarRigPlugin {
    const VST3_CLASS_ID: [u8; 16] = *b"CRoomGuitarRig01";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Distortion,
    ];
}

nih_export_clap!(GuitarRigPlugin);
nih_export_vst3!(GuitarRigPlugin);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_audio_io_layouts_and_telemetry_defaults() {
        assert_eq!(
            GuitarRigPlugin::AUDIO_IO_LAYOUTS[0].main_input_channels,
            NonZeroU32::new(2)
        );
        assert_eq!(
            GuitarRigPlugin::AUDIO_IO_LAYOUTS[0].main_output_channels,
            NonZeroU32::new(2)
        );
        assert_eq!(
            GuitarRigPlugin::AUDIO_IO_LAYOUTS[1].main_input_channels,
            NonZeroU32::new(1)
        );
        assert_eq!(
            GuitarRigPlugin::AUDIO_IO_LAYOUTS[1].main_output_channels,
            NonZeroU32::new(2)
        );

        let plugin = GuitarRigPlugin::default();
        assert_eq!(plugin.telemetry.latency_samples.load(Ordering::Relaxed), 0);
        assert!(plugin.telemetry.gate_open.load(Ordering::Relaxed));
        assert!(!plugin.telemetry.hum_active.load(Ordering::Relaxed));

        // Ensure GuitarRigPlugin stays tiny on the stack (safe for Windows 1 MiB main thread)
        assert!(
            std::mem::size_of::<GuitarRigPlugin>() < 256,
            "GuitarRigPlugin stack size too large: {} bytes",
            std::mem::size_of::<GuitarRigPlugin>()
        );
    }
}
