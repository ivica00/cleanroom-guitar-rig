//! Shared Zero-Allocation Real-Time DSP Runner used by ALL standalone audio backends
//! (ASIO, CoreAudio, PipeWire/JACK, ALSA Direct, Android Oboe/AAudio, and CPAL Shared).

use dsp_core::amp_genome::AmpParams;
use dsp_core::{GuitarRig, RigParams};
use rig_state::{AtomicRigParams, BoolParamId, FloatParamId, UiTelemetry};
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

pub const PROCESS_BLOCK_SIZE: usize = 32;

/// Construct `GuitarRig` directly on the heap via a dedicated 4 MiB builder stack so platforms
/// with small default thread stacks (Windows 1 MiB main thread, Android 1 MiB threads) never
/// overflow while initializing embedded NAM A2+ weight tables and 8192-sample LivingCab state.
///
/// Only ever invoked during non-realtime initialization.
pub fn build_rig_boxed(sample_rate: f32) -> Box<GuitarRig> {
    std::thread::Builder::new()
        .name("rig-dsp-init".to_owned())
        .stack_size(4 * 1024 * 1024)
        .spawn(move || Box::new(GuitarRig::new(sample_rate)))
        .expect("spawn DSP init thread")
        .join()
        .expect("initialize GuitarRig DSP")
}

struct StandaloneSmoothers {
    input_gain_db: f32,
    prefx_drive: f32,
    gain: f32,
    master: f32,
    output: f32,
    gate_amount: f32,
    bass: f32,
    mid: f32,
    treble: f32,
    tight: f32,
    resonance: f32,
    presence: f32,
    clarity: f32,
    impedance_depth: f32,
    speaker_drive: f32,
    room_mix: f32,
    initialized: bool,
}

impl StandaloneSmoothers {
    fn new() -> Self {
        Self {
            input_gain_db: 0.0,
            prefx_drive: 0.25,
            gain: 0.437,
            master: 0.356,
            output: 0.864,
            gate_amount: 0.35,
            bass: 0.629,
            mid: 0.387,
            treble: 0.539,
            tight: 0.55,
            resonance: 0.681,
            presence: 0.421,
            clarity: 0.0,
            impedance_depth: 0.0,
            speaker_drive: 0.0,
            room_mix: 0.0,
            initialized: false,
        }
    }

    #[inline]
    fn step(&mut self, params: &AtomicRigParams, n_samples: usize, sample_rate: f32) {
        let dt_ms = (n_samples as f32) * 1000.0 / sample_rate.max(1.0);
        let a_fast = if self.initialized {
            1.0 - (-dt_ms / 5.0).exp()
        } else {
            1.0
        };
        let a_med = if self.initialized {
            1.0 - (-dt_ms / 15.0).exp()
        } else {
            1.0
        };
        self.initialized = true;

        #[inline]
        fn lerp(cur: &mut f32, target: f32, alpha: f32) {
            *cur += (target - *cur) * alpha;
        }

        lerp(
            &mut self.input_gain_db,
            params.get_float_plain(FloatParamId::InputGainDb),
            a_fast,
        );
        lerp(
            &mut self.prefx_drive,
            params.get_float_plain(FloatParamId::PreFxDrive),
            a_fast,
        );
        lerp(
            &mut self.gain,
            params.get_float_plain(FloatParamId::Gain),
            a_fast,
        );
        lerp(
            &mut self.master,
            params.get_float_plain(FloatParamId::Master),
            a_fast,
        );
        lerp(
            &mut self.output,
            params.get_float_plain(FloatParamId::Output),
            a_fast,
        );

        lerp(
            &mut self.gate_amount,
            params.get_float_plain(FloatParamId::GateAmount),
            a_med,
        );
        lerp(
            &mut self.bass,
            params.get_float_plain(FloatParamId::Bass),
            a_med,
        );
        lerp(
            &mut self.mid,
            params.get_float_plain(FloatParamId::Mid),
            a_med,
        );
        lerp(
            &mut self.treble,
            params.get_float_plain(FloatParamId::Treble),
            a_med,
        );
        lerp(
            &mut self.tight,
            params.get_float_plain(FloatParamId::Tight),
            a_med,
        );
        lerp(
            &mut self.resonance,
            params.get_float_plain(FloatParamId::Resonance),
            a_med,
        );
        lerp(
            &mut self.presence,
            params.get_float_plain(FloatParamId::Presence),
            a_med,
        );
        lerp(
            &mut self.clarity,
            params.get_float_plain(FloatParamId::Clarity),
            a_med,
        );
        lerp(
            &mut self.impedance_depth,
            params.get_float_plain(FloatParamId::ImpedanceDepth),
            a_med,
        );
        lerp(
            &mut self.speaker_drive,
            params.get_float_plain(FloatParamId::SpeakerDrive),
            a_med,
        );
        lerp(
            &mut self.room_mix,
            params.get_float_plain(FloatParamId::RoomMix),
            a_med,
        );
    }
}

/// Real-time zero-allocation `GuitarRig` runner shared by every platform audio backend.
pub struct StandaloneDspRunner {
    rig: Box<GuitarRig>,
    params: Arc<AtomicRigParams>,
    telemetry: Arc<UiTelemetry>,
    smoothers: StandaloneSmoothers,
    prev_calib_btn: bool,
    in_peak_env: f32,
    out_peak_env: f32,
    peak_decay_per_block: f32,
    cpu_load_env: f32,
    sample_rate: f32,
}

impl StandaloneDspRunner {
    pub fn new(
        sample_rate: f32,
        params: Arc<AtomicRigParams>,
        telemetry: Arc<UiTelemetry>,
    ) -> Self {
        let sr = sample_rate.max(1.0);
        let rig = build_rig_boxed(sr);
        telemetry
            .latency_samples
            .store(rig.latency_samples(), Ordering::Relaxed);
        telemetry
            .sample_rate_bits
            .store(sr.to_bits(), Ordering::Relaxed);
        Self {
            rig,
            params,
            telemetry,
            smoothers: StandaloneSmoothers::new(),
            prev_calib_btn: false,
            in_peak_env: 0.0,
            out_peak_env: 0.0,
            peak_decay_per_block: (-(PROCESS_BLOCK_SIZE as f32) / (0.150 * sr)).exp(),
            cpu_load_env: 0.0,
            sample_rate: sr,
        }
    }

    #[inline]
    pub fn telemetry(&self) -> &Arc<UiTelemetry> {
        &self.telemetry
    }

    /// Process arbitrary block length `in_mono.len()` into stereo `out_l`, `out_r` in 32-sample
    /// chunks with **0 heap allocations** and **0 panics**.
    pub fn process_mono_to_stereo(&mut self, in_mono: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let total = in_mono.len().min(out_l.len()).min(out_r.len());
        if total == 0 {
            return;
        }
        let t_start = Instant::now();

        let calib_now = self.params.get_bool(BoolParamId::PickupCalib);
        let ui_calib_req = self.telemetry.calib_request.swap(false, Ordering::Relaxed);
        if (calib_now && !self.prev_calib_btn) || ui_calib_req {
            self.rig.start_pickup_calibration();
        }
        self.prev_calib_btn = calib_now;

        let bypass = self.params.get_bool(BoolParamId::Bypass);
        let auto_hum = self.params.get_bool(BoolParamId::AutoHum);
        let cab_bypass = self.params.get_bool(BoolParamId::CabBypass);
        let st = self.params.get_semitones() as f32;

        let arch = self.params.get_amp().to_dsp();
        let amp_quality = self.params.get_quality().to_dsp();
        let prefx_mode = self.params.get_prefx().to_dsp();
        let cab_preset = self.params.get_cab().to_dsp();

        let mut offset = 0_usize;
        while offset < total {
            let n = (total - offset).min(PROCESS_BLOCK_SIZE);
            self.smoothers.step(&self.params, n, self.sample_rate);

            let p = RigParams {
                bypass,
                input_gain_db: if self.rig.is_calibrating() {
                    self.smoothers.input_gain_db
                } else {
                    self.smoothers.input_gain_db + self.rig.last_calib_gain_db
                },
                auto_hum,
                gate_amount: self.smoothers.gate_amount,
                semitones: st,
                prefx_mode,
                prefx_drive: self.smoothers.prefx_drive,
                amp: AmpParams {
                    archetype: arch,
                    quality: amp_quality,
                    gain: self.smoothers.gain,
                    bass: self.smoothers.bass,
                    mid: self.smoothers.mid,
                    treble: self.smoothers.treble,
                    master: self.smoothers.master,
                    resonance: self.smoothers.resonance,
                    presence: self.smoothers.presence,
                    output: self.smoothers.output,
                    tight: self.smoothers.tight,
                    clarity: self.smoothers.clarity,
                    semitones: st,
                },
                cab_preset,
                cab_bypass,
                impedance_depth: self.smoothers.impedance_depth,
                speaker_drive: self.smoothers.speaker_drive,
                room_mix: self.smoothers.room_mix,
            };
            self.rig.update_params(p);

            let in_slice = &in_mono[offset..offset + n];
            let l_slice = &mut out_l[offset..offset + n];
            let r_slice = &mut out_r[offset..offset + n];

            let mut blk_in_peak = 0.0_f32;
            for &s in in_slice {
                let a = s.abs();
                if a > blk_in_peak {
                    blk_in_peak = a;
                }
            }

            self.rig.process_block(in_slice, l_slice, r_slice);

            let mut blk_out_peak = 0.0_f32;
            for i in 0..n {
                l_slice[i] = l_slice[i].clamp(-1.0, 1.0);
                r_slice[i] = r_slice[i].clamp(-1.0, 1.0);
                let a = l_slice[i].abs().max(r_slice[i].abs());
                if a > blk_out_peak {
                    blk_out_peak = a;
                }
            }

            self.in_peak_env = blk_in_peak.max(self.in_peak_env * self.peak_decay_per_block);
            self.out_peak_env = blk_out_peak.max(self.out_peak_env * self.peak_decay_per_block);
            offset += n;
        }

        // Measure DSP CPU load % relative to real-time block budget
        let budget_secs = (total as f32) / self.sample_rate.max(1.0);
        let load_pct = (t_start.elapsed().as_secs_f32() / budget_secs.max(1e-6) * 100.0)
            .clamp(0.0, 200.0);
        self.cpu_load_env = self.cpu_load_env * 0.92 + load_pct * 0.08;

        // Publish lock-free telemetry once per audio callback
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
            .store(self.rig.latency_samples(), Ordering::Relaxed);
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
        self.telemetry
            .cpu_load_pct_bits
            .store(self.cpu_load_env.to_bits(), Ordering::Relaxed);
    }
}
