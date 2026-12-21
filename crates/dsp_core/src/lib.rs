//! `dsp_core`: Zero-Allocation Real-Time Clean-Room Guitar DSP Engine v3.0.
//!
//! Full Zero-Friction Chain:
//!   Input Gain (1-Click Pickup Calib) -> AutoHumRemover (0 ms) -> DualPointSidechainGate Pre (0 ms)
//!     -> Tuning-Aware TDPSOLAPitchShifterV3 (0 ms @ 0 st, 244 smp shifted)
//!     -> Pre-FX (TS OD / Clean Tight Boost)
//!     -> Amp-Core v3.0 (Pre-Tight ΔHPF + Slimmable Parametric NAM A2+ + DC Blocker
//!        + Differential Yeh ToneStack + Differential NFB + HdClarityV2)
//!     -> DualPointSidechainGate Post (-70 dB)
//!     -> LivingCab v2 (0-Sample 8192-smp 4-Tier NUPC + Klippel Physics + OVN/FDN Room)

pub mod adaa;
pub mod amp_genome;
pub mod biquad;
pub mod clarity;
pub mod gate;
pub mod hum_remover;
pub mod living_cab;
pub mod nam_a2;
pub mod oversampler;
pub mod pitch_shifter;
pub mod prefx;

use amp_genome::{AmpArchetype, AmpGenome, AmpParams};
use gate::DualPointSidechainGate;
use hum_remover::AutoHumRemover;
use living_cab::{CabPreset, LivingCab, CAB_BLOCK_SIZE};
use nam_a2::NamA2Weights;
use pitch_shifter::TDPSOLAPitchShifterV3;
use prefx::{CleanTightBoostPedal, PreFxMode, TsOverdrivePedal};

const SUB_BLOCK: usize = 32;

// Embedded clean-room NAMA2V1 assets (zero disk IO, zero heap allocations at runtime!)
const WEIGHTS_CLEAN: &[u8] = include_bytes!("../../../assets/nam_a2_clean.bin");
const WEIGHTS_CRUNCH: &[u8] = include_bytes!("../../../assets/nam_a2_crunch.bin");
const WEIGHTS_RHYTHM: &[u8] = include_bytes!("../../../assets/nam_a2_rhythm.bin");
const WEIGHTS_LEAD: &[u8] = include_bytes!("../../../assets/nam_a2_lead.bin");

const IR_CAB_RHYTHM: &[u8] = include_bytes!("../../../assets/cab_clean_8192.bin");
const IR_CAB_CLEAN: &[u8] = include_bytes!("../../../assets/cab_clean_8192.bin");

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RigParams {
    pub bypass: bool,
    pub input_gain_db: f32,
    pub auto_hum: bool,
    pub gate_amount: f32,
    pub semitones: f32,
    pub prefx_mode: PreFxMode,
    pub prefx_drive: f32,
    pub amp: AmpParams,
    pub cab_preset: CabPreset,
    pub cab_bypass: bool,
    pub impedance_depth: f32,
    pub speaker_drive: f32,
    pub room_mix: f32,
}

impl Default for RigParams {
    fn default() -> Self {
        Self {
            bypass: false,
            input_gain_db: 0.0,
            auto_hum: false,
            gate_amount: 0.35,
            semitones: 0.0,
            prefx_mode: PreFxMode::Off,
            prefx_drive: 0.25,
            amp: AmpParams::preset(AmpArchetype::Rhythm),
            cab_preset: CabPreset::ModernRhythm4x12,
            cab_bypass: false,
            impedance_depth: 0.0,
            speaker_drive: 0.0,
            room_mix: 0.0,
        }
    }
}

pub struct GuitarRig {
    fs: f32,
    params: RigParams,
    input_gain_lin: f32,
    pub hum: AutoHumRemover,
    pub gate: DualPointSidechainGate,
    pub pitch: TDPSOLAPitchShifterV3,
    pub ts: TsOverdrivePedal,
    pub boost: CleanTightBoostPedal,
    pub amp: AmpGenome,
    pub cab: LivingCab,

    // 1-Click Pickup Calibration accumulator (runs lock-free in audio thread!)
    calibrating: bool,
    calib_samples: usize,
    calib_max_samples: usize,
    calib_frame_acc: f32,
    calib_frame_n: usize,
    calib_active_max_rms: f32,
    calib_min_rms: f32,
    pub last_calib_gain_db: f32,
}

impl GuitarRig {
    pub fn new(fs: f32) -> Self {
        let weights_lib = [
            NamA2Weights::from_le_bytes(WEIGHTS_CLEAN).expect("valid nam_a2_clean.bin"),
            NamA2Weights::from_le_bytes(WEIGHTS_CRUNCH).expect("valid nam_a2_crunch.bin"),
            NamA2Weights::from_le_bytes(WEIGHTS_RHYTHM).expect("valid nam_a2_rhythm.bin"),
            NamA2Weights::from_le_bytes(WEIGHTS_LEAD).expect("valid nam_a2_lead.bin"),
        ];
        let mut hum = AutoHumRemover::new(fs);
        hum.auto_hum = false;
        let mut rig = Self {
            fs,
            params: RigParams::default(),
            input_gain_lin: 1.0,
            hum,
            gate: DualPointSidechainGate::new(fs),
            pitch: TDPSOLAPitchShifterV3::new(fs),
            ts: TsOverdrivePedal::new(fs),
            boost: CleanTightBoostPedal::new(fs),
            amp: AmpGenome::new(fs, weights_lib),
            cab: LivingCab::from_le_bytes(fs, IR_CAB_RHYTHM, IR_CAB_CLEAN),
            calibrating: false,
            calib_samples: 0,
            calib_max_samples: (1.5 * fs) as usize,
            calib_frame_acc: 0.0,
            calib_frame_n: 0,
            calib_active_max_rms: 0.0,
            calib_min_rms: 1.0,
            last_calib_gain_db: 0.0,
        };
        let mut init_p = RigParams::default();
        init_p.input_gain_db = -999.0; // force initial update_params() to apply all filters
        rig.params = init_p;
        rig.update_params(RigParams::default());
        rig
    }

    pub fn sample_rate(&self) -> f32 {
        self.fs
    }

    pub fn reset(&mut self) {
        self.hum.reset();
        self.gate.reset();
        self.pitch.reset();
        self.ts.reset();
        self.boost.reset();
        self.amp.reset();
        self.cab.reset();
    }

    pub fn start_pickup_calibration(&mut self) {
        self.calibrating = true;
        self.calib_samples = 0;
        self.calib_frame_acc = 0.0;
        self.calib_frame_n = 0;
        self.calib_active_max_rms = 0.0;
        self.calib_min_rms = 1.0;
    }

    pub fn is_calibrating(&self) -> bool {
        self.calibrating
    }

    /// Telemetry for UI: returns `true` when Auto-Hum notches are engaged.
    #[inline]
    pub fn hum_is_active(&self) -> bool {
        self.hum.is_active()
    }

    /// Telemetry for UI: returns `Some(50)` or `Some(60)` when mains hum is locked.
    #[inline]
    pub fn hum_grid_hz(&self) -> Option<u32> {
        self.hum.detected_grid_hz()
    }

    /// Telemetry for UI: returns `true` when the dual-point noise gate is open (or bypassed).
    #[inline]
    pub fn gate_is_open(&self) -> bool {
        self.gate.is_open()
    }

    /// Total rig latency in samples: `0` @ `0 st` (`0.00 ms`), `244` @ shifted (`5.08 ms`).
    #[inline]
    pub fn latency_samples(&self) -> u32 {
        self.pitch.estimated_latency_samples() as u32
    }

    pub fn update_params(&mut self, mut p: RigParams) {
        p.amp.semitones = p.semitones;
        if p == self.params {
            return;
        }
        self.params = p;
        self.input_gain_lin = 10.0_f32.powf(p.input_gain_db / 20.0);
        self.hum.auto_hum = p.auto_hum;
        self.gate.set_gate_amount(p.gate_amount);
        self.pitch.set_semitones(p.semitones);
        self.ts.set_drive(p.prefx_drive);
        self.boost.set_boost_db(2.0 + 10.0 * p.prefx_drive);
        self.amp.update_params(p.amp);
        self.cab.set_preset(p.cab_preset);
        self.cab.update_impedance(p.impedance_depth);
        self.cab.speaker_drive = p.speaker_drive;
        self.cab.room_mix = p.room_mix;
    }

    #[inline(always)]
    fn step_pickup_calibration(&mut self, raw_di: f32) {
        self.calib_frame_acc += raw_di * raw_di;
        self.calib_frame_n += 1;
        self.calib_samples += 1;
        if self.calib_frame_n >= 960 {
            let rms = (self.calib_frame_acc / self.calib_frame_n as f32).sqrt();
            if rms > self.calib_active_max_rms {
                self.calib_active_max_rms = rms;
            }
            if rms < self.calib_min_rms && rms > 1e-6 {
                self.calib_min_rms = rms;
            }
            self.calib_frame_acc = 0.0;
            self.calib_frame_n = 0;
        }
        if self.calib_samples >= self.calib_max_samples {
            self.calibrating = false;
            if self.calib_active_max_rms > 1e-4 {
                let active_db = 20.0 * (self.calib_active_max_rms * 0.72).log10();
                let gain_db = (-26.0 - active_db).clamp(-12.0, 12.0);
                self.last_calib_gain_db = gain_db;
                self.params.input_gain_db = gain_db;
                self.input_gain_lin = 10.0_f32.powf(gain_db / 20.0);
                let floor_db = 20.0 * self.calib_min_rms.max(1e-5).log10() + gain_db;
                self.gate.set_noise_floor_dbfs(floor_db);
            }
        }
    }

    /// Process 1 mono DI sample -> stereo `(left, right)` with **0 heap allocations**.
    #[inline(always)]
    pub fn process_sample(&mut self, raw_di: f32) -> (f32, f32) {
        if self.params.bypass {
            return (raw_di, raw_di);
        }

        if self.calibrating {
            self.step_pickup_calibration(raw_di);
        }

        // 1. Input gain + Auto-Hum Remover (0 ms)
        let x = self.hum.process(raw_di * self.input_gain_lin);

        // 2. Dual-Point DI-Sidechain Key + Pre-Gate (0 ms)
        let post_align = self.pitch.estimated_latency_samples();
        let (pre_g, post_g) = self.gate.step_key(x, post_align);
        let x_gated = x * pre_g;

        // 3. Tuning-Aware Pitch Shifter (0 ms @ 0 st, 302 smp shifted)
        let x_tr = self.pitch.process(x_gated);

        // 4. Optional White-Box ADAA Pre-FX
        let x_amp_in = match self.params.prefx_mode {
            PreFxMode::Off => x_tr,
            PreFxMode::TsOverdrive => self.ts.process(x_tr),
            PreFxMode::TightBoost => self.boost.process(x_tr),
        };

        // 5. Hybrid Amp Genome v2 (4x OS Preamp + FiLM-GRU-32 + Live NFB + HdClarityV2)
        let y_amp = self.amp.process(x_amp_in, x_tr) * post_g;

        // 6. LivingCab v2 (0-sample 8192 NUPC + Klippel Physics + OVN/FDN Room)
        if self.params.cab_bypass {
            (y_amp, y_amp)
        } else {
            self.cab.process_sample_stereo(y_amp)
        }
    }

    /// Alias for `process_sample` returning stereo `(left, right)`.
    #[inline(always)]
    pub fn process_sample_stereo(&mut self, raw_di: f32) -> (f32, f32) {
        self.process_sample(raw_di)
    }

    /// Process arbitrary-length mono DI slice -> stereo `out_l`, `out_r` in 32-sample internal
    /// sub-blocks with **0 heap allocations** and control-rate FiLM + SIMD GRU block dispatch.
    pub fn process_block(&mut self, input: &[f32], out_l: &mut [f32], out_r: &mut [f32]) {
        let len = input.len().min(out_l.len()).min(out_r.len());
        if len == 0 {
            return;
        }
        if self.params.bypass {
            out_l[..len].copy_from_slice(&input[..len]);
            out_r[..len].copy_from_slice(&input[..len]);
            return;
        }

        let post_align = self.pitch.estimated_latency_samples();
        let prefx_mode = self.params.prefx_mode;
        let cab_bypass = self.params.cab_bypass;

        let mut amp_in = [0.0_f32; SUB_BLOCK];
        let mut di_sc = [0.0_f32; SUB_BLOCK];
        let mut post_g_buf = [0.0_f32; SUB_BLOCK];
        let mut amp_out = [0.0_f32; SUB_BLOCK];

        let mut offset = 0usize;
        while offset < len {
            let n = (len - offset).min(SUB_BLOCK);

            // 1..4: Calibration, Input Gain, Auto-Hum, Gate Key, Pitch Shifter, Pre-FX
            for i in 0..n {
                let raw_di = input[offset + i];
                if self.calibrating {
                    self.step_pickup_calibration(raw_di);
                }
                let x = self.hum.process(raw_di * self.input_gain_lin);
                let (pre_g, post_g) = self.gate.step_key(x, post_align);
                let x_tr = self.pitch.process(x * pre_g);
                let x_amp = match prefx_mode {
                    PreFxMode::Off => x_tr,
                    PreFxMode::TsOverdrive => self.ts.process(x_tr),
                    PreFxMode::TightBoost => self.boost.process(x_tr),
                };
                amp_in[i] = x_amp;
                di_sc[i] = x_tr;
                post_g_buf[i] = post_g;
            }

            // 5: AmpGenome v2 (4x OS Preamp + single-dispatch pulp SIMD FiLM-GRU-32 + NFB + HdClarityV2)
            self.amp
                .process_block(&amp_in[..n], &di_sc[..n], &mut amp_out[..n]);

            // 6: Post-Gate + LivingCab v2
            if cab_bypass {
                for i in 0..n {
                    let y = amp_out[i] * post_g_buf[i];
                    out_l[offset + i] = y;
                    out_r[offset + i] = y;
                }
            } else {
                for i in 0..n {
                    let y = amp_out[i] * post_g_buf[i];
                    let (l, r) = self.cab.process_sample_stereo(y);
                    out_l[offset + i] = l;
                    out_r[offset + i] = r;
                }
            }

            offset += n;
        }
    }

    /// Process a 128-sample buffer with exact 0-sample cab latency & 0 heap allocations.
    pub fn process_block_128(
        &mut self,
        input: &[f32; CAB_BLOCK_SIZE],
        out_l: &mut [f32; CAB_BLOCK_SIZE],
        out_r: &mut [f32; CAB_BLOCK_SIZE],
    ) {
        self.process_block(input, out_l, out_r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_no_alloc::*;
    use std::time::Instant;

    #[cfg(debug_assertions)]
    #[global_allocator]
    static A: AllocDisabler = AllocDisabler;

    #[test]
    fn test_latency_and_telemetry_getters() {
        let mut rig = GuitarRig::new(48000.0);
        let mut p = RigParams::default();
        p.semitones = 0.0;
        rig.update_params(p);
        assert_eq!(rig.latency_samples(), 0);
        assert!(!rig.hum_is_active());
        assert_eq!(rig.hum_grid_hz(), None);
        assert!(rig.gate_is_open());

        p.semitones = -2.0;
        rig.update_params(p);
        assert_eq!(rig.latency_samples(), 256);

        p.semitones = -12.0;
        rig.update_params(p);
        assert_eq!(rig.latency_samples(), 256);
    }

    #[test]
    fn test_process_block_matches_process_sample_stereo() {
        let mut rig_blk = GuitarRig::new(48000.0);
        let mut rig_smp = GuitarRig::new(48000.0);
        let mut p = RigParams::default();
        p.semitones = 0.0;
        p.prefx_mode = PreFxMode::TsOverdrive;
        rig_blk.update_params(p);
        rig_smp.update_params(p);

        const N: usize = 200; // non-multiple of 32 to test tail handling
        let mut inp = [0.0_f32; N];
        for i in 0..N {
            inp[i] = 0.08 * (2.0 * core::f32::consts::PI * 146.8 * i as f32 / 48000.0).sin();
        }
        let mut bl = [0.0_f32; N];
        let mut br = [0.0_f32; N];
        assert_no_alloc(|| {
            rig_blk.process_block(&inp, &mut bl, &mut br);
        });

        let mut max_err = 0.0_f32;
        assert_no_alloc(|| {
            for i in 0..N {
                let (sl, sr) = rig_smp.process_sample_stereo(inp[i]);
                max_err = max_err.max((bl[i] - sl).abs()).max((br[i] - sr).abs());
            }
        });
        assert!(
            max_err < 1e-6,
            "process_block vs process_sample_stereo mismatch: {:.3e}",
            max_err
        );
    }

    #[test]
    fn test_zero_alloc_audio_callback_and_cpu_bench() {
        let mut inp = [0.0_f32; CAB_BLOCK_SIZE];
        for i in 0..CAB_BLOCK_SIZE {
            inp[i] = 0.05 * (2.0 * core::f32::consts::PI * 110.0 * i as f32 / 48000.0).sin();
        }

        // Strict zero-allocation assertion in audio callback!
        let n_blocks = 375; // 1.0 second @ 48 kHz (375 * 128 = 48000 samples)
        let bench_mode = |quality: nam_a2::NamA2Quality, st: f32| -> (f64, f32) {
            let mut r = GuitarRig::new(48000.0);
            let mut pr = RigParams::default();
            pr.semitones = st;
            pr.prefx_mode = PreFxMode::TsOverdrive;
            pr.amp.quality = quality;
            r.update_params(pr);
            let mut ol = [0.0_f32; CAB_BLOCK_SIZE];
            let mut or = [0.0_f32; CAB_BLOCK_SIZE];
            r.process_block(&inp, &mut ol, &mut or);
            let t0 = Instant::now();
            assert_no_alloc(|| {
                for _ in 0..n_blocks {
                    r.process_block(&inp, &mut ol, &mut or);
                }
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let rms = (ol.iter().map(|v| v * v).sum::<f32>() / CAB_BLOCK_SIZE as f32).sqrt();
            (elapsed_ms, rms)
        };

        let (ms_full_0st, rms_full_0st) = bench_mode(nam_a2::NamA2Quality::Full, 0.0);
        let (ms_full_2st, rms_full_2st) = bench_mode(nam_a2::NamA2Quality::Full, -2.0);
        let (ms_lite_0st, rms_lite_0st) = bench_mode(nam_a2::NamA2Quality::Lite, 0.0);
        let (ms_lite_2st, rms_lite_2st) = bench_mode(nam_a2::NamA2Quality::Lite, -2.0);

        println!(
            "Rust dsp_core v3.0 1.0s @ 48kHz (128-smp blocks, TS + Amp-Core v3.0 NAM A2+ + HdClarityV2 + 8192 LivingCab):"
        );
        println!(
            "  A2-Full @  0 st: {:.2} ms ({:.2}% CPU) | rms={:.4}",
            ms_full_0st,
            ms_full_0st / 10.0,
            rms_full_0st
        );
        println!(
            "  A2-Full @ -2 st: {:.2} ms ({:.2}% CPU) | rms={:.4}",
            ms_full_2st,
            ms_full_2st / 10.0,
            rms_full_2st
        );
        println!(
            "  A2-Lite @  0 st: {:.2} ms ({:.2}% CPU) | rms={:.4}",
            ms_lite_0st,
            ms_lite_0st / 10.0,
            rms_lite_0st
        );
        println!(
            "  A2-Lite @ -2 st: {:.2} ms ({:.2}% CPU) | rms={:.4}",
            ms_lite_2st,
            ms_lite_2st / 10.0,
            rms_lite_2st
        );

        // Verify non-silent finite output across all modes
        for (name, rms) in [
            ("Full 0st", rms_full_0st),
            ("Full -2st", rms_full_2st),
            ("Lite 0st", rms_lite_0st),
            ("Lite -2st", rms_lite_2st),
        ] {
            assert!(
                rms.is_finite() && rms > 1e-4,
                "Unexpected output rms for {}: {}",
                name,
                rms
            );
        }
    }
}
