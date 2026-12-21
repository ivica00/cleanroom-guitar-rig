//! Studio-Grade `HD Clarity Pro v2` (Zero-Allocation, 0.00 ms Latency).
//!
//! Replaces phase-incoherent bandpass subtraction/addition and fixed amplitude thresholds with:
//! 1. **Spectral-Ratio Dynamic De-Mud (Cytomic TPT-SVF Bell, tuning-aware):**
//!    Tracks 150–320 Hz energy vs broadband RMS (immune to guitar volume, pickups, and Master),
//!    smoothly dipping up to -2.2 dB ONLY on palm-mute surges with zero comb-filtering.
//! 2. **Compression-Aware DI Pick-Transient Restorer (Cytomic TPT-SVF Presence Bell):**
//!    Compares high-passed DI fast/slow log-envelopes against the amp output's fast/slow
//!    log-envelopes to measure instantaneous crest-factor loss (`c_crush`), restoring
//!    2.2–6.5 kHz pick snap (up to +2.5 dB) proportionally to actual amp compression
//!    (transparent on Clean, surgical on Rhythm/Lead).
//!    Uses 3.0 ms / 28 ms fast and 25 ms / 80 ms slow envelopes, 4 ms 1-pole gain smoothing,
//!    and control-rate (8-sample) SVF coefficient updates to eliminate AM flutter and zipper noise.
//! 3. **Surgical Fizz-Notch (-1.0 dB @ 4.2 kHz, Q=3.5) + Air Shelf (+1.5 dB @ 5.2 kHz).**

use crate::biquad::{Biquad, CytomicSvf};

#[inline(always)]
fn env_coeff(tau_sec: f32, fs: f32) -> f32 {
    1.0 - (-1.0 / (tau_sec * fs).max(1.0)).exp()
}

#[inline(always)]
fn smoothstep(x: f32, edge0: f32, edge1: f32) -> f32 {
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[derive(Clone, Copy, Debug)]
pub struct HdClarityV2 {
    fs: f32,
    clarity: f32,

    // Precomputed warped tangents for zero-trig control-rate TPT-SVF modulation
    mud_g: f32,
    pick_g: f32,

    // 4 ms 1-pole gain smoothing + 8-sample control-rate SVF update counter
    smooth_alpha: f32,
    demud_db_smooth: f32,
    pick_db_smooth: f32,
    ctrl_counter: u8,

    // Module A: Spectral-Ratio Dynamic De-Mud (150–320 Hz, tuning-aware around 235 Hz)
    mud_det_bp: CytomicSvf,
    demud_svf: CytomicSvf,
    mud_atk: f32,
    mud_rel: f32,
    env_mud_sq: f32,
    env_full_sq: f32,

    // Module B: Compression-Aware DI Pick-Transient Restorer (2.2–6.5 kHz)
    di_hpf: Biquad,
    amp_hpf: Biquad,
    pick_svf: CytomicSvf,
    fast_atk: f32,
    fast_rel: f32,
    slow_atk: f32,
    slow_rel: f32,
    di_fast: f32,
    di_slow: f32,
    amp_fast: f32,
    amp_slow: f32,

    // Module C: Surgical Fizz-Notch (-1.0 dB @ 4.2 kHz, Q=3.5) + Air Shelf (+1.5 dB @ 5.2 kHz)
    fizz_notch: Biquad,
    air_shelf: Biquad,
}

impl Default for HdClarityV2 {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl HdClarityV2 {
    const DEMUD_BASE_HZ: f32 = 235.0;
    const DEMUD_Q: f32 = 1.1;
    const DEMUD_MAX_CUT_DB: f32 = 2.2;
    const MUD_RATIO_LO: f32 = 0.38;
    const MUD_RATIO_HI: f32 = 0.72;

    const PICK_FC_HZ: f32 = 3200.0; // Geometric center of 2.2–6.5 kHz pick-snap band
    const PICK_Q: f32 = 0.85;
    const PICK_MAX_BOOST_DB: f32 = 2.5;

    pub fn new(fs: f32) -> Self {
        let mut s = Self {
            fs,
            clarity: 0.0,
            mud_g: CytomicSvf::prewarp(Self::DEMUD_BASE_HZ, fs),
            pick_g: CytomicSvf::prewarp(Self::PICK_FC_HZ, fs),
            smooth_alpha: env_coeff(0.004, fs),
            demud_db_smooth: 0.0,
            pick_db_smooth: 0.0,
            ctrl_counter: 0,
            mud_det_bp: CytomicSvf::new(),
            demud_svf: CytomicSvf::new(),
            mud_atk: env_coeff(0.004, fs),
            mud_rel: env_coeff(0.065, fs),
            env_mud_sq: 0.0,
            env_full_sq: 0.0,
            di_hpf: Biquad::onepole_hpf(600.0, fs),
            amp_hpf: Biquad::onepole_hpf(600.0, fs),
            pick_svf: CytomicSvf::new(),
            fast_atk: env_coeff(0.003, fs),
            fast_rel: env_coeff(0.028, fs),
            slow_atk: env_coeff(0.025, fs),
            slow_rel: env_coeff(0.080, fs),
            di_fast: 0.0,
            di_slow: 0.0,
            amp_fast: 0.0,
            amp_slow: 0.0,
            fizz_notch: Biquad::identity(),
            air_shelf: Biquad::identity(),
        };
        s.set_params(0.0, 0.0);
        s
    }

    pub fn reset(&mut self) {
        self.demud_db_smooth = 0.0;
        self.pick_db_smooth = 0.0;
        self.ctrl_counter = 0;
        self.mud_det_bp.reset();
        self.demud_svf.reset();
        self.env_mud_sq = 0.0;
        self.env_full_sq = 0.0;
        self.di_hpf.reset();
        self.amp_hpf.reset();
        self.pick_svf.reset();
        self.di_fast = 0.0;
        self.di_slow = 0.0;
        self.amp_fast = 0.0;
        self.amp_slow = 0.0;
        self.fizz_notch.reset();
        self.air_shelf.reset();
    }

    pub fn set_params(&mut self, clarity: f32, semitones: f32) {
        let cl = clarity.clamp(0.0, 1.0);
        self.clarity = cl;

        // Tuning-aware de-mud center frequency (235 Hz in E standard, tracks drop tunings)
        let fc_mud = (Self::DEMUD_BASE_HZ * 2.0_f32.powf(semitones / 18.0)).clamp(120.0, 320.0);
        self.mud_g = CytomicSvf::prewarp(fc_mud, self.fs);
        self.mud_det_bp.set_bandpass(fc_mud, self.fs, 0.9);
        self.demud_svf
            .set_bell_from_g(self.mud_g, Self::DEMUD_Q, self.demud_db_smooth);

        self.pick_g = CytomicSvf::prewarp(Self::PICK_FC_HZ, self.fs);
        self.pick_svf
            .set_bell_from_g(self.pick_g, Self::PICK_Q, self.pick_db_smooth);

        // Surgical fizz-notch (-1.0 dB @ 4.2 kHz, Q=3.5) and studio air shelf (+1.5 dB @ 5.2 kHz)
        self.fizz_notch.set_peaking(4200.0, self.fs, 3.5, -1.0 * cl);
        self.air_shelf.set_highshelf(5200.0, self.fs, 1.5 * cl, 0.707);
    }

    #[inline(always)]
    pub fn process(&mut self, mut y: f32, di_sidechain: f32) -> f32 {
        let cl = self.clarity;
        if cl <= 1e-4 {
            return y;
        }

        let update_svf = self.ctrl_counter == 0;
        self.ctrl_counter = (self.ctrl_counter + 1) & 7;

        // 1. Spectral-Ratio Dynamic De-Mud (level-invariant, zero comb-filtering)
        let mud_sig = self.mud_det_bp.process_bp(y);
        let mud_sq = mud_sig * mud_sig;
        let full_sq = y * y;
        let c_mud = if mud_sq > self.env_mud_sq { self.mud_atk } else { self.mud_rel };
        let c_full = if full_sq > self.env_full_sq { self.mud_atk } else { self.mud_rel };
        self.env_mud_sq += c_mud * (mud_sq - self.env_mud_sq);
        self.env_full_sq += c_full * (full_sq - self.env_full_sq);

        let ratio = self.env_mud_sq.sqrt() / (self.env_full_sq.sqrt() + 1e-5);
        let mud_amt = smoothstep(ratio, Self::MUD_RATIO_LO, Self::MUD_RATIO_HI);
        let demud_db = -Self::DEMUD_MAX_CUT_DB * cl * mud_amt;
        self.demud_db_smooth += self.smooth_alpha * (demud_db - self.demud_db_smooth);
        if update_svf {
            self.demud_svf
                .set_bell_from_g(self.mud_g, Self::DEMUD_Q, self.demud_db_smooth);
        }
        y = self.demud_svf.process_bell(y);

        // 2. Compression-Aware DI Pick-Transient Restorer (2.2–6.5 kHz)
        let di_hp = self.di_hpf.process(di_sidechain).abs();
        let amp_hp = self.amp_hpf.process(y).abs();

        let c_df = if di_hp > self.di_fast { self.fast_atk } else { self.fast_rel };
        let c_ds = if di_hp > self.di_slow { self.slow_atk } else { self.slow_rel };
        self.di_fast += c_df * (di_hp - self.di_fast);
        self.di_slow += c_ds * (di_hp - self.di_slow);

        let c_af = if amp_hp > self.amp_fast { self.fast_atk } else { self.fast_rel };
        let c_as = if amp_hp > self.amp_slow { self.slow_atk } else { self.slow_rel };
        self.amp_fast += c_af * (amp_hp - self.amp_fast);
        self.amp_slow += c_as * (amp_hp - self.amp_slow);

        const EPS: f32 = 1e-4;
        // Deadzone above steady-state rectified-sine fast/slow envelope ratio (~0.17 Np)
        // so sustained notes and steady tones produce exact 0.0 dB pick boost (zero AM ripple).
        const TRANSIENT_THRESH: f32 = 0.22;
        let t_di =
            ((self.di_fast + EPS).ln() - (self.di_slow + EPS).ln() - TRANSIENT_THRESH).max(0.0);
        let t_amp =
            ((self.amp_fast + EPS).ln() - (self.amp_slow + EPS).ln() - TRANSIENT_THRESH).max(0.0);
        let c_crush = (1.0 - t_amp / (t_di + 0.05)).clamp(0.0, 1.0);
        let pick_db = Self::PICK_MAX_BOOST_DB * cl * c_crush * t_di.tanh();
        self.pick_db_smooth += self.smooth_alpha * (pick_db - self.pick_db_smooth);
        if update_svf {
            self.pick_svf
                .set_bell_from_g(self.pick_g, Self::PICK_Q, self.pick_db_smooth);
        }
        y = self.pick_svf.process_bell(y);

        // 3. Surgical Fizz-Notch (-1.0 dB @ 4.2 kHz, Q=3.5) + Air Shelf (+1.5 dB @ 5.2 kHz)
        y = self.fizz_notch.process(y);
        self.air_shelf.process(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_no_alloc::assert_no_alloc;
    use realfft::RealFftPlanner;
    use std::f32::consts::PI;

    #[test]
    fn test_clarity_zero_bit_identical_bypass() {
        let mut c = HdClarityV2::new(48000.0);
        c.set_params(0.0, -2.0);
        for i in 0..4096 {
            let y = ((i as f32 * 0.037).sin() * 0.75) + ((i as f32 * 0.193).cos() * 0.25);
            let di = (i as f32 * 0.111).sin() * 0.5;
            let out = c.process(y, di);
            assert_eq!(
                out.to_bits(),
                y.to_bits(),
                "Expected bit-identical bypass at sample {}",
                i
            );
        }
    }

    #[test]
    fn test_clarity_steady_sine_zero_zipper_and_flat_envelopes() {
        const FS: f32 = 48000.0;
        const N_WARMUP: usize = 24000; // 0.5 s settle
        const N_FFT: usize = 4800; // exact integer cycles for both 200 Hz (20 cyc) and 3 kHz (300 cyc)

        let mut planner = RealFftPlanner::<f64>::new();
        let r2c = planner.plan_fft_forward(N_FFT);

        for &freq_hz in &[200.0_f32, 3000.0_f32] {
            let mut c = HdClarityV2::new(FS);
            c.set_params(1.0, 0.0);

            for i in 0..N_WARMUP {
                let phase = 2.0 * std::f64::consts::PI * freq_hz as f64 * i as f64 / FS as f64;
                let s = (0.5 * phase.sin()) as f32;
                let _ = c.process(s, s);
            }

            let mut buf = vec![0.0_f64; N_FFT];
            let mut demud_min = f32::INFINITY;
            let mut demud_max = f32::NEG_INFINITY;
            let mut pick_min = f32::INFINITY;
            let mut pick_max = f32::NEG_INFINITY;

            for i in 0..N_FFT {
                let idx = N_WARMUP + i;
                let phase = 2.0 * std::f64::consts::PI * freq_hz as f64 * idx as f64 / FS as f64;
                let s = (0.5 * phase.sin()) as f32;
                buf[i] = c.process(s, s) as f64;
                demud_min = demud_min.min(c.demud_db_smooth);
                demud_max = demud_max.max(c.demud_db_smooth);
                pick_min = pick_min.min(c.pick_db_smooth);
                pick_max = pick_max.max(c.pick_db_smooth);
            }

            let demud_span = demud_max - demud_min;
            let pick_span = pick_max - pick_min;

            let mut spectrum = r2c.make_output_vec();
            r2c.process(&mut buf, &mut spectrum).unwrap();

            let fund_bin = (freq_hz * N_FFT as f32 / FS).round() as usize;
            let fund_mag = spectrum[fund_bin].norm() / (N_FFT as f64 * 0.5);

            // Compute worst non-harmonic bin (excluding DC and integer harmonics k * fund_bin)
            let mut max_nonharm_mag = 0.0_f64;
            let mut max_nonharm_bin = 0usize;
            for (k, bin) in spectrum.iter().enumerate().skip(1) {
                if k % fund_bin == 0 {
                    continue;
                }
                let mag = bin.norm() / (N_FFT as f64 * 0.5);
                if mag > max_nonharm_mag {
                    max_nonharm_mag = mag;
                    max_nonharm_bin = k;
                }
            }
            let nonharm_dbfs = 20.0 * max_nonharm_mag.max(1e-15).log10();
            let fund_dbfs = 20.0 * fund_mag.max(1e-15).log10();

            println!(
                "Steady {:.0} Hz @ clarity=1.0: fund={:.2} dBFS | max_nonharm={:.2} dBFS (bin {}, {:.1} Hz) | demud_db=[{:.5}, {:.5}] (span {:.2e}) | pick_db=[{:.5}, {:.5}] (span {:.2e})",
                freq_hz,
                fund_dbfs,
                nonharm_dbfs,
                max_nonharm_bin,
                max_nonharm_bin as f32 * FS / N_FFT as f32,
                demud_min,
                demud_max,
                demud_span,
                pick_min,
                pick_max,
                pick_span,
            );

            assert!(
                nonharm_dbfs < -120.0,
                "Non-harmonic noise floor too high at {} Hz: {:.2} dBFS (bin {})",
                freq_hz,
                nonharm_dbfs,
                max_nonharm_bin
            );
            assert!(
                demud_span < 1e-4,
                "demud_db_smooth not flat at {} Hz: span={:.3e}",
                freq_hz,
                demud_span
            );
            assert!(
                pick_span < 1e-4,
                "pick_db_smooth not flat at {} Hz: span={:.3e}",
                freq_hz,
                pick_span
            );
        }
    }

    #[test]
    fn test_clarity_process_zero_alloc() {
        let mut c = HdClarityV2::new(48000.0);
        c.set_params(1.0, -2.0);
        let mut acc = 0.0_f32;
        assert_no_alloc(|| {
            for i in 0..4096 {
                let s = 0.4 * (2.0 * PI * 220.0 * i as f32 / 48000.0).sin();
                acc += c.process(s, s);
            }
        });
        assert!(acc.is_finite());
    }

    #[test]
    fn test_clarity_transient_restorer_and_ceilings() {
        const FS: f32 = 48000.0;
        let mut c = HdClarityV2::new(FS);
        c.set_params(1.0, 0.0);

        // 1. Warm up on quiet sustained tone (compressed amp = DI = 0.05)
        for i in 0..12000 {
            let s = 0.05 * (2.0 * PI * 2000.0 * i as f32 / FS).sin();
            let _ = c.process(s, s);
        }

        // 2. Inject a crushed pick transient: DI jumps 10x (+20 dB), amp stays compressed (1.2x)
        let mut max_pick_db = 0.0_f32;
        let mut min_demud_db = 0.0_f32;
        for i in 0..4800 {
            let phase = 2.0 * PI * 2000.0 * i as f32 / FS;
            let di = 0.50 * phase.sin();
            let amp = 0.06 * phase.sin();
            let _ = c.process(amp, di);
            max_pick_db = max_pick_db.max(c.pick_db_smooth);
            min_demud_db = min_demud_db.min(c.demud_db_smooth);
        }

        println!(
            "Transient check @ clarity=1.0: max_pick_db={:.3} dB (ceiling {:.1}) | min_demud_db={:.3} dB (floor -{:.1})",
            max_pick_db,
            HdClarityV2::PICK_MAX_BOOST_DB,
            min_demud_db,
            HdClarityV2::DEMUD_MAX_CUT_DB,
        );
        assert!(
            max_pick_db > 0.5 && max_pick_db <= HdClarityV2::PICK_MAX_BOOST_DB + 1e-4,
            "Unexpected pick_db peak: {:.3} dB",
            max_pick_db
        );
        assert!(
            min_demud_db >= -HdClarityV2::DEMUD_MAX_CUT_DB - 1e-4 && min_demud_db <= 0.0,
            "Unexpected demud_db floor: {:.3} dB",
            min_demud_db
        );
    }
}
