//! Transparent Zero-Latency Auto-Hum Remover (0 ms latency, < 0.1% CPU, 0 runtime allocations).
//!
//! Studio-transparent design (eliminates metallic ringing & phaser coloration):
//! - **Off by default** in `GuitarRig` (opt-in via `auto_hum` toggle for noisy single-coil rigs).
//! - **Strict Absolute + SNR Detection Gate:** requires real audible mains hum (`> -66 dBFS`
//!   absolute harmonic energy AND `> +13 dB` SNR above `±7 Hz` local floor across `>= 2` harmonics,
//!   including the 50/60 Hz fundamental) during true quiet idle pauses (`RMS < -36 dBFS`). Clean
//!   interfaces like MiniFuse 1 stay in **100% bit-exact bypass** even when enabled.
//! - **Surgical Bounded-Depth Peaking Cuts (`Q = 65..100`, max 3 harmonics `1f/2f/3f`, `-14..-20 dB`):**
//!   avoids infinite-depth `Q = 35` notch ringing and preserves guitar fundamentals (`G2/D3/G3/B3`)
//!   with `< 0.15 dB` musical impact.
//! - **Locked Stability:** never toggles or dry/wet-phaser-crossfades while playing notes.

use crate::biquad::Biquad;
use core::f64::consts::PI as PI_F64;

const NUM_HARMONICS: usize = 3; // Surgical 1f, 2f, 3f only (50/100/150 or 60/120/180 Hz)
const BINS_PER_HARMONIC: usize = 3; // [f, f - 7 Hz, f + 7 Hz]
const BINS_PER_GRID: usize = NUM_HARMONICS * BINS_PER_HARMONIC; // 9
const NUM_BINS: usize = BINS_PER_GRID * 2; // 18

const H50: [f32; NUM_HARMONICS] = [50.0, 100.0, 150.0];
const H60: [f32; NUM_HARMONICS] = [60.0, 120.0, 180.0];
const HARMONIC_Q: [f32; NUM_HARMONICS] = [65.0, 90.0, 105.0];

/// Minimum absolute harmonic power to count as real audible hum (`~ -66 dBFS`, amp ~ `0.0005`).
const MIN_HUM_POWER: f32 = 2.5e-7;
/// Minimum SNR above +/-7 Hz neighbor floor in dB.
const MIN_HUM_SNR_DB: f32 = 13.0;
/// Maximum idle RMS threshold (`-36 dBFS`) so guitar playing never triggers re-evaluation.
const MAX_IDLE_RMS: f32 = 0.015;

pub struct AutoHumRemover {
    fs: f32,
    pub auto_hum: bool,
    filters: [Biquad; NUM_HARMONICS],
    filter_freqs: [f32; NUM_HARMONICS],
    filter_depths: [f32; NUM_HARMONICS],
    num_filters: usize,
    pub detected_grid_hz: Option<u32>,
    fade_pos: f32,
    fade_step: f32,
    active: bool,
    clean_idle_streak: u32,

    // Incremental 400 ms Goertzel resonator bank (18 bins, 0 heap allocs)
    window_len: usize,
    cos_w: [f64; NUM_BINS],
    sin_w: [f64; NUM_BINS],
    coeff: [f64; NUM_BINS],
    s1: [f64; NUM_BINS],
    s2: [f64; NUM_BINS],

    // Coupled-phasor Hann window recurrence
    win_dc: f64,
    win_ds: f64,
    win_cos: f64,
    win_sin: f64,
    win_sum: f64,

    // Quiet-frame RMS tracker
    idle_pos: usize,
    idle_rms_acc: f32,
    min_frame_rms: f32,
}

impl AutoHumRemover {
    pub fn new(fs: f32) -> Self {
        let window_len = ((0.400 * fs).round() as usize).max(4096); // 19200 @ 48 kHz (400 ms)
        let fs64 = fs as f64;

        let mut cos_w = [0.0_f64; NUM_BINS];
        let mut sin_w = [0.0_f64; NUM_BINS];
        let mut coeff = [0.0_f64; NUM_BINS];

        let mut idx = 0usize;
        for grid in [&H50, &H60] {
            for &f in grid {
                for freq in [f, f - 7.0, f + 7.0] {
                    let w = 2.0 * PI_F64 * (freq as f64) / fs64;
                    let cw = w.cos();
                    let sw = w.sin();
                    cos_w[idx] = cw;
                    sin_w[idx] = sw;
                    coeff[idx] = 2.0 * cw;
                    idx += 1;
                }
            }
        }

        let dtheta = 2.0 * PI_F64 / (window_len.saturating_sub(1).max(1) as f64);

        Self {
            fs,
            auto_hum: true,
            filters: [Biquad::identity(); NUM_HARMONICS],
            filter_freqs: [0.0; NUM_HARMONICS],
            filter_depths: [0.0; NUM_HARMONICS],
            num_filters: 0,
            detected_grid_hz: None,
            fade_pos: 0.0,
            fade_step: 1.0 / (0.080 * fs).max(1.0), // 80 ms clickless crossfade
            active: false,
            clean_idle_streak: 0,
            window_len,
            cos_w,
            sin_w,
            coeff,
            s1: [0.0; NUM_BINS],
            s2: [0.0; NUM_BINS],
            win_dc: dtheta.cos(),
            win_ds: dtheta.sin(),
            win_cos: 1.0,
            win_sin: 0.0,
            win_sum: 0.0,
            idle_pos: 0,
            idle_rms_acc: 0.0,
            min_frame_rms: 1.0,
        }
    }

    pub fn reset(&mut self) {
        for f in &mut self.filters {
            f.reset();
        }
        self.active = false;
        self.fade_pos = 0.0;
        self.num_filters = 0;
        self.detected_grid_hz = None;
        self.clean_idle_streak = 0;
        self.min_frame_rms = 1.0;
        self.reset_accumulators();
    }

    /// Returns true when hum filters are currently engaged.
    #[inline]
    pub fn is_active(&self) -> bool {
        self.auto_hum && self.active
    }

    /// Returns `Some(50)` or `Some(60)` when a mains hum grid is locked, or `None` when clean/off.
    #[inline]
    pub fn detected_grid_hz(&self) -> Option<u32> {
        if self.auto_hum && self.active {
            self.detected_grid_hz
        } else {
            None
        }
    }

    #[inline]
    fn reset_accumulators(&mut self) {
        self.s1 = [0.0; NUM_BINS];
        self.s2 = [0.0; NUM_BINS];
        self.win_cos = 1.0;
        self.win_sin = 0.0;
        self.win_sum = 0.0;
        self.idle_pos = 0;
        self.idle_rms_acc = 0.0;
    }

    #[inline]
    fn bin_power(&self, k: usize, inv_win_sum_sq: f64) -> f32 {
        let re = self.s1[k] - self.s2[k] * self.cos_w[k];
        let im = self.s2[k] * self.sin_w[k];
        // Scale by 4 so a unit-amplitude sine produces ~1.0 power (RMS^2 = 0.5)
        (4.0 * (re * re + im * im) * inv_win_sum_sq) as f32
    }

    /// Evaluate the completed Goertzel window and configure surgical bounded-depth peaking filters
    /// ONLY if real audible mains hum (`> -66 dBFS` AND `> +13 dB` SNR, fundamental + `>= 1`
    /// harmonic) is present.
    fn evaluate_accumulators(&mut self) {
        let inv_win_sum_sq = 1.0 / (self.win_sum * self.win_sum + 1e-18);

        let score_grid = |base: usize, harmonics: &[f32; NUM_HARMONICS]| -> (
            f32,
            [f32; NUM_HARMONICS],
            [f32; NUM_HARMONICS],
            [f32; NUM_HARMONICS],
            usize,
        ) {
            let mut freqs = [0.0_f32; NUM_HARMONICS];
            let mut qs = [80.0_f32; NUM_HARMONICS];
            let mut depths = [0.0_f32; NUM_HARMONICS];
            let mut count = 0usize;
            let mut fund_present = false;
            let mut total_snr = 0.0_f32;

            for (h, &f) in harmonics.iter().enumerate() {
                let b = base + h * BINS_PER_HARMONIC;
                let p_sig = self.bin_power(b, inv_win_sum_sq);
                let p_lo = self.bin_power(b + 1, inv_win_sum_sq);
                let p_hi = self.bin_power(b + 2, inv_win_sum_sq);
                let p_ref = 0.5 * (p_lo + p_hi) + 1e-18;
                let snr_db = 10.0 * ((p_sig + 1e-18) / p_ref).log10();

                if p_sig >= MIN_HUM_POWER && snr_db > MIN_HUM_SNR_DB {
                    if h == 0 {
                        fund_present = true;
                    }
                    freqs[count] = f;
                    qs[count] = HARMONIC_Q[h];
                    // Bounded surgical cut proportional to hum excess: -14..-22 dB (never -inf ringing!)
                    depths[count] = -(snr_db * 0.85).clamp(14.0, 22.0);
                    count += 1;
                    total_snr += snr_db;
                }
            }
            let valid = fund_present && count >= 2;
            (if valid { total_snr } else { 0.0 }, freqs, qs, depths, count)
        };

        let (s50, f50, q50, d50, n50) = score_grid(0, &H50);
        let (s60, f60, q60, d60, n60) = score_grid(BINS_PER_GRID, &H60);

        if s50 == 0.0 && s60 == 0.0 {
            // Require 3 consecutive clean idle windows (~1.2 s) before disengaging to prevent
            // phaser-like pumping between musical phrases.
            self.clean_idle_streak = self.clean_idle_streak.saturating_add(1);
            if !self.active || self.clean_idle_streak >= 3 {
                self.active = false;
                self.detected_grid_hz = None;
            }
            return;
        }

        self.clean_idle_streak = 0;
        let (grid, freqs, qs, depths, n_keep) = if s50 >= s60 {
            (50, f50, q50, d50, n50)
        } else {
            (60, f60, q60, d60, n60)
        };
        self.detected_grid_hz = Some(grid);
        self.num_filters = n_keep;
        for i in 0..n_keep {
            let freq_changed = (self.filter_freqs[i] - freqs[i]).abs() > 1e-3;
            let depth_changed = (self.filter_depths[i] - depths[i]).abs() > 1.5;
            if freq_changed || depth_changed {
                self.filter_freqs[i] = freqs[i];
                self.filter_depths[i] = depths[i];
                self.filters[i].set_peaking(freqs[i], self.fs, qs[i], depths[i]);
            }
        }
        self.active = true;
    }

    /// Analyze an offline idle slice and update surgical hum cuts if real hum is detected.
    pub fn analyze_idle_slice(&mut self, seg: &[f32]) {
        if !self.auto_hum || seg.len() < 4096 {
            return;
        }
        self.reset_accumulators();
        let dtheta = 2.0 * PI_F64 / (seg.len().saturating_sub(1).max(1) as f64);
        let dc = dtheta.cos();
        let ds = dtheta.sin();
        let mut c = 1.0_f64;
        let mut s = 0.0_f64;
        for &x in seg {
            let win = 0.5 * (1.0 - c);
            let xw = (x as f64) * win;
            self.win_sum += win;
            for k in 0..NUM_BINS {
                let s0 = xw + self.coeff[k] * self.s1[k] - self.s2[k];
                self.s2[k] = self.s1[k];
                self.s1[k] = s0;
            }
            let next_c = c * dc - s * ds;
            let next_s = s * dc + c * ds;
            c = next_c;
            s = next_s;
        }
        self.evaluate_accumulators();
        self.reset_accumulators();
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        if !self.auto_hum {
            // Reset fade cleanly so re-enabling later never clicks
            self.fade_pos = 0.0;
            return x;
        }

        // Incremental 1-sample Goertzel update across 18 bins (zero cos() calls, zero allocs)
        let win = 0.5 * (1.0 - self.win_cos);
        let xw = (x as f64) * win;
        self.win_sum += win;

        let next_c = self.win_cos * self.win_dc - self.win_sin * self.win_ds;
        let next_s = self.win_sin * self.win_dc + self.win_cos * self.win_ds;
        self.win_cos = next_c;
        self.win_sin = next_s;

        for k in 0..NUM_BINS {
            let s0 = xw + self.coeff[k] * self.s1[k] - self.s2[k];
            self.s2[k] = self.s1[k];
            self.s1[k] = s0;
        }

        self.idle_rms_acc += x * x;
        self.idle_pos += 1;

        if self.idle_pos >= self.window_len {
            let rms = (self.idle_rms_acc / self.window_len as f32).sqrt();
            if rms < self.min_frame_rms && rms > 1e-6 {
                self.min_frame_rms = rms;
            }
            // Strict true-idle gate: NEVER re-evaluate during guitar playing or chord sustain!
            if rms <= self.min_frame_rms * 1.8 && rms < MAX_IDLE_RMS {
                self.evaluate_accumulators();
            }
            self.reset_accumulators();
        }

        let target = if self.active { 1.0 } else { 0.0 };
        if self.fade_pos < target {
            self.fade_pos = (self.fade_pos + self.fade_step).min(1.0);
        } else if self.fade_pos > target {
            self.fade_pos = (self.fade_pos - self.fade_step).max(0.0);
        }

        if self.fade_pos <= 1e-6 || self.num_filters == 0 {
            return x;
        }

        let mut y = x;
        for i in 0..self.num_filters {
            y = self.filters[i].process(y);
        }
        if self.fade_pos >= 1.0 - 1e-6 {
            y
        } else {
            (1.0 - self.fade_pos) * x + self.fade_pos * y
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_60hz_hum_and_attenuates() {
        let fs = 48000.0_f32;
        let mut hum = AutoHumRemover::new(fs);
        assert!(!hum.is_active());
        assert_eq!(hum.detected_grid_hz(), None);

        let mut in_rms_acc = 0.0_f32;
        let mut out_rms_acc = 0.0_f32;
        let tail_start = 48000usize;
        let total = 64000usize;
        for i in 0..total {
            let t = i as f32 / fs;
            let x = 0.008 * (2.0 * core::f32::consts::PI * 60.0 * t).sin()
                + 0.005 * (2.0 * core::f32::consts::PI * 120.0 * t).sin()
                + 0.003 * (2.0 * core::f32::consts::PI * 180.0 * t).sin();
            let y = hum.process(x);
            if i >= tail_start {
                in_rms_acc += x * x;
                out_rms_acc += y * y;
            }
        }
        assert!(hum.is_active(), "Expected 60 Hz hum to activate surgical cuts");
        assert_eq!(hum.detected_grid_hz(), Some(60));
        let atten_db = 10.0 * (out_rms_acc / in_rms_acc.max(1e-18)).log10();
        assert!(
            atten_db < -14.0,
            "Expected >= 14 dB hum attenuation, got {:.1} dB",
            atten_db
        );
    }

    #[test]
    fn detects_50hz_hum() {
        let fs = 48000.0_f32;
        let mut hum = AutoHumRemover::new(fs);
        for i in 0..20000usize {
            let t = i as f32 / fs;
            let x = 0.008 * (2.0 * core::f32::consts::PI * 50.0 * t).sin()
                + 0.005 * (2.0 * core::f32::consts::PI * 150.0 * t).sin();
            let _ = hum.process(x);
        }
        assert!(hum.is_active());
        assert_eq!(hum.detected_grid_hz(), Some(50));
    }

    #[test]
    fn single_harmonic_does_not_false_trigger() {
        let fs = 48000.0_f32;
        let mut hum = AutoHumRemover::new(fs);
        for i in 0..20000usize {
            let t = i as f32 / fs;
            let x = 0.008 * (2.0 * core::f32::consts::PI * 50.0 * t).sin();
            let _ = hum.process(x);
        }
        assert!(!hum.is_active());
    }

    #[test]
    fn clean_interface_microscopic_spur_stays_in_bit_exact_bypass() {
        let fs = 48000.0_f32;
        let mut hum = AutoHumRemover::new(fs);
        // Microscopic -86 dBFS USB idle spur (0.00005) — inaudible, must NEVER trigger!
        for i in 0..40000usize {
            let t = i as f32 / fs;
            let x = 0.00005 * (2.0 * core::f32::consts::PI * 50.0 * t).sin()
                + 0.00003 * (2.0 * core::f32::consts::PI * 100.0 * t).sin();
            let y = hum.process(x);
            assert_eq!(y, x, "Clean interface must remain in bit-exact bypass");
        }
        assert!(!hum.is_active());
    }

    #[test]
    fn surgical_filters_preserve_guitar_chord_transparency() {
        let fs = 48000.0_f32;
        let mut hum = AutoHumRemover::new(fs);
        // First lock onto real 50 Hz mains hum
        for i in 0..24000usize {
            let t = i as f32 / fs;
            let x = 0.008 * (2.0 * core::f32::consts::PI * 50.0 * t).sin()
                + 0.005 * (2.0 * core::f32::consts::PI * 100.0 * t).sin()
                + 0.003 * (2.0 * core::f32::consts::PI * 150.0 * t).sin();
            let _ = hum.process(x);
        }
        assert!(hum.is_active());
        // Now play an E-minor guitar chord (E2=82.4, B2=123.5, E3=164.8, G3=196.0, B3=246.9 Hz)
        let mut in_e = 0.0_f64;
        let mut out_e = 0.0_f64;
        for i in 0..24000usize {
            let t = i as f32 / fs;
            let x = 0.20 * (2.0 * core::f32::consts::PI * 82.41 * t).sin()
                + 0.18 * (2.0 * core::f32::consts::PI * 123.47 * t).sin()
                + 0.16 * (2.0 * core::f32::consts::PI * 164.81 * t).sin()
                + 0.15 * (2.0 * core::f32::consts::PI * 196.00 * t).sin()
                + 0.14 * (2.0 * core::f32::consts::PI * 246.94 * t).sin();
            let y = hum.process(x);
            if i >= 4800 {
                in_e += (x as f64) * (x as f64);
                out_e += (y as f64) * (y as f64);
            }
        }
        let delta_db = 10.0 * (out_e / in_e).log10();
        assert!(
            delta_db.abs() < 0.15,
            "Guitar chord level shifted too much with Hum active: {:.3} dB",
            delta_db
        );
    }
}
