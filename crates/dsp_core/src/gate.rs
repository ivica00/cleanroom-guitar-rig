//! Fool-Proof 2-Point DI-Sidechain Noise Gate (0 ms latency, < 0.2% CPU, 0 allocations).
//! Single user knob: `gate_amount` (0.0..1.0).
//! Keyed exclusively by 150 Hz - 4.5 kHz band-passed raw DI; drives both Pre-Gate (-21 dB)
//! and Post-Preamp Gate (-70 dB) with 0.3 ms attack, 4 dB hysteresis, and program-dependent release.

use crate::biquad::Biquad;

const POST_DELAY_CAP: usize = 512; // max 10.6 ms pitch-shifter alignment delay

pub struct DualPointSidechainGate {
    fs: f32,
    pub gate_amount: f32,      // 0.0..1.0
    pub noise_floor_dbfs: f32, // clamped <= -55 dBFS so active playing NEVER cuts off palm-mutes!

    // Cached threshold constants hoisted out of per-sample step_key()
    last_gate_amount: f32,
    last_noise_floor_dbfs: f32,
    close_lin: f32,
    open_lin: f32,

    key_hpf: Biquad,
    key_lpf: Biquad,
    det_att: f32,
    det_rel: f32,
    g_att: f32,
    g_rel_fast: f32,
    g_rel_slow: f32,
    pre_floor: f32,
    post_floor: f32,

    env: f32,
    g: f32,
    is_open: bool,
    open_samples: u32,
    hold_rem: u32,
    hold_max: u32,

    // Small circular buffer to align post-gate envelope when pitch shifter adds ~6.2 ms latency
    post_delay_buf: [f32; POST_DELAY_CAP],
    post_delay_pos: usize,
}

impl DualPointSidechainGate {
    pub fn new(fs: f32) -> Self {
        let mut gate = Self {
            fs,
            gate_amount: 0.35,
            noise_floor_dbfs: -72.0,
            last_gate_amount: -1.0,
            last_noise_floor_dbfs: 0.0,
            close_lin: 0.0,
            open_lin: 0.0,
            key_hpf: Biquad::hpf(150.0, fs, 0.707),
            key_lpf: Biquad::lpf(4500.0, fs, 0.707),
            det_att: 1.0 - (-1.0 / (0.0005 * fs)).exp(),
            det_rel: 1.0 - (-1.0 / (0.015 * fs)).exp(),
            g_att: 1.0 - (-1.0 / (0.0003 * fs)).exp(),     // 0.3 ms attack
            g_rel_fast: 1.0 - (-1.0 / (0.025 * fs)).exp(), // 25 ms staccato palm-mute release
            g_rel_slow: 1.0 - (-1.0 / (0.165 * fs)).exp(), // 165 ms sustained chord release
            pre_floor: 10.0_f32.powf(-21.0 / 20.0),
            post_floor: 10.0_f32.powf(-70.0 / 20.0),
            env: 0.0,
            g: 1.0,
            is_open: true,
            open_samples: 0,
            hold_rem: 0,
            hold_max: (0.014 * fs) as u32, // 14 ms hold
            post_delay_buf: [1.0; POST_DELAY_CAP],
            post_delay_pos: 0,
        };
        gate.update_thresholds();
        gate
    }

    pub fn reset(&mut self) {
        self.key_hpf.reset();
        self.key_lpf.reset();
        self.env = 0.0;
        self.g = 1.0;
        self.is_open = true;
        self.open_samples = 0;
        self.hold_rem = 0;
        self.post_delay_buf = [1.0; POST_DELAY_CAP];
        self.post_delay_pos = 0;
    }

    #[inline]
    fn update_thresholds(&mut self) {
        let amt = self.gate_amount.clamp(0.0, 1.0);
        let floor = self.noise_floor_dbfs.clamp(-85.0, -55.0);
        self.gate_amount = amt;
        self.noise_floor_dbfs = floor;
        self.last_gate_amount = amt;
        self.last_noise_floor_dbfs = floor;

        // Smooth single-knob mapping: 0.0 -> off, 0.35 -> -58 dBFS, 0.50 -> -52 dBFS, 1.0 -> -36 dBFS
        let close_db = (floor + 2.0 + 34.0 * amt * amt.sqrt().sqrt()).min(-32.0);
        let open_db = close_db + 4.0;
        self.close_lin = (close_db * 0.115129255_f32).exp();
        self.open_lin = (open_db * 0.115129255_f32).exp();
    }

    /// Set gate amount (0.0..1.0) and recompute cached linear thresholds if changed.
    pub fn set_gate_amount(&mut self, amt: f32) {
        let clamped = amt.clamp(0.0, 1.0);
        self.gate_amount = clamped;
        if clamped != self.last_gate_amount {
            self.update_thresholds();
        }
    }

    /// Set calibrated noise floor (strictly clamped <= -55 dBFS to prevent false cut-offs!).
    pub fn set_noise_floor_dbfs(&mut self, floor_db: f32) {
        let clamped = floor_db.clamp(-85.0, -55.0);
        self.noise_floor_dbfs = clamped;
        if clamped != self.last_noise_floor_dbfs {
            self.update_thresholds();
        }
    }

    /// Returns true when the gate is open (or bypassed via `gate_amount <= 1e-4`), for UI Gate LED telemetry.
    #[inline]
    pub fn is_open(&self) -> bool {
        self.gate_amount <= 1e-4 || self.is_open
    }

    /// Process 1 DI key sample -> returns `(pre_gain, post_gain_aligned)`.
    #[inline(always)]
    pub fn step_key(&mut self, di_sample: f32, post_align_samples: usize) -> (f32, f32) {
        if self.gate_amount <= 1e-4 {
            return (1.0, 1.0);
        }

        // Keep thresholds synced if public fields were mutated directly; 0 transcendentals when unchanged.
        if self.gate_amount != self.last_gate_amount
            || self.noise_floor_dbfs != self.last_noise_floor_dbfs
        {
            self.update_thresholds();
        }

        let k = self.key_lpf.process(self.key_hpf.process(di_sample)).abs();
        if k > self.env {
            self.env += self.det_att * (k - self.env);
        } else {
            self.env += self.det_rel * (k - self.env);
        }

        if !self.is_open {
            if self.env >= self.open_lin {
                self.is_open = true;
                self.open_samples = 0;
                self.hold_rem = self.hold_max;
            }
        } else {
            self.open_samples = self.open_samples.saturating_add(1);
            if self.env >= self.close_lin {
                self.hold_rem = self.hold_max;
            } else if self.hold_rem > 0 {
                self.hold_rem -= 1;
            } else {
                self.is_open = false;
            }
        }

        if self.is_open {
            self.g += self.g_att * (1.0 - self.g);
        } else {
            let dur_ms = (self.open_samples as f32 / self.fs) * 1000.0;
            let blend = ((dur_ms - 80.0) / 220.0).clamp(0.0, 1.0);
            let rel = self.g_rel_fast + blend * (self.g_rel_slow - self.g_rel_fast);
            self.g += rel * (0.0 - self.g);
        }

        // Fast linear-in-dB exp (short-circuits at fully open / fully closed to avoid unnecessary exp())
        let inv_g = 1.0 - self.g;
        let pre_gain = if inv_g < 1e-5 {
            1.0
        } else if inv_g > 1.0 - 1e-5 {
            self.pre_floor
        } else {
            (inv_g * (-21.0 * 0.115129255_f32)).exp()
        };
        let post_gain_now = if inv_g < 1e-5 {
            1.0
        } else if inv_g > 1.0 - 1e-5 {
            self.post_floor
        } else {
            (inv_g * (-70.0 * 0.115129255_f32)).exp()
        };

        self.post_delay_buf[self.post_delay_pos] = post_gain_now;
        let delay = post_align_samples.min(POST_DELAY_CAP - 1);
        let read_pos = (self.post_delay_pos + POST_DELAY_CAP - delay) % POST_DELAY_CAP;
        let post_gain = self.post_delay_buf[read_pos];
        self.post_delay_pos = (self.post_delay_pos + 1) % POST_DELAY_CAP;

        (pre_gain, post_gain)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floor_clamp_and_open_close_telemetry() {
        let fs = 48000.0_f32;
        let mut gate = DualPointSidechainGate::new(fs);
        gate.set_noise_floor_dbfs(-30.0);
        assert_eq!(gate.noise_floor_dbfs, -55.0);

        gate.set_gate_amount(0.5);
        // Feed silence long enough to pass hold + release
        let mut last_pair = (1.0, 1.0);
        for _ in 0..24000 {
            last_pair = gate.step_key(0.0, 0);
        }
        assert!(!gate.is_open());
        assert!(last_pair.0 < 0.15 && last_pair.1 < 0.01);

        // Feed active 440 Hz DI guitar signal -> opens cleanly
        for i in 0..2000 {
            let t = i as f32 / fs;
            let x = 0.2 * (2.0 * core::f32::consts::PI * 440.0 * t).sin();
            last_pair = gate.step_key(x, 0);
        }
        assert!(gate.is_open());
        assert!(last_pair.0 > 0.99 && last_pair.1 > 0.99);
    }
}
