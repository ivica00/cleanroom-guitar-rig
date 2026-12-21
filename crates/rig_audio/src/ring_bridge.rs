//! Wait-Free Adaptive Ring-Buffer Bridge for Asynchronous Full-Duplex Audio (Android USB-C OTG & Cross-Platform).
//!
//! Solves the classic USB Audio Class 2.0 full-duplex problem on Android (`Arturia MiniFuse 1`,
//! `Focusrite Scarlett`, etc.) where USB capture arrives in discrete isochronous chunks
//! (`192`/`240`/`384`/`480` frames) completely out of phase with output playback callbacks (`96`/`192` frames):
//! - **Startup Priming:** waits until the ring holds `adaptive_cushion` frames before starting audio,
//!   so output never immediately starves on burst-size mismatches.
//! - **Self-Healing Jitter Cushion:** if a real USB scheduling spike ever causes an underrun,
//!   applies a 16-sample smooth fade-out (eliminating loud pops/crackles into high-gain amps),
//!   bumps `adaptive_cushion` up by one burst (bounded), and re-primes cleanly.
//! - **Observed-Burst-Aware Drift Guard:** tracks the TRUE runtime input burst size (`observed_in_burst`)
//!   and only trims excess frames if queued audio exceeds `2 * adaptive_cushion + 2 * max_burst`,
//!   trimming back to `adaptive_cushion` (never to `0`!), so normal `480`-frame USB packets are NEVER deleted.
//! - **100% Zero Allocations & Zero Locks** on the real-time audio callback thread.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

/// Default lock-free SPSC ring capacity (16,384 mono f32 samples ≈ 341 ms @ 48 kHz).
pub const FULL_DUPLEX_RING_CAPACITY: usize = 16_384;

/// Maximum adaptive cushion allowed during self-healing (2,048 samples ≈ 42.6 ms @ 48 kHz).
const MAX_ADAPTIVE_CUSHION: usize = 2_048;

/// Length of smooth de-click ramp on rare underruns (samples).
const DECLICK_FADE_SAMPLES: usize = 16;

/// Lock-free puller owned exclusively by the real-time Output callback thread.
pub struct AdaptiveRingPuller {
    consumer: rtrb::Consumer<f32>,
    observed_in_burst: Arc<AtomicU32>,
    out_burst: usize,
    adaptive_cushion: usize,
    priming: bool,
    fade_in_remaining: usize,
    last_sample: f32,
}

/// Result of a single real-time `pull_block` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PullOutcome {
    /// True if an underrun occurred on this block (caller may increment XRUN telemetry).
    pub underrun: bool,
    /// Number of drift-excess frames trimmed on this block (normally `0`).
    pub trimmed_frames: usize,
    /// Current target ring cushion in frames.
    pub cushion_frames: usize,
}

impl AdaptiveRingPuller {
    pub fn new(
        consumer: rtrb::Consumer<f32>,
        observed_in_burst: Arc<AtomicU32>,
        out_burst: usize,
        initial_cushion: usize,
    ) -> Self {
        let out_b = out_burst.clamp(32, 2048);
        let cushion = initial_cushion.clamp(out_b, MAX_ADAPTIVE_CUSHION);
        Self {
            consumer,
            observed_in_burst,
            out_burst: out_b,
            adaptive_cushion: cushion,
            priming: true,
            fade_in_remaining: DECLICK_FADE_SAMPLES,
            last_sample: 0.0,
        }
    }

    #[inline]
    pub fn cushion_frames(&self) -> usize {
        self.adaptive_cushion
    }

    /// Pull exactly `dst.len()` mono samples into `dst`, handling startup priming,
    /// burst-size mismatch absorption, anti-click underrun concealment, and gentle drift trimming.
    pub fn pull_block(&mut self, dst: &mut [f32]) -> PullOutcome {
        let n = dst.len();
        if n == 0 {
            return PullOutcome {
                underrun: false,
                trimmed_frames: 0,
                cushion_frames: self.adaptive_cushion,
            };
        }

        let in_burst = (self.observed_in_burst.load(Ordering::Relaxed) as usize).clamp(32, 2048);
        let max_burst = in_burst.max(self.out_burst).max(n);

        // Ensure our cushion is always at least large enough to absorb one full observed input burst
        // without starving smaller output callbacks (e.g. 480-frame USB capture vs 96-frame playback).
        if self.adaptive_cushion < max_burst {
            self.adaptive_cushion = max_burst.min(MAX_ADAPTIVE_CUSHION);
        }

        let mut avail = self.consumer.slots();

        // 1. Startup / post-underrun priming: wait cleanly until ring holds a full cushion.
        if self.priming {
            let needed = self.adaptive_cushion.max(n);
            if avail < needed {
                dst.fill(0.0);
                self.last_sample = 0.0;
                return PullOutcome {
                    underrun: false,
                    trimmed_frames: 0,
                    cushion_frames: self.adaptive_cushion,
                };
            }
            // If a huge burst accumulated while priming, trim only down to `needed`.
            let mut trimmed = 0;
            let prime_cap = (needed + max_burst * 2).min(FULL_DUPLEX_RING_CAPACITY / 2);
            if avail > prime_cap {
                let excess = avail - needed;
                trimmed = self.discard_samples(excess);
                avail = self.consumer.slots();
            }
            self.priming = false;
            self.fade_in_remaining = DECLICK_FADE_SAMPLES;
            let _ = (avail, trimmed);
            return self.read_steady_block(dst, max_burst, trimmed);
        }

        self.read_steady_block(dst, max_burst, 0)
    }

    fn read_steady_block(
        &mut self,
        dst: &mut [f32],
        max_burst: usize,
        mut trimmed: usize,
    ) -> PullOutcome {
        let n = dst.len();
        let mut avail = self.consumer.slots();

        // 2. Clock-drift guard: NEVER trigger on normal USB capture bursts!
        // Only trim if queue exceeds 2x cushion + 2x max_burst (with a safe >= 1024 frame floor).
        let max_allowed = (self.adaptive_cushion * 2 + max_burst * 2)
            .max(self.adaptive_cushion + 512)
            .min(FULL_DUPLEX_RING_CAPACITY / 2);
        if avail > max_allowed {
            let excess = avail.saturating_sub(self.adaptive_cushion.max(n));
            if excess > 0 {
                trimmed += self.discard_samples(excess);
                avail = self.consumer.slots();
            }
        }

        // 3. Normal steady-state pull (zero clicks, 100% intact audio).
        if avail >= n {
            self.pop_exact(dst);
            if self.fade_in_remaining > 0 {
                let ramp = self.fade_in_remaining.min(n);
                let total = DECLICK_FADE_SAMPLES as f32;
                let done = (DECLICK_FADE_SAMPLES - self.fade_in_remaining) as f32;
                for (i, sample) in dst[..ramp].iter_mut().enumerate() {
                    let g = ((done + i as f32 + 1.0) / total).clamp(0.0, 1.0);
                    *sample *= g;
                }
                self.fade_in_remaining -= ramp;
            }
            self.last_sample = dst[n - 1];
            return PullOutcome {
                underrun: false,
                trimmed_frames: trimmed,
                cushion_frames: self.adaptive_cushion,
            };
        }

        // 4. Genuine underrun: read whatever is available, ramp smoothly to 0.0 (anti-click),
        //    and self-heal by stepping `adaptive_cushion` up by one burst before re-priming!
        if avail > 0 {
            self.pop_exact(&mut dst[..avail]);
            self.last_sample = dst[avail - 1];
        }
        let missing = &mut dst[avail..n];
        let ramp_len = missing.len().min(DECLICK_FADE_SAMPLES);
        for (i, sample) in missing[..ramp_len].iter_mut().enumerate() {
            let g = 1.0 - ((i as f32 + 1.0) / (ramp_len as f32 + 1.0));
            *sample = self.last_sample * g;
        }
        for sample in &mut missing[ramp_len..] {
            *sample = 0.0;
        }
        self.last_sample = 0.0;

        let step = self.out_burst.max(64).min(256);
        self.adaptive_cushion = (self.adaptive_cushion + step).min(MAX_ADAPTIVE_CUSHION);
        self.priming = true;

        PullOutcome {
            underrun: true,
            trimmed_frames: trimmed,
            cushion_frames: self.adaptive_cushion,
        }
    }

    #[inline]
    fn pop_exact(&mut self, dst: &mut [f32]) {
        let n = dst.len();
        if let Ok(chunk) = self.consumer.read_chunk(n) {
            let (a, b) = chunk.as_slices();
            dst[..a.len()].copy_from_slice(a);
            if !b.is_empty() {
                dst[a.len()..a.len() + b.len()].copy_from_slice(b);
            }
            chunk.commit_all();
        } else {
            for s in dst.iter_mut() {
                *s = self.consumer.pop().unwrap_or(0.0);
            }
        }
    }

    #[inline]
    fn discard_samples(&mut self, count: usize) -> usize {
        if count == 0 {
            return 0;
        }
        let avail = self.consumer.slots().min(count);
        if avail == 0 {
            return 0;
        }
        if let Ok(chunk) = self.consumer.read_chunk(avail) {
            let dropped = chunk.len();
            chunk.commit_all();
            dropped
        } else {
            let mut dropped = 0;
            while dropped < avail && self.consumer.pop().is_ok() {
                dropped += 1;
            }
            dropped
        }
    }
}

/// Compute recommended initial Android full-duplex ring cushion from stream properties.
pub fn compute_android_initial_cushion(
    in_burst: u32,
    out_burst: u32,
    is_usb: bool,
    safe_usb_mode: bool,
    buf_pref: rig_state::BufferSizePref,
) -> usize {
    let in_b = (in_burst as usize).clamp(32, 2048);
    let out_b = (out_burst as usize).clamp(32, 2048);
    let max_b = in_b.max(out_b);
    let auto_cushion = if safe_usb_mode {
        (max_b * 2).max(512)
    } else if is_usb {
        // USB UAC2 capture/playback IRQ phase jitter margin (~6..10 ms @ 48 kHz)
        (max_b + out_b.max(96)).max(256)
    } else {
        max_b.max(128)
    };
    let chosen = match buf_pref {
        rig_state::BufferSizePref::Auto => auto_cushion,
        rig_state::BufferSizePref::Fixed(n) => (n as usize).max(max_b),
    };
    chosen.clamp(64, MAX_ADAPTIVE_CUSHION)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig_state::BufferSizePref;

    #[test]
    fn test_usb_burst_mismatch_480_in_vs_96_out_zero_crackle_sine_throughput() {
        // Simulate Arturia MiniFuse 1 over Android USB-C OTG:
        // Capture delivers 480-frame chunks (10 ms @ 48 kHz) while playback runs 96-frame callbacks (2 ms)!
        let (mut prod, cons) = rtrb::RingBuffer::<f32>::new(FULL_DUPLEX_RING_CAPACITY);
        let obs_in = Arc::new(AtomicU32::new(192)); // Android initially reports 192, then delivers 480!
        let init_cushion = compute_android_initial_cushion(192, 96, true, false, BufferSizePref::Auto);
        let mut puller = AdaptiveRingPuller::new(cons, obs_in.clone(), 96, init_cushion);

        let freq = 440.0_f32;
        let sr = 48_000.0_f32;
        let mut in_phase = 0_usize;
        let mut out_buf = [0.0_f32; 96];
        let mut collected = Vec::new();
        let mut underruns_after_warmup = 0_usize;
        let mut trims_after_warmup = 0_usize;

        for tick in 0..200 {
            // Every 5th 2ms tick (10ms), USB capture pushes 480 frames
            if tick % 5 == 0 {
                obs_in.fetch_max(480, Ordering::Relaxed);
                for _ in 0..480 {
                    let s = (2.0 * std::f32::consts::PI * freq * in_phase as f32 / sr).sin();
                    let _ = prod.push(s);
                    in_phase += 1;
                }
            }
            let outcome = puller.pull_block(&mut out_buf);
            if tick >= 15 {
                if outcome.underrun {
                    underruns_after_warmup += 1;
                }
                trims_after_warmup += outcome.trimmed_frames;
                collected.extend_from_slice(&out_buf);
            }
        }

        assert_eq!(underruns_after_warmup, 0, "USB 480-in / 96-out must have 0 underruns after warmup");
        assert_eq!(trims_after_warmup, 0, "Normal 480-frame USB bursts must NEVER be mistakenly trimmed");
        assert!(!collected.is_empty());

        // Verify continuous smooth 440 Hz sine wave with ZERO step discontinuities / crackles!
        let max_step = 2.0 * std::f32::consts::PI * freq / sr + 0.01;
        let mut max_observed_jump = 0.0_f32;
        let mut peak = 0.0_f32;
        for w in collected.windows(2) {
            peak = peak.max(w[0].abs());
            max_observed_jump = max_observed_jump.max((w[1] - w[0]).abs());
        }
        assert!(peak > 0.95, "full sine signal must arrive intact, got peak={peak}");
        assert!(
            max_observed_jump < max_step,
            "detected step discontinuity / crackle: max_jump={max_observed_jump} > {max_step}"
        );
    }

    #[test]
    fn test_underrun_declick_and_self_healing_cushion() {
        let (mut prod, cons) = rtrb::RingBuffer::<f32>::new(FULL_DUPLEX_RING_CAPACITY);
        let obs_in = Arc::new(AtomicU32::new(96));
        let mut puller = AdaptiveRingPuller::new(cons, obs_in, 96, 192);

        // Prime with 256 constant 0.8 samples
        for _ in 0..256 {
            let _ = prod.push(0.8);
        }
        let mut buf = [0.0_f32; 96];
        assert!(!puller.pull_block(&mut buf).underrun);
        assert!(!puller.pull_block(&mut buf).underrun);

        // Only 64 samples left -> 3rd pull triggers underrun + smooth fade + cushion step-up
        let prev_cushion = puller.cushion_frames();
        let outcome = puller.pull_block(&mut buf);
        assert!(outcome.underrun);
        assert!(puller.cushion_frames() > prev_cushion, "cushion should self-heal upward");
        // Verify smooth fade (no hard 0.8 -> 0.0 step click!)
        assert!((buf[63] - 0.8).abs() < 1e-4);
        assert!(buf[64] > 0.6 && buf[64] < 0.8, "fade should ramp smoothly, got {}", buf[64]);
        assert!(buf[95].abs() < 1e-5, "tail should reach silence cleanly");
    }
}
