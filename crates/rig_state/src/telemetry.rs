//! Lock-free audio -> UI telemetry shared across VST3/CLAP and all Standalone backends.

use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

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
    /// Smoothed DSP callback CPU load in percent (`0.0 .. 100.0+`), useful on RPi 5 & Android.
    pub cpu_load_pct_bits: AtomicU32,
    /// Monotonic count of audio callback underruns / overruns (XRUNs).
    pub xrun_count: AtomicU32,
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
            cpu_load_pct_bits: AtomicU32::new(0.0_f32.to_bits()),
            xrun_count: AtomicU32::new(0),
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

    #[inline]
    pub fn cpu_load_pct(&self) -> f32 {
        f32::from_bits(self.cpu_load_pct_bits.load(Ordering::Relaxed))
    }

    #[inline]
    pub fn xruns(&self) -> u32 {
        self.xrun_count.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn record_xrun(&self) {
        self.xrun_count.fetch_add(1, Ordering::Relaxed);
    }

    #[inline]
    pub fn reset_xruns(&self) {
        self.xrun_count.store(0, Ordering::Relaxed);
    }
}
