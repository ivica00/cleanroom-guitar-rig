//! Clean-room White-Box ADAA Pre-FX Pedals (TS-style Mid-Hump Overdrive & Clean Tight Boost).
//! Both use 2x Polyphase IIR OS + 1st-order ADAA with 0 heap allocations.

use crate::adaa::{Adaa1AsymTriode, Adaa1SoftTriode};
use crate::biquad::Biquad;
use crate::oversampler::PolyphaseHalfband2x;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreFxMode {
    Off,
    TsOverdrive,
    TightBoost,
}

pub struct TsOverdrivePedal {
    fs: f32,
    os2x: PolyphaseHalfband2x,
    in_hpf: Biquad,
    hp_720: Biquad,
    clipper: Adaa1AsymTriode,
    tone_lpf: Biquad,
    mid_bump: Biquad,
    pub drive: f32,
    pub tone: f32,
    pub level: f32,
    last_drive: f32,
    drive_gain: f32,
    inv_norm: f32,
}

impl TsOverdrivePedal {
    pub fn new(fs: f32) -> Self {
        let fs_os = fs * 2.0;
        let mut p = Self {
            fs,
            os2x: PolyphaseHalfband2x::new(),
            in_hpf: Biquad::onepole_hpf(120.0, fs),
            hp_720: Biquad::onepole_hpf(720.0, fs_os),
            clipper: Adaa1AsymTriode::new(),
            tone_lpf: Biquad::onepole_lpf(4260.0, fs_os),
            mid_bump: Biquad::peaking(1050.0, fs_os, 0.9, 2.2),
            drive: 0.25,
            tone: 0.65,
            level: 0.70,
            last_drive: -1.0,
            drive_gain: 1.8,
            inv_norm: 1.0,
        };
        p.update_drive_cache();
        p.set_tone(0.65);
        p
    }

    #[inline]
    fn update_drive_cache(&mut self) {
        self.last_drive = self.drive;
        let dg = 1.8 + 18.0 * self.drive.max(0.0).powf(1.5);
        self.drive_gain = dg;
        self.inv_norm = 0.55 / (0.35 + 0.12 * dg);
    }

    pub fn set_drive(&mut self, drive: f32) {
        self.drive = drive;
        if self.drive != self.last_drive {
            self.update_drive_cache();
        }
    }

    pub fn set_tone(&mut self, tone: f32) {
        self.tone = tone.clamp(0.0, 1.0);
        let fc = 1400.0 + 4400.0 * self.tone;
        self.tone_lpf.set_onepole_lpf(fc, self.fs * 2.0);
    }

    pub fn reset(&mut self) {
        self.os2x.reset();
        self.in_hpf.reset();
        self.hp_720.reset();
        self.clipper.reset();
        self.tone_lpf.reset();
        self.mid_bump.reset();
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        if self.drive != self.last_drive {
            self.update_drive_cache();
        }
        let x_in = self.in_hpf.process(x);
        let mut s2 = self.os2x.upsample(x_in);
        let dg = self.drive_gain;
        let inv_norm = self.inv_norm;
        for s in &mut s2 {
            let hp = self.hp_720.process(*s);
            let clipped = *s + inv_norm * self.clipper.process(hp * dg, 1.0, 1.0);
            *s = self.mid_bump.process(self.tone_lpf.process(clipped));
        }
        self.os2x.downsample(s2) * (0.5 + 2.2 * self.level)
    }
}

pub struct CleanTightBoostPedal {
    fs: f32,
    os2x: PolyphaseHalfband2x,
    tight_hpf: Biquad,
    bite_shelf: Biquad,
    limiter: Adaa1SoftTriode,
    pub boost_db: f32,
    last_boost_db: f32,
    boost_lin: f32,
}

impl CleanTightBoostPedal {
    pub fn new(fs: f32) -> Self {
        let mut p = Self {
            fs,
            os2x: PolyphaseHalfband2x::new(),
            tight_hpf: Biquad::onepole_hpf(140.0, fs),
            bite_shelf: Biquad::highshelf(1800.0, fs, 2.0, 0.7),
            limiter: Adaa1SoftTriode::new(),
            boost_db: 6.0,
            last_boost_db: f32::NAN,
            boost_lin: 1.0,
        };
        p.update_boost_cache();
        p
    }

    #[inline]
    fn update_boost_cache(&mut self) {
        self.last_boost_db = self.boost_db;
        self.boost_lin = 10.0_f32.powf(self.boost_db / 20.0);
    }

    pub fn set_boost_db(&mut self, boost_db: f32) {
        self.boost_db = boost_db;
        if self.boost_db != self.last_boost_db {
            self.update_boost_cache();
        }
    }

    pub fn set_tight_hz(&mut self, hz: f32) {
        self.tight_hpf.set_onepole_hpf(hz.clamp(60.0, 280.0), self.fs);
    }

    pub fn reset(&mut self) {
        self.os2x.reset();
        self.tight_hpf.reset();
        self.bite_shelf.reset();
        self.limiter.reset();
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        if self.boost_db != self.last_boost_db {
            self.update_boost_cache();
        }
        let y = self.bite_shelf.process(self.tight_hpf.process(x));
        let mut s2 = self.os2x.upsample(y);
        let lin = self.boost_lin;
        for s in &mut s2 {
            *s = self.limiter.process(*s * lin, 0.35, 0.35);
        }
        self.os2x.downsample(s2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cached_params_match_expected_and_stay_finite() {
        let fs = 48000.0_f32;
        let mut ts = TsOverdrivePedal::new(fs);
        ts.set_drive(0.6);
        let expected_dg = 1.8 + 18.0 * 0.6_f32.powf(1.5);
        assert!((ts.drive_gain - expected_dg).abs() < 1e-6);

        let mut boost = CleanTightBoostPedal::new(fs);
        boost.boost_db = 9.0; // direct field write must sync on process()
        let y_ts = ts.process(0.1);
        let y_boost = boost.process(0.1);
        assert!(y_ts.is_finite() && y_boost.is_finite());
        assert!((boost.boost_lin - 10.0_f32.powf(9.0 / 20.0)).abs() < 1e-6);
    }
}
