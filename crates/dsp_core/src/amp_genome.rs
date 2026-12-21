//! Amp-Core v3.0: Slimmable Parametric NAM A2+ Split Signal Chain (0 samples latency, 0 heap allocs).
//!
//! Signal Flow (native 48 kHz, zero oversampling, zero latency):
//!   1. Pre-NAM Shaping: Differential `Tight` HPF (exact identity at `Tight_0`, `semitones >= -2`;
//!      tightens above `Tight_0`, opens `x0.75` + subtle `+1 dB @ 1.8 kHz` bright-cap when `semitones < -2`).
//!   2. `NamA2Engine` (`NAMA2V1`, Slimmable `A2-Full` 8ch / `A2-Lite` 3ch, 2D FiLM `[gain, master]`).
//!   3. `DcBlocker` (10 Hz `f64` 1-pole HPF — eliminates steady DC offset from NAM A2).
//!   4. `DifferentialYehToneStack` (exact `1.0` unity at archetype nominal `(B0, M0, T0)`).
//!   5. Differential Post-NAM NFB (`Resonance` & `Presence`, exact `0.0 dB` bypass at `(R0, P0)`).
//!   6. `HdClarityV2` (DI sidechain transient restorer + tuning-aware de-mud).
//!   7. Linear Output Trim (`y * (output / Out_0)`, exact `1.0` at default).

use crate::biquad::{Biquad, DcBlocker, DifferentialYehToneStack, ToneStackKind};
use crate::clarity::HdClarityV2;
use crate::nam_a2::{NamA2Engine, NamA2Quality, NamA2Weights};
use core::f32::consts::PI;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AmpArchetype {
    Clean,
    Crunch,
    Rhythm,
    Lead,
}

#[derive(Clone, Copy, Debug)]
struct ArchetypeSpec {
    tonestack_kind: ToneStackKind,
    b0: f32,
    m0: f32,
    t0: f32,
    r0: f32,
    p0: f32,
    out0: f32,
    tight0: f32,
    tight_min_hz: f32,
    tight_base_hz: f32,
    tight_max_hz: f32,
    nfb_res_hz: f32,
    nfb_pres_hz: f32,
}

#[inline]
const fn archetype_spec(arch: AmpArchetype) -> ArchetypeSpec {
    match arch {
        AmpArchetype::Clean => ArchetypeSpec {
            tonestack_kind: ToneStackKind::Fender,
            b0: 0.39,
            m0: 0.50,
            t0: 0.62,
            r0: 0.50,
            p0: 0.50,
            out0: 0.65,
            tight0: 0.20,
            tight_min_hz: 35.0,
            tight_base_hz: 45.0,
            tight_max_hz: 110.0,
            nfb_res_hz: 95.0,
            nfb_pres_hz: 2400.0,
        },
        AmpArchetype::Crunch => ArchetypeSpec {
            tonestack_kind: ToneStackKind::Marshall,
            b0: 0.67,
            m0: 0.82,
            t0: 0.50,
            r0: 0.40,
            p0: 0.80,
            out0: 0.69,
            tight0: 0.45,
            tight_min_hz: 55.0,
            tight_base_hz: 72.0,
            tight_max_hz: 150.0,
            nfb_res_hz: 90.0,
            nfb_pres_hz: 3200.0,
        },
        AmpArchetype::Rhythm => ArchetypeSpec {
            tonestack_kind: ToneStackKind::Modern,
            b0: 0.629,
            m0: 0.387,
            t0: 0.539,
            r0: 0.681,
            p0: 0.421,
            out0: 0.864,
            tight0: 0.55,
            tight_min_hz: 65.0,
            tight_base_hz: 78.0,
            tight_max_hz: 185.0,
            nfb_res_hz: 82.0,
            nfb_pres_hz: 3100.0,
        },
        AmpArchetype::Lead => ArchetypeSpec {
            tonestack_kind: ToneStackKind::Modern,
            b0: 0.50,
            m0: 0.50,
            t0: 0.50,
            r0: 0.50,
            p0: 0.50,
            out0: 0.74,
            tight0: 0.50,
            tight_min_hz: 60.0,
            tight_base_hz: 82.0,
            tight_max_hz: 170.0,
            nfb_res_hz: 86.0,
            nfb_pres_hz: 3000.0,
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AmpParams {
    pub archetype: AmpArchetype,
    pub quality: NamA2Quality,
    pub gain: f32,
    pub bass: f32,
    pub mid: f32,
    pub treble: f32,
    pub master: f32,
    pub resonance: f32,
    pub presence: f32,
    pub output: f32,
    pub tight: f32,
    pub clarity: f32,
    pub semitones: f32,
}

impl Default for AmpParams {
    fn default() -> Self {
        Self::preset(AmpArchetype::Rhythm)
    }
}

impl AmpParams {
    pub fn preset(arch: AmpArchetype) -> Self {
        match arch {
            AmpArchetype::Clean => Self {
                archetype: arch,
                quality: NamA2Quality::Full,
                gain: 0.50,
                bass: 0.39,
                mid: 0.50,
                treble: 0.62,
                master: 0.34,
                resonance: 0.50,
                presence: 0.50,
                output: 0.65,
                tight: 0.20,
                clarity: 0.0,
                semitones: 0.0,
            },
            AmpArchetype::Crunch => Self {
                archetype: arch,
                quality: NamA2Quality::Full,
                gain: 0.69,
                bass: 0.67,
                mid: 0.82,
                treble: 0.50,
                master: 0.50,
                resonance: 0.40,
                presence: 0.80,
                output: 0.69,
                tight: 0.45,
                clarity: 0.0,
                semitones: 0.0,
            },
            AmpArchetype::Rhythm => Self {
                archetype: arch,
                quality: NamA2Quality::Full,
                gain: 0.437,
                bass: 0.629,
                mid: 0.387,
                treble: 0.539,
                master: 0.356,
                resonance: 0.681,
                presence: 0.421,
                output: 0.864,
                tight: 0.55,
                clarity: 0.0,
                semitones: 0.0,
            },
            AmpArchetype::Lead => Self {
                archetype: arch,
                quality: NamA2Quality::Full,
                gain: 0.67,
                bass: 0.50,
                mid: 0.50,
                treble: 0.50,
                master: 0.50,
                resonance: 0.50,
                presence: 0.50,
                output: 0.74,
                tight: 0.50,
                clarity: 0.0,
                semitones: 0.0,
            },
        }
    }
}

/// Set `Biquad` to an exact 1st-order differential HPF:
/// `H(s) = (s + 2*pi*f0) / (s + 2*pi*fc)`, discretized via pre-warped bilinear transform.
/// Identically `1.0` when `fc == f0`; attenuates lows when `fc > f0`; opens lows when `fc < f0`.
#[inline]
fn set_diff_onepole_hpf(bq: &mut Biquad, f0: f32, fc: f32, fs: f32) {
    let k0 = (PI * (f0 / fs).clamp(1e-5, 0.49)).tan();
    let kc = (PI * (fc / fs).clamp(1e-5, 0.49)).tan();
    let inv = 1.0 / (1.0 + kc);
    bq.set_coeffs((1.0 + k0) * inv, (k0 - 1.0) * inv, 0.0, (kc - 1.0) * inv, 0.0);
}

pub struct AmpGenome {
    fs: f32,
    params: AmpParams,

    // 1. Pre-NAM Differential Tight HPF + Drop-Aware Bright-Cap (exact bypass at Tight_0, >= -2 st)
    pre_tight_hpf: Biquad,
    pre_tight_active: bool,
    pre_bright_shelf: Biquad,
    pre_bright_active: bool,

    // 2. Slimmable Parametric NAM A2+ Engine + 4 Embedded Archetype Weight Sets
    weights_lib: [NamA2Weights; 4],
    nam: NamA2Engine,

    // 3. Post-NAM 10 Hz f64 DC Blocker
    dc_blocker: DcBlocker,

    // 4. Post-NAM Differential Passive Yeh-Abel-Smith ToneStack (exact 1.0 at B0, M0, T0)
    tmb: DifferentialYehToneStack,

    // 5. Differential Post-NAM NFB Resonance & Presence (exact 0.0 dB bypass at R0, P0)
    nfb_res: Biquad,
    nfb_res_active: bool,
    nfb_pres: Biquad,
    nfb_pres_active: bool,

    // 6. Studio-Grade HD Clarity Pro v2 (0 ms latency, DI sidechain + tuning-aware)
    clarity_v2: HdClarityV2,
}

impl AmpGenome {
    pub fn new(fs: f32, weights_lib: [NamA2Weights; 4]) -> Self {
        let init_params = AmpParams::preset(AmpArchetype::Rhythm);
        let mut amp = Self {
            fs,
            params: init_params,
            pre_tight_hpf: Biquad::identity(),
            pre_tight_active: false,
            pre_bright_shelf: Biquad::identity(),
            pre_bright_active: false,
            weights_lib,
            nam: NamA2Engine::new(),
            dc_blocker: DcBlocker::new(fs),
            tmb: DifferentialYehToneStack::new(),
            nfb_res: Biquad::identity(),
            nfb_res_active: false,
            nfb_pres: Biquad::identity(),
            nfb_pres_active: false,
            clarity_v2: HdClarityV2::new(fs),
        };
        amp.load_archetype(AmpArchetype::Rhythm);
        amp.update_params(init_params);
        amp
    }

    pub fn reset(&mut self) {
        self.pre_tight_hpf.reset();
        self.pre_bright_shelf.reset();
        self.nam.reset();
        self.dc_blocker.reset();
        self.tmb.reset();
        self.nfb_res.reset();
        self.nfb_pres.reset();
        self.clarity_v2.reset();
    }

    fn load_archetype(&mut self, arch: AmpArchetype) {
        let spec = archetype_spec(arch);
        self.pre_tight_hpf.reset();
        self.pre_bright_shelf.reset();
        self.nam.reset();
        self.dc_blocker.reset();
        self.tmb
            .set_reference(spec.tonestack_kind, self.fs as f64, spec.b0, spec.m0, spec.t0);
        self.tmb.reset();
        self.nfb_res.reset();
        self.nfb_pres.reset();
    }

    pub fn update_params(&mut self, p: AmpParams) {
        if p.archetype != self.params.archetype {
            self.load_archetype(p.archetype);
        }
        self.params = p;

        let fs = self.fs;
        let spec = archetype_spec(p.archetype);
        let drop_f = if p.semitones < -2.0 {
            ((-p.semitones - 2.0) / 10.0).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // 1. Pre-NAM Differential Tight HPF + Drop-Aware Bright-Cap
        let fc_tight = if p.tight >= spec.tight0 {
            let t_up = ((p.tight - spec.tight0) / (1.0 - spec.tight0).max(0.05)).clamp(0.0, 1.0);
            spec.tight_base_hz + t_up * (spec.tight_max_hz - spec.tight_base_hz)
        } else {
            let t_down = (p.tight / spec.tight0.max(0.05)).clamp(0.0, 1.0);
            spec.tight_min_hz + t_down * (spec.tight_base_hz - spec.tight_min_hz)
        };
        let fc_eff = (fc_tight * (1.0 - 0.25 * drop_f)).max(25.0);

        if (fc_eff - spec.tight_base_hz).abs() > 1e-3 {
            set_diff_onepole_hpf(&mut self.pre_tight_hpf, spec.tight_base_hz, fc_eff, fs);
            self.pre_tight_active = true;
        } else {
            self.pre_tight_active = false;
        }

        let bright_db = 1.0 * drop_f;
        if bright_db.abs() > 1e-4 {
            self.pre_bright_shelf
                .set_highshelf(1800.0, fs, bright_db, 0.7);
            self.pre_bright_active = true;
        } else {
            self.pre_bright_active = false;
        }

        // 4. Post-NAM Differential Yeh-Abel-Smith ToneStack (dirty-checked inside update)
        self.tmb
            .update(spec.tonestack_kind, fs as f64, p.bass, p.mid, p.treble);

        // 5. Differential Post-NAM NFB Resonance & Presence (0.0 dB exact bypass at R0, P0)
        let res_db = (p.resonance - spec.r0) * 14.0;
        if res_db.abs() > 1e-4 {
            self.nfb_res.set_peaking(spec.nfb_res_hz, fs, 0.90, res_db);
            self.nfb_res_active = true;
        } else {
            self.nfb_res_active = false;
        }

        let pres_db = (p.presence - spec.p0) * 10.0;
        if pres_db.abs() > 1e-4 {
            self.nfb_pres
                .set_highshelf(spec.nfb_pres_hz, fs, pres_db, 0.65);
            self.nfb_pres_active = true;
        } else {
            self.nfb_pres_active = false;
        }

        // 6. HD Clarity Pro v2
        self.clarity_v2.set_params(p.clarity, p.semitones);
    }

    #[inline(always)]
    fn ref_output_gain(&self) -> f32 {
        self.params.output / archetype_spec(self.params.archetype).out0
    }

    /// Process an arbitrary-length mono buffer in 32-sample sub-blocks with 0 latency and 0 heap allocs.
    #[inline]
    pub fn process_block(&mut self, input: &[f32], di_sidechain: &[f32], out: &mut [f32]) {
        let len = input.len().min(di_sidechain.len()).min(out.len());
        if len == 0 {
            return;
        }

        let prof_id = self.params.archetype as usize;
        let quality = self.params.quality;
        let cond = [
            self.params.gain.clamp(0.0, 1.0),
            self.params.master.clamp(0.0, 1.0),
        ];
        let out_gain = self.ref_output_gain();
        let pre_tight_on = self.pre_tight_active;
        let pre_bright_on = self.pre_bright_active;
        let nfb_res_on = self.nfb_res_active;
        let nfb_pres_on = self.nfb_pres_active;

        let mut pre_buf = [0.0_f32; 32];
        let mut nam_buf = [0.0_f32; 32];

        let mut offset = 0usize;
        while offset < len {
            let n = (len - offset).min(32);

            // 1. Pre-NAM Differential Tight HPF + Drop-Aware Bright-Cap
            if pre_tight_on || pre_bright_on {
                for i in 0..n {
                    let mut x = input[offset + i];
                    if pre_tight_on {
                        x = self.pre_tight_hpf.process(x);
                    }
                    if pre_bright_on {
                        x = self.pre_bright_shelf.process(x);
                    }
                    pre_buf[i] = x;
                }
            } else {
                pre_buf[..n].copy_from_slice(&input[offset..offset + n]);
            }

            // 2. Slimmable Parametric NAM A2+ Core (32-sample SIMD block dispatch)
            self.nam.process_block(
                &self.weights_lib[prof_id],
                prof_id,
                quality,
                cond,
                &pre_buf[..n],
                &mut nam_buf[..n],
            );

            // 3..7. DC Blocker -> Differential Yeh TMB -> Differential NFB -> HdClarityV2 -> Output Trim
            for i in 0..n {
                let mut y = self.dc_blocker.process(nam_buf[i]);
                y = self.tmb.process(y);
                if nfb_res_on {
                    y = self.nfb_res.process(y);
                }
                if nfb_pres_on {
                    y = self.nfb_pres.process(y);
                }
                y = self.clarity_v2.process(y, di_sidechain[offset + i]);
                out[offset + i] = y * out_gain;
            }

            offset += n;
        }
    }

    /// Single-sample compatibility entry point (bit-exact with `process_block`).
    #[inline(always)]
    pub fn process(&mut self, x: f32, di_sidechain: f32) -> f32 {
        let inp = [x];
        let sc = [di_sidechain];
        let mut out = [0.0_f32];
        self.process_block(&inp, &sc, &mut out);
        out[0]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_CLEAN_NAM: &[u8] = include_bytes!("../../../assets/nam_a2_clean.bin");
    const TEST_RHYTHM_NAM: &[u8] = include_bytes!("../../../assets/nam_a2_rhythm.bin");

    fn test_weights_lib() -> [NamA2Weights; 4] {
        let wc = NamA2Weights::from_le_bytes(TEST_CLEAN_NAM).expect("valid clean NAMA2V1");
        let wr = NamA2Weights::from_le_bytes(TEST_RHYTHM_NAM).expect("valid rhythm NAMA2V1");
        [wc, wr.clone(), wr.clone(), wr]
    }

    #[test]
    fn test_amp_core_v3_default_bypasses_and_full_vs_lite() {
        let mut amp = AmpGenome::new(48000.0, test_weights_lib());
        for arch in [
            AmpArchetype::Clean,
            AmpArchetype::Crunch,
            AmpArchetype::Rhythm,
            AmpArchetype::Lead,
        ] {
            let p = AmpParams::preset(arch);
            amp.update_params(p);
            assert!(!amp.pre_tight_active, "{:?} pre_tight should bypass at default", arch);
            assert!(!amp.pre_bright_active, "{:?} pre_bright should bypass at default", arch);
            assert!(!amp.nfb_res_active, "{:?} nfb_res should bypass at default", arch);
            assert!(!amp.nfb_pres_active, "{:?} nfb_pres should bypass at default", arch);
            assert!((amp.ref_output_gain() - 1.0).abs() < 1e-6);
        }

        // Verify drop tuning engages pre-NAM shaping
        let mut p_drop = AmpParams::preset(AmpArchetype::Rhythm);
        p_drop.semitones = -12.0;
        amp.update_params(p_drop);
        assert!(amp.pre_tight_active);
        assert!(amp.pre_bright_active);

        // Verify Full and Lite produce finite non-silent output on Rhythm
        let mut inp = [0.0_f32; 256];
        for i in 0..256 {
            inp[i] = 0.08 * (2.0 * PI * 146.8 * i as f32 / 48000.0).sin();
        }
        let mut out_full = [0.0_f32; 256];
        let mut out_lite = [0.0_f32; 256];

        let mut p_full = AmpParams::preset(AmpArchetype::Rhythm);
        p_full.quality = NamA2Quality::Full;
        amp.reset();
        amp.update_params(p_full);
        amp.process_block(&inp, &inp, &mut out_full);

        let mut p_lite = p_full;
        p_lite.quality = NamA2Quality::Lite;
        amp.reset();
        amp.update_params(p_lite);
        amp.process_block(&inp, &inp, &mut out_lite);

        let rms_full = (out_full.iter().map(|v| v * v).sum::<f32>() / 256.0).sqrt();
        let rms_lite = (out_lite.iter().map(|v| v * v).sum::<f32>() / 256.0).sqrt();
        assert!(rms_full.is_finite() && rms_full > 1e-3, "rms_full={}", rms_full);
        assert!(rms_lite.is_finite() && rms_lite > 1e-3, "rms_lite={}", rms_lite);
    }
}
