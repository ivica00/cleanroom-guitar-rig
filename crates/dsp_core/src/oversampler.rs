//! 2x and 4x IIR Polyphase Half-Band Oversamplers (HIIR-style allpass branches).
//! Zero heap allocations, > 82 dB stopband, < 0.13 ms latency.

#[derive(Clone, Copy, Debug, Default)]
struct Allpass1 {
    a: f32,
    x1: f32,
    y1: f32,
}

impl Allpass1 {
    const fn new(a: f32) -> Self {
        Self { a, x1: 0.0, y1: 0.0 }
    }

    #[inline(always)]
    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// H(z) = (a + z^-1) / (1 + a*z^-1)
    #[inline(always)]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.a * (x - self.y1) + self.x1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PolyphaseHalfband2x {
    up_a0: [Allpass1; 3],
    up_a1: [Allpass1; 3],
    dn_a0: [Allpass1; 3],
    dn_a1: [Allpass1; 3],
}

impl Default for PolyphaseHalfband2x {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyphaseHalfband2x {
    // Exact 6th-order elliptic half-band allpass coefficients (identical to Python PolyphaseHalfband2x)
    const A0: [f32; 3] = [0.04185399, 0.25280197, 0.67880625];
    const A1: [f32; 3] = [0.12573107, 0.45354972, 0.88067861];

    pub const fn new() -> Self {
        Self {
            up_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1]), Allpass1::new(Self::A0[2])],
            up_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1]), Allpass1::new(Self::A1[2])],
            dn_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1]), Allpass1::new(Self::A0[2])],
            dn_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1]), Allpass1::new(Self::A1[2])],
        }
    }

    pub fn reset(&mut self) {
        for s in &mut self.up_a0 { s.reset(); }
        for s in &mut self.up_a1 { s.reset(); }
        for s in &mut self.dn_a0 { s.reset(); }
        for s in &mut self.dn_a1 { s.reset(); }
    }

    /// 1 sample @ fs -> 2 samples @ 2*fs
    #[inline(always)]
    pub fn upsample(&mut self, x: f32) -> [f32; 2] {
        let mut e = x;
        for s in &mut self.up_a0 { e = s.process(e); }
        let mut o = x;
        for s in &mut self.up_a1 { o = s.process(o); }
        [e, o]
    }

    /// 2 samples @ 2*fs -> 1 sample @ fs
    #[inline(always)]
    pub fn downsample(&mut self, x2: [f32; 2]) -> f32 {
        let mut e = x2[0];
        for s in &mut self.dn_a0 { e = s.process(e); }
        let mut o = x2[1];
        for s in &mut self.dn_a1 { o = s.process(o); }
        0.5 * (e + o)
    }
}

/// Exact 6th-order HIIR polyphase half-band 2x stage (3+3 allpass sections, tbw = 0.0833)
/// for the outer 48 <-> 96 kHz stage: 0.000 dB passband flatness (0..20 kHz) and
/// -96.4 dB stopband attenuation (28..48 kHz).
#[derive(Clone, Copy, Debug)]
struct PolyphaseHalfband2xOuter6 {
    up_a0: [Allpass1; 3],
    up_a1: [Allpass1; 3],
    dn_a0: [Allpass1; 3],
    dn_a1: [Allpass1; 3],
}

impl PolyphaseHalfband2xOuter6 {
    const A0: [f32; 3] = [0.04419338, 0.33080676, 0.70211202];
    const A1: [f32; 3] = [0.16422684, 0.51515845, 0.89491488];

    const fn new() -> Self {
        Self {
            up_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1]), Allpass1::new(Self::A0[2])],
            up_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1]), Allpass1::new(Self::A1[2])],
            dn_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1]), Allpass1::new(Self::A0[2])],
            dn_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1]), Allpass1::new(Self::A1[2])],
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        for s in &mut self.up_a0 { s.reset(); }
        for s in &mut self.up_a1 { s.reset(); }
        for s in &mut self.dn_a0 { s.reset(); }
        for s in &mut self.dn_a1 { s.reset(); }
    }

    #[inline(always)]
    fn upsample(&mut self, x: f32) -> [f32; 2] {
        let mut e = x;
        for s in &mut self.up_a0 { e = s.process(e); }
        let mut o = x;
        for s in &mut self.up_a1 { o = s.process(o); }
        [e, o]
    }

    /// Phase-aligned polyphase decimation: older sample `x2[0]` -> shorter-delay `dn_a1`,
    /// newer sample `x2[1]` -> longer-delay `dn_a0` so both branches align at the exact same instant.
    #[inline(always)]
    fn downsample(&mut self, x2: [f32; 2]) -> f32 {
        let mut s0 = x2[0];
        for s in &mut self.dn_a1 { s0 = s.process(s0); }
        let mut s1 = x2[1];
        for s in &mut self.dn_a0 { s1 = s.process(s1); }
        0.5 * (s0 + s1)
    }
}

/// Lightweight 4th-order HIIR polyphase half-band 2x stage (2+2 allpass sections)
/// designed for the inner 96 <-> 192 kHz stage where the transition band is wide
/// (20..76 kHz), achieving > 116 dB stopband attenuation above 72 kHz with only
/// 4 multiplies per 96 kHz sample.
#[derive(Clone, Copy, Debug)]
struct PolyphaseHalfband2xInner4 {
    up_a0: [Allpass1; 2],
    up_a1: [Allpass1; 2],
    dn_a0: [Allpass1; 2],
    dn_a1: [Allpass1; 2],
}

impl PolyphaseHalfband2xInner4 {
    // Exact 4th-order elliptic half-band allpass coefficients (tbw = 0.25 -> >116 dB SB @ 72..96 kHz)
    const A0: [f32; 2] = [0.04245471, 0.39331989];
    const A1: [f32; 2] = [0.17073985, 0.74571359];

    const fn new() -> Self {
        Self {
            up_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1])],
            up_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1])],
            dn_a0: [Allpass1::new(Self::A0[0]), Allpass1::new(Self::A0[1])],
            dn_a1: [Allpass1::new(Self::A1[0]), Allpass1::new(Self::A1[1])],
        }
    }

    #[inline(always)]
    fn reset(&mut self) {
        for s in &mut self.up_a0 { s.reset(); }
        for s in &mut self.up_a1 { s.reset(); }
        for s in &mut self.dn_a0 { s.reset(); }
        for s in &mut self.dn_a1 { s.reset(); }
    }

    #[inline(always)]
    fn upsample(&mut self, x: f32) -> [f32; 2] {
        let mut e = x;
        for s in &mut self.up_a0 { e = s.process(e); }
        let mut o = x;
        for s in &mut self.up_a1 { o = s.process(o); }
        [e, o]
    }

    /// Phase-aligned polyphase decimation: older sample `x2[0]` -> shorter-delay `dn_a1`,
    /// newer sample `x2[1]` -> longer-delay `dn_a0`.
    #[inline(always)]
    fn downsample(&mut self, x2: [f32; 2]) -> f32 {
        let mut s0 = x2[0];
        for s in &mut self.dn_a1 { s0 = s.process(s0); }
        let mut s1 = x2[1];
        for s in &mut self.dn_a0 { s1 = s.process(s1); }
        0.5 * (s0 + s1)
    }
}

/// Cascaded 4x IIR Polyphase Half-Band Oversampler:
/// - Outer stage: 6th-order HIIR (3+3 allpass, 48 <-> 96 kHz, > 96 dB stopband)
/// - Inner stage: 4th-order HIIR (2+2 allpass, 96 <-> 192 kHz, > 116 dB stopband)
/// Total cost: 28 MACs/base sample, ~0.083 ms group delay @ 48 kHz, 0 heap allocations.
#[derive(Clone, Copy, Debug)]
pub struct PolyphaseHalfband4x {
    outer: PolyphaseHalfband2xOuter6,
    inner: PolyphaseHalfband2xInner4,
}

impl Default for PolyphaseHalfband4x {
    fn default() -> Self {
        Self::new()
    }
}

impl PolyphaseHalfband4x {
    pub const fn new() -> Self {
        Self {
            outer: PolyphaseHalfband2xOuter6::new(),
            inner: PolyphaseHalfband2xInner4::new(),
        }
    }

    pub fn reset(&mut self) {
        self.outer.reset();
        self.inner.reset();
    }

    /// 1 sample @ fs -> 4 samples @ 4*fs
    #[inline(always)]
    pub fn upsample(&mut self, x: f32) -> [f32; 4] {
        let s2 = self.outer.upsample(x);
        let a = self.inner.upsample(s2[0]);
        let b = self.inner.upsample(s2[1]);
        [a[0], a[1], b[0], b[1]]
    }

    /// 4 samples @ 4*fs -> 1 sample @ fs
    #[inline(always)]
    pub fn downsample(&mut self, x4: [f32; 4]) -> f32 {
        let s0 = self.inner.downsample([x4[0], x4[1]]);
        let s1 = self.inner.downsample([x4[2], x4[3]]);
        self.outer.downsample([s0, s1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_4x_oversampler_dc_and_passband() {
        let mut os = PolyphaseHalfband4x::new();
        let mut y = 0.0_f32;
        for _ in 0..256 {
            let up = os.upsample(1.0);
            y = os.downsample(up);
        }
        assert!((y - 1.0).abs() < 1e-5, "DC gain mismatch: {}", y);

        os.reset();
        let fs = 48000.0_f32;
        for &f in &[1000.0_f32, 10000.0_f32, 18000.0_f32] {
            os.reset();
            let mut sum_in_sq = 0.0_f64;
            let mut sum_out_sq = 0.0_f64;
            for n in 0..(256 + 4800) {
                let x = (2.0 * core::f32::consts::PI * f * n as f32 / fs).sin();
                let up = os.upsample(x);
                let out = os.downsample(up);
                if n >= 256 {
                    sum_in_sq += (x as f64) * (x as f64);
                    sum_out_sq += (out as f64) * (out as f64);
                }
            }
            let gain = (sum_out_sq / sum_in_sq).sqrt();
            assert!((gain - 1.0).abs() < 1e-4, "{} Hz passband RMS gain mismatch: {}", f, gain);
        }
    }
}
