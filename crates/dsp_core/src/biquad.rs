//! Zero-allocation IIR biquads, 1-pole RC filters, narrow notches, and
//! 3rd-order passive Yeh-Abel-Smith (DAFx 2006) TMB Tone Stack.

use core::f32::consts::PI;

#[derive(Clone, Copy, Debug)]
pub struct Biquad {
    pub b0: f32,
    pub b1: f32,
    pub b2: f32,
    pub a1: f32,
    pub a2: f32,
    z1: f32,
    z2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self::identity()
    }
}

impl Biquad {
    pub const fn identity() -> Self {
        Self { b0: 1.0, b1: 0.0, b2: 0.0, a1: 0.0, a2: 0.0, z1: 0.0, z2: 0.0 }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    #[inline(always)]
    pub fn set_coeffs(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub fn onepole_hpf(fc: f32, fs: f32) -> Self {
        let mut b = Self::identity();
        b.set_onepole_hpf(fc, fs);
        b
    }

    pub fn set_onepole_hpf(&mut self, fc: f32, fs: f32) {
        let k = (PI * (fc / fs).clamp(1e-5, 0.49)).tan();
        let norm = 1.0 / (1.0 + k);
        self.set_coeffs(norm, -norm, 0.0, (k - 1.0) * norm, 0.0);
    }

    pub fn onepole_lpf(fc: f32, fs: f32) -> Self {
        let mut b = Self::identity();
        b.set_onepole_lpf(fc, fs);
        b
    }

    pub fn set_onepole_lpf(&mut self, fc: f32, fs: f32) {
        let k = (PI * (fc / fs).clamp(1e-5, 0.49)).tan();
        let norm = 1.0 / (1.0 + k);
        self.set_coeffs(k * norm, k * norm, 0.0, (k - 1.0) * norm, 0.0);
    }

    pub fn lpf(fc: f32, fs: f32, q: f32) -> Self {
        let mut b = Self::identity();
        b.set_lpf(fc, fs, q);
        b
    }

    pub fn set_lpf(&mut self, fc: f32, fs: f32, q: f32) {
        let w0 = 2.0 * PI * (fc / fs).clamp(1e-5, 0.49);
        let cw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.set_coeffs(
            (1.0 - cw) * 0.5 / a0,
            (1.0 - cw) / a0,
            (1.0 - cw) * 0.5 / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha) / a0,
        );
    }

    pub fn hpf(fc: f32, fs: f32, q: f32) -> Self {
        let mut b = Self::identity();
        b.set_hpf(fc, fs, q);
        b
    }

    pub fn set_hpf(&mut self, fc: f32, fs: f32, q: f32) {
        let w0 = 2.0 * PI * (fc / fs).clamp(1e-5, 0.49);
        let cw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.set_coeffs(
            (1.0 + cw) * 0.5 / a0,
            -(1.0 + cw) / a0,
            (1.0 + cw) * 0.5 / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha) / a0,
        );
    }

    pub fn peaking(fc: f32, fs: f32, q: f32, gain_db: f32) -> Self {
        let mut b = Self::identity();
        b.set_peaking(fc, fs, q, gain_db);
        b
    }

    pub fn set_peaking(&mut self, fc: f32, fs: f32, q: f32, gain_db: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (fc / fs).clamp(1e-5, 0.49);
        let cw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha / a;
        self.set_coeffs(
            (1.0 + alpha * a) / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha * a) / a0,
            (-2.0 * cw) / a0,
            (1.0 - alpha / a) / a0,
        );
    }

    pub fn highshelf(fc: f32, fs: f32, gain_db: f32, s: f32) -> Self {
        let mut b = Self::identity();
        b.set_highshelf(fc, fs, gain_db, s);
        b
    }

    pub fn set_highshelf(&mut self, fc: f32, fs: f32, gain_db: f32, s: f32) {
        let a = 10.0_f32.powf(gain_db / 40.0);
        let w0 = 2.0 * PI * (fc / fs).clamp(1e-5, 0.49);
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = (sw * 0.5) * ((a + 1.0 / a) * (1.0 / s - 1.0) + 2.0).max(1e-6).sqrt();
        let sq = 2.0 * a.sqrt() * alpha;
        let a0 = (a + 1.0) - (a - 1.0) * cw + sq;
        self.set_coeffs(
            (a * ((a + 1.0) + (a - 1.0) * cw + sq)) / a0,
            (-2.0 * a * ((a - 1.0) + (a + 1.0) * cw)) / a0,
            (a * ((a + 1.0) + (a - 1.0) * cw - sq)) / a0,
            (2.0 * ((a - 1.0) - (a + 1.0) * cw)) / a0,
            ((a + 1.0) - (a - 1.0) * cw - sq) / a0,
        );
    }

    pub fn notch(fc: f32, fs: f32, q: f32) -> Self {
        let mut b = Self::identity();
        b.set_notch(fc, fs, q);
        b
    }

    pub fn set_notch(&mut self, fc: f32, fs: f32, q: f32) {
        let w0 = 2.0 * PI * (fc / fs).clamp(1e-5, 0.49);
        let cw = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.set_coeffs(1.0 / a0, (-2.0 * cw) / a0, 1.0 / a0, (-2.0 * cw) / a0, (1.0 - alpha) / a0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ToneStackKind {
    Fender,
    Marshall,
    Modern,
}

/// Exact 3rd-order passive TMB Tone Stack (Yeh, Abel & Smith, DAFx 2006)
/// discretized via exact bilinear transform in f64 -> DF2T 3rd-order IIR in f32.
#[derive(Clone, Copy, Debug)]
pub struct YehToneStack {
    b: [f64; 4],
    a: [f64; 4], // a[0] = 1.0
    z: [f64; 3],
}

impl Default for YehToneStack {
    fn default() -> Self {
        let mut ts = Self { b: [1.0, 0.0, 0.0, 0.0], a: [1.0, 0.0, 0.0, 0.0], z: [0.0; 3] };
        ts.update(ToneStackKind::Modern, 96000.0, 0.629, 0.387, 0.539);
        ts
    }
}

impl YehToneStack {
    pub fn reset(&mut self) {
        self.z = [0.0; 3];
    }

    pub fn update(&mut self, kind: ToneStackKind, fs: f64, bass: f32, mid: f32, treble: f32) {
        let (r1, r2, r3, r4, c1, c2, c3): (f64, f64, f64, f64, f64, f64, f64) = match kind {
            ToneStackKind::Fender => (250e3, 250e3, 10e3, 100e3, 250e-12, 100e-9, 47e-9),
            ToneStackKind::Marshall => (250e3, 1.0e6, 25e3, 33e3, 470e-12, 22e-9, 22e-9),
            ToneStackKind::Modern => (250e3, 1.0e6, 25e3, 39e3, 500e-12, 22e-9, 22e-9),
        };
        let l = (bass as f64).clamp(0.001, 0.999).powf(1.6);
        let m = (mid as f64).clamp(0.001, 0.999);
        let t = (treble as f64).clamp(0.001, 0.999);

        let b1 = t * c1 * r1 + m * c3 * r3 + l * (c1 * r2 + c2 * r2) + (c1 * r3 + c2 * r3);
        let b2 = t * (c1 * c2 * r1 * r4 + c1 * c3 * r1 * r4)
            - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
            + m * (c1 * c3 * r1 * r3 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
            + l * (c1 * c2 * r1 * r2 + c1 * c2 * r2 * r4 + c1 * c3 * r2 * r4)
            + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
            + (c1 * c2 * r1 * r3 + c1 * c2 * r3 * r4 + c1 * c3 * r3 * r4);
        let b3 = l * m * (c1 * c2 * c3 * r1 * r2 * r3 + c1 * c2 * c3 * r2 * r3 * r4)
            - m * m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
            + m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
            + t * c1 * c2 * c3 * r1 * r3 * r4
            - t * m * c1 * c2 * c3 * r1 * r3 * r3
            + t * l * c1 * c2 * c3 * r1 * r2 * r4;

        let a0s = 1.0_f64;
        let a1s = c1 * r1 + c1 * r3 + c2 * r3 + c2 * r4 + c3 * r4 + m * c3 * r3 + l * (c1 * r2 + c2 * r2);
        let a2s = m * (c1 * c3 * r1 * r3 - c2 * c3 * r3 * r4 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
            + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
            - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
            + l * (c1 * c2 * r2 * r4 + c1 * c2 * r1 * r2 + c1 * c3 * r2 * r4 + c2 * c3 * r2 * r4)
            + (c1 * c2 * r1 * r4 + c1 * c3 * r1 * r4 + c1 * c2 * r3 * r4 + c1 * c2 * r1 * r3 + c1 * c3 * r3 * r4 + c2 * c3 * r3 * r4);
        let a3s = l * m * (c1 * c2 * c3 * r1 * r2 * r3 + c1 * c2 * c3 * r2 * r3 * r4)
            - m * m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
            + m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4 + c1 * c2 * c3 * r1 * r3 * r4)
            + l * c1 * c2 * c3 * r1 * r2 * r4
            + c1 * c2 * c3 * r1 * r3 * r4;

        // Exact bilinear substitution s = c * (1 - z^-1)/(1 + z^-1), c = 2*fs
        let c = 2.0 * fs;
        let c2p = c * c;
        let c3p = c2p * c;

        // Multiply numerator & denominator by (1 + z^-1)^3
        // (1 - z^-1)^3 = 1 - 3z^-1 + 3z^-2 - z^-3
        // (1 - z^-1)^2 (1 + z^-1) = 1 - z^-1 - z^-2 + z^-3
        // (1 - z^-1)(1 + z^-1)^2 = 1 + z^-1 - z^-2 - z^-3
        // (1 + z^-1)^3 = 1 + 3z^-1 + 3z^-2 + z^-3
        let nb0 = b3 * c3p + b2 * c2p + b1 * c;
        let nb1 = -3.0 * b3 * c3p - b2 * c2p + b1 * c;
        let nb2 = 3.0 * b3 * c3p - b2 * c2p - b1 * c;
        let nb3 = -b3 * c3p + b2 * c2p - b1 * c;

        let da0 = a3s * c3p + a2s * c2p + a1s * c + a0s;
        let da1 = -3.0 * a3s * c3p - a2s * c2p + a1s * c + 3.0 * a0s;
        let da2 = 3.0 * a3s * c3p - a2s * c2p - a1s * c + 3.0 * a0s;
        let da3 = -a3s * c3p + a2s * c2p - a1s * c + a0s;

        // Include 5.0x insertion-loss makeup (identical to Python _yeh_abel_smith_tmb_filter)
        let inv_a0 = 1.0 / da0;
        let makeup = 5.0 * inv_a0;
        self.b = [nb0 * makeup, nb1 * makeup, nb2 * makeup, nb3 * makeup];
        self.a = [1.0, da1 * inv_a0, da2 * inv_a0, da3 * inv_a0];
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let xd = x as f64;
        let y = self.b[0] * xd + self.z[0];
        self.z[0] = self.b[1] * xd - self.a[1] * y + self.z[1];
        self.z[1] = self.b[2] * xd - self.a[2] * y + self.z[2];
        self.z[2] = self.b[3] * xd - self.a[3] * y;
        y as f32
    }
}

/// Andy Simper (Cytomic, 2013) Topology-Preserving Transform (TPT) State-Variable Filter.
/// Unconditionally stable under fast per-sample gain/frequency modulation with zero zipper
/// noise and zero phase-comb artifacts (6 MACs/sample for bell/bandpass).
#[derive(Clone, Copy, Debug)]
pub struct CytomicSvf {
    a1: f32,
    a2: f32,
    a3: f32,
    m0: f32,
    m1: f32,
    m2: f32,
    ic1eq: f32,
    ic2eq: f32,
}

impl Default for CytomicSvf {
    fn default() -> Self {
        Self::new()
    }
}

impl CytomicSvf {
    pub const fn new() -> Self {
        Self {
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            m0: 1.0,
            m1: 0.0,
            m2: 0.0,
            ic1eq: 0.0,
            ic2eq: 0.0,
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.ic1eq = 0.0;
        self.ic2eq = 0.0;
    }

    /// Precompute warped frequency tangent `g = tan(pi * fc / fs)` for fast per-sample modulation.
    #[inline(always)]
    pub fn prewarp(fc: f32, fs: f32) -> f32 {
        (PI * (fc / fs).clamp(1e-5, 0.49)).tan()
    }

    /// Configure as a Peaking Bell EQ (`gain_db` at `fc`, unity at DC & Nyquist).
    #[inline(always)]
    pub fn set_bell(&mut self, fc: f32, fs: f32, q: f32, gain_db: f32) {
        let g = Self::prewarp(fc, fs);
        self.set_bell_from_g(g, q, gain_db);
    }

    /// Fast per-sample Bell update using a precomputed `g = CytomicSvf::prewarp(fc, fs)`.
    #[inline(always)]
    pub fn set_bell_from_g(&mut self, g: f32, q: f32, gain_db: f32) {
        let a = (gain_db * (core::f32::consts::LN_10 / 40.0)).exp();
        let k = 1.0 / (q.max(0.1) * a);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 1.0;
        self.m1 = k * (a * a - 1.0);
        self.m2 = 0.0;
    }

    /// Configure as a 2nd-order Lowpass filter.
    #[inline(always)]
    pub fn set_lowpass(&mut self, fc: f32, fs: f32, q: f32) {
        let g = Self::prewarp(fc, fs);
        let k = 1.0 / q.max(0.1);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 0.0;
        self.m1 = 0.0;
        self.m2 = 1.0;
    }

    /// Configure as a 2nd-order Highpass filter.
    #[inline(always)]
    pub fn set_highpass(&mut self, fc: f32, fs: f32, q: f32) {
        let g = Self::prewarp(fc, fs);
        let k = 1.0 / q.max(0.1);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 1.0;
        self.m1 = -k;
        self.m2 = -1.0;
    }

    /// Configure as a 2nd-order Bandpass filter with 0 dB (unity) peak gain at `fc`.
    #[inline(always)]
    pub fn set_bandpass(&mut self, fc: f32, fs: f32, q: f32) {
        let g = Self::prewarp(fc, fs);
        let k = 1.0 / q.max(0.1);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = 0.0;
        self.m1 = k;
        self.m2 = 0.0;
    }

    /// Configure as a 2nd-order High-Shelf filter (`gain_db` above `fc`, 0 dB at DC).
    #[inline(always)]
    pub fn set_highshelf(&mut self, fc: f32, fs: f32, q: f32, gain_db: f32) {
        let a = (gain_db * (core::f32::consts::LN_10 / 40.0)).exp();
        let g = Self::prewarp(fc, fs) * a.sqrt();
        let k = 1.0 / q.max(0.1);
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
        self.m0 = a * a;
        self.m1 = k * (1.0 - a) * a;
        self.m2 = 1.0 - a * a;
    }

    /// General TPT-SVF tick valid for any configured mode (bell, lowpass, highpass, bandpass, highshelf).
    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        self.m0 * x + self.m1 * v1 + self.m2 * v2
    }

    /// Specialized 6-MAC tick for Peaking Bell mode (`m0 = 1, m2 = 0`).
    #[inline(always)]
    pub fn process_bell(&mut self, x: f32) -> f32 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        x + self.m1 * v1
    }

    /// Specialized 6-MAC tick for Bandpass mode (`m0 = 0, m2 = 0`, 0 dB peak gain).
    #[inline(always)]
    pub fn process_bp(&mut self, x: f32) -> f32 {
        let v3 = x - self.ic2eq;
        let v1 = self.a1 * self.ic1eq + self.a2 * v3;
        let v2 = self.ic2eq + self.a2 * self.ic1eq + self.a3 * v3;
        self.ic1eq = 2.0 * v1 - self.ic1eq;
        self.ic2eq = 2.0 * v2 - self.ic2eq;
        self.m1 * v1
    }
}

/// 1-pole 10 Hz `f64` DC blocker: `y[n] = x[n] - x[n-1] + R * y[n-1]`,
/// `R = exp(-2*pi*10/fs)`. Zero heap allocations, denormal-safe.
#[derive(Clone, Copy, Debug)]
pub struct DcBlocker {
    r: f64,
    x1: f64,
    y1: f64,
}

impl Default for DcBlocker {
    fn default() -> Self {
        Self::new(48000.0)
    }
}

impl DcBlocker {
    pub fn new(fs: f32) -> Self {
        let fs_clamped = (fs as f64).max(1.0);
        let r = (-2.0 * core::f64::consts::PI * 10.0 / fs_clamped).exp();
        Self { r, x1: 0.0, y1: 0.0 }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        let xd = x as f64;
        let mut y = xd - self.x1 + self.r * self.y1;
        if y.abs() < 1e-30 {
            y = 0.0;
        }
        self.x1 = xd;
        self.y1 = y;
        y as f32
    }
}

/// Compute continuous-time Yeh-Abel-Smith (DAFx 2006) numerator (`[b1, b2, b3]`, with
/// common DC factor `s` factored out) and denominator (`[a1, a2, a3]`, with `a0 = 1.0`).
#[inline]
fn yeh_analog_coeffs(kind: ToneStackKind, bass: f64, mid: f64, treble: f64) -> ([f64; 3], [f64; 3]) {
    let (r1, r2, r3, r4, c1, c2, c3): (f64, f64, f64, f64, f64, f64, f64) = match kind {
        ToneStackKind::Fender => (250e3, 250e3, 10e3, 100e3, 250e-12, 100e-9, 47e-9),
        ToneStackKind::Marshall => (250e3, 1.0e6, 25e3, 33e3, 470e-12, 22e-9, 22e-9),
        ToneStackKind::Modern => (250e3, 1.0e6, 25e3, 39e3, 500e-12, 22e-9, 22e-9),
    };
    let l = bass.powf(1.6);
    let m = mid;
    let t = treble;

    let b1 = t * c1 * r1 + m * c3 * r3 + l * (c1 * r2 + c2 * r2) + (c1 * r3 + c2 * r3);
    let b2 = t * (c1 * c2 * r1 * r4 + c1 * c3 * r1 * r4)
        - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + m * (c1 * c3 * r1 * r3 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * (c1 * c2 * r1 * r2 + c1 * c2 * r2 * r4 + c1 * c3 * r2 * r4)
        + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
        + (c1 * c2 * r1 * r3 + c1 * c2 * r3 * r4 + c1 * c3 * r3 * r4);
    let b3 = l * m * (c1 * c2 * c3 * r1 * r2 * r3 + c1 * c2 * c3 * r2 * r3 * r4)
        - m * m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
        + m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
        + t * c1 * c2 * c3 * r1 * r3 * r4
        - t * m * c1 * c2 * c3 * r1 * r3 * r3
        + t * l * c1 * c2 * c3 * r1 * r2 * r4;

    let a1 = c1 * r1 + c1 * r3 + c2 * r3 + c2 * r4 + c3 * r4 + m * c3 * r3 + l * (c1 * r2 + c2 * r2);
    let a2 = m * (c1 * c3 * r1 * r3 - c2 * c3 * r3 * r4 + c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * m * (c1 * c3 * r2 * r3 + c2 * c3 * r2 * r3)
        - m * m * (c1 * c3 * r3 * r3 + c2 * c3 * r3 * r3)
        + l * (c1 * c2 * r2 * r4 + c1 * c2 * r1 * r2 + c1 * c3 * r2 * r4 + c2 * c3 * r2 * r4)
        + (c1 * c2 * r1 * r4 + c1 * c3 * r1 * r4 + c1 * c2 * r3 * r4 + c1 * c2 * r1 * r3 + c1 * c3 * r3 * r4 + c2 * c3 * r3 * r4);
    let a3 = l * m * (c1 * c2 * c3 * r1 * r2 * r3 + c1 * c2 * c3 * r2 * r3 * r4)
        - m * m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4)
        + m * (c1 * c2 * c3 * r1 * r3 * r3 + c1 * c2 * c3 * r3 * r3 * r4 + c1 * c2 * c3 * r1 * r3 * r4)
        + l * c1 * c2 * c3 * r1 * r2 * r4
        + c1 * c2 * c3 * r1 * r3 * r4;

    ([b1, b2, b3], [a1, a2, a3])
}

/// Differential Passive Yeh-Abel-Smith ToneStack:
/// `H_delta(s; B, M, T) = H_Yeh(s; B, M, T) / H_Yeh(s; B0, M0, T0)`
/// with exact DC-zero (`s`) cancellation, implemented as a cascade of:
/// - Section A (3rd-order `f64` DF2T): `(1 + a1_0*s + a2_0*s^2 + a3_0*s^3) / (1 + a1*s + a2*s^2 + a3*s^3)`
/// - Section B (2nd-order `f64` DF2T): `(b1 + b2*s + b3*s^2) / (b1_0 + b2_0*s + b3_0*s^2)`
///
/// Reduces identically to `1.0` (`0.00 dB`, `0.00 deg` phase) at `(B0, M0, T0)`.
/// Zero heap allocations, strictly BIBO stable, denormal-safe.
#[derive(Clone, Copy, Debug)]
pub struct DifferentialYehToneStack {
    ref_kind: ToneStackKind,
    ref_fs: f64,
    ref_b0: f32,
    ref_m0: f32,
    ref_t0: f32,
    ref_b: [f64; 3],
    ref_a: [f64; 3],
    ref_initialized: bool,

    cur_kind: ToneStackKind,
    cur_fs: f64,
    cur_b: f32,
    cur_m: f32,
    cur_t: f32,
    cur_initialized: bool,

    // Section A: 3rd-order DF2T
    a_b: [f64; 4],
    a_a: [f64; 4],
    z_a: [f64; 3],

    // Section B: 2nd-order DF2T
    b_b: [f64; 3],
    b_a: [f64; 3],
    z_b: [f64; 2],

    is_identity: bool,
}

impl Default for DifferentialYehToneStack {
    fn default() -> Self {
        Self::new()
    }
}

impl DifferentialYehToneStack {
    pub fn new() -> Self {
        let (ref_b, ref_a) = yeh_analog_coeffs(ToneStackKind::Modern, 0.5, 0.5, 0.5);
        Self {
            ref_kind: ToneStackKind::Modern,
            ref_fs: 48000.0,
            ref_b0: 0.5,
            ref_m0: 0.5,
            ref_t0: 0.5,
            ref_b,
            ref_a,
            ref_initialized: false,

            cur_kind: ToneStackKind::Modern,
            cur_fs: 48000.0,
            cur_b: 0.5,
            cur_m: 0.5,
            cur_t: 0.5,
            cur_initialized: false,

            a_b: [1.0, 0.0, 0.0, 0.0],
            a_a: [1.0, 0.0, 0.0, 0.0],
            z_a: [0.0; 3],

            b_b: [1.0, 0.0, 0.0],
            b_a: [1.0, 0.0, 0.0],
            z_b: [0.0; 2],

            is_identity: true,
        }
    }

    #[inline(always)]
    pub fn reset(&mut self) {
        self.z_a = [0.0; 3];
        self.z_b = [0.0; 2];
    }

    /// Set the reference capture knob point `(b0, m0, t0)` (clamped to `[0.05, 0.95]`).
    pub fn set_reference(&mut self, kind: ToneStackKind, fs: f64, b0: f32, m0: f32, t0: f32) {
        let fs_c = fs.max(1.0);
        let b0_c = b0.clamp(0.05, 0.95);
        let m0_c = m0.clamp(0.05, 0.95);
        let t0_c = t0.clamp(0.05, 0.95);

        if self.ref_initialized
            && self.ref_kind == kind
            && self.ref_fs == fs_c
            && self.ref_b0 == b0_c
            && self.ref_m0 == m0_c
            && self.ref_t0 == t0_c
        {
            return;
        }

        self.ref_kind = kind;
        self.ref_fs = fs_c;
        self.ref_b0 = b0_c;
        self.ref_m0 = m0_c;
        self.ref_t0 = t0_c;
        self.ref_initialized = true;

        let (rb, ra) = yeh_analog_coeffs(kind, b0_c as f64, m0_c as f64, t0_c as f64);
        self.ref_b = rb;
        self.ref_a = ra;

        if !self.cur_initialized {
            self.cur_kind = kind;
            self.cur_fs = fs_c;
            self.cur_b = b0_c;
            self.cur_m = m0_c;
            self.cur_t = t0_c;
            self.cur_initialized = true;
        }

        self.recompute_coeffs();
    }

    /// Update live target knobs `(bass, mid, treble)` (clamped to `[0.02, 0.98]`).
    /// Dirty-checked so unchanged knobs cost zero CPU.
    pub fn update(&mut self, kind: ToneStackKind, fs: f64, bass: f32, mid: f32, treble: f32) {
        let fs_c = fs.max(1.0);
        let b_c = bass.clamp(0.02, 0.98);
        let m_c = mid.clamp(0.02, 0.98);
        let t_c = treble.clamp(0.02, 0.98);

        if self.cur_initialized
            && self.cur_kind == kind
            && self.cur_fs == fs_c
            && self.cur_b == b_c
            && self.cur_m == m_c
            && self.cur_t == t_c
        {
            return;
        }

        self.cur_kind = kind;
        self.cur_fs = fs_c;
        self.cur_b = b_c;
        self.cur_m = m_c;
        self.cur_t = t_c;
        self.cur_initialized = true;

        if !self.ref_initialized {
            self.ref_kind = kind;
            self.ref_fs = fs_c;
            self.ref_b0 = 0.5;
            self.ref_m0 = 0.5;
            self.ref_t0 = 0.5;
            self.ref_initialized = true;
            let (rb, ra) = yeh_analog_coeffs(kind, 0.5, 0.5, 0.5);
            self.ref_b = rb;
            self.ref_a = ra;
        }

        self.recompute_coeffs();
    }

    fn recompute_coeffs(&mut self) {
        let (tgt_b, tgt_a) = yeh_analog_coeffs(
            self.cur_kind,
            self.cur_b as f64,
            self.cur_m as f64,
            self.cur_t as f64,
        );

        let c = 2.0 * self.cur_fs;
        let c2 = c * c;
        let c3 = c2 * c;

        // Section A (3rd-order): (1 + a1_0*s + a2_0*s^2 + a3_0*s^3) / (1 + a1*s + a2*s^2 + a3*s^3)
        let [ra1, ra2, ra3] = self.ref_a;
        let na0 = ra3 * c3 + ra2 * c2 + ra1 * c + 1.0;
        let na1 = -3.0 * ra3 * c3 - ra2 * c2 + ra1 * c + 3.0;
        let na2 = 3.0 * ra3 * c3 - ra2 * c2 - ra1 * c + 3.0;
        let na3 = -ra3 * c3 + ra2 * c2 - ra1 * c + 1.0;

        let [ta1, ta2, ta3] = tgt_a;
        let da0 = ta3 * c3 + ta2 * c2 + ta1 * c + 1.0;
        let da1 = -3.0 * ta3 * c3 - ta2 * c2 + ta1 * c + 3.0;
        let da2 = 3.0 * ta3 * c3 - ta2 * c2 - ta1 * c + 3.0;
        let da3 = -ta3 * c3 + ta2 * c2 - ta1 * c + 1.0;

        let inv_da0 = 1.0 / da0;
        self.a_b = [na0 * inv_da0, na1 * inv_da0, na2 * inv_da0, na3 * inv_da0];
        self.a_a = [1.0, da1 * inv_da0, da2 * inv_da0, da3 * inv_da0];

        // Section B (2nd-order): (b1 + b2*s + b3*s^2) / (b1_0 + b2_0*s + b3_0*s^2)
        let [tb1, tb2, tb3] = tgt_b;
        let nb0 = tb3 * c2 + tb2 * c + tb1;
        let nb1 = -2.0 * tb3 * c2 + 2.0 * tb1;
        let nb2 = tb3 * c2 - tb2 * c + tb1;

        let [rb1, rb2, rb3] = self.ref_b;
        let db0 = rb3 * c2 + rb2 * c + rb1;
        let db1 = -2.0 * rb3 * c2 + 2.0 * rb1;
        let db2 = rb3 * c2 - rb2 * c + rb1;

        let inv_db0 = 1.0 / db0;
        self.b_b = [nb0 * inv_db0, nb1 * inv_db0, nb2 * inv_db0];
        self.b_a = [1.0, db1 * inv_db0, db2 * inv_db0];

        self.is_identity = self.cur_kind == self.ref_kind
            && (self.cur_b - self.ref_b0).abs() <= 1e-7
            && (self.cur_m - self.ref_m0).abs() <= 1e-7
            && (self.cur_t - self.ref_t0).abs() <= 1e-7;
    }

    /// Process one `f64` sample directly through the two DF2T sections (without fast-path bypass).
    #[inline(always)]
    fn process_cascade_f64(&mut self, xd: f64) -> f64 {
        // Section A (3rd-order DF2T)
        let ya = self.a_b[0] * xd + self.z_a[0];
        let mut za0 = self.a_b[1] * xd - self.a_a[1] * ya + self.z_a[1];
        let mut za1 = self.a_b[2] * xd - self.a_a[2] * ya + self.z_a[2];
        let mut za2 = self.a_b[3] * xd - self.a_a[3] * ya;
        if za0.abs() < 1e-30 {
            za0 = 0.0;
        }
        if za1.abs() < 1e-30 {
            za1 = 0.0;
        }
        if za2.abs() < 1e-30 {
            za2 = 0.0;
        }
        self.z_a[0] = za0;
        self.z_a[1] = za1;
        self.z_a[2] = za2;

        // Section B (2nd-order DF2T)
        let yb = self.b_b[0] * ya + self.z_b[0];
        let mut zb0 = self.b_b[1] * ya - self.b_a[1] * yb + self.z_b[1];
        let mut zb1 = self.b_b[2] * ya - self.b_a[2] * yb;
        if zb0.abs() < 1e-30 {
            zb0 = 0.0;
        }
        if zb1.abs() < 1e-30 {
            zb1 = 0.0;
        }
        self.z_b[0] = zb0;
        self.z_b[1] = zb1;

        yb
    }

    #[inline(always)]
    pub fn process_f64(&mut self, x: f64) -> f64 {
        if self.is_identity {
            return x;
        }
        self.process_cascade_f64(x)
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32) -> f32 {
        if self.is_identity {
            return x;
        }
        self.process_cascade_f64(x as f64) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cytomic_svf_bell_and_bp() {
        let fs = 48000.0_f32;
        let fc = 1000.0_f32;
        let mut bell = CytomicSvf::new();
        bell.set_bell(fc, fs, 1.0, -3.0);
        let mut peak = 0.0_f32;
        for n in 0..1024 {
            let x = (2.0 * PI * fc * n as f32 / fs).sin();
            let y = bell.process_bell(x);
            if n > 256 {
                peak = peak.max(y.abs());
            }
        }
        let expected = 10.0_f32.powf(-3.0 / 20.0);
        assert!((peak - expected).abs() < 0.01, "Bell -3dB gain mismatch: {} vs {}", peak, expected);

        let mut bp = CytomicSvf::new();
        bp.set_bandpass(fc, fs, 1.5);
        let mut bp_peak = 0.0_f32;
        for n in 0..1024 {
            let x = (2.0 * PI * fc * n as f32 / fs).sin();
            let y = bp.process_bp(x);
            if n > 256 {
                bp_peak = bp_peak.max(y.abs());
            }
        }
        assert!((bp_peak - 1.0).abs() < 0.01, "BP 0dB peak mismatch: {}", bp_peak);
    }

    #[test]
    fn test_differential_yeh_exact_unity_identity() {
        let fs = 48000.0_f64;
        let cases = [
            (ToneStackKind::Fender, 0.39_f32, 0.50_f32, 0.62_f32),
            (ToneStackKind::Marshall, 0.67_f32, 0.82_f32, 0.50_f32),
            (ToneStackKind::Modern, 0.629_f32, 0.387_f32, 0.539_f32),
        ];

        for &(kind, b0, m0, t0) in &cases {
            let mut ts = DifferentialYehToneStack::new();
            ts.set_reference(kind, fs, b0, m0, t0);
            ts.update(kind, fs, b0, m0, t0);
            assert!(ts.is_identity, "Expected identity fast-path for {:?}", kind);

            // Verify both the full f64 DF2T cascade (without bypass) and public f32 API.
            let mut max_err_f64 = 0.0_f64;
            let mut max_err_f32 = 0.0_f32;
            let mut ts_f32 = ts;
            for n in 0..2048 {
                let t = n as f64 / fs;
                let x = 0.5 * (2.0 * core::f64::consts::PI * 110.0 * t).sin()
                    + 0.3 * (2.0 * core::f64::consts::PI * 750.0 * t).sin()
                    + 0.2 * (2.0 * core::f64::consts::PI * 3200.0 * t).sin();
                let y_cascade = ts.process_cascade_f64(x);
                max_err_f64 = max_err_f64.max((y_cascade - x).abs());

                let xf = x as f32;
                let yf = ts_f32.process(xf);
                max_err_f32 = max_err_f32.max((yf - xf).abs());
            }
            assert!(
                max_err_f64 < 1e-12,
                "{:?} cascade f64 unity error too high: {:e}",
                kind,
                max_err_f64
            );
            assert!(
                max_err_f32 < 1e-6,
                "{:?} public f32 unity error too high: {:e}",
                kind,
                max_err_f32
            );
        }
    }

    #[test]
    fn test_differential_yeh_bibo_stability_sweep() {
        let fs = 48000.0_f64;
        let kinds = [ToneStackKind::Fender, ToneStackKind::Marshall, ToneStackKind::Modern];
        let vals = [0.0_f32, 0.5_f32, 1.0_f32];

        for &kind in &kinds {
            let mut ts = DifferentialYehToneStack::new();
            ts.set_reference(kind, fs, 0.5, 0.5, 0.5);

            for &b in &vals {
                for &m in &vals {
                    for &t in &vals {
                        // Impulse response check: finite, bounded, decays cleanly.
                        ts.reset();
                        ts.update(kind, fs, b, m, t);
                        let mut max_imp = 0.0_f32;
                        let mut tail_max = 0.0_f32;
                        for n in 0..4096 {
                            let x = if n == 0 { 1.0_f32 } else { 0.0_f32 };
                            let y = ts.process(x);
                            assert!(
                                y.is_finite(),
                                "Non-finite impulse output for {:?} ({}, {}, {}) at n={}",
                                kind, b, m, t, n
                            );
                            let ay = y.abs();
                            max_imp = max_imp.max(ay);
                            if n >= 3584 {
                                tail_max = tail_max.max(ay);
                            }
                        }
                        assert!(
                            max_imp < 100.0,
                            "Unbounded impulse peak {} for {:?} ({}, {}, {})",
                            max_imp, kind, b, m, t
                        );
                        assert!(
                            tail_max < 1e-3,
                            "Impulse did not decay cleanly (tail={}) for {:?} ({}, {}, {})",
                            tail_max, kind, b, m, t
                        );

                        // Sine response check: finite and bounded.
                        ts.reset();
                        let mut max_sine = 0.0_f32;
                        for n in 0..4096 {
                            let x = (2.0 * PI * 440.0 * n as f32 / fs as f32).sin();
                            let y = ts.process(x);
                            assert!(
                                y.is_finite(),
                                "Non-finite sine output for {:?} ({}, {}, {}) at n={}",
                                kind, b, m, t, n
                            );
                            max_sine = max_sine.max(y.abs());
                        }
                        assert!(
                            max_sine < 100.0,
                            "Unbounded sine peak {} for {:?} ({}, {}, {})",
                            max_sine, kind, b, m, t
                        );
                    }
                }
            }
        }
    }

    fn measure_sine_gain_db(ts: &mut DifferentialYehToneStack, fs: f64, freq: f64) -> f64 {
        ts.reset();
        let mut sum_sq = 0.0_f64;
        let total = 4096;
        let settle = 1024;
        for n in 0..total {
            let x = (2.0 * core::f64::consts::PI * freq * n as f64 / fs).sin();
            let y = ts.process(x as f32) as f64;
            if n >= settle {
                sum_sq += y * y;
            }
        }
        let rms_out = (sum_sq / (total - settle) as f64).sqrt();
        let rms_in = core::f64::consts::FRAC_1_SQRT_2;
        20.0 * (rms_out / rms_in).log10()
    }

    #[test]
    fn test_differential_yeh_eq_response() {
        let fs = 48000.0_f64;
        for &kind in &[ToneStackKind::Fender, ToneStackKind::Marshall, ToneStackKind::Modern] {
            let mut ts = DifferentialYehToneStack::new();
            ts.set_reference(kind, fs, 0.5, 0.5, 0.5);

            // Mid boost (0.9 vs 0.5) at 600 Hz; Mid cut (0.1 vs 0.5) at 600 Hz
            ts.update(kind, fs, 0.5, 0.9, 0.5);
            let mid_boost_db = measure_sine_gain_db(&mut ts, fs, 600.0);
            ts.update(kind, fs, 0.5, 0.1, 0.5);
            let mid_cut_db = measure_sine_gain_db(&mut ts, fs, 600.0);
            assert!(
                mid_boost_db > 1.0,
                "{:?} mid=0.9 should boost 600 Hz (> +1 dB), got {:.2} dB",
                kind, mid_boost_db
            );
            assert!(
                mid_cut_db < -1.0,
                "{:?} mid=0.1 should cut 600 Hz (< -1 dB), got {:.2} dB",
                kind, mid_cut_db
            );

            // Treble boost (0.9 vs 0.5) at 3 kHz; Treble cut (0.1 vs 0.5) at 3 kHz
            ts.update(kind, fs, 0.5, 0.5, 0.9);
            let treble_boost_db = measure_sine_gain_db(&mut ts, fs, 3000.0);
            ts.update(kind, fs, 0.5, 0.5, 0.1);
            let treble_cut_db = measure_sine_gain_db(&mut ts, fs, 3000.0);
            assert!(
                treble_boost_db > 1.0,
                "{:?} treble=0.9 should boost 3 kHz (> +1 dB), got {:.2} dB",
                kind, treble_boost_db
            );
            assert!(
                treble_cut_db < -1.0,
                "{:?} treble=0.1 should cut 3 kHz (< -1 dB), got {:.2} dB",
                kind, treble_cut_db
            );

            // Bass boost (0.9 vs 0.5) at 100 Hz; Bass cut (0.1 vs 0.5) at 100 Hz
            // Note: Marshall/Modern 1M bass pot saturates above 0.5 at 100 Hz (+0.3 dB),
            // while still providing deep cut below 0.5.
            ts.update(kind, fs, 0.9, 0.5, 0.5);
            let bass_boost_db = measure_sine_gain_db(&mut ts, fs, 100.0);
            ts.update(kind, fs, 0.1, 0.5, 0.5);
            let bass_cut_db = measure_sine_gain_db(&mut ts, fs, 100.0);
            assert!(
                bass_boost_db > 0.2,
                "{:?} bass=0.9 should boost 100 Hz (> +0.2 dB), got {:.2} dB",
                kind, bass_boost_db
            );
            assert!(
                bass_cut_db < -1.0,
                "{:?} bass=0.1 should cut 100 Hz (< -1 dB), got {:.2} dB",
                kind, bass_cut_db
            );

            // Cross-check against exact ratio of YehToneStack(tgt) / YehToneStack(ref)
            let mut yeh_ref = YehToneStack::default();
            let mut yeh_tgt = YehToneStack::default();
            yeh_ref.update(kind, fs, 0.5, 0.5, 0.5);
            yeh_tgt.update(kind, fs, 0.5, 0.9, 0.5);
            let mut sum_ref = 0.0_f64;
            let mut sum_tgt = 0.0_f64;
            for n in 0..4096 {
                let x = (2.0 * core::f64::consts::PI * 600.0 * n as f64 / fs).sin() as f32;
                let yr = yeh_ref.process(x) as f64;
                let yt = yeh_tgt.process(x) as f64;
                if n >= 1024 {
                    sum_ref += yr * yr;
                    sum_tgt += yt * yt;
                }
            }
            let expected_mid_db = 10.0 * (sum_tgt / sum_ref).log10();
            assert!(
                (mid_boost_db - expected_mid_db).abs() < 0.05,
                "{:?} differential mid=0.9 mismatch vs Yeh ratio: {:.3} dB vs {:.3} dB",
                kind, mid_boost_db, expected_mid_db
            );
        }
    }

    #[test]
    fn test_dc_blocker_rejects_dc_and_passes_80hz() {
        let fs = 48000.0_f32;
        let mut dc = DcBlocker::new(fs);

        // Constant DC = 1.0 for 0.5 s (24000 samples): steady-state attenuation > 60 dB
        let mut last_y = 1.0_f32;
        for _ in 0..24000 {
            last_y = dc.process(1.0);
        }
        let dc_db = 20.0 * last_y.abs().max(1e-12).log10();
        assert!(
            dc_db < -60.0,
            "DcBlocker DC rejection insufficient: {:.2} dB (expected < -60 dB)",
            dc_db
        );

        // 80 Hz sine wave: passes within < 0.1 dB
        dc.reset();
        let mut sum_sq = 0.0_f64;
        let total = 24000;
        let settle = 12000;
        for n in 0..total {
            let x = (2.0 * PI * 80.0 * n as f32 / fs).sin();
            let y = dc.process(x) as f64;
            if n >= settle {
                sum_sq += y * y;
            }
        }
        let rms_out = (sum_sq / (total - settle) as f64).sqrt();
        let rms_in = core::f64::consts::FRAC_1_SQRT_2;
        let gain_db = 20.0 * (rms_out / rms_in).log10();
        assert!(
            gain_db.abs() < 0.1,
            "DcBlocker 80 Hz gain deviation too large: {:.4} dB (expected |dB| < 0.1)",
            gain_db
        );
    }
}
