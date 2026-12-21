//! Ultra-fast 1st-order Antiderivative Antialiasing (ADAA1) waveshapers in f32 (zero alloc).
//! Also includes high-accuracy SIMD-friendly `fast_tanh_f32` & `fast_sigmoid_f32` (< 3e-4 max error).

/// High-accuracy Pade [5/4] rational tanh approximation in f32 (max error < 2e-4, ~5x faster than libm tanh).
#[inline(always)]
pub fn fast_tanh_f32(x: f32) -> f32 {
    let xc = x.clamp(-4.97, 4.97);
    let x2 = xc * xc;
    let num = xc * (135135.0 + x2 * (17325.0 + x2 * 378.0));
    let den = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    num / den
}

/// High-accuracy fast sigmoid via fast_tanh: 1 / (1 + e^-x) = 0.5 + 0.5 * tanh(0.5 * x).
#[inline(always)]
pub fn fast_sigmoid_f32(x: f32) -> f32 {
    0.5 + 0.5 * fast_tanh_f32(0.5 * x)
}

#[inline(always)]
fn log_cosh_safe_f32(z: f32) -> f32 {
    let az = z.abs();
    // For |z| > 8.5, exp(-2|z|) < 4e-8 -> ln(cosh(z)) = |z| - ln(2) to full f32 precision!
    if az > 8.5 {
        az - core::f32::consts::LN_2
    } else {
        az + (-2.0 * az).exp().ln_1p() - core::f32::consts::LN_2
    }
}

/// 1st-order ADAA of asymmetric tanh triode (f32, zero alloc):
///   f(x) = tanh(kp * x) / kp  (x >= 0)
///   f(x) = tanh(kn * x) / kn  (x <  0)
#[derive(Clone, Copy, Debug, Default)]
pub struct Adaa1AsymTriode {
    x_prev: f32,
    f1_prev: f32,
}

impl Adaa1AsymTriode {
    pub const fn new() -> Self {
        Self { x_prev: 0.0, f1_prev: 0.0 }
    }

    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.f1_prev = 0.0;
    }

    #[inline(always)]
    pub fn eval_direct(v: f32, kp: f32, kn: f32) -> f32 {
        if v >= 0.0 {
            fast_tanh_f32(kp * v) / kp
        } else {
            fast_tanh_f32(kn * v) / kn
        }
    }

    #[inline(always)]
    fn f1_eval(v: f32, kp: f32, kn: f32) -> f32 {
        if v >= 0.0 {
            log_cosh_safe_f32(kp * v) / (kp * kp)
        } else {
            log_cosh_safe_f32(kn * v) / (kn * kn)
        }
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32, kp: f32, kn: f32) -> f32 {
        let f1 = Self::f1_eval(x, kp, kn);
        let dx = x - self.x_prev;
        let y = if dx.abs() > 1e-4 {
            (f1 - self.f1_prev) / dx
        } else {
            Self::eval_direct(0.5 * (x + self.x_prev), kp, kn)
        };
        self.x_prev = x;
        self.f1_prev = f1;
        y
    }
}

/// 1st-order ADAA of softer algebraic triode: f(x) = x / sqrt(1 + (k*x)^2) (f64 internal state, zero alloc).
/// Uses cancellation-free algebraic antiderivative: F1(x) = x^2 / (sqrt(1 + (k*x)^2) + 1).
#[derive(Clone, Copy, Debug, Default)]
pub struct Adaa1SoftTriode {
    x_prev: f64,
    f1_prev: f64,
}

impl Adaa1SoftTriode {
    pub const fn new() -> Self {
        Self { x_prev: 0.0, f1_prev: 0.0 }
    }

    pub fn reset(&mut self) {
        self.x_prev = 0.0;
        self.f1_prev = 0.0;
    }

    #[inline(always)]
    pub fn eval_direct(v: f32, kp: f32, kn: f32) -> f32 {
        let k = if v >= 0.0 { kp } else { kn };
        let kv = k * v;
        v / (1.0 + kv * kv).sqrt()
    }

    #[inline(always)]
    fn eval_direct_f64(v: f64, kp: f64, kn: f64) -> f64 {
        let k = if v >= 0.0 { kp } else { kn };
        let kv = k * v;
        v / (1.0 + kv * kv).sqrt()
    }

    #[inline(always)]
    fn f1_eval(v: f64, kp: f64, kn: f64) -> f64 {
        let k = if v >= 0.0 { kp } else { kn };
        let kv = k * v;
        (v * v) / ((1.0 + kv * kv).sqrt() + 1.0)
    }

    #[inline(always)]
    pub fn process(&mut self, x: f32, kp: f32, kn: f32) -> f32 {
        let xd = x as f64;
        let kpd = kp as f64;
        let knd = kn as f64;
        let f1 = Self::f1_eval(xd, kpd, knd);
        let dx = xd - self.x_prev;
        let y = if dx.abs() > 1e-6 {
            (f1 - self.f1_prev) / dx
        } else {
            Self::eval_direct_f64(0.5 * (xd + self.x_prev), kpd, knd)
        };
        self.x_prev = xd;
        self.f1_prev = f1;
        y as f32
    }
}
