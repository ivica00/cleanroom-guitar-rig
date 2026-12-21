//! LivingCab v3 — True 0-Sample-Latency 4-Tier Gardner/Garcia NUPC Convolver (8192 smp)
//! + Crackle-Free Klippel 95 Hz Cone-Excursion Speaker Physics v3 (Smooth Bl(x) Envelope / f64 ADAA Kms(x) + Thermal Re(T))
//! + True-Stereo Diffused Studio Iso-Booth Room v3 (2-Stage Schroeder Allpass + 6-Tap Stereo ER + Tight 4x4 Hadamard FDN).
//!
//! 100% zero heap allocations in the audio callback (`process_sample_stereo` / `process_block_128_stereo`).

use crate::adaa::Adaa1SoftTriode;
use crate::biquad::Biquad;
use realfft::num_complex::Complex32;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use std::sync::Arc;

pub const CAB_BLOCK_SIZE: usize = 128;
pub const CAB_NFFT: usize = CAB_BLOCK_SIZE * 2;
pub const CAB_SPEC_LEN: usize = CAB_NFFT / 2 + 1;
pub const MAX_IR_LEN: usize = 8192;
pub const CAB_IR_LEN: usize = MAX_IR_LEN;
pub const CAB_NUM_PARTS: usize = CAB_IR_LEN / CAB_BLOCK_SIZE;

// 4-Tier Gardner/Garcia NUPC geometry (8192 samples = 170.7 ms @ 48 kHz):
//   Tier 0: [0 .. 64)      -> 64-tap direct SIMD FIR (mirrored ring [f32; 128])
//   Tier 1: [64 .. 256)    -> 3 x 64   (128-pt realfft,  65 bins -> padded to 72)
//   Tier 2: [256 .. 1024)  -> 3 x 256  (512-pt realfft, 257 bins -> padded to 264)
//   Tier 3: [1024 .. 8192) -> 7 x 1024 (2048-pt realfft, 1025 bins -> padded to 1032)
const T0_LEN: usize = 64;

const T1_BLOCK: usize = 64;
const T1_NFFT: usize = 128;
const T1_SPEC: usize = T1_NFFT / 2 + 1; // 65
const T1_SPEC_PAD: usize = 72; // multiple of 8 for AVX2 / NEON
const T1_PARTS: usize = 3;

const T2_BLOCK: usize = 256;
const T2_NFFT: usize = 512;
const T2_SPEC: usize = T2_NFFT / 2 + 1; // 257
const T2_SPEC_PAD: usize = 264; // multiple of 8
const T2_PARTS: usize = 3;

const T3_BLOCK: usize = 1024;
const T3_NFFT: usize = 2048;
const T3_SPEC: usize = T3_NFFT / 2 + 1; // 1025
const T3_SPEC_PAD: usize = 1032; // multiple of 8
const T3_PARTS: usize = 7;

// Room & FDN constants
const ROOM_BUF_LEN: usize = 2048; // 42.67 ms @ 48 kHz (power of 2)
const ROOM_BUF_MASK: usize = ROOM_BUF_LEN - 1;
const AP_BUF_LEN: usize = 512; // > 10.6 ms @ 48 kHz (power of 2, covers up to 140 kHz)
const AP_BUF_MASK: usize = AP_BUF_LEN - 1;
const ER_TAPS: usize = 6;
const FDN_BUF_LEN: usize = 2048; // > 42 ms @ 48 kHz (power of 2)
const FDN_BUF_MASK: usize = FDN_BUF_LEN - 1;
const CF_BUF_LEN: usize = 32; // > 0.66 ms @ 48 kHz (power of 2)
const CF_BUF_MASK: usize = CF_BUF_LEN - 1;

/// Split-Complex (SoA) spectrum padded to a multiple of 8 floats for LLVM NEON/AVX2 FMA vectorization.
#[derive(Clone)]
struct SoaSpectrum<const N: usize> {
    re: [f32; N],
    im: [f32; N],
}

impl<const N: usize> SoaSpectrum<N> {
    fn zeroed() -> Self {
        Self {
            re: [0.0; N],
            im: [0.0; N],
        }
    }

    #[inline(always)]
    fn clear(&mut self) {
        self.re = [0.0; N];
        self.im = [0.0; N];
    }

    #[inline(always)]
    fn load_from_complex(&mut self, src: &[Complex32], spec_len: usize) {
        for i in 0..spec_len {
            self.re[i] = src[i].re;
            self.im[i] = src[i].im;
        }
        for i in spec_len..N {
            self.re[i] = 0.0;
            self.im[i] = 0.0;
        }
    }

    #[inline(always)]
    fn store_to_complex(&self, dst: &mut [Complex32], spec_len: usize) {
        for i in 0..spec_len {
            dst[i] = Complex32::new(self.re[i], self.im[i]);
        }
        // realfft requires DC & Nyquist imaginary parts to be strictly 0.0
        dst[0].im = 0.0;
        dst[spec_len - 1].im = 0.0;
    }
}

/// Pure linear SoA complex multiply-accumulate: `acc += a * b`.
/// Fixed multiple-of-8 length lets LLVM emit branchless AVX2/NEON FMA loops.
#[inline(always)]
fn mac_soa<const N: usize>(
    acc: &mut SoaSpectrum<N>,
    a: &SoaSpectrum<N>,
    b: &SoaSpectrum<N>,
) {
    let acc_re = &mut acc.re;
    let acc_im = &mut acc.im;
    let a_re = &a.re;
    let a_im = &a.im;
    let b_re = &b.re;
    let b_im = &b.im;
    for i in 0..N {
        acc_re[i] += a_re[i] * b_re[i] - a_im[i] * b_im[i];
        acc_im[i] += a_re[i] * b_im[i] + a_im[i] * b_re[i];
    }
}

/// True 0-Sample-Latency 4-Tier Gardner/Garcia Non-Uniform Partitioned Convolver (`MAX_IR_LEN = 8192`).
pub struct PartitionedConvolver {
    // Tier 0: Direct 64-tap FIR with mirrored ring buffer [f32; 128]
    fir_h: [f32; T0_LEN],
    fir_ring: [f32; T0_LEN * 2],
    fir_pos: usize,

    // Tier 1: 3 x 64 (128-pt realfft)
    t1_r2c: Arc<dyn RealToComplex<f32>>,
    t1_c2r: Arc<dyn ComplexToReal<f32>>,
    t1_ir: Vec<SoaSpectrum<T1_SPEC_PAD>>,
    t1_fdl: Vec<SoaSpectrum<T1_SPEC_PAD>>,
    t1_fdl_pos: usize,
    t1_in: [f32; T1_BLOCK],
    t1_out: [f32; T1_BLOCK],
    t1_overlap: [f32; T1_BLOCK],
    t1_td: Vec<f32>,
    t1_fd: Vec<Complex32>,
    t1_acc: SoaSpectrum<T1_SPEC_PAD>,
    t1_scratch_f: Vec<Complex32>,
    t1_scratch_i: Vec<Complex32>,
    t1_pos: usize,

    // Tier 2: 3 x 256 (512-pt realfft)
    t2_r2c: Arc<dyn RealToComplex<f32>>,
    t2_c2r: Arc<dyn ComplexToReal<f32>>,
    t2_ir: Vec<SoaSpectrum<T2_SPEC_PAD>>,
    t2_fdl: Vec<SoaSpectrum<T2_SPEC_PAD>>,
    t2_fdl_pos: usize,
    t2_in: [f32; T2_BLOCK],
    t2_out: [f32; T2_BLOCK],
    t2_overlap: [f32; T2_BLOCK],
    t2_td: Vec<f32>,
    t2_fd: Vec<Complex32>,
    t2_acc: SoaSpectrum<T2_SPEC_PAD>,
    t2_scratch_f: Vec<Complex32>,
    t2_scratch_i: Vec<Complex32>,
    t2_pos: usize,

    // Tier 3: 7 x 1024 (2048-pt realfft), time-distributed across the 16 Tier-1 sub-blocks
    t3_r2c: Arc<dyn RealToComplex<f32>>,
    t3_c2r: Arc<dyn ComplexToReal<f32>>,
    t3_ir: Vec<SoaSpectrum<T3_SPEC_PAD>>,
    t3_fdl: Vec<SoaSpectrum<T3_SPEC_PAD>>,
    t3_fdl_pos: usize,
    t3_in: Vec<f32>,
    t3_out: Vec<f32>,
    t3_overlap: Vec<f32>,
    t3_td: Vec<f32>,
    t3_fd: Vec<Complex32>,
    t3_acc: Box<SoaSpectrum<T3_SPEC_PAD>>,
    t3_scratch_f: Vec<Complex32>,
    t3_scratch_i: Vec<Complex32>,
    t3_pos: usize,
}

impl PartitionedConvolver {
    pub fn new(ir_samples: &[f32], ir_gain: f32) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();

        let t1_r2c = planner.plan_fft_forward(T1_NFFT);
        let t1_c2r = planner.plan_fft_inverse(T1_NFFT);
        let t1_scratch_f = t1_r2c.make_scratch_vec();
        let t1_scratch_i = t1_c2r.make_scratch_vec();

        let t2_r2c = planner.plan_fft_forward(T2_NFFT);
        let t2_c2r = planner.plan_fft_inverse(T2_NFFT);
        let t2_scratch_f = t2_r2c.make_scratch_vec();
        let t2_scratch_i = t2_c2r.make_scratch_vec();

        let t3_r2c = planner.plan_fft_forward(T3_NFFT);
        let t3_c2r = planner.plan_fft_inverse(T3_NFFT);
        let t3_scratch_f = t3_r2c.make_scratch_vec();
        let t3_scratch_i = t3_c2r.make_scratch_vec();

        let mut conv = Self {
            fir_h: [0.0; T0_LEN],
            fir_ring: [0.0; T0_LEN * 2],
            fir_pos: 0,

            t1_r2c,
            t1_c2r,
            t1_ir: vec![SoaSpectrum::zeroed(); T1_PARTS],
            t1_fdl: vec![SoaSpectrum::zeroed(); T1_PARTS],
            t1_fdl_pos: 0,
            t1_in: [0.0; T1_BLOCK],
            t1_out: [0.0; T1_BLOCK],
            t1_overlap: [0.0; T1_BLOCK],
            t1_td: vec![0.0; T1_NFFT],
            t1_fd: vec![Complex32::new(0.0, 0.0); T1_SPEC],
            t1_acc: SoaSpectrum::zeroed(),
            t1_scratch_f,
            t1_scratch_i,
            t1_pos: 0,

            t2_r2c,
            t2_c2r,
            t2_ir: vec![SoaSpectrum::zeroed(); T2_PARTS],
            t2_fdl: vec![SoaSpectrum::zeroed(); T2_PARTS],
            t2_fdl_pos: 0,
            t2_in: [0.0; T2_BLOCK],
            t2_out: [0.0; T2_BLOCK],
            t2_overlap: [0.0; T2_BLOCK],
            t2_td: vec![0.0; T2_NFFT],
            t2_fd: vec![Complex32::new(0.0, 0.0); T2_SPEC],
            t2_acc: SoaSpectrum::zeroed(),
            t2_scratch_f,
            t2_scratch_i,
            t2_pos: 0,

            t3_r2c,
            t3_c2r,
            t3_ir: vec![SoaSpectrum::zeroed(); T3_PARTS],
            t3_fdl: vec![SoaSpectrum::zeroed(); T3_PARTS],
            t3_fdl_pos: 0,
            t3_in: vec![0.0; T3_BLOCK],
            t3_out: vec![0.0; T3_BLOCK],
            t3_overlap: vec![0.0; T3_BLOCK],
            t3_td: vec![0.0; T3_NFFT],
            t3_fd: vec![Complex32::new(0.0, 0.0); T3_SPEC],
            t3_acc: Box::new(SoaSpectrum::zeroed()),
            t3_scratch_f,
            t3_scratch_i,
            t3_pos: 0,
        };
        conv.load_ir(ir_samples, ir_gain);
        conv
    }

    pub fn load_ir(&mut self, ir_samples: &[f32], ir_gain: f32) {
        // Tier 0: [0 .. 64)
        for i in 0..T0_LEN {
            self.fir_h[i] = if i < ir_samples.len() {
                ir_samples[i] * ir_gain
            } else {
                0.0
            };
        }

        // Tier 1: [64 .. 256) -> 3 x 64
        for p in 0..T1_PARTS {
            let base = 64 + p * T1_BLOCK;
            for s in &mut self.t1_td {
                *s = 0.0;
            }
            for i in 0..T1_BLOCK {
                let idx = base + i;
                if idx < ir_samples.len() {
                    self.t1_td[i] = ir_samples[idx] * ir_gain;
                }
            }
            let _ = self
                .t1_r2c
                .process_with_scratch(&mut self.t1_td, &mut self.t1_fd, &mut self.t1_scratch_f);
            self.t1_ir[p].load_from_complex(&self.t1_fd, T1_SPEC);
        }

        // Tier 2: [256 .. 1024) -> 3 x 256
        for p in 0..T2_PARTS {
            let base = 256 + p * T2_BLOCK;
            for s in &mut self.t2_td {
                *s = 0.0;
            }
            for i in 0..T2_BLOCK {
                let idx = base + i;
                if idx < ir_samples.len() {
                    self.t2_td[i] = ir_samples[idx] * ir_gain;
                }
            }
            let _ = self
                .t2_r2c
                .process_with_scratch(&mut self.t2_td, &mut self.t2_fd, &mut self.t2_scratch_f);
            self.t2_ir[p].load_from_complex(&self.t2_fd, T2_SPEC);
        }

        // Tier 3: [1024 .. 8192) -> 7 x 1024
        for p in 0..T3_PARTS {
            let base = 1024 + p * T3_BLOCK;
            for s in &mut self.t3_td {
                *s = 0.0;
            }
            for i in 0..T3_BLOCK {
                let idx = base + i;
                if idx < ir_samples.len() {
                    self.t3_td[i] = ir_samples[idx] * ir_gain;
                }
            }
            let _ = self
                .t3_r2c
                .process_with_scratch(&mut self.t3_td, &mut self.t3_fd, &mut self.t3_scratch_f);
            self.t3_ir[p].load_from_complex(&self.t3_fd, T3_SPEC);
        }

        self.reset();
    }

    pub fn reset(&mut self) {
        self.fir_ring = [0.0; T0_LEN * 2];
        self.fir_pos = 0;

        for slot in &mut self.t1_fdl {
            slot.clear();
        }
        self.t1_fdl_pos = 0;
        self.t1_in = [0.0; T1_BLOCK];
        self.t1_out = [0.0; T1_BLOCK];
        self.t1_overlap = [0.0; T1_BLOCK];
        self.t1_acc.clear();
        self.t1_pos = 0;

        for slot in &mut self.t2_fdl {
            slot.clear();
        }
        self.t2_fdl_pos = 0;
        self.t2_in = [0.0; T2_BLOCK];
        self.t2_out = [0.0; T2_BLOCK];
        self.t2_overlap = [0.0; T2_BLOCK];
        self.t2_acc.clear();
        self.t2_pos = 0;

        for slot in &mut self.t3_fdl {
            slot.clear();
        }
        self.t3_fdl_pos = 0;
        for s in &mut self.t3_in {
            *s = 0.0;
        }
        for s in &mut self.t3_out {
            *s = 0.0;
        }
        for s in &mut self.t3_overlap {
            *s = 0.0;
        }
        self.t3_acc.clear();
        self.t3_pos = 0;
    }

    #[inline(never)]
    fn process_tier1(&mut self) {
        self.t1_td[..T1_BLOCK].copy_from_slice(&self.t1_in);
        for s in &mut self.t1_td[T1_BLOCK..] {
            *s = 0.0;
        }
        let _ = self
            .t1_r2c
            .process_with_scratch(&mut self.t1_td, &mut self.t1_fd, &mut self.t1_scratch_f);
        self.t1_fdl[self.t1_fdl_pos].load_from_complex(&self.t1_fd, T1_SPEC);

        self.t1_acc.clear();
        for p in 0..T1_PARTS {
            let idx = (self.t1_fdl_pos + T1_PARTS - p) % T1_PARTS;
            mac_soa(&mut self.t1_acc, &self.t1_fdl[idx], &self.t1_ir[p]);
        }
        self.t1_acc.store_to_complex(&mut self.t1_fd, T1_SPEC);
        let _ = self
            .t1_c2r
            .process_with_scratch(&mut self.t1_fd, &mut self.t1_td, &mut self.t1_scratch_i);

        let inv = 1.0 / T1_NFFT as f32;
        for i in 0..T1_BLOCK {
            self.t1_out[i] = self.t1_td[i] * inv + self.t1_overlap[i];
            self.t1_overlap[i] = self.t1_td[T1_BLOCK + i] * inv;
        }
        self.t1_fdl_pos = (self.t1_fdl_pos + 1) % T1_PARTS;
    }

    #[inline(never)]
    fn process_tier2(&mut self) {
        self.t2_td[..T2_BLOCK].copy_from_slice(&self.t2_in);
        for s in &mut self.t2_td[T2_BLOCK..] {
            *s = 0.0;
        }
        let _ = self
            .t2_r2c
            .process_with_scratch(&mut self.t2_td, &mut self.t2_fd, &mut self.t2_scratch_f);
        self.t2_fdl[self.t2_fdl_pos].load_from_complex(&self.t2_fd, T2_SPEC);

        self.t2_acc.clear();
        for p in 0..T2_PARTS {
            let idx = (self.t2_fdl_pos + T2_PARTS - p) % T2_PARTS;
            mac_soa(&mut self.t2_acc, &self.t2_fdl[idx], &self.t2_ir[p]);
        }
        self.t2_acc.store_to_complex(&mut self.t2_fd, T2_SPEC);
        let _ = self
            .t2_c2r
            .process_with_scratch(&mut self.t2_fd, &mut self.t2_td, &mut self.t2_scratch_i);

        let inv = 1.0 / T2_NFFT as f32;
        for i in 0..T2_BLOCK {
            self.t2_out[i] = self.t2_td[i] * inv + self.t2_overlap[i];
            self.t2_overlap[i] = self.t2_td[T2_BLOCK + i] * inv;
        }
        self.t2_fdl_pos = (self.t2_fdl_pos + 1) % T2_PARTS;
    }

    /// Time-distributed Tier 3 execution across the 16 Tier-1 sub-blocks (`sub_idx in 0..16`):
    /// - `sub_idx == 0`: clear accumulator
    /// - `sub_idx in 1..=6`: pre-accumulate already-available older FDL partitions `p = 1..6`
    /// - `sub_idx == 15`: R2C FFT of new 1024-smp block + `p = 0` MAC + C2R IFFT + overlap-add
    /// Guarantees exact 0-sample causality while flattening callback jitter!
    #[inline(never)]
    fn step_tier3_subblock(&mut self, sub_idx: usize) {
        if sub_idx == 0 {
            self.t3_acc.clear();
        } else if sub_idx <= 6 {
            let p = sub_idx;
            let idx = (self.t3_fdl_pos + T3_PARTS - p) % T3_PARTS;
            mac_soa(&mut self.t3_acc, &self.t3_fdl[idx], &self.t3_ir[p]);
        } else if sub_idx == 15 {
            self.t3_td[..T3_BLOCK].copy_from_slice(&self.t3_in);
            for s in &mut self.t3_td[T3_BLOCK..] {
                *s = 0.0;
            }
            let _ = self
                .t3_r2c
                .process_with_scratch(&mut self.t3_td, &mut self.t3_fd, &mut self.t3_scratch_f);
            self.t3_fdl[self.t3_fdl_pos].load_from_complex(&self.t3_fd, T3_SPEC);

            mac_soa(&mut self.t3_acc, &self.t3_fdl[self.t3_fdl_pos], &self.t3_ir[0]);
            self.t3_acc.store_to_complex(&mut self.t3_fd, T3_SPEC);
            let _ = self
                .t3_c2r
                .process_with_scratch(&mut self.t3_fd, &mut self.t3_td, &mut self.t3_scratch_i);

            let inv = 1.0 / T3_NFFT as f32;
            for i in 0..T3_BLOCK {
                self.t3_out[i] = self.t3_td[i] * inv + self.t3_overlap[i];
                self.t3_overlap[i] = self.t3_td[T3_BLOCK + i] * inv;
            }
            self.t3_fdl_pos = (self.t3_fdl_pos + 1) % T3_PARTS;
        }
    }

    /// True 0-sample-latency sample-by-sample convolution (0 heap allocations).
    #[inline(always)]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        // Tier 0: Direct 64-tap FIR with mirrored ring buffer [f32; 128]
        self.fir_pos = (self.fir_pos + (T0_LEN - 1)) & (T0_LEN - 1);
        let p = self.fir_pos;
        self.fir_ring[p] = x;
        self.fir_ring[p + T0_LEN] = x;

        let ring_slice = &self.fir_ring[p..p + T0_LEN];
        let h = &self.fir_h;
        let mut acc0 = 0.0_f32;
        let mut acc1 = 0.0_f32;
        let mut acc2 = 0.0_f32;
        let mut acc3 = 0.0_f32;
        let mut i = 0;
        while i < T0_LEN {
            acc0 += ring_slice[i] * h[i];
            acc1 += ring_slice[i + 1] * h[i + 1];
            acc2 += ring_slice[i + 2] * h[i + 2];
            acc3 += ring_slice[i + 3] * h[i + 3];
            i += 4;
        }
        let y0 = (acc0 + acc1) + (acc2 + acc3);

        // Sum pre-computed FFT tiers (all causally aligned to current sample!)
        let p1 = self.t1_pos;
        let p2 = self.t2_pos;
        let p3 = self.t3_pos;
        let y = y0 + self.t1_out[p1] + self.t2_out[p2] + self.t3_out[p3];

        // Collect input sample into FFT tier buffers
        self.t1_in[p1] = x;
        self.t2_in[p2] = x;
        self.t3_in[p3] = x;

        self.t1_pos = p1 + 1;
        self.t2_pos = p2 + 1;
        self.t3_pos = p3 + 1;

        if self.t1_pos == T1_BLOCK {
            self.t1_pos = 0;
            self.process_tier1();

            let sub_idx = (self.t3_pos >> 6) - 1;
            self.step_tier3_subblock(sub_idx);
            if self.t3_pos == T3_BLOCK {
                self.t3_pos = 0;
            }

            if self.t2_pos == T2_BLOCK {
                self.t2_pos = 0;
                self.process_tier2();
            }
        }

        y
    }

    /// Process a full `CAB_BLOCK_SIZE` (128-sample) block with exact 0-sample latency and 0 allocs.
    pub fn process_block_128(
        &mut self,
        input: &[f32; CAB_BLOCK_SIZE],
        output: &mut [f32; CAB_BLOCK_SIZE],
    ) {
        for i in 0..CAB_BLOCK_SIZE {
            output[i] = self.process_sample(input[i]);
        }
    }

    /// Process an arbitrary-length block (1, 16, 32, 48, 64, 128, 256, ...) with 0-sample latency.
    pub fn process_block(&mut self, input: &[f32], output: &mut [f32]) {
        let n = input.len().min(output.len());
        for i in 0..n {
            output[i] = self.process_sample(input[i]);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CabPreset {
    ModernRhythm4x12,
    CleanOpen2x12,
}

pub struct LivingCab {
    fs: f32,
    pub impedance_depth: f32,
    pub speaker_drive: f32,
    pub room_mix: f32,
    pub crossfeed: f32,
    current_preset: CabPreset,
    ir_rhythm: Vec<f32>,
    ir_clean: Vec<f32>,

    // Reactive speaker-poweramp impedance filters
    imp_res: Biquad,
    imp_dip: Biquad,
    imp_ind: Biquad,

    // Klippel 95 Hz Cone-Excursion Speaker Physics v3 (Smooth Bl(x) env + f64 ADAA Kms(x) + Thermal Re(T))
    spk_excursion: Biquad,
    spk_excursion_env: f32,
    spk_env_atk: f32,
    spk_env_rel: f32,
    spk_lo_split: Biquad,
    spk_kms_adaa: Adaa1SoftTriode,
    spk_thermal_sq: f32,
    spk_thermal_alpha: f32,

    // True 0-Latency 4-Tier NUPC Convolver
    pub conv: PartitionedConvolver,

    // Post-cab clean HPF / LPF (4-6.5 kHz 100% transparent!)
    post_hpf: Biquad,
    post_lpf: Biquad,

    // Studio Iso-Booth Room v3: 250 Hz HPF + 3.8 kHz LPF + 2-Stage Stereo Allpass Diffuser + 6-Tap Stereo ER + Tight 4x4 Hadamard FDN
    room_hpf: Biquad,
    room_lpf: Biquad,
    ap_buf_l1: [f32; AP_BUF_LEN],
    ap_buf_l2: [f32; AP_BUF_LEN],
    ap_buf_r1: [f32; AP_BUF_LEN],
    ap_buf_r2: [f32; AP_BUF_LEN],
    ap_pos_l1: usize,
    ap_pos_l2: usize,
    ap_pos_r1: usize,
    ap_pos_r2: usize,
    ap_len_l: [usize; 2],
    ap_len_r: [usize; 2],
    room_buf_l: [f32; ROOM_BUF_LEN],
    room_buf_r: [f32; ROOM_BUF_LEN],
    room_pos: usize,
    er_delays_l: [usize; ER_TAPS],
    er_delays_r: [usize; ER_TAPS],
    er_gains_l: [f32; ER_TAPS],
    er_gains_r: [f32; ER_TAPS],

    // Tight Studio-Booth 4x4 Hadamard FDN (prime delays 389..739 smp @ 48 kHz, damped 3.2 kHz)
    fdn_buf: [[f32; FDN_BUF_LEN]; 4],
    fdn_pos: [usize; 4],
    fdn_len: [usize; 4],
    fdn_damp: [f32; 4],
    fdn_damp_alpha: f32,

    // Optional Bauer/Linkwitz ITD + Head-Shadow Crossfeed (default 0.0)
    cf_buf_l: [f32; CF_BUF_LEN],
    cf_buf_r: [f32; CF_BUF_LEN],
    cf_pos: usize,
    cf_itd_delay: usize,
    cf_lpf_l: Biquad,
    cf_lpf_r: Biquad,
}

impl LivingCab {
    // 6-tap independent stereo early reflections spanning 4.5 .. 19.5 ms (natural studio polarity, NO R=-L anti-phase)
    const ER_MS_L: [f32; ER_TAPS] = [4.62, 7.18, 9.85, 12.74, 15.91, 18.87];
    const ER_MS_R: [f32; ER_TAPS] = [5.31, 8.04, 10.92, 13.86, 16.73, 19.44];
    const ER_SIGNS_L: [f32; ER_TAPS] = [1.0, 1.0, -1.0, 1.0, -1.0, 1.0];
    const ER_SIGNS_R: [f32; ER_TAPS] = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0];

    pub fn from_le_bytes(fs: f32, ir_rhythm_bytes: &[u8], ir_clean_bytes: &[u8]) -> Self {
        let parse_ir = |b: &[u8]| -> Vec<f32> {
            let mut out = vec![0.0_f32; MAX_IR_LEN];
            let n_floats = (b.len() / 4).min(MAX_IR_LEN);
            for i in 0..n_floats {
                let k = i * 4;
                out[i] = f32::from_le_bytes([b[k], b[k + 1], b[k + 2], b[k + 3]]);
            }
            out
        };
        let ir_rhythm = parse_ir(ir_rhythm_bytes);
        let ir_clean = parse_ir(ir_clean_bytes);

        let ms_to_room = |ms: f32| -> usize {
            ((ms * fs / 1000.0).round() as usize).clamp(1, ROOM_BUF_LEN - 1)
        };

        let mut er_delays_l = [1_usize; ER_TAPS];
        let mut er_delays_r = [1_usize; ER_TAPS];
        let mut er_gains_l = [0.0_f32; ER_TAPS];
        let mut er_gains_r = [0.0_f32; ER_TAPS];
        let mut energy = 0.0_f32;
        for i in 0..ER_TAPS {
            er_delays_l[i] = ms_to_room(Self::ER_MS_L[i]);
            er_delays_r[i] = ms_to_room(Self::ER_MS_R[i]);
            let env = (-(i as f32) / 4.5).exp();
            er_gains_l[i] = Self::ER_SIGNS_L[i] * env;
            er_gains_r[i] = Self::ER_SIGNS_R[i] * env;
            energy += env * env;
        }
        let er_norm = 0.55 / energy.sqrt().max(1e-6);
        for i in 0..ER_TAPS {
            er_gains_l[i] *= er_norm;
            er_gains_r[i] *= er_norm;
        }

        // Mutually prime 2-stage Schroeder allpass delays per channel @ 48 kHz scaled by fs/48000
        let fs_scale = fs / 48000.0;
        let ap_len_l = [
            ((79.0 * fs_scale).round() as usize).clamp(1, AP_BUF_LEN - 1),
            ((149.0 * fs_scale).round() as usize).clamp(1, AP_BUF_LEN - 1),
        ];
        let ap_len_r = [
            ((97.0 * fs_scale).round() as usize).clamp(1, AP_BUF_LEN - 1),
            ((173.0 * fs_scale).round() as usize).clamp(1, AP_BUF_LEN - 1),
        ];

        // Tight Studio-Booth mutually prime FDN delays (389, 491, 613, 739 smp @ 48 kHz scaled)
        let fdn_len = [
            ((389.0 * fs_scale).round() as usize).clamp(32, FDN_BUF_LEN - 1),
            ((491.0 * fs_scale).round() as usize).clamp(32, FDN_BUF_LEN - 1),
            ((613.0 * fs_scale).round() as usize).clamp(32, FDN_BUF_LEN - 1),
            ((739.0 * fs_scale).round() as usize).clamp(32, FDN_BUF_LEN - 1),
        ];

        // 1-pole HF damping at 3.2 kHz inside FDN feedback loops
        let fdn_damp_alpha = (1.0 - (-2.0 * core::f32::consts::PI * 3200.0 / fs).exp()).clamp(0.05, 0.99);
        let spk_env_atk = (1.0 - (-1.0 / (0.002 * fs)).exp()).clamp(1e-4, 0.5);
        let spk_env_rel = (1.0 - (-1.0 / (0.018 * fs)).exp()).clamp(1e-5, 0.2);
        let spk_thermal_alpha = (1.0 - (-1.0 / (1.2 * fs)).exp()).clamp(1e-6, 0.1);
        let cf_itd_delay = ((0.00025 * fs).round() as usize).clamp(1, CF_BUF_LEN - 1);

        let conv = PartitionedConvolver::new(&ir_rhythm, 1.18);

        let mut cab = Self {
            fs,
            impedance_depth: 0.15,
            speaker_drive: 0.20,
            room_mix: 0.12,
            crossfeed: 0.0,
            current_preset: CabPreset::ModernRhythm4x12,
            ir_rhythm,
            ir_clean,
            imp_res: Biquad::identity(),
            imp_dip: Biquad::identity(),
            imp_ind: Biquad::identity(),
            spk_excursion: Biquad::lpf(95.0, fs, 1.1),
            spk_excursion_env: 0.0,
            spk_env_atk,
            spk_env_rel,
            spk_lo_split: Biquad::lpf(400.0, fs, 0.707),
            spk_kms_adaa: Adaa1SoftTriode::new(),
            spk_thermal_sq: 0.0,
            spk_thermal_alpha,
            conv,
            post_hpf: Biquad::hpf(48.0, fs, 0.707),
            post_lpf: Biquad::identity(),
            room_hpf: Biquad::hpf(250.0, fs, 0.707),
            room_lpf: Biquad::onepole_lpf(3800.0, fs),
            ap_buf_l1: [0.0; AP_BUF_LEN],
            ap_buf_l2: [0.0; AP_BUF_LEN],
            ap_buf_r1: [0.0; AP_BUF_LEN],
            ap_buf_r2: [0.0; AP_BUF_LEN],
            ap_pos_l1: 0,
            ap_pos_l2: 0,
            ap_pos_r1: 0,
            ap_pos_r2: 0,
            ap_len_l,
            ap_len_r,
            room_buf_l: [0.0; ROOM_BUF_LEN],
            room_buf_r: [0.0; ROOM_BUF_LEN],
            room_pos: 0,
            er_delays_l,
            er_delays_r,
            er_gains_l,
            er_gains_r,
            fdn_buf: [[0.0; FDN_BUF_LEN]; 4],
            fdn_pos: [0; 4],
            fdn_len,
            fdn_damp: [0.0; 4],
            fdn_damp_alpha,
            cf_buf_l: [0.0; CF_BUF_LEN],
            cf_buf_r: [0.0; CF_BUF_LEN],
            cf_pos: 0,
            cf_itd_delay,
            cf_lpf_l: Biquad::onepole_lpf(900.0, fs),
            cf_lpf_r: Biquad::onepole_lpf(900.0, fs),
        };
        cab.update_impedance(0.15);
        cab
    }

    pub fn set_preset(&mut self, preset: CabPreset) {
        if preset == self.current_preset {
            return;
        }
        self.current_preset = preset;
        match preset {
            CabPreset::ModernRhythm4x12 => self.conv.load_ir(&self.ir_rhythm, 1.18),
            CabPreset::CleanOpen2x12 => self.conv.load_ir(&self.ir_clean, 1.0),
        }
    }

    pub fn update_impedance(&mut self, depth: f32) {
        let d = depth.clamp(0.0, 1.0);
        self.impedance_depth = d;
        self.imp_res.set_peaking(95.0, self.fs, 1.4, 2.4 * d);
        self.imp_dip.set_peaking(260.0, self.fs, 1.0, -1.0 * d);
        self.imp_ind.set_highshelf(1800.0, self.fs, 1.8 * d, 0.65);
    }

    pub fn reset(&mut self) {
        self.imp_res.reset();
        self.imp_dip.reset();
        self.imp_ind.reset();
        self.spk_excursion.reset();
        self.spk_excursion_env = 0.0;
        self.spk_lo_split.reset();
        self.spk_kms_adaa.reset();
        self.spk_thermal_sq = 0.0;
        self.conv.reset();
        self.post_hpf.reset();
        self.post_lpf.reset();
        self.room_hpf.reset();
        self.room_lpf.reset();
        self.ap_buf_l1 = [0.0; AP_BUF_LEN];
        self.ap_buf_l2 = [0.0; AP_BUF_LEN];
        self.ap_buf_r1 = [0.0; AP_BUF_LEN];
        self.ap_buf_r2 = [0.0; AP_BUF_LEN];
        self.ap_pos_l1 = 0;
        self.ap_pos_l2 = 0;
        self.ap_pos_r1 = 0;
        self.ap_pos_r2 = 0;
        self.room_buf_l = [0.0; ROOM_BUF_LEN];
        self.room_buf_r = [0.0; ROOM_BUF_LEN];
        self.room_pos = 0;
        self.fdn_buf = [[0.0; FDN_BUF_LEN]; 4];
        self.fdn_pos = [0; 4];
        self.fdn_damp = [0.0; 4];
        self.cf_buf_l = [0.0; CF_BUF_LEN];
        self.cf_buf_r = [0.0; CF_BUF_LEN];
        self.cf_pos = 0;
        self.cf_lpf_l.reset();
        self.cf_lpf_r.reset();
    }

    #[inline(always)]
    fn step_allpass(buf: &mut [f32; AP_BUF_LEN], pos: &mut usize, delay: usize, g: f32, x: f32) -> f32 {
        let p = *pos;
        let r_idx = (p + AP_BUF_LEN - delay) & AP_BUF_MASK;
        let delayed = buf[r_idx];
        let w = x + g * delayed;
        buf[p] = w;
        *pos = (p + 1) & AP_BUF_MASK;
        delayed - g * w
    }

    /// Klippel 95 Hz Cone-Excursion Speaker Physics v3 (Smooth Bl(x) Envelope / f64 ADAA Kms(x) + Thermal Re(T)):
    /// Tightens and saturates 70-400 Hz mechanical excursion while leaving 4-6.5 kHz 100% crisp, linear & crackle-free!
    #[inline(always)]
    fn pre_ir_dynamics(&mut self, x: f32) -> f32 {
        let mut y = if self.impedance_depth > 1e-4 {
            self.imp_ind.process(self.imp_dip.process(self.imp_res.process(x)))
        } else {
            x
        };
        let sd = self.speaker_drive.clamp(0.0, 1.0);
        if sd > 1e-4 {
            // 1. 95 Hz 2nd-order cone-excursion state estimator x_est + smooth ~12 ms envelope (atk=2ms, rel=18ms)
            let x_est = self.spk_excursion.process(y).clamp(-2.5, 2.5);
            let x_abs = x_est.abs();
            let env_c = if x_abs > self.spk_excursion_env {
                self.spk_env_atk
            } else {
                self.spk_env_rel
            };
            self.spk_excursion_env += env_c * (x_abs - self.spk_excursion_env);

            // 2. Low-band (< 400 Hz) cancellation-free f64 ADAA1 asymmetric suspension stiffening Kms(x)
            // Complementary split y_hi = y - y_lo keeps 4-6.5 kHz 100% linear & phase-pure!
            let y_lo = self.spk_lo_split.process(y);
            let y_hi = y - y_lo;
            let kp = 0.55 * sd;
            let kn = 0.48 * sd;
            let y_lo_sat = self.spk_kms_adaa.process(y_lo, kp, kn);
            y = y_lo_sat + y_hi;

            // 3. Smooth magnetic-gap motor compression Bl(x_env) (eliminates audio-rate 95 Hz ring-mod crackle!)
            let g_bl = (1.0 / (1.0 + 0.25 * sd * self.spk_excursion_env * self.spk_excursion_env))
                .clamp(0.72, 1.0);
            y *= g_bl;

            // 4. Clean slow voice-coil thermal compression Re(T) (tau ~ 1.2 s)
            self.spk_thermal_sq += self.spk_thermal_alpha * (y * y - self.spk_thermal_sq);
            let thermal_rms = self.spk_thermal_sq.max(0.0).sqrt();
            let g_th = (1.0 / (1.0 + 0.35 * sd * thermal_rms)).clamp(0.81, 1.0);
            y *= g_th;
        }
        y
    }

    /// Studio Iso-Booth Room v3: 250 Hz HPF + 3.8 kHz wall-absorption LPF
    /// + 2-Stage Independent Stereo Schroeder Allpass Diffusers + 6-Tap Natural-Polarity Stereo Early Reflections
    /// + Tight 4x4 Hadamard FDN (fb=0.42, RT60 ~105 ms, 3.2 kHz damping) + optional ITD crossfeed.
    #[inline(always)]
    fn post_ir_room(&mut self, conv_out: f32) -> (f32, f32) {
        let dry = self.post_lpf.process(self.post_hpf.process(conv_out));
        let rm = self.room_mix.clamp(0.0, 1.0);
        let cf = self.crossfeed.clamp(0.0, 0.35);
        if rm <= 1e-4 && cf <= 1e-4 {
            return (dry, dry);
        }

        let mut out_l = dry;
        let mut out_r = dry;

        if rm > 1e-4 {
            // 1. 250 Hz HPF + 3.8 kHz wall-absorption LPF keeps low-end tight and reflections warm
            let r_src = self.room_lpf.process(self.room_hpf.process(dry));

            // 2. Two independent 2-stage Schroeder allpass diffusers (g = 0.50)
            const AP_G: f32 = 0.50;
            let dl1 = Self::step_allpass(&mut self.ap_buf_l1, &mut self.ap_pos_l1, self.ap_len_l[0], AP_G, r_src);
            let diff_l = Self::step_allpass(&mut self.ap_buf_l2, &mut self.ap_pos_l2, self.ap_len_l[1], AP_G, dl1);
            let dr1 = Self::step_allpass(&mut self.ap_buf_r1, &mut self.ap_pos_r1, self.ap_len_r[0], AP_G, r_src);
            let diff_r = Self::step_allpass(&mut self.ap_buf_r2, &mut self.ap_pos_r2, self.ap_len_r[1], AP_G, dr1);

            // 3. 6-tap independent stereo early reflections (4.5..19.5 ms, natural studio polarity)
            let pos = self.room_pos;
            self.room_buf_l[pos] = diff_l;
            self.room_buf_r[pos] = diff_r;
            let mut er_l = 0.0_f32;
            let mut er_r = 0.0_f32;
            for i in 0..ER_TAPS {
                let idx_l = (pos + ROOM_BUF_LEN - self.er_delays_l[i]) & ROOM_BUF_MASK;
                let idx_r = (pos + ROOM_BUF_LEN - self.er_delays_r[i]) & ROOM_BUF_MASK;
                er_l += self.er_gains_l[i] * self.room_buf_l[idx_l];
                er_r += self.er_gains_r[i] * self.room_buf_r[idx_r];
            }
            self.room_pos = (pos + 1) & ROOM_BUF_MASK;

            // 4. Tight Studio-Booth 4x4 Hadamard FDN (prime delays 389..739 smp @ 48 kHz, fb=0.42, 3.2 kHz damping)
            let mut d = [0.0_f32; 4];
            let alpha = self.fdn_damp_alpha;
            for c in 0..4 {
                let r_idx = (self.fdn_pos[c] + FDN_BUF_LEN - self.fdn_len[c]) & FDN_BUF_MASK;
                let raw = self.fdn_buf[c][r_idx];
                self.fdn_damp[c] += alpha * (raw - self.fdn_damp[c]);
                d[c] = self.fdn_damp[c];
            }

            // Orthonormal 4x4 Hadamard feedback matrix (0.5 * H4), fb = 0.42 (RT60 ~ 105 ms)
            let s01 = d[0] + d[1];
            let d01 = d[0] - d[1];
            let s23 = d[2] + d[3];
            let d23 = d[2] - d[3];
            let fb = 0.42_f32;
            let f0 = fb * 0.5 * (s01 + s23);
            let f1 = fb * 0.5 * (d01 + d23);
            let f2 = fb * 0.5 * (s01 - s23);
            let f3 = fb * 0.5 * (d01 - d23);

            // Feed diffused stereo early reflections into FDN
            let in_l = 0.35 * er_l;
            let in_r = 0.35 * er_r;
            let wp0 = self.fdn_pos[0];
            let wp1 = self.fdn_pos[1];
            let wp2 = self.fdn_pos[2];
            let wp3 = self.fdn_pos[3];
            self.fdn_buf[0][wp0] = f0 + in_l;
            self.fdn_buf[1][wp1] = f1 + in_r;
            self.fdn_buf[2][wp2] = f2 - in_l;
            self.fdn_buf[3][wp3] = f3 - in_r;
            self.fdn_pos[0] = (wp0 + 1) & FDN_BUF_MASK;
            self.fdn_pos[1] = (wp1 + 1) & FDN_BUF_MASK;
            self.fdn_pos[2] = (wp2 + 1) & FDN_BUF_MASK;
            self.fdn_pos[3] = (wp3 + 1) & FDN_BUF_MASK;

            // Genuinely decorrelated orthogonal stereo FDN tapouts (NOT anti-phase R = -L!)
            let fdn_l = 0.25 * (d[0] + d[1] + d[2] - d[3]);
            let fdn_r = 0.25 * (d[0] - d[1] - d[2] - d[3]);

            // Clean, static, artifact-free room blend (no chug-ducking pumping)
            let wet_l = er_l + fdn_l;
            let wet_r = er_r + fdn_r;
            out_l = dry + rm * wet_l;
            out_r = dry + rm * wet_r;
        }

        // 4. Optional Bauer/Linkwitz ITD (0.25 ms) + 900 Hz head-shadow crossfeed
        if cf > 1e-4 {
            let cp = self.cf_pos;
            self.cf_buf_l[cp] = out_l;
            self.cf_buf_r[cp] = out_r;
            let r_idx = (cp + CF_BUF_LEN - self.cf_itd_delay) & CF_BUF_MASK;
            let bl_r = self.cf_lpf_r.process(self.cf_buf_r[r_idx]);
            let bl_l = self.cf_lpf_l.process(self.cf_buf_l[r_idx]);
            self.cf_pos = (cp + 1) & CF_BUF_MASK;

            out_l = (1.0 - cf) * out_l + cf * bl_r;
            out_r = (1.0 - cf) * out_r + cf * bl_l;
        }

        (out_l, out_r)
    }

    /// Process a 128-sample mono buffer -> stereo `(out_l, out_r)` with 0 added latency & 0 alloc.
    pub fn process_block_128_stereo(
        &mut self,
        input: &[f32; CAB_BLOCK_SIZE],
        out_l: &mut [f32; CAB_BLOCK_SIZE],
        out_r: &mut [f32; CAB_BLOCK_SIZE],
    ) {
        let mut pre = [0.0_f32; CAB_BLOCK_SIZE];
        for i in 0..CAB_BLOCK_SIZE {
            pre[i] = self.pre_ir_dynamics(input[i]);
        }
        let mut conv_out = [0.0_f32; CAB_BLOCK_SIZE];
        self.conv.process_block_128(&pre, &mut conv_out);
        for i in 0..CAB_BLOCK_SIZE {
            let (l, r) = self.post_ir_room(conv_out[i]);
            out_l[i] = l;
            out_r[i] = r;
        }
    }

    /// True 0-sample-latency sample-by-sample stereo processing (0 allocations).
    #[inline(always)]
    pub fn process_sample_stereo(&mut self, x: f32) -> (f32, f32) {
        let pre = self.pre_ir_dynamics(x);
        let conv_out = self.conv.process_sample(pre);
        self.post_ir_room(conv_out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_no_alloc::*;
    use std::time::Instant;

    fn lcg_next(state: &mut u32) -> f32 {
        *state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let u = ((*state >> 8) as f32) / ((1u32 << 24) as f32);
        2.0 * u - 1.0
    }

    #[test]
    fn test_nupc_8192_accuracy_vs_direct_convolution() {
        let mut rng = 0x1234_5678_u32;
        let mut ir = vec![0.0_f32; MAX_IR_LEN];
        for i in 0..MAX_IR_LEN {
            let decay = (-(i as f32) / 1800.0).exp();
            ir[i] = lcg_next(&mut rng) * decay * 0.25;
        }
        // Plant prominent taps in every tier to stress all 4 tier boundaries
        ir[0] = 1.0;
        ir[63] = -0.6;
        ir[64] = 0.7;
        ir[255] = -0.5;
        ir[256] = 0.65;
        ir[1023] = -0.45;
        ir[1024] = 0.55;
        ir[4096] = -0.35;
        ir[8191] = 0.30;

        let n_sig = 10240; // > MAX_IR_LEN + 2048 to exercise full Tier-3 FDL wrap-around
        let mut sig = vec![0.0_f32; n_sig];
        sig[0] = 1.0;
        for i in 1..n_sig {
            sig[i] = lcg_next(&mut rng) * 0.5;
        }

        // Ground-truth direct convolution in f64
        let mut direct = vec![0.0_f32; n_sig];
        for n in 0..n_sig {
            let m_max = (n + 1).min(MAX_IR_LEN);
            let mut acc = 0.0_f64;
            for m in 0..m_max {
                acc += (ir[m] as f64) * (sig[n - m] as f64);
            }
            direct[n] = acc as f32;
        }

        // 1. Test sample-by-sample streaming
        let mut conv_s = PartitionedConvolver::new(&ir, 1.0);
        let mut max_err_s = 0.0_f32;
        for n in 0..n_sig {
            let y = conv_s.process_sample(sig[n]);
            let err = (y - direct[n]).abs();
            if err > max_err_s {
                max_err_s = err;
            }
        }

        // 2. Test 128-sample block processing
        let mut conv_b = PartitionedConvolver::new(&ir, 1.0);
        let mut max_err_b = 0.0_f32;
        let mut inp = [0.0_f32; CAB_BLOCK_SIZE];
        let mut out = [0.0_f32; CAB_BLOCK_SIZE];
        for blk in 0..(n_sig / CAB_BLOCK_SIZE) {
            let off = blk * CAB_BLOCK_SIZE;
            inp.copy_from_slice(&sig[off..off + CAB_BLOCK_SIZE]);
            conv_b.process_block_128(&inp, &mut out);
            for i in 0..CAB_BLOCK_SIZE {
                let err = (out[i] - direct[off + i]).abs();
                if err > max_err_b {
                    max_err_b = err;
                }
            }
        }

        println!(
            "NUPC 8192-smp accuracy vs direct f64 conv: sample max_abs_err={:.3e}, block128 max_abs_err={:.3e}",
            max_err_s, max_err_b
        );
        assert!(
            max_err_s < 1e-5,
            "Sample-by-sample NUPC error {} >= 1e-5",
            max_err_s
        );
        assert!(
            max_err_b < 1e-5,
            "Block-128 NUPC error {} >= 1e-5",
            max_err_b
        );
    }

    #[test]
    fn test_zero_sample_impulse_lag_in_process_sample_stereo() {
        // Unit impulse IR (2048-sample byte slice, testing short-IR zero-padding too!)
        let mut ir_bytes = vec![0_u8; 2048 * 4];
        ir_bytes[0..4].copy_from_slice(&1.0_f32.to_le_bytes());

        let mut cab = LivingCab::from_le_bytes(48000.0, &ir_bytes, &ir_bytes);
        cab.update_impedance(0.0);
        cab.speaker_drive = 0.0;
        cab.room_mix = 0.0;
        cab.crossfeed = 0.0;

        let mut peak_idx = 0_usize;
        let mut peak_val = 0.0_f32;
        for n in 0..256 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let (l, r) = cab.process_sample_stereo(x);
            assert_eq!(l, r);
            if l.abs() > peak_val {
                peak_val = l.abs();
                peak_idx = n;
            }
        }
        println!(
            "LivingCab process_sample_stereo impulse peak: idx={} (lag={} smp), val={:.4}",
            peak_idx, peak_idx, peak_val
        );
        assert_eq!(peak_idx, 0, "Expected 0-sample impulse lag, got {}", peak_idx);
        assert!(peak_val > 0.9, "Expected impulse peak > 0.9, got {}", peak_val);
    }

    #[test]
    fn test_klippel_preserves_5khz_and_room_zero_mono_comb() {
        let mut ir_bytes = vec![0_u8; MAX_IR_LEN * 4];
        ir_bytes[0..4].copy_from_slice(&1.0_f32.to_le_bytes());

        let mut cab_dry = LivingCab::from_le_bytes(48000.0, &ir_bytes, &ir_bytes);
        cab_dry.update_impedance(0.0);
        cab_dry.speaker_drive = 0.0;
        cab_dry.room_mix = 0.0;

        let mut cab_drv = LivingCab::from_le_bytes(48000.0, &ir_bytes, &ir_bytes);
        cab_drv.update_impedance(0.0);
        cab_drv.speaker_drive = 0.5;
        cab_drv.room_mix = 0.0;

        // 1a. Measure 5 kHz sine gain with vs without Klippel speaker drive (< 0.1 dB delta!)
        let mut e_dry = 0.0_f64;
        let mut e_drv = 0.0_f64;
        for n in 0..4800 {
            let x = 0.25 * (2.0 * core::f32::consts::PI * 5000.0 * n as f32 / 48000.0).sin();
            let (y0, _) = cab_dry.process_sample_stereo(x);
            let (y1, _) = cab_drv.process_sample_stereo(x);
            if n >= 480 {
                e_dry += (y0 as f64) * (y0 as f64);
                e_drv += (y1 as f64) * (y1 as f64);
            }
        }
        let diff_db = 10.0 * (e_drv / e_dry).log10();
        println!("Klippel v3 5 kHz level delta (drive=0.5 vs 0.0): {:.4} dB", diff_db);
        assert!(
            diff_db.abs() < 0.1,
            "5 kHz dulled too much by speaker physics: {:.4} dB (expected < 0.1 dB)",
            diff_db
        );

        // 1b. Measure 95 Hz intermodulation sidebands (3000 +/- 95 Hz) on a 95 Hz + 3 kHz two-tone signal (< -90 dBc!)
        cab_drv.reset();
        let fs = 48000.0_f64;
        let n_warmup = 4800; // 100 ms warmup so excursion & thermal envelopes settle
        let n_meas = 9600; // 200 ms exact integer periods of 95 Hz (19 cycles) & 3000 Hz (600 cycles)
        let mut meas_buf = vec![0.0_f64; n_meas];
        for n in 0..(n_warmup + n_meas) {
            let t = n as f64 / fs;
            let x = (0.45 * (2.0 * core::f64::consts::PI * 95.0 * t).sin()
                + 0.20 * (2.0 * core::f64::consts::PI * 3000.0 * t).sin()) as f32;
            let (y, _) = cab_drv.process_sample_stereo(x);
            if n >= n_warmup {
                meas_buf[n - n_warmup] = y as f64;
            }
        }
        let dft_mag = |freq: f64| -> f64 {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (k, &s) in meas_buf.iter().enumerate() {
                let w = 0.5 - 0.5 * (2.0 * core::f64::consts::PI * k as f64 / n_meas as f64).cos();
                let ph = 2.0 * core::f64::consts::PI * freq * k as f64 / fs;
                re += s * w * ph.cos();
                im -= s * w * ph.sin();
            }
            (re * re + im * im).sqrt()
        };
        let mag_3k = dft_mag(3000.0);
        let mag_sb_lo = dft_mag(2905.0);
        let mag_sb_hi = dft_mag(3095.0);
        let imd_95_dbc = 20.0 * (mag_sb_lo.max(mag_sb_hi) / mag_3k.max(1e-12)).max(1e-12).log10();
        println!(
            "Klippel v3 95 Hz IMD sidebands on 3 kHz (2905/3095 Hz): {:.2} dBc",
            imd_95_dbc
        );
        assert!(
            imd_95_dbc < -90.0,
            "95 Hz intermodulation sidebands too high: {:.2} dBc (expected < -90 dBc)",
            imd_95_dbc
        );

        // 2. Studio Room v3: natural stereo decorrelation (wet L-R corr in [-0.3, +0.7]), tight decay (< -45 dB @ 120 ms), 0 heap allocs
        let mut cab_room = LivingCab::from_le_bytes(48000.0, &ir_bytes, &ir_bytes);
        cab_room.update_impedance(0.0);
        cab_room.speaker_drive = 0.0;
        cab_room.room_mix = 0.35;
        cab_room.crossfeed = 0.0;

        cab_dry.reset();
        let mut rng = 0x51A7_1003_u32;
        let mut sum_ll = 0.0_f64;
        let mut sum_rr = 0.0_f64;
        let mut sum_lr = 0.0_f64;
        assert_no_alloc(|| {
            for _ in 0..9600 {
                let x = 0.25 * lcg_next(&mut rng);
                let (d, _) = cab_dry.process_sample_stereo(x);
                let (l, r) = cab_room.process_sample_stereo(x);
                let wl = (l - d) as f64;
                let wr = (r - d) as f64;
                sum_ll += wl * wl;
                sum_rr += wr * wr;
                sum_lr += wl * wr;
            }
        });
        let lr_corr = sum_lr / (sum_ll * sum_rr).sqrt().max(1e-12);
        println!(
            "Room v3 wet stereo L-R correlation={:.4} (wet_L RMS={:.4}, wet_R RMS={:.4})",
            lr_corr,
            (sum_ll / 9600.0).sqrt(),
            (sum_rr / 9600.0).sqrt()
        );
        assert!(
            lr_corr >= -0.3 && lr_corr <= 0.7,
            "Room v3 L-R correlation {:.4} outside natural stereo range [-0.3, +0.7]",
            lr_corr
        );

        // Tight studio-booth decay: impulse response tail at 120 ms (< -45 dB below impulse peak)
        cab_room.reset();
        let mut ir_peak = 0.0_f32;
        let mut tail_120ms_peak = 0.0_f32;
        let idx_120ms = (0.120 * 48000.0) as usize; // 5760 smp
        assert_no_alloc(|| {
            for n in 0..(idx_120ms + 960) {
                let x = if n == 0 { 1.0 } else { 0.0 };
                let (l, r) = cab_room.process_sample_stereo(x);
                let mag = l.abs().max(r.abs());
                if n < 64 && mag > ir_peak {
                    ir_peak = mag;
                }
                if n >= idx_120ms && mag > tail_120ms_peak {
                    tail_120ms_peak = mag;
                }
            }
        });
        let tail_db = 20.0 * (tail_120ms_peak as f64 / (ir_peak as f64).max(1e-12)).max(1e-12).log10();
        println!(
            "Room v3 120 ms impulse tail level: {:.2} dB (peak={:.4}, tail={:.6})",
            tail_db, ir_peak, tail_120ms_peak
        );
        assert!(
            tail_db < -45.0,
            "Room v3 120 ms tail too long: {:.2} dB (expected < -45 dB)",
            tail_db
        );
    }

    #[test]
    fn test_living_cab_8192_zero_alloc_and_cpu_bench() {
        let mut rng = 0xCAFE_BABE_u32;
        let mut ir_bytes = vec![0_u8; MAX_IR_LEN * 4];
        for i in 0..MAX_IR_LEN {
            let v = lcg_next(&mut rng) * (-(i as f32) / 1500.0).exp() * 0.1;
            ir_bytes[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
        }

        let mut cab = LivingCab::from_le_bytes(48000.0, &ir_bytes, &ir_bytes);
        cab.update_impedance(0.25);
        cab.speaker_drive = 0.30;
        cab.room_mix = 0.18;

        let mut inp = [0.0_f32; CAB_BLOCK_SIZE];
        for i in 0..CAB_BLOCK_SIZE {
            inp[i] = 0.15 * (2.0 * core::f32::consts::PI * 110.0 * i as f32 / 48000.0).sin();
        }
        let mut out_l = [0.0_f32; CAB_BLOCK_SIZE];
        let mut out_r = [0.0_f32; CAB_BLOCK_SIZE];

        // Warmup
        for _ in 0..16 {
            cab.process_block_128_stereo(&inp, &mut out_l, &mut out_r);
        }

        let n_blocks = 375; // 1.0 s @ 48 kHz
        let t0 = Instant::now();
        let mut worst_block_us = 0.0_f64;
        assert_no_alloc(|| {
            for _ in 0..n_blocks {
                let tb = Instant::now();
                cab.process_block_128_stereo(&inp, &mut out_l, &mut out_r);
                let us = tb.elapsed().as_secs_f64() * 1e6;
                if us > worst_block_us {
                    worst_block_us = us;
                }
            }
        });
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        println!(
            "LivingCab v3 (8192-smp NUPC + Klippel v3 + Studio Room v3) 1.0s @ 48kHz: {:.2} ms ({:.2}% of 1 core), worst 128-smp block: {:.1} us",
            elapsed_ms,
            (elapsed_ms / 1000.0) * 100.0,
            worst_block_us
        );
    }
}
