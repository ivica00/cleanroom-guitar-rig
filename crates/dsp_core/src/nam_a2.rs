//! Slimmable Parametric NAM A2+ Real-Time SIMD Core (`NAMA2V1`).
//!
//! Architecture (1 LayerArray, 23 dilated causal layers, ungated):
//!   - Prefix-nested slimmable channels: `C_full = 8` (`NamA2Quality::Full`), `C_lite = 3` (`NamA2Quality::Lite`)
//!   - Kernel sizes: `[6]*14 + [15, 15] + [6]*7`
//!   - Dilations: `[1, 3, 7, 17, 41, 101, 239]*2 + [1, 13] + [1, 3, 7, 17, 41, 101, 239]`
//!   - Receptive field: `6,347` samples (`132.23 ms` @ 48 kHz)
//!   - Control-rate 2D Residual FiLM (`cond = [gain, master]`, MLP `2 -> 16 (SiLU) -> gamma[23*8], beta[16*8]`):
//!       - Block 1 (layers `0..7`): scale-only (`shift = false`) + Padé `[7/6]` `SiLU` (`< -237 dBFS` quiet floor)
//!       - Blocks 2-3 (layers `7..23`): scale + shift + branchless `LeakyReLU(0.01)`
//!   - Output head: 16-tap causal FIR across skip sum (`C -> 1`), scaled by `head_scale * out_scale`.
//!
//! Real-Time Performance Design:
//!   - Channel-First Planar `[C][32]` layout (100% SIMD lane efficiency for both `C=8` and `C=3`)
//!   - Compact exact-length linear sliding history `(K-1)*d + 32` inside a single pre-allocated arena
//!   - `pulp::Arch::new()` single-dispatch per 32-sample block (4x AVX2 `f32x8` / 8x NEON `f32x4`)
//!   - FiLM `gamma` fused into scalar weight broadcast & `gamma*b + beta` fused into accumulator init
//!   - Strictly zero heap allocations inside `process_block()`.

use pulp::{Arch, Simd, WithSimd};

pub const NAMA2_MAGIC: &[u8; 8] = b"NAMA2V1\0";
pub const NAMA2_HEADER_BYTES: usize = 36;
pub const NAMA2_VERSION: u32 = 1;
pub const NAMA2_C_FULL: usize = 8;
pub const NAMA2_C_LITE: usize = 3;
pub const NAMA2_NUM_LAYERS: usize = 23;
pub const NAMA2_BLOCK1_LAYERS: usize = 7;
pub const NAMA2_SHIFT_LAYERS: usize = NAMA2_NUM_LAYERS - NAMA2_BLOCK1_LAYERS; // 16
pub const NAMA2_COND_DIM: usize = 2;
pub const NAMA2_FILM_HIDDEN: usize = 16;
pub const NAMA2_HEAD_TAPS: usize = 16;
pub const NAMA2_BLOCK: usize = 32;

pub const NAMA2_KERNEL_SIZES: [usize; NAMA2_NUM_LAYERS] = [
    6, 6, 6, 6, 6, 6, 6, // Block 1 (layers 0..7)
    6, 6, 6, 6, 6, 6, 6, // Block 2 (layers 7..14)
    15, 15, // Degrid (layers 14..16)
    6, 6, 6, 6, 6, 6, 6, // Block 3 (layers 16..23)
];

pub const NAMA2_DILATIONS: [usize; NAMA2_NUM_LAYERS] = [
    1, 3, 7, 17, 41, 101, 239, // Block 1
    1, 3, 7, 17, 41, 101, 239, // Block 2
    1, 13, // Degrid
    1, 3, 7, 17, 41, 101, 239, // Block 3
];

/// Exact float count in the `NAMA2V1` payload:
///   input_conv (16) + 23 layers (11,824) + head (130) + FiLM MLP (5,352) + out_scales (2) = 17,324.
pub const NAMA2_PAYLOAD_FLOATS: usize = 17_324;
pub const NAMA2_TOTAL_BYTES: usize = NAMA2_HEADER_BYTES + NAMA2_PAYLOAD_FLOATS * 4; // 69,332 bytes

const TOTAL_KERNEL_SUM: usize = 21 * 6 + 2 * 15; // 156
const CONV_W_FULL_LEN: usize = NAMA2_C_FULL * NAMA2_C_FULL * TOTAL_KERNEL_SUM; // 9,984
const CONV_W_LITE_LEN: usize = NAMA2_C_LITE * NAMA2_C_LITE * TOTAL_KERNEL_SUM; // 1,404

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NamA2Quality {
    Full,
    Lite,
}

impl NamA2Quality {
    #[inline(always)]
    pub const fn channels(self) -> usize {
        match self {
            NamA2Quality::Full => NAMA2_C_FULL,
            NamA2Quality::Lite => NAMA2_C_LITE,
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
struct PlanarScratch {
    data: [[f32; NAMA2_BLOCK]; NAMA2_C_FULL],
}

impl Default for PlanarScratch {
    fn default() -> Self {
        Self {
            data: [[0.0; NAMA2_BLOCK]; NAMA2_C_FULL],
        }
    }
}

#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
struct AlignedBlock([f32; NAMA2_BLOCK]);

impl Default for AlignedBlock {
    fn default() -> Self {
        Self([0.0; NAMA2_BLOCK])
    }
}

#[derive(Clone, Copy, Debug)]
struct LayerHistoryDesc {
    offset: usize,
    row_stride: usize,
    hist_len: usize,
    dilation: usize,
    kernel_size: usize,
}

#[inline]
const fn align_up_8(n: usize) -> usize {
    (n + 7) & !7
}

/// Unpacked `NAMA2V1` model weights with pre-extracted contiguous `Lite` (`C=3`) sub-views
/// so `NamA2Quality::Lite` stays 100% L1d-resident without strided cache-line waste.
#[derive(Clone, Debug)]
pub struct NamA2Weights {
    pub input_conv_w: [f32; NAMA2_C_FULL],
    pub input_conv_b: [f32; NAMA2_C_FULL],

    /// Flat `[out_c][in_c][k]` weights for `C_full = 8` across all 23 layers (`9,984` floats).
    pub conv_w_full: Vec<f32>,
    /// Pre-extracted contiguous `[out_c][in_c][k]` weights for `C_lite = 3` (`1,404` floats).
    pub conv_w_lite: Vec<f32>,
    pub layer_conv_offset_full: [usize; NAMA2_NUM_LAYERS],
    pub layer_conv_offset_lite: [usize; NAMA2_NUM_LAYERS],

    pub conv_b: [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
    /// `[l][out_c * 8 + in_c]`
    pub res_1x1_w_full: [[f32; NAMA2_C_FULL * NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
    /// `[l][out_c * 3 + in_c]`
    pub res_1x1_w_lite: [[f32; NAMA2_C_LITE * NAMA2_C_LITE]; NAMA2_NUM_LAYERS],
    pub res_1x1_b: [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],

    /// `[in_c][k]`, `k = 0` oldest `t - 15`, `k = 15` current `t`.
    pub head_w: [[f32; NAMA2_HEAD_TAPS]; NAMA2_C_FULL],
    pub head_b: f32,
    pub head_scale: f32,

    pub film_fc1_w: [[f32; NAMA2_COND_DIM]; NAMA2_FILM_HIDDEN],
    pub film_fc1_b: [f32; NAMA2_FILM_HIDDEN],
    pub film_fc2_gamma_w: [[f32; NAMA2_FILM_HIDDEN]; NAMA2_NUM_LAYERS * NAMA2_C_FULL],
    pub film_fc2_gamma_b: [f32; NAMA2_NUM_LAYERS * NAMA2_C_FULL],
    pub film_fc2_beta_w: [[f32; NAMA2_FILM_HIDDEN]; NAMA2_SHIFT_LAYERS * NAMA2_C_FULL],
    pub film_fc2_beta_b: [f32; NAMA2_SHIFT_LAYERS * NAMA2_C_FULL],

    pub out_scale_full: f32,
    pub out_scale_lite: f32,
}

impl NamA2Weights {
    /// Parse a locked `NAMA2V1` little-endian binary blob (`69,332` bytes).
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != NAMA2_TOTAL_BYTES {
            return Err("NAMA2V1: invalid byte length");
        }
        if &bytes[0..8] != NAMA2_MAGIC {
            return Err("NAMA2V1: invalid magic");
        }

        let read_u32 = |off: usize| -> u32 {
            u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
        };

        let version = read_u32(8);
        let c_full = read_u32(12) as usize;
        let c_lite = read_u32(16) as usize;
        let num_layers = read_u32(20) as usize;
        let cond_dim = read_u32(24) as usize;
        let film_hidden = read_u32(28) as usize;
        let head_taps = read_u32(32) as usize;

        if version != NAMA2_VERSION
            || c_full != NAMA2_C_FULL
            || c_lite != NAMA2_C_LITE
            || num_layers != NAMA2_NUM_LAYERS
            || cond_dim != NAMA2_COND_DIM
            || film_hidden != NAMA2_FILM_HIDDEN
            || head_taps != NAMA2_HEAD_TAPS
        {
            return Err("NAMA2V1: header topology mismatch");
        }

        let mut cursor = NAMA2_HEADER_BYTES;
        let mut next_f32 = || -> f32 {
            let v = f32::from_le_bytes([
                bytes[cursor],
                bytes[cursor + 1],
                bytes[cursor + 2],
                bytes[cursor + 3],
            ]);
            cursor += 4;
            v
        };

        // 1. input_conv_w[8], input_conv_b[8]
        let mut input_conv_w = [0.0_f32; NAMA2_C_FULL];
        let mut input_conv_b = [0.0_f32; NAMA2_C_FULL];
        for v in &mut input_conv_w {
            *v = next_f32();
        }
        for v in &mut input_conv_b {
            *v = next_f32();
        }

        // 2. Layers 0..23
        let mut conv_w_full = vec![0.0_f32; CONV_W_FULL_LEN];
        let mut conv_w_lite = vec![0.0_f32; CONV_W_LITE_LEN];
        let mut layer_conv_offset_full = [0usize; NAMA2_NUM_LAYERS];
        let mut layer_conv_offset_lite = [0usize; NAMA2_NUM_LAYERS];
        let mut conv_b = [[0.0_f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS];
        let mut res_1x1_w_full = [[0.0_f32; NAMA2_C_FULL * NAMA2_C_FULL]; NAMA2_NUM_LAYERS];
        let mut res_1x1_w_lite = [[0.0_f32; NAMA2_C_LITE * NAMA2_C_LITE]; NAMA2_NUM_LAYERS];
        let mut res_1x1_b = [[0.0_f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS];

        let mut off_full = 0usize;
        let mut off_lite = 0usize;
        for l in 0..NAMA2_NUM_LAYERS {
            let k_len = NAMA2_KERNEL_SIZES[l];
            layer_conv_offset_full[l] = off_full;
            layer_conv_offset_lite[l] = off_lite;

            for co in 0..NAMA2_C_FULL {
                for ci in 0..NAMA2_C_FULL {
                    for k in 0..k_len {
                        let wv = next_f32();
                        conv_w_full[off_full + (co * NAMA2_C_FULL + ci) * k_len + k] = wv;
                        if co < NAMA2_C_LITE && ci < NAMA2_C_LITE {
                            conv_w_lite[off_lite + (co * NAMA2_C_LITE + ci) * k_len + k] = wv;
                        }
                    }
                }
            }
            off_full += NAMA2_C_FULL * NAMA2_C_FULL * k_len;
            off_lite += NAMA2_C_LITE * NAMA2_C_LITE * k_len;

            for co in 0..NAMA2_C_FULL {
                conv_b[l][co] = next_f32();
            }

            for co in 0..NAMA2_C_FULL {
                for ci in 0..NAMA2_C_FULL {
                    let wv = next_f32();
                    res_1x1_w_full[l][co * NAMA2_C_FULL + ci] = wv;
                    if co < NAMA2_C_LITE && ci < NAMA2_C_LITE {
                        res_1x1_w_lite[l][co * NAMA2_C_LITE + ci] = wv;
                    }
                }
            }

            for co in 0..NAMA2_C_FULL {
                res_1x1_b[l][co] = next_f32();
            }
        }
        debug_assert_eq!(off_full, CONV_W_FULL_LEN);
        debug_assert_eq!(off_lite, CONV_W_LITE_LEN);

        // 3. head_w[8][16], head_b[1], head_scale[1]
        let mut head_w = [[0.0_f32; NAMA2_HEAD_TAPS]; NAMA2_C_FULL];
        for row in &mut head_w {
            for v in row {
                *v = next_f32();
            }
        }
        let head_b = next_f32();
        let head_scale = next_f32();

        // 4. FiLM MLP
        let mut film_fc1_w = [[0.0_f32; NAMA2_COND_DIM]; NAMA2_FILM_HIDDEN];
        for row in &mut film_fc1_w {
            for v in row {
                *v = next_f32();
            }
        }
        let mut film_fc1_b = [0.0_f32; NAMA2_FILM_HIDDEN];
        for v in &mut film_fc1_b {
            *v = next_f32();
        }
        let mut film_fc2_gamma_w = [[0.0_f32; NAMA2_FILM_HIDDEN]; NAMA2_NUM_LAYERS * NAMA2_C_FULL];
        for row in &mut film_fc2_gamma_w {
            for v in row {
                *v = next_f32();
            }
        }
        let mut film_fc2_gamma_b = [0.0_f32; NAMA2_NUM_LAYERS * NAMA2_C_FULL];
        for v in &mut film_fc2_gamma_b {
            *v = next_f32();
        }
        let mut film_fc2_beta_w = [[0.0_f32; NAMA2_FILM_HIDDEN]; NAMA2_SHIFT_LAYERS * NAMA2_C_FULL];
        for row in &mut film_fc2_beta_w {
            for v in row {
                *v = next_f32();
            }
        }
        let mut film_fc2_beta_b = [0.0_f32; NAMA2_SHIFT_LAYERS * NAMA2_C_FULL];
        for v in &mut film_fc2_beta_b {
            *v = next_f32();
        }

        // 5. out_scale_full[1], out_scale_lite[1]
        let out_scale_full = next_f32();
        let out_scale_lite = next_f32();

        debug_assert_eq!(cursor, NAMA2_TOTAL_BYTES);

        Ok(Self {
            input_conv_w,
            input_conv_b,
            conv_w_full,
            conv_w_lite,
            layer_conv_offset_full,
            layer_conv_offset_lite,
            conv_b,
            res_1x1_w_full,
            res_1x1_w_lite,
            res_1x1_b,
            head_w,
            head_b,
            head_scale,
            film_fc1_w,
            film_fc1_b,
            film_fc2_gamma_w,
            film_fc2_gamma_b,
            film_fc2_beta_w,
            film_fc2_beta_b,
            out_scale_full,
            out_scale_lite,
        })
    }
}

/// High-precision Padé `[7/6]` double-angle `simd_tanh`:
///   `u = 0.5 * clamp(x, -9.0, 9.0)` (so `|u| <= 4.5`),
///   `p = u * (135135 + 17325 u^2 + 378 u^4 + u^6)`,
///   `q = 135135 + 62370 u^2 + 3150 u^4 + 28 u^6`,
///   `tanh(2u) = (2 * p * q) / (q^2 + p^2)`.
/// Max abs error `< 3e-7` across `[-9, 9]`, strictly monotonic, exact `tanh(0.0) == 0.0`.
#[inline(always)]
fn simd_tanh_p76<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let half = simd.splat_f32s(0.5);
    let xc = simd.min_f32s(simd.max_f32s(x, simd.splat_f32s(-9.0)), simd.splat_f32s(9.0));
    let u = simd.mul_f32s(half, xc);
    let u2 = simd.mul_f32s(u, u);

    let c0 = simd.splat_f32s(135_135.0);
    let c1 = simd.splat_f32s(17_325.0);
    let c2 = simd.splat_f32s(378.0);
    let d1 = simd.splat_f32s(62_370.0);
    let d2 = simd.splat_f32s(3_150.0);
    let d3 = simd.splat_f32s(28.0);

    let p = simd.add_f32s(c2, u2);
    let p = simd.mul_add_f32s(u2, p, c1);
    let p = simd.mul_add_f32s(u2, p, c0);
    let p = simd.mul_f32s(u, p);

    let q = simd.mul_add_f32s(u2, d3, d2);
    let q = simd.mul_add_f32s(u2, q, d1);
    let q = simd.mul_add_f32s(u2, q, c0);

    let pq = simd.mul_f32s(p, q);
    let num = simd.add_f32s(pq, pq);
    let den = simd.mul_add_f32s(p, p, simd.mul_f32s(q, q));
    simd.div_f32s(num, den)
}

/// Padé `[7/6]` `simd_silu(x) = x * (0.5 + 0.5 * tanh(0.5 * x))`.
/// Exact `silu(0.0) == 0.0`, `< -237 dBFS` quiet floor, `< 2e-6` max abs error vs `x / (1 + e^-x)`.
#[inline(always)]
fn simd_silu<S: Simd>(simd: S, x: S::f32s) -> S::f32s {
    let half = simd.splat_f32s(0.5);
    let sig = simd.mul_add_f32s(half, simd_tanh_p76(simd, simd.mul_f32s(half, x)), half);
    simd.mul_f32s(x, sig)
}

/// Branchless `LeakyReLU(0.01) = max(x, 0) + 0.01 * min(x, 0)`. Exact `0.0 -> 0.0`, `-inf dBFS` floor.
#[inline(always)]
fn simd_lrelu<S: Simd>(simd: S, x: S::f32s, alpha: S::f32s, zero: S::f32s) -> S::f32s {
    let pos = simd.max_f32s(x, zero);
    let neg = simd.min_f32s(x, zero);
    simd.mul_add_f32s(alpha, neg, pos)
}

/// Real-time zero-allocation Slimmable Parametric NAM A2+ Engine.
pub struct NamA2Engine {
    arch: Arch,
    /// Single flat pre-allocated history arena holding all 23 layers + 16-tap head (`57,600` floats = `230.4 KB`).
    hist_arena: Vec<f32>,
    layer_descs: [LayerHistoryDesc; NAMA2_NUM_LAYERS],
    head_desc: LayerHistoryDesc,

    // Aligned planar [C][32] scratch buffers (zero heap allocs in process_block)
    in_blk: AlignedBlock,
    out_blk: AlignedBlock,
    h_buf: PlanarScratch,
    z_buf: PlanarScratch,
    skip_buf: PlanarScratch,

    // Control-rate FiLM dirty-check cache
    film_valid: bool,
    last_profile_id: usize,
    last_cond: [f32; NAMA2_COND_DIM],
    last_quality: NamA2Quality,
    gamma: [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
    bias_eff: [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
}

impl Default for NamA2Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl NamA2Engine {
    /// Allocate the flat history arena once. All subsequent `process_block()` calls do **0 heap allocations**.
    pub fn new() -> Self {
        let mut layer_descs = [LayerHistoryDesc {
            offset: 0,
            row_stride: 0,
            hist_len: 0,
            dilation: 1,
            kernel_size: 1,
        }; NAMA2_NUM_LAYERS];

        let mut offset = 0usize;
        for l in 0..NAMA2_NUM_LAYERS {
            let k = NAMA2_KERNEL_SIZES[l];
            let d = NAMA2_DILATIONS[l];
            let hist_len = (k - 1) * d;
            let row_stride = align_up_8(hist_len + NAMA2_BLOCK);
            layer_descs[l] = LayerHistoryDesc {
                offset,
                row_stride,
                hist_len,
                dilation: d,
                kernel_size: k,
            };
            offset += NAMA2_C_FULL * row_stride;
        }

        let head_hist_len = NAMA2_HEAD_TAPS - 1; // 15
        let head_row_stride = align_up_8(head_hist_len + NAMA2_BLOCK); // 48
        let head_desc = LayerHistoryDesc {
            offset,
            row_stride: head_row_stride,
            hist_len: head_hist_len,
            dilation: 1,
            kernel_size: NAMA2_HEAD_TAPS,
        };
        offset += NAMA2_C_FULL * head_row_stride;

        Self {
            arch: Arch::new(),
            hist_arena: vec![0.0_f32; offset],
            layer_descs,
            head_desc,
            in_blk: AlignedBlock::default(),
            out_blk: AlignedBlock::default(),
            h_buf: PlanarScratch::default(),
            z_buf: PlanarScratch::default(),
            skip_buf: PlanarScratch::default(),
            film_valid: false,
            last_profile_id: usize::MAX,
            last_cond: [f32::NAN; NAMA2_COND_DIM],
            last_quality: NamA2Quality::Full,
            gamma: [[1.0; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
            bias_eff: [[0.0; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
        }
    }

    /// Clear all dilated conv + output head delay lines and invalidate the FiLM cache.
    pub fn reset(&mut self) {
        self.hist_arena.fill(0.0);
        self.h_buf = PlanarScratch::default();
        self.z_buf = PlanarScratch::default();
        self.skip_buf = PlanarScratch::default();
        self.film_valid = false;
    }

    /// Clear inactive channels `C_lite..C_full` when transitioning `Lite -> Full` so stale history cannot click.
    fn clear_upper_channels(&mut self) {
        for desc in &self.layer_descs {
            let start = desc.offset + NAMA2_C_LITE * desc.row_stride;
            let end = desc.offset + NAMA2_C_FULL * desc.row_stride;
            self.hist_arena[start..end].fill(0.0);
        }
        let start = self.head_desc.offset + NAMA2_C_LITE * self.head_desc.row_stride;
        let end = self.head_desc.offset + NAMA2_C_FULL * self.head_desc.row_stride;
        self.hist_arena[start..end].fill(0.0);
    }

    /// Recompute control-rate FiLM `gamma` and pre-fused `bias_eff = gamma * conv_b + beta`
    /// only when `cond` or `profile_id` changes.
    #[inline]
    fn update_film_if_dirty(
        &mut self,
        w: &NamA2Weights,
        profile_id: usize,
        quality: NamA2Quality,
        cond: [f32; NAMA2_COND_DIM],
    ) {
        if self.film_valid
            && self.last_quality == NamA2Quality::Lite
            && quality == NamA2Quality::Full
        {
            self.clear_upper_channels();
        }
        self.last_quality = quality;

        if self.film_valid
            && self.last_profile_id == profile_id
            && self.last_cond[0].to_bits() == cond[0].to_bits()
            && self.last_cond[1].to_bits() == cond[1].to_bits()
        {
            return;
        }

        // 1. h_film = SiLU(fc1_w @ c + fc1_b)
        let mut h_film = [0.0_f32; NAMA2_FILM_HIDDEN];
        for i in 0..NAMA2_FILM_HIDDEN {
            let x = w.film_fc1_w[i][0] * cond[0] + w.film_fc1_w[i][1] * cond[1] + w.film_fc1_b[i];
            h_film[i] = x / (1.0 + (-x).exp());
        }

        // 2. gamma[l, ch] = 1.0 + (fc2_gamma_w @ h_film + fc2_gamma_b)[l*8 + ch]
        //    bias_eff[l, ch] = gamma[l, ch] * conv_b[l, ch] + beta[l-7, ch]  (beta = 0 for l < 7)
        for l in 0..NAMA2_NUM_LAYERS {
            let g_base = l * NAMA2_C_FULL;
            for ch in 0..NAMA2_C_FULL {
                let row = &w.film_fc2_gamma_w[g_base + ch];
                let mut acc = w.film_fc2_gamma_b[g_base + ch];
                for j in 0..NAMA2_FILM_HIDDEN {
                    acc += row[j] * h_film[j];
                }
                let g = 1.0 + acc;
                self.gamma[l][ch] = g;

                let beta = if l >= NAMA2_BLOCK1_LAYERS {
                    let b_idx = (l - NAMA2_BLOCK1_LAYERS) * NAMA2_C_FULL + ch;
                    let brow = &w.film_fc2_beta_w[b_idx];
                    let mut bacc = w.film_fc2_beta_b[b_idx];
                    for j in 0..NAMA2_FILM_HIDDEN {
                        bacc += brow[j] * h_film[j];
                    }
                    bacc
                } else {
                    0.0
                };
                self.bias_eff[l][ch] = g * w.conv_b[l][ch] + beta;
            }
        }

        self.last_profile_id = profile_id;
        self.last_cond = cond;
        self.film_valid = true;
    }

    /// Process an arbitrary-length mono buffer in `32`-sample internal SIMD chunks with **0 heap allocations**.
    pub fn process_block(
        &mut self,
        w: &NamA2Weights,
        profile_id: usize,
        quality: NamA2Quality,
        cond: [f32; NAMA2_COND_DIM],
        input: &[f32],
        output: &mut [f32],
    ) {
        let len = input.len().min(output.len());
        if len == 0 {
            return;
        }

        self.update_film_if_dirty(w, profile_id, quality, cond);

        let mut offset = 0usize;
        while offset < len {
            let n = (len - offset).min(NAMA2_BLOCK);

            self.in_blk.0[..n].copy_from_slice(&input[offset..offset + n]);
            if n < NAMA2_BLOCK {
                self.in_blk.0[n..NAMA2_BLOCK].fill(0.0);
            }

            let kernel = NamA2BlockKernel {
                w,
                quality,
                n_valid: n,
                in_blk: &self.in_blk.0,
                out_blk: &mut self.out_blk.0,
                hist_arena: &mut self.hist_arena,
                layer_descs: &self.layer_descs,
                head_desc: &self.head_desc,
                h_buf: &mut self.h_buf.data,
                z_buf: &mut self.z_buf.data,
                skip_buf: &mut self.skip_buf.data,
                gamma: &self.gamma,
                bias_eff: &self.bias_eff,
            };
            self.arch.dispatch(kernel);

            output[offset..offset + n].copy_from_slice(&self.out_blk.0[..n]);
            offset += n;
        }
    }
}

struct NamA2BlockKernel<'a> {
    w: &'a NamA2Weights,
    quality: NamA2Quality,
    n_valid: usize,
    in_blk: &'a [f32; NAMA2_BLOCK],
    out_blk: &'a mut [f32; NAMA2_BLOCK],
    hist_arena: &'a mut [f32],
    layer_descs: &'a [LayerHistoryDesc; NAMA2_NUM_LAYERS],
    head_desc: &'a LayerHistoryDesc,
    h_buf: &'a mut [[f32; NAMA2_BLOCK]; NAMA2_C_FULL],
    z_buf: &'a mut [[f32; NAMA2_BLOCK]; NAMA2_C_FULL],
    skip_buf: &'a mut [[f32; NAMA2_BLOCK]; NAMA2_C_FULL],
    gamma: &'a [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
    bias_eff: &'a [[f32; NAMA2_C_FULL]; NAMA2_NUM_LAYERS],
}

impl<'a> WithSimd for NamA2BlockKernel<'a> {
    type Output = ();

    #[inline(always)]
    fn with_simd<S: Simd>(self, simd: S) -> Self::Output {
        let c_active = self.quality.channels();
        let is_full = self.quality == NamA2Quality::Full;
        let (in_v, _) = S::as_simd_f32s(self.in_blk);
        let n_vecs = in_v.len();
        let zero = simd.splat_f32s(0.0);
        let lrelu_alpha = simd.splat_f32s(0.01);

        // 1. Input projection: h[c][t] = input_conv_w[c] * x[t] + input_conv_b[c], skip_sum = 0
        for c in 0..c_active {
            let wv = simd.splat_f32s(self.w.input_conv_w[c]);
            let bv = simd.splat_f32s(self.w.input_conv_b[c]);
            let (hv, _) = S::as_mut_simd_f32s(&mut self.h_buf[c]);
            let (sv, _) = S::as_mut_simd_f32s(&mut self.skip_buf[c]);
            for v in 0..n_vecs {
                hv[v] = simd.mul_add_f32s(wv, in_v[v], bv);
                sv[v] = zero;
            }
        }

        // 2. 23 Dilated Causal Layers
        for l in 0..NAMA2_NUM_LAYERS {
            let desc = &self.layer_descs[l];
            let hist_len = desc.hist_len;
            let row_stride = desc.row_stride;
            let dilation = desc.dilation;
            let k_size = desc.kernel_size;
            let layer_hist = &mut self.hist_arena[desc.offset..desc.offset + c_active * row_stride];

            // Copy incoming h[ci][0..32] into layer_hist[ci][hist_len .. hist_len + 32]
            for ci in 0..c_active {
                let dst = &mut layer_hist[ci * row_stride + hist_len..ci * row_stride + hist_len + NAMA2_BLOCK];
                dst.copy_from_slice(&self.h_buf[ci]);
            }

            let (w_conv_layer, w_1x1_layer) = if is_full {
                let off = self.w.layer_conv_offset_full[l];
                let len = NAMA2_C_FULL * NAMA2_C_FULL * k_size;
                (&self.w.conv_w_full[off..off + len], &self.w.res_1x1_w_full[l][..])
            } else {
                let off = self.w.layer_conv_offset_lite[l];
                let len = NAMA2_C_LITE * NAMA2_C_LITE * k_size;
                (&self.w.conv_w_lite[off..off + len], &self.w.res_1x1_w_lite[l][..])
            };

            let use_silu = l < NAMA2_BLOCK1_LAYERS;

            // 2a. Dilated causal conv1d + fused FiLM + activation + skip accumulation
            if n_vecs == 4 {
                // AVX2 register-blocked fast path: 4 YMM accumulators (ymm0..ymm3), zero stack spills
                for co in 0..c_active {
                    let b_v = simd.splat_f32s(self.bias_eff[l][co]);
                    let mut a0 = b_v;
                    let mut a1 = b_v;
                    let mut a2 = b_v;
                    let mut a3 = b_v;
                    let g_scale = self.gamma[l][co];

                    for ci in 0..c_active {
                        let row = &layer_hist[ci * row_stride..];
                        let w_base = (co * c_active + ci) * k_size;
                        for k in 0..k_size {
                            let wv = simd.splat_f32s(w_conv_layer[w_base + k] * g_scale);
                            let tap_start = k * dilation;
                            let (tap_v, _) =
                                S::as_simd_f32s(&row[tap_start..tap_start + NAMA2_BLOCK]);
                            a0 = simd.mul_add_f32s(wv, tap_v[0], a0);
                            a1 = simd.mul_add_f32s(wv, tap_v[1], a1);
                            a2 = simd.mul_add_f32s(wv, tap_v[2], a2);
                            a3 = simd.mul_add_f32s(wv, tap_v[3], a3);
                        }
                    }

                    if use_silu {
                        a0 = simd_silu(simd, a0);
                        a1 = simd_silu(simd, a1);
                        a2 = simd_silu(simd, a2);
                        a3 = simd_silu(simd, a3);
                    } else {
                        a0 = simd_lrelu(simd, a0, lrelu_alpha, zero);
                        a1 = simd_lrelu(simd, a1, lrelu_alpha, zero);
                        a2 = simd_lrelu(simd, a2, lrelu_alpha, zero);
                        a3 = simd_lrelu(simd, a3, lrelu_alpha, zero);
                    }

                    let (zv, _) = S::as_mut_simd_f32s(&mut self.z_buf[co]);
                    zv[0] = a0;
                    zv[1] = a1;
                    zv[2] = a2;
                    zv[3] = a3;

                    let (sv, _) = S::as_mut_simd_f32s(&mut self.skip_buf[co]);
                    sv[0] = simd.add_f32s(sv[0], a0);
                    sv[1] = simd.add_f32s(sv[1], a1);
                    sv[2] = simd.add_f32s(sv[2], a2);
                    sv[3] = simd.add_f32s(sv[3], a3);
                }

                // 2b. Residual 1x1 projection: h[co] += res_1x1_b[co] + sum_ci res_1x1_w[co, ci] * z[ci]
                for co in 0..c_active {
                    let (hv, _) = S::as_mut_simd_f32s(&mut self.h_buf[co]);
                    let rb = simd.splat_f32s(self.w.res_1x1_b[l][co]);
                    let mut a0 = simd.add_f32s(hv[0], rb);
                    let mut a1 = simd.add_f32s(hv[1], rb);
                    let mut a2 = simd.add_f32s(hv[2], rb);
                    let mut a3 = simd.add_f32s(hv[3], rb);
                    let w_row = &w_1x1_layer[co * c_active..(co + 1) * c_active];
                    for ci in 0..c_active {
                        let wv = simd.splat_f32s(w_row[ci]);
                        let (zv, _) = S::as_simd_f32s(&self.z_buf[ci]);
                        a0 = simd.mul_add_f32s(wv, zv[0], a0);
                        a1 = simd.mul_add_f32s(wv, zv[1], a1);
                        a2 = simd.mul_add_f32s(wv, zv[2], a2);
                        a3 = simd.mul_add_f32s(wv, zv[3], a3);
                    }
                    hv[0] = a0;
                    hv[1] = a1;
                    hv[2] = a2;
                    hv[3] = a3;
                }
            } else if n_vecs == 8 {
                // NEON / SSE register-blocked fast path: 8 vector accumulators (v0..v7)
                for co in 0..c_active {
                    let b_v = simd.splat_f32s(self.bias_eff[l][co]);
                    let mut acc = [b_v; 8];
                    let g_scale = self.gamma[l][co];

                    for ci in 0..c_active {
                        let row = &layer_hist[ci * row_stride..];
                        let w_base = (co * c_active + ci) * k_size;
                        for k in 0..k_size {
                            let wv = simd.splat_f32s(w_conv_layer[w_base + k] * g_scale);
                            let tap_start = k * dilation;
                            let (tap_v, _) =
                                S::as_simd_f32s(&row[tap_start..tap_start + NAMA2_BLOCK]);
                            for v in 0..8 {
                                acc[v] = simd.mul_add_f32s(wv, tap_v[v], acc[v]);
                            }
                        }
                    }

                    let (zv, _) = S::as_mut_simd_f32s(&mut self.z_buf[co]);
                    let (sv, _) = S::as_mut_simd_f32s(&mut self.skip_buf[co]);
                    for v in 0..8 {
                        let act = if use_silu {
                            simd_silu(simd, acc[v])
                        } else {
                            simd_lrelu(simd, acc[v], lrelu_alpha, zero)
                        };
                        zv[v] = act;
                        sv[v] = simd.add_f32s(sv[v], act);
                    }
                }

                for co in 0..c_active {
                    let (hv, _) = S::as_mut_simd_f32s(&mut self.h_buf[co]);
                    let rb = simd.splat_f32s(self.w.res_1x1_b[l][co]);
                    let mut acc = [zero; 8];
                    for v in 0..8 {
                        acc[v] = simd.add_f32s(hv[v], rb);
                    }
                    let w_row = &w_1x1_layer[co * c_active..(co + 1) * c_active];
                    for ci in 0..c_active {
                        let wv = simd.splat_f32s(w_row[ci]);
                        let (zv, _) = S::as_simd_f32s(&self.z_buf[ci]);
                        for v in 0..8 {
                            acc[v] = simd.mul_add_f32s(wv, zv[v], acc[v]);
                        }
                    }
                    for v in 0..8 {
                        hv[v] = acc[v];
                    }
                }
            } else {
                // Generic SIMD / scalar / AVX-512 fallback
                for co in 0..c_active {
                    let b_v = simd.splat_f32s(self.bias_eff[l][co]);
                    {
                        let (zv, _) = S::as_mut_simd_f32s(&mut self.z_buf[co]);
                        for v in 0..n_vecs {
                            zv[v] = b_v;
                        }
                    }
                    let g_scale = self.gamma[l][co];
                    for ci in 0..c_active {
                        let row = &layer_hist[ci * row_stride..];
                        let w_base = (co * c_active + ci) * k_size;
                        for k in 0..k_size {
                            let wv = simd.splat_f32s(w_conv_layer[w_base + k] * g_scale);
                            let tap_start = k * dilation;
                            let (tap_v, _) =
                                S::as_simd_f32s(&row[tap_start..tap_start + NAMA2_BLOCK]);
                            let (zv, _) = S::as_mut_simd_f32s(&mut self.z_buf[co]);
                            for v in 0..n_vecs {
                                zv[v] = simd.mul_add_f32s(wv, tap_v[v], zv[v]);
                            }
                        }
                    }
                    let (zv, _) = S::as_mut_simd_f32s(&mut self.z_buf[co]);
                    let (sv, _) = S::as_mut_simd_f32s(&mut self.skip_buf[co]);
                    for v in 0..n_vecs {
                        let act = if use_silu {
                            simd_silu(simd, zv[v])
                        } else {
                            simd_lrelu(simd, zv[v], lrelu_alpha, zero)
                        };
                        zv[v] = act;
                        sv[v] = simd.add_f32s(sv[v], act);
                    }
                }

                for co in 0..c_active {
                    let (hv, _) = S::as_mut_simd_f32s(&mut self.h_buf[co]);
                    let rb = simd.splat_f32s(self.w.res_1x1_b[l][co]);
                    for v in 0..n_vecs {
                        hv[v] = simd.add_f32s(hv[v], rb);
                    }
                    let w_row = &w_1x1_layer[co * c_active..(co + 1) * c_active];
                    for ci in 0..c_active {
                        let wv = simd.splat_f32s(w_row[ci]);
                        let (zv, _) = S::as_simd_f32s(&self.z_buf[ci]);
                        for v in 0..n_vecs {
                            hv[v] = simd.mul_add_f32s(wv, zv[v], hv[v]);
                        }
                    }
                }
            }

            // 2c. Slide linear history by n_valid samples
            let n_valid = self.n_valid;
            for ci in 0..c_active {
                let row = &mut layer_hist[ci * row_stride..ci * row_stride + hist_len + n_valid];
                row.copy_within(n_valid..hist_len + n_valid, 0);
            }
        }

        // 3. 16-tap Causal FIR Output Head across skip_sum
        let h_desc = self.head_desc;
        let h_len = h_desc.hist_len; // 15
        let h_stride = h_desc.row_stride; // 48
        let head_hist =
            &mut self.hist_arena[h_desc.offset..h_desc.offset + c_active * h_stride];

        for ci in 0..c_active {
            let dst = &mut head_hist[ci * h_stride + h_len..ci * h_stride + h_len + NAMA2_BLOCK];
            dst.copy_from_slice(&self.skip_buf[ci]);
        }

        let out_scale = self.w.head_scale
            * if is_full {
                self.w.out_scale_full
            } else {
                self.w.out_scale_lite
            };
        let scale_v = simd.splat_f32s(out_scale);
        let hb_v = simd.splat_f32s(self.w.head_b);

        if n_vecs == 4 {
            let mut a0 = hb_v;
            let mut a1 = hb_v;
            let mut a2 = hb_v;
            let mut a3 = hb_v;
            for ci in 0..c_active {
                let row = &head_hist[ci * h_stride..];
                let hw = &self.w.head_w[ci];
                for k in 0..NAMA2_HEAD_TAPS {
                    let wv = simd.splat_f32s(hw[k]);
                    let (tap_v, _) = S::as_simd_f32s(&row[k..k + NAMA2_BLOCK]);
                    a0 = simd.mul_add_f32s(wv, tap_v[0], a0);
                    a1 = simd.mul_add_f32s(wv, tap_v[1], a1);
                    a2 = simd.mul_add_f32s(wv, tap_v[2], a2);
                    a3 = simd.mul_add_f32s(wv, tap_v[3], a3);
                }
            }
            let (ov, _) = S::as_mut_simd_f32s(self.out_blk);
            ov[0] = simd.mul_f32s(a0, scale_v);
            ov[1] = simd.mul_f32s(a1, scale_v);
            ov[2] = simd.mul_f32s(a2, scale_v);
            ov[3] = simd.mul_f32s(a3, scale_v);
        } else {
            let (ov, _) = S::as_mut_simd_f32s(self.out_blk);
            for v in 0..n_vecs {
                ov[v] = hb_v;
            }
            for ci in 0..c_active {
                let row = &head_hist[ci * h_stride..];
                let hw = &self.w.head_w[ci];
                for k in 0..NAMA2_HEAD_TAPS {
                    let wv = simd.splat_f32s(hw[k]);
                    let (tap_v, _) = S::as_simd_f32s(&row[k..k + NAMA2_BLOCK]);
                    for v in 0..n_vecs {
                        ov[v] = simd.mul_add_f32s(wv, tap_v[v], ov[v]);
                    }
                }
            }
            for v in 0..n_vecs {
                ov[v] = simd.mul_f32s(ov[v], scale_v);
            }
        }

        // Slide head history by n_valid samples
        let n_valid = self.n_valid;
        for ci in 0..c_active {
            let row = &mut head_hist[ci * h_stride..ci * h_stride + h_len + n_valid];
            row.copy_within(n_valid..h_len + n_valid, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use assert_no_alloc::*;
    use std::time::Instant;

    /// Deterministic xorshift32 PRNG for synthetic `NAMA2V1` test weights.
    struct Rng(u32);
    impl Rng {
        fn next_f32(&mut self, scale: f32) -> f32 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            self.0 = x;
            let u = (x as f32) * (1.0 / (u32::MAX as f32)); // [0, 1]
            (u * 2.0 - 1.0) * scale
        }
    }

    /// Build a valid synthetic `NAMA2V1` binary blob (`69,332` bytes).
    /// When `zero_block1_bias` is true, mirrors training spec (`input_conv_b=0`, `conv_b[0..7]=0`,
    /// `res_1x1_b[0..7]=0`, `head_b=0`, and `conv_b[7..23]=0`, `res_1x1_b[7..23]=0`, `beta=0` for silence test).
    fn build_synthetic_nama2v1_bytes(seed: u32, silent_calibrated: bool) -> Vec<u8> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(NAMA2_TOTAL_BYTES);
        out.extend_from_slice(NAMA2_MAGIC);
        for &hdr in &[
            NAMA2_VERSION,
            NAMA2_C_FULL as u32,
            NAMA2_C_LITE as u32,
            NAMA2_NUM_LAYERS as u32,
            NAMA2_COND_DIM as u32,
            NAMA2_FILM_HIDDEN as u32,
            NAMA2_HEAD_TAPS as u32,
        ] {
            out.extend_from_slice(&hdr.to_le_bytes());
        }
        assert_eq!(out.len(), NAMA2_HEADER_BYTES);

        let mut push_f = |v: f32| out.extend_from_slice(&v.to_le_bytes());

        // 1. input_conv_w[8], input_conv_b[8]
        for _ in 0..NAMA2_C_FULL {
            push_f(rng.next_f32(0.5));
        }
        for _ in 0..NAMA2_C_FULL {
            push_f(if silent_calibrated { 0.0 } else { rng.next_f32(0.05) });
        }

        // 2. Layers 0..23
        for l in 0..NAMA2_NUM_LAYERS {
            let k_len = NAMA2_KERNEL_SIZES[l];
            let w_scale = 0.08 / ((NAMA2_C_FULL * k_len) as f32).sqrt();
            for _ in 0..(NAMA2_C_FULL * NAMA2_C_FULL * k_len) {
                push_f(rng.next_f32(w_scale));
            }
            for _ in 0..NAMA2_C_FULL {
                let b = if silent_calibrated || l < NAMA2_BLOCK1_LAYERS {
                    0.0
                } else {
                    rng.next_f32(0.02)
                };
                push_f(b);
            }
            let r_scale = 0.08 / (NAMA2_C_FULL as f32).sqrt();
            for _ in 0..(NAMA2_C_FULL * NAMA2_C_FULL) {
                push_f(rng.next_f32(r_scale));
            }
            for _ in 0..NAMA2_C_FULL {
                let b = if silent_calibrated || l < NAMA2_BLOCK1_LAYERS {
                    0.0
                } else {
                    rng.next_f32(0.02)
                };
                push_f(b);
            }
        }

        // 3. head_w[8][16], head_b[1], head_scale[1]
        for _ in 0..(NAMA2_C_FULL * NAMA2_HEAD_TAPS) {
            push_f(rng.next_f32(0.15));
        }
        push_f(if silent_calibrated { 0.0 } else { rng.next_f32(0.01) });
        push_f(0.01); // head_scale = 0.01

        // 4. FiLM MLP
        for _ in 0..(NAMA2_FILM_HIDDEN * NAMA2_COND_DIM) {
            push_f(rng.next_f32(0.4));
        }
        for _ in 0..NAMA2_FILM_HIDDEN {
            push_f(rng.next_f32(0.1));
        }
        for _ in 0..(NAMA2_NUM_LAYERS * NAMA2_C_FULL * NAMA2_FILM_HIDDEN) {
            push_f(rng.next_f32(0.05));
        }
        for _ in 0..(NAMA2_NUM_LAYERS * NAMA2_C_FULL) {
            push_f(rng.next_f32(0.05));
        }
        for _ in 0..(NAMA2_SHIFT_LAYERS * NAMA2_C_FULL * NAMA2_FILM_HIDDEN) {
            push_f(if silent_calibrated { 0.0 } else { rng.next_f32(0.02) });
        }
        for _ in 0..(NAMA2_SHIFT_LAYERS * NAMA2_C_FULL) {
            push_f(if silent_calibrated { 0.0 } else { rng.next_f32(0.02) });
        }

        // 5. out_scale_full, out_scale_lite
        push_f(1.25);
        push_f(1.18);

        assert_eq!(out.len(), NAMA2_TOTAL_BYTES);
        out
    }

    /// Exact sample-by-sample `f64`-accumulated scalar reference implementation of `NAMA2V1`.
    fn scalar_reference_forward(
        w: &NamA2Weights,
        quality: NamA2Quality,
        cond: [f32; 2],
        input: &[f32],
    ) -> Vec<f32> {
        let c_active = quality.channels();
        let n = input.len();

        // FiLM MLP (exact f64)
        let mut h_film = [0.0_f64; NAMA2_FILM_HIDDEN];
        for i in 0..NAMA2_FILM_HIDDEN {
            let x = w.film_fc1_w[i][0] as f64 * cond[0] as f64
                + w.film_fc1_w[i][1] as f64 * cond[1] as f64
                + w.film_fc1_b[i] as f64;
            h_film[i] = x / (1.0 + (-x).exp());
        }
        let mut gamma = [[1.0_f64; NAMA2_C_FULL]; NAMA2_NUM_LAYERS];
        let mut beta = [[0.0_f64; NAMA2_C_FULL]; NAMA2_NUM_LAYERS];
        for l in 0..NAMA2_NUM_LAYERS {
            for ch in 0..NAMA2_C_FULL {
                let g_idx = l * NAMA2_C_FULL + ch;
                let mut g = w.film_fc2_gamma_b[g_idx] as f64;
                for j in 0..NAMA2_FILM_HIDDEN {
                    g += w.film_fc2_gamma_w[g_idx][j] as f64 * h_film[j];
                }
                gamma[l][ch] = 1.0 + g;
                if l >= NAMA2_BLOCK1_LAYERS {
                    let b_idx = (l - NAMA2_BLOCK1_LAYERS) * NAMA2_C_FULL + ch;
                    let mut b = w.film_fc2_beta_b[b_idx] as f64;
                    for j in 0..NAMA2_FILM_HIDDEN {
                        b += w.film_fc2_beta_w[b_idx][j] as f64 * h_film[j];
                    }
                    beta[l][ch] = b;
                }
            }
        }

        // Input projection: h[c][t]
        let mut h = vec![vec![0.0_f64; n]; c_active];
        let mut skip_sum = vec![vec![0.0_f64; n]; c_active];
        for c in 0..c_active {
            for t in 0..n {
                h[c][t] = w.input_conv_w[c] as f64 * input[t] as f64 + w.input_conv_b[c] as f64;
            }
        }

        // 23 causal dilated layers
        for l in 0..NAMA2_NUM_LAYERS {
            let k_len = NAMA2_KERNEL_SIZES[l];
            let d = NAMA2_DILATIONS[l];
            let off = w.layer_conv_offset_full[l];
            let mut z = vec![vec![0.0_f64; n]; c_active];

            for co in 0..c_active {
                for t in 0..n {
                    let mut acc = w.conv_b[l][co] as f64;
                    for ci in 0..c_active {
                        for k in 0..k_len {
                            let delay = (k_len - 1 - k) * d;
                            if t >= delay {
                                let wv =
                                    w.conv_w_full[off + (co * NAMA2_C_FULL + ci) * k_len + k] as f64;
                                acc += wv * h[ci][t - delay];
                            }
                        }
                    }
                    let pre = gamma[l][co] * acc + beta[l][co];
                    let act = if l < NAMA2_BLOCK1_LAYERS {
                        pre / (1.0 + (-pre).exp())
                    } else if pre >= 0.0 {
                        pre
                    } else {
                        0.01 * pre
                    };
                    z[co][t] = act;
                    skip_sum[co][t] += act;
                }
            }

            // Residual 1x1
            let mut h_next = h.clone();
            for co in 0..c_active {
                for t in 0..n {
                    let mut acc = w.res_1x1_b[l][co] as f64;
                    for ci in 0..c_active {
                        acc += w.res_1x1_w_full[l][co * NAMA2_C_FULL + ci] as f64 * z[ci][t];
                    }
                    h_next[co][t] += acc;
                }
            }
            h = h_next;
        }

        // 16-tap causal FIR head
        let out_scale = w.head_scale as f64
            * if quality == NamA2Quality::Full {
                w.out_scale_full as f64
            } else {
                w.out_scale_lite as f64
            };
        let mut out = vec![0.0_f32; n];
        for t in 0..n {
            let mut acc = w.head_b as f64;
            for c in 0..c_active {
                for k in 0..NAMA2_HEAD_TAPS {
                    let delay = NAMA2_HEAD_TAPS - 1 - k;
                    if t >= delay {
                        acc += w.head_w[c][k] as f64 * skip_sum[c][t - delay];
                    }
                }
            }
            out[t] = (acc * out_scale) as f32;
        }
        out
    }

    #[test]
    fn test_nam_a2_simd_vs_scalar_parity_full_and_lite() {
        let bytes = build_synthetic_nama2v1_bytes(0xC0FFEE_42, false);
        let weights = NamA2Weights::from_le_bytes(&bytes).expect("valid NAMA2V1");

        // Multi-block signal including non-multiple-of-32 chunk boundaries
        const N: usize = 512;
        let mut input = vec![0.0_f32; N];
        for i in 0..N {
            let t = i as f32 / 48_000.0;
            input[i] = 0.25 * (2.0 * core::f32::consts::PI * 110.0 * t).sin()
                + 0.15 * (2.0 * core::f32::consts::PI * 440.0 * t).cos()
                + 0.08 * (2.0 * core::f32::consts::PI * 1850.0 * t).sin();
        }
        let cond = [0.65_f32, 0.42_f32];

        for &quality in &[NamA2Quality::Full, NamA2Quality::Lite] {
            let ref_out = scalar_reference_forward(&weights, quality, cond, &input);

            // Process in 32-sample blocks
            let mut eng = NamA2Engine::new();
            let mut simd_out = vec![0.0_f32; N];
            for chunk_start in (0..N).step_by(32) {
                eng.process_block(
                    &weights,
                    0,
                    quality,
                    cond,
                    &input[chunk_start..chunk_start + 32],
                    &mut simd_out[chunk_start..chunk_start + 32],
                );
            }

            // Also verify irregular chunking (17, 45, 32, ...) matches 32-sample chunking bit-exact
            let mut eng_irreg = NamA2Engine::new();
            let mut irreg_out = vec![0.0_f32; N];
            let sizes = [17usize, 45, 32, 13, 64, 19, 100, 222];
            let mut pos = 0usize;
            for &sz in &sizes {
                eng_irreg.process_block(
                    &weights,
                    0,
                    quality,
                    cond,
                    &input[pos..pos + sz],
                    &mut irreg_out[pos..pos + sz],
                );
                pos += sz;
            }
            assert_eq!(pos, N);

            let mut max_err = 0.0_f32;
            let mut max_irreg_err = 0.0_f32;
            for i in 0..N {
                assert!(simd_out[i].is_finite(), "non-finite output at {}", i);
                max_err = max_err.max((simd_out[i] - ref_out[i]).abs());
                max_irreg_err = max_irreg_err.max((simd_out[i] - irreg_out[i]).abs());
            }
            println!(
                "NAM A2 {:?} parity vs f64 scalar ref: max_abs_err = {:.3e}, irreg_chunk_err = {:.3e}",
                quality, max_err, max_irreg_err
            );
            assert!(
                max_err < 1e-5,
                "NAM A2 {:?} parity exceeded 1e-5: {:.3e}",
                quality,
                max_err
            );
            assert!(
                max_irreg_err < 1e-7,
                "NAM A2 {:?} irregular chunking mismatch: {:.3e}",
                quality,
                max_irreg_err
            );
        }
    }

    #[test]
    fn test_nam_a2_silence_floor_and_zero_alloc() {
        let bytes = build_synthetic_nama2v1_bytes(0x1337_BEEF, true);
        let weights = NamA2Weights::from_le_bytes(&bytes).expect("valid NAMA2V1");
        let mut eng = NamA2Engine::new();

        let zeros = [0.0_f32; 128];
        let mut out = [0.0_f32; 128];
        let cond = [0.5_f32, 0.5_f32];

        for &quality in &[NamA2Quality::Full, NamA2Quality::Lite] {
            eng.reset();
            let mut peak = 0.0_f32;
            assert_no_alloc(|| {
                for _ in 0..16 {
                    eng.process_block(&weights, 0, quality, cond, &zeros, &mut out);
                    for &s in &out {
                        peak = peak.max(s.abs());
                    }
                }
            });
            let dbfs = if peak > 0.0 {
                20.0 * peak.log10()
            } else {
                f32::NEG_INFINITY
            };
            println!(
                "NAM A2 {:?} silence floor: peak = {:.3e} ({:.1} dBFS), 0 heap allocs verified",
                quality, peak, dbfs
            );
            assert!(
                peak < 3.162e-7, // -130 dBFS
                "NAM A2 {:?} silence floor too loud: {:.1} dBFS",
                quality,
                dbfs
            );
        }
    }

    #[test]
    fn test_nam_a2_cpu_benchmark_1s_48khz() {
        let bytes = build_synthetic_nama2v1_bytes(0xDEAD_BEEF, false);
        let weights = NamA2Weights::from_le_bytes(&bytes).expect("valid NAMA2V1");
        let mut eng = NamA2Engine::new();

        const BLK: usize = 128;
        const N_BLOCKS: usize = 375; // 375 * 128 = 48,000 samples (1.0 s @ 48 kHz)
        let mut inp = [0.0_f32; BLK];
        for i in 0..BLK {
            inp[i] = 0.12 * (2.0 * core::f32::consts::PI * 110.0 * i as f32 / 48_000.0).sin();
        }
        let mut out = [0.0_f32; BLK];
        let cond = [0.7_f32, 0.5_f32];

        for &quality in &[NamA2Quality::Full, NamA2Quality::Lite] {
            eng.reset();
            // Warmup
            for _ in 0..16 {
                eng.process_block(&weights, 0, quality, cond, &inp, &mut out);
            }

            let t0 = Instant::now();
            assert_no_alloc(|| {
                for _ in 0..N_BLOCKS {
                    eng.process_block(&weights, 0, quality, cond, &inp, &mut out);
                }
            });
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let cpu_pct = (elapsed_ms / 1000.0) * 100.0;
            let rms = (out.iter().map(|v| v * v).sum::<f32>() / BLK as f32).sqrt();
            assert!(rms.is_finite(), "non-finite benchmark output");
            println!(
                "NAM A2 {:?} 1.0s @ 48kHz (128-smp blocks, 32-smp internal SIMD): {:.2} ms ({:.2}% of 1 core), rms={:.4e}",
                quality, elapsed_ms, cpu_pct, rms
            );
        }
    }
}
