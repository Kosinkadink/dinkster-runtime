//! INT8 SageAttention, the `comfy-kitchen` kernels behind `ck_int8_sdpa_strided`
//! (`cuda/ck/sage_attention`): per-thread INT8 Q and K with the K anchor shift and the Hadamard
//! rotations, per-channel INT8 V, and attention with INT8 Q K^T and unsigned INT8 P times INT8 V
//! on the XMX INT8 DPAS, FP32 online softmax and the V scales applied at the end.

use super::runtime::{self, Arg, Program};
use super::{run, BF16, F16};
use std::ffi::c_void;

/// The quantizers. Scales divide as IEEE FP32 does, so the codes are a deterministic function of
/// the inputs (CUDA builds with `--use_fast_math`, whose approximate division can differ in the
/// last bit of a scale).
static QUANT: Program = Program {
    name: "sage.cl",
    source: concat!(include_str!("common.cl"), "\n", include_str!("sage.cl")),
    options: "-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt",
};

/// Attention programs, one per head dimension and key tile. They use 256 registers per thread so
/// the Q operand, the integer score tile and the output accumulator stay in registers.
macro_rules! sage_program {
    ($name:ident, $d:literal, $ck:literal) => {
        static $name: Program = Program {
            name: concat!("sage.cl (SA_D=", $d, ", SA_CK=", $ck, ")"),
            source: concat!(
                include_str!("common.cl"),
                "\n#define SA_D ",
                $d,
                "\n#define SA_CK ",
                $ck,
                "\n",
                include_str!("sage.cl")
            ),
            options: "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread",
        };
    };
}
sage_program!(SA64_64, 64, 64);
sage_program!(SA128_64, 128, 64);
sage_program!(SA128_128, 128, 128);
sage_program!(SA256_64, 256, 64);
sage_program!(SA256_128, 256, 128);

/// Work-items per attention work-group (`SA_WG` in sage.cl).
const SA_WG: u32 = 512;

/// Byte offsets of the INT8 tensors and scales in the caller's scratch buffer, the layout
/// `ck_int8_sdpa_scratch_bytes` sizes: Q `[b, h_q, lq, d]`, K `[b, h_kv, lk, d]`, V transposed
/// `[b, h_kv, d, padded_lk]`, Q scales, K scales, V scales `[b, h_kv, d]` and the anchors
/// `[b, h_kv]`, each 256-byte aligned.
struct Scratch {
    cta_k: usize,
    padded_lk: usize,
    q: usize,
    k: usize,
    v: usize,
    q_scale: usize,
    k_scale: usize,
    v_scale: usize,
    anchor: usize,
}

/// CUDA's key tile: 128 keys for head dimensions 128 and 256 past 1024 keys, else 64.
fn cta_k(head_dim: usize, lk: usize) -> usize {
    if head_dim >= 128 && lk > 1024 {
        128
    } else {
        64
    }
}

/// Query rows sharing a Q scale group within each 128-row block (CUDA's WARP_Q of the quantizer).
fn warp_q(head_dim: usize) -> usize {
    if head_dim == 256 {
        16
    } else {
        32
    }
}

fn scratch(b: usize, h_q: usize, lq: usize, h_kv: usize, lk: usize, head_dim: usize) -> Scratch {
    let align256 = |x: usize| (x + 255) & !255;
    let ck = cta_k(head_dim, lk);
    let padded_lk = lk.div_ceil(ck) * ck;
    let q_scales_per_block = 128 / warp_q(head_dim) * 8;
    let q = 0usize;
    let k = align256(q + b * h_q * lq * head_dim);
    let v = align256(k + b * h_kv * lk * head_dim);
    let q_scale = align256(v + b * h_kv * head_dim * padded_lk);
    let k_scale = align256(q_scale + b * h_q * lq.div_ceil(128) * q_scales_per_block * 4);
    let v_scale = align256(k_scale + b * h_kv * lk.div_ceil(ck) * 4 * 4);
    let anchor = align256(v_scale + b * h_kv * head_dim * 4);
    Scratch {
        cta_k: ck,
        padded_lk,
        q,
        k,
        v,
        q_scale,
        k_scale,
        v_scale,
        anchor,
    }
}

/// Runs the Q / K quantizer over one tensor: Q (`is_k` false, scale groups of `bs` = WARPQ rows
/// within 128-row blocks) or K (`bs` = CTA_K keys per block, after the anchor shift).
#[allow(clippy::too_many_arguments)]
unsafe fn quant_rows(
    x: *const c_void,
    st: [i64; 3],
    out: *mut c_void,
    scales: *mut c_void,
    anchors: *const c_void,
    b: usize,
    h: usize,
    l: usize,
    head_dim: usize,
    is_k: bool,
    bs: usize,
    rot: i32,
    bf: bool,
    stream: *mut c_void,
) {
    let blocks = l.div_ceil(if is_k { bs } else { 128 });
    let kernel = match (head_dim, rot) {
        (64, 4) => "sage_quant_qk_c64_r4",
        (64, _) => "sage_quant_qk_c64_r64",
        (128, 4) => "sage_quant_qk_c128_r4",
        (128, _) => "sage_quant_qk_c128_r128",
        (_, 4) => "sage_quant_qk_c256_r4",
        _ => "sage_quant_qk_c256_r129",
    };
    run(
        stream,
        &QUANT,
        kernel,
        [blocks as u32, h as u32, b as u32],
        [512, 1, 1],
        &[
            Arg::Ptr(x),
            Arg::I64(st[0]),
            Arg::I64(st[2]),
            Arg::I64(st[1]),
            Arg::ptr_mut(out),
            Arg::ptr_mut(scales),
            Arg::Ptr(anchors),
            Arg::I32(l as i32),
            Arg::I32(h as i32),
            Arg::I32(is_k as i32),
            Arg::I32(bs as i32),
            Arg::I32(bf as i32),
        ],
    );
}

/// The `comfy-kitchen` INT8 SageAttention entry point (`CkInt8` and the low-bit policies that fall
/// back to it), non-causal and unmasked as `src/lib.rs` calls it: strided `[b, s, h, d]` Q, K, V
/// and O (strides in elements), query head `h` reading KV head `h / (h_q / h_kv)`, scale
/// `1/sqrt(head_dim)`, `dtype_code` 1 = FP16 or 2 = BF16 for inputs and output, head dimensions
/// 64, 128 and 256, any lq and lk. Quantizes into `scratch` (at least
/// `ck_int8_sdpa_scratch_bytes` bytes, 256-byte aligned) with nothing allocated, then runs the
/// attention kernel. Like CUDA's launcher it panics on a head dimension, dtype or head ratio it
/// does not support. On a device without 16-wide INT8 DPAS it runs exact attention instead.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ck_int8_sdpa_strided(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    q_stride_h: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    k_stride_h: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    v_stride_h: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    o_stride_h: usize,
    scratch_ptr: *mut u8,
    b: usize,
    lq: usize,
    lk: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    dtype_code: i32,
    stream: *mut c_void,
) {
    if b == 0 || lq == 0 || lk == 0 || h_q == 0 {
        return;
    }
    // Without 16-wide INT8 DPAS (Arc Alchemist, integrated GPUs), run exact attention.
    if !runtime::stream_supports_xmx16(stream) {
        return crate::xpu::attention::ck_int8_sdpa_strided(
            q,
            q_stride_b,
            q_stride_s,
            q_stride_h,
            k,
            k_stride_b,
            k_stride_s,
            k_stride_h,
            v,
            v_stride_b,
            v_stride_s,
            v_stride_h,
            out,
            o_stride_b,
            o_stride_s,
            o_stride_h,
            scratch_ptr,
            b,
            lq,
            lk,
            h_q,
            h_kv,
            head_dim,
            dtype_code,
            stream,
        );
    }
    assert!(
        h_kv > 0
            && h_q % h_kv == 0
            && (dtype_code == F16 || dtype_code == BF16)
            && matches!(head_dim, 64 | 128 | 256),
        "ck_int8_sdpa_strided: unsupported h_q {h_q}, h_kv {h_kv}, head_dim {head_dim}, dtype {dtype_code}"
    );
    let bf = dtype_code == BF16;
    let sc = scratch(b, h_q, lq, h_kv, lk, head_dim);
    let at = |off: usize| scratch_ptr.add(off) as *mut c_void;
    let qst = [q_stride_b as i64, q_stride_s as i64, q_stride_h as i64];
    let kst = [k_stride_b as i64, k_stride_s as i64, k_stride_h as i64];
    let vst = [v_stride_b as i64, v_stride_s as i64, v_stride_h as i64];
    // Rotation by head dimension once the keys pass 256: H64, signed H128, or H128 per 128-channel
    // half; H4 on shorter keys.
    let rot = match (lk <= 256, head_dim) {
        (true, _) => 4,
        (false, 64) => 64,
        (false, 128) => 128,
        _ => 129,
    };

    run(
        stream,
        &QUANT,
        "sage_k_anchor",
        [h_kv as u32, b as u32, 1],
        [128, 1, 1],
        &[
            Arg::Ptr(k),
            Arg::I64(kst[0]),
            Arg::I64(kst[2]),
            Arg::I64(kst[1]),
            Arg::I32(lk as i32),
            Arg::I32(head_dim as i32),
            Arg::I32(h_kv as i32),
            Arg::I32(bf as i32),
            Arg::ptr_mut(at(sc.anchor)),
        ],
    );
    let wq = warp_q(head_dim);
    quant_rows(
        q,
        qst,
        at(sc.q),
        at(sc.q_scale),
        at(sc.anchor),
        b,
        h_q,
        lq,
        head_dim,
        false,
        wq,
        rot,
        bf,
        stream,
    );
    quant_rows(
        k,
        kst,
        at(sc.k),
        at(sc.k_scale),
        at(sc.anchor),
        b,
        h_kv,
        lk,
        head_dim,
        true,
        sc.cta_k,
        rot,
        bf,
        stream,
    );
    run(
        stream,
        &QUANT,
        "sage_quant_v",
        [(head_dim / 16) as u32, h_kv as u32, b as u32],
        [256, 1, 1],
        &[
            Arg::Ptr(v),
            Arg::I64(vst[0]),
            Arg::I64(vst[2]),
            Arg::I64(vst[1]),
            Arg::ptr_mut(at(sc.v)),
            Arg::ptr_mut(at(sc.v_scale)),
            Arg::I32(lk as i32),
            Arg::I32(sc.padded_lk as i32),
            Arg::I32(h_kv as i32),
            Arg::I32(head_dim as i32),
            Arg::I32(bf as i32),
        ],
    );

    let (program, rows) = match (head_dim, sc.cta_k) {
        (64, _) => (&SA64_64, 256),
        (128, 64) => (&SA128_64, 256),
        (128, _) => (&SA128_128, 256),
        (_, 64) => (&SA256_64, 128),
        _ => (&SA256_128, 128),
    };
    let sm_log2 = (1.0f32 / (head_dim as f32).sqrt()) * std::f32::consts::LOG2_E;
    run(
        stream,
        program,
        if bf {
            "sage_attn_bf16"
        } else {
            "sage_attn_f16"
        },
        [lq.div_ceil(rows) as u32, h_q as u32, b as u32],
        [SA_WG, 1, 1],
        &[
            Arg::Ptr(at(sc.q)),
            Arg::Ptr(at(sc.k)),
            Arg::Ptr(at(sc.v)),
            Arg::Ptr(at(sc.q_scale)),
            Arg::Ptr(at(sc.k_scale)),
            Arg::Ptr(at(sc.v_scale)),
            Arg::ptr_mut(out),
            Arg::I64(o_stride_b as i64),
            Arg::I64(o_stride_s as i64),
            Arg::I64(o_stride_h as i64),
            Arg::I32(lq as i32),
            Arg::I32(lk as i32),
            Arg::I32(h_q as i32),
            Arg::I32((h_q / h_kv) as i32),
            Arg::I32(sc.padded_lk as i32),
            Arg::F32(sm_log2),
        ],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, f16_val, signed, Gpu};

    const NAN16: u16 = 0x7fc0;
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const S_U8_OFFSET: f32 = 7.994_353_4;
    const SIGNS: [u32; 4] = [0x1035_997b, 0x8087_f5ee, 0xee2e_4e1a, 0x7113_2418];

    /// One `ck_int8_sdpa_strided` call: shapes, input dtype and whether KV head 0 gets a large
    /// shared offset (so the anchor detector centers it) while the other heads do not.
    #[derive(Clone, Copy, Debug)]
    struct Case {
        b: usize,
        hq: usize,
        hkv: usize,
        lq: usize,
        lk: usize,
        d: usize,
        bf: bool,
    }

    /// Strided `[b, s, h, d]` layout in elements.
    #[derive(Clone, Copy)]
    struct Lay {
        sb: usize,
        ss: usize,
        sh: usize,
    }

    impl Lay {
        fn new(s: usize, h: usize, d: usize, row_pad: usize, batch_pad: usize) -> Lay {
            let ss = h * d + row_pad;
            Lay {
                sb: s * ss + batch_pad,
                ss,
                sh: d,
            }
        }
        fn at(&self, b: usize, s: usize, h: usize, c: usize) -> usize {
            b * self.sb + s * self.ss + h * self.sh + c
        }
        fn len(&self, b: usize, s: usize, h: usize, d: usize) -> usize {
            self.at(b - 1, s - 1, h - 1, d)
        }
    }

    /// FP16 bits of a value that is an FP16 normal (or zero).
    fn f16_exact(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let u = v.to_bits();
        let e = ((u >> 23) & 0xff) as i32 - 127 + 15;
        assert!(
            (1..31).contains(&e) && u & 0x1fff == 0,
            "{v} is not an FP16 normal"
        );
        (((u >> 16) & 0x8000) | ((e as u32) << 10) | ((u >> 13) & 0x3ff)) as u16
    }

    /// Logical values rounded to the input dtype (multiples of 1/512 below 4 for FP16) and the
    /// strided buffer holding them, NaN elsewhere.
    fn place(x: &[f32], lay: Lay, dims: [usize; 4], bf: bool) -> (Vec<f32>, Vec<u16>) {
        let [b, s, h, d] = dims;
        let mut vals = vec![0.0f32; x.len()];
        let mut buf = vec![NAN16; lay.len(b, s, h, d)];
        for (i, &v) in x.iter().enumerate() {
            let (bi, si, hi, ci) = (i / (s * h * d), i / (h * d) % s, i / d % h, i % d);
            let (bits, val) = if bf {
                let bits = bf16_bits(v);
                (bits, bf16_val(bits))
            } else {
                let val = (v * 512.0).round() / 512.0;
                (f16_exact(val), val)
            };
            vals[i] = val;
            buf[lay.at(bi, si, hi, ci)] = bits;
        }
        (vals, buf)
    }

    fn sat_i8(x: f32) -> i8 {
        x.round_ties_even().clamp(-128.0, 127.0) as i8
    }

    /// Rotates one row as CUDA's 32-lane warp does: lane l owns channels t * 128 + 4 l .. 4 l + 3 of
    /// each 128-channel tile; H4 within a lane (0.5 after it), then butterflies over the lane bits
    /// in which the lane with the bit set keeps `partner - own`, then the remaining normalization.
    fn rotate_row(row: &[f32], c: usize, rot: i32) -> Vec<f32> {
        let tiles = c.div_ceil(128);
        let mut out = vec![0.0f32; tiles * 128];
        for t in 0..tiles {
            let mut v = [[0.0f32; 4]; 32];
            for (l, lane) in v.iter_mut().enumerate() {
                for (k, x) in lane.iter_mut().enumerate() {
                    let ch = t * 128 + 4 * l + k;
                    if ch < c {
                        *x = row[ch];
                    }
                }
            }
            if rot == 128 {
                for (l, lane) in v.iter_mut().enumerate() {
                    let signs = SIGNS[l / 8];
                    for (k, x) in lane.iter_mut().enumerate() {
                        let flip = ((signs >> ((l & 7) * 4 + k)) & 1) ^ 1;
                        *x = f32::from_bits(x.to_bits() ^ (flip << 31));
                    }
                }
            }
            for lane in v.iter_mut() {
                let [x0, x1, x2, x3] = *lane;
                let (a0, a1, a2, a3) = (x0 + x1, x0 - x1, x2 + x3, x2 - x3);
                *lane = [
                    (a0 + a2) * 0.5,
                    (a1 + a3) * 0.5,
                    (a0 - a2) * 0.5,
                    (a1 - a3) * 0.5,
                ];
            }
            let (limit, norm) = match rot {
                64 => (16, Some(0.25f32)),
                128 | 129 => (32, Some(f32::from_bits(0x3e35_04f3))),
                _ => (1, None),
            };
            let mut bit = 1;
            while bit < limit {
                let prev = v;
                for l in 0..32 {
                    for k in 0..4 {
                        let other = prev[l ^ bit][k];
                        v[l][k] = if l & bit != 0 {
                            other - prev[l][k]
                        } else {
                            prev[l][k] + other
                        };
                    }
                }
                bit <<= 1;
            }
            for l in 0..32 {
                for k in 0..4 {
                    out[t * 128 + 4 * l + k] = norm.map_or(v[l][k], |n| v[l][k] * n);
                }
            }
        }
        out.truncate(c);
        out
    }

    /// One warp's `__shfl_down_sync` sum or max tree; returns lane 0.
    fn shfl_down_tree(mut v: Vec<f32>, max: bool) -> f32 {
        let mut off = 16;
        while off > 0 {
            let prev = v.clone();
            for lane in 0..32 - off {
                v[lane] = if max {
                    prev[lane].max(prev[lane + off])
                } else {
                    prev[lane] + prev[lane + off]
                };
            }
            off >>= 1;
        }
        v[0]
    }

    /// `detect_k_anchor` for one (batch, KV head) in CUDA's reduction order: 128 threads striding
    /// the channels, a shuffle-down tree per warp, the four warps summed in order.
    fn host_anchor(smp: impl Fn(usize, usize) -> f32, lk: usize, c: usize) -> i32 {
        let rows: Vec<usize> = (0..9).map(|s| s * (lk - 1) / 8).collect();
        let x = |s: usize, ch: usize| smp(rows[s], ch);
        let mut oe = vec![0.0f32; 128];
        let mut om = vec![0.0f32; 128];
        let mut cand = vec![[0.0f32; 9]; 128];
        for tid in 0..128 {
            for ch in (tid..c).step_by(128) {
                let mut sum = 0.0f32;
                for s in 0..9 {
                    let v = x(s, ch);
                    oe[tid] = v.mul_add(v, oe[tid]);
                    om[tid] = om[tid].max(v.abs());
                    sum += v;
                }
                for (i, cd) in cand[tid].iter_mut().enumerate() {
                    let dist = 9.0f32.mul_add(x(i, ch), -sum);
                    *cd = dist.mul_add(dist, *cd);
                }
            }
        }
        let warp =
            |v: &[f32], w: usize, max: bool| shfl_down_tree(v[w * 32..w * 32 + 32].to_vec(), max);
        let mut best = 0;
        let mut best_dist = f32::MAX;
        for i in 0..9 {
            let col: Vec<f32> = cand.iter().map(|c| c[i]).collect();
            let dist = (0..4).fold(0.0f32, |a, w| a + warp(&col, w, false));
            if dist < best_dist {
                best = i;
                best_dist = dist;
            }
        }
        let mut be = vec![0.0f32; 128];
        let mut bm = vec![0.0f32; 128];
        for tid in 0..128 {
            for ch in (tid..c).step_by(128) {
                let a = x(best, ch);
                for s in 0..9 {
                    let r = x(s, ch) - a;
                    be[tid] = r.mul_add(r, be[tid]);
                    bm[tid] = bm[tid].max(r.abs());
                }
            }
        }
        let (mut toe, mut tom, mut tbe, mut tbm) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for w in 0..4 {
            toe += warp(&oe, w, false);
            tom = tom.max(warp(&om, w, true));
            tbe += warp(&be, w, false);
            tbm = tbm.max(warp(&bm, w, true));
        }
        if tbe < toe && tbm <= tom * 1.125 {
            (best * (lk - 1) / 8) as i32
        } else {
            -1
        }
    }

    /// The quantizers' outputs as `ck_int8_sdpa_strided` leaves them in the scratch buffer.
    struct Quant {
        q: Vec<i8>,
        k: Vec<i8>,
        v: Vec<i8>,
        q_scale: Vec<f32>,
        k_scale: Vec<f32>,
        v_scale: Vec<f32>,
        anchors: Vec<i32>,
    }

    /// Host port of quant_qk_int8.cu (anchor, rotation, per-thread groups) and quant_v_int8.cu
    /// (per-channel scales, zero padding; keys in order, the XPU V layout).
    #[allow(clippy::too_many_arguments)]
    fn host_quant(cs: &Case, q: &[f32], k: &[f32], v: &[f32]) -> Quant {
        let Case {
            b,
            hq,
            hkv,
            lq,
            lk,
            d,
            ..
        } = *cs;
        let ck = cta_k(d, lk);
        let padded = lk.div_ceil(ck) * ck;
        let wq = warp_q(d);
        let rot = match (lk <= 256, d) {
            (true, _) => 4,
            (false, 64) => 64,
            (false, 128) => 128,
            _ => 129,
        };
        let qx = |bi: usize, h: usize, s: usize, c: usize| q[((bi * lq + s) * hq + h) * d + c];
        let kx = |bi: usize, h: usize, s: usize, c: usize| k[((bi * lk + s) * hkv + h) * d + c];
        let vx = |bi: usize, h: usize, s: usize, c: usize| v[((bi * lk + s) * hkv + h) * d + c];
        let quant_group = |rows: &[(usize, Vec<f32>)], out: &mut [i8]| -> f32 {
            let mx = rows
                .iter()
                .flat_map(|(_, r)| r.iter())
                .fold(0.0f32, |m, x| m.max(x.abs()));
            let sc = mx / 127.0 + 1e-7;
            let inv = 1.0 / sc;
            for (n, r) in rows {
                for c in 0..d {
                    out[n * d + c] = sat_i8(r[c] * inv);
                }
            }
            sc
        };
        let qg = lq.div_ceil(128) * (128 / wq) * 8;
        let kg = lk.div_ceil(ck) * 4;
        let mut out = Quant {
            q: vec![0; b * hq * lq * d],
            k: vec![0; b * hkv * lk * d],
            v: vec![0; b * hkv * d * padded],
            q_scale: vec![0.0; b * hq * qg],
            k_scale: vec![0.0; b * hkv * kg],
            v_scale: vec![0.0; b * hkv * d],
            anchors: vec![0; b * hkv],
        };
        for bi in 0..b {
            for h in 0..hq {
                let o = &mut out.q[(bi * hq + h) * lq * d..][..lq * d];
                for g in 0..qg {
                    let rows: Vec<(usize, Vec<f32>)> = (0..wq / 8)
                        .map(|i| g / 8 * wq + g % 8 + 8 * i)
                        .filter(|&n| n < lq)
                        .map(|n| {
                            (
                                n,
                                rotate_row(
                                    &(0..d).map(|c| qx(bi, h, n, c)).collect::<Vec<_>>(),
                                    d,
                                    rot,
                                ),
                            )
                        })
                        .collect();
                    out.q_scale[(bi * hq + h) * qg + g] = quant_group(&rows, o);
                }
            }
            for h in 0..hkv {
                let a = host_anchor(|s, c| kx(bi, h, s, c), lk, d);
                out.anchors[bi * hkv + h] = a;
                let bias: Vec<f32> = (0..d)
                    .map(|c| {
                        if a >= 0 {
                            kx(bi, h, a as usize, c)
                        } else {
                            0.0
                        }
                    })
                    .collect();
                let o = &mut out.k[(bi * hkv + h) * lk * d..][..lk * d];
                for g in 0..kg {
                    let rows: Vec<(usize, Vec<f32>)> = (0..ck / 4)
                        .map(|i| g / 4 * ck + 8 * (i / 2) + 2 * (g % 4) + i % 2)
                        .filter(|&n| n < lk)
                        .map(|n| {
                            let r: Vec<f32> = (0..d).map(|c| kx(bi, h, n, c) - bias[c]).collect();
                            (n, rotate_row(&r, d, rot))
                        })
                        .collect();
                    out.k_scale[(bi * hkv + h) * kg + g] = quant_group(&rows, o);
                }
                for c in 0..d {
                    let mx = (0..lk).fold(0.0f32, |m, n| m.max(vx(bi, h, n, c).abs()));
                    let sc = (mx * (1.0f32 / 127.0)).max(1e-12);
                    let inv = 1.0 / sc;
                    out.v_scale[(bi * hkv + h) * d + c] = sc;
                    for n in 0..lk {
                        out.v[((bi * hkv + h) * d + c) * padded + n] =
                            sat_i8(vx(bi, h, n, c) * inv);
                    }
                }
            }
        }
        out
    }

    /// Host port of the unmasked qk_int_sv_i8_cuda.cuh kernel over INT8 tensors: per CTA_K tile the
    /// integer scores, the tile maximum in the exp2 domain shifted by S_U8_OFFSET, probabilities
    /// rounded to unsigned INT8 (the rounded sum enters the denominator, except on the last tile,
    /// whose OOB keys score -1e30 and whose FP32 probabilities enter it), the exact INT32 P V
    /// partial scaled into the FP32 accumulator, then 1 / denominator and the V scales.
    /// Returns logical `[b, lq, hq, d]` FP32 outputs before the final rounding.
    fn host_attn(cs: &Case, qz: &Quant) -> Vec<f32> {
        let Case {
            b,
            hq,
            hkv,
            lq,
            lk,
            d,
            ..
        } = *cs;
        let ck = cta_k(d, lk);
        let padded = lk.div_ceil(ck) * ck;
        let tiles = lk.div_ceil(ck);
        let wq = warp_q(d);
        let qg = lq.div_ceil(128) * (128 / wq) * 8;
        let orig = (1.0f32 / (d as f32).sqrt()) * LOG2E;
        let mut out = vec![0.0f32; b * lq * hq * d];
        for bi in 0..b {
            for h in 0..hq {
                let hk = h / (hq / hkv);
                let bhk = bi * hkv + hk;
                for row in 0..lq {
                    let qsc = qz.q_scale[(bi * hq + h) * qg + row / wq * 8 + row % 8];
                    let qrow = &qz.q[((bi * hq + h) * lq + row) * d..][..d];
                    let mut m = -50000.0f32;
                    let mut den = 4.0f32;
                    let mut acc = vec![0.0f32; d];
                    for t in 0..tiles {
                        let kv0 = t * ck;
                        let last = t + 1 == tiles;
                        let sm: Vec<f32> = (0..4)
                            .map(|g| orig * (qsc * qz.k_scale[bhk * tiles * 4 + t * 4 + g]))
                            .collect();
                        let grp = |i: usize| (i % 8) / 2;
                        let x: Vec<f32> = (0..ck)
                            .map(|i| {
                                if kv0 + i >= lk {
                                    return -1.0e30;
                                }
                                let krow = &qz.k[(bhk * lk + kv0 + i) * d..][..d];
                                qrow.iter()
                                    .zip(krow)
                                    .map(|(&a, &c)| a as i32 * c as i32)
                                    .sum::<i32>() as f32
                            })
                            .collect();
                        let tile_m = (0..4)
                            .map(|g| {
                                let mx = (0..ck)
                                    .filter(|&i| grp(i) == g)
                                    .fold(-1.0e30f32, |a, i| a.max(x[i]));
                                mx.mul_add(sm[g], -S_U8_OFFSET)
                            })
                            .fold(f32::NEG_INFINITY, f32::max);
                        let m_prev = m;
                        m = m_prev.max(tile_m);
                        let smaller = (-(m_prev - tile_m).abs()).exp2();
                        let o_scale = if m_prev < tile_m { smaller } else { 1.0 };
                        let ts = if tile_m < m_prev { smaller } else { 1.0 };
                        den *= o_scale;
                        for a in acc.iter_mut() {
                            *a *= o_scale;
                        }
                        let p: Vec<f32> = (0..ck)
                            .map(|i| x[i].mul_add(sm[grp(i)], -tile_m).exp2())
                            .collect();
                        let u: Vec<i32> = p
                            .iter()
                            .map(|&v| v.round_ties_even().clamp(0.0, 255.0) as i32)
                            .collect();
                        let tot = if last {
                            p.iter().sum::<f32>()
                        } else {
                            u.iter().sum::<i32>() as f32
                        };
                        den = tot.mul_add(ts, den);
                        for (c, a) in acc.iter_mut().enumerate() {
                            let vrow = &qz.v[(bhk * d + c) * padded + kv0..][..ck];
                            let part: i32 = u.iter().zip(vrow).map(|(&p, &v)| p * v as i32).sum();
                            *a = (part as f32).mul_add(ts, *a);
                        }
                    }
                    let inv = 1.0 / den;
                    for c in 0..d {
                        out[((bi * lq + row) * hq + h) * d + c] =
                            (acc[c] * inv) * qz.v_scale[bhk * d + c];
                    }
                }
            }
        }
        out
    }

    /// Exact attention in FP64 over logical `[b, s, h, d]` inputs.
    fn exact_attn(cs: &Case, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f64> {
        let Case {
            b,
            hq,
            hkv,
            lq,
            lk,
            d,
            ..
        } = *cs;
        let scale = 1.0 / (d as f64).sqrt();
        let mut out = vec![0.0f64; b * lq * hq * d];
        for bi in 0..b {
            for h in 0..hq {
                let hk = h / (hq / hkv);
                for i in 0..lq {
                    let qr = &q[((bi * lq + i) * hq + h) * d..][..d];
                    let s: Vec<f64> = (0..lk)
                        .map(|j| {
                            let kr = &k[((bi * lk + j) * hkv + hk) * d..][..d];
                            qr.iter()
                                .zip(kr)
                                .map(|(&a, &c)| a as f64 * c as f64)
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let mx = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let w: Vec<f64> = s.iter().map(|x| (x - mx).exp()).collect();
                    let l: f64 = w.iter().sum();
                    let o = &mut out[((bi * lq + i) * hq + h) * d..][..d];
                    for (j, wj) in w.iter().enumerate() {
                        let vr = &v[((bi * lk + j) * hkv + hk) * d..][..d];
                        for c in 0..d {
                            o[c] += wj / l * vr[c] as f64;
                        }
                    }
                }
            }
        }
        out
    }

    /// `x` rounded to the output dtype, to nearest even.
    fn round_out(x: f32, bf: bool) -> f32 {
        if bf {
            return bf16_val(bf16_bits(x));
        }
        if x == 0.0 {
            return x;
        }
        let e = ((((x.to_bits() >> 23) & 0xff) as i32 - 127).max(-14)) as f64;
        let quantum = (e - 10.0).exp2();
        ((x as f64 / quantum).round_ties_even() * quantum) as f32
    }

    fn cosine(a: &[f32], b: &[f64]) -> f64 {
        let (mut ab, mut aa, mut bb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b) {
            ab += x as f64 * y;
            aa += x as f64 * x as f64;
            bb += y * y;
        }
        ab / (aa.sqrt() * bb.sqrt())
    }

    /// Everything one call produced, plus its inputs as the kernels saw them.
    struct Run {
        q: Vec<f32>,
        k: Vec<f32>,
        v: Vec<f32>,
        out: Vec<f32>,
        quant: Quant,
    }

    /// Runs `ck_int8_sdpa_strided` on padded strided inputs (KV head 0 of every batch offset by a
    /// shared vector) and a scratch buffer of exactly `ck_int8_sdpa_scratch_bytes` filled with
    /// garbage; checks that the output's padding is untouched; returns the outputs and the
    /// quantized tensors read back from the scratch buffer.
    fn run_case(gpu: &Gpu, cs: &Case, seed: u32) -> Run {
        let Case {
            b,
            hq,
            hkv,
            lq,
            lk,
            d,
            bf,
        } = *cs;
        let ql = Lay::new(lq, hq, d, 8, 16);
        let kl = Lay::new(lk, hkv, d, 24, 0);
        let vl = Lay::new(lk, hkv, d, 40, 32);
        let ol = Lay::new(lq, hq, d, 16, 8);
        let qx = signed(b * lq * hq * d, seed, 2.0);
        let offset = signed(d, seed + 1, 2.0);
        let mut kx = signed(b * lk * hkv * d, seed + 2, 1.0);
        for (i, x) in kx.iter_mut().enumerate() {
            if i / d % hkv == 0 {
                *x += offset[i % d];
            }
        }
        let vx = signed(b * lk * hkv * d, seed + 3, 1.0);
        let (q, qbuf) = place(&qx, ql, [b, lq, hq, d], bf);
        let (k, kbuf) = place(&kx, kl, [b, lk, hkv, d], bf);
        let (v, vbuf) = place(&vx, vl, [b, lk, hkv, d], bf);
        let dq = gpu.upload(&qbuf);
        let dk = gpu.upload(&kbuf);
        let dv = gpu.upload(&vbuf);
        let o_len = ol.len(b, lq, hq, d);
        let dout = gpu.upload(&vec![NAN16; o_len]);
        let bytes = crate::ck_int8_sdpa_scratch_bytes(b, hq, lq, hkv, lk, d);
        let ws = gpu.upload(&vec![0x5au8; bytes]);
        unsafe {
            ck_int8_sdpa_strided(
                dq.ptr(),
                ql.sb,
                ql.ss,
                ql.sh,
                dk.ptr(),
                kl.sb,
                kl.ss,
                kl.sh,
                dv.ptr(),
                vl.sb,
                vl.ss,
                vl.sh,
                dout.ptr_mut(),
                ol.sb,
                ol.ss,
                ol.sh,
                ws.ptr_mut() as *mut u8,
                b,
                lq,
                lk,
                hq,
                hkv,
                d,
                if bf { BF16 } else { F16 },
                gpu.stream(),
            );
        }
        let raw = gpu.download(&dout);
        let mut out = vec![0.0f32; b * lq * hq * d];
        let mut written = vec![false; o_len];
        for bi in 0..b {
            for i in 0..lq {
                for h in 0..hq {
                    for c in 0..d {
                        let at = ol.at(bi, i, h, c);
                        written[at] = true;
                        out[((bi * lq + i) * hq + h) * d + c] = if bf {
                            bf16_val(raw[at])
                        } else {
                            f16_val(raw[at])
                        };
                    }
                }
            }
        }
        for (j, (&r, &w)) in raw.iter().zip(&written).enumerate() {
            assert!(w || r == NAN16, "{cs:?}: wrote output padding slot {j}");
        }
        let sc = scratch(b, hq, lq, hkv, lk, d);
        let mem = gpu.download(&ws);
        let i8s = |off: usize, n: usize| {
            mem[off..off + n]
                .iter()
                .map(|&x| x as i8)
                .collect::<Vec<_>>()
        };
        let f32s = |off: usize, n: usize| {
            mem[off..off + 4 * n]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect::<Vec<_>>()
        };
        let quant = Quant {
            q: i8s(sc.q, b * hq * lq * d),
            k: i8s(sc.k, b * hkv * lk * d),
            v: i8s(sc.v, b * hkv * d * sc.padded_lk),
            q_scale: f32s(
                sc.q_scale,
                b * hq * lq.div_ceil(128) * (128 / warp_q(d)) * 8,
            ),
            k_scale: f32s(sc.k_scale, b * hkv * lk.div_ceil(sc.cta_k) * 4),
            v_scale: f32s(sc.v_scale, b * hkv * d),
            anchors: f32s(sc.anchor, b * hkv)
                .iter()
                .map(|x| x.to_bits() as i32)
                .collect(),
        };
        Run {
            q,
            k,
            v,
            out,
            quant,
        }
    }

    fn assert_same<T: PartialEq + std::fmt::Debug + Copy>(what: &str, got: &[T], want: &[T]) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
        assert!(
            bad.is_empty(),
            "{what}: {} of {} differ, first at {}: got {:?}, want {:?}",
            bad.len(),
            got.len(),
            bad[0],
            got[bad[0]],
            want[bad[0]]
        );
    }

    fn check_quant(cs: &Case, r: &Run) {
        let want = host_quant(cs, &r.q, &r.k, &r.v);
        let what = format!("{cs:?}");
        assert_same(&format!("{what}: anchors"), &r.quant.anchors, &want.anchors);
        let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_same(
            &format!("{what}: q scales"),
            &bits(&r.quant.q_scale),
            &bits(&want.q_scale),
        );
        assert_same(&format!("{what}: q codes"), &r.quant.q, &want.q);
        assert_same(
            &format!("{what}: k scales"),
            &bits(&r.quant.k_scale),
            &bits(&want.k_scale),
        );
        assert_same(&format!("{what}: k codes"), &r.quant.k, &want.k);
        assert_same(
            &format!("{what}: v scales"),
            &bits(&r.quant.v_scale),
            &bits(&want.v_scale),
        );
        assert_same(&format!("{what}: v codes"), &r.quant.v, &want.v);
    }

    /// The quantizers against the host port of CUDA's: Q / K codes and scales and the anchor
    /// choice bit for bit, for every rotation (H4 at lk <= 256, H64 / signed H128 / H128 per half
    /// above), both K tiles, Q scale groups of 32 and 16 rows over several 128-row blocks, partial
    /// groups, a single key, anchored and unanchored KV heads, BF16 and FP16 inputs.
    #[test]
    fn test_xpu_sage_quantizers_match_cuda_port() {
        let Some(gpu) = Gpu::open() else { return };
        // These check the INT8 / sparse intermediates; without 16-wide DPAS the launchers run
        // exact attention instead.
        if !unsafe { super::runtime::stream_supports_xmx16(gpu.stream()) } {
            return;
        }
        #[rustfmt::skip]
        let cases = [
            Case { b: 2, hq: 2, hkv: 2, lq: 77, lk: 256, d: 64, bf: true },
            Case { b: 1, hq: 2, hkv: 2, lq: 300, lk: 257, d: 64, bf: false },
            Case { b: 1, hq: 4, hkv: 2, lq: 129, lk: 200, d: 128, bf: false },
            Case { b: 1, hq: 2, hkv: 2, lq: 260, lk: 1025, d: 128, bf: true },
            Case { b: 1, hq: 2, hkv: 2, lq: 41, lk: 999, d: 256, bf: true },
            Case { b: 1, hq: 2, hkv: 2, lq: 145, lk: 1300, d: 256, bf: false },
            Case { b: 1, hq: 3, hkv: 3, lq: 5, lk: 1, d: 128, bf: true },
        ];
        for (n, cs) in cases.iter().enumerate() {
            let r = run_case(&gpu, cs, 40 + 10 * n as u32);
            assert!(
                r.quant.anchors[0] >= 0,
                "{cs:?}: the offset KV head should be anchored"
            );
            if cs.lk > 1 && cs.hkv > 1 {
                assert_eq!(
                    r.quant.anchors[1], -1,
                    "{cs:?}: KV head 1 should not be anchored"
                );
            }
            check_quant(cs, &r);
        }
    }

    /// Full INT8 attention against the host port of CUDA's kernel run on the same INT8 tensors
    /// (within one output ulp, with at most 0.5% of outputs differing at all: an FP32 exp2 that
    /// differs in its last bit can round one probability to the neighbouring code), and against
    /// exact FP64 attention by cosine. Covers several query work-groups and Q scale blocks, both
    /// key tiles and lk past 1024, lengths that are not tile multiples, a single tile, GQA, head
    /// dimensions 64 / 128 / 256 and BF16 / FP16.
    #[test]
    fn test_xpu_sage_attention_matches_int8_port_and_exact() {
        let Some(gpu) = Gpu::open() else { return };
        // These check the INT8 / sparse intermediates; without 16-wide DPAS the launchers run
        // exact attention instead.
        if !unsafe { super::runtime::stream_supports_xmx16(gpu.stream()) } {
            return;
        }
        #[rustfmt::skip]
        let cases = [
            Case { b: 2, hq: 4, hkv: 2, lq: 300, lk: 150, d: 64, bf: true },
            Case { b: 1, hq: 2, hkv: 1, lq: 200, lk: 1500, d: 64, bf: false },
            Case { b: 1, hq: 3, hkv: 3, lq: 70, lk: 300, d: 128, bf: false },
            Case { b: 1, hq: 2, hkv: 1, lq: 40, lk: 60, d: 128, bf: true },
            Case { b: 1, hq: 2, hkv: 2, lq: 520, lk: 1100, d: 128, bf: true },
            Case { b: 1, hq: 2, hkv: 2, lq: 50, lk: 280, d: 256, bf: true },
            Case { b: 1, hq: 4, hkv: 2, lq: 140, lk: 1030, d: 256, bf: false },
        ];
        for (n, cs) in cases.iter().enumerate() {
            let r = run_case(&gpu, cs, 500 + 10 * n as u32);
            check_quant(cs, &r);
            let want = host_attn(cs, &r.quant);
            let what = format!("{cs:?}");
            let ulp = if cs.bf { 1.0 / 128.0 } else { 1.0 / 1024.0 };
            let out_max = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
            let mut differ = 0usize;
            for (i, (&g, &w)) in r.out.iter().zip(&want).enumerate() {
                let tol = ulp * w.abs() + out_max * ulp / 8.0;
                assert!(
                    (g - w).abs() <= tol,
                    "{what}: output {i}: got {g}, host INT8 port {w}"
                );
                differ += (g != round_out(w, cs.bf)) as usize;
            }
            assert!(
                differ * 200 <= r.out.len(),
                "{what}: {differ} of {} outputs differ from the INT8 port",
                r.out.len()
            );
            let exact = exact_attn(cs, &r.q, &r.k, &r.v);
            let cos = cosine(&r.out, &exact);
            eprintln!(
                "{what}: cosine vs exact {cos:.6}, {differ} outputs differ from the INT8 port"
            );
            assert!(cos >= 0.999, "{what}: cosine {cos} vs exact attention");
        }
    }
}
