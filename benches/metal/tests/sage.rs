//! INT8 SageAttention parity: the per-thread Q/K quantizer (K anchor, Hadamard rotations), the
//! per-channel V quantizer and the INT8 attention kernel against host ports of the CUDA kernels in
//! `cuda/ck/sage_attention/` (FP32 operations in CUDA order, with the FMAs nvcc contracts), and the
//! attention output against exact FP64 attention on the unquantized inputs.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null;

const F32: i32 = 0;
const F16: i32 = 1;
const BF16: i32 = 2;
const U8: i32 = 3;
const S_U8_OFFSET: f32 = 7.994_353_4;
const LOG2E: f32 = std::f32::consts::LOG2_E;

fn rnd(v: f32, dt: i32) -> f32 {
    match dt {
        F16 => rh(v),
        BF16 => rb(v),
        _ => v,
    }
}

fn upload(gpu: &Gpu, v: &[f32], dt: i32) -> Buf {
    match dt {
        F32 => gpu.f32s(v),
        F16 => gpu.u16s(&f16s(v)),
        U8 => gpu.bytes(&v.iter().map(|&x| x as u8).collect::<Vec<u8>>()),
        _ => gpu.u16s(&bf16s(v)),
    }
}

fn read_i8(b: &Buf, n: usize) -> Vec<i8> {
    b.read_u8(n).into_iter().map(|x| x as i8).collect()
}

/// cvt.rni.sat.s8.f32: nearest even, saturated, NaN to 0.
fn sat_i8(x: f32) -> i8 {
    if x.is_nan() {
        0
    } else {
        x.round_ties_even().clamp(-128.0, 127.0) as i8
    }
}

/// A [B, H, S, D] tensor stored with element strides for batch, head and sequence.
#[derive(Clone, Copy)]
struct Layout {
    sb: usize,
    sh: usize,
    sn: usize,
}

impl Layout {
    /// Sequence-major rows of `heads * d + pad` elements, as projections lay Q/K/V out.
    fn nhd(s: usize, heads: usize, d: usize, pad: usize) -> Self {
        let row = heads * d + pad;
        Self {
            sb: s * row,
            sh: d,
            sn: row,
        }
    }

    /// Contiguous head-major [B, H, S, D].
    fn hnd(s: usize, heads: usize, d: usize) -> Self {
        Self {
            sb: heads * s * d,
            sh: s * d,
            sn: d,
        }
    }

    fn at(&self, b: usize, h: usize, n: usize, c: usize) -> usize {
        b * self.sb + h * self.sh + n * self.sn + c
    }

    fn len(&self, batch: usize, heads: usize, s: usize, d: usize) -> usize {
        self.at(batch - 1, heads - 1, s - 1, d - 1) + 1
    }
}

/// Values for a strided tensor: rounded randoms (plus a per-(head, channel) offset) at every
/// element of the view, zero in the gaps.
fn fill(
    rng: &mut Rng,
    l: Layout,
    dims: [usize; 4],
    scale: f32,
    offset: &[f32],
    dt: i32,
) -> Vec<f32> {
    let [nb, nh, ns, nd] = dims;
    let mut v = vec![0.0f32; l.len(nb, nh, ns, nd)];
    for b in 0..nb {
        for h in 0..nh {
            for n in 0..ns {
                for c in 0..nd {
                    let off = if offset.is_empty() {
                        0.0
                    } else {
                        offset[h * nd + c]
                    };
                    v[l.at(b, h, n, c)] = rnd(rng.f32(scale) + off, dt);
                }
            }
        }
    }
    v
}

fn assert_i8_eq(what: &str, got: &[i8], want: &[i8]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    let bad = got.iter().zip(want).filter(|(g, w)| g != w).count();
    if let Some(i) = got.iter().zip(want).position(|(g, w)| g != w) {
        panic!(
            "{what}: {bad} codes differ, first at {i}: got {} want {}",
            got[i], want[i]
        );
    }
}

fn assert_f32_bits(what: &str, got: &[f32], want: &[f32]) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if let Some(i) = got
        .iter()
        .zip(want)
        .position(|(g, w)| g.to_bits() != w.to_bits())
    {
        panic!("{what}: element {i} got {} want {}", got[i], want[i]);
    }
}

// ---------------------------------------------------------------------------------------------
// Host port of quant_qk_int8.cu and quant_v_int8.cu
// ---------------------------------------------------------------------------------------------

const SIGNS: [u32; 4] = [0x1035_997b, 0x8087_f5ee, 0xee2e_4e1a, 0x7113_2418];

/// Rotates one row as a 32-lane warp does: lane l owns channels t * 128 + 4 l .. 4 l + 3 of each
/// 128-channel tile; H4 within a lane, then butterflies over lane bits in which the lane with the
/// bit set keeps `partner - own`. Returns the tiles' rotated values, zero past `c`.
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
                let shift = (l & 7) * 4;
                for (k, x) in lane.iter_mut().enumerate() {
                    let flip = ((signs >> (shift + k)) & 1) ^ 1;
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
            128 | 129 => (32, Some(0.176_776_695_296_636_9f32)),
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
    out
}

/// One warp's sum or max tree as `__shfl_down_sync` builds it; returns lane 0.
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

/// `detect_k_anchor` for one (batch, KV head): 128 threads striding the channels, a shuffle-down
/// tree per warp, the four warps summed in order; `9 x - sum` contracted to an FMA.
fn host_anchor(k: &[f32], l: Layout, b: usize, h: usize, lk: usize, c: usize) -> i32 {
    let rows: Vec<usize> = (0..9).map(|s| s * (lk - 1) / 8).collect();
    let smp = |s: usize, ch: usize| k[l.at(b, h, rows[s], ch)];
    let mut oe = vec![0.0f32; 128];
    let mut om = vec![0.0f32; 128];
    let mut cand = vec![[0.0f32; 9]; 128];
    for tid in 0..128 {
        for ch in (tid..c).step_by(128) {
            let mut sum = 0.0f32;
            for s in 0..9 {
                let x = smp(s, ch);
                oe[tid] = x.mul_add(x, oe[tid]);
                om[tid] = om[tid].max(x.abs());
                sum += x;
            }
            for (i, cd) in cand[tid].iter_mut().enumerate() {
                let dist = 9.0f32.mul_add(smp(i, ch), -sum);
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
        let mut dist = 0.0f32;
        for w in 0..4 {
            dist += warp(&col, w, false);
        }
        if dist < best_dist {
            best = i;
            best_dist = dist;
        }
    }
    let mut be = vec![0.0f32; 128];
    let mut bm = vec![0.0f32; 128];
    for tid in 0..128 {
        for ch in (tid..c).step_by(128) {
            let a = smp(best, ch);
            for s in 0..9 {
                let r = smp(s, ch) - a;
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

struct QkQuant {
    q: Vec<i8>,
    q_scale: Vec<f32>,
    k: Vec<i8>,
    k_scale: Vec<f32>,
    anchors: Vec<i32>,
}

/// Quantizes the rows of one scale group: absmax of the rotated rows, scale absmax / 127 + 1e-7,
/// codes rounded to nearest even from `x * (1 / scale)`.
fn quant_group(rows: &[(usize, Vec<f32>)], c: usize, out: &mut [i8], base: usize) -> f32 {
    let mx = rows
        .iter()
        .flat_map(|(_, v)| v.iter())
        .fold(0.0f32, |m, x| m.max(x.abs()));
    let sc = mx / 127.0 + 1e-7;
    let inv = 1.0 / sc;
    for (n, v) in rows {
        for ch in 0..c {
            out[base + n * c + ch] = sat_i8(v[ch] * inv);
        }
    }
    sc
}

/// Q / K per-thread quantization. Q groups: rows {block * WARPQ + g + 8 i}, scale index
/// block * 8 + g. K groups: keys {block * BLKK + 8 j + 2 g + p}, scale index block * 4 + g, after
/// subtracting the anchor key. Rotation: H4 for Lk <= 256, else H64 / signed H128 / H128 by C.
#[allow(clippy::too_many_arguments)]
fn host_quant_qk(
    q: &[f32],
    ql: Layout,
    k: &[f32],
    kl: Layout,
    b: usize,
    hq: usize,
    lq: usize,
    hkv: usize,
    lk: usize,
    c: usize,
    blkk: usize,
) -> QkQuant {
    let warpq = if c == 256 { 16 } else { 32 };
    let rot = match (lk <= 256, c) {
        (true, _) => 4,
        (false, 64) => 64,
        (false, 128) => 128,
        _ => 129,
    };
    let q_oblk = lq.div_ceil(128) * (128 / warpq);
    let k_oblk = lk.div_ceil(blkk);
    let mut out = QkQuant {
        q: vec![0; b * hq * lq * c],
        q_scale: vec![0.0; b * hq * q_oblk * 8],
        k: vec![0; b * hkv * lk * c],
        k_scale: vec![0.0; b * hkv * k_oblk * 4],
        anchors: vec![0; b * hkv],
    };
    for bi in 0..b {
        for h in 0..hq {
            for blk in 0..q_oblk {
                for slot in 0..8 {
                    let rows: Vec<(usize, Vec<f32>)> = (0..warpq / 8)
                        .map(|i| blk * warpq + slot + i * 8)
                        .filter(|&n| n < lq)
                        .map(|n| {
                            let row: Vec<f32> = (0..c).map(|ch| q[ql.at(bi, h, n, ch)]).collect();
                            (n, rotate_row(&row, c, rot))
                        })
                        .collect();
                    let base = (bi * hq + h) * lq * c;
                    out.q_scale[(bi * hq + h) * q_oblk * 8 + blk * 8 + slot] =
                        quant_group(&rows, c, &mut out.q, base);
                }
            }
        }
        for h in 0..hkv {
            let anchor = host_anchor(k, kl, bi, h, lk, c);
            out.anchors[bi * hkv + h] = anchor;
            for blk in 0..k_oblk {
                for slot in 0..4 {
                    let rows: Vec<(usize, Vec<f32>)> = (0..blkk / 8)
                        .flat_map(|j| [0, 1].map(|p| blk * blkk + j * 8 + slot * 2 + p))
                        .filter(|&n| n < lk)
                        .map(|n| {
                            let row: Vec<f32> = (0..c)
                                .map(|ch| {
                                    let bias = if anchor >= 0 {
                                        k[kl.at(bi, h, anchor as usize, ch)]
                                    } else {
                                        0.0
                                    };
                                    k[kl.at(bi, h, n, ch)] - bias
                                })
                                .collect();
                            (n, rotate_row(&row, c, rot))
                        })
                        .collect();
                    let base = (bi * hkv + h) * lk * c;
                    out.k_scale[(bi * hkv + h) * k_oblk * 4 + blk * 4 + slot] =
                        quant_group(&rows, c, &mut out.k, base);
                }
            }
        }
    }
    out
}

/// Position of key `n` in its 16-key group of the INT8 MMA V layout.
fn v_pos(n: usize) -> usize {
    let w = n & 15;
    (n & !15) | ((w & 1) | (((w >> 3) & 1) << 1) | (((w >> 1) & 1) << 2) | (((w >> 2) & 1) << 3))
}

/// `quant_v_int8_kernel`: scale max(absmax * (1 / 127), 1e-12) per channel, codes at permuted
/// positions of [B, H, D, padded_N], zero past N.
fn host_quant_v(
    v: &[f32],
    l: Layout,
    b: usize,
    h: usize,
    n: usize,
    d: usize,
    padded: usize,
) -> (Vec<i8>, Vec<f32>) {
    let mut out = vec![0i8; b * h * d * padded];
    let mut scale = vec![0.0f32; b * h * d];
    for bi in 0..b {
        for hi in 0..h {
            for c in 0..d {
                let mx = (0..n).fold(0.0f32, |m, s| m.max(v[l.at(bi, hi, s, c)].abs()));
                let sc = (mx * (1.0f32 / 127.0)).max(1e-12);
                let inv = 1.0 / sc;
                let row = ((bi * h + hi) * d + c) * padded;
                scale[(bi * h + hi) * d + c] = sc;
                for s in 0..n {
                    out[row + v_pos(s)] = sat_i8(v[l.at(bi, hi, s, c)] * inv);
                }
            }
        }
    }
    (out, scale)
}

/// Device Q / K quantization into fresh buffers: (Q codes, Q scales, K codes, K scales, anchors).
#[allow(clippy::too_many_arguments)]
unsafe fn dev_quant_qk(
    gpu: &Gpu,
    q: &Buf,
    ql: Layout,
    k: &Buf,
    kl: Layout,
    b: usize,
    hq: usize,
    lq: usize,
    hkv: usize,
    lk: usize,
    c: usize,
    blkk: usize,
    dt: i32,
) -> (Buf, Buf, Buf, Buf, Buf) {
    let warpq = if c == 256 { 16 } else { 32 };
    let q_oblk = lq.div_ceil(128) * (128 / warpq);
    let k_oblk = lk.div_ceil(blkk);
    // Garbage-filled outputs: every code and scale must be written.
    let junk = |n: usize| gpu.bytes(&vec![0x5au8; n]);
    let qi = junk(b * hq * lq * c);
    let qs = junk(b * hq * q_oblk * 8 * 4);
    let ki = junk(b * hkv * lk * c);
    let ks = junk(b * hkv * k_oblk * 4 * 4);
    let anc = junk(b * hkv * 4);
    kernels::launch_quant_qk_per_thread_int8(
        q.ptr(),
        qi.ptr(),
        qs.ptr(),
        k.ptr(),
        ki.ptr(),
        ks.ptr(),
        b as i32,
        hq as i32,
        lq as i32,
        hkv as i32,
        lk as i32,
        c as i32,
        128,
        warpq as i32,
        blkk as i32,
        blkk as i32,
        ql.sb as i64,
        ql.sh as i64,
        ql.sn as i64,
        kl.sb as i64,
        kl.sh as i64,
        kl.sn as i64,
        dt,
        anc.ptr(),
        gpu.stream(),
    );
    (qi, qs, ki, ks, anc)
}

struct QkCase {
    b: usize,
    hq: usize,
    hkv: usize,
    lq: usize,
    lk: usize,
    c: usize,
    blkk: usize,
    dt: i32,
    nhd: bool,
}

#[test]
fn quant_qk_matches_rotation_anchor_scales_and_codes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(2332);
    #[rustfmt::skip]
    let cases = [
        // H64 per half-warp (Lk > 256), query and key tails, GQA, padded sequence-major rows.
        QkCase { b: 2, hq: 4, hkv: 2, lq: 200, lk: 300, c: 64, blkk: 64, dt: BF16, nhd: true },
        // Signed H128 with BLKK 128, FP16, head-major.
        QkCase { b: 1, hq: 3, hkv: 3, lq: 130, lk: 389, c: 128, blkk: 128, dt: F16, nhd: false },
        // Per-lane H4 (Lk <= 256) with BLKK 64, FP32 input.
        QkCase { b: 1, hq: 2, hkv: 2, lq: 45, lk: 200, c: 128, blkk: 64, dt: F32, nhd: true },
        // head_dim 256: 16-row Q groups, H4 at Lk = 256 and the unsigned H128 per tile past it.
        QkCase { b: 1, hq: 2, hkv: 2, lq: 70, lk: 256, c: 256, blkk: 64, dt: BF16, nhd: true },
        QkCase { b: 2, hq: 4, hkv: 2, lq: 33, lk: 600, c: 256, blkk: 128, dt: BF16, nhd: false },
    ];
    for cs in &cases {
        let (ql, kl) = if cs.nhd {
            (
                Layout::nhd(cs.lq, cs.hq, cs.c, 8),
                Layout::nhd(cs.lk, cs.hkv, cs.c, 24),
            )
        } else {
            (
                Layout::hnd(cs.lq, cs.hq, cs.c),
                Layout::hnd(cs.lk, cs.hkv, cs.c),
            )
        };
        // KV head 0 carries a large per-channel offset, so the anchor shift pays off there; the
        // other heads are zero-mean and keep their original range.
        let offset: Vec<f32> = (0..cs.hkv * cs.c)
            .map(|i| {
                if i < cs.c {
                    3.0 + (i % 7) as f32 * 0.5
                } else {
                    0.0
                }
            })
            .collect();
        let qh = fill(&mut rng, ql, [cs.b, cs.hq, cs.lq, cs.c], 2.0, &[], cs.dt);
        let kh = fill(
            &mut rng,
            kl,
            [cs.b, cs.hkv, cs.lk, cs.c],
            1.0,
            &offset,
            cs.dt,
        );
        let want = host_quant_qk(
            &qh, ql, &kh, kl, cs.b, cs.hq, cs.lq, cs.hkv, cs.lk, cs.c, cs.blkk,
        );
        assert!(want.anchors[0] >= 0, "test data should anchor KV head 0");
        assert_eq!(want.anchors[1], -1, "test data should not anchor KV head 1");
        let qd = upload(&gpu, &qh, cs.dt);
        let kd = upload(&gpu, &kh, cs.dt);
        let (qi, qs, ki, ks, anc) = unsafe {
            dev_quant_qk(
                &gpu, &qd, ql, &kd, kl, cs.b, cs.hq, cs.lq, cs.hkv, cs.lk, cs.c, cs.blkk, cs.dt,
            )
        };
        gpu.sync();
        let what = format!("c={} lk={} blkk={} dt={}", cs.c, cs.lk, cs.blkk, cs.dt);
        assert_eq!(
            anc.read_i32(want.anchors.len()),
            want.anchors,
            "{what}: anchors"
        );
        let got_qs = qs.read_f32(want.q_scale.len());
        assert_f32_bits(&format!("{what}: q scales"), &got_qs, &want.q_scale);
        let got_ks = ks.read_f32(want.k_scale.len());
        assert_f32_bits(&format!("{what}: k scales"), &got_ks, &want.k_scale);
        assert_i8_eq(
            &format!("{what}: q codes"),
            &read_i8(&qi, want.q.len()),
            &want.q,
        );
        assert_i8_eq(
            &format!("{what}: k codes"),
            &read_i8(&ki, want.k.len()),
            &want.k,
        );
    }
}

#[test]
fn quant_v_matches_channel_scales_permuted_codes_and_padding() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(77);
    // (b, h, n, d, padded, dtype, sequence-major)
    let cases = [
        (2usize, 3usize, 77usize, 64usize, 128usize, F16, false),
        (1, 2, 300, 128, 384, BF16, true),
        (1, 1, 20, 24, 64, F32, true),
        (1, 2, 520, 256, 576, BF16, false),
    ];
    for &(b, h, n, d, padded, dt, nhd) in &cases {
        let l = if nhd {
            Layout::nhd(n, h, d, 16)
        } else {
            Layout::hnd(n, h, d)
        };
        let mut vh = fill(&mut rng, l, [b, h, n, d], 1.5, &[], dt);
        // One all-zero channel: its scale clamps to 1e-12.
        for s in 0..n {
            vh[l.at(0, 0, s, 5)] = 0.0;
        }
        let (want, want_sc) = host_quant_v(&vh, l, b, h, n, d, padded);
        let vd = upload(&gpu, &vh, dt);
        // Garbage-filled output: the zero padding must be written.
        let out = gpu.bytes(&vec![0x5au8; b * h * d * padded]);
        let sc = gpu.zeros(b * h * d * 4);
        unsafe {
            kernels::launch_quant_v_int8_kernel(
                vd.ptr(),
                out.ptr(),
                sc.ptr(),
                b as i32,
                h as i32,
                n as i32,
                d as i32,
                padded as i32,
                l.sb as i64,
                l.sh as i64,
                l.sn as i64,
                dt,
                gpu.stream(),
            );
        }
        gpu.sync();
        let what = format!("n={n} d={d} dt={dt}");
        let got_sc = sc.read_f32(want_sc.len());
        assert_f32_bits(&format!("{what}: scales"), &got_sc, &want_sc);
        assert_i8_eq(&format!("{what}: codes"), &read_i8(&out, want.len()), &want);
    }
}

// ---------------------------------------------------------------------------------------------
// Host port of qk_int_sv_i8_cuda.cuh
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Debug)]
enum Mask {
    None,
    /// Per (query, key) mask of the given dtype code (3 = uint8 keep flags).
    Full(i32),
    /// Per-key mask (query stride 0) of the given dtype code.
    Key(i32),
    /// Prepared FP32 bias rows with per-128-key tile constants.
    Prepared,
}

/// A mask as host biases for every (batch, head, query, key) (-inf = masked) plus the device
/// buffer and launcher arguments. `tile_bias` is the prepared per-tile constants, identical for
/// every (batch, head) row by construction.
struct MaskData {
    bias: Vec<f64>,
    buf: Option<Buf>,
    tile_off: usize,
    strides: [i64; 4],
    dtype: i32,
    tile_bias: Vec<f32>,
}

/// The CUDA kernel's integer attention: per-thread K scales over the four column groups
/// (key % 8) / 2, the path each tile takes (fused unmasked tile, final tile, pre-scaled custom
/// mask, prepared bias), probabilities rounded to unsigned INT8, exact INT32 P V partials and FP32
/// denominators accumulated per 16-key block and group, then summed across the groups.
struct IntAttn<'a> {
    q: &'a [i8],
    k: &'a [i8],
    v: &'a [i8],
    q_scale: &'a [f32],
    k_scale: &'a [f32],
    v_scale: &'a [f32],
    b: usize,
    hq: usize,
    hkv: usize,
    lq: usize,
    lk: usize,
    d: usize,
    ck: usize,
    padded: usize,
    mask: Mask,
    out_f16: bool,
}

impl IntAttn<'_> {
    fn run(&self, md: &MaskData) -> Vec<f32> {
        let (d, ck) = (self.d, self.ck);
        let tiles = self.lk.div_ceil(ck);
        let qwq = if d == 256 { 16 } else { 32 };
        let q_groups = self.lq.div_ceil(128) * (128 / qwq);
        let orig = (1.0 / (d as f32).sqrt()) * LOG2E;
        let grp = |i: usize| (i % 8) / 2;
        let mut out = vec![0.0f32; self.b * self.hq * self.lq * d];
        for b in 0..self.b {
            for h in 0..self.hq {
                let hk = h / (self.hq / self.hkv);
                for row in 0..self.lq {
                    let qsc =
                        self.q_scale[((b * self.hq + h) * q_groups + row / qwq) * 8 + row % 8];
                    let qrow = &self.q[((b * self.hq + h) * self.lq + row) * d..][..d];
                    let bias = |c: usize| {
                        if c < self.lk {
                            md.bias[((b * self.hq + h) * self.lq + row) * self.lk + c]
                        } else {
                            f64::NEG_INFINITY
                        }
                    };
                    let mut m = -50000.0f32;
                    let mut dg = [1.0f32; 4];
                    let mut acc = vec![0.0f32; d];
                    let mut valid = false;
                    for t in 0..tiles {
                        let kv0 = t * ck;
                        let last = t + 1 == tiles;
                        let raw: Vec<f32> = (kv0..kv0 + ck)
                            .map(|c| {
                                if c >= self.lk {
                                    return 0.0;
                                }
                                let krow = &self.k[((b * self.hkv + hk) * self.lk + c) * d..][..d];
                                let dot: i32 = qrow
                                    .iter()
                                    .zip(krow)
                                    .map(|(&x, &y)| x as i32 * y as i32)
                                    .sum();
                                dot as f32
                            })
                            .collect();
                        let sm: Vec<f32> = (0..4)
                            .map(|g| {
                                orig * (qsc
                                    * self.k_scale[((b * self.hkv + hk) * tiles + t) * 4 + g])
                            })
                            .collect();
                        let mut x = raw.clone();
                        let mut a = sm.clone();
                        let mut tb = 0.0f32;
                        let mut m_init = f32::NEG_INFINITY;
                        let mut rounded = true;
                        match self.mask {
                            Mask::None => {
                                if last {
                                    m_init = -1.0e30;
                                    rounded = false;
                                    for (i, xi) in x.iter_mut().enumerate() {
                                        if kv0 + i >= self.lk {
                                            *xi = -1.0e30;
                                        }
                                    }
                                }
                            }
                            Mask::Full(_) | Mask::Key(_) => {
                                a = vec![1.0; 4];
                                m_init = -50000.0;
                                rounded = false;
                                for (i, xi) in x.iter_mut().enumerate() {
                                    let bv = bias(kv0 + i);
                                    let keep = bv.is_finite();
                                    valid |= keep;
                                    let scaled = raw[i] * sm[grp(i)];
                                    *xi = if keep {
                                        scaled.mul_add(1.0, bv as f32 * LOG2E)
                                    } else {
                                        -50000.0
                                    };
                                }
                            }
                            Mask::Prepared => {
                                let tile = md.tile_bias[kv0 / 128];
                                if d == 128 && !last && tile.is_finite() {
                                    tb = tile * LOG2E;
                                } else {
                                    a = vec![1.0; 4];
                                    m_init = -50000.0;
                                    for (i, xi) in x.iter_mut().enumerate() {
                                        *xi = raw[i]
                                            .mul_add(sm[grp(i)], bias(kv0 + i) as f32 * LOG2E);
                                    }
                                }
                            }
                        }
                        let tile_m = (0..4)
                            .map(|g| {
                                let mx = (0..ck)
                                    .filter(|&i| grp(i) == g)
                                    .fold(m_init, |mx, i| mx.max(x[i]));
                                mx.mul_add(a[g], -S_U8_OFFSET) + tb
                            })
                            .fold(f32::NEG_INFINITY, f32::max);
                        let m_prev = m;
                        m = m_prev.max(tile_m);
                        let smaller = (-(m_prev - tile_m).abs()).exp2();
                        let o_scale = if m_prev < tile_m { smaller } else { 1.0 };
                        let ts = if tile_m < m_prev { smaller } else { 1.0 };
                        for dv in dg.iter_mut() {
                            *dv *= o_scale;
                        }
                        for o in acc.iter_mut() {
                            *o *= o_scale;
                        }
                        let p: Vec<f32> = (0..ck)
                            .map(|i| x[i].mul_add(a[grp(i)], tb - tile_m).exp2())
                            .collect();
                        let u: Vec<f32> = p
                            .iter()
                            .map(|&v| {
                                if v.is_nan() {
                                    0.0
                                } else {
                                    v.round_ties_even().clamp(0.0, 255.0)
                                }
                            })
                            .collect();
                        let src = if rounded { &u } else { &p };
                        for blk in 0..ck / 16 {
                            for (g, dv) in dg.iter_mut().enumerate() {
                                let c0 = blk * 16 + 2 * g;
                                let sum = (src[c0] + src[c0 + 1]) + (src[c0 + 8] + src[c0 + 9]);
                                *dv = sum.mul_add(ts, *dv);
                            }
                        }
                        let vbase = (b * self.hkv + hk) * d;
                        for (dd, o) in acc.iter_mut().enumerate() {
                            let vrow = &self.v[(vbase + dd) * self.padded..];
                            let part: i32 = (0..ck)
                                .map(|i| u[i] as i32 * vrow[v_pos(kv0 + i)] as i32)
                                .sum();
                            *o = (part as f32).mul_add(ts, *o);
                        }
                    }
                    let rcp = 1.0 / ((dg[0] + dg[1]) + (dg[2] + dg[3]));
                    let zero = matches!(self.mask, Mask::Full(_) | Mask::Key(_)) && !valid;
                    let o = ((b * self.hq + h) * self.lq + row) * d;
                    for dd in 0..d {
                        let e = if zero { 0.0 } else { acc[dd] * rcp };
                        let e = e * self.v_scale[(b * self.hkv + hk) * d + dd];
                        out[o + dd] = if self.out_f16 { rh(e) } else { rb(e) };
                    }
                }
            }
        }
        out
    }
}

/// Exact attention in FP64 with additive biases (-inf masked); rows with every key masked are 0.
#[allow(clippy::too_many_arguments)]
fn exact_attn(
    q: &[f32],
    ql: Layout,
    k: &[f32],
    kl: Layout,
    v: &[f32],
    bias: &[f64],
    dims: [usize; 6],
) -> Vec<f32> {
    let [b, hq, hkv, lq, lk, d] = dims;
    let scale = 1.0 / (d as f64).sqrt();
    let mut out = vec![0.0f32; b * hq * lq * d];
    for bi in 0..b {
        for h in 0..hq {
            let hk = h / (hq / hkv);
            for i in 0..lq {
                let s: Vec<f64> = (0..lk)
                    .map(|j| {
                        let bb = if bias.is_empty() {
                            0.0
                        } else {
                            bias[((bi * hq + h) * lq + i) * lk + j]
                        };
                        let dot: f64 = (0..d)
                            .map(|e| q[ql.at(bi, h, i, e)] as f64 * k[kl.at(bi, hk, j, e)] as f64)
                            .sum();
                        dot * scale + bb
                    })
                    .collect();
                let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                if m == f64::NEG_INFINITY {
                    continue;
                }
                let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                let l: f64 = w.iter().sum();
                let o = ((bi * hq + h) * lq + i) * d;
                for e in 0..d {
                    let num: f64 = (0..lk).map(|j| w[j] * v[kl.at(bi, hk, j, e)] as f64).sum();
                    out[o + e] = (num / l) as f32;
                }
            }
        }
    }
    out
}

/// PSNR in dB of `got` against `want`, with the peak |want| as the signal.
fn psnr(got: &[f32], want: &[f32]) -> f64 {
    let peak = want.iter().fold(0.0f64, |m, &x| m.max(x.abs() as f64));
    let mse = got
        .iter()
        .zip(want)
        .map(|(&g, &w)| (g as f64 - w as f64).powi(2))
        .sum::<f64>()
        / got.len() as f64;
    10.0 * (peak * peak / mse.max(1e-300)).log10()
}

struct AttnCase {
    b: usize,
    hq: usize,
    hkv: usize,
    lq: usize,
    lk: usize,
    d: usize,
    ck: usize,
    dt: i32,
    mask: Mask,
}

fn as_bias(x: f32, dt: i32) -> f64 {
    if dt == U8 {
        if x != 0.0 {
            0.0
        } else {
            f64::NEG_INFINITY
        }
    } else {
        x as f64
    }
}

/// Builds the case's mask on the host and the device.
fn make_mask(gpu: &Gpu, rng: &mut Rng, cs: &AttnCase) -> MaskData {
    let (b, hq, lq, lk) = (cs.b, cs.hq, cs.lq, cs.lk);
    let mut bias = vec![0.0f64; b * hq * lq * lk];
    // A masked entry one time in `every`, else a random bias (or keep flag).
    let mut value = |every: u32, dt: i32| {
        let masked = rng.next_u32() % every == 0;
        match (masked, dt) {
            (true, U8) => 0.0,
            (false, U8) => 1.0,
            (true, _) => f32::NEG_INFINITY,
            (false, _) => rnd(rng.f32(2.0), dt),
        }
    };
    match cs.mask {
        Mask::None => MaskData {
            bias: Vec::new(),
            buf: None,
            tile_off: 0,
            strides: [0; 4],
            dtype: 0,
            tile_bias: Vec::new(),
        },
        Mask::Full(dt) => {
            // [B, Hq, Lq, Lk]: random biases, scattered masked keys, and query 3 of (batch 0,
            // head 1) fully masked.
            let mut vals = vec![0.0f32; b * hq * lq * lk];
            for (i, x) in vals.iter_mut().enumerate() {
                *x = value(8, dt);
                if i / lk == lq + 3 {
                    *x = if dt == U8 { 0.0 } else { f32::NEG_INFINITY };
                }
            }
            for (bb, &x) in bias.iter_mut().zip(&vals) {
                *bb = as_bias(x, dt);
            }
            MaskData {
                bias,
                buf: Some(upload(gpu, &vals, dt)),
                tile_off: 0,
                strides: [(hq * lq * lk) as i64, (lq * lk) as i64, lk as i64, 1],
                dtype: dt,
                tile_bias: Vec::new(),
            }
        }
        Mask::Key(dt) => {
            // [B, Hq, Lk + 5] rows; head 1 of batch 0 masks every key.
            let row = lk + 5;
            let mut vals = vec![0.0f32; b * hq * row];
            for bi in 0..b {
                for h in 0..hq {
                    for j in 0..lk {
                        let mut x = value(4, dt);
                        if bi == 0 && h == 1 {
                            x = if dt == U8 { 0.0 } else { f32::NEG_INFINITY };
                        }
                        vals[(bi * hq + h) * row + j] = x;
                        for i in 0..lq {
                            bias[((bi * hq + h) * lq + i) * lk + j] = as_bias(x, dt);
                        }
                    }
                }
            }
            MaskData {
                bias,
                buf: Some(upload(gpu, &vals, dt)),
                tile_off: 0,
                strides: [(hq * row) as i64, row as i64, 0, 1],
                dtype: dt,
                tile_bias: Vec::new(),
            }
        }
        Mask::Prepared => {
            // One packed row per (batch, head), laid out as `launch_sage_prepare_key_mask` writes
            // it: tiles * 128 biases (-inf past Lk), then one value per 128-key tile (its
            // constant bias, or NaN when it varies). Tile 0 is a constant 0.5, tile 1 fully
            // masked, the rest random with masked keys.
            let tiles = lk.div_ceil(128);
            let width = (tiles * 129).div_ceil(4) * 4;
            let mut packed = vec![0.0f32; b * hq * width];
            for bi in 0..b {
                for h in 0..hq {
                    let base = (bi * hq + h) * width;
                    for j in 0..tiles * 128 {
                        let x = match j {
                            _ if j >= lk => f32::NEG_INFINITY,
                            0..=127 => 0.5,
                            128..=255 => f32::NEG_INFINITY,
                            _ => value(5, F32),
                        };
                        packed[base + j] = x;
                        if j < lk {
                            for i in 0..lq {
                                bias[((bi * hq + h) * lq + i) * lk + j] = x as f64;
                            }
                        }
                    }
                    for t in 0..tiles {
                        let vals = &packed[base + t * 128..base + t * 128 + 128];
                        let lo = vals.iter().cloned().fold(f32::INFINITY, f32::min);
                        let hi = vals.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                        packed[base + tiles * 128 + t] = if lo == hi { hi } else { f32::NAN };
                    }
                }
            }
            let tile_bias = packed[tiles * 128..tiles * 129].to_vec();
            MaskData {
                bias,
                buf: Some(gpu.f32s(&packed)),
                tile_off: tiles * 128 * 4,
                strides: [(hq * width) as i64, width as i64, 0, 1],
                dtype: F32,
                tile_bias,
            }
        }
    }
}

#[test]
fn sage_attn_matches_int8_port_and_exact_attention() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(9001);
    #[rustfmt::skip]
    let cases = [
        // Two full 64-key tiles plus a tail, GQA, BF16 inputs and output.
        AttnCase { b: 2, hq: 4, hkv: 2, lq: 100, lk: 150, d: 64, ck: 64, dt: BF16, mask: Mask::None },
        // 128-key tiles with rotated (Lk > 256) quantization, FP16.
        AttnCase { b: 1, hq: 3, hkv: 3, lq: 70, lk: 300, d: 128, ck: 128, dt: F16, mask: Mask::None },
        // A single (final) tile.
        AttnCase { b: 1, hq: 2, hkv: 1, lq: 40, lk: 60, d: 128, ck: 64, dt: BF16, mask: Mask::None },
        // Several 128-row Q scale blocks and 128-key tiles past 1024 keys, with partial last blocks
        // on both sides (300 = 2 * 128 + 44 rows, 1100 = 8 * 128 + 76 keys), as at Wan's 4680.
        AttnCase { b: 1, hq: 2, hkv: 1, lq: 300, lk: 1100, d: 128, ck: 128, dt: BF16, mask: Mask::None },
        AttnCase { b: 1, hq: 2, hkv: 2, lq: 50, lk: 280, d: 256, ck: 128, dt: BF16, mask: Mask::None },
        AttnCase { b: 1, hq: 2, hkv: 1, lq: 33, lk: 130, d: 256, ck: 64, dt: F16, mask: Mask::None },
        // Per (query, key) masks: BF16 biases and boolean keep flags, each with a fully masked row.
        AttnCase { b: 1, hq: 2, hkv: 1, lq: 60, lk: 140, d: 64, ck: 64, dt: BF16, mask: Mask::Full(BF16) },
        AttnCase { b: 1, hq: 2, hkv: 2, lq: 37, lk: 100, d: 128, ck: 64, dt: F16, mask: Mask::Full(U8) },
        // Per-key masks (query stride 0): FP32 biases and boolean flags, with a fully masked head.
        AttnCase { b: 2, hq: 2, hkv: 1, lq: 45, lk: 90, d: 128, ck: 64, dt: BF16, mask: Mask::Key(F32) },
        AttnCase { b: 1, hq: 2, hkv: 2, lq: 30, lk: 200, d: 256, ck: 64, dt: BF16, mask: Mask::Key(U8) },
        // Prepared key bias rows: a constant tile, a masked tile, varying tiles.
        AttnCase { b: 1, hq: 2, hkv: 1, lq: 40, lk: 434, d: 128, ck: 128, dt: BF16, mask: Mask::Prepared },
        AttnCase { b: 1, hq: 2, hkv: 2, lq: 40, lk: 300, d: 64, ck: 64, dt: F16, mask: Mask::Prepared },
    ];
    for cs in &cases {
        let (b, hq, hkv, lq, lk, d, ck) = (cs.b, cs.hq, cs.hkv, cs.lq, cs.lk, cs.d, cs.ck);
        let padded = lk.div_ceil(ck) * ck;
        let ql = Layout::nhd(lq, hq, d, 16);
        let kl = Layout::nhd(lk, hkv, d, 16);
        let qh = fill(&mut rng, ql, [b, hq, lq, d], 2.0, &[], cs.dt);
        let kh = fill(&mut rng, kl, [b, hkv, lk, d], 2.0, &[], cs.dt);
        let vh = fill(&mut rng, kl, [b, hkv, lk, d], 1.0, &[], cs.dt);
        let md = make_mask(&gpu, &mut rng, cs);
        let qd = upload(&gpu, &qh, cs.dt);
        let kd = upload(&gpu, &kh, cs.dt);
        let vd = upload(&gpu, &vh, cs.dt);
        let (qi, qs, ki, ks, _anchors) =
            unsafe { dev_quant_qk(&gpu, &qd, ql, &kd, kl, b, hq, lq, hkv, lk, d, ck, cs.dt) };
        let vi = gpu.zeros(b * hkv * d * padded);
        let vs = gpu.zeros(b * hkv * d * 4);
        // Output rows of Hq * d + 8 elements, so the store must honor the sequence stride.
        let ol = Layout::nhd(lq, hq, d, 8);
        let out = gpu.zeros(ol.len(b, hq, lq, d) * 2);
        let out_f16 = cs.dt == F16;
        let mask_ptr: *const c_void = md.buf.as_ref().map_or(null(), |m| m.ptr());
        let tile_ptr: *const f32 = match cs.mask {
            Mask::Prepared => md.buf.as_ref().unwrap().at(md.tile_off) as *const f32,
            _ => null(),
        };
        unsafe {
            kernels::launch_quant_v_int8_kernel(
                vd.ptr(),
                vi.ptr(),
                vs.ptr(),
                b as i32,
                hkv as i32,
                lk as i32,
                d as i32,
                padded as i32,
                kl.sb as i64,
                kl.sh as i64,
                kl.sn as i64,
                cs.dt,
                gpu.stream(),
            );
            kernels::launch_sage_attn_kernel(
                qi.ptr(),
                ki.ptr(),
                vi.ptr(),
                out.ptr(),
                qs.ptr(),
                ks.ptr(),
                vs.ptr(),
                mask_ptr,
                md.strides[0],
                md.strides[1],
                md.strides[2],
                md.strides[3],
                md.dtype,
                ck as i32,
                b as i32,
                lq as i32,
                lk as i32,
                hq as i32,
                hkv as i32,
                d as i32,
                (hq * lq * d) as i64,
                d as i32,
                (lq * d) as i64,
                (hkv * lk * d) as i64,
                d as i32,
                (lk * d) as i64,
                (hkv * d * padded) as i64,
                (d * padded) as i64,
                padded as i32,
                ol.sb as i64,
                ol.sn as i32,
                ol.sh as i64,
                1.0 / (d as f32).sqrt(),
                if out_f16 { F16 } else { BF16 },
                gpu.stream(),
                tile_ptr,
            );
        }
        gpu.sync();
        let n_out = ol.len(b, hq, lq, d);
        let raw = if out_f16 {
            out.read_f16(n_out)
        } else {
            out.read_bf16(n_out)
        };
        let mut got = vec![0.0f32; b * hq * lq * d];
        for bi in 0..b {
            for h in 0..hq {
                for i in 0..lq {
                    for e in 0..d {
                        got[((bi * hq + h) * lq + i) * d + e] = raw[ol.at(bi, h, i, e)];
                    }
                }
            }
        }
        let qwq = if d == 256 { 16 } else { 32 };
        let qi_h = read_i8(&qi, b * hq * lq * d);
        let ki_h = read_i8(&ki, b * hkv * lk * d);
        let vi_h = read_i8(&vi, b * hkv * d * padded);
        let qs_h = qs.read_f32(b * hq * lq.div_ceil(128) * (128 / qwq) * 8);
        let ks_h = ks.read_f32(b * hkv * lk.div_ceil(ck) * 4);
        let vs_h = vs.read_f32(b * hkv * d);
        let port = IntAttn {
            q: &qi_h,
            k: &ki_h,
            v: &vi_h,
            q_scale: &qs_h,
            k_scale: &ks_h,
            v_scale: &vs_h,
            b,
            hq,
            hkv,
            lq,
            lk,
            d,
            ck,
            padded,
            mask: cs.mask,
            out_f16,
        };
        let want = port.run(&md);
        let what = format!("d={d} ck={ck} lq={lq} lk={lk} mask={:?}", cs.mask);
        // One output ulp covers a probability that rounds to the other INT8 code where FP32 exp2
        // differs in its last bit; such flips stay rare. A flip moves every channel of its row by
        // about the same amount, so outputs near zero get an absolute allowance tied to the
        // output magnitude instead.
        let ulp = if out_f16 { 1.0 / 1024.0 } else { 1.0 / 128.0 };
        let differ = got.iter().zip(&want).filter(|(g, w)| g != w).count();
        let out_max = want.iter().fold(0.0f32, |m, x| m.max(x.abs()));
        assert_close(
            &format!("{what}: vs INT8 port"),
            &got,
            &want,
            out_max * ulp / 8.0,
            ulp,
        );
        assert!(
            differ * 200 <= got.len(),
            "{what}: {differ} of {} outputs differ from the INT8 port",
            got.len()
        );
        let exact = exact_attn(&qh, ql, &kh, kl, &vh, &md.bias, [b, hq, hkv, lq, lk, d]);
        let cos = cosine(&got, &exact);
        eprintln!(
            "{what}: cosine {cos:.6}, PSNR {:.1} dB, {differ} outputs differ from the INT8 port",
            psnr(&got, &exact)
        );
        assert!(cos >= 0.999, "{what}: cosine {cos} vs exact attention");
    }
}
