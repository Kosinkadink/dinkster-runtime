//! Scaled dot-product attention over strided half-precision tensors.

use super::{bf, for_each_run, to_bf, Shared, SharedConst};
use half::f16;
use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use std::ffi::c_void;

/// Most query rows one tile holds: its scores against every key are one matrix product, small
/// enough to stay in a core's cache for a few thousand keys.
const QUERY_TILE: usize = 64;

/// Fewest query rows a tile holds while a head has that many: below this a tile's matrix
/// products are too small to pay for converting its keys and values.
const MIN_QUERY_TILE: usize = 8;

/// `src` as FP32: BF16 when `bf16`, else FP16.
#[inline]
fn widen_row(src: &[u16], dst: &mut [f32], bf16: bool) {
    if bf16 {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = bf(s);
        }
    } else {
        src.reinterpret_cast::<f16>().convert_to_f32_slice(dst);
    }
}

/// `src` rounded to BF16 when `bf16`, else to FP16.
#[inline]
fn narrow_row(src: &[f32], dst: &mut [u16], bf16: bool) {
    if bf16 {
        for (d, &s) in dst.iter_mut().zip(src) {
            *d = to_bf(s);
        }
    } else {
        dst.reinterpret_cast_mut::<f16>().convert_from_f32_slice(src);
    }
}

/// `out[b, i, h, :] = softmax_j(q[b, i, h, :] . k[b, j, g, :] / sqrt(head_dim)) v[b, j, g, :]`
/// with `g = h / (hq / hkv)`, and with `is_causal` over the keys `j <= i + skv - sq` only.
///
/// Element `(b, s, h, d)` of a tensor is `b * stride_b + s * stride_s + h * stride_h + d`
/// elements from its base. Elements are BF16 when `is_bf16 != 0`, else FP16. `out` must not
/// overlap an input. Returns `false`, having written nothing, for shapes it does not take.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_fa2_fwd(
    q: *const c_void,
    q_stride_b: i64,
    q_stride_s: i64,
    q_stride_h: i64,
    k: *const c_void,
    k_stride_b: i64,
    k_stride_s: i64,
    k_stride_h: i64,
    v: *const c_void,
    v_stride_b: i64,
    v_stride_s: i64,
    v_stride_h: i64,
    out: *mut c_void,
    o_stride_b: i64,
    o_stride_s: i64,
    o_stride_h: i64,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    is_bf16: i32,
    is_causal: i32,
    _stream: *mut c_void,
) -> bool {
    if b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || head_dim <= 0 || hq % hkv != 0 {
        return false;
    }
    let (b, sq, skv, hq, hkv, d) = (
        b as usize,
        sq as usize,
        skv as usize,
        hq as usize,
        hkv as usize,
        head_dim as usize,
    );
    let groups = hq / hkv;
    let bf16 = is_bf16 != 0;
    let scale = 1.0 / (d as f32).sqrt();
    let causal = is_causal != 0;
    let (q, k, v, out) = (
        SharedConst(q as *const u16),
        SharedConst(k as *const u16),
        SharedConst(v as *const u16),
        Shared(out as *mut u16),
    );
    let at = |sb: i64, ss: i64, sh: i64, bi: usize, s: usize, h: usize| -> isize {
        bi as isize * sb as isize + s as isize * ss as isize + h as isize * sh as isize
    };
    // The keys query row `i` attends to are the first this many.
    let visible_keys = move |i: usize| -> usize {
        if causal {
            ((i + 1 + skv) as isize - sq as isize).clamp(0, skv as isize) as usize
        } else {
            skv
        }
    };

    // One task is a tile of one query head's rows, sized so that every thread has two while
    // there are rows enough. Tasks run in order of batch element, head and row, so a thread's
    // run of them mostly reads one key-value head.
    let threads = dinkster_hal::cpu::num_threads();
    let tile = (b * hq * sq).div_ceil(2 * threads).clamp(MIN_QUERY_TILE, QUERY_TILE).min(sq);
    let tiles = sq.div_ceil(tile);
    for_each_run(b * hq * tiles, 1, b * hq * sq * skv * d * 2, move |first, count| {
        let (q, k, v, out) = (q, k, v, out);
        let mut kf = vec![0f32; skv * d];
        let mut vf = vec![0f32; skv * d];
        let mut qf = vec![0f32; tile * d];
        let mut scores = vec![0f32; tile * skv];
        let mut of = vec![0f32; tile * d];
        // `kf` and `vf` hold the first `converted.1` keys and values of key-value head
        // `converted.0`, numbered across the batch.
        let mut converted = (usize::MAX, 0usize);
        for task in first..first + count {
            let (bi, h, i0) = (task / (hq * tiles), task / tiles % hq, task % tiles * tile);
            let hk = h / groups;
            let rows = tile.min(sq - i0);
            let out_row = |r: usize| -> *mut u16 {
                out.0.offset(at(o_stride_b, o_stride_s, o_stride_h, bi, i0 + r, h))
            };
            // A causal row sees no fewer keys than the rows before it.
            let keys = visible_keys(i0 + rows - 1);
            if keys == 0 {
                for r in 0..rows {
                    std::slice::from_raw_parts_mut(out_row(r), d).fill(0);
                }
                continue;
            }
            if converted.0 != bi * hkv + hk {
                converted = (bi * hkv + hk, 0);
            }
            for j in converted.1..keys {
                let k_row = k.0.offset(at(k_stride_b, k_stride_s, k_stride_h, bi, j, hk));
                let v_row = v.0.offset(at(v_stride_b, v_stride_s, v_stride_h, bi, j, hk));
                widen_row(std::slice::from_raw_parts(k_row, d), &mut kf[j * d..(j + 1) * d], bf16);
                widen_row(std::slice::from_raw_parts(v_row, d), &mut vf[j * d..(j + 1) * d], bf16);
            }
            converted.1 = converted.1.max(keys);
            for r in 0..rows {
                let q_row = q.0.offset(at(q_stride_b, q_stride_s, q_stride_h, bi, i0 + r, h));
                let qf_row = &mut qf[r * d..(r + 1) * d];
                widen_row(std::slice::from_raw_parts(q_row, d), qf_row, bf16);
                for x in qf_row.iter_mut() {
                    *x *= scale;
                }
            }
            // scores[rows, keys] = qf[rows, d] @ kf[keys, d]^T
            gemm::gemm(
                rows,
                keys,
                d,
                scores.as_mut_ptr(),
                1,
                keys as isize,
                false,
                qf.as_ptr(),
                1,
                d as isize,
                kf.as_ptr(),
                d as isize,
                1,
                0.0,
                1.0,
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
            for r in 0..rows {
                let row = &mut scores[r * keys..(r + 1) * keys];
                let visible = visible_keys(i0 + r);
                let max = row[..visible].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut total = 0f32;
                for s in &mut row[..visible] {
                    *s = (*s - max).exp();
                    total += *s;
                }
                let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
                for s in &mut row[..visible] {
                    *s *= inv;
                }
                row[visible..].fill(0.0);
            }
            // of[rows, d] = scores[rows, keys] @ vf[keys, d]
            gemm::gemm(
                rows,
                d,
                keys,
                of.as_mut_ptr(),
                1,
                d as isize,
                false,
                scores.as_ptr(),
                1,
                keys as isize,
                vf.as_ptr(),
                1,
                d as isize,
                0.0,
                1.0,
                false,
                false,
                false,
                gemm::Parallelism::None,
            );
            for r in 0..rows {
                narrow_row(&of[r * d..(r + 1) * d], std::slice::from_raw_parts_mut(out_row(r), d), bf16);
            }
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, pattern};
    use super::*;

    /// Attention matches softmax written out, for grouped heads, a batch, more and fewer keys
    /// than queries, strides wider than the data, BF16 and FP16, and both with and without
    /// the causal mask, under which a row with no key to attend to comes out zero.
    #[test]
    fn attention_matches_softmax_written_out() {
        for (sq, skv, bf16) in [(70usize, 75usize, true), (75, 20, true), (70, 75, false)] {
            attention_case(sq, skv, bf16);
        }
    }

    fn attention_case(sq: usize, skv: usize, bf16: bool) {
        let (b, hq, hkv, d) = (2usize, 4usize, 2usize, 16usize);
        let encode = |v: &[f32]| -> Vec<u16> {
            if bf16 {
                as_bf16(v)
            } else {
                v.iter().map(|&x| f16::from_f32(x).to_bits()).collect()
            }
        };
        let decode = |x: u16| -> f64 {
            if bf16 {
                bf(x) as f64
            } else {
                f16::from_bits(x).to_f64()
            }
        };
        // Rows carry four elements of padding after their heads.
        let (qs, ks) = (hq * d + 4, hkv * d + 4);
        let q = encode(&pattern(b * sq * qs, 71).iter().map(|v| v * 6.0).collect::<Vec<_>>());
        let k = encode(&pattern(b * skv * ks, 72).iter().map(|v| v * 6.0).collect::<Vec<_>>());
        let v = encode(&pattern(b * skv * ks, 73));
        for causal in [false, true] {
            let mut out = vec![0u16; b * sq * hq * d];
            let ran = unsafe {
                dk_fa2_fwd(
                    q.as_ptr() as *const c_void,
                    (sq * qs) as i64,
                    qs as i64,
                    d as i64,
                    k.as_ptr() as *const c_void,
                    (skv * ks) as i64,
                    ks as i64,
                    d as i64,
                    v.as_ptr() as *const c_void,
                    (skv * ks) as i64,
                    ks as i64,
                    d as i64,
                    out.as_mut_ptr() as *mut c_void,
                    (sq * hq * d) as i64,
                    (hq * d) as i64,
                    d as i64,
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    d as i32,
                    i32::from(bf16),
                    i32::from(causal),
                    std::ptr::null_mut(),
                )
            };
            assert!(ran);
            for bi in 0..b {
                for i in 0..sq {
                    for h in 0..hq {
                        let g = h / (hq / hkv);
                        let visible = if causal { (i + 1 + skv).saturating_sub(sq) } else { skv };
                        let scores: Vec<f64> = (0..visible)
                            .map(|j| {
                                (0..d)
                                    .map(|c| {
                                        decode(q[bi * sq * qs + i * qs + h * d + c])
                                            * decode(k[bi * skv * ks + j * ks + g * d + c])
                                    })
                                    .sum::<f64>()
                                    / (d as f64).sqrt()
                            })
                            .collect();
                        let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                        let total: f64 = scores.iter().map(|s| (s - max).exp()).sum();
                        for c in 0..d {
                            let want: f64 = (0..visible)
                                .map(|j| {
                                    (scores[j] - max).exp() / total
                                        * decode(v[bi * skv * ks + j * ks + g * d + c])
                                })
                                .sum();
                            let got = decode(out[bi * sq * hq * d + i * hq * d + h * d + c]);
                            assert!(
                                (got - want).abs() < 5e-3,
                                "sq {sq} skv {skv} bf16 {bf16} causal {causal} b {bi} i {i} h {h} c {c}: {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
