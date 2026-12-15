//! Scaled dot-product attention over strided half-precision tensors.

use super::{bf, for_each_run, to_bf, Shared, SharedConst};
use std::ffi::c_void;

/// Query rows one tile holds: its scores against every key are one matrix product, small
/// enough to stay in a core's cache for a few thousand keys.
const QUERY_TILE: usize = 64;

#[inline(always)]
fn f16_to_f32(x: u16) -> f32 {
    half::f16::from_bits(x).to_f32()
}

#[inline(always)]
fn f32_to_f16(x: f32) -> u16 {
    half::f16::from_f32(x).to_bits()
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
    let (widen, narrow): (fn(u16) -> f32, fn(f32) -> u16) =
        if is_bf16 != 0 { (bf, to_bf) } else { (f16_to_f32, f32_to_f16) };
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

    // One task is a batch element's key-value head and the query heads that read it.
    for_each_run(b * hkv, 1, b * hq * sq * skv * d * 2, move |first, count| {
        let (q, k, v, out) = (q, k, v, out);
        let mut kf = vec![0f32; skv * d];
        let mut vf = vec![0f32; skv * d];
        let mut qf = vec![0f32; QUERY_TILE * d];
        let mut scores = vec![0f32; QUERY_TILE * skv];
        let mut of = vec![0f32; QUERY_TILE * d];
        for task in first..first + count {
            let (bi, hk) = (task / hkv, task % hkv);
            for j in 0..skv {
                let k_row = k.0.offset(at(k_stride_b, k_stride_s, k_stride_h, bi, j, hk));
                let v_row = v.0.offset(at(v_stride_b, v_stride_s, v_stride_h, bi, j, hk));
                for c in 0..d {
                    kf[j * d + c] = widen(*k_row.add(c));
                    vf[j * d + c] = widen(*v_row.add(c));
                }
            }
            for h in hk * groups..(hk + 1) * groups {
                let mut i0 = 0usize;
                while i0 < sq {
                    let rows = QUERY_TILE.min(sq - i0);
                    for r in 0..rows {
                        let q_row = q.0.offset(at(q_stride_b, q_stride_s, q_stride_h, bi, i0 + r, h));
                        for c in 0..d {
                            qf[r * d + c] = widen(*q_row.add(c)) * scale;
                        }
                    }
                    // scores[rows, skv] = qf[rows, d] @ kf[skv, d]^T
                    gemm::gemm(
                        rows,
                        skv,
                        d,
                        scores.as_mut_ptr(),
                        1,
                        skv as isize,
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
                        let row = &mut scores[r * skv..(r + 1) * skv];
                        let visible = if causal {
                            ((i0 + r + 1 + skv) as isize - sq as isize).clamp(0, skv as isize) as usize
                        } else {
                            skv
                        };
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
                    // of[rows, d] = scores[rows, skv] @ vf[skv, d]
                    gemm::gemm(
                        rows,
                        d,
                        skv,
                        of.as_mut_ptr(),
                        1,
                        d as isize,
                        false,
                        scores.as_ptr(),
                        1,
                        skv as isize,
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
                        let o_row = out.0.offset(at(o_stride_b, o_stride_s, o_stride_h, bi, i0 + r, h));
                        for c in 0..d {
                            *o_row.add(c) = narrow(of[r * d + c]);
                        }
                    }
                    i0 += rows;
                }
            }
        }
    });
    true
}

#[cfg(test)]
mod tests {
    use super::super::tests::{as_bf16, pattern};
    use super::*;

    /// Attention matches softmax written out, for grouped heads, a batch, more keys than
    /// queries, strides wider than the data, and both with and without the causal mask.
    #[test]
    fn attention_matches_softmax_written_out() {
        let (b, sq, skv, hq, hkv, d) = (2usize, 70usize, 75usize, 4usize, 2usize, 16usize);
        // Rows carry four elements of padding after their heads.
        let (qs, ks) = (hq * d + 4, hkv * d + 4);
        let q = as_bf16(&pattern(b * sq * qs, 71).iter().map(|v| v * 6.0).collect::<Vec<_>>());
        let k = as_bf16(&pattern(b * skv * ks, 72).iter().map(|v| v * 6.0).collect::<Vec<_>>());
        let v = as_bf16(&pattern(b * skv * ks, 73));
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
                    1,
                    i32::from(causal),
                    std::ptr::null_mut(),
                )
            };
            assert!(ran);
            for bi in 0..b {
                for i in 0..sq {
                    for h in 0..hq {
                        let g = h / (hq / hkv);
                        let visible = if causal { i + 1 + skv - sq } else { skv };
                        let scores: Vec<f64> = (0..visible)
                            .map(|j| {
                                (0..d)
                                    .map(|c| {
                                        bf(q[bi * sq * qs + i * qs + h * d + c]) as f64
                                            * bf(k[bi * skv * ks + j * ks + g * d + c]) as f64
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
                                        * bf(v[bi * skv * ks + j * ks + g * d + c]) as f64
                                })
                                .sum();
                            let got = bf(out[bi * sq * hq * d + i * hq * d + h * d + c]) as f64;
                            assert!(
                                (got - want).abs() < 5e-3,
                                "causal {causal} b {bi} i {i} h {h} c {c}: {got} vs {want}"
                            );
                        }
                    }
                }
            }
        }
    }
}
