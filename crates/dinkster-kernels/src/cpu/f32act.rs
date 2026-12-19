//! Kernels of the language model paths that keep their activations in FP32: the residual
//! stream and every value a layer passes on are FP32, and the weights stay as the checkpoint
//! stores them. A 16-bit value is widened exactly; nothing is rounded between operations.

use super::{bf, for_each_run, gelu_tanh, silu, to_bf, Shared, SharedConst};
use half::f16;
use std::ffi::c_void;

/// The input of a matrix product over FP32 activations: each row's prologue (`act_mode` `0`
/// none, `1` tanh GELU, `2` SwiGLU of `[gate | up]`, `3` RMSNorm with the BF16 weight
/// `rms_w_bf16`), then an optional BF16 scale per column. Written as FP32 to `out_f32` and as
/// two BF16 values whose sum is the FP32 value to 16 significant bits to `hi_bf16` and
/// `lo_bf16`; `out_f32`, the pair or `lo_bf16` alone may be null, and `hi_bf16` alone is the value
/// rounded to BF16. `x` has `2 * k` columns for SwiGLU, else `k`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_act_f32_split(
    x: *const f32,
    rms_w_bf16: *const c_void,
    col_scale_bf16: *const c_void,
    out_f32: *mut f32,
    hi_bf16: *mut c_void,
    lo_bf16: *mut c_void,
    rows: i64,
    k: i64,
    act_mode: i32,
    rms_eps: f32,
    _stream: *mut c_void,
) {
    if rows <= 0 || k <= 0 {
        return;
    }
    let (rows, k) = (rows as usize, k as usize);
    let in_cols = if act_mode == 2 { 2 * k } else { k };
    let (x, w, scale) = (
        SharedConst(x),
        SharedConst(rms_w_bf16 as *const u16),
        SharedConst(col_scale_bf16 as *const u16),
    );
    let (out, hi, lo) = (Shared(out_f32), Shared(hi_bf16 as *mut u16), Shared(lo_bf16 as *mut u16));
    // An `exp` or `tanh` per element is worth about eight multiply-adds.
    let work = rows * k * if act_mode == 1 || act_mode == 2 { 8 } else { 2 };
    for_each_run(rows, 1, work, move |first, count| {
        let (x, w, scale, out, hi, lo) = (x, w, scale, out, hi, lo);
        let mut row = vec![0f32; k];
        for r in first..first + count {
            let x_row = std::slice::from_raw_parts(x.0.add(r * in_cols), in_cols);
            match act_mode {
                3 => {
                    let mut sum_sq = 0f32;
                    for &v in &x_row[..k] {
                        sum_sq += v * v;
                    }
                    let inv_rms = 1.0 / (sum_sq / k as f32 + rms_eps).sqrt();
                    for (d, (o, &v)) in row.iter_mut().zip(x_row).enumerate() {
                        let wv = if w.0.is_null() { 1.0 } else { bf(*w.0.add(d)) };
                        *o = v * inv_rms * wv;
                    }
                }
                2 => {
                    for (d, o) in row.iter_mut().enumerate() {
                        *o = silu(x_row[d]) * x_row[k + d];
                    }
                }
                1 => {
                    for (o, &v) in row.iter_mut().zip(x_row) {
                        *o = gelu_tanh(v);
                    }
                }
                _ => row.copy_from_slice(&x_row[..k]),
            }
            if !scale.0.is_null() {
                for (d, o) in row.iter_mut().enumerate() {
                    *o *= bf(*scale.0.add(d));
                }
            }
            // The row was read whole above, so `out_f32` may be `x` when the widths agree.
            if !out.0.is_null() {
                std::ptr::copy_nonoverlapping(row.as_ptr(), out.0.add(r * k), k);
            }
            if !hi.0.is_null() {
                for (d, &v) in row.iter().enumerate() {
                    let h = to_bf(v);
                    *hi.0.add(r * k + d) = h;
                    if !lo.0.is_null() {
                        *lo.0.add(r * k + d) = to_bf(v - bf(h));
                    }
                }
            }
        }
    });
}

/// `dk_qk_rms_rope_split_half_bf16` over FP32 queries and keys, with the norm weights in BF16
/// as the checkpoint stores them. Nothing is rounded.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_qk_rms_rope_split_half_f32_w16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    _stream: *mut c_void,
) {
    if seq_len <= 0 || head_dim <= 0 || head_dim > 512 {
        return;
    }
    let (seq_len, head_dim) = (seq_len as usize, head_dim as usize);
    let pairs = (rot_dim.max(0) as usize) / 2;
    let bump = if add_one != 0 { 1.0f32 } else { 0.0 };
    let (q, k) = (Shared(q_base as *mut f32), Shared(k_base as *mut f32));
    let (qw, kw) = (SharedConst(q_norm_w as *const u16), SharedConst(k_norm_w as *const u16));
    let (cos, sin) = (SharedConst(cos_table), SharedConst(sin_table));
    let heads = (h_q.max(0) + h_k.max(0)) as usize;
    for_each_run(seq_len, 1, seq_len * heads * head_dim * 4, move |first, count| {
        let (q, k, qw, kw, cos, sin) = (q, k, qw, kw, cos, sin);
        let mut x = [0f32; 512];
        let x = &mut x[..head_dim];
        for s in first..first + count {
            let rotate = !cos.0.is_null() && !sin.0.is_null() && pairs > 0;
            for (base, stride, count_h, norm_w) in [
                (q.0, q_stride_s, h_q, qw.0),
                (k.0, k_stride_s, h_k, kw.0),
            ] {
                for h in 0..count_h.max(0) as usize {
                    let v = std::slice::from_raw_parts_mut(
                        base.offset(s as isize * stride as isize).add(h * head_dim),
                        head_dim,
                    );
                    x.copy_from_slice(v);
                    if !norm_w.is_null() || eps > 0.0 {
                        let sum_sq: f32 = x.iter().map(|&a| a * a).sum();
                        let rstd = 1.0 / (sum_sq / head_dim as f32 + eps).sqrt();
                        for (d, xv) in x.iter_mut().enumerate() {
                            let w = if norm_w.is_null() { 1.0 } else { bf(*norm_w.add(d)) } + bump;
                            *xv = *xv * rstd * w;
                        }
                    }
                    if rotate {
                        let (c, sn) = (cos.0.add(s * pairs), sin.0.add(s * pairs));
                        for p in 0..pairs {
                            let (x0, x1) = (x[p], x[pairs + p]);
                            let (cv, sv) = (*c.add(p), *sn.add(p));
                            v[p] = cv * x0 - sv * x1;
                            v[pairs + p] = sv * x0 + cv * x1;
                        }
                        v[2 * pairs..].copy_from_slice(&x[2 * pairs..]);
                    } else {
                        v.copy_from_slice(x);
                    }
                }
            }
        }
    });
}

/// `dst[i] = src[i]` rounded to FP16.
pub(crate) unsafe fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, _stream: *mut c_void) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (src, dst) = (SharedConst(src), Shared(dst as *mut u16));
    for_each_run(n, 4096, n, move |first, count| {
        let (src, dst) = (src, dst);
        for i in first..first + count {
            *dst.0.add(i) = f16::from_f32(*src.0.add(i)).to_bits();
        }
    });
}

pub(crate) unsafe fn dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, _stream: *mut c_void) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst as *mut u16));
    for_each_run(n, 4096, n, move |first, count| {
        let (src, dst) = (src, dst);
        for i in first..first + count {
            *dst.0.add(i) = to_bf(f16::from_bits(*src.0.add(i)).to_f32());
        }
    });
}

/// `dst[i] = src[i]` widened from FP16.
pub(crate) unsafe fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, _stream: *mut c_void) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (src, dst) = (SharedConst(src as *const u16), Shared(dst));
    for_each_run(n, 4096, n, move |first, count| {
        let (src, dst) = (src, dst);
        for i in first..first + count {
            *dst.0.add(i) = f16::from_bits(*src.0.add(i)).to_f32();
        }
    });
}

/// `dst[i] += src[i]`.
pub(crate) unsafe fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, _stream: *mut c_void) {
    if n <= 0 {
        return;
    }
    let n = n as usize;
    let (dst, src) = (Shared(dst), SharedConst(src));
    for_each_run(n, 4096, n, move |first, count| {
        let (dst, src) = (dst, src);
        let d = std::slice::from_raw_parts_mut(dst.0.add(first), count);
        let s = std::slice::from_raw_parts(src.0.add(first), count);
        for (o, &v) in d.iter_mut().zip(s) {
            *o += v;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The two BF16 halves of a value sum back to it within 2^-16 of its size, where one BF16
    /// value is within 2^-8, and the FP32 output is the prologue's value itself.
    #[test]
    fn two_bf16_halves_hold_sixteen_bits_of_a_normalised_row() {
        let k = 40usize;
        let x: Vec<f32> = (0..2 * k).map(|i| ((i * 37 % 101) as f32 - 50.0) * 0.731 + 0.013 * i as f32).collect();
        let w: Vec<u16> = (0..k).map(|i| to_bf(0.5 + 0.01 * i as f32)).collect();
        let (mut out, mut hi, mut lo) = (vec![0f32; 2 * k], vec![0u16; 2 * k], vec![0u16; 2 * k]);
        unsafe {
            dk_act_f32_split(
                x.as_ptr(), w.as_ptr() as *const c_void, std::ptr::null(), out.as_mut_ptr(),
                hi.as_mut_ptr() as *mut c_void, lo.as_mut_ptr() as *mut c_void, 2, k as i64, 3, 1e-6, std::ptr::null_mut(),
            )
        };
        for r in 0..2 {
            let row = &x[r * k..(r + 1) * k];
            let rms = (row.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / k as f64 + 1e-6).sqrt();
            for d in 0..k {
                let want = row[d] as f64 / rms * bf(w[d]) as f64;
                let got = out[r * k + d] as f64;
                assert!((got - want).abs() <= want.abs() * 1e-6, "row {r} column {d}: {got} against {want}");
                let sum = bf(hi[r * k + d]) as f64 + bf(lo[r * k + d]) as f64;
                assert!((sum - got).abs() <= got.abs() / 65536.0, "halves {sum} against {got}");
                assert!((bf(hi[r * k + d]) as f64 - got).abs() <= got.abs() / 256.0);
            }
        }
        // SwiGLU reads `[gate | up]` and writes half as many columns.
        let mut sw = vec![0f32; k];
        unsafe {
            dk_act_f32_split(
                x.as_ptr(), std::ptr::null(), std::ptr::null(), sw.as_mut_ptr(),
                std::ptr::null_mut(), std::ptr::null_mut(), 1, k as i64, 2, 0.0, std::ptr::null_mut(),
            )
        };
        for d in 0..k {
            let want = silu(x[d]) * x[k + d];
            assert_eq!(sw[d], want);
        }
    }

    /// FP32 queries and keys come out as the BF16 kernel computes them before its rounding.
    #[test]
    fn fp32_queries_and_keys_are_normalised_and_rotated_without_rounding() {
        let (hd, hq, hk, s) = (8usize, 2usize, 1usize, 3usize);
        let stride = (hq + hk) * hd;
        let mut buf: Vec<f32> = (0..s * stride).map(|i| ((i * 29 % 53) as f32 - 26.0) * 0.37).collect();
        let before = buf.clone();
        let w: Vec<u16> = (0..hd).map(|i| to_bf(1.0 + 0.125 * i as f32)).collect();
        let pairs = hd / 2;
        let cos: Vec<f32> = (0..s * pairs).map(|i| (0.3 * i as f32).cos()).collect();
        let sin: Vec<f32> = (0..s * pairs).map(|i| (0.3 * i as f32).sin()).collect();
        unsafe {
            dk_qk_rms_rope_split_half_f32_w16(
                buf.as_mut_ptr() as *mut c_void, stride as i64,
                buf.as_mut_ptr().add(hq * hd) as *mut c_void, stride as i64,
                w.as_ptr() as *const c_void, w.as_ptr() as *const c_void,
                cos.as_ptr(), sin.as_ptr(), s as i64, hq as i32, hk as i32, hd as i32, hd as i32, 1e-6, 0, std::ptr::null_mut(),
            )
        };
        for t in 0..s {
            for h in 0..hq + hk {
                let x = &before[t * stride + h * hd..t * stride + (h + 1) * hd];
                let rms = (x.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / hd as f64 + 1e-6).sqrt();
                let n: Vec<f64> = (0..hd).map(|d| x[d] as f64 / rms * bf(w[d]) as f64).collect();
                for p in 0..pairs {
                    let (c, sn) = (cos[t * pairs + p] as f64, sin[t * pairs + p] as f64);
                    let want = [c * n[p] - sn * n[pairs + p], sn * n[p] + c * n[pairs + p]];
                    let got = [buf[t * stride + h * hd + p], buf[t * stride + h * hd + pairs + p]];
                    for i in 0..2 {
                        assert!((got[i] as f64 - want[i]).abs() < 2e-6 * (1.0 + want[i].abs()), "token {t} head {h} pair {p}");
                    }
                }
            }
        }
    }
}
