//! AnimateDiff layout changes and context-window gather / scatter-add / finalize parity against
//! host references.

use dinkster_metal_parity::*;
use std::ptr::{null, null_mut};

/// Index of (b, fr, sp) in the spatial layout `(B * F, S, C)` and the temporal layout `(B * S, F, C)`.
fn bfsc(b: usize, fr: usize, sp: usize, f: usize, s: usize) -> usize {
    (b * f + fr) * s + sp
}

fn bsfc(b: usize, fr: usize, sp: usize, f: usize, s: usize) -> usize {
    (b * s + sp) * f + fr
}

/// Row-major offsets of every (b, fr, sp, ch) element in both layouts.
fn perm_pairs(b: usize, f: usize, s: usize, c: usize) -> Vec<(usize, usize, usize, usize)> {
    let mut out = Vec::with_capacity(b * f * s * c);
    for bi in 0..b {
        for fr in 0..f {
            for sp in 0..s {
                for ch in 0..c {
                    let i = bfsc(bi, fr, sp, f, s) * c + ch;
                    let j = bsfc(bi, fr, sp, f, s) * c + ch;
                    out.push((i, j, fr, ch));
                }
            }
        }
    }
    out
}

#[test]
fn ad_permutes_with_pe_and_inplace_add() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(11);
    // The second shape exceeds one grid-stride pass of 4096 x 256 threads.
    for &(b, f, s, c, pe_len) in &[
        (2usize, 5usize, 7usize, 13usize, 3i32),
        (2, 16, 300, 130, 16),
    ] {
        let n = b * f * s * c;
        let x = rng.vec_bf16(n, 2.0);
        let pe = rng.vec(f * c, 1.0);
        let dx = gpu.u16s(&bf16s(&x));
        let dpe = gpu.f32s(&pe);
        let pairs = perm_pairs(b, f, s, c);

        for with_pe in [true, false] {
            let out = gpu.zeros(n * 2);
            let pe_ptr = if with_pe {
                dpe.ptr() as *const f32
            } else {
                null()
            };
            unsafe {
                kernels::dk_ad_bfsc_to_bsfc_pe_bf16(
                    dx.ptr(),
                    pe_ptr,
                    out.ptr(),
                    b as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0.0f32; n];
            for &(i, j, fr, ch) in &pairs {
                let add = if with_pe && (fr as i32) < pe_len {
                    pe[fr * c + ch]
                } else {
                    0.0
                };
                want[j] = rb(x[i] + add);
            }
            assert_close(
                &format!("bfsc->bsfc pe={with_pe} f={f} s={s} c={c}"),
                &out.read_bf16(n),
                &want,
                0.0,
                0.0,
            );
        }

        // `x` read as temporal layout, permuted back to spatial layout.
        let out = gpu.zeros(n * 2);
        unsafe {
            kernels::dk_ad_bsfc_to_bfsc_bf16(
                dx.ptr(),
                out.ptr(),
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0f32; n];
        for &(i, j, _, _) in &pairs {
            want[i] = x[j];
        }
        assert_close(
            &format!("bsfc->bfsc f={f} s={s} c={c}"),
            &out.read_bf16(n),
            &want,
            0.0,
            0.0,
        );

        let base = rng.vec_bf16(n, 3.0);
        let dst = gpu.u16s(&bf16s(&base));
        unsafe {
            kernels::dk_ad_bsfc_to_bfsc_add_bf16(
                dx.ptr(),
                dst.ptr(),
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0f32; n];
        for &(i, j, _, _) in &pairs {
            want[i] = rb(base[i] + x[j]);
        }
        assert_close(
            &format!("bsfc->bfsc add f={f} s={s} c={c}"),
            &dst.read_bf16(n),
            &want,
            0.0,
            0.0,
        );
    }
}

#[test]
fn ad_layernorm_to_temporal_layout_with_bias_and_pe() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(23);
    let (b, f, s) = (2usize, 5usize, 3usize);
    let pe_len = 3i32;
    let eps = 1e-5f32;
    // C = 300 spans more than one 128-thread pass; C = 40 leaves most threads idle.
    for &c in &[300usize, 40] {
        let n = b * f * s * c;
        let x: Vec<f32> = rng.vec_bf16(n, 2.0).iter().map(|v| rb(v + 0.5)).collect();
        let w = rng.vec_bf16(c, 1.5);
        let bias = rng.vec_bf16(c, 0.5);
        let pe = rng.vec(f * c, 0.5);
        let (dx, dw, db, dpe) = (
            gpu.u16s(&bf16s(&x)),
            gpu.u16s(&bf16s(&w)),
            gpu.u16s(&bf16s(&bias)),
            gpu.f32s(&pe),
        );
        for (with_bias, with_pe) in [(true, true), (false, false), (true, false), (false, true)] {
            let out = gpu.zeros(n * 2);
            unsafe {
                kernels::dk_ad_ln_bfsc_to_bsfc_pe_bf16(
                    dx.ptr(),
                    dw.ptr(),
                    if with_bias { db.ptr() } else { null_mut() },
                    if with_pe {
                        dpe.ptr() as *const f32
                    } else {
                        null()
                    },
                    out.ptr(),
                    b as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0.0f32; n];
            for bi in 0..b {
                for fr in 0..f {
                    for sp in 0..s {
                        let row = &x[bfsc(bi, fr, sp, f, s) * c..][..c];
                        let mean = row.iter().sum::<f32>() / c as f32;
                        let var = row.iter().map(|v| v * v).sum::<f32>() / c as f32 - mean * mean;
                        let inv_std = 1.0 / (var.max(0.0) + eps).sqrt();
                        let o = bsfc(bi, fr, sp, f, s) * c;
                        for ch in 0..c {
                            let mut y = (row[ch] - mean) * inv_std * w[ch];
                            if with_bias {
                                y += bias[ch];
                            }
                            if with_pe && (fr as i32) < pe_len {
                                y += pe[fr * c + ch];
                            }
                            want[o + ch] = rb(y);
                        }
                    }
                }
            }
            assert_close(
                &format!("ad layernorm c={c} bias={with_bias} pe={with_pe}"),
                &out.read_bf16(n),
                &want,
                1e-3,
                1e-2,
            );
        }
    }
}

#[test]
fn ad_window_gather_scatter_add_finalize() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(31);
    let (b, full_f, sub_f) = (2usize, 11usize, 7usize);
    // A wrapped window with a duplicated frame; frames 3 and 5..=8 are not in it.
    let idxs: Vec<i32> = vec![9, 10, 0, 1, 1, 2, 4];
    let didx = gpu.i32s(&idxs);
    for &sc in &[37usize, 48] {
        // Gather from an interior pointer 64 bytes into the allocation.
        let src = rng.vec_bf16(b * full_f * sc, 2.0);
        let mut padded = vec![0u16; 32];
        padded.extend(bf16s(&src));
        let dsrc = gpu.u16s(&padded);
        let sub_n = b * sub_f * sc;
        let out = gpu.zeros(sub_n * 2);
        unsafe {
            kernels::dk_ad_gather_window_bf16(
                dsrc.at(64),
                didx.ptr() as *const i32,
                out.ptr(),
                b as i32,
                full_f as i32,
                sub_f as i32,
                sc as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0f32; sub_n];
        for bi in 0..b {
            for sf in 0..sub_f {
                let ff = idxs[sf] as usize;
                for k in 0..sc {
                    want[(bi * sub_f + sf) * sc + k] = src[(bi * full_f + ff) * sc + k];
                }
            }
        }
        assert_close(
            &format!("ad gather sc={sc}"),
            &out.read_bf16(sub_n),
            &want,
            0.0,
            0.0,
        );

        // Scatter-add onto non-zero accumulators so overwriting instead of adding fails.
        let sub = rng.vec_bf16(sub_n, 2.0);
        let weights: Vec<f32> = (0..sub_f).map(|_| 0.55 + rng.f32(0.45)).collect();
        let acc0 = rng.vec(b * full_f * sc, 1.0);
        let accw0: Vec<f32> = (0..full_f).map(|_| 0.5 + rng.f32(0.25)).collect();
        let (dsub, dw, dacc, daccw) = (
            gpu.u16s(&bf16s(&sub)),
            gpu.f32s(&weights),
            gpu.f32s(&acc0),
            gpu.f32s(&accw0),
        );
        unsafe {
            kernels::dk_ad_scatter_add_window_f32(
                dsub.ptr(),
                didx.ptr() as *const i32,
                dw.ptr() as *const f32,
                dacc.ptr() as *mut f32,
                daccw.ptr() as *mut f32,
                b as i32,
                full_f as i32,
                sub_f as i32,
                sc as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = acc0.clone();
        let mut want_w = accw0.clone();
        for sf in 0..sub_f {
            let ff = idxs[sf] as usize;
            want_w[ff] += weights[sf];
            for bi in 0..b {
                for k in 0..sc {
                    want[(bi * full_f + ff) * sc + k] +=
                        sub[(bi * sub_f + sf) * sc + k] * weights[sf];
                }
            }
        }
        let acc = dacc.read_f32(b * full_f * sc);
        assert_close(&format!("ad scatter acc sc={sc}"), &acc, &want, 1e-6, 1e-5);
        assert_close(
            &format!("ad scatter weights sc={sc}"),
            &daccw.read_f32(full_f),
            &want_w,
            1e-6,
            1e-5,
        );

        // Zero and negative weights clamp to 1e-12 rather than producing infinities or NaN.
        let mut accw = daccw.read_f32(full_f);
        accw[3] = 0.0;
        accw[6] = -0.5;
        let daccw2 = gpu.f32s(&accw);
        let out = gpu.zeros(b * full_f * sc * 2);
        unsafe {
            kernels::dk_ad_finalize_window_bf16(
                dacc.ptr() as *const f32,
                daccw2.ptr() as *const f32,
                out.ptr(),
                b as i32,
                full_f as i32,
                sc as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = acc
            .iter()
            .enumerate()
            .map(|(i, v)| rb(v / accw[(i / sc) % full_f].max(1e-12)))
            .collect();
        assert_close(
            &format!("ad finalize sc={sc}"),
            &out.read_bf16(b * full_f * sc),
            &want,
            0.0,
            1e-2,
        );
    }
}

/// Values rounded to the storage dtype of the N-D window entry points (0 FP32, 1 BF16, 2 FP16).
fn round_to(v: &[f32], dtype: i32) -> Vec<f32> {
    match dtype {
        1 => v.iter().map(|&x| rb(x)).collect(),
        2 => v.iter().map(|&x| rh(x)).collect(),
        _ => v.to_vec(),
    }
}

fn upload(gpu: &Gpu, v: &[f32], dtype: i32) -> Buf {
    match dtype {
        1 => gpu.u16s(&bf16s(v)),
        2 => gpu.u16s(&f16s(v)),
        _ => gpu.f32s(v),
    }
}

fn download(b: &Buf, n: usize, dtype: i32) -> Vec<f32> {
    match dtype {
        1 => b.read_bf16(n),
        2 => b.read_f16(n),
        _ => b.read_f32(n),
    }
}

fn elem_bytes(dtype: i32) -> usize {
    if dtype == 0 {
        4
    } else {
        2
    }
}

/// An optional device array and the pointer the entry point takes (NULL when absent).
fn opt_i32(gpu: &Gpu, v: &Option<Vec<i32>>) -> (Option<Buf>, *const i32) {
    match v {
        Some(v) => {
            let b = gpu.i32s(v);
            let p = b.ptr() as *const i32;
            (Some(b), p)
        }
        None => (None, null()),
    }
}

fn opt_f32(gpu: &Gpu, v: &Option<Vec<f32>>) -> (Option<Buf>, *const f32) {
    match v {
        Some(v) => {
            let b = gpu.f32s(v);
            let p = b.ptr() as *const f32;
            (Some(b), p)
        }
        None => (None, null()),
    }
}

fn pick<T: Clone>(on: bool, v: &[T]) -> Option<Vec<T>> {
    on.then(|| v.to_vec())
}

// Canonical layout [outer, T, mid_c, H, W] with every extent distinct.
const OUTER: usize = 2;
const FULL_T: usize = 6;
const MID_C: usize = 3;
const FULL_H: usize = 7;
const FULL_W: usize = 9;
const SUB_T: usize = 4;
const SUB_H: usize = 5;
const SUB_W: usize = 4;
// Looped / wrapped windows with duplicates on every axis.
const T_IDX: [i32; SUB_T] = [5, 0, 1, 1];
const H_IDX: [i32; SUB_H] = [6, 2, 3, 4, 0];
const W_IDX: [i32; SUB_W] = [8, 1, 2, 2];

fn full_index(o: usize, t: usize, m: usize, h: usize, w: usize) -> usize {
    (((o * FULL_T + t) * MID_C + m) * FULL_H + h) * FULL_W + w
}

fn map_idx(idx: &Option<Vec<i32>>, i: usize) -> usize {
    idx.as_ref().map_or(i, |v| v[i] as usize)
}

#[test]
fn window_nd_gather_all_dtypes_and_index_modes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(41);
    let full_n = OUTER * FULL_T * MID_C * FULL_H * FULL_W;
    let sub_n = OUTER * SUB_T * MID_C * SUB_H * SUB_W;
    for dtype in 0..3 {
        let src = round_to(&rng.vec(full_n, 3.0), dtype);
        let dsrc = upload(&gpu, &src, dtype);
        for mask in 0..8 {
            let t = pick(mask & 1 != 0, &T_IDX);
            let h = pick(mask & 2 != 0, &H_IDX);
            let w = pick(mask & 4 != 0, &W_IDX);
            let ((_bt, pt), (_bh, ph), (_bw, pw)) =
                (opt_i32(&gpu, &t), opt_i32(&gpu, &h), opt_i32(&gpu, &w));
            let out = gpu.zeros(sub_n * elem_bytes(dtype));
            unsafe {
                kernels::dk_window_gather_nd(
                    dsrc.ptr(),
                    pt,
                    ph,
                    pw,
                    out.ptr(),
                    OUTER as i32,
                    FULL_T as i32,
                    MID_C as i32,
                    FULL_H as i32,
                    FULL_W as i32,
                    SUB_T as i32,
                    SUB_H as i32,
                    SUB_W as i32,
                    dtype,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = Vec::with_capacity(sub_n);
            for o in 0..OUTER {
                for ti in 0..SUB_T {
                    for m in 0..MID_C {
                        for hi in 0..SUB_H {
                            for wi in 0..SUB_W {
                                want.push(
                                    src[full_index(
                                        o,
                                        map_idx(&t, ti),
                                        m,
                                        map_idx(&h, hi),
                                        map_idx(&w, wi),
                                    )],
                                );
                            }
                        }
                    }
                }
            }
            assert_close(
                &format!("nd gather dtype={dtype} mask={mask}"),
                &download(&out, sub_n, dtype),
                &want,
                0.0,
                0.0,
            );
        }
    }
}

#[test]
fn window_nd_scatter_add_all_dtypes_index_and_weight_modes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(53);
    let full_n = OUTER * FULL_T * MID_C * FULL_H * FULL_W;
    let w_n = FULL_T * FULL_H * FULL_W;
    // One leading anchor frame and one trailing guide frame are stripped from the source.
    let (skip, sub_t_raw) = (1usize, SUB_T + 2);
    let raw_n = OUTER * sub_t_raw * MID_C * SUB_H * SUB_W;
    let tw: Vec<f32> = (0..SUB_T).map(|_| 0.55 + rng.f32(0.45)).collect();
    let hw: Vec<f32> = (0..SUB_H).map(|_| 0.55 + rng.f32(0.45)).collect();
    let ww: Vec<f32> = (0..SUB_W).map(|_| 0.55 + rng.f32(0.45)).collect();
    for dtype in 0..3 {
        let sub = round_to(&rng.vec(raw_n, 2.0), dtype);
        let dsub = upload(&gpu, &sub, dtype);
        for mask in 0..64 {
            let t = pick(mask & 1 != 0, &T_IDX);
            let h = pick(mask & 2 != 0, &H_IDX);
            let w = pick(mask & 4 != 0, &W_IDX);
            let wt = pick(mask & 8 != 0, &tw);
            let wh = pick(mask & 16 != 0, &hw);
            let wwv = pick(mask & 32 != 0, &ww);
            let ((_bt, pt), (_bh, ph), (_bw, pw)) =
                (opt_i32(&gpu, &t), opt_i32(&gpu, &h), opt_i32(&gpu, &w));
            let ((_bwt, pwt), (_bwh, pwh), (_bww, pww)) =
                (opt_f32(&gpu, &wt), opt_f32(&gpu, &wh), opt_f32(&gpu, &wwv));
            let acc0 = rng.vec(full_n, 1.0);
            let accw0: Vec<f32> = (0..w_n).map(|_| rng.f32(1.0)).collect();
            let (dacc, daccw) = (gpu.f32s(&acc0), gpu.f32s(&accw0));
            unsafe {
                kernels::dk_window_scatter_add_nd_f32(
                    dsub.ptr(),
                    pt,
                    ph,
                    pw,
                    pwt,
                    pwh,
                    pww,
                    dacc.ptr() as *mut f32,
                    daccw.ptr() as *mut f32,
                    OUTER as i32,
                    FULL_T as i32,
                    MID_C as i32,
                    FULL_H as i32,
                    FULL_W as i32,
                    SUB_T as i32,
                    sub_t_raw as i32,
                    skip as i32,
                    SUB_H as i32,
                    SUB_W as i32,
                    dtype,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = acc0.clone();
            let mut want_w = accw0.clone();
            let weight = |v: &Option<Vec<f32>>, i: usize| v.as_ref().map_or(1.0, |v| v[i]);
            for o in 0..OUTER {
                for ti in 0..SUB_T {
                    for m in 0..MID_C {
                        for hi in 0..SUB_H {
                            for wi in 0..SUB_W {
                                let (ft, fh, fw) =
                                    (map_idx(&t, ti), map_idx(&h, hi), map_idx(&w, wi));
                                let wp = (weight(&wt, ti) * weight(&wh, hi)) * weight(&wwv, wi);
                                let si = (((o * sub_t_raw + ti + skip) * MID_C + m) * SUB_H + hi)
                                    * SUB_W
                                    + wi;
                                want[full_index(o, ft, m, fh, fw)] += sub[si] * wp;
                                if o == 0 && m == 0 {
                                    want_w[(ft * FULL_H + fh) * FULL_W + fw] += wp;
                                }
                            }
                        }
                    }
                }
            }
            let what = format!("nd scatter dtype={dtype} mask={mask}");
            assert_close(&what, &dacc.read_f32(full_n), &want, 1e-6, 1e-5);
            assert_close(&what, &daccw.read_f32(w_n), &want_w, 1e-6, 1e-5);
        }
    }
}

#[test]
fn window_nd_finalize_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(67);
    let full_n = OUTER * FULL_T * MID_C * FULL_H * FULL_W;
    let w_n = FULL_T * FULL_H * FULL_W;
    let acc = rng.vec(full_n, 4.0);
    // Every fifth weight is zero and every seventh negative: those positions write 0.
    let accw: Vec<f32> = (0..w_n)
        .map(|i| match (i % 5, i % 7) {
            (0, _) => 0.0,
            (_, 0) => -0.75,
            _ => 0.3 + rng.f32(0.25),
        })
        .collect();
    let (dacc, daccw) = (gpu.f32s(&acc), gpu.f32s(&accw));
    for dtype in 0..3 {
        let out = gpu.zeros(full_n * elem_bytes(dtype));
        unsafe {
            kernels::dk_window_finalize_nd(
                dacc.ptr() as *const f32,
                daccw.ptr() as *const f32,
                out.ptr(),
                OUTER as i32,
                FULL_T as i32,
                MID_C as i32,
                FULL_H as i32,
                FULL_W as i32,
                dtype,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = Vec::with_capacity(full_n);
        for o in 0..OUTER {
            for t in 0..FULL_T {
                for m in 0..MID_C {
                    for h in 0..FULL_H {
                        for w in 0..FULL_W {
                            let d = accw[(t * FULL_H + h) * FULL_W + w];
                            let v = acc[full_index(o, t, m, h, w)];
                            want.push(if d > 0.0 { v / d } else { 0.0 });
                        }
                    }
                }
            }
        }
        let rtol = if dtype == 0 { 1e-6 } else { 1e-2 };
        assert_close(
            &format!("nd finalize dtype={dtype}"),
            &download(&out, full_n, dtype),
            &round_to(&want, dtype),
            0.0,
            rtol,
        );
    }
}
