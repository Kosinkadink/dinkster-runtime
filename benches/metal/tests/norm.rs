//! RMSNorm, LayerNorm, AdaLN modulation and gates, GroupNorm + SiLU and fused norm + RoPE parity
//! against host references written from the CUDA kernels (FP32 math, same rounding points).

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::{null, null_mut};

/// Storage type of a dtype-generic entry point.
#[derive(Clone, Copy, Debug)]
enum Dt {
    F32,
    F16,
    Bf16,
}

impl Dt {
    fn round(self, v: f32) -> f32 {
        match self {
            Dt::F32 => v,
            Dt::F16 => rh(v),
            Dt::Bf16 => rb(v),
        }
    }

    fn vec(self, rng: &mut Rng, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n)
            .map(|_| self.round(rng.f32(scale) + offset))
            .collect()
    }

    fn upload(self, gpu: &Gpu, v: &[f32]) -> Buf {
        match self {
            Dt::F32 => gpu.f32s(v),
            Dt::F16 => gpu.u16s(&f16s(v)),
            Dt::Bf16 => gpu.u16s(&bf16s(v)),
        }
    }

    fn read(self, b: &Buf, n: usize) -> Vec<f32> {
        match self {
            Dt::F32 => b.read_f32(n),
            Dt::F16 => b.read_f16(n),
            Dt::Bf16 => b.read_bf16(n),
        }
    }

    fn bytes(self) -> usize {
        match self {
            Dt::F32 => 4,
            _ => 2,
        }
    }

    /// About one ulp of the storage type.
    fn rtol(self) -> f32 {
        match self {
            Dt::F32 => 1e-5,
            Dt::F16 => 2e-3,
            Dt::Bf16 => 1e-2,
        }
    }
}

fn opt(b: &Buf, on: bool) -> *const c_void {
    if on {
        b.ptr()
    } else {
        null()
    }
}

fn optf(b: &Buf, on: bool) -> *const f32 {
    opt(b, on) as *const f32
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn sum_sq(v: &[f32]) -> f32 {
    v.iter().map(|&x| x as f64 * x as f64).sum::<f64>() as f32
}

fn inv_rms(v: &[f32], n: usize, eps: f32) -> f32 {
    1.0 / (sum_sq(v) / n as f32 + eps).sqrt()
}

/// ComfyUI [rot_pairs, 2, 2] rotation of pair `p` from one table row; later pairs pass through.
fn rope_2x2(f_row: Option<&[f32]>, rot_pairs: usize, p: usize, x0: f32, x1: f32) -> (f32, f32) {
    match f_row {
        Some(f) if p < rot_pairs => {
            let q = &f[p * 4..p * 4 + 4];
            (q[0] * x0 + q[1] * x1, q[2] * x0 + q[3] * x1)
        }
        _ => (x0, x1),
    }
}

/// Per-head RMSNorm over the interleaved pairs + 2x2 RoPE, as the CUDA per-head kernels compute it.
fn head_rms_rope_2x2(
    head: &[f32],
    w: Option<&[f32]>,
    f_row: Option<&[f32]>,
    rot_pairs: usize,
    eps: f32,
) -> Vec<f32> {
    let pairs = head.len() / 2;
    let inv = inv_rms(&head[..2 * pairs], head.len(), eps);
    let mut out = Vec::with_capacity(2 * pairs);
    for p in 0..pairs {
        let mut x0 = head[2 * p] * inv;
        let mut x1 = head[2 * p + 1] * inv;
        if let Some(w) = w {
            x0 *= w[2 * p];
            x1 *= w[2 * p + 1];
        }
        let (y0, y1) = rope_2x2(f_row, rot_pairs, p, x0, x1);
        out.push(rb(y0));
        out.push(rb(y1));
    }
    out
}

#[test]
fn rms_norm_and_layer_norm_all_dtypes_and_optional_weights() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(1);
    let eps = 1e-5;
    for &(rows, dim) in &[(5usize, 37usize), (3, 1000)] {
        let n = rows * dim;
        for dt in [Dt::Bf16, Dt::F16] {
            let x = dt.vec(&mut rng, n, 3.0, 0.0);
            let w = dt.vec(&mut rng, dim, 1.5, 0.0);
            let (dx, dw) = (dt.upload(&gpu, &x), dt.upload(&gpu, &w));
            for has_w in [false, true] {
                for add_one in [0, 1] {
                    let out = gpu.zeros(n * 2);
                    unsafe {
                        let f = match dt {
                            Dt::F16 => kernels::dk_rms_norm_f16,
                            _ => kernels::dk_rms_norm_bf16,
                        };
                        f(
                            dx.ptr(),
                            opt(&dw, has_w),
                            out.ptr(),
                            rows as i64,
                            dim as i64,
                            eps,
                            add_one,
                            gpu.stream(),
                        );
                    }
                    gpu.sync();
                    let mut want = Vec::with_capacity(n);
                    for r in 0..rows {
                        let xr = &x[r * dim..(r + 1) * dim];
                        let inv = inv_rms(xr, dim, eps);
                        for d in 0..dim {
                            let wv = if has_w { w[d] } else { 1.0 } + add_one as f32;
                            want.push(dt.round(xr[d] * inv * wv));
                        }
                    }
                    assert_close(
                        &format!(
                            "rms_norm {dt:?} rows={rows} dim={dim} w={has_w} add_one={add_one}"
                        ),
                        &dt.read(&out, n),
                        &want,
                        1e-3,
                        dt.rtol(),
                    );
                }
            }
        }
        for dt in [Dt::Bf16, Dt::F16, Dt::F32] {
            // The offset makes the mean matter.
            let x = dt.vec(&mut rng, n, 3.0, 2.0);
            let w = dt.vec(&mut rng, dim, 1.5, 0.0);
            let b = dt.vec(&mut rng, dim, 1.0, 0.0);
            let (dx, dw, db) = (
                dt.upload(&gpu, &x),
                dt.upload(&gpu, &w),
                dt.upload(&gpu, &b),
            );
            for (has_w, has_b) in [(false, false), (true, false), (false, true), (true, true)] {
                let out = gpu.zeros(n * dt.bytes());
                unsafe {
                    match dt {
                        Dt::F32 => kernels::dk_layer_norm_f32(
                            dx.ptr() as *const f32,
                            optf(&dw, has_w),
                            optf(&db, has_b),
                            out.ptr() as *mut f32,
                            rows as i64,
                            dim as i64,
                            eps,
                            gpu.stream(),
                        ),
                        Dt::F16 => kernels::dk_layer_norm_f16(
                            dx.ptr(),
                            opt(&dw, has_w),
                            opt(&db, has_b),
                            out.ptr(),
                            rows as i64,
                            dim as i64,
                            eps,
                            gpu.stream(),
                        ),
                        Dt::Bf16 => kernels::dk_layer_norm_bf16(
                            dx.ptr(),
                            opt(&dw, has_w),
                            opt(&db, has_b),
                            out.ptr(),
                            rows as i64,
                            dim as i64,
                            eps,
                            gpu.stream(),
                        ),
                    }
                }
                gpu.sync();
                let mut want = Vec::with_capacity(n);
                for r in 0..rows {
                    let xr = &x[r * dim..(r + 1) * dim];
                    let mean = (xr.iter().map(|&v| v as f64).sum::<f64>() / dim as f64) as f32;
                    let var = xr.iter().map(|&v| ((v - mean) as f64).powi(2)).sum::<f64>() as f32
                        / dim as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for d in 0..dim {
                        let nv = (xr[d] - mean) * inv;
                        let wv = if has_w { w[d] } else { 1.0 };
                        let bv = if has_b { b[d] } else { 0.0 };
                        want.push(dt.round(nv.mul_add(wv, bv)));
                    }
                }
                assert_close(
                    &format!("layer_norm {dt:?} rows={rows} dim={dim} w={has_w} b={has_b}"),
                    &dt.read(&out, n),
                    &want,
                    if matches!(dt, Dt::F32) { 1e-5 } else { 1e-3 },
                    dt.rtol(),
                );
            }
        }
    }
}

#[test]
fn rms_adaln_segmented_bf16_and_f32_outputs() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(2);
    let (rows, dim, segs, eps) = (6usize, 300usize, 3usize, 1e-6f32);
    let seg = [2i32, 0, 1, 1, 0, 2];
    let x = rng.vec_bf16(rows * dim, 2.0);
    let w = rng.vec_bf16(dim, 1.5);
    let shift = rng.vec(segs * dim, 1.0);
    let scale = rng.vec(segs * dim, 0.5);
    let (dx, dw, dsh, dsc, dseg) = (
        gpu.u16s(&bf16s(&x)),
        gpu.u16s(&bf16s(&w)),
        gpu.f32s(&shift),
        gpu.f32s(&scale),
        gpu.i32s(&seg),
    );
    for has_w in [false, true] {
        for out_f32 in [0, 1] {
            let out = gpu.zeros(rows * dim * 4);
            unsafe {
                kernels::dk_rms_adaln_segmented_bf16(
                    dx.ptr(),
                    opt(&dw, has_w),
                    dsh.ptr() as *const f32,
                    dsc.ptr() as *const f32,
                    dseg.ptr() as *const i32,
                    out.ptr(),
                    rows as i64,
                    dim as i64,
                    eps,
                    out_f32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = Vec::with_capacity(rows * dim);
            for m in 0..rows {
                let xr = &x[m * dim..(m + 1) * dim];
                let inv = inv_rms(xr, dim, eps);
                let so = seg[m] as usize * dim;
                for d in 0..dim {
                    let h = rb(xr[d] * inv * if has_w { w[d] } else { 1.0 });
                    want.push(if out_f32 != 0 {
                        h.mul_add(1.0 + scale[so + d], shift[so + d])
                    } else {
                        rb(rb(h * (1.0 + rb(scale[so + d]))) + rb(shift[so + d]))
                    });
                }
            }
            let got = if out_f32 != 0 {
                out.read_f32(rows * dim)
            } else {
                out.read_bf16(rows * dim)
            };
            let rtol = if out_f32 != 0 { 1e-5 } else { 1e-2 };
            assert_close(
                &format!("rms_adaln_segmented w={has_w} out_f32={out_f32}"),
                &got,
                &want,
                1e-5,
                rtol,
            );
        }
    }
}

#[test]
fn layernorm_adaln_and_gated_residual_adaln_strided_modulation() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(3);
    let (bc, sc, eps) = (2usize, 5usize, 1e-6f32);
    for &(dim, mod_s) in &[(300usize, 3usize), (264, 1), (264, 3)] {
        let rows = bc * sc;
        let ms_rows = mod_s.max(1);
        // Modulation tables [b, mod_s, dim] with padded rows and batches.
        let (m_s, m_b) = (dim + 3, ms_rows * (dim + 3) + 7);
        let x = rng
            .vec_bf16(rows * dim, 3.0)
            .iter()
            .map(|v| rb(v + 1.5))
            .collect::<Vec<_>>();
        let nw = rng.vec_bf16(dim, 1.5);
        let nb = rng.vec_bf16(dim, 0.5);
        let shift = rng.vec_bf16(bc * m_b, 1.0);
        let scale = rng.vec_bf16(bc * m_b, 0.5);
        let bshift = rng.vec_bf16(dim, 0.5);
        let bscale = rng.vec_bf16(dim, 0.25);
        let up = |v: &[f32]| gpu.u16s(&bf16s(v));
        let (dx, dnw, dnb, dsh, dsc, dbsh, dbsc) = (
            up(&x),
            up(&nw),
            up(&nb),
            up(&shift),
            up(&scale),
            up(&bshift),
            up(&bscale),
        );
        let ms_of = |s: usize| if mod_s <= 1 { 0 } else { s % mod_s };
        // (norm_w, norm_b, shift, scale, base_shift, base_scale)
        let cases = [
            [false; 6],
            [true; 6],
            [true, false, false, true, true, false],
            [false, true, true, false, false, true],
        ];
        for c in cases {
            let out = gpu.zeros(rows * dim * 2);
            unsafe {
                kernels::dk_layernorm_adaln_bf16(
                    dx.ptr(),
                    opt(&dnw, c[0]),
                    opt(&dnb, c[1]),
                    opt(&dsh, c[2]),
                    m_b as i64,
                    m_s as i64,
                    opt(&dsc, c[3]),
                    m_b as i64,
                    m_s as i64,
                    opt(&dbsh, c[4]),
                    opt(&dbsc, c[5]),
                    mod_s as i32,
                    out.ptr(),
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let has_mod = c[2] || c[3] || c[4] || c[5];
            let mut want = Vec::with_capacity(rows * dim);
            for row in 0..rows {
                let (b, s) = (row / sc, row % sc);
                let mo = b * m_b + ms_of(s) * m_s;
                let xr = &x[row * dim..(row + 1) * dim];
                let mean = (xr.iter().map(|&v| v as f64).sum::<f64>() / dim as f64) as f32;
                let var = xr.iter().map(|&v| ((v - mean) as f64).powi(2)).sum::<f64>() as f32
                    / dim as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for d in 0..dim {
                    let mut y = (xr[d] - mean) * inv;
                    if c[0] {
                        y *= nw[d];
                    }
                    if c[1] {
                        y += nb[d];
                    }
                    if has_mod {
                        let scv = if c[3] { scale[mo + d] } else { 0.0 }
                            + if c[5] { bscale[d] } else { 0.0 };
                        let shv = if c[2] { shift[mo + d] } else { 0.0 }
                            + if c[4] { bshift[d] } else { 0.0 };
                        y = y.mul_add(1.0 + scv, shv);
                    }
                    want.push(rb(y));
                }
            }
            assert_close(
                &format!("layernorm_adaln dim={dim} mod_s={mod_s} case={c:?}"),
                &out.read_bf16(rows * dim),
                &want,
                1e-3,
                1e-2,
            );
        }

        // Gated residual over a strided branch [b, s] and a strided gate table. Padding by 8
        // with dim = 264 takes the 8-channel vector kernel; padding by 5 the scalar one.
        for pad in [5usize, 8] {
        let (br_s, br_b) = (dim + pad, sc * (dim + pad) + 2 * pad);
        let (m_s, m_b) = (dim + pad, ms_rows * (dim + pad) + pad);
        let branch = rng.vec_bf16(bc * br_b, 2.0);
        let gate = rng.vec_bf16(bc * m_b, 1.0);
        let bgate = rng.vec_bf16(dim, 0.5);
        let (dbr, dg, dbg) = (up(&branch), up(&gate), up(&bgate));
        for (has_g, has_bg) in [(false, false), (true, false), (false, true), (true, true)] {
            let dxr = up(&x);
            unsafe {
                kernels::dk_gated_residual_adaln_bf16(
                    dxr.ptr(),
                    dbr.ptr(),
                    br_b as i64,
                    br_s as i64,
                    opt(&dg, has_g),
                    m_b as i64,
                    m_s as i64,
                    opt(&dbg, has_bg),
                    mod_s as i32,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = Vec::with_capacity(rows * dim);
            for row in 0..rows {
                let (b, s) = (row / sc, row % sc);
                let go = b * m_b + ms_of(s) * m_s;
                for d in 0..dim {
                    let br = branch[b * br_b + s * br_s + d];
                    let g = if has_g || has_bg {
                        (if has_g { gate[go + d] } else { 0.0 })
                            + if has_bg { bgate[d] } else { 0.0 }
                    } else {
                        1.0
                    };
                    want.push(rb(br.mul_add(g, x[row * dim + d])));
                }
            }
            assert_close(
                &format!("gated_residual_adaln dim={dim} pad={pad} mod_s={mod_s} gate={has_g} base={has_bg}"),
                &dxr.read_bf16(rows * dim),
                &want,
                1e-3,
                1e-2,
            );
        }
        }
    }
}

#[test]
fn rms_modulate_tanh_gated_residual_and_fused_resid_modulate() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(4);
    let (bc, sc, eps) = (2usize, 3usize, 1e-6f32);
    let up = |v: &[f32]| gpu.u16s(&bf16s(v));
    for &dim in &[300usize, 40] {
        let rows = bc * sc;
        let n = rows * dim;
        let b_stride = dim + 13;
        let x = rng.vec_bf16(n, 2.0);
        let branch = rng.vec_bf16(n, 3.0);
        let w1 = rng.vec_bf16(dim, 1.5);
        let w2 = rng.vec_bf16(dim, 1.5);
        let gate = rng.vec_bf16(bc * b_stride, 2.0);
        let scale = rng.vec_bf16(bc * b_stride, 0.5);
        let (dx, dbr, dw1, dw2, dg, dsc) =
            (up(&x), up(&branch), up(&w1), up(&w2), up(&gate), up(&scale));
        let wv = |w: &[f32], on: bool, d: usize| if on { w[d] } else { 1.0 };

        for (has_w, has_s) in [(false, false), (true, true), (true, false)] {
            let out = gpu.zeros(n * 2);
            unsafe {
                kernels::dk_rms_modulate_bf16(
                    dx.ptr(),
                    opt(&dw1, has_w),
                    opt(&dsc, has_s),
                    b_stride as i64,
                    out.ptr(),
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = Vec::with_capacity(n);
            for row in 0..rows {
                let xr = &x[row * dim..(row + 1) * dim];
                let inv = inv_rms(xr, dim, eps);
                for d in 0..dim {
                    let m = if has_s {
                        1.0 + scale[(row / sc) * b_stride + d]
                    } else {
                        1.0
                    };
                    want.push(rb(xr[d] * inv * wv(&w1, has_w, d) * m));
                }
            }
            assert_close(
                &format!("rms_modulate dim={dim} w={has_w} scale={has_s}"),
                &out.read_bf16(n),
                &want,
                1e-3,
                1e-2,
            );
        }

        // x + tanh(gate) * RMSNorm(branch) * w, rounded to BF16.
        let resid = |row: usize, has_w: bool, has_g: bool| -> Vec<f32> {
            let br = &branch[row * dim..(row + 1) * dim];
            let inv = inv_rms(br, dim, eps);
            (0..dim)
                .map(|d| {
                    let normed = br[d] * inv * wv(&w1, has_w, d);
                    let g = if has_g {
                        gate[(row / sc) * b_stride + d].tanh()
                    } else {
                        1.0
                    };
                    rb(g.mul_add(normed, x[row * dim + d]))
                })
                .collect()
        };
        for (has_w, has_g) in [(false, false), (true, true), (false, true)] {
            let dxr = up(&x);
            unsafe {
                kernels::dk_rms_tanh_gated_residual_bf16(
                    dxr.ptr(),
                    dbr.ptr(),
                    opt(&dw1, has_w),
                    opt(&dg, has_g),
                    b_stride as i64,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..rows).flat_map(|r| resid(r, has_w, has_g)).collect();
            assert_close(
                &format!("rms_tanh_gated_residual dim={dim} w={has_w} gate={has_g}"),
                &dxr.read_bf16(n),
                &want,
                1e-3,
                1e-2,
            );
        }

        // (res_w, gate, mod_w, scale)
        for c in [[false; 4], [true; 4], [true, false, false, true]] {
            let dxr = up(&x);
            let out = gpu.zeros(n * 2);
            unsafe {
                kernels::dk_rms_tanh_resid_rms_modulate_bf16(
                    dxr.ptr(),
                    dbr.ptr(),
                    opt(&dw1, c[0]),
                    opt(&dg, c[1]),
                    b_stride as i64,
                    opt(&dw2, c[2]),
                    opt(&dsc, c[3]),
                    b_stride as i64,
                    out.ptr(),
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want_x = Vec::with_capacity(n);
            let mut want_o = Vec::with_capacity(n);
            for row in 0..rows {
                let xn = resid(row, c[0], c[1]);
                let inv = inv_rms(&xn, dim, eps);
                for d in 0..dim {
                    let m = if c[3] {
                        1.0 + scale[(row / sc) * b_stride + d]
                    } else {
                        1.0
                    };
                    want_o.push(rb(xn[d] * inv * wv(&w2, c[2], d) * m));
                }
                want_x.extend(xn);
            }
            let what = format!("rms_tanh_resid_rms_modulate dim={dim} case={c:?}");
            assert_close(&format!("{what} x"), &dxr.read_bf16(n), &want_x, 1e-3, 1e-2);
            assert_close(
                &format!("{what} out"),
                &out.read_bf16(n),
                &want_o,
                1e-3,
                1e-2,
            );
        }
    }
}

#[test]
fn wan_rms_norm_and_groupnorm_silu_nhwc() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(5);
    for &(rows, c) in &[(7usize, 300usize), (4, 3)] {
        let x = rng.vec_bf16(rows * c, 2.0);
        let gamma = rng.vec(c, 1.5);
        let (dx, dg) = (gpu.u16s(&bf16s(&x)), gpu.f32s(&gamma));
        for silu_on in [0, 1] {
            let out = gpu.zeros(rows * c * 2);
            unsafe {
                kernels::dk_wan_rms_norm_nthwc_bf16(
                    dx.ptr(),
                    dg.ptr() as *const f32,
                    out.ptr(),
                    rows as i64,
                    c as i32,
                    silu_on,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = Vec::with_capacity(rows * c);
            for r in 0..rows {
                let xr = &x[r * c..(r + 1) * c];
                let scale = (c as f32).sqrt() / sum_sq(xr).sqrt().max(1e-12);
                for i in 0..c {
                    let v = xr[i] * scale * gamma[i];
                    want.push(rb(if silu_on != 0 { silu(v) } else { v }));
                }
            }
            assert_close(
                &format!("wan_rms_norm rows={rows} c={c} silu={silu_on}"),
                &out.read_bf16(rows * c),
                &want,
                1e-3,
                1e-2,
            );
        }
    }

    // Two adjacent BF16 values just below 4 put the mean about 500 standard deviations from zero:
    // FP32 E[x^2] - E[x]^2 loses several percent of the variance there, so this checks the
    // extended-precision statistics. Even channel groups at an aligned base use the channel-pair
    // terms; an odd group size or a 2-byte offset base uses per-element terms.
    let (n, hw, eps) = (2usize, 300usize, 1e-7f32);
    for &(c, groups, x_off) in &[(24usize, 4usize, 0usize), (15, 5, 0), (24, 4, 2)] {
        let x: Vec<f32> = (0..n * hw * c)
            .map(|_| 3.96875 + 0.015625 * (rng.next_u32() % 2) as f32)
            .collect();
        let w = rng.vec(c, 1.5);
        let b = rng.vec(c, 1.0);
        let mut xbits = vec![0u16; x_off / 2];
        xbits.extend(bf16s(&x));
        let (dx, dw, db) = (gpu.u16s(&xbits), gpu.f32s(&w), gpu.f32s(&b));
        let cpg = c / groups;
        let pair_terms = cpg % 2 == 0 && c % 2 == 0 && x_off % 4 == 0;
        for (has_w, has_b, silu_on) in [(false, false, 0), (true, true, 1), (true, false, 0)] {
            let out = gpu.zeros(n * hw * c * 2);
            unsafe {
                kernels::dk_groupnorm_silu_nhwc_bf16(
                    dx.at(x_off),
                    optf(&dw, has_w),
                    optf(&db, has_b),
                    out.ptr(),
                    n as i32,
                    hw as i32,
                    c as i32,
                    groups as i32,
                    eps,
                    silu_on,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0f32; n * hw * c];
            for bi in 0..n {
                for g in 0..groups {
                    let at = |sp: usize, gc: usize| (bi * hw + sp) * c + g * cpg + gc;
                    let (mut s, mut q) = (0f64, 0f64);
                    for sp in 0..hw {
                        if pair_terms {
                            for gc in (0..cpg).step_by(2) {
                                let (v0, v1) = (x[at(sp, gc)], x[at(sp, gc + 1)]);
                                s += (v0 + v1) as f64;
                                q += (v0 * v0 + v1 * v1) as f64;
                            }
                        } else {
                            for gc in 0..cpg {
                                let v = x[at(sp, gc)];
                                s += v as f64;
                                q += (v * v) as f64;
                            }
                        }
                    }
                    let cnt = (hw * cpg) as f64;
                    let mean_d = s / cnt;
                    let mean = mean_d as f32;
                    let var = (q / cnt - mean_d * mean_d).max(0.0) as f32;
                    let inv = 1.0 / (var + eps).sqrt();
                    for sp in 0..hw {
                        for gc in 0..cpg {
                            let ch = g * cpg + gc;
                            let mut v = (x[at(sp, gc)] - mean) * inv;
                            if has_w {
                                v *= w[ch];
                            }
                            if has_b {
                                v += b[ch];
                            }
                            if silu_on != 0 {
                                v = silu(v);
                            }
                            want[at(sp, gc)] = rb(v);
                        }
                    }
                }
            }
            assert_close(
                &format!("groupnorm c={c} groups={groups} x_off={x_off} w={has_w} b={has_b} silu={silu_on}"),
                &out.read_bf16(n * hw * c),
                &want,
                1e-3,
                1e-2,
            );
        }
    }
}

#[test]
fn rope_per_head_and_qk_rms_rope_split_half() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(6);

    let (rows, heads, hd) = (3usize, 5usize, 18usize);
    let pairs = hd / 2;
    let x = rng.vec_bf16(rows * heads * hd, 2.0);
    let cos = rng.vec(rows * heads * pairs, 1.0);
    let sin = rng.vec(rows * heads * pairs, 1.0);
    let (dcos, dsin) = (gpu.f32s(&cos), gpu.f32s(&sin));
    for split in [0, 1] {
        let dx = gpu.u16s(&bf16s(&x));
        unsafe {
            kernels::dk_rope_per_head_bf16(
                dx.ptr(),
                dcos.ptr() as *const f32,
                dsin.ptr() as *const f32,
                rows as i64,
                heads as i32,
                hd as i32,
                split,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = x.clone();
        for rh_i in 0..rows * heads {
            for p in 0..pairs {
                let (i0, i1) = if split != 0 {
                    (p, p + pairs)
                } else {
                    (2 * p, 2 * p + 1)
                };
                let (a, b) = (x[rh_i * hd + i0], x[rh_i * hd + i1]);
                let (c, s) = (cos[rh_i * pairs + p], sin[rh_i * pairs + p]);
                want[rh_i * hd + i0] = rb(c * a - s * b);
                want[rh_i * hd + i1] = rb(s * a + c * b);
            }
        }
        assert_close(
            &format!("rope_per_head split_pe={split}"),
            &dx.read_bf16(x.len()),
            &want,
            1e-3,
            1e-2,
        );
    }

    // Separate, padded Q and K token rows.
    let (seq, h_q, h_k, hd) = (3usize, 3usize, 2usize, 72usize);
    let (q_stride, k_stride) = (h_q * hd + 10, h_k * hd + 6);
    for dt in [Dt::Bf16, Dt::F16] {
        let q = dt.vec(&mut rng, seq * q_stride, 2.0, 0.0);
        let k = dt.vec(&mut rng, seq * k_stride, 2.0, 0.0);
        let qw = dt.vec(&mut rng, hd, 1.5, 0.0);
        let kw = dt.vec(&mut rng, hd, 1.5, 0.0);
        let (dqw, dkw) = (dt.upload(&gpu, &qw), dt.upload(&gpu, &kw));
        for rot_dim in [40usize, hd] {
            let pairs = rot_dim / 2;
            let cos = rng.vec(seq * pairs, 1.0);
            let sin = rng.vec(seq * pairs, 1.0);
            let (dcos, dsin) = (gpu.f32s(&cos), gpu.f32s(&sin));
            // (weights, eps, add_one, rope)
            let cases = [
                (true, 1e-6f32, 0, true),
                (true, 1e-6, 1, true),
                (false, 1e-6, 0, true),
                (false, 0.0, 1, true),
                (true, 1e-6, 0, false),
            ];
            for (has_w, eps, add_one, rope) in cases {
                let (dq, dk) = (dt.upload(&gpu, &q), dt.upload(&gpu, &k));
                unsafe {
                    let f = match dt {
                        Dt::F16 => kernels::dk_qk_rms_rope_split_half_f16,
                        _ => kernels::dk_qk_rms_rope_split_half_bf16,
                    };
                    f(
                        dq.ptr(),
                        q_stride as i64,
                        dk.ptr(),
                        k_stride as i64,
                        opt(&dqw, has_w),
                        opt(&dkw, has_w),
                        optf(&dcos, rope),
                        optf(&dsin, rope),
                        seq as i64,
                        h_q as i32,
                        h_k as i32,
                        hd as i32,
                        rot_dim as i32,
                        eps,
                        add_one,
                        gpu.stream(),
                    );
                }
                gpu.sync();
                let reference = |src: &[f32], stride: usize, heads: usize, w: &[f32]| {
                    let mut out = src.to_vec();
                    for s in 0..seq {
                        for h in 0..heads {
                            let o = s * stride + h * hd;
                            let head = &src[o..o + hd];
                            let norm = has_w || eps > 0.0;
                            let inv = if norm { inv_rms(head, hd, eps) } else { 1.0 };
                            let sh: Vec<f32> = (0..hd)
                                .map(|d| {
                                    let wv = if has_w { w[d] } else { 1.0 } + add_one as f32;
                                    dt.round(if norm { head[d] * inv * wv } else { head[d] })
                                })
                                .collect();
                            out[o..o + hd].copy_from_slice(&sh);
                            if rope {
                                for p in 0..pairs {
                                    let (c, sn) = (cos[s * pairs + p], sin[s * pairs + p]);
                                    let (x0, x1) = (sh[p], sh[p + pairs]);
                                    out[o + p] = dt.round(c * x0 - sn * x1);
                                    out[o + p + pairs] = dt.round(sn * x0 + c * x1);
                                }
                            }
                        }
                    }
                    out
                };
                let what = format!(
                    "qk_rms_rope_split_half {dt:?} rot_dim={rot_dim} w={has_w} eps={eps} add_one={add_one} rope={rope}"
                );
                assert_close(
                    &format!("{what} q"),
                    &dt.read(&dq, q.len()),
                    &reference(&q, q_stride, h_q, &qw),
                    1e-3,
                    dt.rtol(),
                );
                assert_close(
                    &format!("{what} k"),
                    &dt.read(&dk, k.len()),
                    &reference(&k, k_stride, h_k, &kw),
                    1e-3,
                    dt.rtol(),
                );
            }
        }
    }
}

#[test]
fn strided_rms_split_rope_and_rms_rope_2x2_strided() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(7);
    let eps = 1e-6f32;
    let up = |v: &[f32]| gpu.u16s(&bf16s(v));

    let (rows, heads, hd) = (4usize, 3usize, 50usize);
    let dim = heads * hd;
    let half = hd / 2;
    let src_stride = 3 * dim + 7;
    let src = rng.vec_bf16(rows * src_stride, 2.0);
    let w = rng.vec_bf16(dim, 1.5);
    let cos = rng.vec(rows * heads * half, 1.0);
    let sin = rng.vec(rows * heads * half, 1.0);
    let (dsrc, dw, dcos, dsin) = (up(&src), up(&w), gpu.f32s(&cos), gpu.f32s(&sin));
    for (has_w, rope) in [(true, true), (false, true), (true, false), (false, false)] {
        let dst = gpu.zeros(rows * dim * 2);
        unsafe {
            kernels::dk_strided_rms_split_rope_bf16(
                dsrc.ptr(),
                src_stride as i64,
                opt(&dw, has_w),
                optf(&dcos, rope),
                optf(&dsin, rope),
                dst.ptr(),
                rows as i64,
                dim as i64,
                heads as i32,
                hd as i32,
                eps,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0f32; rows * dim];
        for r in 0..rows {
            let sr = &src[r * src_stride..r * src_stride + dim];
            let inv = inv_rms(sr, dim, eps);
            let wv = |i: usize| if has_w { w[i] } else { 1.0 };
            if rope {
                for h in 0..heads {
                    for p in 0..half {
                        let (i0, i1) = (h * hd + p, h * hd + p + half);
                        let x0 = rb(sr[i0] * inv * wv(i0));
                        let x1 = rb(sr[i1] * inv * wv(i1));
                        let t = (r * heads + h) * half + p;
                        want[r * dim + i0] = rb(cos[t] * x0 - sin[t] * x1);
                        want[r * dim + i1] = rb(cos[t] * x1 + sin[t] * x0);
                    }
                }
            } else {
                for c in 0..dim {
                    want[r * dim + c] = rb(sr[c] * inv * wv(c));
                }
            }
        }
        assert_close(
            &format!("strided_rms_split_rope w={has_w} rope={rope}"),
            &dst.read_bf16(rows * dim),
            &want,
            1e-3,
            1e-2,
        );
    }

    // [b, s] strided source and destination; the table covers the first rot_pairs pairs.
    let (bc, sc, heads, hd, rot_pairs) = (2usize, 3usize, 3usize, 100usize, 40usize);
    let dim = heads * hd;
    let (ss, sb) = (dim + 4, sc * (dim + 4) + 6);
    let (ds_, db_) = (dim + 2, sc * (dim + 2) + 8);
    let src = rng.vec_bf16(bc * sb, 2.0);
    let w = rng.vec_bf16(dim, 1.5);
    let dsrc = up(&src);
    let dw = up(&w);
    for freqs_b in [2usize, 1] {
        let freqs = rng.vec(freqs_b * sc * rot_pairs * 4, 1.0);
        let dfr = gpu.f32s(&freqs);
        // (norm_mode, weights, freqs)
        for (mode, has_w, has_f) in [
            (0, true, true),
            (1, true, true),
            (1, false, false),
            (2, true, true),
            (2, false, true),
        ] {
            let dst = gpu.zeros(bc * db_ * 2);
            unsafe {
                kernels::dk_rms_rope_2x2_strided_bf16(
                    dsrc.ptr(),
                    sb as i64,
                    ss as i64,
                    opt(&dw, has_w),
                    optf(&dfr, has_f),
                    freqs_b as i32,
                    rot_pairs as i32,
                    dst.ptr(),
                    db_ as i64,
                    ds_ as i64,
                    bc as i32,
                    sc as i32,
                    heads as i32,
                    hd as i32,
                    mode,
                    eps,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0f32; bc * db_];
            for b in 0..bc {
                for s in 0..sc {
                    let row = &src[b * sb + s * ss..b * sb + s * ss + dim];
                    let fb = if freqs_b <= 1 { 0 } else { b % freqs_b };
                    let fo = (fb * sc + s) * rot_pairs * 4;
                    let f_row = has_f.then(|| &freqs[fo..fo + rot_pairs * 4]);
                    let o = b * db_ + s * ds_;
                    if mode == 1 {
                        // The per-head weight is [head_dim], shared by every head.
                        for h in 0..heads {
                            let wh = has_w.then(|| &w[..hd]);
                            let y = head_rms_rope_2x2(
                                &row[h * hd..(h + 1) * hd],
                                wh,
                                f_row,
                                rot_pairs,
                                eps,
                            );
                            want[o + h * hd..o + h * hd + y.len()].copy_from_slice(&y);
                        }
                    } else {
                        let inv = inv_rms(row, dim, eps);
                        for gp in 0..dim / 2 {
                            let (mut x0, mut x1) = (row[2 * gp], row[2 * gp + 1]);
                            if mode == 2 {
                                x0 *= inv;
                                x1 *= inv;
                                if has_w {
                                    x0 *= w[2 * gp];
                                    x1 *= w[2 * gp + 1];
                                }
                            }
                            let (y0, y1) = rope_2x2(f_row, rot_pairs, gp % (hd / 2), x0, x1);
                            want[o + 2 * gp] = rb(y0);
                            want[o + 2 * gp + 1] = rb(y1);
                        }
                    }
                }
            }
            assert_close(
                &format!(
                    "rms_rope_2x2_strided mode={mode} w={has_w} freqs={has_f} freqs_b={freqs_b}"
                ),
                &dst.read_bf16(bc * db_),
                &want,
                1e-3,
                1e-2,
            );
        }
    }
}

#[test]
fn fused_qk_rms_rope_2x2_inplace_and_dual_stream_joint_pack() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(8);
    let eps = 1e-6f32;
    let up = |v: &[f32]| gpu.u16s(&bf16s(v));

    // Packed [Q (5 heads) | K (2 heads) | V (2 heads)] rows; 7 QK heads leave the last group
    // of four partly empty.
    let (bc, sc, nq, nkv, hd, rot_pairs, freqs_b) =
        (2usize, 3usize, 5usize, 2usize, 70usize, 30usize, 2usize);
    let (qs, qb) = ((nq + 2 * nkv) * hd + 6, sc * ((nq + 2 * nkv) * hd + 6) + 10);
    let k_off = nq * hd;
    let qkv = rng.vec_bf16(bc * qb, 2.0);
    let qw = rng.vec_bf16(hd, 1.5);
    let kw = rng.vec_bf16(hd, 1.5);
    let freqs = rng.vec(freqs_b * sc * rot_pairs * 4, 1.0);
    let (dqw, dkw, dfr) = (up(&qw), up(&kw), gpu.f32s(&freqs));
    // (k_compact, weights, freqs)
    for (compact, has_w, has_f) in [
        (false, true, true),
        (true, true, true),
        (true, false, false),
    ] {
        let dqkv = up(&qkv);
        let kc = gpu.zeros(bc * sc * nkv * hd * 2);
        unsafe {
            kernels::dk_fused_qk_rms_rope_2x2_inplace_bf16(
                dqkv.ptr(),
                qb as i64,
                qs as i64,
                k_off as i32,
                if compact { kc.ptr() } else { null_mut() },
                opt(&dqw, has_w),
                opt(&dkw, has_w),
                optf(&dfr, has_f),
                freqs_b as i32,
                rot_pairs as i32,
                bc as i32,
                sc as i32,
                nq as i32,
                nkv as i32,
                hd as i32,
                eps,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = qkv.clone();
        let mut want_kc = vec![0f32; bc * sc * nkv * hd];
        for b in 0..bc {
            for s in 0..sc {
                let fo = ((b % freqs_b) * sc + s) * rot_pairs * 4;
                let f_row = has_f.then(|| &freqs[fo..fo + rot_pairs * 4]);
                for h in 0..nq + nkv {
                    let is_k = h >= nq;
                    let o = b * qb + s * qs + if is_k { k_off + (h - nq) * hd } else { h * hd };
                    let w = has_w.then(|| if is_k { &kw[..] } else { &qw[..] });
                    let y = head_rms_rope_2x2(&qkv[o..o + hd], w, f_row, rot_pairs, eps);
                    if is_k && compact {
                        let co = ((b * sc + s) * nkv + h - nq) * hd;
                        want_kc[co..co + hd].copy_from_slice(&y);
                    } else {
                        want[o..o + hd].copy_from_slice(&y);
                    }
                }
            }
        }
        let what =
            format!("fused_qk_rms_rope_2x2_inplace compact={compact} w={has_w} freqs={has_f}");
        assert_close(
            &format!("{what} qkv"),
            &dqkv.read_bf16(qkv.len()),
            &want,
            1e-3,
            1e-2,
        );
        assert_close(
            &format!("{what} k_compact"),
            &kc.read_bf16(want_kc.len()),
            &want_kc,
            1e-3,
            1e-2,
        );
    }

    // Two streams [B, S, 3 * D] with their own strides, weights and PE tables.
    let (bc, s_txt, s_img, heads, hd, rot_pairs, freqs_b) =
        (2usize, 3usize, 4usize, 3usize, 66usize, 30usize, 2usize);
    let d = heads * hd;
    let s_tot = s_txt + s_img;
    let (ts, tb) = (3 * d + 5, s_txt * (3 * d + 5) + 3);
    let (is_, ib) = (3 * d + 1, s_img * (3 * d + 1) + 9);
    let jb = s_tot * d + 12;
    let txt = rng.vec_bf16(bc * tb, 2.0);
    let img = rng.vec_bf16(bc * ib, 2.0);
    let ws: Vec<Vec<f32>> = (0..4).map(|_| rng.vec_bf16(hd, 1.5)).collect();
    let pe_txt = rng.vec(freqs_b * s_txt * rot_pairs * 4, 1.0);
    let pe_img = rng.vec(freqs_b * s_img * rot_pairs * 4, 1.0);
    let (dtxt, dimg, dpt, dpi) = (up(&txt), up(&img), gpu.f32s(&pe_txt), gpu.f32s(&pe_img));
    let dws: Vec<Buf> = ws.iter().map(|w| up(w)).collect();
    // (txt weights, pe_txt, img weights, pe_img)
    for c in [[true; 4], [false, true, true, false]] {
        let (jq, jk, jv) = (
            gpu.zeros(bc * jb * 2),
            gpu.zeros(bc * jb * 2),
            gpu.zeros(bc * jb * 2),
        );
        unsafe {
            kernels::dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                dtxt.ptr(),
                tb as i64,
                ts as i64,
                opt(&dws[0], c[0]),
                opt(&dws[1], c[0]),
                optf(&dpt, c[1]),
                dimg.ptr(),
                ib as i64,
                is_ as i64,
                opt(&dws[2], c[2]),
                opt(&dws[3], c[2]),
                optf(&dpi, c[3]),
                freqs_b as i32,
                rot_pairs as i32,
                jq.ptr(),
                jk.ptr(),
                jv.ptr(),
                jb as i64,
                bc as i32,
                s_txt as i32,
                s_img as i32,
                heads as i32,
                hd as i32,
                eps,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = [
            vec![0f32; bc * jb],
            vec![0f32; bc * jb],
            vec![0f32; bc * jb],
        ];
        for b in 0..bc {
            for sj in 0..s_tot {
                let img_row = sj >= s_txt;
                let (sl, src, so, s_len, pe, has_w, has_pe, wq, wk) = if img_row {
                    let sl = sj - s_txt;
                    (
                        sl,
                        &img,
                        b * ib + sl * is_,
                        s_img,
                        &pe_img,
                        c[2],
                        c[3],
                        &ws[2],
                        &ws[3],
                    )
                } else {
                    (
                        sj,
                        &txt,
                        b * tb + sj * ts,
                        s_txt,
                        &pe_txt,
                        c[0],
                        c[1],
                        &ws[0],
                        &ws[1],
                    )
                };
                let fo = ((b % freqs_b) * s_len + sl) * rot_pairs * 4;
                let f_row = has_pe.then(|| &pe[fo..fo + rot_pairs * 4]);
                for h in 0..heads {
                    let o = b * jb + sj * d + h * hd;
                    for (comp, w) in [(0usize, wq), (1, wk)] {
                        let i = so + comp * d + h * hd;
                        let y = head_rms_rope_2x2(
                            &src[i..i + hd],
                            has_w.then_some(&w[..]),
                            f_row,
                            rot_pairs,
                            eps,
                        );
                        want[comp][o..o + hd].copy_from_slice(&y);
                    }
                    let i = so + 2 * d + h * hd;
                    want[2][o..o + hd].copy_from_slice(&src[i..i + hd]);
                }
            }
        }
        for (name, buf, w) in [
            ("q", &jq, &want[0]),
            ("k", &jk, &want[1]),
            ("v", &jv, &want[2]),
        ] {
            assert_close(
                &format!("joint_pack case={c:?} {name}"),
                &buf.read_bf16(w.len()),
                w,
                1e-3,
                1e-2,
            );
        }
    }
}
