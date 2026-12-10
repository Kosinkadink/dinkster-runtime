//! Elementwise activations, residual and gate epilogues, scaling, transposes, concatenation and
//! row softmax: device results against host references written from the CUDA kernels.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null;

type UnaryLaunch = unsafe fn(*const c_void, *mut c_void, i64, *mut c_void);

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_560_802_865_4 * (x + 0.044715 * x * x * x)).tanh())
}

fn quick_gelu(x: f32) -> f32 {
    x / (1.0 + (-1.702 * x).exp())
}

fn relu(x: f32) -> f32 {
    if x > 0.0 {
        x
    } else {
        0.0
    }
}

/// erf summed as a Taylor series in f64 and rounded to FP32, standing in for CUDA's `erff`.
/// For |x| >= 4 the FP32 result is exactly +-1.
fn erf(x: f32) -> f32 {
    let x = x as f64;
    if x.abs() >= 4.0 {
        return x.signum() as f32;
    }
    let x2 = x * x;
    let (mut term, mut sum) = (x, x);
    for n in 1..400 {
        term *= -x2 / n as f64;
        let t = term / (2 * n + 1) as f64;
        sum += t;
        if t.abs() < 1e-20 {
            break;
        }
    }
    (sum * std::f64::consts::FRAC_2_SQRT_PI) as f32
}

fn gelu_exact(x: f32) -> f32 {
    0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2))
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

#[test]
fn unary_activations_bf16_f16_f32() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(1);
    let n = 4099usize;
    let mut x = rng.vec_bf16(n, 6.0);
    x[..4].copy_from_slice(&[0.0, -0.0, 9.0, -9.0]);
    let dx = gpu.u16s(&bf16s(&x));
    let cases: [(&str, UnaryLaunch, fn(f32) -> f32); 5] = [
        ("silu_bf16", kernels::dk_silu_bf16, silu),
        ("gelu_tanh_bf16", kernels::dk_gelu_tanh_bf16, gelu_tanh),
        ("relu_bf16", kernels::dk_relu_bf16, relu),
        ("gelu_exact_bf16", kernels::dk_gelu_exact_bf16, gelu_exact),
        ("quick_gelu_bf16", kernels::dk_quick_gelu_bf16, quick_gelu),
    ];
    for (name, launch, host) in cases {
        let out = gpu.zeros(n * 2);
        unsafe { launch(dx.ptr(), out.ptr(), n as i64, gpu.stream()) };
        gpu.sync();
        let want: Vec<f32> = x.iter().map(|&v| rb(host(v))).collect();
        assert_close(name, &out.read_bf16(n), &want, 1e-6, 1e-2);
    }

    let xh = rng.vec_f16(n, 6.0);
    let dxh = gpu.u16s(&f16s(&xh));
    let out = gpu.zeros(n * 2);
    unsafe { kernels::dk_gelu_tanh_f16(dxh.ptr(), out.ptr(), n as i64, gpu.stream()) };
    gpu.sync();
    let want: Vec<f32> = xh.iter().map(|&v| rh(gelu_tanh(v))).collect();
    assert_close("gelu_tanh_f16", &out.read_f16(n), &want, 1e-6, 2e-3);

    let xf = rng.vec(n, 6.0);
    let dxf = gpu.f32s(&xf);
    let out = gpu.zeros(n * 4);
    unsafe {
        kernels::dk_silu_f32(
            dxf.ptr() as *const f32,
            out.ptr() as *mut f32,
            n as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = xf.iter().map(|&v| silu(v)).collect();
    assert_close("silu_f32", &out.read_f32(n), &want, 1e-7, 1e-5);

    // More elements than the launcher's capped grid has threads, so the grid-stride loop wraps.
    let big = 1_200_003usize;
    let xb = rng.vec_bf16(big, 4.0);
    let dxb = gpu.u16s(&bf16s(&xb));
    let out = gpu.zeros(big * 2);
    unsafe { kernels::dk_silu_bf16(dxb.ptr(), out.ptr(), big as i64, gpu.stream()) };
    gpu.sync();
    let want: Vec<f32> = xb.iter().map(|&v| rb(silu(v))).collect();
    assert_close(
        "silu_bf16 grid-stride",
        &out.read_bf16(big),
        &want,
        1e-6,
        1e-2,
    );
}

#[test]
fn vision_act_f32_all_modes() {
    let Some(gpu) = Gpu::open() else { return };
    // A dense sweep of [-6, 6] covers both ranges of the device erf.
    let n = 20011usize;
    let x: Vec<f32> = (0..n)
        .map(|i| -6.0 + 12.0 * i as f32 / (n - 1) as f32)
        .collect();
    let dx = gpu.f32s(&x);
    for mode in 0..4 {
        let out = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_vision_act_f32(
                dx.ptr() as *const f32,
                out.ptr() as *mut f32,
                n as i64,
                mode,
                gpu.stream(),
            )
        };
        gpu.sync();
        let f: fn(f32) -> f32 = match mode {
            0 => gelu_exact,
            1 => quick_gelu,
            _ => gelu_tanh,
        };
        let want: Vec<f32> = x.iter().map(|&v| f(v)).collect();
        let got = out.read_f32(n);
        // 1 + erf / 1 + tanh cancel for negative inputs, so a 1-ulp difference near -1 shows up
        // as an absolute error of about |x| * 6e-8.
        assert_close(&format!("vision_act mode {mode}"), &got, &want, 1e-6, 1e-5);
        if mode == 0 {
            // Without cancellation the exact GELU pins the device erf to within a few ulp.
            let pos = n / 2;
            assert_close(
                "vision_act exact GELU, x >= 0",
                &got[pos..],
                &want[pos..],
                0.0,
                4e-7,
            );
        }
    }
}

#[test]
fn gated_activations_swiglu_geglu_flux_mlp() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(2);

    for &(rows, half) in &[(7usize, 37usize), (3, 64)] {
        let x = rng.vec_bf16(rows * 2 * half, 5.0);
        let want: Vec<f32> = (0..rows * half)
            .map(|i| {
                let (r, c) = (i / half, i % half);
                silu(x[r * 2 * half + c]) * x[r * 2 * half + half + c]
            })
            .collect();
        let dx = gpu.u16s(&bf16s(&x));
        let out = gpu.zeros(rows * half * 2);
        unsafe {
            kernels::dk_swiglu_bf16(dx.ptr(), out.ptr(), rows as i64, half as i64, gpu.stream())
        };
        gpu.sync();
        let wb: Vec<f32> = want.iter().map(|&v| rb(v)).collect();
        assert_close(
            &format!("swiglu_bf16 {rows}x{half}"),
            &out.read_bf16(rows * half),
            &wb,
            1e-6,
            1e-2,
        );

        let xh: Vec<f32> = x.iter().map(|&v| rh(v)).collect();
        let want: Vec<f32> = (0..rows * half)
            .map(|i| {
                let (r, c) = (i / half, i % half);
                rh(silu(xh[r * 2 * half + c]) * xh[r * 2 * half + half + c])
            })
            .collect();
        let dxh = gpu.u16s(&f16s(&xh));
        let out = gpu.zeros(rows * half * 2);
        unsafe {
            kernels::dk_swiglu_f16(dxh.ptr(), out.ptr(), rows as i64, half as i64, gpu.stream())
        };
        gpu.sync();
        assert_close(
            &format!("swiglu_f16 {rows}x{half}"),
            &out.read_f16(rows * half),
            &want,
            1e-6,
            2e-3,
        );
    }

    // GEGLU: x * gelu_exact(gate) with the gate in the second half. 40 columns take the
    // 8-element chunks, 43 (kept for the split variant below) the element-wise kernel.
    for (rows, dim) in [(7usize, 40usize), (5, 43)] {
        let p = rng.vec_bf16(rows * 2 * dim, 4.0);
        let dp = gpu.u16s(&bf16s(&p));
        let out = gpu.zeros(rows * dim * 2);
        unsafe {
            kernels::dk_geglu_bf16(dp.ptr(), out.ptr(), rows as i64, dim as i32, gpu.stream())
        };
        gpu.sync();
        let want: Vec<f32> = (0..rows * dim)
            .map(|i| {
                let (r, c) = (i / dim, i % dim);
                rb(p[r * 2 * dim + c] * gelu_exact(p[r * 2 * dim + dim + c]))
            })
            .collect();
        assert_close(
            &format!("geglu_bf16 dim={dim}"),
            &out.read_bf16(rows * dim),
            &want,
            1e-6,
            1e-2,
        );
    }
    let (rows, dim) = (5usize, 43usize);
    let p = rng.vec_bf16(rows * 2 * dim, 4.0);
    let dp = gpu.u16s(&bf16s(&p));

    // Split GEGLU: act(first half) * second half.
    for mode in [0, 1, 2, 5] {
        let act: fn(f32) -> f32 = match mode {
            0 => gelu_tanh,
            1 => gelu_exact,
            _ => relu,
        };
        let out = gpu.zeros(rows * dim * 2);
        unsafe {
            kernels::dk_geglu_split_bf16(
                dp.ptr(),
                out.ptr(),
                rows as i64,
                dim as i32,
                mode,
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<f32> = (0..rows * dim)
            .map(|i| {
                let (r, c) = (i / dim, i % dim);
                rb(act(p[r * 2 * dim + c]) * p[r * 2 * dim + dim + c])
            })
            .collect();
        assert_close(
            &format!("geglu_split_bf16 mode {mode}"),
            &out.read_bf16(rows * dim),
            &want,
            1e-6,
            1e-2,
        );
    }

    // Flux MLP activation between row-strided buffers; the destination starts d_off elements into
    // its allocation and everything outside the written columns keeps its sentinel. The second
    // shape is 8-element aligned throughout and takes the vector kernel.
    for &(rows, hidden, s_stride, d_stride, d_off) in
        &[(6usize, 21usize, 47usize, 29usize, 3usize), (6, 24, 56, 32, 8)]
    {
    let src = rng.vec_bf16(rows * s_stride, 4.0);
    let ds = gpu.u16s(&bf16s(&src));
    let d_len = d_off + rows * d_stride;
    for act in [0, 1, 2, 3] {
        let dst = gpu.u16s(&bf16s(&vec![7.0; d_len]));
        unsafe {
            kernels::dk_flux_mlp_act_strided_bf16(
                ds.ptr(),
                s_stride as i64,
                dst.at(d_off * 2),
                d_stride as i64,
                rows as i64,
                hidden as i32,
                act,
                gpu.stream(),
            )
        };
        gpu.sync();
        let mut want = vec![7.0f32; d_len];
        for r in 0..rows {
            for c in 0..hidden {
                let x1 = src[r * s_stride + c];
                let x2 = src[r * s_stride + hidden + c];
                let y = match act {
                    1 => silu(x1) * x2,
                    2 => silu(x2) * x1,
                    _ => gelu_tanh(x1),
                };
                want[d_off + r * d_stride + c] = rb(y);
            }
        }
        assert_close(
            &format!("flux_mlp_act_strided hidden {hidden} act {act}"),
            &dst.read_bf16(d_len),
            &want,
            1e-6,
            1e-2,
        );
    }
    }
}

#[test]
fn residual_adds_and_gated_residuals() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(3);

    // In-place adds; the BF16 destination is an interior pointer 5 elements in.
    let (n, off) = (1029usize, 5usize);
    let d = rng.vec_bf16(off + n, 3.0);
    let s = rng.vec_bf16(n, 3.0);
    let (dd, dsrc) = (gpu.u16s(&bf16s(&d)), gpu.u16s(&bf16s(&s)));
    unsafe { kernels::dk_add_inplace_bf16(dd.at(off * 2), dsrc.ptr(), n as i64, gpu.stream()) };
    gpu.sync();
    let mut want = d.clone();
    for i in 0..n {
        want[off + i] = rb(d[off + i] + s[i]);
    }
    assert_close("add_inplace_bf16", &dd.read_bf16(off + n), &want, 0.0, 1e-2);

    let dh = rng.vec_f16(n, 3.0);
    let sh = rng.vec_f16(n, 3.0);
    let (ddh, dsh) = (gpu.u16s(&f16s(&dh)), gpu.u16s(&f16s(&sh)));
    unsafe { kernels::dk_add_inplace_f16(ddh.ptr(), dsh.ptr(), n as i64, gpu.stream()) };
    gpu.sync();
    let want: Vec<f32> = (0..n).map(|i| rh(dh[i] + sh[i])).collect();
    assert_close("add_inplace_f16", &ddh.read_f16(n), &want, 0.0, 2e-3);

    let df = rng.vec(n, 3.0);
    let sf = rng.vec(n, 3.0);
    let (ddf, dsf) = (gpu.f32s(&df), gpu.f32s(&sf));
    unsafe {
        kernels::dk_add_inplace_f32(
            ddf.ptr() as *mut f32,
            dsf.ptr() as *const f32,
            n as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..n).map(|i| df[i] + sf[i]).collect();
    assert_close("add_inplace_f32", &ddf.read_f32(n), &want, 0.0, 0.0);

    // Residual epilogues over an asymmetric [rows, dim].
    let (rows, dim, nseg) = (11usize, 37usize, 3usize);
    let x = rng.vec_bf16(rows * dim, 4.0);
    let br = rng.vec_bf16(rows * dim, 4.0);
    let (dbr, gates) = (gpu.u16s(&bf16s(&br)), rng.vec(nseg * dim, 1.5));
    let seg: Vec<i32> = (0..rows)
        .map(|_| (rng.next_u32() % nseg as u32) as i32)
        .collect();
    let dx = gpu.u16s(&bf16s(&x));
    let (dg, dseg) = (gpu.f32s(&gates), gpu.i32s(&seg));
    unsafe {
        kernels::dk_gated_residual_segmented_bf16(
            dx.ptr(),
            dbr.ptr(),
            dg.ptr() as *const f32,
            dseg.ptr() as *const i32,
            rows as i64,
            dim as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..rows * dim)
        .map(|i| {
            let (m, c) = (i / dim, i % dim);
            rb(x[i] + gates[seg[m] as usize * dim + c] * br[i])
        })
        .collect();
    assert_close(
        "gated_residual_segmented_bf16",
        &dx.read_bf16(rows * dim),
        &want,
        1e-6,
        1e-2,
    );

    let gate_row = rng.vec_bf16(dim, 1.5);
    let dx = gpu.u16s(&bf16s(&x));
    let dgr = gpu.u16s(&bf16s(&gate_row));
    unsafe {
        kernels::dk_uniform_gated_residual_bf16(
            dx.ptr(),
            dbr.ptr(),
            dgr.ptr(),
            rows as i64,
            dim as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..rows * dim)
        .map(|i| rb(x[i] + gate_row[i % dim] * br[i]))
        .collect();
    assert_close(
        "uniform_gated_residual_bf16",
        &dx.read_bf16(rows * dim),
        &want,
        1e-6,
        1e-2,
    );

    let xh: Vec<f32> = x.iter().map(|&v| rh(v)).collect();
    let bh: Vec<f32> = br.iter().map(|&v| rh(v)).collect();
    let scale = rng.vec(dim, 1.5);
    let (dxh, dbh, dsc) = (gpu.u16s(&f16s(&xh)), gpu.u16s(&f16s(&bh)), gpu.f32s(&scale));
    unsafe {
        kernels::dk_scaled_residual_f16(
            dxh.ptr(),
            dbh.ptr(),
            dsc.ptr() as *const f32,
            rows as i64,
            dim as i64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..rows * dim)
        .map(|i| rh(xh[i] + scale[i % dim] * bh[i]))
        .collect();
    assert_close(
        "scaled_residual_f16",
        &dxh.read_f16(rows * dim),
        &want,
        1e-6,
        2e-3,
    );

    // Bias and residual are each optional. 45 columns take the element-wise kernel, 40 the
    // 8-element chunks (5 chunks per row, so chunk columns wrap mid-vector of bias float4s).
    for (rows, cols) in [(9usize, 45usize), (11, 40)] {
        let rs = 0.7f32;
        let y = rng.vec_bf16(rows * cols, 3.0);
        let bias = rng.vec(cols, 2.0);
        let resid = rng.vec_bf16(rows * cols, 3.0);
        let (dbias, dres) = (gpu.f32s(&bias), gpu.u16s(&bf16s(&resid)));
        for (use_bias, use_res) in [(false, false), (true, false), (false, true), (true, true)] {
            let dy = gpu.u16s(&bf16s(&y));
            unsafe {
                kernels::dk_bias_add_residual_bf16(
                    dy.ptr(),
                    if use_bias {
                        dbias.ptr() as *const f32
                    } else {
                        null()
                    },
                    if use_res { dres.ptr() } else { null() },
                    rows as i64,
                    cols as i32,
                    rs,
                    gpu.stream(),
                )
            };
            gpu.sync();
            let want: Vec<f32> = (0..rows * cols)
                .map(|i| {
                    let mut v = y[i];
                    if use_bias {
                        v += bias[i % cols];
                    }
                    if use_res {
                        v = rs.mul_add(resid[i], v);
                    }
                    rb(v)
                })
                .collect();
            assert_close(
                &format!("bias_add_residual cols={cols} bias={use_bias} resid={use_res}"),
                &dy.read_bf16(rows * cols),
                &want,
                1e-6,
                1e-2,
            );
        }
    }
}

#[test]
fn scaling_scale_shift_and_head_gate() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(4);

    let n = 1001usize;
    let x = rng.vec_bf16(n, 5.0);
    let dx = gpu.u16s(&bf16s(&x));
    unsafe { kernels::dk_scale_bf16(dx.ptr(), 0.37, n as i64, gpu.stream()) };
    gpu.sync();
    let want: Vec<f32> = x.iter().map(|&v| rb(v * 0.37)).collect();
    assert_close("scale_bf16", &dx.read_bf16(n), &want, 0.0, 1e-2);

    // A zero scale returns before launching: the infinity in src would otherwise give NaN.
    let src = rng.vec_bf16(n, 5.0);
    let mut src_inf = src.clone();
    src_inf[10] = f32::INFINITY;
    for scale in [0.0f32, -1.3] {
        let dsrc = gpu.u16s(&bf16s(if scale == 0.0 { &src_inf } else { &src }));
        let dd = gpu.u16s(&bf16s(&x));
        unsafe { kernels::dk_scaled_add_bf16(dd.ptr(), dsrc.ptr(), scale, n as i64, gpu.stream()) };
        gpu.sync();
        let want: Vec<f32> = if scale == 0.0 {
            x.clone()
        } else {
            (0..n).map(|i| rb(x[i] + scale * src[i])).collect()
        };
        assert_close(
            &format!("scaled_add_bf16 scale {scale}"),
            &dd.read_bf16(n),
            &want,
            1e-6,
            1e-2,
        );
    }

    // Segmented scale/shift with and without seg_ids (row 0 of the tables without them).
    let (rows, dim, nseg) = (9usize, 35usize, 4usize);
    let x = rng.vec_bf16(rows * dim, 3.0);
    let shift = rng.vec(nseg * dim, 2.0);
    let scale = rng.vec(nseg * dim, 1.0);
    let seg: Vec<i32> = (0..rows)
        .map(|_| (rng.next_u32() % nseg as u32) as i32)
        .collect();
    let (dx, dsh, dsc, dseg) = (
        gpu.u16s(&bf16s(&x)),
        gpu.f32s(&shift),
        gpu.f32s(&scale),
        gpu.i32s(&seg),
    );
    for with_seg in [true, false] {
        let out = gpu.zeros(rows * dim * 2);
        unsafe {
            kernels::dk_scale_shift_segmented_bf16(
                dx.ptr(),
                dsh.ptr() as *const f32,
                dsc.ptr() as *const f32,
                if with_seg {
                    dseg.ptr() as *const i32
                } else {
                    null()
                },
                out.ptr(),
                rows as i64,
                dim as i64,
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<f32> = (0..rows * dim)
            .map(|i| {
                let (m, d) = (i / dim, i % dim);
                let t = if with_seg { seg[m] as usize } else { 0 } * dim + d;
                rb(rb(x[i] * (1.0 + rb(scale[t]))) + rb(shift[t]))
            })
            .collect();
        assert_close(
            &format!("scale_shift_segmented with_seg={with_seg}"),
            &out.read_bf16(rows * dim),
            &want,
            1e-6,
            1e-2,
        );
    }

    // out[r, h, :] *= 2 * sigmoid(gate[r, h]) with the gate rounded to BF16.
    let (rows, heads, hd) = (6usize, 5usize, 19usize);
    let o = rng.vec_bf16(rows * heads * hd, 3.0);
    let gl = rng.vec_bf16(rows * heads, 4.0);
    let (dout, dgl) = (gpu.u16s(&bf16s(&o)), gpu.u16s(&bf16s(&gl)));
    unsafe {
        kernels::dk_apply_head_sigmoid_gate_bf16(
            dout.ptr(),
            dgl.ptr(),
            rows as i64,
            heads as i32,
            hd as i32,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..rows * heads * hd)
        .map(|i| {
            let g = rb(2.0 / (1.0 + (-gl[i / hd]).exp()));
            rb(o[i] * g)
        })
        .collect();
    assert_close(
        "apply_head_sigmoid_gate_bf16",
        &dout.read_bf16(rows * heads * hd),
        &want,
        1e-6,
        1e-2,
    );
}

#[test]
fn negate_clamp_snake_and_pdd_combine() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(5);

    // Negation flips exactly the sign bit; codes 1 = BF16, 2 = FP16, anything else FP32.
    let n = 517usize;
    let v = rng.vec(n, 3.0);
    for code in [1, 2] {
        let bits = if code == 1 { bf16s(&v) } else { f16s(&v) };
        let d = gpu.u16s(&bits);
        unsafe { kernels::dk_negate_inplace_any(d.ptr(), n as i64, code, gpu.stream()) };
        gpu.sync();
        let want: Vec<u16> = bits.iter().map(|b| b ^ 0x8000).collect();
        assert_eq!(d.read_u16(n), want, "negate_inplace_any code {code}");
    }
    for code in [0, 7] {
        let d = gpu.f32s(&v);
        unsafe { kernels::dk_negate_inplace_any(d.ptr(), n as i64, code, gpu.stream()) };
        gpu.sync();
        let want: Vec<f32> = v.iter().map(|x| -x).collect();
        assert_eq!(d.read_f32(n), want, "negate_inplace_any code {code}");
    }

    // A NaN product clamps to lo, as fmaxf(lo, NaN) does.
    let mut x = rng.vec(n, 4.0);
    x[5] = f32::NAN;
    let dx = gpu.f32s(&x);
    let (scale, lo, hi) = (1.7f32, -2.0f32, 3.0f32);
    unsafe {
        kernels::dk_clamp_scale_f32(dx.ptr() as *mut f32, scale, lo, hi, n as i64, gpu.stream())
    };
    gpu.sync();
    let want: Vec<f32> = x.iter().map(|&v| hi.min(lo.max(v * scale))).collect();
    assert_close("clamp_scale_f32", &dx.read_f32(n), &want, 0.0, 0.0);

    // Snake over [B, C, L] with per-channel alpha / beta, raw and log-parameterized.
    let (b, c, l) = (3usize, 5usize, 41usize);
    let x = rng.vec(b * c * l, 3.0);
    let dx = gpu.f32s(&x);
    for is_log in [0, 1] {
        let (alpha, beta): (Vec<f32>, Vec<f32>) = if is_log == 1 {
            (rng.vec(c, 1.0), rng.vec(c, 1.0))
        } else {
            (
                (0..c).map(|_| 1.1 + rng.f32(0.9)).collect(),
                (0..c).map(|_| 1.1 + rng.f32(0.9)).collect(),
            )
        };
        let (da, db) = (gpu.f32s(&alpha), gpu.f32s(&beta));
        let out = gpu.zeros(b * c * l * 4);
        unsafe {
            kernels::dk_snake_f32(
                dx.ptr() as *const f32,
                da.ptr() as *const f32,
                db.ptr() as *const f32,
                out.ptr() as *mut f32,
                b as i32,
                c as i32,
                l as i32,
                is_log,
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<f32> = (0..b * c * l)
            .map(|i| {
                let ch = (i / l) % c;
                let (a, bv) = if is_log == 1 {
                    (alpha[ch].exp(), beta[ch].exp())
                } else {
                    (alpha[ch], beta[ch])
                };
                let s = (a * x[i]).sin();
                x[i] + (s * s) / (bv + 1e-9)
            })
            .collect();
        assert_close(
            &format!("snake_f32 is_log={is_log}"),
            &out.read_f32(b * c * l),
            &want,
            1e-6,
            1e-5,
        );
    }

    // Weighted combination of at most 8 steps; without weights the first step passes through.
    let (rows, patch) = (13usize, 29usize);
    let weights: [f32; 8] = [0.5, -0.25, 1.5, 0.125, -0.75, 2.0, 0.3, -1.1];
    for (steps, use_w) in [(3usize, true), (10, true), (3, false)] {
        let raw = rng.vec(rows * steps * patch, 2.0);
        let draw = gpu.f32s(&raw);
        let out = gpu.zeros(rows * patch * 4);
        unsafe {
            kernels::dk_pdd_head_combine_f32(
                draw.ptr() as *const f32,
                out.ptr() as *mut f32,
                rows as i64,
                steps as i32,
                patch as i32,
                if use_w { weights.as_ptr() } else { null() },
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<f32> = (0..rows * patch)
            .map(|i| {
                let (r, d) = (i / patch, i % patch);
                if !use_w {
                    return raw[r * steps * patch + d];
                }
                (0..steps.min(8)).fold(0.0f32, |acc, k| {
                    weights[k].mul_add(raw[(r * steps + k) * patch + d], acc)
                })
            })
            .collect();
        assert_close(
            &format!("pdd_head_combine steps={steps} weights={use_w}"),
            &out.read_f32(rows * patch),
            &want,
            1e-6,
            1e-5,
        );
    }
}

#[test]
fn lora_lane_scaling_and_masked_tail() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(6);

    let (lanes, s_tok, rank, n_ad) = (3usize, 17usize, 23usize, 4usize);
    let total = lanes * s_tok * rank;
    let mid = rng.vec_bf16(total, 3.0);
    let hook = rng.vec(lanes * n_ad, 2.0);
    let ids: Vec<i32> = (0..rank)
        .map(|_| (rng.next_u32() % n_ad as u32) as i32)
        .collect();
    let mask_s = rng.vec(s_tok, 1.0);
    let mask_ls = rng.vec(lanes * s_tok, 1.0);
    let (dhook, dids) = (gpu.f32s(&hook), gpu.i32s(&ids));
    let (dms, dmls) = (gpu.f32s(&mask_s), gpu.f32s(&mask_ls));
    for (mask, lane_dim) in [(None, 0), (Some(&dms), 0), (Some(&dmls), 1)] {
        let dmid = gpu.u16s(&bf16s(&mid));
        unsafe {
            kernels::dk_scale_bypass_lora_lanes_bf16(
                dmid.ptr(),
                dhook.ptr() as *const f32,
                dids.ptr() as *const i32,
                mask.map_or(null(), |m| m.ptr() as *const f32),
                lanes as i32,
                s_tok as i32,
                rank as i32,
                n_ad as i32,
                lane_dim,
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<f32> = (0..total)
            .map(|i| {
                let (r, s, lane) = (i % rank, (i / rank) % s_tok, i / (rank * s_tok));
                let mut sc = hook[lane * n_ad + ids[r] as usize];
                if mask.is_some() {
                    sc *= if lane_dim == 1 {
                        mask_ls[lane * s_tok + s]
                    } else {
                        mask_s[s]
                    };
                }
                rb(mid[i] * sc)
            })
            .collect();
        assert_close(
            &format!(
                "scale_bypass_lora_lanes mask={} lane_dim={lane_dim}",
                mask.is_some()
            ),
            &dmid.read_bf16(total),
            &want,
            1e-6,
            1e-2,
        );
    }

    // Rows at or past each batch's valid length become zero; a NULL length table is a no-op.
    let (b, s, dim) = (4usize, 13usize, 21usize);
    let x = rng.vec_bf16(b * s * dim, 3.0);
    let valid = [0i32, 5, 13, 20];
    let dvalid = gpu.i32s(&valid);
    let dx = gpu.u16s(&bf16s(&x));
    unsafe {
        kernels::dk_zero_masked_tail_bf16(
            dx.ptr(),
            dvalid.ptr() as *const i32,
            b as i32,
            s as i32,
            dim as i32,
            gpu.stream(),
        )
    };
    unsafe {
        kernels::dk_zero_masked_tail_bf16(
            dx.ptr(),
            null(),
            b as i32,
            s as i32,
            dim as i32,
            gpu.stream(),
        )
    };
    gpu.sync();
    let want: Vec<f32> = (0..b * s * dim)
        .map(|i| {
            let row = i / dim;
            if (row % s) as i32 >= valid[row / s] {
                0.0
            } else {
                x[i]
            }
        })
        .collect();
    assert_close(
        "zero_masked_tail_bf16",
        &dx.read_bf16(b * s * dim),
        &want,
        0.0,
        0.0,
    );
}

#[test]
fn concat_and_transposes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(7);

    for &(rows, ca, cb) in &[(11usize, 13usize, 6usize), (4, 16, 8)] {
        let a = bf16s(&rng.vec(rows * ca, 3.0));
        let bb = bf16s(&rng.vec(rows * cb, 3.0));
        let (da, db) = (gpu.u16s(&a), gpu.u16s(&bb));
        let out = gpu.zeros(rows * (ca + cb) * 2);
        unsafe {
            kernels::dk_concat_last_dim_bf16(
                da.ptr(),
                ca as i32,
                db.ptr(),
                cb as i32,
                out.ptr(),
                rows as i64,
                gpu.stream(),
            )
        };
        gpu.sync();
        let want: Vec<u16> = (0..rows)
            .flat_map(|r| {
                a[r * ca..(r + 1) * ca]
                    .iter()
                    .chain(&bb[r * cb..(r + 1) * cb])
                    .copied()
            })
            .collect();
        assert_eq!(
            out.read_u16(rows * (ca + cb)),
            want,
            "concat_last_dim {rows}x({ca}+{cb})"
        );
    }

    // [rows, cols] -> [cols, rows]; dtype codes 0 FP32, 1 FP16, anything else BF16.
    let (rows, cols) = (37usize, 53usize);
    let n = rows * cols;
    let v = rng.vec(n, 4.0);
    let tr = |i: usize| (i % cols) * rows + i / cols;
    let src_of = |code: i32| -> (Buf, Vec<f32>) {
        match code {
            0 => (gpu.f32s(&v), v.clone()),
            1 => (gpu.u16s(&f16s(&v)), v.iter().map(|&x| rh(x)).collect()),
            _ => (gpu.u16s(&bf16s(&v)), v.iter().map(|&x| rb(x)).collect()),
        }
    };
    for code in [0, 1, 2, 5] {
        let (dsrc, vals) = src_of(code);
        let out = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_transpose_to_f32(
                dsrc.ptr(),
                out.ptr() as *mut f32,
                rows as i64,
                cols as i64,
                code,
                gpu.stream(),
            )
        };
        gpu.sync();
        let mut want = vec![0.0f32; n];
        for i in 0..n {
            want[tr(i)] = vals[i];
        }
        assert_eq!(out.read_f32(n), want, "transpose_to_f32 code {code}");

        let out = gpu.zeros(n * 2);
        unsafe {
            kernels::dk_transpose_to_bf16(
                dsrc.ptr(),
                out.ptr(),
                rows as i64,
                cols as i64,
                code,
                gpu.stream(),
            )
        };
        gpu.sync();
        let mut want = vec![0u16; n];
        for i in 0..n {
            want[tr(i)] = f32_to_bf16(vals[i]);
        }
        assert_eq!(out.read_u16(n), want, "transpose_to_bf16 code {code}");
    }

    let (dsrc, vals) = src_of(2);
    for code in [0, 1, 2, 5] {
        let out = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_transpose_from_bf16(
                dsrc.ptr(),
                out.ptr(),
                rows as i64,
                cols as i64,
                code,
                gpu.stream(),
            )
        };
        gpu.sync();
        let mut want = vec![0.0f32; n];
        for i in 0..n {
            want[tr(i)] = vals[i];
        }
        let want_bytes = match code {
            0 => f32_bytes(&want),
            1 => f16s(&want).iter().flat_map(|h| h.to_le_bytes()).collect(),
            _ => bf16s(&want).iter().flat_map(|h| h.to_le_bytes()).collect(),
        };
        assert_eq!(
            out.read_u8(want_bytes.len()),
            want_bytes,
            "transpose_from_bf16 code {code}"
        );
    }
}

#[test]
fn softmax_rows_short_long_and_very_negative() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(8);
    // The CUDA block reduction pads its second stage with 0, so the subtracted maximum is
    // max(row max, 0): a row entirely below about -87 underflows to the clamped sum instead of
    // a uniform distribution. The last case pins that behavior.
    let cases: [(usize, usize, f32, f32); 4] = [
        (5, 3, 0.0, 8.0),
        (4, 1000, 0.0, 8.0),
        (3, 257, -20.0, 4.0),
        (2, 300, -97.0, 2.0),
    ];
    for (rows, cols, center, spread) in cases {
        let x: Vec<f32> = (0..rows * cols)
            .map(|_| rb(center + rng.f32(spread)))
            .collect();
        let dx = gpu.u16s(&bf16s(&x));
        unsafe { kernels::dk_softmax_rows_bf16(dx.ptr(), rows as i32, cols as i32, gpu.stream()) };
        gpu.sync();
        let mut want = Vec::with_capacity(rows * cols);
        for row in x.chunks(cols) {
            let m = row.iter().fold(-1e30f32, |a, &v| a.max(v)).max(0.0);
            let sum: f32 = row.iter().map(|&v| (v - m).exp()).sum();
            let inv = 1.0 / sum.max(1e-20);
            want.extend(row.iter().map(|&v| rb((v - m).exp() * inv)));
        }
        assert_close(
            &format!("softmax_rows {rows}x{cols} center {center}"),
            &dx.read_bf16(rows * cols),
            &want,
            1e-6,
            1e-2,
        );
    }
}
