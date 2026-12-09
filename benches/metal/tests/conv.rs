//! Layout conversion, im2col, patchify / unpatchify, up / down sampling and 1D / 3D convolution
//! parity against host references written from the CUDA kernels.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null;

/// Storage dtype codes of the host helpers: 0 FP32, 1 FP16, 2 BF16.
const DTYPES: [i32; 3] = [0, 1, 2];

/// The CUDA code of entry points that number dtypes 1 = BF16, 2 = FP16, other = FP32.
fn bf16_first(code: i32) -> i32 {
    match code {
        1 => 2,
        2 => 1,
        _ => 0,
    }
}

fn round_to(v: f32, code: i32) -> f32 {
    match code {
        0 => v,
        1 => rh(v),
        _ => rb(v),
    }
}

/// Uploads `v` stored as `code` and returns the buffer with the values the device reads.
fn upload(gpu: &Gpu, v: &[f32], code: i32) -> (Buf, Vec<f32>) {
    match code {
        0 => (gpu.f32s(v), v.to_vec()),
        1 => (gpu.u16s(&f16s(v)), v.iter().map(|&x| rh(x)).collect()),
        _ => (gpu.u16s(&bf16s(v)), v.iter().map(|&x| rb(x)).collect()),
    }
}

fn read_as(buf: &Buf, n: usize, code: i32) -> Vec<f32> {
    match code {
        0 => buf.read_f32(n),
        1 => buf.read_f16(n),
        _ => buf.read_bf16(n),
    }
}

fn cf(b: &Buf) -> *const f32 {
    b.ptr() as *const f32
}

fn mf(b: &Buf) -> *mut f32 {
    b.ptr() as *mut f32
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[test]
fn nchw_nhwc_layout_conversions_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(1);
    let (n, c, hw) = (2usize, 37usize, 29usize);
    let total = n * c * hw;
    // CUDA code 7 takes the "anything else is FP32" branch.
    for (code, cuda) in [(0, 0), (1, 2), (2, 1), (0, 7)] {
        let (src, seen) = upload(&gpu, &rng.vec(total, 3.0), code);
        let out = gpu.zeros(total * 2);
        unsafe {
            kernels::dk_nchw_to_nhwc_bf16(
                src.ptr(),
                out.ptr(),
                n as i32,
                c as i32,
                hw as i32,
                cuda,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0; total];
        for b in 0..n {
            for ch in 0..c {
                for sp in 0..hw {
                    want[(b * hw + sp) * c + ch] = rb(seen[(b * c + ch) * hw + sp]);
                }
            }
        }
        let what = format!("nchw_to_nhwc code {cuda}");
        assert_close(&what, &out.read_bf16(total), &want, 0.0, 0.0);

        let nhwc = rng.vec_bf16(total, 3.0);
        let src = gpu.u16s(&bf16s(&nhwc));
        let out = gpu.zeros(total * 4);
        unsafe {
            kernels::dk_nhwc_bf16_to_nchw(
                src.ptr(),
                out.ptr(),
                n as i32,
                c as i32,
                hw as i32,
                cuda,
                gpu.stream(),
            );
        }
        gpu.sync();
        for b in 0..n {
            for ch in 0..c {
                for sp in 0..hw {
                    want[(b * c + ch) * hw + sp] = round_to(nhwc[(b * hw + sp) * c + ch], code);
                }
            }
        }
        let what = format!("nhwc_to_nchw code {cuda}");
        assert_close(&what, &read_as(&out, total, code), &want, 0.0, 0.0);
    }
}

struct Im2col2d {
    h_in: usize,
    w_in: usize,
    c_in: usize,
    h_out: usize,
    w_out: usize,
    kh: usize,
    kw: usize,
    sh: usize,
    sw: usize,
    pt: usize,
    pl: usize,
}

fn im2col_2d_ref(x: &[f32], g: &Im2col2d, row_offset: usize, row_count: usize) -> Vec<f32> {
    let width = g.kh * g.kw * g.c_in;
    let mut out = vec![0.0; row_count * width];
    for r in 0..row_count {
        let pix = row_offset + r;
        let (ow, oh, b) = (
            pix % g.w_out,
            (pix / g.w_out) % g.h_out,
            pix / (g.w_out * g.h_out),
        );
        for ky in 0..g.kh {
            for kx in 0..g.kw {
                let ih = (oh * g.sh + ky) as i64 - g.pt as i64;
                let iw = (ow * g.sw + kx) as i64 - g.pl as i64;
                if ih < 0 || iw < 0 || ih >= g.h_in as i64 || iw >= g.w_in as i64 {
                    continue;
                }
                for ch in 0..g.c_in {
                    let src = ((b * g.h_in + ih as usize) * g.w_in + iw as usize) * g.c_in + ch;
                    out[r * width + (ky * g.kw + kx) * g.c_in + ch] = x[src];
                }
            }
        }
    }
    out
}

#[test]
fn im2col_2d_full_and_row_slice() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(2);
    let n = 2usize;
    for c_in in [5usize, 16] {
        let g = Im2col2d {
            h_in: 7,
            w_in: 9,
            c_in,
            h_out: 4,
            w_out: 8,
            kh: 3,
            kw: 2,
            sh: 2,
            sw: 1,
            pt: 1,
            pl: 0,
        };
        let x = rng.vec_bf16(n * g.h_in * g.w_in * c_in, 2.0);
        let dx = gpu.u16s(&bf16s(&x));
        let rows = n * g.h_out * g.w_out;
        let width = g.kh * g.kw * c_in;
        let args = |gg: &Im2col2d| {
            [
                gg.h_in, gg.w_in, gg.c_in, gg.h_out, gg.w_out, gg.kh, gg.kw, gg.sh, gg.sw, gg.pt,
                gg.pl,
            ]
            .map(|v| v as i32)
        };
        let a = args(&g);
        let full = gpu.zeros(rows * width * 2);
        unsafe {
            kernels::dk_im2col_2d_nhwc_bf16(
                dx.ptr(),
                full.ptr(),
                n as i32,
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5],
                a[6],
                a[7],
                a[8],
                a[9],
                a[10],
                gpu.stream(),
            );
        }
        // The slice lands 4 elements into its buffer, which must stay zero before it.
        let (off, count) = (5usize, 11usize);
        let slice = gpu.zeros((4 + count * width) * 2);
        unsafe {
            kernels::dk_im2col_2d_slice_nhwc_bf16(
                dx.ptr(),
                slice.at(8),
                off as i64,
                count as i64,
                a[0],
                a[1],
                a[2],
                a[3],
                a[4],
                a[5],
                a[6],
                a[7],
                a[8],
                a[9],
                a[10],
                gpu.stream(),
            );
        }
        gpu.sync();
        let what = format!("im2col full c_in={c_in}");
        assert_close(
            &what,
            &full.read_bf16(rows * width),
            &im2col_2d_ref(&x, &g, 0, rows),
            0.0,
            0.0,
        );
        let got = slice.read_bf16(4 + count * width);
        let mut want = vec![0.0; 4];
        want.extend(im2col_2d_ref(&x, &g, off, count));
        let what = format!("im2col slice c_in={c_in}");
        assert_close(&what, &got, &want, 0.0, 0.0);
    }
}

#[test]
fn add_emb_both_modes_and_batch_broadcasts() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(3);
    let (n, hw, c) = (3usize, 7usize, 13usize);
    for n_emb in [1usize, 3, 2] {
        for ss in [0i32, 1] {
            let h = rng.vec_bf16(n * hw * c, 2.0);
            let emb = rng.vec_bf16(n_emb * c * if ss != 0 { 2 } else { 1 }, 1.0);
            let dh = gpu.u16s(&bf16s(&h));
            let de = gpu.u16s(&bf16s(&emb));
            unsafe {
                kernels::dk_add_emb_nhwc_bf16(
                    dh.ptr(),
                    de.ptr(),
                    n as i32,
                    n_emb as i32,
                    hw as i32,
                    c as i32,
                    ss,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..n * hw * c)
                .map(|i| {
                    let (ch, b) = (i % c, i / c / hw);
                    let eb = if n_emb <= 1 {
                        0
                    } else if n_emb == n {
                        b
                    } else {
                        b * n_emb / n
                    };
                    if ss != 0 {
                        let (sc, sh) = (emb[eb * 2 * c + ch], emb[eb * 2 * c + c + ch]);
                        rb(silu(h[i].mul_add(1.0 + sc, sh)))
                    } else {
                        rb(h[i] + emb[eb * c + ch])
                    }
                })
                .collect();
            let what = format!("add_emb n_emb={n_emb} scale_shift={ss}");
            assert_close(&what, &dh.read_bf16(n * hw * c), &want, 1e-6, 1e-2);
        }
    }
}

#[test]
fn upsample2x_nearest_and_avgpool2x_nhwc() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(4);
    let (n, c) = (3usize, 11usize);
    // The second shape has more outputs than one launch has threads (4096 groups of 256).
    for (h, w) in [(5usize, 7usize), (97, 101)] {
        let x = rng.vec_bf16(n * h * w * c, 2.0);
        let dx = gpu.u16s(&bf16s(&x));
        let up = gpu.zeros(n * 4 * h * w * c * 2);
        unsafe {
            kernels::dk_upsample2x_nearest_nhwc_bf16(
                dx.ptr(),
                up.ptr(),
                n as i32,
                h as i32,
                w as i32,
                c as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n * 4 * h * w * c)
            .map(|i| {
                let (ch, ow) = (i % c, (i / c) % (2 * w));
                let (oh, b) = ((i / c / (2 * w)) % (2 * h), i / c / (4 * w * h));
                x[((b * h + oh / 2) * w + ow / 2) * c + ch]
            })
            .collect();
        let what = format!("upsample2x {h}x{w}");
        assert_close(&what, &up.read_bf16(want.len()), &want, 0.0, 0.0);
    }
    // Odd input extents: the last row and column are dropped.
    let (ph, pw) = (7usize, 9usize);
    let y = rng.vec_bf16(n * ph * pw * c, 2.0);
    let dy = gpu.u16s(&bf16s(&y));
    let pooled = gpu.zeros(n * (ph / 2) * (pw / 2) * c * 2);
    unsafe {
        kernels::dk_avgpool2x_nhwc_bf16(
            dy.ptr(),
            pooled.ptr(),
            n as i32,
            ph as i32,
            pw as i32,
            c as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    let (oh_n, ow_n) = (ph / 2, pw / 2);
    let want: Vec<f32> = (0..n * oh_n * ow_n * c)
        .map(|i| {
            let (ch, ow, oh, b) = (
                i % c,
                (i / c) % ow_n,
                (i / c / ow_n) % oh_n,
                i / c / (ow_n * oh_n),
            );
            let at = |yy: usize, xx: usize| y[((b * ph + yy) * pw + xx) * c + ch];
            let (iy, ix) = (2 * oh, 2 * ow);
            rb(0.25 * ((at(iy, ix) + at(iy, ix + 1)) + (at(iy + 1, ix) + at(iy + 1, ix + 1))))
        })
        .collect();
    assert_close("avgpool2x", &pooled.read_bf16(want.len()), &want, 0.0, 0.0);
}

#[test]
fn patchify_2d_nchw_f32_drops_partial_patches() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(5);
    let (b_n, c, h, w, p) = (2usize, 3usize, 10usize, 13usize, 3usize);
    let x = rng.vec(b_n * c * h * w, 2.0);
    let dx = gpu.f32s(&x);
    let (hp, wp) = (h / p, w / p);
    let feat = c * p * p;
    let total = b_n * hp * wp * feat;
    let out = gpu.zeros(total * 4);
    unsafe {
        kernels::dk_patchify_2d_nchw_f32(
            cf(&dx),
            mf(&out),
            b_n as i32,
            c as i32,
            h as i32,
            w as i32,
            p as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    let want: Vec<f32> = (0..total)
        .map(|i| {
            let (f, tok, b) = (i % feat, (i / feat) % (hp * wp), i / feat / (hp * wp));
            let (ch, qh, qw) = (f / (p * p), (f % (p * p)) / p, f % p);
            let (yh, xw) = ((tok / wp) * p + qh, (tok % wp) * p + qw);
            x[((b * c + ch) * h + yh) * w + xw]
        })
        .collect();
    assert_close("patchify_2d", &out.read_f32(total), &want, 0.0, 0.0);
}

/// `[B, C, F, H, W]` -> `[B, tokens, C * pt * ph * pw]`, partial patches wrapping around.
fn patchify_3d_ref(
    x: &[f32],
    b_n: usize,
    c: usize,
    dims: [usize; 3],
    patch: [usize; 3],
    c_inner: bool,
) -> Vec<f32> {
    let [f, h, w] = dims;
    let [pt, ph, pw] = patch;
    let (fp, hp, wp) = (f.div_ceil(pt), h.div_ceil(ph), w.div_ceil(pw));
    let vol = pt * ph * pw;
    let feat = c * vol;
    let tokens = fp * hp * wp;
    (0..b_n * tokens * feat)
        .map(|i| {
            let (fe, tok, b) = (i % feat, (i / feat) % tokens, i / feat / tokens);
            let (ch, pv) = if c_inner {
                (fe % c, fe / c)
            } else {
                (fe / vol, fe % vol)
            };
            let (qw, qh, qt) = (pv % pw, (pv / pw) % ph, pv / pw / ph);
            let (tw, th, tf) = (tok % wp, (tok / wp) % hp, tok / wp / hp);
            let fi = (tf * pt + qt) % f;
            let hi = (th * ph + qh) % h;
            let wi = (tw * pw + qw) % w;
            x[(((b * c + ch) * f + fi) * h + hi) * w + wi]
        })
        .collect()
}

#[test]
fn patchify_3d_both_feature_orders_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(6);
    let (b_n, c) = (2usize, 3usize);
    let dims = [5usize, 7, 6];
    let patch = [2usize, 3, 4];
    let n_in = b_n * c * dims.iter().product::<usize>();
    let total = b_n * 3 * 3 * 2 * c * patch.iter().product::<usize>();
    for code in DTYPES {
        let (dx, seen) = upload(&gpu, &rng.vec(n_in, 3.0), code);
        // -1 = the entry point without c_innermost; 0 / 1 = the extended one.
        for variant in [-1i32, 0, 1] {
            let out = gpu.zeros(total * 2);
            let (d, p) = (dims.map(|v| v as i32), patch.map(|v| v as i32));
            unsafe {
                if variant < 0 {
                    kernels::dk_patchify_3d_to_bf16(
                        dx.ptr(),
                        out.ptr(),
                        b_n as i32,
                        c as i32,
                        d[0],
                        d[1],
                        d[2],
                        p[0],
                        p[1],
                        p[2],
                        bf16_first(code),
                        gpu.stream(),
                    );
                } else {
                    kernels::dk_patchify_3d_ex_to_bf16(
                        dx.ptr(),
                        out.ptr(),
                        b_n as i32,
                        c as i32,
                        d[0],
                        d[1],
                        d[2],
                        p[0],
                        p[1],
                        p[2],
                        variant,
                        bf16_first(code),
                        gpu.stream(),
                    );
                }
            }
            gpu.sync();
            let want: Vec<f32> = patchify_3d_ref(&seen, b_n, c, dims, patch, variant == 1)
                .into_iter()
                .map(rb)
                .collect();
            let what = format!("patchify_3d dtype {code} variant {variant}");
            assert_close(&what, &out.read_bf16(total), &want, 0.0, 0.0);
        }
    }
}

#[test]
fn unpatchify_3d_strided_source_both_orders_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(7);
    let (b_n, c) = (2usize, 3usize);
    let (f, h, w) = (3usize, 5usize, 7usize);
    let (pt, ph, pw) = (2usize, 2usize, 3usize);
    let (hp, wp) = (h.div_ceil(ph), w.div_ceil(pw));
    let vol = pt * ph * pw;
    let feat = c * vol;
    let stride = 2 * hp * wp * feat + 40;
    let src = rng.vec_bf16(b_n * stride, 2.0);
    let ds = gpu.u16s(&bf16s(&src));
    let total = b_n * c * f * h * w;
    for code in DTYPES {
        for c_inner in [0i32, 1] {
            let out = gpu.zeros(total * 4);
            unsafe {
                kernels::dk_unpatchify_3d_from_bf16(
                    ds.ptr(),
                    stride as i64,
                    out.ptr(),
                    b_n as i32,
                    c as i32,
                    f as i32,
                    h as i32,
                    w as i32,
                    pt as i32,
                    ph as i32,
                    pw as i32,
                    c_inner,
                    bf16_first(code),
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..total)
                .map(|i| {
                    let (wi, hi, fi) = (i % w, (i / w) % h, (i / w / h) % f);
                    let (ch, b) = ((i / w / h / f) % c, i / w / h / f / c);
                    let tok = ((fi / pt) * hp + hi / ph) * wp + wi / pw;
                    let pv = ((fi % pt) * ph + hi % ph) * pw + wi % pw;
                    let fe = if c_inner != 0 {
                        pv * c + ch
                    } else {
                        ch * vol + pv
                    };
                    round_to(src[b * stride + tok * feat + fe], code)
                })
                .collect();
            let what = format!("unpatchify_3d dtype {code} c_innermost {c_inner}");
            assert_close(&what, &read_as(&out, total, code), &want, 0.0, 0.0);
        }
    }
}

struct Conv1d {
    b: usize,
    cin: usize,
    lin: usize,
    cout: usize,
    lout: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dil: usize,
    groups: usize,
}

fn conv1d_ref(x: &[f32], wt: &[f32], bias: Option<&[f32]>, g: &Conv1d, pad_mode: i32) -> Vec<f32> {
    let (cpg, opg) = (g.cin / g.groups, g.cout / g.groups);
    (0..g.b * g.cout * g.lout)
        .map(|i| {
            let (lo, co, b) = (i % g.lout, (i / g.lout) % g.cout, i / g.lout / g.cout);
            let mut sum = bias.map_or(0.0, |bb| bb[co]);
            for ci in 0..cpg {
                let row = &x[(b * g.cin + (co / opg) * cpg + ci) * g.lin..][..g.lin];
                for k in 0..g.k {
                    let l = (lo * g.stride + k * g.dil) as i64 - g.pad as i64;
                    let xv = if l >= 0 && l < g.lin as i64 {
                        row[l as usize]
                    } else if pad_mode == 1 {
                        row[l.clamp(0, g.lin as i64 - 1) as usize]
                    } else {
                        0.0
                    };
                    sum = xv.mul_add(wt[(co * cpg + ci) * g.k + k], sum);
                }
            }
            sum
        })
        .collect()
}

#[test]
fn conv1d_groups_dilation_pad_modes_and_long_reduction() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(8);
    let shapes = [
        // The last outputs reach past the right edge, so replicate padding matters on both sides.
        Conv1d {
            b: 2,
            cin: 6,
            lin: 37,
            cout: 4,
            lout: 19,
            k: 5,
            stride: 2,
            pad: 3,
            dil: 2,
            groups: 2,
        },
        // 96 * 7 = 672 terms per output.
        Conv1d {
            b: 1,
            cin: 96,
            lin: 50,
            cout: 5,
            lout: 50,
            k: 7,
            stride: 1,
            pad: 3,
            dil: 1,
            groups: 1,
        },
    ];
    for g in &shapes {
        let x = rng.vec(g.b * g.cin * g.lin, 1.0);
        let wt = rng.vec(g.cout * (g.cin / g.groups) * g.k, 0.5);
        let bias = rng.vec(g.cout, 1.0);
        let (dx, dw, db) = (gpu.f32s(&x), gpu.f32s(&wt), gpu.f32s(&bias));
        for pad_mode in [0i32, 1] {
            for with_bias in [false, true] {
                let n = g.b * g.cout * g.lout;
                let out = gpu.zeros(n * 4);
                unsafe {
                    kernels::dk_conv1d_f32(
                        cf(&dx),
                        cf(&dw),
                        if with_bias { cf(&db) } else { null() },
                        mf(&out),
                        g.b as i32,
                        g.cin as i32,
                        g.lin as i32,
                        g.cout as i32,
                        g.lout as i32,
                        g.k as i32,
                        g.stride as i32,
                        g.pad as i32,
                        g.dil as i32,
                        g.groups as i32,
                        pad_mode,
                        gpu.stream(),
                    );
                }
                gpu.sync();
                let want = conv1d_ref(&x, &wt, with_bias.then_some(&bias[..]), g, pad_mode);
                let what = format!("conv1d cin={} pad_mode={pad_mode} bias={with_bias}", g.cin);
                assert_close(&what, &out.read_f32(n), &want, 1e-5, 1e-5);
            }
        }
    }
}

#[test]
fn conv_transpose1d_groups_stride_and_scale() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(9);
    // (b, cin, lin, cout, k, stride, pad, groups); lout = (lin - 1) * stride - 2 pad + k.
    for (b, cin, lin, cout, k, stride, pad, groups) in [
        (
            2usize, 6usize, 13usize, 4usize, 7usize, 3usize, 2usize, 2usize,
        ),
        (1, 40, 21, 3, 4, 2, 1, 1),
    ] {
        let lout = (lin - 1) * stride + k - 2 * pad;
        let (cpg, opg) = (cin / groups, cout / groups);
        let x = rng.vec(b * cin * lin, 1.0);
        let wt = rng.vec(cin * opg * k, 0.5);
        let bias = rng.vec(cout, 1.0);
        let (dx, dw, db) = (gpu.f32s(&x), gpu.f32s(&wt), gpu.f32s(&bias));
        for with_bias in [false, true] {
            let n = b * cout * lout;
            let out = gpu.zeros(n * 4);
            unsafe {
                kernels::dk_conv_transpose1d_f32(
                    cf(&dx),
                    cf(&dw),
                    if with_bias { cf(&db) } else { null() },
                    mf(&out),
                    b as i32,
                    cin as i32,
                    lin as i32,
                    cout as i32,
                    lout as i32,
                    k as i32,
                    stride as i32,
                    pad as i32,
                    groups as i32,
                    1.5,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let (lo, co, bi) = (i % lout, (i / lout) % cout, i / lout / cout);
                    let mut sum = if with_bias { bias[co] } else { 0.0 };
                    for kk in 0..k {
                        let diff = (lo + pad) as i64 - kk as i64;
                        if diff < 0 || diff % stride as i64 != 0 || (diff as usize / stride) >= lin
                        {
                            continue;
                        }
                        let l_in = diff as usize / stride;
                        for ci in 0..cpg {
                            let cin_idx = (co / opg) * cpg + ci;
                            let wv = wt[(cin_idx * opg + co % opg) * k + kk];
                            sum = x[(bi * cin + cin_idx) * lin + l_in].mul_add(wv, sum);
                        }
                    }
                    sum * 1.5
                })
                .collect();
            let what = format!("conv_transpose1d cin={cin} bias={with_bias}");
            assert_close(&what, &out.read_f32(n), &want, 1e-5, 1e-5);
        }
    }
}

#[test]
fn upsample1d_kaiser2x12_replicate_edges() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(10);
    let filt = rng.vec(12, 0.5);
    let dfl = gpu.f32s(&filt);
    // The second shape has more outputs than one launch has threads (4096 groups of 256).
    for (b, c, lin) in [(2usize, 3usize, 17usize), (1, 8, 70001)] {
        let x = rng.vec(b * c * lin, 1.0);
        let dx = gpu.f32s(&x);
        let n = b * c * 2 * lin;
        let out = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_upsample1d_kaiser2x12_f32(
                cf(&dx),
                cf(&dfl),
                mf(&out),
                b as i32,
                c as i32,
                lin as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (y, bc) = (i % (2 * lin), i / (2 * lin));
                let full_t = y + 15;
                let mut sum = 0.0f32;
                for k in ((full_t & 1)..12).step_by(2) {
                    let m = ((full_t - k) >> 1) as i64;
                    let src = (m - 5).clamp(0, lin as i64 - 1) as usize;
                    sum = x[bc * lin + src].mul_add(filt[k], sum);
                }
                sum * 2.0
            })
            .collect();
        let what = format!("upsample1d_kaiser2x12 lin={lin}");
        assert_close(&what, &out.read_f32(n), &want, 1e-6, 1e-5);
    }
}

#[test]
fn conv3d_f16_zero_and_reflect_padding() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(11);
    // 11 * 27 = 297 terms per output; both spatial axes reach one past their far edge.
    let (b, cin, tin, hin, win, cout) = (2usize, 11usize, 4usize, 7usize, 6usize, 5usize);
    let (kt, kh, kw, sh, sw, fpt, pht, pwl) = (
        3usize, 3usize, 3usize, 2usize, 1usize, 2usize, 1usize, 1usize,
    );
    let x = rng.vec_f16(b * cin * tin * hin * win, 1.0);
    let wt = rng.vec_f16(cout * cin * kt * kh * kw, 0.3);
    let bias = rng.vec_f16(cout, 1.0);
    let (dx, dw, db) = (
        gpu.u16s(&f16s(&x)),
        gpu.u16s(&f16s(&wt)),
        gpu.u16s(&f16s(&bias)),
    );
    for (reflect, with_bias, st) in [
        (0i32, true, 2usize),
        (1, false, 1),
        (1, true, 2),
        (0, false, 1),
    ] {
        let tout = (tin + fpt - kt) / st + 1;
        let hout = (hin + 2 * pht - kh) / sh + 1;
        let wout = (win + 2 * pwl - kw) / sw + 1;
        let n = b * cout * tout * hout * wout;
        let out = gpu.zeros(n * 2);
        unsafe {
            kernels::dk_conv3d_f16(
                dx.ptr(),
                dw.ptr(),
                if with_bias {
                    db.ptr().cast_const()
                } else {
                    null::<c_void>()
                },
                out.ptr(),
                b as i32,
                cin as i32,
                tin as i32,
                hin as i32,
                win as i32,
                cout as i32,
                tout as i32,
                hout as i32,
                wout as i32,
                kt as i32,
                kh as i32,
                kw as i32,
                st as i32,
                sh as i32,
                sw as i32,
                fpt as i32,
                pht as i32,
                pwl as i32,
                reflect,
                gpu.stream(),
            );
        }
        gpu.sync();
        let spatial = |v: i64, size: usize| -> Option<usize> {
            if reflect != 0 {
                let r = if v < 0 { -v } else { v };
                Some(if r >= size as i64 {
                    2 * size as i64 - 2 - r
                } else {
                    r
                } as usize)
            } else if v < 0 || v >= size as i64 {
                None
            } else {
                Some(v as usize)
            }
        };
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (wo, ho, to) = (i % wout, (i / wout) % hout, (i / wout / hout) % tout);
                let (co, bi) = (
                    (i / wout / hout / tout) % cout,
                    i / wout / hout / tout / cout,
                );
                let mut sum = if with_bias { bias[co] } else { 0.0 };
                for ci in 0..cin {
                    for a in 0..kt {
                        let ti = (to * st + a) as i64 - fpt as i64;
                        if ti < 0 || ti >= tin as i64 {
                            continue;
                        }
                        for r in 0..kh {
                            let Some(hi) = spatial((ho * sh + r) as i64 - pht as i64, hin) else {
                                continue;
                            };
                            for s in 0..kw {
                                let Some(wi) = spatial((wo * sw + s) as i64 - pwl as i64, win)
                                else {
                                    continue;
                                };
                                let xv = x
                                    [(((bi * cin + ci) * tin + ti as usize) * hin + hi) * win + wi];
                                let wv = wt[(((co * cin + ci) * kt + a) * kh + r) * kw + s];
                                sum = xv.mul_add(wv, sum);
                            }
                        }
                    }
                }
                rh(sum)
            })
            .collect();
        let what = format!("conv3d_f16 reflect={reflect} bias={with_bias} st={st}");
        assert_close(&what, &out.read_f16(n), &want, 1e-3, 1e-3);
    }
}

#[test]
fn wan_causal_im2col_3d_slice_with_and_without_cache() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(12);
    let (b_n, t_x, t_cache, t_pad) = (2usize, 3usize, 2usize, 1usize);
    let (h_in, w_in, c_in) = (5usize, 6usize, 3usize);
    let (kt, kh, kw, st, sh, sw, pht, pwl) = (
        3usize, 3usize, 3usize, 1usize, 2usize, 1usize, 1usize, 1usize,
    );
    let t_out = (t_pad + t_cache + t_x - kt) / st + 1;
    let h_out = (h_in + 2 * pht - kh) / sh + 1;
    let w_out = (w_in + 2 * pwl - kw) / sw + 1;
    let hwc = h_in * w_in * c_in;
    let x = rng.vec_bf16(b_n * t_x * hwc, 2.0);
    let cache = rng.vec_bf16(b_n * t_cache * hwc, 2.0);
    let (dx, dc) = (gpu.u16s(&bf16s(&x)), gpu.u16s(&bf16s(&cache)));
    let k_col = kt * kh * kw * c_in;
    let (off, count) = (7usize, b_n * t_out * h_out * w_out - 7 - 36);
    for with_cache in [true, false] {
        let col = gpu.zeros((4 + count * k_col) * 2);
        unsafe {
            kernels::dk_wan_causal_im2col_3d_slice_bf16(
                dx.ptr(),
                t_x as i32,
                if with_cache {
                    dc.ptr().cast_const()
                } else {
                    null::<c_void>()
                },
                t_cache as i32,
                col.at(8),
                off as i64,
                count as i64,
                t_pad as i32,
                h_in as i32,
                w_in as i32,
                c_in as i32,
                t_out as i32,
                h_out as i32,
                w_out as i32,
                kt as i32,
                kh as i32,
                kw as i32,
                st as i32,
                sh as i32,
                sw as i32,
                pht as i32,
                pwl as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0f32; 4];
        for r in 0..count {
            let row = off + r;
            let (ow, oh, ot, b) = (
                row % w_out,
                (row / w_out) % h_out,
                (row / w_out / h_out) % t_out,
                row / w_out / h_out / t_out,
            );
            for cc in 0..k_col {
                let (ci, kx, ky, kz) = (
                    cc % c_in,
                    (cc / c_in) % kw,
                    (cc / c_in / kw) % kh,
                    cc / c_in / kw / kh,
                );
                let ih = (oh * sh + ky) as i64 - pht as i64;
                let iw = (ow * sw + kx) as i64 - pwl as i64;
                let it_virt = ot * st + kz;
                let mut v = 0.0;
                if ih >= 0 && iw >= 0 && ih < h_in as i64 && iw < w_in as i64 && it_virt >= t_pad {
                    let it = it_virt - t_pad;
                    let sp = (ih as usize * w_in + iw as usize) * c_in + ci;
                    if it < t_cache {
                        if with_cache {
                            v = cache[(b * t_cache + it) * hwc + sp];
                        }
                    } else if it - t_cache < t_x {
                        v = x[(b * t_x + it - t_cache) * hwc + sp];
                    }
                }
                want.push(v);
            }
        }
        let what = format!("wan causal im2col cache={with_cache}");
        assert_close(&what, &col.read_bf16(want.len()), &want, 0.0, 0.0);
    }
}

#[test]
fn wan_time_upsample_avg_down_and_dup_up() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(13);

    let (b_n, t_in, hw, c) = (2usize, 3usize, 5usize, 7usize);
    let src = rng.vec_bf16(b_n * t_in * hw * 2 * c, 2.0);
    let ds = gpu.u16s(&bf16s(&src));
    let n = b_n * 2 * t_in * hw * c;
    let out = gpu.zeros(n * 2);
    unsafe {
        kernels::dk_wan_time_upsample2x_interleave_bf16(
            ds.ptr(),
            out.ptr(),
            b_n as i32,
            t_in as i32,
            hw as i32,
            c as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    let want: Vec<f32> = (0..n)
        .map(|i| {
            let (ci, s, to, b) = (
                i % c,
                (i / c) % hw,
                (i / c / hw) % (2 * t_in),
                i / c / hw / (2 * t_in),
            );
            src[((b * t_in + to / 2) * hw + s) * 2 * c + (to & 1) * c + ci]
        })
        .collect();
    assert_close("time upsample2x", &out.read_bf16(n), &want, 0.0, 0.0);

    // AvgDown3D: t_in = 5 front-pads one frame; w_in = 5 drops the last column.
    let (t_in, h_in, w_in, c_in, ft, fs) = (5usize, 6usize, 5usize, 3usize, 2usize, 2usize);
    let x = rng.vec_bf16(b_n * t_in * h_in * w_in * c_in, 2.0);
    let dx = gpu.u16s(&bf16s(&x));
    let pad_t = (ft - t_in % ft) % ft;
    let (t_out, h_out, w_out) = ((t_in + pad_t) / ft, h_in / fs, w_in / fs);
    let factor = ft * fs * fs;
    for c_out in [6usize, 3] {
        for add in [0i32, 1] {
            let n = b_n * t_out * h_out * w_out * c_out;
            let prev = rng.vec_bf16(n, 1.0);
            let dd = gpu.u16s(&bf16s(&prev));
            unsafe {
                kernels::dk_wan_avg_down_3d_bf16(
                    dx.ptr(),
                    dd.ptr(),
                    b_n as i32,
                    t_in as i32,
                    h_in as i32,
                    w_in as i32,
                    c_in as i32,
                    c_out as i32,
                    ft as i32,
                    fs as i32,
                    add,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let group = c_in * factor / c_out;
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let (co, ow, oh) =
                        (i % c_out, (i / c_out) % w_out, (i / c_out / w_out) % h_out);
                    let (ot, b) = (
                        (i / c_out / w_out / h_out) % t_out,
                        i / c_out / w_out / h_out / t_out,
                    );
                    let mut sum = 0.0f32;
                    for g in 0..group {
                        let flat = co * group + g;
                        let (ci, rem) = (flat / factor, flat % factor);
                        let (fti, fsh, fsw) = (rem / (fs * fs), (rem % (fs * fs)) / fs, rem % fs);
                        let it_pad = ot * ft + fti;
                        if it_pad >= pad_t {
                            let (it, ih, iw) = (it_pad - pad_t, oh * fs + fsh, ow * fs + fsw);
                            sum += x[(((b * t_in + it) * h_in + ih) * w_in + iw) * c_in + ci];
                        }
                    }
                    let mut mean = sum / group as f32;
                    if add != 0 {
                        mean += prev[i];
                    }
                    rb(mean)
                })
                .collect();
            let what = format!("avg_down_3d c_out={c_out} add={add}");
            assert_close(&what, &dd.read_bf16(n), &want, 1e-6, 1e-2);
        }
    }

    // DupUp3D: repeats = c_out * factor / c_in = 4.
    let (t_in, h_in, w_in, c_in, c_out) = (3usize, 3usize, 2usize, 6usize, 3usize);
    let x = rng.vec_bf16(b_n * t_in * h_in * w_in * c_in, 2.0);
    let dx = gpu.u16s(&bf16s(&x));
    let repeats = c_out * factor / c_in;
    for first in [0i32, 1] {
        for add in [0i32, 1] {
            let skip = if first != 0 { ft - 1 } else { 0 };
            let (t_out, h_out, w_out) = (t_in * ft - skip, h_in * fs, w_in * fs);
            let n = b_n * t_out * h_out * w_out * c_out;
            let prev = rng.vec_bf16(n, 1.0);
            let dd = gpu.u16s(&bf16s(&prev));
            unsafe {
                kernels::dk_wan_dup_up_3d_bf16(
                    dx.ptr(),
                    dd.ptr(),
                    b_n as i32,
                    t_in as i32,
                    h_in as i32,
                    w_in as i32,
                    c_in as i32,
                    c_out as i32,
                    ft as i32,
                    fs as i32,
                    first,
                    add,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let (co, ow, oh) =
                        (i % c_out, (i / c_out) % w_out, (i / c_out / w_out) % h_out);
                    let ot = (i / c_out / w_out / h_out) % t_out + skip;
                    let b = i / c_out / w_out / h_out / t_out;
                    let flat = ((co * ft + ot % ft) * fs + oh % fs) * fs + ow % fs;
                    let src = (((b * t_in + ot / ft) * h_in + oh / fs) * w_in + ow / fs) * c_in
                        + flat / repeats;
                    let mut v = x[src];
                    if add != 0 {
                        v += prev[i];
                    }
                    rb(v)
                })
                .collect();
            let what = format!("dup_up_3d first_chunk={first} add={add}");
            assert_close(&what, &dd.read_bf16(n), &want, 0.0, 0.0);
        }
    }
}

#[test]
fn wan_patchify_and_unpatchify_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(14);
    let (b_n, c, t, p) = (2usize, 3usize, 2usize, 2usize);
    // h_in = 7 leaves a row the patch grid does not cover.
    let (h_in, w_in) = (7usize, 6usize);
    let (hp, wp) = (h_in / p, w_in / p);
    let c_out = c * p * p;
    for code in DTYPES {
        let (dx, seen) = upload(&gpu, &rng.vec(b_n * c * t * h_in * w_in, 3.0), code);
        let n = b_n * t * hp * wp * c_out;
        let out = gpu.zeros(n * 2);
        unsafe {
            kernels::dk_wan_ncthw_to_nthwc_patchify_bf16(
                dx.ptr(),
                out.ptr(),
                b_n as i32,
                c as i32,
                t as i32,
                h_in as i32,
                w_in as i32,
                p as i32,
                bf16_first(code),
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (co, xw, yh) = (i % c_out, (i / c_out) % wp, (i / c_out / wp) % hp);
                let (ti, b) = ((i / c_out / wp / hp) % t, i / c_out / wp / hp / t);
                let (q, r, ci) = (co % p, (co / p) % p, co / p / p);
                rb(seen[(((b * c + ci) * t + ti) * h_in + yh * p + q) * w_in + xw * p + r])
            })
            .collect();
        let what = format!("wan patchify dtype {code}");
        assert_close(&what, &out.read_bf16(n), &want, 0.0, 0.0);

        let (uhp, uwp) = (3usize, 2usize);
        let src = rng.vec_bf16(b_n * t * uhp * uwp * c_out, 3.0);
        let ds = gpu.u16s(&bf16s(&src));
        let (ho, wo) = (uhp * p, uwp * p);
        let n = b_n * c * t * ho * wo;
        let out = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_wan_nthwc_unpatchify_to_ncthw(
                ds.ptr(),
                out.ptr(),
                b_n as i32,
                c as i32,
                t as i32,
                uhp as i32,
                uwp as i32,
                p as i32,
                bf16_first(code),
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (wi, hi, ti) = (i % wo, (i / wo) % ho, (i / wo / ho) % t);
                let (co, b) = ((i / wo / ho / t) % c, i / wo / ho / t / c);
                let ci = (co * p + wi % p) * p + hi % p;
                let at = (((b * t + ti) * uhp + hi / p) * uwp + wi / p) * c_out + ci;
                round_to(src[at], code)
            })
            .collect();
        let what = format!("wan unpatchify dtype {code}");
        assert_close(&what, &read_as(&out, n, code), &want, 0.0, 0.0);
    }
}

#[test]
fn ltx_audio_and_h3_video_audio_packing_all_dtypes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(15);
    // These entry points number dtypes 0 = FP32, 1 = FP16, other = BF16; 5 takes the BF16 branch.
    for (code, cuda) in [(0, 0), (1, 1), (2, 2), (2, 5)] {
        let aud_t = 13usize;
        let n = aud_t * 128;
        let (dx, seen) = upload(&gpu, &rng.vec(n, 3.0), code);
        let tok = gpu.zeros(n * 2);
        unsafe {
            kernels::dk_ltx_audio_patchify_to_bf16(
                dx.ptr(),
                tok.ptr(),
                aud_t as i64,
                cuda,
                gpu.stream(),
            );
        }
        let ltx_src = |i: usize| ((i % 128 / 16) * aud_t + i / 128) * 16 + i % 16;
        let back = gpu.zeros(n * 4);
        let toks = rng.vec_bf16(n, 3.0);
        let dt = gpu.u16s(&bf16s(&toks));
        unsafe {
            kernels::dk_ltx_audio_unpatchify_from_bf16(
                dt.ptr(),
                back.ptr(),
                aud_t as i64,
                cuda,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n).map(|i| rb(seen[ltx_src(i)])).collect();
        assert_close(
            &format!("ltx patchify code {cuda}"),
            &tok.read_bf16(n),
            &want,
            0.0,
            0.0,
        );
        let mut want = vec![0.0; n];
        for (i, &v) in toks.iter().enumerate() {
            want[ltx_src(i)] = round_to(v, code);
        }
        let got = read_as(&back, n, code);
        assert_close(
            &format!("ltx unpatchify code {cuda}"),
            &got,
            &want,
            0.0,
            0.0,
        );

        let (vt, oh, ow) = (2usize, 5usize, 7usize);
        let (hp, wp) = (oh.div_ceil(2), ow.div_ceil(2));
        let (dv, vseen) = upload(&gpu, &rng.vec(24 * vt * oh * ow, 3.0), code);
        let n = vt * hp * wp * 96;
        let rows = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_h3_patchify_video_to_f32(
                dv.ptr(),
                mf(&rows),
                vt as i32,
                oh as i32,
                ow as i32,
                cuda,
                gpu.stream(),
            );
        }
        let packed = rng.vec(n, 3.0);
        let dp = gpu.f32s(&packed);
        let m = 24 * vt * oh * ow;
        let video = gpu.zeros(m * 4);
        unsafe {
            kernels::dk_h3_unpatchify_neg_video_from_f32(
                cf(&dp),
                video.ptr(),
                vt as i32,
                oh as i32,
                ow as i32,
                cuda,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (r, col) = (i / 96, i % 96);
                let (w, h, t) = (r % wp, (r / wp) % hp, r / wp / hp);
                let (yh, xw) = (2 * h + ((col >> 1) & 1), 2 * w + (col & 1));
                if yh < oh && xw < ow {
                    vseen[(((col >> 2) * vt + t) * oh + yh) * ow + xw]
                } else {
                    0.0
                }
            })
            .collect();
        assert_close(
            &format!("h3 video patchify code {cuda}"),
            &rows.read_f32(n),
            &want,
            0.0,
            0.0,
        );
        let want: Vec<f32> = (0..m)
            .map(|i| {
                let (xw, yh, t, ch) = (i % ow, (i / ow) % oh, (i / ow / oh) % vt, i / ow / oh / vt);
                let r = (t * hp + yh / 2) * wp + xw / 2;
                round_to(-packed[r * 96 + (ch * 2 + yh % 2) * 2 + xw % 2], code)
            })
            .collect();
        let got = read_as(&video, m, code);
        assert_close(
            &format!("h3 video unpatchify code {cuda}"),
            &got,
            &want,
            0.0,
            0.0,
        );

        let at = 11usize;
        let n = 2 * at * 32;
        let (da, aseen) = upload(&gpu, &rng.vec(n, 3.0), code);
        let arows = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_h3_pack_audio_to_f32(da.ptr(), mf(&arows), at as i32, cuda, gpu.stream());
        }
        let apacked = rng.vec(n, 3.0);
        let dap = gpu.f32s(&apacked);
        let audio = gpu.zeros(n * 4);
        unsafe {
            kernels::dk_h3_unpack_neg_audio_from_f32(
                cf(&dap),
                audio.ptr(),
                at as i32,
                cuda,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (r, c) = (i / 32, i % 32);
                aseen[(c * 2 + r / at) * at + r % at]
            })
            .collect();
        assert_close(
            &format!("h3 audio pack code {cuda}"),
            &arows.read_f32(n),
            &want,
            0.0,
            0.0,
        );
        let want: Vec<f32> = (0..n)
            .map(|i| {
                let (t, ch, c) = (i % at, (i / at) & 1, i / (2 * at));
                round_to(-apacked[(ch * at + t) * 32 + c], code)
            })
            .collect();
        let got = read_as(&audio, n, code);
        assert_close(
            &format!("h3 audio unpack code {cuda}"),
            &got,
            &want,
            0.0,
            0.0,
        );
    }
}
