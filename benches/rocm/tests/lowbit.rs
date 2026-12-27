//! INT8 ConvRot, NVFP4 and W4A8 parity against host references written from the CUDA kernels in
//! `cuda/kernels.cu`, `cuda/quant4.cu` and `cuda/ck/ops/int8_linear.cu`: the same butterfly
//! operand order, reduction trees and BF16/FP16 rounding points, in FP32.

use dinkster_rocm_parity::*;
use std::ffi::c_void;
use std::ptr::{null, null_mut};

const F32: u32 = 0;
const F16: u32 = 1;
const BF16: u32 = 2;

fn rnd(v: f32, dt: u32) -> f32 {
    match dt {
        F16 => rh(v),
        BF16 => rb(v),
        _ => v,
    }
}

fn vec_dt(rng: &mut Rng, n: usize, scale: f32, dt: u32) -> Vec<f32> {
    (0..n).map(|_| rnd(rng.f32(scale), dt)).collect()
}

fn upload(gpu: &Gpu, v: &[f32], dt: u32) -> Buf {
    match dt {
        F32 => gpu.f32s(v),
        F16 => gpu.u16s(&f16s(v)),
        _ => gpu.u16s(&bf16s(v)),
    }
}

fn read_dt(b: &Buf, n: usize, dt: u32) -> Vec<f32> {
    match dt {
        F32 => b.read_f32(n),
        F16 => b.read_f16(n),
        _ => b.read_bf16(n),
    }
}

fn i8s(gpu: &Gpu, v: &[i8]) -> Buf {
    gpu.bytes(&v.iter().map(|&x| x as u8).collect::<Vec<u8>>())
}

fn read_i8(b: &Buf, n: usize) -> Vec<i8> {
    b.read_u8(n).into_iter().map(|x| x as i8).collect()
}

fn i64s(gpu: &Gpu, v: &[i64]) -> Buf {
    gpu.bytes(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>())
}

fn rand_i8(rng: &mut Rng, n: usize) -> Vec<i8> {
    (0..n).map(|_| rng.next_u32() as u8 as i8).collect()
}

fn rand_u8(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| rng.next_u32() as u8).collect()
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

fn gelu_tanh(x: f32) -> f32 {
    0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
}

fn i8_code(v: f32) -> i8 {
    v.round_ties_even().clamp(-128.0, 127.0) as i8
}

/// Asserts INT8 codes match, allowing at most `budget` entries one step apart: a 1-ulp
/// difference in a transcendental or rsqrt can move a value across a BF16/FP16 rounding edge.
fn assert_codes(what: &str, got: &[i8], want: &[i8], budget: usize) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let mut off = 0;
    for (i, (&g, &w)) in got.iter().zip(want).enumerate() {
        if g != w {
            assert!(
                (g as i32 - w as i32).abs() <= 1,
                "{what}: code {i} got {g}, want {w}"
            );
            off += 1;
        }
    }
    assert!(
        off <= budget,
        "{what}: {off} of {} codes differ by one (budget {budget})",
        got.len()
    );
}

fn assert_bytes(what: &str, got: &[u8], want: &[u8], budget: usize) {
    assert_eq!(got.len(), want.len(), "{what}: length mismatch");
    let bad: Vec<usize> = (0..got.len()).filter(|&i| got[i] != want[i]).collect();
    assert!(
        bad.len() <= budget,
        "{what}: {} of {} bytes differ (budget {budget}); first at {}: got {:#04x}, want {:#04x}",
        bad.len(),
        got.len(),
        bad[0],
        got[bad[0]],
        want[bad[0]]
    );
}

// ---------------------------------------------------------------------------------------------
// Rotations and reductions in the CUDA operand order
// ---------------------------------------------------------------------------------------------

/// One radix-4 stage over the base-4 digit at `stride` of a 256-element block.
fn stage(v: &mut [f32], stride: usize, f: impl Fn(usize, [f32; 4]) -> f32) {
    let src = v.to_vec();
    for (e, out) in v.iter_mut().enumerate() {
        let q = (e / stride) & 3;
        let b = e - q * stride;
        *out = f(
            q,
            [
                src[b],
                src[b + stride],
                src[b + 2 * stride],
                src[b + 3 * stride],
            ],
        );
    }
}

fn h4_dot(d: usize, m: [f32; 4]) -> f32 {
    let [x0, x1, x2, x3] = m;
    match d {
        0 => x0 + x1 + x2 - x3,
        1 => x0 + x1 - x2 + x3,
        2 => x0 - x1 + x2 + x3,
        _ => -x0 + x1 + x2 + x3,
    }
}

fn h4_sub2(q: usize, m: [f32; 4]) -> f32 {
    (((m[0] + m[1]) + m[2]) + m[3]) - 2.0 * m[3 - q]
}

/// `kernels.cu` warp rotation: three shuffle stages, then `h4_bfly`.
fn rot256_kernels(v: &mut [f32]) {
    for s in [1, 4, 16] {
        stage(v, s, |d, m| {
            0.5 * ((m[d] + m[d ^ 1]) + (m[d ^ 2] - m[d ^ 3]))
        });
    }
    stage(v, 64, |d, m| 0.5 * h4_dot(d, m));
}

/// `kernels.cu` fallback rotation of 64-groups inside a 256-block.
fn rot64_fallback(v: &mut [f32]) {
    for s in [1, 4, 16] {
        stage(v, s, |q, m| 0.5 * h4_sub2(q, m));
    }
}

/// `int8_linear.cu` convrot64 FHT over a 256-group.
fn fht256_convrot(v: &mut [f32]) {
    for s in [1, 4, 16, 64] {
        stage(v, s, |d, m| 0.5 * h4_dot(d, m));
    }
}

/// Lane 0 of a 32-lane shfl_down (or shfl_xor) sum tree.
fn tree(mut v: Vec<f32>, xor: bool) -> f32 {
    v.resize(32, 0.0);
    let mut off = 16;
    while off > 0 {
        let src = v.clone();
        for l in 0..32 {
            let p = if xor { l ^ off } else { l + off };
            if p < 32 {
                v[l] = src[l] + src[p];
            }
        }
        off >>= 1;
    }
    v[0]
}

/// Sum of squares in CUDA block order: per-thread FMA over a stride of `threads`, a tree per
/// warp, then the same tree over the warp partials.
fn block_sumsq(x: &[f32], threads: usize, xor: bool) -> f32 {
    let mut part = vec![0f32; threads];
    for (c, &v) in x.iter().enumerate() {
        part[c % threads] = v.mul_add(v, part[c % threads]);
    }
    let warps: Vec<f32> = part.chunks(32).map(|w| tree(w.to_vec(), xor)).collect();
    tree(warps, xor)
}

fn absmax(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |a, &b| a.max(b.abs()))
}

fn pcg_hash(x: u32) -> u32 {
    let state = x.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Nearest FP16 value of an exactly representable f64 (ties to even), for half additions.
fn round_f16_f64(x: f64) -> f32 {
    if x == 0.0 {
        return x as f32;
    }
    let e = (((x.abs().to_bits() >> 52) & 0x7ff) as i32 - 1023).max(-14);
    let ulp = 2f64.powi(e - 10);
    ((x / ulp).round_ties_even() * ulp) as f32
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot row quantizers and dequantization
// ---------------------------------------------------------------------------------------------

#[allow(clippy::too_many_arguments)]
fn host_hadamard(
    x: &[f32],
    rms_w: Option<&[f32]>,
    m: usize,
    k: usize,
    gs: i32,
    act: i32,
    eps: f32,
    dt: u32,
) -> (Vec<i8>, Vec<f32>) {
    let simd = gs == 256 && k.is_multiple_of(256) && k <= 28672;
    let threads = if simd && k > 14336 { 512 } else { 256 };
    let stride = if act == 1 { 2 * k } else { k };
    let mut q = vec![0i8; m * k];
    let mut scales = vec![0f32; m];
    for r in 0..m {
        let xr = &x[r * stride..(r + 1) * stride];
        let inv_rms = if act == 2 {
            1.0 / (block_sumsq(&xr[..k], threads, false) / k as f32 + eps).sqrt()
        } else {
            1.0
        };
        let mut v = vec![0f32; k.div_ceil(256) * 256];
        for c in 0..k {
            v[c] = match act {
                0 => xr[c],
                1 => rnd(silu(xr[c]) * xr[k + c], dt),
                3 => rnd(gelu_tanh(xr[c]), dt),
                _ => rnd(xr[c] * inv_rms * rms_w.map_or(1.0, |w| w[c]), dt),
            };
        }
        for blk in v.chunks_mut(256) {
            if simd {
                rot256_kernels(blk);
            } else if gs == 64 {
                rot64_fallback(blk);
            }
        }
        let amax = absmax(&v[..k]);
        let sc = if simd {
            (amax * (1.0 / 127.0)).max(1e-30)
        } else {
            (amax / 127.0).max(1e-30)
        };
        scales[r] = sc;
        let sc_t = rnd(sc, dt);
        for c in 0..k {
            q[r * k + c] = i8_code(rnd(rnd(v[c], dt) / sc_t, dt));
        }
    }
    (q, scales)
}

#[test]
fn hadamard_quant_int8_matches_rotation_scales_and_codes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(21);
    // (m, k, group_size): 256-groups in simdgroups (256 and 512 threads), the 64-group fallback
    // with a K tail, and the unrotated fallback for K % 256 != 0 and K > 28672.
    let shapes = [
        (3usize, 768usize, 256i32),
        (2, 14592, 256),
        (3, 200, 64),
        (2, 300, 256),
        (1, 28928, 256),
    ];
    for dt in [BF16, F16] {
        for &(m, k, gs) in &shapes {
            for act in [0, 1, 2, 3, 5] {
                if k > 1000 && act != 2 && act != 0 {
                    continue;
                }
                let stride = if act == 1 { 2 * k } else { k };
                let x = vec_dt(&mut rng, m * stride, 3.0, dt);
                let rms_w = vec_dt(&mut rng, k, 1.5, dt);
                // act 5 is the plain `x * rms_w` branch; act 2 also runs without a weight.
                let with_w = act != 2 || m != 2;
                let (dx, dw) = (upload(&gpu, &x, dt), upload(&gpu, &rms_w, dt));
                let q = gpu.zeros(m * k);
                let sc = gpu.zeros(m * 4);
                unsafe {
                    let f = if dt == BF16 {
                        kernels::dk_hadamard_quant_int8_bf16
                    } else {
                        kernels::dk_hadamard_quant_int8_f16
                    };
                    f(
                        dx.ptr(),
                        if with_w { dw.ptr() } else { null() },
                        q.ptr() as *mut i8,
                        sc.ptr() as *mut f32,
                        m as i64,
                        k as i64,
                        gs,
                        act,
                        1e-5,
                        gpu.stream(),
                    );
                }
                gpu.sync();
                let (wq, wsc) =
                    host_hadamard(&x, with_w.then_some(&rms_w[..]), m, k, gs, act, 1e-5, dt);
                let what = format!("hadamard dt={dt} m={m} k={k} gs={gs} act={act}");
                // Without a transcendental or rsqrt the scale is exact.
                let tol = if act == 0 || act == 5 { 0.0 } else { 2e-6 };
                assert_close(&what, &sc.read_f32(m), &wsc, 0.0, tol);
                assert_codes(&what, &read_i8(&q, m * k), &wq, m * k / 1000);
            }
        }
    }
}

fn host_rotate_quant(w: &[f32], n: usize, k: usize, gs: i32, seed: u64) -> (Vec<i8>, Vec<f32>) {
    let simd = gs == 256 && k.is_multiple_of(256) && k <= 28672;
    let mut q = vec![0i8; n * k];
    let mut scales = vec![0f32; n];
    for r in 0..n {
        let mut v = vec![0f32; k.div_ceil(256) * 256];
        for c in 0..k {
            v[c] = rh(w[r * k + c]);
        }
        for blk in v.chunks_mut(256) {
            if simd {
                rot256_kernels(blk);
                blk.iter_mut().for_each(|e| *e = rh(*e));
            } else if gs == 64 {
                rot64_fallback(blk);
            }
        }
        let sc = (absmax(&v[..k]).min(65504.0) * (1.0 / 127.0)).max(1e-30);
        scales[r] = sc;
        let sc_h = rh(sc);
        for c in 0..k {
            let idx = (r * k + c) as u64;
            let scaled = rh(rh(v[c]) / sc_h);
            let qv = if seed != 0 {
                let key = idx.wrapping_add(seed);
                let folded = (key as u32) ^ ((key >> 32) as u32);
                let noise = rh((pcg_hash(folded) >> 8) as f32 * (1.0 / 16_777_216.0));
                round_f16_f64(scaled as f64 + noise as f64).floor()
            } else {
                scaled.round_ties_even()
            };
            q[r * k + c] = qv.clamp(-128.0, 127.0) as i8;
        }
    }
    (q, scales)
}

fn host_dequant_convrot(
    q: &[i8],
    ws: &[f32],
    scalar: bool,
    n: usize,
    k: usize,
    gs: i32,
) -> Vec<f32> {
    let simd = gs == 256 && k.is_multiple_of(256);
    let mut out = vec![0f32; n * k];
    for r in 0..n {
        let s = if scalar { ws[0] } else { ws[r] };
        let mut v = vec![0f32; k.div_ceil(256) * 256];
        for c in 0..k {
            v[c] = q[r * k + c] as f32 * s;
        }
        for blk in v.chunks_mut(256) {
            if simd {
                rot256_kernels(blk);
                blk.iter_mut().for_each(|e| *e = rh(*e));
            } else if gs == 256 || gs == 64 {
                let strides: &[usize] = if gs == 256 {
                    &[1, 4, 16, 64]
                } else {
                    &[1, 4, 16]
                };
                for &st in strides {
                    stage(blk, st, h4_sub2);
                }
                let f = if gs == 256 { 0.0625 } else { 0.125 };
                blk.iter_mut().for_each(|e| *e *= f);
            }
        }
        out[r * k..(r + 1) * k].copy_from_slice(&v[..k]);
    }
    out
}

#[test]
fn rotate_quant_f32_to_i8_and_dequant_convrot_match_host() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(33);
    // (n, k, group_size, stochastic seed): both roundings on every path.
    let cases = [
        (5usize, 512usize, 256i32, 0u64),
        (3, 768, 256, 0x1234_5678_9abc),
        (2, 14592, 256, 0),
        (3, 200, 64, 0),
        (3, 200, 64, 99),
        (2, 300, 256, 7),
    ];
    for &(n, k, gs, seed) in &cases {
        let w = rng.vec(n * k, 2.0);
        let (dw, q, sc) = (gpu.f32s(&w), gpu.zeros(n * k), gpu.zeros(n * 4));
        unsafe {
            kernels::dk_rotate_quant_f32_to_i8(
                dw.ptr() as *const f32,
                q.ptr() as *mut i8,
                sc.ptr() as *mut f32,
                n as i64,
                k as i64,
                gs,
                seed,
                gpu.stream(),
            );
        }
        gpu.sync();
        let (wq, wsc) = host_rotate_quant(&w, n, k, gs, seed);
        let what = format!("rotate_quant n={n} k={k} gs={gs} seed={seed}");
        assert_close(&what, &sc.read_f32(n), &wsc, 0.0, 0.0);
        assert_codes(&what, &read_i8(&q, n * k), &wq, 0);
    }

    // (n, k, group_size, scalar scale): simdgroup 256-groups, the padded 256-group and 64-group
    // fallbacks, and a group size that only scales.
    let cases = [
        (5usize, 512usize, 256i32, false),
        (3, 300, 256, true),
        (4, 200, 64, false),
        (2, 100, 32, true),
    ];
    for &(n, k, gs, scalar) in &cases {
        let qv = rand_i8(&mut rng, n * k);
        let ws: Vec<f32> = (0..n).map(|r| 0.01 + 0.003 * r as f32).collect();
        let (dq, dws, out) = (i8s(&gpu, &qv), gpu.f32s(&ws), gpu.zeros(n * k * 4));
        unsafe {
            kernels::dk_dequant_convrot_i8_to_f32(
                dq.ptr() as *const i8,
                dws.ptr() as *const f32,
                scalar as i32,
                out.ptr() as *mut f32,
                n as i64,
                k as i64,
                gs,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want = host_dequant_convrot(&qv, &ws, scalar, n, k, gs);
        assert_close(
            &format!("dequant_convrot n={n} k={k} gs={gs}"),
            &out.read_f32(n * k),
            &want,
            0.0,
            0.0,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// INT8 GEMM epilogue and embedding gather
// ---------------------------------------------------------------------------------------------

#[test]
fn int8_dequant_epilogue_all_modes_and_embedding_gather() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(45);
    let (m, n, segs) = (5usize, 37usize, 3usize);
    let c: Vec<i32> = (0..m * n)
        .map(|_| (rng.next_u32() % 20001) as i32 - 10000)
        .collect();
    let rs: Vec<f32> = (0..m).map(|_| 1e-3 * (1.0 + rng.f32(0.5))).collect();
    let ws = rng.vec(n, 0.02);
    let bias = rng.vec(n, 1.0);
    let gate = rng.vec(segs * n, 1.5);
    let seg_ids: Vec<i32> = vec![2, 0, 1, 2, 0];
    let (dc, drs, dws, db, dgate, dseg) = (
        gpu.i32s(&c),
        gpu.f32s(&rs),
        gpu.f32s(&ws),
        gpu.f32s(&bias),
        gpu.f32s(&gate),
        gpu.i32s(&seg_ids),
    );
    for dt in [BF16, F16] {
        let resid = vec_dt(&mut rng, m * n, 4.0, dt);
        let gate_out = vec_dt(&mut rng, n, 1.5, dt);
        let (dres, dgo) = (upload(&gpu, &resid, dt), upload(&gpu, &gate_out, dt));
        for mode in 0..5 {
            for (scalar, with_bias) in [(false, true), (true, false)] {
                let out = gpu.zeros(m * n * 2);
                let g = if mode == 4 { dgo.ptr() } else { dgate.ptr() };
                unsafe {
                    let f = if dt == BF16 {
                        kernels::dk_int8_dequant_epilogue_bf16
                    } else {
                        kernels::dk_int8_dequant_epilogue_f16
                    };
                    f(
                        dc.ptr() as *const i32,
                        drs.ptr() as *const f32,
                        dws.ptr() as *const f32,
                        scalar as i32,
                        if with_bias {
                            db.ptr() as *const f32
                        } else {
                            null()
                        },
                        dres.ptr(),
                        g as *const f32,
                        dseg.ptr() as *const i32,
                        out.ptr(),
                        m as i64,
                        n as i64,
                        mode,
                        gpu.stream(),
                    );
                }
                gpu.sync();
                let want: Vec<f32> = (0..m * n)
                    .map(|idx| {
                        let (r, col) = (idx / n, idx % n);
                        let w = if scalar { ws[0] } else { ws[col] };
                        let mut v = c[idx] as f32 * rs[r] * w;
                        if with_bias {
                            v += rnd(bias[col], dt);
                        }
                        v = rnd(v, dt);
                        let res = resid[idx];
                        rnd(
                            match mode {
                                1 => res + rnd(gate[seg_ids[r] as usize * n + col], dt) * v,
                                2 => res + rnd(gate[col], dt) * v,
                                3 => res + v,
                                4 => res + gate_out[col] * v,
                                _ => v,
                            },
                            dt,
                        )
                    })
                    .collect();
                assert_close(
                    &format!("epilogue dt={dt} mode={mode} scalar={scalar} bias={with_bias}"),
                    &read_dt(&out, m * n, dt),
                    &want,
                    1e-3,
                    1e-2,
                );
            }
        }
    }

    // Embedding gather: repeated and unordered token ids, per-token and scalar scales.
    let (vocab, dim) = (11usize, 37usize);
    let w = rand_i8(&mut rng, vocab * dim);
    let ws: Vec<f32> = (0..vocab).map(|t| 0.01 * (t as f32 + 1.0)).collect();
    let toks: Vec<i64> = vec![7, 0, 10, 7, 3, 1, 9];
    let (dw, dws, dt) = (i8s(&gpu, &w), gpu.f32s(&ws), i64s(&gpu, &toks));
    for scalar in [false, true] {
        let out = gpu.zeros(toks.len() * dim * 2);
        unsafe {
            kernels::dk_int8_embedding_gather_bf16(
                dw.ptr() as *const i8,
                dws.ptr() as *const f32,
                scalar as i32,
                dt.ptr() as *const i64,
                out.ptr(),
                toks.len() as i64,
                dim as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..toks.len() * dim)
            .map(|i| {
                let tok = toks[i / dim] as usize;
                let s = if scalar { ws[0] } else { ws[tok] };
                rb(w[tok * dim + i % dim] as f32 * s)
            })
            .collect();
        assert_close(
            &format!("embedding gather scalar={scalar}"),
            &out.read_bf16(toks.len() * dim),
            &want,
            0.0,
            0.0,
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Fused INT8 GEMM with dequant epilogue
// ---------------------------------------------------------------------------------------------

/// `launch_cutlass_int8_dequant` and its residual variant against exact int32 dot products and
/// the CUTLASS epilogue's rounding points: `t = out(acc * xs[m] * ws[n] + bias[n])`, then
/// `out(t * rscale[n] + resid[m, n])`. On a 32-WGP gfx12 GPU the shapes reach every kernel the
/// launcher picks (the GEMV at M <= 4, 32x32, 32x64, 64x64 and 64x128 tiles, and 128x128 tiles
/// with 8 and 16 waves), with M, N and K tails. Large shapes compare a fixed sample of rows so
/// the host reference stays fast. Other GPUs decline, and the test skips there.
#[test]
fn fused_int8_gemm_dequant_matches_exact_dot_products() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(46);
    let shapes: [(usize, usize, usize); 9] = [
        (1, 72, 4112),
        (3, 200, 48),
        (37, 200, 1040),
        (40, 3072, 1040),
        (100, 2048, 1040),
        (200, 2112, 1040),
        (520, 2056, 2064),
        (1024, 1280, 4096),
        (1024, 4224, 4112),
    ];
    for (m, n, k) in shapes {
        let a = rand_i8(&mut rng, m * k);
        let b = rand_i8(&mut rng, n * k);
        let xs: Vec<f32> = (0..m).map(|_| 1e-3 * (1.0 + rng.f32(0.5))).collect();
        let ws: Vec<f32> = (0..n).map(|_| 1e-3 * (1.0 + rng.f32(0.5))).collect();
        let (da, db, dxs, dws) = (i8s(&gpu, &a), i8s(&gpu, &b), gpu.f32s(&xs), gpu.f32s(&ws));
        let rows: Vec<usize> = if m * n * k <= 1 << 28 {
            (0..m).collect()
        } else {
            [0, 1, 15, 16, 127, 128, 129, m / 2, m - 2, m - 1].to_vec()
        };
        let acc: Vec<i32> = rows
            .iter()
            .flat_map(|&r| {
                let ar = &a[r * k..(r + 1) * k];
                b.chunks(k)
                    .map(|br| {
                        ar.iter()
                            .zip(br)
                            .map(|(&x, &y)| x as i32 * y as i32)
                            .sum::<i32>()
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        for dt in [BF16, F16, F32] {
            let esz = if dt == F32 { 4 } else { 2 };
            let bias = vec_dt(&mut rng, n, 1.0, dt);
            let rscale = vec_dt(&mut rng, n, 1.5, dt);
            let resid = vec_dt(&mut rng, m * n, 4.0, dt);
            let (dbias, drs, dres) = (
                upload(&gpu, &bias, dt),
                upload(&gpu, &rscale, dt),
                upload(&gpu, &resid, dt),
            );
            for (residual, with_bias) in [(false, true), (false, false), (true, true)] {
                let out = gpu.zeros(m * n * esz);
                let bias_ptr = if with_bias {
                    dbias.ptr() as *const c_void
                } else {
                    null()
                };
                let ok = unsafe {
                    if residual {
                        kernels::launch_cutlass_int8_dequant_residual(
                            da.ptr(),
                            db.ptr(),
                            dxs.ptr(),
                            dws.ptr(),
                            bias_ptr,
                            drs.ptr(),
                            dres.ptr(),
                            out.ptr(),
                            m as i64,
                            n as i64,
                            k as i64,
                            dt as i32,
                            gpu.stream(),
                        )
                    } else {
                        kernels::launch_cutlass_int8_dequant(
                            da.ptr(),
                            db.ptr(),
                            dxs.ptr(),
                            dws.ptr(),
                            bias_ptr,
                            out.ptr(),
                            m as i64,
                            n as i64,
                            k as i64,
                            dt as i32,
                            gpu.stream(),
                        )
                    }
                };
                assert!(ok, "fused int8 GEMM declined m={m} n={n} k={k} dt={dt}");
                gpu.sync();
                let all = read_dt(&out, m * n, dt);
                let mut got = Vec::with_capacity(rows.len() * n);
                let mut want = Vec::with_capacity(rows.len() * n);
                for (ri, &r) in rows.iter().enumerate() {
                    for col in 0..n {
                        let mut v = acc[ri * n + col] as f32 * xs[r];
                        v *= ws[col];
                        if with_bias {
                            v += bias[col];
                        }
                        let mut t = rnd(v, dt);
                        if residual {
                            t = rnd(t * rscale[col] + resid[r * n + col], dt);
                        }
                        got.push(all[r * n + col]);
                        want.push(t);
                    }
                }
                assert_close(
                    &format!(
                        "fused int8 m={m} n={n} k={k} dt={dt} residual={residual} bias={with_bias}"
                    ),
                    &got,
                    &want,
                    0.0,
                    0.0,
                );
            }
        }
    }

    // Declined cases return false and leave the output alone, so the caller falls back.
    let (da, dxs) = (gpu.zeros(64 * 48), gpu.zeros(256));
    let out = gpu.zeros(64 * 64 * 2);
    unsafe {
        let launch = |a: *mut c_void, k: i64| {
            kernels::launch_cutlass_int8_dequant(
                a,
                da.ptr(),
                dxs.ptr(),
                dxs.ptr(),
                null(),
                out.ptr(),
                4,
                4,
                k,
                BF16 as i32,
                gpu.stream(),
            )
        };
        assert!(!launch(da.ptr(), 40), "K not a multiple of 16");
        assert!(!launch(da.at(8), 32), "A not 16-byte aligned");
        assert!(launch(da.ptr(), 0), "K == 0 writes nothing and succeeds");
        assert!(
            !kernels::launch_cutlass_int8_dequant_residual(
                da.ptr(),
                da.ptr(),
                dxs.ptr(),
                dxs.ptr(),
                null(),
                null(),
                out.ptr(),
                out.ptr(),
                4,
                4,
                32,
                BF16 as i32,
                gpu.stream(),
            ),
            "residual without rscale"
        );
    }
    gpu.sync();
    assert!(
        out.read_u16(64 * 64).iter().all(|&v| v == 0),
        "a declined launch wrote output"
    );
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot fused GEMV
// ---------------------------------------------------------------------------------------------

fn stable_tanh(x: f32) -> f32 {
    let t = (-2.0 * x.abs()).exp_m1();
    (-t / (t + 2.0)).copysign(x)
}

/// The activation's INT8 ConvRot codes and scale, as `convrot64_quantize_row` computes them.
fn host_convrot_act(
    x: &[f32],
    aw: &[f32],
    eps: f32,
    k: usize,
    act: i32,
    dt: u32,
) -> (Vec<i8>, f32) {
    let rstd = if act == 3 {
        1.0 / (block_sumsq(&x[..k], 512, false) / k as f32 + eps).sqrt()
    } else {
        1.0
    };
    let mut v: Vec<f32> = (0..k)
        .map(|c| {
            let a = x[c];
            match act {
                1 => 0.5 * a * (1.0 + (0.797_884_6 * (a + 0.044715 * a * a * a)).tanh()),
                2 => (a / (1.0 + (-a).exp())) * x[k + c],
                3 => a * rstd * aw[c],
                4 => {
                    let gate = x[k + c];
                    4.0 * stable_tanh(gate / 4.0) / (1.0 + (-gate).exp())
                        * (25.0 * stable_tanh(a / 25.0))
                }
                _ => a,
            }
        })
        .collect();
    v.chunks_mut(256).for_each(fht256_convrot);
    let finite = match dt {
        F16 => 65504.0,
        BF16 => 3.389_531_4e38,
        _ => f32::MAX,
    };
    let scale = (absmax(&v).min(finite) * (1.0 / 127.0)).max(1e-30);
    let st = rnd(scale, dt);
    let q = v
        .iter()
        .map(|&e| i8_code(rnd(rnd(e, dt) / st, dt)))
        .collect();
    (q, scale)
}

#[test]
fn quantize_int8_rowwise_convrot64_matches_row_quantizer_for_every_row() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(91);
    // (rows, k, dtype): one row, a 256-wide row (one group for 16 simdgroups) and more groups
    // than simdgroups (K = 5120 is 20 groups), with odd row counts.
    let shapes = [
        (1usize, 768usize, BF16),
        (7, 256, F16),
        (5, 5120, BF16),
        (3, 1280, F32),
    ];
    for &(m, k, dt) in &shapes {
        for act in 0..5 {
            let xk = if act == 2 || act == 4 { 2 * k } else { k };
            let x = vec_dt(&mut rng, m * xk, 3.0, dt);
            let aw = vec_dt(&mut rng, k, 1.5, dt);
            let (dx, daw) = (upload(&gpu, &x, dt), upload(&gpu, &aw, dt));
            for (stochastic, seed) in [(false, 0u64), (true, 0x1234_5678_9abc_u64)] {
                if stochastic && act != 0 {
                    continue;
                }
                let (q, sc) = (gpu.zeros(m * k), gpu.zeros(m * 4));
                unsafe {
                    kernels::launch_quantize_int8_rowwise_convrot64_kernel(
                        dx.ptr(),
                        q.ptr(),
                        sc.ptr(),
                        m as i64,
                        k as i64,
                        256,
                        dt as i32,
                        stochastic,
                        act,
                        seed,
                        daw.ptr(),
                        1e-5,
                        gpu.stream(),
                    )
                };
                gpu.sync();
                let (got_q, got_s) = (read_i8(&q, m * k), sc.read_f32(m));
                for r in 0..m {
                    let what = format!(
                        "convrot64 quant m={m} k={k} dt={dt} act={act} sr={stochastic} row={r}"
                    );
                    let (mut want_q, want_s) =
                        host_convrot_act(&x[r * xk..(r + 1) * xk], &aw, 1e-5, k, act, dt);
                    if stochastic {
                        let mut v = x[r * k..(r + 1) * k].to_vec();
                        v.chunks_mut(256).for_each(fht256_convrot);
                        let st = rnd(want_s, dt);
                        want_q = v
                            .iter()
                            .enumerate()
                            .map(|(c, &e)| {
                                let key = (r * k + c) as u64 + seed;
                                let folded = (key as u32) ^ ((key >> 32) as u32);
                                let noise =
                                    rnd((pcg_hash(folded) >> 8) as f32 * (1.0 / 16_777_216.0), dt);
                                let scaled = rnd(rnd(e, dt) / st, dt);
                                rnd(scaled + noise, dt).floor().clamp(-128.0, 127.0) as i8
                            })
                            .collect();
                    }
                    let row_q = &got_q[r * k..(r + 1) * k];
                    if act == 0 {
                        assert_eq!(got_s[r], want_s, "{what}: scale");
                        assert_codes(&what, row_q, &want_q, 0);
                    } else {
                        assert_close(&what, &got_s[r..r + 1], &[want_s], 0.0, 1e-5);
                        assert_codes(&what, row_q, &want_q, k / 1000);
                    }
                }
            }
        }
    }
}

#[test]
fn int8_gemv_convrot_fused_matches_quantized_dot_and_rejects_bad_shapes() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(57);
    // (n, k, input dtype, output dtype): fewer and more 256-groups than the 16 simdgroups,
    // N not a multiple of 16 and N past the 64-group grid (grid-stride columns).
    let shapes = [
        (37usize, 768usize, BF16, BF16),
        (1100, 5120, F16, F32),
        (21, 512, F32, F16),
    ];
    for &(n, k, idt, odt) in &shapes {
        for act in 0..5 {
            let xk = if act == 2 || act == 4 { 2 * k } else { k };
            let x = vec_dt(&mut rng, xk, 3.0, idt);
            let aw = vec_dt(&mut rng, k, 1.5, idt);
            let w = rand_i8(&mut rng, n * k);
            let ws: Vec<f32> = (0..n).map(|_| 0.002 * (1.0 + rng.f32(0.5))).collect();
            let bias = vec_dt(&mut rng, n, 1.0, odt);
            let resid = vec_dt(&mut rng, n, 4.0, odt);
            let (dx, daw, dw, dws, db, dres) = (
                upload(&gpu, &x, idt),
                upload(&gpu, &aw, idt),
                i8s(&gpu, &w),
                gpu.f32s(&ws),
                upload(&gpu, &bias, odt),
                upload(&gpu, &resid, odt),
            );
            let (qa, xs) = host_convrot_act(&x, &aw, 1e-5, k, act, idt);
            for (per_col, extras) in [(true, true), (false, false)] {
                let osz = if odt == F32 { 4 } else { 2 };
                let out = gpu.zeros(n * osz);
                let ok = unsafe {
                    kernels::dk_int8_gemv_convrot_fused(
                        dx.ptr(),
                        idt as i32,
                        act,
                        daw.ptr(),
                        1e-5,
                        dw.ptr(),
                        dws.ptr(),
                        if extras { db.ptr() } else { null() },
                        extras,
                        out.ptr(),
                        odt as i32,
                        n as i64,
                        k as i64,
                        if per_col { n as i64 } else { 1 },
                        if extras { dres.ptr() } else { null() },
                        gpu.stream(),
                    )
                };
                assert!(ok, "convrot gemv rejected n={n} k={k}");
                gpu.sync();
                let want: Vec<f32> = (0..n)
                    .map(|r| {
                        let acc: i32 = (0..k).map(|c| qa[c] as i32 * w[r * k + c] as i32).sum();
                        let mut v = acc as f32 * xs * ws[if per_col { r } else { 0 }];
                        if extras {
                            v += bias[r];
                            v = resid[r] + rnd(v, odt);
                        }
                        rnd(v, odt)
                    })
                    .collect();
                assert_close(
                    &format!(
                        "convrot gemv n={n} k={k} in={idt} out={odt} act={act} extras={extras}"
                    ),
                    &read_dt(&out, n, odt),
                    &want,
                    0.02,
                    1e-2,
                );
            }
        }
    }

    // One-hot weight rows read back single activation codes: out[r] = q[r] * scale * w_scale
    // exposes the prologue's rotation order and rounding, which the dot products average out.
    let k = 1280usize;
    let mut onehot = vec![0i8; k * k];
    (0..k).for_each(|r| onehot[r * k + r] = 1);
    let dw = i8s(&gpu, &onehot);
    let dws = gpu.f32s(&[0.5]);
    for idt in [BF16, F16] {
        for act in 0..5 {
            let xk = if act == 2 || act == 4 { 2 * k } else { k };
            let x = vec_dt(&mut rng, xk, 3.0, idt);
            let aw = vec_dt(&mut rng, k, 1.5, idt);
            let (dx, daw, out) = (
                upload(&gpu, &x, idt),
                upload(&gpu, &aw, idt),
                gpu.zeros(k * 4),
            );
            let ok = unsafe {
                kernels::dk_int8_gemv_convrot_fused(
                    dx.ptr(),
                    idt as i32,
                    act,
                    daw.ptr(),
                    1e-5,
                    dw.ptr(),
                    dws.ptr(),
                    null(),
                    false,
                    out.ptr(),
                    F32 as i32,
                    k as i64,
                    k as i64,
                    1,
                    null(),
                    gpu.stream(),
                )
            };
            assert!(ok);
            gpu.sync();
            let (qa, xs) = host_convrot_act(&x, &aw, 1e-5, k, act, idt);
            let got = out.read_f32(k);
            let what = format!("convrot gemv codes in={idt} act={act}");
            if act == 0 {
                let want: Vec<f32> = qa.iter().map(|&q| q as f32 * xs * 0.5).collect();
                assert_close(&what, &got, &want, 0.0, 0.0);
            }
            let codes: Vec<i8> = got
                .iter()
                .map(|&v| (v / (xs * 0.5)).round() as i8)
                .collect();
            assert_codes(&what, &codes, &qa, k / 1000);
        }
    }

    // Status codes: empty shapes succeed; everything the CUDA launcher rejects fails.
    let (dx, dw, dws, out) = (
        gpu.u16s(&vec![0; 1024]),
        gpu.zeros(4096),
        gpu.f32s(&[1.0; 4]),
        gpu.zeros(64),
    );
    let call = |act: i32,
                aw: *const c_void,
                w: *const c_void,
                idt: i32,
                n: i64,
                k: i64,
                wss: i64| unsafe {
        kernels::dk_int8_gemv_convrot_fused(
            dx.ptr(),
            idt,
            act,
            aw,
            1e-5,
            w,
            dws.ptr(),
            null(),
            false,
            out.ptr(),
            2,
            n,
            k,
            wss,
            null(),
            gpu.stream(),
        )
    };
    assert!(call(0, null(), dw.ptr(), 2, 0, 256, 1));
    assert!(call(0, null(), dw.ptr(), 2, 4, 0, 1));
    assert!(!call(0, null(), dw.ptr(), 2, 4, 300, 1), "K % 256 != 0");
    assert!(!call(0, null(), dw.at(4), 2, 4, 256, 1), "unaligned weight");
    assert!(!call(0, null(), dw.ptr(), 2, 4, 256, 3), "scale size");
    assert!(
        !call(3, null(), dw.ptr(), 2, 4, 256, 1),
        "RMSNorm without weight"
    );
    assert!(!call(7, null(), dw.ptr(), 2, 4, 256, 1), "activation code");
    assert!(!call(0, null(), dw.ptr(), 5, 4, 256, 1), "dtype code");
    assert!(!call(0, null(), dw.ptr(), 2, -4, 256, 1), "negative N");
    gpu.sync();
}

// ---------------------------------------------------------------------------------------------
// NVFP4
// ---------------------------------------------------------------------------------------------

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn e4m3_dec(b: u8) -> f32 {
    let e = ((b >> 3) & 15) as i32;
    let m = (b & 7) as f32;
    if e == 15 && b & 7 == 7 {
        return f32::NAN;
    }
    let v = if e == 0 {
        m / 512.0
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    };
    if b & 0x80 != 0 {
        -v
    } else {
        v
    }
}

/// Positive scale to UE4M3, round to nearest even, saturating at 448 (0 for v <= 0 or NaN).
fn ue4m3(v: f32) -> u8 {
    if v.is_nan() || v <= 0.0 {
        return 0;
    }
    let a = v.min(448.0);
    if a < 0.015625 {
        return (a * 512.0).round_ties_even() as u8;
    }
    let mut u = a.to_bits();
    u += 0x7ffff + ((u >> 20) & 1);
    let e = (u >> 23) - 127 + 7;
    ((e << 3) | ((u >> 20) & 7)) as u8
}

fn e2m1(v: f32) -> u8 {
    let a = v.abs();
    let code = if a <= 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a <= 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a <= 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a <= 5.0 {
        6
    } else {
        7
    };
    if v.is_sign_negative() {
        code | 8
    } else {
        code
    }
}

/// Packs 16 values (already divided by their scale) lo-nibble first.
fn pack16(vals: &[f32], inv: f32) -> Vec<u8> {
    (0..8)
        .map(|j| {
            let a0 = (vals[2 * j] * inv).clamp(-6.0, 6.0);
            let a1 = (vals[2 * j + 1] * inv).clamp(-6.0, 6.0);
            e2m1(a0) | (e2m1(a1) << 4)
        })
        .collect()
}

#[test]
fn nvfp4_quant_act_all_modes_and_dequant_tile() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(69);
    // K = 200 leaves an 8-column tail that no 16-block covers; rows past m_real are zeroed.
    let (m_real, m_pad, k) = (3usize, 5usize, 200usize);
    let (kh, kb) = (k / 2, k / 16);
    for dt in [BF16, F16] {
        for act in 0..4 {
            for opt in [true, false] {
                let stride = if act == 2 { 2 * k } else { k };
                let x = vec_dt(&mut rng, m_pad * stride, 3.0, dt);
                let rms_w = vec_dt(&mut rng, k, 1.5, dt);
                let pre = vec_dt(&mut rng, k, 2.0, dt);
                // Every 13th smoothing factor is zero, which zeroes its column.
                let smooth: Vec<f32> = (0..k)
                    .map(|c| {
                        if c % 13 == 5 {
                            0.0
                        } else {
                            rnd(0.5 + rng.f32(0.4), dt)
                        }
                    })
                    .collect();
                let (dx, dr, dp, ds) = (
                    upload(&gpu, &x, dt),
                    upload(&gpu, &rms_w, dt),
                    upload(&gpu, &pre, dt),
                    upload(&gpu, &smooth, dt),
                );
                let fill = gpu.bytes(&vec![0xaa; m_pad * k * 2]);
                let (q, sf, s2) = (
                    gpu.bytes(&vec![0xaa; m_pad * kh]),
                    gpu.bytes(&vec![0xaa; m_pad * kb]),
                    gpu.f32s(&vec![-1.0; m_pad]),
                );
                let p = |b: &Buf| {
                    if opt {
                        b.ptr() as *const c_void
                    } else {
                        null()
                    }
                };
                unsafe {
                    kernels::dk_nvfp4_quant_act(
                        dx.ptr(),
                        dt as i32,
                        act,
                        p(&dr),
                        1e-5,
                        p(&dp),
                        p(&ds),
                        if opt { fill.ptr() } else { null_mut() },
                        q.ptr() as *mut u8,
                        sf.ptr() as *mut u8,
                        s2.ptr() as *mut f32,
                        m_real as i64,
                        m_pad as i64,
                        k as i64,
                        gpu.stream(),
                    );
                }
                gpu.sync();

                let mut wq = vec![0u8; m_pad * kh];
                let mut wsf = vec![0u8; m_pad * kb];
                let mut ws2 = vec![0f32; m_pad];
                let mut wact = vec![0f32; m_pad * k];
                for r in 0..m_real {
                    let xr = &x[r * stride..(r + 1) * stride];
                    let rstd = if act == 3 {
                        1.0 / (block_sumsq(&xr[..k], 256, true) / k as f32 + 1e-5).sqrt()
                    } else {
                        1.0
                    };
                    let (vals, raws): (Vec<f32>, Vec<f32>) = (0..k)
                        .map(|c| {
                            let mut v = match act {
                                3 => rnd(
                                    rnd(xr[c] * rstd, dt) * if opt { rms_w[c] } else { 1.0 },
                                    dt,
                                ),
                                2 => rnd(rnd(silu(xr[c]), dt) * xr[k + c], dt),
                                1 => rnd(gelu_tanh(xr[c]), dt),
                                _ => xr[c],
                            };
                            if opt {
                                v *= pre[c];
                            }
                            let raw = v;
                            if opt {
                                v = if smooth[c].abs() > 1e-12 {
                                    v / smooth[c]
                                } else {
                                    0.0
                                };
                            }
                            (v, raw)
                        })
                        .unzip();
                    for c in 0..k {
                        wact[r * k + c] = rnd(raws[c], dt);
                    }
                    let mut s = absmax(&vals) / 2688.0;
                    if s.is_nan() || s <= 0.0 {
                        s = 1e-12;
                    }
                    ws2[r] = s;
                    for b in 0..kb {
                        let blk = &vals[b * 16..b * 16 + 16];
                        let bs = ue4m3((absmax(blk) * (1.0 / 6.0)) * (1.0 / s));
                        wsf[r * kb + b] = bs;
                        let q_bs = e4m3_dec(bs) * s;
                        let inv = if q_bs > 0.0 { 1.0 / q_bs } else { 0.0 };
                        wq[r * kh + b * 8..r * kh + b * 8 + 8].copy_from_slice(&pack16(blk, inv));
                    }
                }
                let what = format!("nvfp4 quant_act dt={dt} act={act} opt={opt}");
                let tol = if act == 0 { 0.0 } else { 2e-6 };
                assert_close(&what, &s2.read_f32(m_pad), &ws2, 0.0, tol);
                assert_bytes(&what, &sf.read_u8(m_pad * kb), &wsf, 0);
                // Bytes past the last block of a real row stay untouched.
                let got_q = q.read_u8(m_pad * kh);
                for r in 0..m_real {
                    for i in kb * 8..kh {
                        wq[r * kh + i] = got_q[r * kh + i];
                    }
                }
                assert_bytes(&what, &got_q, &wq, m_real * kh / 200);
                if opt {
                    let got = read_dt(&fill, m_pad * k, dt);
                    assert_close(&what, &got[..m_real * k], &wact[..m_real * k], 0.0, 1e-2);
                }
            }
        }
    }

    // Dequant tile: rows [2, 5) of a 6-row weight, both output dtypes.
    let (n, k, off, cnt) = (6usize, 96usize, 2usize, 3usize);
    let w = rand_u8(&mut rng, n * k / 2);
    let sfb: Vec<u8> = (0..n * k / 16)
        .map(|_| (rng.next_u32() % 0x7e) as u8)
        .collect();
    let s2: Vec<f32> = (0..n).map(|r| 0.05 * (r as f32 + 1.0)).collect();
    let (dw, dsf, ds2) = (gpu.bytes(&w), gpu.bytes(&sfb), gpu.f32s(&s2));
    for dt in [BF16, F16] {
        let out = gpu.zeros(cnt * k * 2);
        unsafe {
            kernels::dk_nvfp4_dequant_tile(
                dw.ptr() as *const u8,
                dsf.ptr() as *const u8,
                ds2.ptr() as *const f32,
                out.ptr(),
                dt as i32,
                off as i64,
                cnt as i64,
                k as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = (0..cnt * k)
            .map(|i| {
                let (r, c) = (off + i / k, i % k);
                let b = w[r * k / 2 + c / 2];
                let nib = if c & 1 == 1 { b >> 4 } else { b & 15 };
                rnd(
                    E2M1[nib as usize] * (e4m3_dec(sfb[r * k / 16 + c / 16]) * s2[r]),
                    dt,
                )
            })
            .collect();
        assert_close(
            &format!("nvfp4 dequant dt={dt}"),
            &read_dt(&out, cnt * k, dt),
            &want,
            0.0,
            0.0,
        );
    }
}

#[test]
fn nvfp4_gemv_fused_staged_unstaged_vector_and_scalar_paths() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(81);
    // (n, k, weight byte offset): K % 32 == 0 aligned (two blocks per step), K % 32 != 0, an
    // 8-byte-misaligned weight, and K past the staging limit on both paths.
    let shapes = [
        (37usize, 192usize, 0usize),
        (19, 200, 0),
        (13, 192, 8),
        (9, 16896, 0),
        (9, 16912, 0),
    ];
    for (si, &(n, k, woff)) in shapes.iter().enumerate() {
        for act in 0..4 {
            // Optional inputs alternate so every mode runs with and without them.
            let opt = (act as usize + si).is_multiple_of(2);
            let xk = if act == 1 { 2 * k } else { k };
            let x = rng.vec_bf16(xk, 2.0);
            let rms_w = rng.vec_bf16(k, 1.5);
            let pre = rng.vec_bf16(k, 2.0);
            let smooth: Vec<f32> = (0..k)
                .map(|c| {
                    if c % 17 == 3 {
                        0.0
                    } else {
                        rb(0.5 + rng.f32(0.4))
                    }
                })
                .collect();
            let w = rand_u8(&mut rng, n * k / 2);
            let sfb: Vec<u8> = (0..n * (k / 16))
                .map(|_| 0x20 + (rng.next_u32() % 0x30) as u8)
                .collect();
            let s2: Vec<f32> = (0..n).map(|r| 0.01 * (r as f32 + 1.0)).collect();
            let bias = rng.vec_bf16(n, 1.0);
            let resid = rng.vec_bf16(n, 4.0);
            let mut wbytes = vec![0u8; woff];
            wbytes.extend_from_slice(&w);
            let (dx, dr, dp, ds, dw, dsf, ds2, db, dres) = (
                gpu.u16s(&bf16s(&x)),
                gpu.u16s(&bf16s(&rms_w)),
                gpu.u16s(&bf16s(&pre)),
                gpu.u16s(&bf16s(&smooth)),
                gpu.bytes(&wbytes),
                gpu.bytes(&sfb),
                gpu.f32s(&s2),
                gpu.u16s(&bf16s(&bias)),
                gpu.u16s(&bf16s(&resid)),
            );
            let act_out = gpu.zeros(k * 2);
            let out = gpu.zeros(n * 2);
            let p = |b: &Buf| {
                if opt {
                    b.ptr() as *const c_void
                } else {
                    null()
                }
            };
            unsafe {
                kernels::dk_nvfp4_gemv_fused_bf16(
                    dx.ptr(),
                    p(&dr),
                    1e-5,
                    p(&dp),
                    p(&ds),
                    if opt { act_out.ptr() } else { null_mut() },
                    dw.at(woff) as *const u8,
                    dsf.ptr() as *const u8,
                    ds2.ptr() as *const f32,
                    p(&db),
                    p(&dres),
                    out.ptr(),
                    n as i32,
                    k as i32,
                    act,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let rstd = if act == 2 {
                1.0 / (block_sumsq(&x[..k], 256, true) / k as f32 + 1e-5).sqrt()
            } else {
                1.0
            };
            let (xs, raws): (Vec<f32>, Vec<f32>) = (0..k)
                .map(|c| {
                    let mut v = match act {
                        2 => rb(rb(x[c] * rstd) * if opt { rms_w[c] } else { 1.0 }),
                        1 => rb(rb(silu(x[c])) * x[k + c]),
                        3 => rb(gelu_tanh(x[c])),
                        _ => x[c],
                    };
                    if opt {
                        v *= pre[c];
                    }
                    let raw = v;
                    if opt {
                        v = if smooth[c].abs() > 1e-12 {
                            v / smooth[c]
                        } else {
                            0.0
                        };
                    }
                    (rb(v), rb(raw))
                })
                .unzip();
            let kb = k / 16;
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let mut acc: f32 = (0..kb)
                        .map(|b| {
                            let sub: f32 = (0..16)
                                .map(|e| {
                                    let byte = w[r * k / 2 + b * 8 + e / 2];
                                    let nib = if e & 1 == 1 { byte >> 4 } else { byte & 15 };
                                    E2M1[nib as usize] * xs[b * 16 + e]
                                })
                                .sum();
                            sub * e4m3_dec(sfb[r * kb + b])
                        })
                        .sum();
                    acc *= s2[r];
                    if opt {
                        acc = resid[r] + rb(acc + bias[r]);
                    }
                    rb(acc)
                })
                .collect();
            let what = format!("nvfp4 gemv n={n} k={k} off={woff} act={act}");
            assert_close(&what, &out.read_bf16(n), &want, 0.05, 1e-2);
            if opt {
                assert_close(&what, &act_out.read_bf16(k), &raws, 0.0, 1e-2);
            }
        }
    }
}

#[test]
fn quantize_f32_to_nvfp4_hi_first_matches_host() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(93);
    let (n, k) = (5usize, 200usize);
    let w = rng.vec(n * k, 3.0);
    let dw = gpu.f32s(&w);
    for ts in [0.004f32, 0.0] {
        let (q, sc) = (gpu.zeros(n * k / 2), gpu.zeros(n * (k / 16)));
        unsafe {
            kernels::dk_quantize_f32_to_nvfp4_hi_first(
                dw.ptr() as *const f32,
                ts,
                q.ptr() as *mut u8,
                sc.ptr() as *mut u8,
                n as i64,
                k as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let kb = k / 16;
        let mut wq = vec![0u8; n * k / 2];
        let mut wsc = vec![0u8; n * kb];
        for r in 0..n {
            for b in 0..kb {
                let blk = &w[r * k + b * 16..r * k + b * 16 + 16];
                let inv_ts = if ts > 0.0 { 1.0 / ts } else { 0.0 };
                let bs = ue4m3((absmax(blk) * (1.0 / 6.0)) * inv_ts);
                wsc[r * kb + b] = bs;
                let total = e4m3_dec(bs) * ts;
                let inv = if total > 0.0 { 1.0 / total } else { 0.0 };
                for (j, lo) in pack16(blk, inv).into_iter().enumerate() {
                    wq[r * k / 2 + b * 8 + j] = lo.rotate_left(4);
                }
            }
        }
        let what = format!("nvfp4 hi_first ts={ts}");
        assert_bytes(&what, &sc.read_u8(n * kb), &wsc, 0);
        assert_bytes(&what, &q.read_u8(n * k / 2), &wq, 0);
    }
}

// ---------------------------------------------------------------------------------------------
// W4A8 ConvRot
// ---------------------------------------------------------------------------------------------

const CODEBOOK: [f32; 16] = [
    -1.0, -0.7, -0.52, -0.39, -0.28, -0.18, -0.09, 0.0, 0.08, 0.17, 0.27, 0.38, 0.5, 0.66, 0.84,
    1.0,
];

fn i8_rn_sat(v: f32) -> i32 {
    if v.is_nan() {
        0
    } else {
        v.round_ties_even().clamp(-128.0, 127.0) as i32
    }
}

fn w4a8_weight(wq: &[u8], sr: &[u8], r: usize, k: usize, gs: usize, c: usize) -> i32 {
    let b = wq[r * (k / 2) + c / 2];
    let nib = if c & 1 == 1 { b >> 4 } else { b & 15 };
    i8_rn_sat(CODEBOOK[nib as usize] * e4m3_dec(sr[r * (k / gs) + c / gs]))
}

#[test]
fn w4a8_gemv_and_unpack_match_codebook_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(105);
    let dlut = gpu.f32s(&CODEBOOK);
    // (n, k, group_size): the 16-group fast path, wider groups, K % 16 != 0 with odd groups and
    // an odd K whose last column no byte pair covers.
    for &(n, k, gs) in &[
        (37usize, 96usize, 16usize),
        (19, 96, 32),
        (11, 200, 8),
        (7, 201, 67),
    ] {
        let wq = rand_u8(&mut rng, n * (k / 2));
        // Scales up to 448 so large codebook entries saturate at +-127 / -128.
        let sr: Vec<u8> = (0..n * (k / gs))
            .map(|_| (rng.next_u32() % 0x7f) as u8)
            .collect();
        let act = rand_i8(&mut rng, k);
        let sch: Vec<f32> = (0..n).map(|r| 1e-3 * (r as f32 + 1.0)).collect();
        let rs = [0.02f32];
        let bias = rng.vec_bf16(n, 1.0);
        let resid = rng.vec_bf16(n, 4.0);
        let (dwq, dsr, dact, dsch, drs, db, dres) = (
            gpu.bytes(&wq),
            gpu.bytes(&sr),
            i8s(&gpu, &act),
            gpu.f32s(&sch),
            gpu.f32s(&rs),
            gpu.u16s(&bf16s(&bias)),
            gpu.u16s(&bf16s(&resid)),
        );
        for extras in [true, false] {
            let out = gpu.zeros(n * 2);
            unsafe {
                kernels::dk_w4a8_gemv_i8act_bf16(
                    dact.ptr() as *const i8,
                    drs.ptr() as *const f32,
                    dwq.ptr() as *const u8,
                    dsr.ptr() as *const u8,
                    dsch.ptr() as *const f32,
                    dlut.ptr() as *const f32,
                    if extras { db.ptr() } else { null() },
                    if extras { dres.ptr() } else { null() },
                    out.ptr(),
                    n as i32,
                    k as i32,
                    gs as i32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want: Vec<f32> = (0..n)
                .map(|r| {
                    let acc: i32 = (0..k / 2 * 2)
                        .map(|c| w4a8_weight(&wq, &sr, r, k, gs, c) * act[c] as i32)
                        .sum();
                    let mut v = acc as f32 * rs[0] * sch[r];
                    if extras {
                        v = resid[r] + rb(v + bias[r]);
                    }
                    rb(v)
                })
                .collect();
            assert_close(
                &format!("w4a8 gemv n={n} k={k} gs={gs} extras={extras}"),
                &out.read_bf16(n),
                &want,
                0.0,
                1e-2,
            );
        }

        // Unpack rows [1, n - 1); columns past the last whole 16-chunk stay untouched.
        let (off, cnt) = (1usize, n - 2);
        let out = gpu.bytes(&vec![0x5a; cnt * k]);
        unsafe {
            kernels::dk_w4a8_unpack_i8_tile(
                dwq.ptr() as *const u8,
                dsr.ptr() as *const u8,
                dlut.ptr() as *const f32,
                out.ptr() as *mut i8,
                off as i64,
                cnt as i64,
                k as i64,
                gs as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<u8> = (0..cnt * k)
            .map(|i| {
                let c = i % k;
                if c >= k / 16 * 16 {
                    0x5a
                } else {
                    w4a8_weight(&wq, &sr, off + i / k, k, gs, c) as i8 as u8
                }
            })
            .collect();
        assert_bytes(
            &format!("w4a8 unpack k={k} gs={gs}"),
            &out.read_u8(cnt * k),
            &want,
            0,
        );
    }
}

/// Group scale after two least-squares refinements, and the codes of the last assignment.
fn host_als(gw: &[f32]) -> (f32, [usize; 16]) {
    let mut gs = absmax(gw).max(1e-8);
    let mut codes = [0usize; 16];
    for _ in 0..2 {
        let inv = 1.0 / gs;
        let (mut num, mut den) = (0f32, 0f32);
        for i in 0..16 {
            let nv = gw[i] * inv;
            let mut best = 0;
            let mut bd = (nv - CODEBOOK[0]).abs();
            for (c, &l) in CODEBOOK.iter().enumerate().skip(1) {
                if (nv - l).abs() < bd {
                    bd = (nv - l).abs();
                    best = c;
                }
            }
            codes[i] = best;
            num = gw[i].mul_add(CODEBOOK[best], num);
            den = CODEBOOK[best].mul_add(CODEBOOK[best], den);
        }
        gs = (num / den.max(1e-8)).max(1e-8);
    }
    (gs, codes)
}

#[test]
fn quantize_f32_to_w4a8_convrot256_matches_host() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(117);
    let dlut = gpu.f32s(&CODEBOOK);
    // K = 4352 gives 272 16-blocks per row, more than the 256 threads of a group.
    for &(n, k) in &[(3usize, 512usize), (2, 4352)] {
        let w = rng.vec(n * k, 0.1);
        let (dw, q, sr, sch, rot) = (
            gpu.f32s(&w),
            gpu.zeros(n * k / 2),
            gpu.zeros(n * k / 16),
            gpu.zeros(n * 4),
            gpu.zeros(n * k * 4),
        );
        unsafe {
            kernels::dk_quantize_f32_to_w4a8_convrot256(
                dw.ptr() as *const f32,
                dlut.ptr() as *const f32,
                q.ptr() as *mut u8,
                sr.ptr() as *mut u8,
                sch.ptr() as *mut f32,
                rot.ptr() as *mut f32,
                n as i64,
                k as i64,
                gpu.stream(),
            );
        }
        gpu.sync();
        let kb = k / 16;
        let mut wrot = w.clone();
        for blk in wrot.chunks_mut(256) {
            for s in [1, 4, 16, 64] {
                stage(blk, s, h4_dot);
            }
            blk.iter_mut().for_each(|e| *e *= 0.0625);
        }
        let mut wq = vec![0u8; n * k / 2];
        let mut wsr = vec![0u8; n * kb];
        let mut wsch = vec![0f32; n];
        for r in 0..n {
            let rr = &wrot[r * k..(r + 1) * k];
            let mut rmax = 0f32;
            for b in 0..kb {
                let (gs, codes) = host_als(&rr[b * 16..b * 16 + 16]);
                for c in codes {
                    rmax = rmax.max((CODEBOOK[c] * gs).abs());
                }
            }
            let s_chan = (rmax / 127.0).max(1e-8);
            wsch[r] = s_chan;
            let inv = 1.0 / s_chan;
            for b in 0..kb {
                let gw = &rr[b * 16..b * 16 + 16];
                let (gs, _) = host_als(gw);
                let s = ue4m3(gs * inv);
                let mut best_error = f32::INFINITY;
                for scale in [s, s.saturating_sub(1), s + 1] {
                    if scale > 0x7e || (scale != s && CODEBOOK[0] * e4m3_dec(scale) <= -127.5) {
                        continue;
                    }
                    let grid = CODEBOOK.map(|l| i8_rn_sat(l * e4m3_dec(scale)) as f32);
                    let mut packed = [0u8; 8];
                    let mut error = 0.0;
                    for (i, &value) in gw.iter().enumerate() {
                        let distance = |c: usize| (value * inv - grid[c]).abs();
                        let code = (0..16).min_by(|&a, &b| distance(a).total_cmp(&distance(b))).unwrap();
                        packed[i / 2] |= (code as u8) << (4 * (i % 2));
                        error = distance(code).mul_add(distance(code), error);
                    }
                    if error < best_error {
                        best_error = error;
                        wsr[r * kb + b] = scale;
                        let start = r * k / 2 + b * 8;
                        wq[start..start + 8].copy_from_slice(&packed);
                    }
                }
            }
        }
        let what = format!("w4a8 quantize n={n} k={k}");
        assert_close(&what, &rot.read_f32(n * k), &wrot, 0.0, 0.0);
        assert_close(&what, &sch.read_f32(n), &wsch, 0.0, 0.0);
        assert_bytes(&what, &sr.read_u8(n * kb), &wsr, 0);
        assert_bytes(&what, &q.read_u8(n * k / 2), &wq, 0);
    }
}
