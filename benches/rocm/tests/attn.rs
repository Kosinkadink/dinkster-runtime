//! Dense attention and LLM decode helper parity against host references.

use dinkster_rocm_parity::*;
use std::ptr::{null, null_mut};

/// Rounds a value to the tested 16-bit storage type.
type RoundFn = fn(f32) -> f32;
/// Packs a slice into the tested 16-bit encoding.
type ConvFn = fn(&[f32]) -> Vec<u16>;

/// A [B, S, H, D] view into a flat host buffer: element (b, s, h, d) sits at
/// `base + b * stride_b + s * stride_s + h * stride_h + d`.
#[derive(Clone, Copy)]
struct View {
    base: usize,
    stride_b: usize,
    stride_s: usize,
    stride_h: usize,
}

impl View {
    fn at(&self, b: usize, s: usize, h: usize, d: usize) -> usize {
        self.base + b * self.stride_b + s * self.stride_s + h * self.stride_h + d
    }
}

struct FlashCase {
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    causal: bool,
    /// Q, K and V interleaved in one buffer of [S, (Hq + 2 Hkv) D + pad] rows (needs Sq == Skv).
    packed: bool,
    /// K and V shared by every batch entry (batch stride 0).
    bcast_kv: bool,
}

/// Flash attention as the CUDA kernels define it: scores in FP32 scaled by log2(e) / sqrt(D),
/// causal keys j <= i + Skv - Sq, P rounded to the storage type before P V, fully masked rows 0.
#[allow(clippy::too_many_arguments)]
fn flash_ref(
    q: &[f32],
    qv: View,
    k: &[f32],
    kv: View,
    v: &[f32],
    vv: View,
    c: &FlashCase,
    round: fn(f32) -> f32,
) -> Vec<f32> {
    let (d, hq, hkv) = (c.d, c.hq, c.hkv);
    let scale_log2 = (1.0 / (d as f32).sqrt()) * std::f32::consts::LOG2_E;
    let shift = c.skv as i64 - c.sq as i64;
    let mut out = vec![0.0f32; c.b * c.sq * hq * d];
    for b in 0..c.b {
        for h in 0..hq {
            let hk = h / (hq / hkv);
            for i in 0..c.sq {
                let visible = |j: usize| !c.causal || (j as i64) <= i as i64 + shift;
                let s: Vec<f32> = (0..c.skv)
                    .map(|j| {
                        let dot: f32 = (0..d)
                            .map(|e| q[qv.at(b, i, h, e)] * k[kv.at(b, j, hk, e)])
                            .sum();
                        dot * scale_log2
                    })
                    .collect();
                let m = (0..c.skv)
                    .filter(|&j| visible(j))
                    .map(|j| s[j])
                    .fold(f32::NEG_INFINITY, f32::max);
                if m == f32::NEG_INFINITY {
                    continue;
                }
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; d];
                for j in (0..c.skv).filter(|&j| visible(j)) {
                    let p = (s[j] - m).exp2();
                    l += p;
                    let pr = round(p);
                    for (e, a) in acc.iter_mut().enumerate() {
                        *a += pr * v[vv.at(b, j, hk, e)];
                    }
                }
                let o = ((b * c.sq + i) * hq + h) * d;
                for e in 0..d {
                    out[o + e] = round(acc[e] / l);
                }
            }
        }
    }
    out
}

#[test]
fn flash_attn_bf16_and_f16_cover_head_dims_masks_strides_and_gqa() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(21);
    let cases = [
        // Multi-tile keys, query tile tail, padded strides, GQA.
        FlashCase {
            b: 2,
            sq: 45,
            skv: 77,
            hq: 4,
            hkv: 2,
            d: 64,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
        // LLM prefill layout: packed QKV, causal with Sq == Skv.
        FlashCase {
            b: 1,
            sq: 70,
            skv: 70,
            hq: 6,
            hkv: 2,
            d: 128,
            causal: true,
            packed: true,
            bcast_kv: false,
        },
        // Causal with more keys than queries (cached prefix) and fewer keys than queries.
        FlashCase {
            b: 2,
            sq: 19,
            skv: 50,
            hq: 3,
            hkv: 3,
            d: 80,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 40,
            skv: 13,
            hq: 2,
            hkv: 1,
            d: 40,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
        // Broadcast K/V (batch stride 0) with a head dim that is not a multiple of 8.
        FlashCase {
            b: 3,
            sq: 33,
            skv: 9,
            hq: 2,
            hkv: 2,
            d: 20,
            causal: false,
            packed: false,
            bcast_kv: true,
        },
        FlashCase {
            b: 1,
            sq: 37,
            skv: 300,
            hq: 2,
            hkv: 1,
            d: 72,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 50,
            skv: 50,
            hq: 2,
            hkv: 2,
            d: 160,
            causal: true,
            packed: true,
            bcast_kv: false,
        },
        FlashCase {
            b: 2,
            sq: 17,
            skv: 41,
            hq: 1,
            hkv: 1,
            d: 192,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 35,
            skv: 35,
            hq: 2,
            hkv: 1,
            d: 256,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 9,
            skv: 66,
            hq: 3,
            hkv: 1,
            d: 96,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
        // Several query blocks and key tiles at the smallest head dim.
        FlashCase {
            b: 1,
            sq: 300,
            skv: 283,
            hq: 4,
            hkv: 1,
            d: 32,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
    ];
    // Odd offsets take the element-wise tile loads; 8-element aligned bases and pads take the
    // 16-byte loads whenever head_dim is a multiple of 8 too.
    for (aligned, c) in [false, true]
        .into_iter()
        .flat_map(|a| cases.iter().map(move |c| (a, c)))
    {
        let (d, hq, hkv) = (c.d, c.hq, c.hkv);
        let a8 = |x: usize| if aligned { x.div_ceil(8) * 8 } else { x };
        // Interior start offsets and row pads so swapped strides or dropped offsets fail.
        let (qv, kv, vv, len_q, len_k, len_v) = if c.packed {
            assert_eq!(c.sq, c.skv);
            let row = (hq + 2 * hkv) * d + 8;
            let base = a8(5);
            let mk = |base| View {
                base,
                stride_b: c.sq * row,
                stride_s: row,
                stride_h: d,
            };
            let len = base + c.b * c.sq * row;
            (
                mk(base),
                mk(base + hq * d),
                mk(base + (hq + hkv) * d),
                len,
                len,
                len,
            )
        } else {
            let qs = hq * d + 8;
            let ks = a8(hkv * d + 4);
            let vs = a8(hkv * d + 12);
            let kb = if c.bcast_kv { 0 } else { c.skv * ks + 8 };
            let vb = if c.bcast_kv { 0 } else { a8(c.skv * vs + 3) };
            let (q0, k0, v0) = (a8(3), a8(7), a8(1));
            let qv = View {
                base: q0,
                stride_b: c.sq * qs + 16,
                stride_s: qs,
                stride_h: d,
            };
            let kv = View {
                base: k0,
                stride_b: kb,
                stride_s: ks,
                stride_h: d,
            };
            let vv = View {
                base: v0,
                stride_b: vb,
                stride_s: vs,
                stride_h: d,
            };
            let nb = if c.bcast_kv { 1 } else { c.b };
            (
                qv,
                kv,
                vv,
                q0 + c.b * (c.sq * qs + 16),
                k0 + nb * (kb.max(c.skv * ks)),
                v0 + nb * vb.max(c.skv * vs),
            )
        };
        for bf16 in [true, false] {
            let (round, conv): (RoundFn, ConvFn) = if bf16 { (rb, bf16s) } else { (rh, f16s) };
            let gen = |rng: &mut Rng, n: usize, s: f32| -> Vec<f32> {
                if bf16 {
                    rng.vec_bf16(n, s)
                } else {
                    rng.vec_f16(n, s)
                }
            };
            let (dq, dk, dv, q, k, v);
            if c.packed {
                q = gen(&mut rng, len_q, 2.0);
                k = q.clone();
                v = q.clone();
                dq = gpu.u16s(&conv(&q));
                dk = gpu.u16s(&conv(&k));
                dv = gpu.u16s(&conv(&v));
            } else {
                q = gen(&mut rng, len_q, 2.0);
                k = gen(&mut rng, len_k, 2.0);
                v = gen(&mut rng, len_v, 1.0);
                dq = gpu.u16s(&conv(&q));
                dk = gpu.u16s(&conv(&k));
                dv = gpu.u16s(&conv(&v));
            }
            let n_out = c.b * c.sq * hq * d;
            let out = gpu.zeros(n_out * 2);
            let f = if bf16 {
                kernels::dk_flash_attn_bf16
            } else {
                kernels::dk_flash_attn_f16
            };
            let rc = unsafe {
                f(
                    dq.at(qv.base * 2),
                    qv.stride_b as i64,
                    qv.stride_s as i64,
                    dk.at(kv.base * 2),
                    kv.stride_b as i64,
                    kv.stride_s as i64,
                    dv.at(vv.base * 2),
                    vv.stride_b as i64,
                    vv.stride_s as i64,
                    out.ptr(),
                    c.b as i32,
                    c.sq as i32,
                    c.skv as i32,
                    hq as i32,
                    hkv as i32,
                    d as i32,
                    c.causal as i32,
                    gpu.stream(),
                )
            };
            assert_eq!(rc, 0);
            gpu.sync();
            let want = flash_ref(&q, qv, &k, kv, &v, vv, c, round);
            let got = if bf16 {
                out.read_bf16(n_out)
            } else {
                out.read_f16(n_out)
            };
            let (atol, rtol) = if bf16 { (3e-3, 1e-2) } else { (5e-4, 2e-3) };
            let what = format!(
                "flash aligned={aligned} bf16={bf16} b={} sq={} skv={} hq={hq} hkv={hkv} d={d} causal={} packed={} bcast={}",
                c.b, c.sq, c.skv, c.causal, c.packed, c.bcast_kv
            );
            assert_close(&what, &got, &want, atol, rtol);
            assert!(
                cosine(&got, &want) > 0.99999,
                "{what}: cosine {}",
                cosine(&got, &want)
            );
            // Rows before the first visible key are zero, not left unwritten.
            if c.causal && c.sq > c.skv {
                assert!(
                    got[..(c.sq - c.skv) * hq * d].iter().all(|&x| x == 0.0),
                    "{what}"
                );
            }

            // The same views through dk_fa2_fwd, whose aligned cases with head_dim a multiple of 8
            // run on the matrix cores on RDNA4. The output starts as NaN so unwritten rows fail.
            let out = gpu.u16s(&vec![0x7fc0u16; n_out]);
            let ok = unsafe {
                kernels::dk_fa2_fwd(
                    dq.at(qv.base * 2),
                    qv.stride_b as i64,
                    qv.stride_s as i64,
                    qv.stride_h as i64,
                    dk.at(kv.base * 2),
                    kv.stride_b as i64,
                    kv.stride_s as i64,
                    kv.stride_h as i64,
                    dv.at(vv.base * 2),
                    vv.stride_b as i64,
                    vv.stride_s as i64,
                    vv.stride_h as i64,
                    out.ptr(),
                    (c.sq * hq * d) as i64,
                    (hq * d) as i64,
                    d as i64,
                    c.b as i32,
                    c.sq as i32,
                    c.skv as i32,
                    hq as i32,
                    hkv as i32,
                    d as i32,
                    bf16 as i32,
                    c.causal as i32,
                    gpu.stream(),
                )
            };
            assert!(ok, "fa2_fwd {what}");
            gpu.sync();
            let got = if bf16 {
                out.read_bf16(n_out)
            } else {
                out.read_f16(n_out)
            };
            let what = format!("fa2_fwd {what}");
            assert_close(&what, &got, &want, atol, rtol);
            assert!(
                cosine(&got, &want) > 0.99999,
                "{what}: cosine {}",
                cosine(&got, &want)
            );
        }
    }

    // Shapes no kernel covers report -1 instead of writing garbage.
    let buf = gpu.zeros(1 << 16);
    for (hq, hkv, d) in [(4, 3, 64), (2, 2, 264), (2, 2, 0)] {
        for f in [kernels::dk_flash_attn_bf16, kernels::dk_flash_attn_f16] {
            let rc = unsafe {
                f(
                    buf.ptr(),
                    0,
                    0,
                    buf.ptr(),
                    0,
                    0,
                    buf.ptr(),
                    0,
                    0,
                    buf.ptr(),
                    1,
                    4,
                    4,
                    hq,
                    hkv,
                    d,
                    0,
                    gpu.stream(),
                )
            };
            assert_eq!(rc, -1, "hq={hq} hkv={hkv} d={d}");
        }
    }
}

#[test]
fn fa2_fwd_bf16_values_beyond_fp16_range() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(29);
    // Keys 70..90 carry V up to about 3e5, beyond FP16's 65504, so one 64-key tile needs scaling
    // while its neighbors do not; the other keys keep ordinary magnitudes.
    let c = FlashCase {
        b: 1,
        sq: 70,
        skv: 150,
        hq: 2,
        hkv: 1,
        d: 64,
        causal: false,
        packed: false,
        bcast_kv: false,
    };
    let (hq, hkv, d) = (c.hq, c.hkv, c.d);
    let qv = View {
        base: 0,
        stride_b: c.sq * hq * d,
        stride_s: hq * d,
        stride_h: d,
    };
    let kv = View {
        base: 0,
        stride_b: c.skv * hkv * d,
        stride_s: hkv * d,
        stride_h: d,
    };
    let q = rng.vec_bf16(c.sq * hq * d, 2.0);
    let k = rng.vec_bf16(c.skv * hkv * d, 2.0);
    let mut v = rng.vec_bf16(c.skv * hkv * d, 1.0);
    for x in &mut v[70 * hkv * d..90 * hkv * d] {
        *x = rb(*x * 3.0e5);
    }
    assert!(v.iter().any(|x| x.abs() > 65504.0));
    let (dq, dk, dv) = (
        gpu.u16s(&bf16s(&q)),
        gpu.u16s(&bf16s(&k)),
        gpu.u16s(&bf16s(&v)),
    );
    let n_out = c.sq * hq * d;
    let out = gpu.zeros(n_out * 2);
    let ok = unsafe {
        kernels::dk_fa2_fwd(
            dq.ptr(),
            qv.stride_b as i64,
            qv.stride_s as i64,
            qv.stride_h as i64,
            dk.ptr(),
            kv.stride_b as i64,
            kv.stride_s as i64,
            kv.stride_h as i64,
            dv.ptr(),
            kv.stride_b as i64,
            kv.stride_s as i64,
            kv.stride_h as i64,
            out.ptr(),
            qv.stride_b as i64,
            qv.stride_s as i64,
            qv.stride_h as i64,
            1,
            c.sq as i32,
            c.skv as i32,
            hq as i32,
            hkv as i32,
            d as i32,
            1,
            0,
            gpu.stream(),
        )
    };
    assert!(ok);
    gpu.sync();
    let want = flash_ref(&q, qv, &k, kv, &v, kv, &c, rb);
    let got = out.read_bf16(n_out);
    assert!(got.iter().all(|x| x.is_finite()));
    let peak = want.iter().fold(0.0f32, |a, x| a.max(x.abs()));
    assert_close("fa2_fwd wide V", &got, &want, 1e-3 * peak, 1e-2);
    assert!(
        cosine(&got, &want) > 0.99999,
        "cosine {}",
        cosine(&got, &want)
    );
}

/// Reads the [B, Sq, Hq, D] output through view `o` and checks it against the host reference
/// (`assert_close`, max_abs_diff and cosine); every element outside the view must keep `fill`.
#[allow(clippy::too_many_arguments)]
fn check_strided_out(
    what: &str,
    dev: &[u16],
    o: View,
    c: &FlashCase,
    want: &[f32],
    bf16: bool,
    fill: u16,
) {
    let to_f = if bf16 { bf16_to_f32 } else { f16_to_f32 };
    let mut got = vec![0.0f32; want.len()];
    let mut written = vec![false; dev.len()];
    for b in 0..c.b {
        for i in 0..c.sq {
            for h in 0..c.hq {
                for e in 0..c.d {
                    let at = o.at(b, i, h, e);
                    written[at] = true;
                    got[((b * c.sq + i) * c.hq + h) * c.d + e] = to_f(dev[at]);
                }
            }
        }
    }
    let (atol, rtol) = if bf16 { (3e-3, 1e-2) } else { (5e-4, 2e-3) };
    assert_close(what, &got, want, atol, rtol);
    assert!(max_abs_diff(&got, want) <= atol + rtol, "{what}");
    assert!(
        cosine(&got, want) > 0.99999,
        "{what}: cosine {}",
        cosine(&got, want)
    );
    let stray = (0..dev.len()).find(|&i| !written[i] && dev[i] != fill);
    assert!(
        stray.is_none(),
        "{what}: wrote outside the output view at {stray:?}"
    );
}

#[test]
fn fa2_fwd_strided_qkvo_and_checked_dispatch_with_sink_hint() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(27);
    let fill = 0x7bcdu16;
    // Head-major Q and V ([B, H, S, D] with padding), sequence-major K, and O written into rows
    // wider than Hq * D (head stride D) or head-major (head stride Sq * D + pad).
    let cases = [
        FlashCase {
            b: 2,
            sq: 37,
            skv: 53,
            hq: 6,
            hkv: 3,
            d: 64,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 66,
            skv: 66,
            hq: 4,
            hkv: 1,
            d: 128,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 2,
            sq: 21,
            skv: 34,
            hq: 2,
            hkv: 2,
            d: 256,
            causal: true,
            packed: false,
            bcast_kv: false,
        },
        FlashCase {
            b: 1,
            sq: 29,
            skv: 45,
            hq: 3,
            hkv: 1,
            d: 72,
            causal: false,
            packed: false,
            bcast_kv: false,
        },
    ];
    for (ci, c) in cases.iter().enumerate() {
        let (d, hq, hkv) = (c.d, c.hq, c.hkv);
        let qv = View {
            base: 2,
            stride_b: hq * (c.sq * d + 6),
            stride_s: d,
            stride_h: c.sq * d + 6,
        };
        let kv = View {
            base: 0,
            stride_b: c.skv * (hkv * d + 10),
            stride_s: hkv * d + 10,
            stride_h: d,
        };
        let vv = View {
            base: 5,
            stride_b: hkv * (c.skv * d + 2),
            stride_s: d,
            stride_h: c.skv * d + 2,
        };
        let ov = if ci % 2 == 0 {
            let row = hq * d + 40;
            View {
                base: 9,
                stride_b: c.sq * row,
                stride_s: row,
                stride_h: d,
            }
        } else {
            View {
                base: 4,
                stride_b: hq * (c.sq * d + 3),
                stride_s: d,
                stride_h: c.sq * d + 3,
            }
        };
        let (len_q, len_k, len_v, len_o) = (
            qv.base + c.b * qv.stride_b,
            kv.base + c.b * kv.stride_b,
            vv.base + c.b * vv.stride_b,
            ov.base + c.b * ov.stride_b,
        );
        for bf16 in [true, false] {
            let (round, conv): (RoundFn, ConvFn) = if bf16 { (rb, bf16s) } else { (rh, f16s) };
            let (q, k, v) = if bf16 {
                (
                    rng.vec_bf16(len_q, 2.0),
                    rng.vec_bf16(len_k, 2.0),
                    rng.vec_bf16(len_v, 1.0),
                )
            } else {
                (
                    rng.vec_f16(len_q, 2.0),
                    rng.vec_f16(len_k, 2.0),
                    rng.vec_f16(len_v, 1.0),
                )
            };
            let (dq, dk, dv) = (
                gpu.u16s(&conv(&q)),
                gpu.u16s(&conv(&k)),
                gpu.u16s(&conv(&v)),
            );
            let out = gpu.u16s(&vec![fill; len_o]);
            let ok = unsafe {
                kernels::dk_fa2_fwd(
                    dq.at(qv.base * 2),
                    qv.stride_b as i64,
                    qv.stride_s as i64,
                    qv.stride_h as i64,
                    dk.at(kv.base * 2),
                    kv.stride_b as i64,
                    kv.stride_s as i64,
                    kv.stride_h as i64,
                    dv.at(vv.base * 2),
                    vv.stride_b as i64,
                    vv.stride_s as i64,
                    vv.stride_h as i64,
                    out.at(ov.base * 2),
                    ov.stride_b as i64,
                    ov.stride_s as i64,
                    ov.stride_h as i64,
                    c.b as i32,
                    c.sq as i32,
                    c.skv as i32,
                    hq as i32,
                    hkv as i32,
                    d as i32,
                    bf16 as i32,
                    c.causal as i32,
                    gpu.stream(),
                )
            };
            assert!(ok);
            gpu.sync();
            let want = flash_ref(&q, qv, &k, kv, &v, vv, c, round);
            let what = format!(
                "fa2_fwd bf16={bf16} b={} sq={} skv={} hq={hq} hkv={hkv} d={d} causal={} o_stride_h={}",
                c.b, c.sq, c.skv, c.causal, ov.stride_h
            );
            check_strided_out(&what, &out.read_u16(len_o), ov, c, &want, bf16, fill);
        }
    }

    // Shapes outside every kernel report false so callers fall through.
    let buf = gpu.zeros(1 << 16);
    for (hq, hkv, d) in [(4, 3, 64), (2, 2, 264)] {
        let ok = unsafe {
            kernels::dk_fa2_fwd(
                buf.ptr(),
                0,
                0,
                0,
                buf.ptr(),
                0,
                0,
                0,
                buf.ptr(),
                0,
                0,
                0,
                buf.ptr(),
                0,
                0,
                0,
                1,
                4,
                4,
                hq,
                hkv,
                d,
                1,
                0,
                gpu.stream(),
            )
        };
        assert!(!ok, "hq={hq} hkv={hkv} d={d}");
    }

    // The checked dispatch as Flux's single-stream blocks call it: Q / K / V interleaved in one
    // projection row, O written into the left part of a wider concat row, with the text prefix
    // advertised as an attention sink. Exact attention attends every key, so the hint must leave
    // the result bit-identical to the same call without it.
    let (b, s, heads, d, s_txt) = (2usize, 75usize, 3usize, 128usize, 24u32);
    let row = 3 * heads * d + 64;
    let cat_row = heads * d + 96;
    let c = FlashCase {
        b,
        sq: s,
        skv: s,
        hq: heads,
        hkv: heads,
        d,
        causal: false,
        packed: true,
        bcast_kv: false,
    };
    let mk = |base| View {
        base,
        stride_b: s * row,
        stride_s: row,
        stride_h: d,
    };
    let (qv, kv, vv) = (mk(0), mk(heads * d), mk(2 * heads * d));
    let ov = View {
        base: 0,
        stride_b: s * cat_row,
        stride_s: cat_row,
        stride_h: d,
    };
    for bf16 in [true, false] {
        let (round, conv): (RoundFn, ConvFn) = if bf16 { (rb, bf16s) } else { (rh, f16s) };
        let x = if bf16 {
            rng.vec_bf16(b * s * row, 2.0)
        } else {
            rng.vec_f16(b * s * row, 2.0)
        };
        let dx = gpu.u16s(&conv(&x));
        let want = flash_ref(&x, qv, &x, kv, &x, vv, &c, round);
        let mut results = Vec::new();
        for hint in [Some(s_txt), None] {
            let out = gpu.u16s(&vec![fill; b * s * cat_row]);
            let _guard = hint.map(kernels::AttentionSinkHintGuard::new);
            let f = if bf16 {
                kernels::flash_attn_bf16_strided_out_checked
            } else {
                kernels::flash_attn_f16_strided_out_checked
            };
            unsafe {
                f(
                    dx.ptr(),
                    s * row,
                    row,
                    dx.at(heads * d * 2),
                    s * row,
                    row,
                    dx.at(2 * heads * d * 2),
                    s * row,
                    row,
                    out.ptr(),
                    s * cat_row,
                    cat_row,
                    b,
                    s,
                    s,
                    heads,
                    heads,
                    d,
                    false,
                    gpu.stream(),
                )
            }
            .expect("checked strided-out flash attention");
            gpu.sync();
            let dev = out.read_u16(b * s * cat_row);
            check_strided_out(
                &format!("checked bf16={bf16} hint={hint:?}"),
                &dev,
                ov,
                &c,
                &want,
                bf16,
                fill,
            );
            results.push(dev);
        }
        assert_eq!(
            results[0], results[1],
            "sink hint changed exact attention (bf16={bf16})"
        );
    }
}

/// Exact softmax attention of one query row over keys `0..limit`, in f64.
fn softmax_row(scores: &[f64], vals: &dyn Fn(usize, usize) -> f64, d: usize) -> Vec<f64> {
    let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
    let l: f64 = w.iter().sum();
    (0..d)
        .map(|e| {
            w.iter()
                .enumerate()
                .map(|(j, wj)| wj * vals(j, e))
                .sum::<f64>()
                / l
        })
        .collect()
}

#[test]
fn sdpa_f32_and_strided_sdpa_f32_match_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(33);

    // Contiguous [B * H, S, Dh]; Dh = 256 fills all 8 values per lane.
    for &(b, h, s, dh) in &[(2usize, 3usize, 41usize, 256usize), (1, 2, 70, 37)] {
        for causal in [false, true] {
            let n = b * h * s * dh;
            let (q, k, v) = (rng.vec(n, 1.5), rng.vec(n, 1.5), rng.vec(n, 1.0));
            let (dq, dk, dv) = (gpu.f32s(&q), gpu.f32s(&k), gpu.f32s(&v));
            let out = gpu.zeros(n * 4);
            unsafe {
                kernels::dk_sdpa_f32(
                    dq.ptr() as *const f32,
                    dk.ptr() as *const f32,
                    dv.ptr() as *const f32,
                    out.ptr() as *mut f32,
                    b as i32,
                    h as i32,
                    s as i32,
                    dh as i32,
                    causal as i32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let scale = 1.0 / (dh as f64).sqrt();
            let mut want = vec![0.0f32; n];
            for bh in 0..b * h {
                for i in 0..s {
                    let limit = if causal { i + 1 } else { s };
                    let base = bh * s * dh;
                    let sc: Vec<f64> = (0..limit)
                        .map(|j| {
                            (0..dh)
                                .map(|e| q[base + i * dh + e] as f64 * k[base + j * dh + e] as f64)
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let o = softmax_row(&sc, &|j, e| v[base + j * dh + e] as f64, dh);
                    for e in 0..dh {
                        want[base + i * dh + e] = o[e] as f32;
                    }
                }
            }
            let got = out.read_f32(n);
            assert_close(
                &format!("sdpa_f32 dh={dh} causal={causal}"),
                &got,
                &want,
                2e-6,
                1e-5,
            );
        }
    }

    // Packed [B, S, 3 * H * D] rows with interior K / V pointers, output [B, S, H * D].
    for &(b, s, heads, hd) in &[(2usize, 33usize, 3usize, 72usize), (1, 45, 2, 128)] {
        for causal in [false, true] {
            let row = 3 * heads * hd + 5;
            let x = rng.vec(b * s * row, 1.5);
            let dx = gpu.f32s(&x);
            let n_out = b * s * heads * hd;
            let out = gpu.zeros(n_out * 4);
            let sm_scale = 0.7 / (hd as f32).sqrt();
            unsafe {
                kernels::dk_strided_sdpa_f32(
                    dx.ptr() as *const f32,
                    row as i64,
                    dx.at(heads * hd * 4) as *const f32,
                    row as i64,
                    dx.at(2 * heads * hd * 4) as *const f32,
                    row as i64,
                    out.ptr() as *mut f32,
                    b as i32,
                    s as i32,
                    heads as i32,
                    hd as i32,
                    sm_scale,
                    causal as i32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0.0f32; n_out];
            for bi in 0..b {
                for h in 0..heads {
                    for i in 0..s {
                        let at = |t: usize, part: usize, e: usize| {
                            x[(bi * s + t) * row + part * heads * hd + h * hd + e] as f64
                        };
                        let limit = if causal { i + 1 } else { s };
                        let sc: Vec<f64> = (0..limit)
                            .map(|j| {
                                (0..hd)
                                    .map(|e| (at(i, 0, e) as f32 * sm_scale) as f64 * at(j, 1, e))
                                    .sum()
                            })
                            .collect();
                        let o = softmax_row(&sc, &|j, e| at(j, 2, e), hd);
                        for e in 0..hd {
                            want[((bi * s + i) * heads + h) * hd + e] = o[e] as f32;
                        }
                    }
                }
            }
            let got = out.read_f32(n_out);
            assert_close(
                &format!("strided_sdpa hd={hd} causal={causal}"),
                &got,
                &want,
                2e-6,
                1e-5,
            );
        }
    }
}

#[test]
fn masked_biased_sdpa_bf16_and_t5_bias_match_reference() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(45);

    // T5 bidirectional buckets; S above max_distance exercises the clamp to the last bucket.
    let t5_bucket = |rel: i32, num_buckets: i32, max_distance: i32| -> i32 {
        let half = num_buckets / 2;
        let mut bucket = if rel > 0 { half } else { 0 };
        let a = rel.abs();
        let max_exact = half / 2;
        if a < max_exact {
            bucket += a;
        } else {
            let ratio = a as f32 / max_exact as f32;
            let denom = (max_distance as f32 / max_exact as f32).ln();
            let val =
                (max_exact + (ratio.ln() / denom * (half - max_exact) as f32) as i32).min(half - 1);
            bucket += val;
        }
        bucket
    };
    for &(s, heads, nb, maxd) in &[
        (150usize, 3usize, 32i32, 128i32),
        (70, 2, 32, 64),
        (23, 4, 16, 32),
    ] {
        let table = rng.vec(nb as usize * heads, 3.0);
        let dt = gpu.f32s(&table);
        let out = gpu.zeros(heads * s * s * 4);
        unsafe {
            kernels::dk_t5_rel_pos_bias_f32(
                dt.ptr() as *const f32,
                out.ptr() as *mut f32,
                s as i32,
                heads as i32,
                nb,
                maxd,
                gpu.stream(),
            );
        }
        gpu.sync();
        let got = out.read_f32(heads * s * s);
        for h in 0..heads {
            for qi in 0..s {
                for ki in 0..s {
                    let bucket = t5_bucket(ki as i32 - qi as i32, nb, maxd) as usize;
                    let i = (h * s + qi) * s + ki;
                    assert_eq!(
                        got[i],
                        table[bucket * heads + h],
                        "t5 s={s} h={h} q={qi} k={ki}"
                    );
                }
            }
        }
    }

    // (head_dim, bias_heads (0 = none), valid_lens, causal)
    let (b, s, heads) = (2usize, 37usize, 3usize);
    let cases: [(usize, usize, Option<[i32; 2]>, bool); 4] = [
        (40, 3, Some([20, 37]), false),
        (40, 1, None, true),
        (128, 0, Some([0, 11]), false),
        (97, 3, Some([25, 50]), true),
    ];
    for &(hd, bias_heads, valid, causal) in &cases {
        let row = 3 * heads * hd + 2;
        let x = rng.vec_bf16(b * s * row, 1.5);
        let dx = gpu.u16s(&bf16s(&x));
        let bias = rng.vec(bias_heads.max(1) * s * s, 2.0);
        let dbias = gpu.f32s(&bias);
        let dvalid = gpu.i32s(&valid.unwrap_or([0, 0]));
        let n_out = b * s * heads * hd;
        let out = gpu.zeros(n_out * 2);
        let sm_scale = 1.0 / (hd as f32).sqrt();
        unsafe {
            kernels::dk_masked_biased_sdpa_bf16(
                dx.ptr(),
                row as i64,
                dx.at(heads * hd * 2),
                row as i64,
                dx.at(2 * heads * hd * 2),
                row as i64,
                if bias_heads > 0 {
                    dbias.ptr() as *const f32
                } else {
                    null()
                },
                bias_heads as i32,
                if valid.is_some() {
                    dvalid.ptr() as *const i32
                } else {
                    null()
                },
                out.ptr(),
                b as i32,
                s as i32,
                heads as i32,
                hd as i32,
                sm_scale,
                causal as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let mut want = vec![0.0f32; n_out];
        for bi in 0..b {
            let mut limit = s as i32;
            if let Some(vl) = valid {
                limit = limit.min(vl[bi]);
            }
            for h in 0..heads {
                for i in 0..s {
                    let at = |t: usize, part: usize, e: usize| {
                        x[(bi * s + t) * row + part * heads * hd + h * hd + e]
                    };
                    let mut lim = limit;
                    if causal && (i as i32 + 1) < lim {
                        lim = i as i32 + 1;
                    }
                    let lim = lim.max(1) as usize;
                    let sc: Vec<f64> = (0..lim)
                        .map(|j| {
                            let dot: f64 = (0..hd)
                                .map(|e| (at(i, 0, e) * sm_scale) as f64 * at(j, 1, e) as f64)
                                .sum();
                            let bh = if bias_heads == 1 { 0 } else { h };
                            dot + if bias_heads > 0 {
                                bias[(bh * s + i) * s + j] as f64
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    let o = softmax_row(&sc, &|j, e| at(j, 2, e) as f64, hd);
                    for e in 0..hd {
                        want[((bi * s + i) * heads + h) * hd + e] = rb(o[e] as f32);
                    }
                }
            }
        }
        let got = out.read_bf16(n_out);
        assert_close(
            &format!(
                "masked_biased hd={hd} bias_heads={bias_heads} valid={valid:?} causal={causal}"
            ),
            &got,
            &want,
            2e-3,
            8e-3,
        );
    }
}

#[test]
fn llm_embed_gather_bf16_int8_convrot_and_fp8() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(57);
    let (vocab, dim) = (50usize, 600usize);
    // Out-of-range ids clamp to the first / last row.
    let ids = [3i32, 49, -5, 77, 0, 17, 17];
    let nt = ids.len();
    let clamp = |t: i32| t.clamp(0, vocab as i32 - 1) as usize;
    let dids = gpu.i32s(&ids);
    let out = gpu.zeros(nt * dim * 2);

    let w = rng.vec_bf16(vocab * dim, 3.0);
    let dw = gpu.u16s(&bf16s(&w));
    unsafe {
        kernels::dk_llm_embed_gather_bf16(
            dw.ptr(),
            null(),
            0,
            0,
            0,
            dids.ptr() as *const i32,
            out.ptr(),
            nt as i32,
            vocab as i32,
            dim as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    let want: Vec<f32> = ids
        .iter()
        .flat_map(|&t| w[clamp(t) * dim..(clamp(t) + 1) * dim].to_vec())
        .collect();
    assert_eq!(out.read_bf16(nt * dim), want, "bf16 embedding gather");

    let wi8: Vec<i8> = (0..vocab * dim)
        .map(|_| (rng.next_u32() % 255) as i8)
        .collect();
    let dwi8 = gpu.bytes(&wi8.iter().map(|&x| x as u8).collect::<Vec<u8>>());
    let scales: Vec<f32> = (0..vocab).map(|r| 0.003 * (r as f32 + 1.0)).collect();
    let dscales = gpu.f32s(&scales);
    for scalar in [0, 1] {
        for group in [0, 256] {
            unsafe {
                kernels::dk_llm_embed_gather_bf16(
                    dwi8.ptr(),
                    dscales.ptr() as *const f32,
                    scalar,
                    1,
                    group,
                    dids.ptr() as *const i32,
                    out.ptr(),
                    nt as i32,
                    vocab as i32,
                    dim as i32,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let mut want = vec![0.0f32; nt * dim];
            for (t, &id) in ids.iter().enumerate() {
                let r = clamp(id);
                let ws = if scalar != 0 { scales[0] } else { scales[r] };
                for g in 0..dim.div_ceil(256) {
                    let mut blk: Vec<f32> = (0..256)
                        .map(|i| {
                            let c = g * 256 + i;
                            if c < dim {
                                wi8[r * dim + c] as f32 * ws
                            } else {
                                0.0
                            }
                        })
                        .collect();
                    if group == 256 {
                        for stride in [1usize, 4, 16, 64] {
                            blk = (0..256)
                                .map(|tid| {
                                    let qd = (tid / stride) & 3;
                                    let base = tid - qd * stride;
                                    (blk[base]
                                        + blk[base + stride]
                                        + blk[base + 2 * stride]
                                        + blk[base + 3 * stride])
                                        - 2.0 * blk[base + (3 - qd) * stride]
                                })
                                .collect();
                        }
                        blk.iter_mut().for_each(|x| *x *= 0.0625);
                    }
                    for (i, &x) in blk.iter().enumerate() {
                        let c = g * 256 + i;
                        if c < dim {
                            want[t * dim + c] = rb(x);
                        }
                    }
                }
            }
            assert_close(
                &format!("int8 embedding gather scalar={scalar} convrot={group}"),
                &out.read_bf16(nt * dim),
                &want,
                1e-6,
                8e-3,
            );
        }
    }

    // FP8 E4M3 rows (NaN codes 0x7f / 0xff avoided).
    let codes: Vec<u8> = (0..vocab * dim)
        .map(|_| (rng.next_u32() % 0x7f) as u8 | ((rng.next_u32() & 1) << 7) as u8)
        .collect();
    let dec = |b: u8| -> f32 {
        let e = ((b >> 3) & 15) as i32;
        let m = (b & 7) as f32;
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
    };
    let dcodes = gpu.bytes(&codes);
    for scalar in [0, 1] {
        unsafe {
            kernels::dk_llm_embed_gather_fp8_bf16(
                dcodes.ptr() as *const u8,
                dscales.ptr() as *const f32,
                scalar,
                dids.ptr() as *const i32,
                out.ptr(),
                nt as i32,
                vocab as i32,
                dim as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let want: Vec<f32> = ids
            .iter()
            .flat_map(|&t| {
                let r = clamp(t);
                let ws = if scalar != 0 { scales[0] } else { scales[r] };
                (0..dim).map(move |c| (r, c, ws))
            })
            .map(|(r, c, ws)| rb(dec(codes[r * dim + c]) * ws))
            .collect();
        assert_eq!(
            out.read_bf16(nt * dim),
            want,
            "fp8 embedding gather scalar={scalar}"
        );
    }
}

#[test]
fn qk_rms_rope_decode_and_kv_cache_prefill_write() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(69);
    let (h_q, h_k, hd, max_seq) = (5usize, 2usize, 100usize, 40usize);
    let half = hd / 2;
    let cos = rng.vec(max_seq * half, 1.0);
    let sin = rng.vec(max_seq * half, 1.0);
    let (dcos, dsin) = (gpu.f32s(&cos), gpu.f32s(&sin));
    // (q norm, k norm, add_one, cache_pos); positions outside [0, max_seq) clamp.
    for &(qn, kn, add_one, pos) in &[
        (true, true, 1, 17i32),
        (false, false, 0, 39),
        (true, false, 0, -3),
        (false, true, 1, 55),
    ] {
        let q = rng.vec_bf16(h_q * hd, 2.0);
        let k = rng.vec_bf16(h_k * hd, 2.0);
        let qw = rng.vec_bf16(hd, 1.0);
        let kw = rng.vec_bf16(hd, 1.0);
        let (dq, dk) = (gpu.u16s(&bf16s(&q)), gpu.u16s(&bf16s(&k)));
        let (dqw, dkw) = (gpu.u16s(&bf16s(&qw)), gpu.u16s(&bf16s(&kw)));
        let dpos = gpu.i32s(&[pos]);
        let eps = 1e-6;
        unsafe {
            kernels::dk_qk_rms_rope_decode_bf16(
                dq.ptr(),
                dk.ptr(),
                if qn { dqw.ptr() } else { null_mut() },
                if kn { dkw.ptr() } else { null_mut() },
                dcos.ptr() as *const f32,
                dsin.ptr() as *const f32,
                dpos.ptr() as *const i32,
                h_q as i32,
                h_k as i32,
                hd as i32,
                max_seq as i32,
                eps,
                add_one,
                gpu.stream(),
            );
        }
        gpu.sync();
        let p = pos.clamp(0, max_seq as i32 - 1) as usize;
        let apply = |x: &[f32], w: Option<&[f32]>| -> Vec<f32> {
            let mut out = x.to_vec();
            for head in x.chunks(hd).enumerate() {
                let (hi, v) = head;
                let rstd = w.map(|_| {
                    let ms = v.iter().map(|a| a * a).sum::<f32>() / hd as f32;
                    1.0 / (ms + eps).sqrt()
                });
                for i in 0..half {
                    let (mut x0, mut x1) = (v[i], v[half + i]);
                    if let (Some(w), Some(r)) = (w, rstd) {
                        let one = add_one as f32;
                        x0 = rb(rb(x0 * r) * (w[i] + one));
                        x1 = rb(rb(x1 * r) * (w[half + i] + one));
                    }
                    let (c, s) = (cos[p * half + i], sin[p * half + i]);
                    out[hi * hd + i] = rb(x0 * c - x1 * s);
                    out[hi * hd + half + i] = rb(x1 * c + x0 * s);
                }
            }
            out
        };
        let what = format!("qk decode qn={qn} kn={kn} add_one={add_one} pos={pos}");
        assert_close(
            &what,
            &dq.read_bf16(h_q * hd),
            &apply(&q, qn.then_some(&qw[..])),
            1e-3,
            1e-2,
        );
        assert_close(
            &what,
            &dk.read_bf16(h_k * hd),
            &apply(&k, kn.then_some(&kw[..])),
            1e-3,
            1e-2,
        );
    }

    // [seq_len, kv_width] rows of a wider QKV buffer land at rows start_pos.. of the caches.
    let (stride, kv_width, start, seq, rows) = (301usize, 70usize, 3usize, 5usize, 10usize);
    let src: Vec<u16> = (0..seq * stride + 200).map(|i| i as u16 ^ 0x5a5a).collect();
    let dsrc = gpu.u16s(&src);
    let sentinel = vec![0xffffu16; rows * kv_width];
    let (kc, vc) = (gpu.u16s(&sentinel), gpu.u16s(&sentinel));
    let (k_off, v_off) = (11usize, 97usize);
    unsafe {
        kernels::dk_kv_cache_write_prefill_bf16(
            dsrc.at(k_off * 2),
            dsrc.at(v_off * 2),
            stride as i64,
            kc.ptr(),
            vc.ptr(),
            start as i32,
            seq as i32,
            kv_width as i32,
            gpu.stream(),
        );
    }
    gpu.sync();
    for (cache, off) in [(&kc, k_off), (&vc, v_off)] {
        let got = cache.read_u16(rows * kv_width);
        for r in 0..rows {
            for c in 0..kv_width {
                let want = if (start..start + seq).contains(&r) {
                    src[off + (r - start) * stride + c]
                } else {
                    0xffff
                };
                assert_eq!(got[r * kv_width + c], want, "kv cache row {r} col {c}");
            }
        }
    }
}

#[test]
fn gqa_decode_fallback_appends_and_attends() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(81);
    let (hq, hkv, max_kv) = (8usize, 2usize, 64usize);
    // (head_dim, cache_pos, append k_new / v_new); cache_pos 100 clamps to the last row.
    for &(hd, pos, append) in &[
        (72usize, 37i32, true),
        (128, 21, false),
        (200, 100, true),
        (64, 0, true),
    ] {
        let kv_width = hkv * hd;
        let q = rng.vec_bf16(hq * hd, 2.0);
        let kc0 = rng.vec_bf16(max_kv * kv_width, 2.0);
        let vc0 = rng.vec_bf16(max_kv * kv_width, 1.0);
        let kn = rng.vec_bf16(kv_width, 2.0);
        let vn = rng.vec_bf16(kv_width, 1.0);
        let (dq, dkc, dvc) = (
            gpu.u16s(&bf16s(&q)),
            gpu.u16s(&bf16s(&kc0)),
            gpu.u16s(&bf16s(&vc0)),
        );
        let (dkn, dvn) = (gpu.u16s(&bf16s(&kn)), gpu.u16s(&bf16s(&vn)));
        let dpos = gpu.i32s(&[pos]);
        let out = gpu.zeros(hq * hd * 2);
        unsafe {
            kernels::dk_gqa_decode_fallback_bf16(
                dq.ptr(),
                dkc.ptr(),
                dvc.ptr(),
                if append { dkn.ptr() } else { null_mut() },
                if append { dvn.ptr() } else { null_mut() },
                dpos.ptr() as *const i32,
                out.ptr(),
                max_kv as i32,
                hq as i32,
                hkv as i32,
                hd as i32,
                gpu.stream(),
            );
        }
        gpu.sync();
        let p = pos.clamp(0, max_kv as i32 - 1) as usize;
        let (mut kc, mut vc) = (kc0.clone(), vc0.clone());
        if append {
            kc[p * kv_width..(p + 1) * kv_width].copy_from_slice(&kn);
            vc[p * kv_width..(p + 1) * kv_width].copy_from_slice(&vn);
        }
        assert_eq!(dkc.read_bf16(max_kv * kv_width), kc, "k cache hd={hd}");
        assert_eq!(dvc.read_bf16(max_kv * kv_width), vc, "v cache hd={hd}");
        let seq = if append { p + 1 } else { p };
        let scale = 1.0 / (hd as f64).sqrt();
        let mut want = vec![0.0f32; hq * hd];
        for h in 0..hq {
            let hk = h / (hq / hkv);
            let sc: Vec<f64> = (0..seq)
                .map(|t| {
                    (0..hd)
                        .map(|e| q[h * hd + e] as f64 * kc[t * kv_width + hk * hd + e] as f64)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            if seq == 0 {
                continue;
            }
            let o = softmax_row(&sc, &|t, e| vc[t * kv_width + hk * hd + e] as f64, hd);
            for e in 0..hd {
                want[h * hd + e] = rb(o[e] as f32);
            }
        }
        assert_close(
            &format!("gqa decode hd={hd} pos={pos} append={append}"),
            &out.read_bf16(hq * hd),
            &want,
            2e-3,
            8e-3,
        );
    }
}

/// The CUDA sampler's choice: each of 64 groups keeps the top 4 (value desc, index asc) of its
/// shard (indices with (i / 256) % 64 == group), then greedy argmax or temperature / top-k / top-p
/// sampling over those candidates with the xorshift64* draw.
fn sample_ref(
    logits: &[f32],
    do_sample: bool,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    rng: &mut u64,
) -> i32 {
    let mut cands: Vec<(f32, i32)> = Vec::new();
    for g in 0..64 {
        let mut shard: Vec<(f32, i32)> = (0..logits.len())
            .filter(|i| (i / 256) % 64 == g)
            .map(|i| (logits[i], i as i32))
            .collect();
        shard.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        cands.extend(shard.into_iter().take(4));
    }
    cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
    if !do_sample || temperature <= 1e-5 || top_k == 1 {
        return cands[0].1;
    }
    let eff_k = if top_k > 0 && top_k < 64 {
        top_k as usize
    } else {
        64
    };
    let top = &cands[..eff_k];
    let inv_t = 1.0 / temperature;
    let max_logit = top[0].0 * inv_t;
    let probs: Vec<f32> = top
        .iter()
        .map(|c| (c.0 * inv_t - max_logit).exp())
        .collect();
    let mut sum_p = 0.0f32;
    for p in &probs {
        sum_p += p;
    }
    let mut keep = eff_k;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum = 0.0f32;
        for (k, p) in probs.iter().enumerate() {
            cum += p / sum_p;
            if cum >= top_p {
                keep = k + 1;
                break;
            }
        }
    }
    let mut kept = 0.0f32;
    for p in &probs[..keep] {
        kept += p;
    }
    let mut st = if *rng == 0 {
        0x9e37_79b9_7f4a_7c15
    } else {
        *rng
    };
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    *rng = st;
    let rnd = st.wrapping_mul(0x2545_f491_4f6c_dd1d);
    let u = ((rnd >> 40) as f32 * (1.0 / 16_777_216.0)) * kept;
    let mut acc = 0.0f32;
    for k in 0..keep {
        acc += probs[k];
        if u <= acc || k == keep - 1 {
            return top[k].1;
        }
    }
    top[0].1
}

#[test]
fn llm_sample_token_greedy_and_top_k_top_p() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(93);
    // The vocabulary spans more than one grid stride (64 * 256), and the maximum appears twice
    // so greedy must pick the lower index.
    let vocab = 40_000usize;
    let mut logits = rng.vec_bf16(vocab, 4.0);
    logits[30_001] = 9.0;
    logits[777] = 9.0;
    logits[12_345] = 8.5;
    logits[39_999] = 8.75;
    let dl = gpu.u16s(&bf16s(&logits));
    let scratch = gpu.zeros(2048);
    let max_steps = 6;
    // (do_sample, temperature, top_k, top_p, steps)
    let configs = [
        (0, 1.0f32, 40, 0.9f32, 2),
        (1, 0.0, 40, 0.9, 1),
        (1, 1.0, 1, 1.0, 1),
        (1, 0.7, 40, 0.9, 7),
        (1, 1.3, 0, 1.0, 5),
        (1, 2.0, 10, 0.5, 4),
    ];
    for &(do_sample, temp, top_k, top_p, steps) in &configs {
        let seed = 0x1234_5678_9abc_def0u64 ^ (top_k as u64);
        let (cur, gen) = (gpu.i32s(&[-1]), gpu.i32s(&[-7; 8]));
        let (step, cache_pos) = (gpu.i32s(&[0]), gpu.i32s(&[100]));
        let drng = gpu.bytes(&seed.to_le_bytes());
        let mut host_rng = seed;
        let mut want_gen = vec![-7i32; 8];
        for s in 0..steps {
            unsafe {
                kernels::dk_llm_sample_token_bf16(
                    dl.ptr(),
                    scratch.ptr(),
                    cur.ptr() as *mut i32,
                    gen.ptr() as *mut i32,
                    step.ptr() as *mut i32,
                    cache_pos.ptr() as *mut i32,
                    drng.ptr() as *mut u64,
                    vocab as i32,
                    max_steps,
                    do_sample,
                    temp,
                    top_k,
                    top_p,
                    gpu.stream(),
                );
            }
            gpu.sync();
            let want = sample_ref(&logits, do_sample != 0, temp, top_k, top_p, &mut host_rng);
            let what =
                format!("sample do_sample={do_sample} t={temp} k={top_k} p={top_p} step={s}");
            assert_eq!(cur.read_i32(1)[0], want, "{what}");
            if s < max_steps as usize {
                want_gen[s] = want;
            }
            assert_eq!(gen.read_i32(8), want_gen, "{what}");
            assert_eq!(step.read_i32(1)[0], s as i32 + 1, "{what}");
            assert_eq!(cache_pos.read_i32(1)[0], 101 + s as i32, "{what}");
            let st = u64::from_le_bytes(drng.read_u8(8).try_into().unwrap());
            assert_eq!(st, host_rng, "{what}");
        }
        if do_sample == 0 {
            assert_eq!(cur.read_i32(1)[0], 777);
        }
    }
}
