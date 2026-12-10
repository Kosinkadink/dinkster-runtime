//! FP8 attention with PV skipping (`dk_fp8_pvskip_attn_bf16`) against a host port of the CUDA
//! kernels in `cuda/quant4.cu`: the FP8 K / V^T scratch bit for bit, the skip decisions and
//! counters exactly, the output against the port and against exact FP64 attention, and the
//! scratch-size splits and rejections of the CUDA launcher.

use dinkster_metal_parity::*;
use std::ffi::c_void;
use std::ptr::null_mut;

const LOG2E: f32 = 1.442_695_040_888_963_4;

/// The 127 non-negative finite E4M3 values, indexed by code.
fn e4m3_value(code: u8) -> f32 {
    let e = (code >> 3) & 15;
    let m = (code & 7) as f32;
    let mag = if e == 0 {
        m / 8.0 * 2.0f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2.0f32.powi(e as i32 - 7)
    };
    if code & 0x80 != 0 {
        -mag
    } else {
        mag
    }
}

/// E4M3 encoding of a value already clamped to +-448: the nearest code, ties to the even code.
fn e4m3(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs() as f64;
    let mut lo = 0u8;
    while lo < 126 && e4m3_value(lo + 1) as f64 <= a {
        lo += 1;
    }
    if lo == 126 || e4m3_value(lo) as f64 == a {
        return sign | lo;
    }
    let (dl, dh) = (a - e4m3_value(lo) as f64, e4m3_value(lo + 1) as f64 - a);
    let code = if dl < dh || (dl == dh && lo % 2 == 0) {
        lo
    } else {
        lo + 1
    };
    sign | code
}

fn fp8(x: f32) -> u8 {
    e4m3(x.clamp(-448.0, 448.0))
}

/// Element (b, s, h, d) of a [B, S, H, D] view at `b * sb + s * ss + h * sh + d`.
#[derive(Clone, Copy)]
struct View {
    sb: usize,
    ss: usize,
    sh: usize,
}

impl View {
    fn rows(s: usize, h: usize, d: usize, pad: usize) -> Self {
        let row = h * d + pad;
        Self {
            sb: s * row,
            ss: row,
            sh: d,
        }
    }

    fn at(&self, b: usize, s: usize, h: usize, d: usize) -> usize {
        b * self.sb + s * self.ss + h * self.sh + d
    }
}

#[derive(Clone, Copy)]
struct Shape {
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    d: usize,
    causal: bool,
}

fn align256(x: usize) -> usize {
    (x + 255) & !255
}

/// The CUDA launcher's scratch layout: (K codes, K scales, V^T codes, V scales, total bytes).
fn scratch_layout(s: &Shape) -> [usize; 5] {
    let pad = s.skv.div_ceil(64) * 64;
    let rows = s.b * s.hkv * s.skv;
    let k = align256(rows * s.d);
    let ks = align256(rows * 4);
    let vt = align256(s.b * s.hkv * s.d * pad);
    let vs = align256(s.b * s.hkv * s.d * 4);
    let amax = align256(s.b * s.hkv * s.d * 4);
    [0, k, k + ks, k + ks + vt, k + ks + vt + vs + amax]
}

struct Port {
    k_codes: Vec<u8>,
    k_scale: Vec<f32>,
    vt_codes: Vec<u8>,
    v_scale: Vec<f32>,
    out: Vec<f32>,
    total: u64,
    skipped: u64,
    cta_skips: usize,
    warp_skips: usize,
}

/// The CUDA kernels: per-row FP8 K and Q (scale max(absmax / 448, 1e-8)), per-channel FP8 V^T,
/// scores (dot * q_scale * log2(e) / sqrt(D)) * k_scale, a 64-key tile skipped for a 16-row warp
/// when every row is past Sq or has a tile maximum more than log2(eps) below its running maximum,
/// FP8 probabilities scaled by 448 whose rounded values form the denominator (summed per lane
/// and then across lanes as the shuffles do), and O * (1 / l) * v_scale rounded to BF16.
fn port(
    q: &[f32],
    qv: View,
    k: &[f32],
    kv: View,
    v: &[f32],
    vv: View,
    s: &Shape,
    eps: f32,
) -> Port {
    let d = s.d;
    let pad = s.skv.div_ceil(64) * 64;
    let mut p = Port {
        k_codes: vec![0; s.b * s.hkv * s.skv * d],
        k_scale: vec![0.0; s.b * s.hkv * s.skv],
        vt_codes: vec![0; s.b * s.hkv * d * pad],
        v_scale: vec![0.0; s.b * s.hkv * d],
        out: vec![0.0; s.b * s.sq * s.hq * d],
        total: 0,
        skipped: 0,
        cta_skips: 0,
        warp_skips: 0,
    };
    for b in 0..s.b {
        for h in 0..s.hkv {
            let bh = b * s.hkv + h;
            for j in 0..s.skv {
                let mx = (0..d).fold(0.0f32, |m, e| m.max(k[kv.at(b, j, h, e)].abs()));
                let sc = (mx * (1.0f32 / 448.0)).max(1e-8);
                let inv = 1.0 / sc;
                p.k_scale[bh * s.skv + j] = sc;
                for e in 0..d {
                    p.k_codes[(bh * s.skv + j) * d + e] = fp8(k[kv.at(b, j, h, e)] * inv);
                }
            }
            for e in 0..d {
                let mx = (0..s.skv).fold(0.0f32, |m, j| m.max(v[vv.at(b, j, h, e)].abs()));
                let sc = (mx * (1.0f32 / 448.0)).max(1e-8);
                let inv = 1.0 / sc;
                p.v_scale[bh * d + e] = sc;
                for j in 0..s.skv {
                    p.vt_codes[(bh * d + e) * pad + j] = fp8(v[vv.at(b, j, h, e)] * inv);
                }
            }
        }
    }
    let sm_log2 = (1.0f32 / (d as f32).sqrt()) * LOG2E;
    let log2_eps = if eps > 0.0 { eps.log2() } else { -1e30 };
    let shift = s.skv.saturating_sub(s.sq);
    for b in 0..s.b {
        for h in 0..s.hq {
            let hk = h / (s.hq / s.hkv);
            let bh = b * s.hkv + hk;
            for cta in 0..s.sq.div_ceil(64) {
                let q0 = cta * 64;
                // Per-row FP8 Q codes as values, and q_scale * log2(e) / sqrt(D).
                let mut qc = vec![vec![0.0f32; d]; 64];
                let mut qlog = [0.0f32; 64];
                for r in 0..64 {
                    let i = q0 + r;
                    let row: Vec<f32> = (0..d)
                        .map(|e| if i < s.sq { q[qv.at(b, i, h, e)] } else { 0.0 })
                        .collect();
                    let mx = row.iter().fold(0.0f32, |m, x| m.max(x.abs()));
                    let sc = (mx * (1.0f32 / 448.0)).max(1e-8);
                    let inv = 1.0 / sc;
                    for e in 0..d {
                        qc[r][e] = e4m3_value(fp8(row[e] * inv));
                    }
                    qlog[r] = sc * sm_log2;
                }
                let kv_limit = if s.causal {
                    s.skv.min(q0 + 64 + shift)
                } else {
                    s.skv
                };
                let tiles = kv_limit.div_ceil(64);
                p.total += tiles as u64 * 4;
                let mut m = [-1e30f32; 64];
                let mut l = [0.0f32; 64];
                let mut o = vec![vec![0.0f32; d]; 64];
                for kt in 0..tiles {
                    let kv0 = kt * 64;
                    let mut sc = vec![[0.0f32; 64]; 64];
                    let mut tmax = [-1e30f32; 64];
                    for r in 0..64 {
                        let i = q0 + r;
                        for c in 0..64 {
                            let j = kv0 + c;
                            let ok = j < s.skv && (!s.causal || j <= i + shift);
                            sc[r][c] = if ok {
                                let kc = &p.k_codes[(bh * s.skv + j) * d..][..d];
                                let dot: f32 = (0..d).map(|e| qc[r][e] * e4m3_value(kc[e])).sum();
                                dot * qlog[r] * p.k_scale[bh * s.skv + j]
                            } else {
                                -1e30
                            };
                            tmax[r] = tmax[r].max(sc[r][c]);
                        }
                    }
                    let skip: Vec<bool> = (0..64)
                        .map(|r| {
                            eps > 0.0
                                && kt > 0
                                && (q0 + r >= s.sq || (m[r] > -1e20 && (tmax[r] - m[r]) < log2_eps))
                        })
                        .collect();
                    let warp_skip: Vec<bool> = (0..4)
                        .map(|w| skip[w * 16..w * 16 + 16].iter().all(|&x| x))
                        .collect();
                    if warp_skip.iter().all(|&x| x) {
                        p.skipped += 4;
                        p.cta_skips += 1;
                        continue;
                    }
                    for w in 0..4 {
                        if warp_skip[w] {
                            p.skipped += 1;
                            p.warp_skips += 1;
                            continue;
                        }
                        for r in w * 16..w * 16 + 16 {
                            let m_new = m[r].max(tmax[r]);
                            let alpha = if m[r] > -1e20 {
                                (m[r] - m_new).exp2()
                            } else {
                                0.0
                            };
                            if kt > 0 {
                                for x in o[r].iter_mut() {
                                    *x *= alpha;
                                }
                            }
                            let f: Vec<f32> = (0..64)
                                .map(|c| {
                                    let pr = if m_new > -1e20 {
                                        (sc[r][c] - m_new).exp2()
                                    } else {
                                        0.0
                                    };
                                    e4m3_value(e4m3((pr * 448.0).clamp(0.0, 448.0)))
                                })
                                .collect();
                            let lane: Vec<f32> = (0..4)
                                .map(|t| {
                                    let mut sum = 0.0f32;
                                    for j in 0..8 {
                                        sum += f[j * 8 + 2 * t] + f[j * 8 + 2 * t + 1];
                                    }
                                    sum
                                })
                                .collect();
                            let p_sum = (lane[0] + lane[2]) + (lane[1] + lane[3]);
                            l[r] = l[r].mul_add(alpha, p_sum);
                            m[r] = m_new;
                            for (e, x) in o[r].iter_mut().enumerate() {
                                let vt = &p.vt_codes[(bh * d + e) * pad + kv0..][..64];
                                for c in 0..64 {
                                    *x = f[c].mul_add(e4m3_value(vt[c]), *x);
                                }
                            }
                        }
                    }
                }
                for r in 0..64 {
                    let i = q0 + r;
                    if i >= s.sq {
                        continue;
                    }
                    let inv_l = if l[r] > 0.0 { 1.0 / l[r] } else { 0.0 };
                    for e in 0..d {
                        p.out[((b * s.sq + i) * s.hq + h) * d + e] =
                            rb(o[r][e] * inv_l * p.v_scale[bh * d + e]);
                    }
                }
            }
        }
    }
    p
}

/// Exact causal / non-causal attention in FP64; key j is visible to query i when
/// j <= i + max(Skv - Sq, 0).
fn exact(q: &[f32], qv: View, k: &[f32], kv: View, v: &[f32], vv: View, s: &Shape) -> Vec<f32> {
    let d = s.d;
    let scale = 1.0 / (d as f64).sqrt();
    let shift = s.skv.saturating_sub(s.sq);
    let mut out = vec![0.0f32; s.b * s.sq * s.hq * d];
    for b in 0..s.b {
        for h in 0..s.hq {
            let hk = h / (s.hq / s.hkv);
            for i in 0..s.sq {
                let n = if s.causal {
                    s.skv.min(i + shift + 1)
                } else {
                    s.skv
                };
                let sc: Vec<f64> = (0..n)
                    .map(|j| {
                        (0..d)
                            .map(|e| q[qv.at(b, i, h, e)] as f64 * k[kv.at(b, j, hk, e)] as f64)
                            .sum::<f64>()
                            * scale
                    })
                    .collect();
                let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
                let lsum: f64 = w.iter().sum();
                for e in 0..d {
                    let num: f64 = (0..n).map(|j| w[j] * v[vv.at(b, j, hk, e)] as f64).sum();
                    out[((b * s.sq + i) * s.hq + h) * d + e] = (num / lsum) as f32;
                }
            }
        }
    }
    out
}

struct Run {
    ok: bool,
    out: Vec<f32>,
    scratch: Vec<u8>,
    skipped: u64,
    total: u64,
}

/// Runs the entry point with a scratch of `scratch_bytes` and both counters starting at
/// `0xffff_fff0` (the low words must carry into the high words), returning the output read back
/// in [B, Sq, Hq, D] order.
#[allow(clippy::too_many_arguments)]
fn run(
    gpu: &Gpu,
    q: &Buf,
    qv: View,
    k: &Buf,
    kv: View,
    v: &Buf,
    vv: View,
    s: &Shape,
    eps: f32,
    scratch_bytes: usize,
) -> Run {
    let ov = View::rows(s.sq, s.hq, s.d, 8);
    let n_out = ov.at(s.b - 1, s.sq - 1, s.hq - 1, s.d - 1) + 1;
    let out = gpu.zeros(n_out * 2);
    let scratch = gpu.zeros(scratch_bytes);
    let start = 0xffff_fff0u64;
    let counters = gpu.bytes(&[start.to_le_bytes(), start.to_le_bytes()].concat());
    let ok = unsafe {
        kernels::dk_fp8_pvskip_attn_bf16(
            q.ptr(),
            qv.sb as i64,
            qv.ss as i64,
            qv.sh as i64,
            k.ptr(),
            kv.sb as i64,
            kv.ss as i64,
            kv.sh as i64,
            v.ptr(),
            vv.sb as i64,
            vv.ss as i64,
            vv.sh as i64,
            out.ptr(),
            ov.sb as i64,
            ov.ss as i64,
            ov.sh as i64,
            scratch.ptr(),
            scratch_bytes,
            s.b as i32,
            s.sq as i32,
            s.skv as i32,
            s.hq as i32,
            s.hkv as i32,
            s.d as i32,
            s.causal as i32,
            eps,
            counters.ptr() as *mut u64,
            counters.at(8) as *mut u64,
            gpu.stream(),
        )
    };
    gpu.sync();
    let raw = out.read_bf16(n_out);
    let mut got = vec![0.0f32; s.b * s.sq * s.hq * s.d];
    for b in 0..s.b {
        for i in 0..s.sq {
            for h in 0..s.hq {
                for e in 0..s.d {
                    got[((b * s.sq + i) * s.hq + h) * s.d + e] = raw[ov.at(b, i, h, e)];
                }
            }
        }
    }
    let c = counters.read_u8(16);
    let word = |i: usize| u64::from_le_bytes(c[i * 8..i * 8 + 8].try_into().unwrap()) - start;
    Run {
        ok,
        out: got,
        scratch: scratch.read_u8(scratch_bytes),
        skipped: word(0),
        total: word(1),
    }
}

struct Case {
    shape: Shape,
    eps: f32,
    /// Q rows aligned with the first key tile (skippable later tiles) except the second 16-row
    /// group of every other 64-row tile.
    structured: bool,
}

/// BF16 inputs on separate padded [B, S, H, D] views.
fn inputs(rng: &mut Rng, c: &Case) -> (Vec<f32>, View, Vec<f32>, View, Vec<f32>, View) {
    let s = &c.shape;
    let qv = View::rows(s.sq, s.hq, s.d, 8);
    let kv = View::rows(s.skv, s.hkv, s.d, 16);
    let vv = View::rows(s.skv, s.hkv, s.d, 24);
    let mut q = vec![0.0f32; qv.at(s.b - 1, s.sq - 1, s.hq - 1, s.d - 1) + 1];
    let mut k = vec![0.0f32; kv.at(s.b - 1, s.skv - 1, s.hkv - 1, s.d - 1) + 1];
    let mut v = vec![0.0f32; vv.at(s.b - 1, s.skv - 1, s.hkv - 1, s.d - 1) + 1];
    // A random +-2 direction per KV head.
    let dir: Vec<f32> = (0..s.hkv * s.d)
        .map(|_| if rng.next_u32() & 1 == 0 { 2.0 } else { -2.0 })
        .collect();
    for b in 0..s.b {
        for h in 0..s.hq {
            let hk = h / (s.hq / s.hkv);
            for i in 0..s.sq {
                let aligned = c.structured && !((i / 64) % 2 == 1 && (i % 64) / 16 == 1);
                for e in 0..s.d {
                    let x = if aligned {
                        dir[hk * s.d + e] + rng.f32(0.3)
                    } else {
                        rng.f32(1.0)
                    };
                    q[qv.at(b, i, h, e)] = rb(x);
                }
            }
        }
        for h in 0..s.hkv {
            for j in 0..s.skv {
                for e in 0..s.d {
                    let x = if c.structured {
                        if j < 64 {
                            dir[h * s.d + e] + rng.f32(0.3)
                        } else {
                            rng.f32(0.3)
                        }
                    } else {
                        rng.f32(1.0)
                    };
                    k[kv.at(b, j, h, e)] = rb(x);
                    v[vv.at(b, j, h, e)] = rb(rng.f32(1.0));
                }
            }
        }
    }
    (q, qv, k, kv, v, vv)
}

#[test]
fn fp8_pvskip_attn_matches_port_scratch_skips_and_exact_attention() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(4321);
    let sh = |b, sq, skv, hq, hkv, d, causal| Shape {
        b,
        sq,
        skv,
        hq,
        hkv,
        d,
        causal,
    };
    let cases = [
        // No skipping: GQA, query and key tails, D = 128.
        Case {
            shape: sh(2, 150, 200, 4, 2, 128, false),
            eps: 0.0,
            structured: false,
        },
        // Causal with more keys than queries (shift 30) and with fewer.
        Case {
            shape: sh(1, 100, 130, 3, 3, 64, true),
            eps: 0.0,
            structured: false,
        },
        Case {
            shape: sh(1, 130, 70, 2, 1, 128, true),
            eps: 0.0,
            structured: false,
        },
        // Skipping: whole 64-row tiles and single 16-row groups skip later key tiles.
        Case {
            shape: sh(1, 200, 320, 2, 1, 128, false),
            eps: 1e-3,
            structured: true,
        },
        Case {
            shape: sh(2, 140, 260, 2, 2, 64, true),
            eps: 1e-3,
            structured: true,
        },
    ];
    for c in &cases {
        let s = &c.shape;
        let (q, qv, k, kv, v, vv) = inputs(&mut rng, c);
        let want = port(&q, qv, &k, kv, &v, vv, s, c.eps);
        let (qd, kd, vd) = (
            gpu.u16s(&bf16s(&q)),
            gpu.u16s(&bf16s(&k)),
            gpu.u16s(&bf16s(&v)),
        );
        let lay = scratch_layout(s);
        let got = run(&gpu, &qd, qv, &kd, kv, &vd, vv, s, c.eps, lay[4]);
        let what = format!(
            "b={} sq={} skv={} d={} causal={} eps={}",
            s.b, s.sq, s.skv, s.d, s.causal, c.eps
        );
        assert!(got.ok, "{what}: entry point declined");
        let pad = s.skv.div_ceil(64) * 64;
        let rows = s.b * s.hkv * s.skv;
        assert_eq!(
            &got.scratch[lay[0]..lay[0] + rows * s.d],
            &want.k_codes[..],
            "{what}: K codes"
        );
        let f32s = |at: usize, n: usize| -> Vec<f32> {
            got.scratch[at..at + n * 4]
                .chunks(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect()
        };
        assert_eq!(f32s(lay[1], rows), want.k_scale, "{what}: K scales");
        assert_eq!(
            &got.scratch[lay[2]..lay[2] + s.b * s.hkv * s.d * pad],
            &want.vt_codes[..],
            "{what}: V^T codes"
        );
        assert_eq!(
            f32s(lay[3], s.b * s.hkv * s.d),
            want.v_scale,
            "{what}: V scales"
        );
        assert_eq!(
            (got.skipped, got.total),
            (want.skipped, want.total),
            "{what}: skipped / total counters"
        );
        if c.structured {
            assert!(
                want.cta_skips > 0 && want.warp_skips > 0,
                "{what}: data should skip whole tiles and single groups"
            );
        } else {
            assert_eq!(got.skipped, 0, "{what}: eps 0 skips nothing");
        }
        let differ = got
            .out
            .iter()
            .zip(&want.out)
            .filter(|(g, w)| g != w)
            .count();
        assert_close(
            &format!("{what}: vs port"),
            &got.out,
            &want.out,
            1e-3,
            1.0 / 64.0,
        );
        let ex = exact(&q, qv, &k, kv, &v, vv, s);
        let cos = cosine(&got.out, &ex);
        eprintln!(
            "{what}: cosine {cos:.6} vs exact, {differ} of {} outputs differ from the port, skipped {} of {}",
            got.out.len(),
            got.skipped,
            got.total
        );
        if c.structured {
            // Softmax peaked on a few keys is where FP8 probabilities lose the most, so these
            // cases measure what skipping costs: the output with skipping off on the same data.
            let dense = run(&gpu, &qd, qv, &kd, kv, &vd, vv, s, 0.0, lay[4]);
            let cos_dense = cosine(&got.out, &dense.out);
            eprintln!("{what}: cosine {cos_dense:.7} vs no skipping");
            assert!(
                cos_dense >= 0.99999,
                "{what}: cosine {cos_dense} vs no skipping"
            );
        } else {
            // cuda: benches/run_blackwell_sota_attention.py requires > 0.9985 for sage2_fp8.
            assert!(cos >= 0.999, "{what}: cosine {cos} vs exact attention");
        }
    }
}

#[test]
fn fp8_pvskip_attn_splits_small_scratch_and_rejects_like_cuda() {
    let Some(gpu) = Gpu::open() else { return };
    let mut rng = Rng::new(99);
    let c = Case {
        shape: Shape {
            b: 2,
            sq: 90,
            skv: 150,
            hq: 4,
            hkv: 2,
            d: 64,
            causal: false,
        },
        eps: 1e-3,
        structured: true,
    };
    let s = c.shape;
    let (q, qv, k, kv, v, vv) = inputs(&mut rng, &c);
    let (qd, kd, vd) = (
        gpu.u16s(&bf16s(&q)),
        gpu.u16s(&bf16s(&k)),
        gpu.u16s(&bf16s(&v)),
    );
    let full = run(
        &gpu,
        &qd,
        qv,
        &kd,
        kv,
        &vd,
        vv,
        &s,
        c.eps,
        scratch_layout(&s)[4],
    );
    assert!(full.ok);
    // One byte short of the whole batch runs batch by batch; enough for one KV head of one batch
    // entry runs head-pair halves. Both give the same output and counts.
    let one = Shape {
        b: 1,
        hkv: 1,
        hq: 2,
        ..s
    };
    for bytes in [scratch_layout(&s)[4] - 1, scratch_layout(&one)[4]] {
        let split = run(&gpu, &qd, qv, &kd, kv, &vd, vv, &s, c.eps, bytes);
        assert!(split.ok, "{bytes}-byte scratch should split");
        assert_eq!(split.out, full.out, "{bytes}-byte scratch: output");
        assert_eq!(
            (split.skipped, split.total),
            (full.skipped, full.total),
            "{bytes}-byte scratch: counters"
        );
    }
    // Too small for one KV head: declined, output untouched.
    let tiny = run(
        &gpu,
        &qd,
        qv,
        &kd,
        kv,
        &vd,
        vv,
        &s,
        c.eps,
        scratch_layout(&one)[4] - 256,
    );
    assert!(!tiny.ok, "a scratch below one KV head should be declined");
    assert!(tiny.out.iter().all(|&x| x == 0.0) && tiny.total == 0);

    let call = |b: i32, hq: i32, hkv: i32, d: i32, scratch: *mut c_void| unsafe {
        kernels::dk_fp8_pvskip_attn_bf16(
            qd.ptr(),
            0,
            0,
            0,
            kd.ptr(),
            0,
            0,
            0,
            vd.ptr(),
            0,
            0,
            0,
            null_mut(),
            0,
            0,
            0,
            scratch,
            1 << 20,
            b,
            16,
            16,
            hq,
            hkv,
            d,
            0,
            0.0,
            null_mut(),
            null_mut(),
            gpu.stream(),
        )
    };
    let scratch = gpu.zeros(1 << 20);
    assert!(!call(1, 2, 2, 96, scratch.ptr()), "head_dim 96 is declined");
    assert!(
        !call(1, 3, 2, 64, scratch.ptr()),
        "Hq not a multiple of Hkv is declined"
    );
    assert!(
        !call(1, 2, 2, 64, null_mut()),
        "a missing scratch is declined"
    );
    assert!(
        call(0, 2, 2, 64, scratch.ptr()),
        "an empty batch is a no-op that reports success"
    );
}
