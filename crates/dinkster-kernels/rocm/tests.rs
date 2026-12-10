//! GPU parity of the HIP kernels against FP64 CPU references. The tests load the HIP runtime
//! themselves (this crate does not depend on the HAL) and skip when it is missing.
// `dk_rocm_kernels` is declared only in rocm builds, so the condition lives here rather than on the
// module declaration, which every build parses.
#![cfg(dk_rocm_kernels)]

use crate::*;
use std::ffi::{c_char, c_int, c_void, CStr};

extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
}

struct Hip {
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> c_int,
    free: unsafe extern "C" fn(*mut c_void) -> c_int,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> c_int,
    synchronize: unsafe extern "C" fn() -> c_int,
}

const H2D: c_int = 1;
const D2H: c_int = 2;

fn hip_or_skip() -> Option<Hip> {
    let names: [&CStr; 3] = [c"libamdhip64.so.7", c"libamdhip64.so.6", c"libamdhip64.so"];
    let lib = names.iter().map(|n| unsafe { dlopen(n.as_ptr(), 2) }).find(|l| !l.is_null());
    let Some(lib) = lib else {
        eprintln!("skipping: no HIP runtime");
        return None;
    };
    unsafe {
        let sym = |n: &CStr| {
            let p = dlsym(lib, n.as_ptr());
            assert!(!p.is_null(), "{n:?} missing");
            p
        };
        let hip = Hip {
            malloc: std::mem::transmute::<*mut c_void, _>(sym(c"hipMalloc")),
            free: std::mem::transmute::<*mut c_void, _>(sym(c"hipFree")),
            memcpy: std::mem::transmute::<*mut c_void, _>(sym(c"hipMemcpy")),
            synchronize: std::mem::transmute::<*mut c_void, _>(sym(c"hipDeviceSynchronize")),
        };
        let mut probe = std::ptr::null_mut();
        if (hip.malloc)(&mut probe, 256) != 0 {
            eprintln!("skipping: no HIP device");
            return None;
        }
        (hip.free)(probe);
        dinkster_hal::bind_thread_backend_kind(dinkster_hal::BackendKind::Rocm);
        Some(hip)
    }
}

impl Hip {
    fn upload(&self, host: &[u16]) -> *mut c_void {
        let mut p = std::ptr::null_mut();
        unsafe {
            assert_eq!((self.malloc)(&mut p, host.len() * 2), 0);
            assert_eq!((self.memcpy)(p, host.as_ptr() as *const c_void, host.len() * 2, H2D), 0);
        }
        p
    }

    fn download(&self, dev: *const c_void, len: usize) -> Vec<u16> {
        let mut out = vec![0u16; len];
        unsafe {
            assert_eq!((self.synchronize)(), 0);
            assert_eq!((self.memcpy)(out.as_mut_ptr() as *mut c_void, dev, len * 2, D2H), 0);
        }
        out
    }
}

/// Deterministic 16-bit values with magnitudes in [1/32, 2): bf16 when `bf16`, else f16, so the
/// reference reads exactly what the kernel reads.
fn values(len: usize, seed: u32, bf16: bool) -> Vec<u16> {
    (0..len as u32)
        .map(|i| {
            let r = i.wrapping_mul(2_654_435_761) ^ seed.wrapping_mul(0x9e37_79b9);
            let r = r ^ (r >> 15);
            let sign = ((r >> 31) as u16) << 15;
            if bf16 {
                sign | ((122 + (r >> 8) % 6) as u16) << 7 | (r & 0x7f) as u16
            } else {
                sign | ((10 + (r >> 10) % 6) as u16) << 10 | (r & 0x3ff) as u16
            }
        })
        .collect()
}

fn decode(v: u16, bf16: bool) -> f64 {
    if bf16 {
        return f32::from_bits((v as u32) << 16) as f64;
    }
    let sign = if v & 0x8000 != 0 { -1.0 } else { 1.0 };
    let (e, m) = ((v >> 10) & 0x1f, (v & 0x3ff) as f64);
    sign * match e {
        0 => m * 2f64.powi(-24),
        31 => f64::NAN,
        _ => (1.0 + m / 1024.0) * 2f64.powi(e as i32 - 15),
    }
}

struct AttnCase {
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    hd: usize,
    causal: bool,
    bf16: bool,
    /// Elements between consecutive query tokens, at least `hq * hd` (Q read from a fused buffer).
    q_row: usize,
    /// Elements between consecutive output tokens, at least `hq * hd` (O written into a wider one).
    o_row: usize,
}

/// FP64 softmax(q k^T / sqrt(hd)) v with GQA head h -> h / (hq / hkv) and bottom-right causal
/// alignment (query i sees keys j <= i + skv - sq; a row that sees none is zeros).
#[allow(clippy::too_many_arguments)]
fn attn_reference(c: &AttnCase, q: &[f64], k: &[f64], v: &[f64]) -> Vec<f64> {
    let (kv_row, scale) = (c.hkv * c.hd, 1.0 / (c.hd as f64).sqrt());
    let mut out = vec![0.0; c.b * c.sq * c.o_row];
    for b in 0..c.b {
        for h in 0..c.hq {
            let kh = h / (c.hq / c.hkv);
            for i in 0..c.sq {
                let qi = &q[(b * c.sq + i) * c.q_row + h * c.hd..][..c.hd];
                let last = if c.causal { (i + c.skv) as i64 - c.sq as i64 } else { c.skv as i64 - 1 };
                if last < 0 {
                    continue;
                }
                let keys = 0..=(last as usize).min(c.skv - 1);
                let scores: Vec<f64> = keys
                    .clone()
                    .map(|j| {
                        let kj = &k[(b * c.skv + j) * kv_row + kh * c.hd..][..c.hd];
                        qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let max = scores.iter().cloned().fold(f64::MIN, f64::max);
                let w: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = w.iter().sum();
                let o = &mut out[(b * c.sq + i) * c.o_row + h * c.hd..][..c.hd];
                for (wj, j) in w.iter().zip(keys) {
                    let vj = &v[(b * c.skv + j) * kv_row + kh * c.hd..][..c.hd];
                    for (od, vd) in o.iter_mut().zip(vj) {
                        *od += wj / total * vd;
                    }
                }
            }
        }
    }
    out
}

/// The public exact-attention entry points match the reference on shapes that separate likely
/// mistakes: GQA head mapping, bottom-right vs top-left causal alignment, rows with no visible key,
/// head dimensions that are not a multiple of 16, query and key tails past a tile, and strided
/// query and output rows.
#[test]
fn test_flash_attention_matches_fp64_reference() {
    let Some(hip) = hip_or_skip() else { return };
    let cases = [
        AttnCase { b: 2, sq: 37, skv: 101, hq: 8, hkv: 2, hd: 40, causal: true, bf16: true, q_row: 8 * 40, o_row: 8 * 40 },
        AttnCase { b: 1, sq: 130, skv: 67, hq: 3, hkv: 3, hd: 128, causal: false, bf16: true, q_row: 3 * 3 * 128, o_row: 3 * 128 + 64 },
        AttnCase { b: 1, sq: 50, skv: 50, hq: 2, hkv: 1, hd: 256, causal: true, bf16: false, q_row: 2 * 256, o_row: 2 * 256 },
        AttnCase { b: 1, sq: 20, skv: 8, hq: 4, hkv: 2, hd: 64, causal: true, bf16: false, q_row: 4 * 64 + 8, o_row: 4 * 64 },
    ];
    for c in &cases {
        let kv_len = c.b * c.skv * c.hkv * c.hd;
        let (qh, kh, vh) = (values(c.b * c.sq * c.q_row, 3, c.bf16), values(kv_len, 5, c.bf16), values(kv_len, 7, c.bf16));
        let dec = |x: &[u16]| x.iter().map(|&v| decode(v, c.bf16)).collect::<Vec<f64>>();
        let want = attn_reference(c, &dec(&qh), &dec(&kh), &dec(&vh));
        // Output padding starts as NaN so a write outside the strided rows, or a skipped row, shows.
        let nan = if c.bf16 { 0x7fc0 } else { 0x7e00 };
        let (dq, dk, dv, d_o) = (hip.upload(&qh), hip.upload(&kh), hip.upload(&vh), hip.upload(&vec![nan; want.len()]));
        let kv_row = c.hkv * c.hd;
        let call = if c.bf16 { flash_attn_bf16_strided_out_checked } else { flash_attn_f16_strided_out_checked };
        unsafe {
            call(
                dq, c.sq * c.q_row, c.q_row, dk, c.skv * kv_row, kv_row, dv, c.skv * kv_row, kv_row, d_o,
                c.sq * c.o_row, c.o_row, c.b, c.sq, c.skv, c.hq, c.hkv, c.hd, c.causal, std::ptr::null_mut(),
            )
        }
        .unwrap();
        let got = hip.download(d_o, want.len());
        for (idx, (&g, &w)) in got.iter().zip(&want).enumerate() {
            let (row, col) = (idx / c.o_row, idx % c.o_row);
            let g = decode(g, c.bf16);
            if col >= c.hq * c.hd {
                assert!(g.is_nan(), "{:?} padding [{row},{col}] overwritten with {g}", (c.sq, c.skv, c.hd));
                continue;
            }
            let tol = if c.bf16 { 1.5e-2 } else { 2e-3 };
            assert!(
                (g - w).abs() <= tol * (1.0 + w.abs()),
                "sq={} skv={} hq={} hkv={} hd={} causal={} bf16={}: [{row},{col}] got {g} want {w}",
                c.sq, c.skv, c.hq, c.hkv, c.hd, c.causal, c.bf16
            );
        }
        for p in [dq, dk, dv, d_o] {
            unsafe { (hip.free)(p) };
        }
    }
}
