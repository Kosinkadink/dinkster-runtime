//! Kernel entries of the CPU backend.
//!
//! Each entry does the arithmetic its CUDA counterpart does, with the same points at which a
//! value is rounded to its storage type, and runs to completion before it returns: the
//! `stream` argument is ignored. Rows of a matrix are shared out over
//! `dinkster_hal::cpu::thread_pool()` once the work is large enough to pay for it.
//!
//! `IMPLEMENTED` lists the entries the CPU table fills. Every other entry of
//! `CPU_KERNEL_VTABLE` is the stub, so a model that calls one outside this list is not
//! supported on the CPU yet; `DK_KERNEL_TRACE` shows which entries a run called.

use std::ffi::c_void;

mod attention;
mod llm;
mod simd;

pub(crate) use attention::*;
pub(crate) use llm::*;

/// The kernel entries `CPU_KERNEL_VTABLE` implements. Prewarm and workspace entries, which
/// have nothing to do on a CPU, are not listed.
pub const IMPLEMENTED: &[&str] = &[
    "dk_bf16_gemv_fused",
    "dk_fa2_fwd",
    "dk_gqa_decode_fallback_bf16",
    "dk_kv_cache_write_prefill_bf16",
    "dk_llm_embed_gather_bf16",
    "dk_llm_sample_token_bf16",
    "dk_qk_rms_rope_decode_bf16",
    "dk_qk_rms_rope_split_half_bf16",
    "dk_rms_norm_bf16",
    "dk_swiglu_bf16",
];

/// Entries that are called on the CPU and rightly do nothing or answer "no": warm-ups,
/// workspaces a GPU kernel would use, and probes for GPU-only kernels whose callers fall back
/// to an entry in `IMPLEMENTED`.
pub const NOTHING_TO_DO: &[&str] = &[
    "dk_fa2_splitkv_decode",
    "dk_fa2_splitkv_scratch_bytes",
    "dk_get_attention_workspace",
    "dk_has_cudnn_sdpa",
    "dk_has_sage3_nvfp4",
    "dk_prewarm_ck_int8",
    "dk_prewarm_cudnn_sdpa",
    "dk_prewarm_fa_tma_ws",
    "dk_prewarm_sage3_nvfp4",
    "dk_set_attention_workspace",
];

/// The entries in `called` (as `DK_KERNEL_TRACE` records them) that the CPU backend neither
/// implements nor may ignore.
pub fn unsupported_entries<'a>(called: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    called
        .into_iter()
        .filter(|name| !IMPLEMENTED.contains(name) && !NOTHING_TO_DO.contains(name))
        .collect()
}

/// A BF16 value as FP32.
#[inline(always)]
pub(crate) fn bf(x: u16) -> f32 {
    f32::from_bits((x as u32) << 16)
}

/// `x` as BF16 bits, rounded to nearest even.
#[inline(always)]
pub(crate) fn to_bf(x: f32) -> u16 {
    dinkster_hal::cpu::f32_to_bf16_bits(x)
}

/// `x` after a round trip through BF16, where the CUDA kernel stores an intermediate.
#[inline(always)]
pub(crate) fn round_bf(x: f32) -> f32 {
    bf(to_bf(x))
}

#[inline(always)]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline(always)]
pub(crate) fn gelu_tanh(x: f32) -> f32 {
    const K0: f32 = 0.797_884_560_802_865_4;
    const K1: f32 = 0.044715;
    0.5 * x * (1.0 + (K0 * (x + K1 * x * x * x)).tanh())
}

/// An address handed to tasks that each write a part of it nobody else writes.
#[derive(Clone, Copy)]
pub(crate) struct Shared<T>(pub *mut T);
unsafe impl<T> Send for Shared<T> {}
unsafe impl<T> Sync for Shared<T> {}

#[derive(Clone, Copy)]
pub(crate) struct SharedConst<T>(pub *const T);
unsafe impl<T> Send for SharedConst<T> {}
unsafe impl<T> Sync for SharedConst<T> {}

/// Multiply-adds below which an entry stays on the calling thread: handing rows to the pool
/// costs more than this much arithmetic.
pub(crate) const PARALLEL_MIN_WORK: usize = 1 << 18;

/// Runs `body(first, count)` over `0..items` in runs of at least `min_run`, on the pool when
/// `work` is large enough and there is more than one run, else on the calling thread.
pub(crate) fn for_each_run(
    items: usize,
    min_run: usize,
    work: usize,
    body: impl Fn(usize, usize) + Sync + Send,
) {
    if items == 0 {
        return;
    }
    let threads = dinkster_hal::cpu::num_threads();
    let run = items.div_ceil(threads).max(min_run.max(1));
    if work < PARALLEL_MIN_WORK || run >= items || threads == 1 {
        body(0, items);
        return;
    }
    use rayon::prelude::*;
    let runs = items.div_ceil(run);
    dinkster_hal::cpu::thread_pool().install(|| {
        (0..runs).into_par_iter().for_each(|r| {
            let first = r * run;
            body(first, run.min(items - first));
        })
    });
}

/// `out[r, :] = x[r, :] / rms(x[r, :]) * (w (+ 1))`, rounded once.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn dk_rms_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    _stream: *mut c_void,
) {
    if rows <= 0 || dim <= 0 {
        return;
    }
    let (rows, dim) = (rows as usize, dim as usize);
    let (x, w, out) = (
        SharedConst(x as *const u16),
        SharedConst(w_bf16 as *const u16),
        Shared(out as *mut u16),
    );
    let bump = if add_one != 0 { 1.0f32 } else { 0.0 };
    for_each_run(rows, 1, rows * dim, move |first, count| {
        let (x, w, out) = (x, w, out);
        let mut row_f32 = vec![0f32; dim];
        for r in first..first + count {
            let x_row = std::slice::from_raw_parts(x.0.add(r * dim), dim);
            let mut sum_sq = 0f32;
            for (d, &v) in row_f32.iter_mut().zip(x_row) {
                *d = bf(v);
                sum_sq += *d * *d;
            }
            let inv_rms = 1.0 / (sum_sq / dim as f32 + eps).sqrt();
            // `out` may be `x`: the row was read whole above.
            let out_row = std::slice::from_raw_parts_mut(out.0.add(r * dim), dim);
            if w.0.is_null() {
                for (o, &v) in out_row.iter_mut().zip(&row_f32) {
                    *o = to_bf(v * inv_rms * (1.0 + bump));
                }
            } else {
                let w_row = std::slice::from_raw_parts(w.0, dim);
                for ((o, &v), &wv) in out_row.iter_mut().zip(&row_f32).zip(w_row) {
                    *o = to_bf(v * inv_rms * (bf(wv) + bump));
                }
            }
        }
    });
}

/// `out[r, c] = silu(x[r, c]) * x[r, half_dim + c]`.
pub(crate) unsafe fn dk_swiglu_bf16(
    x: *const c_void,
    out: *mut c_void,
    rows: i64,
    half_dim: i64,
    _stream: *mut c_void,
) {
    if rows <= 0 || half_dim <= 0 {
        return;
    }
    let (rows, half) = (rows as usize, half_dim as usize);
    let (x, out) = (SharedConst(x as *const u16), Shared(out as *mut u16));
    // An `exp` per element is worth about eight multiply-adds.
    for_each_run(rows, 1, rows * half * 8, move |first, count| {
        let (x, out) = (x, out);
        for r in first..first + count {
            let gate = std::slice::from_raw_parts(x.0.add(r * 2 * half), half);
            let up = std::slice::from_raw_parts(x.0.add(r * 2 * half + half), half);
            let out_row = std::slice::from_raw_parts_mut(out.0.add(r * half), half);
            for ((o, &g), &u) in out_row.iter_mut().zip(gate).zip(up) {
                *o = to_bf(silu(bf(g)) * bf(u));
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(crate) fn pattern(len: usize, seed: u32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2654435761).max(1);
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s >> 8) as f32 / (1u32 << 24) as f32 - 0.5
            })
            .collect()
    }

    pub(crate) fn as_bf16(v: &[f32]) -> Vec<u16> {
        v.iter().map(|&x| to_bf(x)).collect()
    }

    /// Each row comes out with a root mean square of one times its weight, whatever the
    /// row's scale going in.
    #[test]
    fn rms_norm_gives_each_row_unit_rms_times_the_weight() {
        let (rows, dim) = (3usize, 64usize);
        let mut x = pattern(rows * dim, 5);
        for (r, row) in x.chunks_mut(dim).enumerate() {
            for v in row {
                *v *= 10f32.powi(r as i32);
            }
        }
        let x = as_bf16(&x);
        let w = as_bf16(&vec![2.0f32; dim]);
        let mut out = vec![0u16; rows * dim];
        unsafe {
            dk_rms_norm_bf16(
                x.as_ptr() as *const c_void,
                w.as_ptr() as *const c_void,
                out.as_mut_ptr() as *mut c_void,
                rows as i64,
                dim as i64,
                1e-6,
                0,
                std::ptr::null_mut(),
            );
        }
        for row in out.chunks(dim) {
            let ms: f32 = row.iter().map(|&v| bf(v) * bf(v)).sum::<f32>() / dim as f32;
            assert!((ms.sqrt() - 2.0).abs() < 0.02, "rms {}", ms.sqrt());
        }
    }

    #[test]
    fn swiglu_multiplies_the_gated_half_by_the_other_half() {
        let half = 5usize;
        let gate = [-2.0f32, -0.5, 0.0, 0.5, 2.0];
        let up = [1.0f32, 2.0, 3.0, -1.0, 0.25];
        let x: Vec<u16> = gate.iter().chain(&up).map(|&v| to_bf(v)).collect();
        let mut out = vec![0u16; half];
        unsafe {
            dk_swiglu_bf16(
                x.as_ptr() as *const c_void,
                out.as_mut_ptr() as *mut c_void,
                1,
                half as i64,
                std::ptr::null_mut(),
            );
        }
        for i in 0..half {
            let want = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            assert!((bf(out[i]) - want).abs() <= 0.01 * (1.0 + want.abs()), "{i}");
        }
    }

    #[test]
    fn entries_outside_the_cpu_table_are_named() {
        let called = ["dk_bf16_gemv_fused", "dk_prewarm_ck_int8", "dk_silu_bf16"];
        assert_eq!(unsupported_entries(called), vec!["dk_silu_bf16"]);
    }
}
