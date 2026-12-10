//! Exact attention: FlashAttention-style BF16/FP16 attention with grouped-query heads and
//! arbitrary strides, the FP32 and masked/biased SDPA kernels, single-token GQA decode and the
//! T5 relative-position bias (`kernels.cu`, `fa2/fa2_api.cu` and `vae3d_dit_te.cu`).
//!
//! Every exact attention entry point runs the tiled online-softmax kernel in `attn.comp`.
//! The vendor fast paths (cuDNN, TMA warp-specialized, SageAttention3, FP8 PV-skip and the
//! split-KV decode) report themselves unavailable, and their callers fall back to these
//! kernels. `dk_fa2_fwd` is served by the tiled kernel because UNet attention calls it with
//! no fallback and the strided-output attention dispatch reaches it first.

use super::shaders::{
    ATTN_DECODE, ATTN_MASKED_D128, ATTN_MASKED_D128_SCALAR, ATTN_T5_BIAS, ATTN_TILE_D128,
    ATTN_TILE_D128_SCALAR, ATTN_TILE_D256, ATTN_TILE_D256_SCALAR, ATTN_TILE_D64,
    ATTN_TILE_D64_SCALAR,
};
use super::{addr, elems, launch, rows, stream, DT_BF16, DT_F16, DT_F32};
use dinkster_hal::vulkan::{Kernel, Stream};
use std::ffi::c_void;

/// Largest head size of the tiled kernel (`DMAX` of `ATTN_TILE_D256`).
const MAX_HEAD_DIM: i32 = 256;
/// Largest head size of `dk_masked_biased_sdpa_bf16` and `dk_strided_sdpa_f32` (CUDA limit).
const MASKED_MAX_HEAD_DIM: i32 = 128;

// `flags` bits of `attn.comp` above the element type in bits 0-1.
const F_CAUSAL: i32 = 4;
const F_ROUND_P: i32 = 8;
const F_NATURAL: i32 = 16;
const F_PRESCALE: i32 = 32;
const F_MIN_ONE: i32 = 64;
const F_BIAS: i32 = 128;
const F_VALID: i32 = 256;
const F_VEC4: i32 = 512;

/// Multiply-adds of one attention dispatch. A long attention becomes several dispatches, each
/// submitted on its own, so no submission keeps the GPU busy near the 2 s Windows watchdog
/// (TDR) even on slow integrated GPUs: 2^34 is under 0.2 s at 100 GFLOP/s. Tests use a small
/// budget so that every attention test also checks the split.
const DISPATCH_FLOPS: u64 = if cfg!(test) { 1 << 22 } else { 1 << 34 };

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct TileArgs {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    qb: i64,
    kb: i64,
    vb: i64,
    ob: i64,
    qs: i32,
    ks: i32,
    vs: i32,
    os: i32,
    qh: i32,
    kh: i32,
    vh: i32,
    oh: i32,
    t0: i32,
    t1: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    ratio: i32,
    /// Head size in bits 0-15, `flags` above.
    hd_flags: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaskedArgs {
    q: u64,
    k: u64,
    v: u64,
    o: u64,
    bias: u64,
    valid: u64,
    qs: i64,
    ks: i64,
    vs: i64,
    t0: i32,
    t1: i32,
    s: i32,
    heads: i32,
    hd: i32,
    bias_heads: i32,
    flags: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct DecodeArgs {
    q: u64,
    kc: u64,
    vc: u64,
    kn: u64,
    vn: u64,
    pos: u64,
    o: u64,
    max_kv: i32,
    hq: i32,
    hkv: i32,
    hd: i32,
    flags: i32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct T5Args {
    rel: u64,
    out: u64,
    s: i32,
    heads: i32,
    buckets: i32,
    max_distance: i32,
}

/// A Q, K, V or output operand: device address and element strides per batch, row and head.
#[derive(Clone, Copy)]
struct Operand {
    p: u64,
    b: i64,
    s: i64,
    h: i64,
}

fn operand<T>(p: *const T, b: i64, s: i64, h: i64) -> Operand {
    Operand {
        p: addr(p),
        b,
        s,
        h,
    }
}

/// Tiled kernel for head size `hd` and its query rows per workgroup (`BR` in `attn.comp`):
/// the clustered-subgroup variant where the device has it, else the shared-memory one.
fn tile_kernel(s: &Stream, hd: i32) -> (&'static Kernel, u64) {
    let sg = s.shader_caps().subgroup_clustered;
    match hd {
        ..=64 => (if sg { &ATTN_TILE_D64 } else { &ATTN_TILE_D64_SCALAR }, 32),
        65..=128 => (if sg { &ATTN_TILE_D128 } else { &ATTN_TILE_D128_SCALAR }, 16),
        _ => (if sg { &ATTN_TILE_D256 } else { &ATTN_TILE_D256_SCALAR }, 8),
    }
}

/// `F_VEC4` when the head size, every stride and every address are multiples of 4 elements,
/// so `attn.comp` moves Q, K, V and the output as aligned 4-element vectors.
fn vec4_flag(dt: i32, hd: i32, ptrs: &[u64], strides: &[i64]) -> i32 {
    let vec_bytes = if dt == DT_F32 { 16 } else { 8 };
    let aligned = hd % 4 == 0
        && ptrs.iter().all(|p| p % vec_bytes == 0)
        && strides.iter().all(|x| x % 4 == 0);
    if aligned {
        F_VEC4
    } else {
        0
    }
}

/// Records `kernel` over `tiles` query tiles that cost `tile_flops` each, as consecutive
/// ranges `[t0, t1)` of at most `DISPATCH_FLOPS`; `args` builds the push constants of a range.
/// When there is more than one range, each is submitted as soon as it is recorded.
fn launch_tiles<T: bytemuck::Pod>(
    s: &Stream,
    kernel: &'static Kernel,
    tiles: i32,
    tile_flops: u64,
    args: impl Fn(i32, i32) -> T,
) {
    let per = (DISPATCH_FLOPS / tile_flops.max(1)).clamp(1, tiles as u64) as i32;
    let split = per < tiles;
    let mut t0 = 0;
    while t0 < tiles {
        let t1 = t0.saturating_add(per).min(tiles);
        launch(s, kernel, &args(t0, t1), rows((t1 - t0) as u64));
        if split {
            if let Err(e) = s.flush() {
                panic!("Vulkan kernel {} failed to submit: {e:#}", kernel.name);
            }
        }
        t0 = t1;
    }
}

/// Records the tiled kernel for positive sizes with `hq % hkv == 0` and `hd <= 256`. Returns
/// false, recording nothing, when a row or head stride does not fit the kernel's 32-bit fields.
#[allow(clippy::too_many_arguments)]
unsafe fn tiled(
    q: Operand,
    k: Operand,
    v: Operand,
    o: Operand,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    hd: i32,
    flags: i32,
    scale: f32,
    st: *mut c_void,
) -> bool {
    let narrow = |x: i64| i32::try_from(x).ok();
    let (Some(qs), Some(ks), Some(vs), Some(os), Some(qh), Some(kh), Some(vh), Some(oh)) = (
        narrow(q.s),
        narrow(k.s),
        narrow(v.s),
        narrow(o.s),
        narrow(q.h),
        narrow(k.h),
        narrow(v.h),
        narrow(o.h),
    ) else {
        return false;
    };
    let (kernel, br) = tile_kernel(stream(st), hd);
    let Ok(tiles) = i32::try_from(b as u64 * hq as u64 * (sq as u64).div_ceil(br)) else {
        return false;
    };
    let flags = flags
        | vec4_flag(
            flags & 3,
            hd,
            &[q.p, k.p, v.p, o.p],
            &[q.b, q.s, q.h, k.b, k.s, k.h, v.b, v.s, v.h, o.b, o.s, o.h],
        );
    let args = |t0, t1| TileArgs {
        q: q.p,
        k: k.p,
        v: v.p,
        o: o.p,
        qb: q.b,
        kb: k.b,
        vb: v.b,
        ob: o.b,
        qs,
        ks,
        vs,
        os,
        qh,
        kh,
        vh,
        oh,
        t0,
        t1,
        sq,
        skv,
        hq,
        ratio: hq / hkv,
        hd_flags: hd | flags << 16,
        scale,
    };
    let tile_flops = 4 * br * skv as u64 * hd as u64;
    launch_tiles(stream(st), kernel, tiles, tile_flops, args);
    true
}

/// FlashAttention numerics: scores in log2 units with scale `1/sqrt(hd) * log2(e)` and P
/// rounded to the element type before the P V product, as the tensor-core kernels do.
#[allow(clippy::too_many_arguments)]
unsafe fn flash(
    q: Operand,
    k: Operand,
    v: Operand,
    o: Operand,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    hd: i32,
    dt: i32,
    is_causal: i32,
    st: *mut c_void,
) -> bool {
    let causal = if is_causal != 0 { F_CAUSAL } else { 0 };
    let scale = 1.0f32 / (hd as f32).sqrt() * std::f32::consts::LOG2_E;
    tiled(
        q,
        k,
        v,
        o,
        b,
        sq,
        skv,
        hq,
        hkv,
        hd,
        dt | causal | F_ROUND_P,
        scale,
        st,
    )
}

/// `dk_flash_attn_*`: output `[B, Sq, Hq, D]` contiguous. 0 on success (also for empty
/// shapes, which write nothing), -1 for an unsupported head size or head grouping.
#[allow(clippy::too_many_arguments)]
unsafe fn flash_contiguous(
    q: *const c_void,
    q_stride_b: i64,
    q_stride_s: i64,
    k: *const c_void,
    k_stride_b: i64,
    k_stride_s: i64,
    v: *const c_void,
    v_stride_b: i64,
    v_stride_s: i64,
    out: *mut c_void,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    is_causal: i32,
    dt: i32,
    st: *mut c_void,
) -> i32 {
    if !(1..=MAX_HEAD_DIM).contains(&head_dim) {
        return -1;
    }
    if b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 {
        return 0;
    }
    if hkv <= 0 || hq % hkv != 0 {
        return -1;
    }
    let hd = head_dim as i64;
    let o_s = hq as i64 * hd;
    let ok = flash(
        operand(q, q_stride_b, q_stride_s, hd),
        operand(k, k_stride_b, k_stride_s, hd),
        operand(v, v_stride_b, v_stride_s, hd),
        operand(out, sq as i64 * o_s, o_s, hd),
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        dt,
        is_causal,
        st,
    );
    if ok {
        0
    } else {
        -1
    }
}

pub unsafe fn dk_flash_attn_bf16(
    q: *const c_void,
    q_stride_b: i64,
    q_stride_s: i64,
    k: *const c_void,
    k_stride_b: i64,
    k_stride_s: i64,
    v: *const c_void,
    v_stride_b: i64,
    v_stride_s: i64,
    out: *mut c_void,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    is_causal: i32,
    stream: *mut c_void,
) -> i32 {
    flash_contiguous(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b,
        sq, skv, hq, hkv, head_dim, is_causal, DT_BF16, stream,
    )
}

pub unsafe fn dk_flash_attn_f16(
    q: *const c_void,
    q_stride_b: i64,
    q_stride_s: i64,
    k: *const c_void,
    k_stride_b: i64,
    k_stride_s: i64,
    v: *const c_void,
    v_stride_b: i64,
    v_stride_s: i64,
    out: *mut c_void,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    is_causal: i32,
    stream: *mut c_void,
) -> i32 {
    flash_contiguous(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b,
        sq, skv, hq, hkv, head_dim, is_causal, DT_F16, stream,
    )
}

/// The CUTLASS FlashAttention-2 build flag; Vulkan builds have no CUTLASS.
pub unsafe fn dk_has_cute_fa2() -> bool {
    false
}

/// FlashAttention with Q/K/V/output strides per batch, row and head. False (recording
/// nothing) for empty shapes, `hq % hkv != 0`, head sizes outside `1..=256` and row or head
/// strides beyond 32 bits, like the CUDA version rejects shapes it does not support.
pub unsafe fn dk_fa2_fwd(
    q: *const c_void,
    q_stride_b: i64,
    q_stride_s: i64,
    q_stride_h: i64,
    k: *const c_void,
    k_stride_b: i64,
    k_stride_s: i64,
    k_stride_h: i64,
    v: *const c_void,
    v_stride_b: i64,
    v_stride_s: i64,
    v_stride_h: i64,
    out: *mut c_void,
    o_stride_b: i64,
    o_stride_s: i64,
    o_stride_h: i64,
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    is_bf16: i32,
    is_causal: i32,
    stream: *mut c_void,
) -> bool {
    if !(1..=MAX_HEAD_DIM).contains(&head_dim)
        || b <= 0
        || sq <= 0
        || skv <= 0
        || hq <= 0
        || hkv <= 0
        || hq % hkv != 0
    {
        return false;
    }
    flash(
        operand(q, q_stride_b, q_stride_s, q_stride_h),
        operand(k, k_stride_b, k_stride_s, k_stride_h),
        operand(v, v_stride_b, v_stride_s, v_stride_h),
        operand(out, o_stride_b, o_stride_s, o_stride_h),
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        if is_bf16 != 0 { DT_BF16 } else { DT_F16 },
        is_causal,
        stream,
    )
}

/// FP32 attention over `[B, H, S, Dh]` tensors with scale `1/sqrt(Dh)`; causal keeps keys
/// `0..=row`. Head sizes above 256 are not supported (the CUDA kernel accumulates at most
/// 256 output columns).
pub unsafe fn dk_sdpa_f32(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    b: i32,
    h: i32,
    s: i32,
    dh: i32,
    is_causal: i32,
    stream: *mut c_void,
) {
    if b <= 0 || h <= 0 || s <= 0 || dh <= 0 {
        return;
    }
    assert!(
        dh <= MAX_HEAD_DIM,
        "dk_sdpa_f32: head_dim {dh} exceeds {MAX_HEAD_DIM}"
    );
    let (sd, hs) = (dh as i64, s as i64 * dh as i64);
    let bs = h as i64 * hs;
    let causal = if is_causal != 0 { F_CAUSAL } else { 0 };
    let ok = tiled(
        operand(q, bs, sd, hs),
        operand(k, bs, sd, hs),
        operand(v, bs, sd, hs),
        operand(out, bs, sd, hs),
        b,
        s,
        s,
        h,
        h,
        dh,
        DT_F32 | causal | F_NATURAL,
        1.0 / (dh as f32).sqrt(),
        stream,
    );
    assert!(ok, "dk_sdpa_f32: per-head stride {hs} exceeds 32 bits");
}

/// Shared body of the `[B, S, row stride]` SDPA kernels: Q pre-multiplied by `scale`, natural
/// exponent, at least key 0 attended even when every key is masked, contiguous output
/// `[B, S, heads * head_dim]`. Head sizes above 128 record nothing, as in CUDA.
#[allow(clippy::too_many_arguments)]
unsafe fn masked(
    q: u64,
    qs: i64,
    k: u64,
    ks: i64,
    v: u64,
    vs: i64,
    out: u64,
    bias: u64,
    bias_heads: i32,
    valid: u64,
    b: i32,
    s: i32,
    heads: i32,
    hd: i32,
    scale: f32,
    is_causal: i32,
    dt: i32,
    st: *mut c_void,
) {
    if b <= 0 || s <= 0 || heads <= 0 || hd <= 0 || hd > MASKED_MAX_HEAD_DIM {
        return;
    }
    let s_ref = stream(st);
    let mut flags = dt | F_NATURAL | F_PRESCALE | F_MIN_ONE;
    if is_causal != 0 {
        flags |= F_CAUSAL;
    }
    if bias != 0 && bias_heads > 0 {
        flags |= F_BIAS;
    }
    if valid != 0 {
        flags |= F_VALID;
    }
    let row = heads as i64 * hd as i64;
    flags |= vec4_flag(dt, hd, &[q, k, v, out], &[qs, ks, vs, row]);
    let kernel = if s_ref.shader_caps().subgroup_clustered {
        &ATTN_MASKED_D128
    } else {
        &ATTN_MASKED_D128_SCALAR
    };
    // The masked kernels handle 16 query rows per workgroup.
    let tiles = i32::try_from(b as u64 * heads as u64 * (s as u64).div_ceil(16))
        .expect("attention query tiles exceed 32 bits");
    let args = |t0, t1| MaskedArgs {
        q,
        k,
        v,
        o: out,
        bias: s_ref.or_null_page(bias),
        valid: s_ref.or_null_page(valid),
        qs,
        ks,
        vs,
        t0,
        t1,
        s,
        heads,
        hd,
        bias_heads,
        flags,
        scale,
    };
    launch_tiles(s_ref, kernel, tiles, 4 * 16 * s as u64 * hd as u64, args);
}

/// BF16 attention for CLIP/T5 encoders over `[B, S, q_s_stride]` rows (head `h` at column
/// `h * head_dim`) with an optional FP32 bias `[bias_heads, S, S]` (`bias_heads == 1`
/// broadcasts) and optional per-batch valid key counts.
pub unsafe fn dk_masked_biased_sdpa_bf16(
    q_bf16: *const c_void,
    q_s_stride: i64,
    k_bf16: *const c_void,
    k_s_stride: i64,
    v_bf16: *const c_void,
    v_s_stride: i64,
    bias_f32: *const f32,
    bias_heads: i32,
    valid_lens_dev: *const i32,
    out_bf16: *mut c_void,
    b_count: i32,
    s_len: i32,
    heads: i32,
    head_dim: i32,
    sm_scale: f32,
    is_causal: i32,
    stream: *mut c_void,
) {
    masked(
        addr(q_bf16),
        q_s_stride,
        addr(k_bf16),
        k_s_stride,
        addr(v_bf16),
        v_s_stride,
        addr(out_bf16),
        addr(bias_f32),
        bias_heads,
        addr(valid_lens_dev),
        b_count,
        s_len,
        heads,
        head_dim,
        sm_scale,
        is_causal,
        DT_BF16,
        stream,
    );
}

/// FP32 attention over `[B, S, q_s_stride]` rows, output `[B, S, heads * head_dim]`.
pub unsafe fn dk_strided_sdpa_f32(
    q: *const f32,
    q_s_stride: i64,
    k: *const f32,
    k_s_stride: i64,
    v: *const f32,
    v_s_stride: i64,
    out: *mut f32,
    b_count: i32,
    s_len: i32,
    heads: i32,
    head_dim: i32,
    sm_scale: f32,
    is_causal: i32,
    stream: *mut c_void,
) {
    masked(
        addr(q),
        q_s_stride,
        addr(k),
        k_s_stride,
        addr(v),
        v_s_stride,
        addr(out),
        0,
        0,
        0,
        b_count,
        s_len,
        heads,
        head_dim,
        sm_scale,
        is_causal,
        DT_F32,
        stream,
    );
}

/// Expands the T5 bucket table `[num_buckets, heads]` into the bias `[heads, S, S]`
/// (bidirectional buckets: half for keys after the query, logarithmic past `num_buckets / 4`).
pub unsafe fn dk_t5_rel_pos_bias_f32(
    rel_table_f32: *const f32,
    out_bias_f32: *mut f32,
    s_len: i32,
    heads: i32,
    num_buckets: i32,
    max_distance: i32,
    stream: *mut c_void,
) {
    if s_len <= 0 || heads <= 0 {
        return;
    }
    let args = T5Args {
        rel: addr(rel_table_f32),
        out: addr(out_bias_f32),
        s: s_len,
        heads,
        buckets: num_buckets,
        max_distance,
    };
    let total = heads as u64 * s_len as u64 * s_len as u64;
    launch(super::stream(stream), &ATTN_T5_BIAS, &args, elems(total));
}

/// One-token BF16 GQA decode for batch 1: when `k_new`/`v_new` are given they are written to
/// cache row `*cache_pos_dev` (clamped to the cache) and attention covers rows `0..=pos`,
/// otherwise rows `0..pos`. Caches are `[max_kv_len, hkv, head_dim]`, `q`/`out` `[hq, head_dim]`.
/// Every head reads row `pos` from `k_new`/`v_new` directly, so heads sharing a KV head do not
/// race with the cache write. Head sizes up to 256 are supported (CUDA covers 128).
pub unsafe fn dk_gqa_decode_fallback_bf16(
    q: *const c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    k_new: *const c_void,
    v_new: *const c_void,
    cache_pos_dev: *const i32,
    out: *mut c_void,
    max_kv_len: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    stream: *mut c_void,
) {
    if hq <= 0 {
        return;
    }
    assert!(
        hkv > 0 && hq % hkv == 0 && (1..=MAX_HEAD_DIM).contains(&head_dim) && max_kv_len > 0,
        "dk_gqa_decode_fallback_bf16: unsupported hq={hq} hkv={hkv} head_dim={head_dim} \
         max_kv_len={max_kv_len}"
    );
    let s = super::stream(stream);
    let mut flags = 0;
    if !k_new.is_null() {
        flags |= 1;
        if !v_new.is_null() {
            flags |= 2;
        }
    }
    let args = DecodeArgs {
        q: addr(q),
        kc: addr(k_cache),
        vc: addr(v_cache),
        kn: s.or_null_page(addr(k_new)),
        vn: s.or_null_page(addr(v_new)),
        pos: addr(cache_pos_dev),
        o: addr(out),
        max_kv: max_kv_len,
        hq,
        hkv,
        hd: head_dim,
        flags,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };
    launch(s, &ATTN_DECODE, &args, rows(hq as u64));
}

/// Scratch bytes of the split-KV decode (LSE and output accumulators for up to 128 splits),
/// the same formula as CUDA so callers size their workspaces identically.
pub unsafe fn dk_fa2_splitkv_scratch_bytes(
    b: i32,
    hq: i32,
    head_dim: i32,
    max_splits: i32,
) -> usize {
    let splits = max_splits.clamp(1, 128) as usize;
    let elems = splits * b.max(1) as usize * hq.max(1) as usize;
    let lse_bytes = (elems * 4 + 255) & !255;
    let o_bytes = (elems * head_dim.max(1) as usize * 4 + 255) & !255;
    lse_bytes + o_bytes
}

/// Unavailable on Vulkan: decode callers fall back to `dk_gqa_decode_fallback_bf16`.
pub unsafe fn dk_fa2_splitkv_decode(
    _q: *const c_void,
    _k_cache: *mut c_void,
    _v_cache: *mut c_void,
    _kv_stride_b: i64,
    _kv_stride_s: i64,
    _kv_stride_h: i64,
    _k_new: *const c_void,
    _v_new: *const c_void,
    _knew_stride_b: i64,
    _knew_stride_s: i64,
    _knew_stride_h: i64,
    _cache_pos_dev: *const i32,
    _out: *mut c_void,
    _splitkv_scratch: *mut c_void,
    _b: i32,
    _max_kv_len: i32,
    _hq: i32,
    _hkv: i32,
    _head_dim: i32,
    _num_splits_override: i32,
    _is_bf16: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// Unavailable on Vulkan (no cuDNN): attention dispatch falls back to the exact kernels.
pub unsafe fn dk_cudnn_sdpa_fwd(
    _q: *const c_void,
    _q_stride_b: i64,
    _q_stride_s: i64,
    _q_stride_h: i64,
    _k: *const c_void,
    _k_stride_b: i64,
    _k_stride_s: i64,
    _k_stride_h: i64,
    _v: *const c_void,
    _v_stride_b: i64,
    _v_stride_s: i64,
    _v_stride_h: i64,
    _out: *mut c_void,
    _o_stride_b: i64,
    _o_stride_s: i64,
    _o_stride_h: i64,
    _explicit_ws: *mut c_void,
    _explicit_ws_bytes: usize,
    _b: i32,
    _sq: i32,
    _skv: i32,
    _hq: i32,
    _hkv: i32,
    _head_dim: i32,
    _is_bf16: i32,
    _is_causal: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// Unavailable on Vulkan (Hopper TMA kernel): attention dispatch falls back to the exact kernels.
pub unsafe fn dk_fa_tma_ws_fwd(
    _q: *const c_void,
    _q_stride_b: i64,
    _q_stride_s: i64,
    _q_stride_h: i64,
    _k: *const c_void,
    _k_stride_b: i64,
    _k_stride_s: i64,
    _k_stride_h: i64,
    _v: *const c_void,
    _v_stride_b: i64,
    _v_stride_s: i64,
    _v_stride_h: i64,
    _out: *mut c_void,
    _o_stride_b: i64,
    _o_stride_s: i64,
    _o_stride_h: i64,
    _b: i32,
    _sq: i32,
    _skv: i32,
    _hq: i32,
    _hkv: i32,
    _head_dim: i32,
    _is_bf16: i32,
    _is_causal: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// Unavailable on Vulkan (NVFP4 tensor cores): attention dispatch falls back to exact kernels.
pub unsafe fn dk_sage3_nvfp4_attn_fwd(
    _q: *const c_void,
    _q_stride_b: i64,
    _q_stride_s: i64,
    _q_stride_h: i64,
    _k: *const c_void,
    _k_stride_b: i64,
    _k_stride_s: i64,
    _k_stride_h: i64,
    _v: *const c_void,
    _v_stride_b: i64,
    _v_stride_s: i64,
    _v_stride_h: i64,
    _out: *mut c_void,
    _o_stride_b: i64,
    _o_stride_s: i64,
    _o_stride_h: i64,
    _scratch: *mut c_void,
    _scratch_bytes: usize,
    _b: i32,
    _sq: i32,
    _skv: i32,
    _hq: i32,
    _hkv: i32,
    _head_dim: i32,
    _is_bf16: i32,
    _is_causal: i32,
    _per_block_mean: i32,
    _stream: *mut c_void,
) -> bool {
    false
}

/// Unavailable on Vulkan (FP8 tensor cores): callers fall back to exact FlashAttention.
pub unsafe fn dk_fp8_pvskip_attn_bf16(
    _q: *const c_void,
    _q_stride_b: i64,
    _q_stride_s: i64,
    _q_stride_h: i64,
    _k: *const c_void,
    _k_stride_b: i64,
    _k_stride_s: i64,
    _k_stride_h: i64,
    _v: *const c_void,
    _v_stride_b: i64,
    _v_stride_s: i64,
    _v_stride_h: i64,
    _out: *mut c_void,
    _o_stride_b: i64,
    _o_stride_s: i64,
    _o_stride_h: i64,
    _k_fp8_scratch: *mut c_void,
    _k_fp8_scratch_bytes: usize,
    _b: i32,
    _sq: i32,
    _skv: i32,
    _hq: i32,
    _hkv: i32,
    _head_dim: i32,
    _is_causal: i32,
    _pv_skip_eps: f32,
    _skipped_tiles_out: *mut u64,
    _total_tiles_out: *mut u64,
    _stream: *mut c_void,
) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;

    /// FP64 softmax attention of one query row over `keys`; zeros when no key is attended.
    fn attend(
        keys: impl Iterator<Item = usize>,
        score: impl Fn(usize) -> f64,
        value: impl Fn(usize, usize) -> f64,
        hd: usize,
    ) -> Vec<f32> {
        let keys: Vec<usize> = keys.collect();
        let s: Vec<f64> = keys.iter().map(|&j| score(j)).collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let w: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = w.iter().sum();
        (0..hd)
            .map(|d| {
                let acc: f64 = keys.iter().zip(&w).map(|(&j, p)| p * value(j, d)).sum();
                if l > 0.0 {
                    (acc / l) as f32
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Strided `[b, row, head, d]` view of host values.
    struct View<'a> {
        x: &'a [f32],
        b: usize,
        s: usize,
        h: usize,
    }

    impl View<'_> {
        fn at(&self, b: usize, row: usize, head: usize, d: usize) -> f64 {
            self.x[b * self.b + row * self.s + head * self.h + d] as f64
        }
    }

    /// FlashAttention against FP64 for both element types, head sizes on both sides of each
    /// tile variant, GQA, sq above and below skv, causal (bottom-right aligned, so the first
    /// sq - skv rows of a causal sq > skv call attend nothing) and padded strides. The
    /// contiguous-output entry point, `dk_fa2_fwd` with a head-major padded output and
    /// batch-broadcast K/V (batch stride 0), and the Vulkan dispatch table's strided-output
    /// attention with padded output rows are checked, including untouched gaps.
    #[test]
    fn flash_attention_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let (b, hq, hkv) = (2usize, 6usize, 2usize);
        let mut seed = 10;
        for dt in [DT_BF16, DT_F16] {
            let tol = if dt == DT_BF16 { 3e-3 } else { 4e-4 };
            for hd in [30usize, 64, 96, 128, 256] {
                for (sq, skv) in [(37usize, 83usize), (50, 20)] {
                    for causal in [false, true] {
                        seed += 1;
                        let q_row = hq * hd + 8;
                        let q_b = sq * q_row + 16;
                        let kv_row = 2 * hkv * hd + 4;
                        let qx = round(&values(b * q_b, seed, 2.0), dt);
                        let kvx = round(&values(b * skv * kv_row, seed + 500, 1.5), dt);
                        let pq = dev.upload(&qx, dt);
                        let pkv = dev.upload(&kvx, dt);
                        let pv = pkv + (hkv * hd * size(dt)) as u64;
                        let q = View {
                            x: &qx,
                            b: q_b,
                            s: q_row,
                            h: hd,
                        };
                        let k = View {
                            x: &kvx,
                            b: skv * kv_row,
                            s: kv_row,
                            h: hd,
                        };
                        let v = View {
                            x: &kvx[hkv * hd..],
                            b: skv * kv_row,
                            s: kv_row,
                            h: hd,
                        };
                        let scale = 1.0 / (hd as f64).sqrt();
                        let reference = |bi: usize, kb: usize, row: usize, h: usize| {
                            let hk = h / (hq / hkv);
                            let lim = if causal {
                                (row + skv + 1).saturating_sub(sq)
                            } else {
                                skv
                            };
                            attend(
                                0..lim.min(skv),
                                |j| {
                                    (0..hd)
                                        .map(|d| q.at(bi, row, h, d) * k.at(kb, j, hk, d))
                                        .sum::<f64>()
                                        * scale
                                },
                                |j, d| v.at(kb, j, hk, d),
                                hd,
                            )
                        };
                        let ctx = format!("dt {dt} hd {hd} sq {sq} skv {skv} causal {causal}");

                        let n_out = b * sq * hq * hd;
                        let po = dev.alloc(n_out * size(dt));
                        let f = if dt == DT_BF16 {
                            dk_flash_attn_bf16
                        } else {
                            dk_flash_attn_f16
                        };
                        let rc = unsafe {
                            f(
                                pq as _,
                                q_b as i64,
                                q_row as i64,
                                pkv as _,
                                (skv * kv_row) as i64,
                                kv_row as i64,
                                pv as _,
                                (skv * kv_row) as i64,
                                kv_row as i64,
                                po as _,
                                b as i32,
                                sq as i32,
                                skv as i32,
                                hq as i32,
                                hkv as i32,
                                hd as i32,
                                causal as i32,
                                dev.stream(),
                            )
                        };
                        assert_eq!(rc, 0, "{ctx}");
                        let got = dev.download(po, n_out, dt);
                        for bi in 0..b {
                            for row in 0..sq {
                                for h in 0..hq {
                                    let at = ((bi * sq + row) * hq + h) * hd;
                                    let want = reference(bi, bi, row, h);
                                    assert_close(&got[at..at + hd], &want, dt, tol);
                                }
                            }
                        }

                        // Head-major output [b, h, sq, hd] with row and batch padding.
                        let (o_s, o_h) = (hd + 3, sq * (hd + 3) + 5);
                        let o_b = hq * o_h + 7;
                        let sentinel = vec![7.0f32; b * o_b];
                        let po2 = dev.upload(&sentinel, dt);
                        let ok = unsafe {
                            dk_fa2_fwd(
                                pq as _,
                                q_b as i64,
                                q_row as i64,
                                hd as i64,
                                pkv as _,
                                0,
                                kv_row as i64,
                                hd as i64,
                                pv as _,
                                0,
                                kv_row as i64,
                                hd as i64,
                                po2 as _,
                                o_b as i64,
                                o_s as i64,
                                o_h as i64,
                                b as i32,
                                sq as i32,
                                skv as i32,
                                hq as i32,
                                hkv as i32,
                                hd as i32,
                                (dt == DT_BF16) as i32,
                                causal as i32,
                                dev.stream(),
                            )
                        };
                        assert!(ok, "{ctx}");
                        let got = dev.download(po2, b * o_b, dt);
                        let mut want_all = sentinel.clone();
                        for bi in 0..b {
                            for row in 0..sq {
                                for h in 0..hq {
                                    let at = bi * o_b + h * o_h + row * o_s;
                                    want_all[at..at + hd]
                                        .copy_from_slice(&reference(bi, 0, row, h));
                                }
                            }
                        }
                        assert_close(&got, &want_all, dt, tol);

                        // Padded output rows through the policy dispatch, which reaches the
                        // tiled kernel through `dk_fa2_fwd`.
                        let (o_s, o_b) = (hq * hd + 6, sq * (hq * hd + 6) + 3);
                        let po3 = dev.upload(&vec![7.0f32; b * o_b], dt);
                        let table = &crate::dispatch::VULKAN_KERNEL_DISPATCH;
                        let f = if dt == DT_BF16 {
                            table.flash_attn_bf16_strided
                        } else {
                            table.flash_attn_f16_strided
                        };
                        unsafe {
                            f(
                                pq as _,
                                q_b,
                                q_row,
                                pkv as _,
                                0,
                                kv_row,
                                pv as _,
                                0,
                                kv_row,
                                po3 as _,
                                o_b,
                                o_s,
                                b,
                                sq,
                                skv,
                                hq,
                                hkv,
                                hd,
                                causal,
                                dev.stream(),
                            )
                        }
                        .expect("strided-output attention");
                        let got = dev.download(po3, b * o_b, dt);
                        let mut want_all = vec![7.0f32; b * o_b];
                        for bi in 0..b {
                            for row in 0..sq {
                                for h in 0..hq {
                                    let at = bi * o_b + row * o_s + h * hd;
                                    want_all[at..at + hd]
                                        .copy_from_slice(&reference(bi, 0, row, h));
                                }
                            }
                        }
                        assert_close(&got, &want_all, dt, tol);
                    }
                }
            }
        }

        // Unsupported shapes: CUDA return codes, nothing recorded.
        let p = dev.alloc(4096) as *mut c_void;
        let call = |hq: i32, hkv: i32, hd: i32, b: i32| unsafe {
            let rc = dk_flash_attn_bf16(
                p,
                0,
                0,
                p,
                0,
                0,
                p,
                0,
                0,
                p,
                b,
                4,
                4,
                hq,
                hkv,
                hd,
                0,
                dev.stream(),
            );
            let ok = dk_fa2_fwd(
                p,
                0,
                0,
                0,
                p,
                0,
                0,
                0,
                p,
                0,
                0,
                0,
                p,
                0,
                0,
                0,
                b,
                4,
                4,
                hq,
                hkv,
                hd,
                1,
                0,
                dev.stream(),
            );
            (rc, ok)
        };
        assert_eq!(call(4, 2, 264, 1), (-1, false));
        assert_eq!(call(6, 4, 64, 1), (-1, false));
        assert_eq!(call(4, 2, 64, 0), (0, false));
    }

    /// `dk_sdpa_f32` over `[B, H, S, Dh]` (head sizes 80 and 256) and `dk_strided_sdpa_f32`
    /// over packed QKV rows match FP64, causal and not; head sizes above 128 leave the
    /// strided output untouched, as in CUDA.
    /// A long sequence (many key tiles in the online softmax, a ragged last query tile and
    /// many separately submitted dispatches) against FP64 on a sample of rows.
    #[test]
    fn long_sequence_attention_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let (hq, hkv, hd, s) = (2usize, 1usize, 128usize, 1500usize);
        let q = round(&values(s * hq * hd, 91, 2.0), DT_BF16);
        let kv = round(&values(2 * s * hkv * hd, 92, 1.5), DT_BF16);
        let (pq, pkv) = (dev.upload(&q, DT_BF16), dev.upload(&kv, DT_BF16));
        let pv = pkv + (s * hkv * hd * 2) as u64;
        let scale = 1.0 / (hd as f64).sqrt();
        for causal in [false, true] {
            let po = dev.alloc(s * hq * hd * 2);
            let rc = unsafe {
                dk_flash_attn_bf16(
                    pq as _,
                    (s * hq * hd) as i64,
                    (hq * hd) as i64,
                    pkv as _,
                    (s * hkv * hd) as i64,
                    (hkv * hd) as i64,
                    pv as _,
                    (s * hkv * hd) as i64,
                    (hkv * hd) as i64,
                    po as _,
                    1,
                    s as i32,
                    s as i32,
                    hq as i32,
                    hkv as i32,
                    hd as i32,
                    causal as i32,
                    dev.stream(),
                )
            };
            assert_eq!(rc, 0);
            let got = dev.download(po, s * hq * hd, DT_BF16);
            let rows = (0..s).step_by(37).chain(s - 3..s);
            for row in rows {
                for h in 0..hq {
                    let want = attend(
                        0..if causal { row + 1 } else { s },
                        |j| {
                            (0..hd)
                                .map(|d| {
                                    q[(row * hq + h) * hd + d] as f64 * kv[j * hd + d] as f64
                                })
                                .sum::<f64>()
                                * scale
                        },
                        |j, d| kv[(s + j) * hd + d] as f64,
                        hd,
                    );
                    let at = (row * hq + h) * hd;
                    assert_close(&got[at..at + hd], &want, DT_BF16, 3e-3);
                }
            }
        }
    }

    #[test]
    fn fp32_sdpa_matches_reference() {
        let Some(dev) = Dev::open() else { return };
        let (b, h, s) = (2usize, 3usize, 45usize);
        for dh in [80usize, 256] {
            for causal in [false, true] {
                let n = b * h * s * dh;
                let (q, k, v) = (values(n, 31, 2.0), values(n, 32, 2.0), values(n, 33, 1.0));
                let (pq, pk, pv) = (
                    dev.upload(&q, DT_F32),
                    dev.upload(&k, DT_F32),
                    dev.upload(&v, DT_F32),
                );
                let po = dev.alloc(n * 4);
                unsafe {
                    dk_sdpa_f32(
                        pq as _,
                        pk as _,
                        pv as _,
                        po as _,
                        b as i32,
                        h as i32,
                        s as i32,
                        dh as i32,
                        causal as i32,
                        dev.stream(),
                    )
                };
                let got = dev.download(po, n, DT_F32);
                let scale = 1.0 / (dh as f64).sqrt();
                for bh in 0..b * h {
                    for row in 0..s {
                        let base = bh * s * dh;
                        let want = attend(
                            0..if causal { row + 1 } else { s },
                            |j| {
                                (0..dh)
                                    .map(|d| {
                                        q[base + row * dh + d] as f64 * k[base + j * dh + d] as f64
                                    })
                                    .sum::<f64>()
                                    * scale
                            },
                            |j, d| v[base + j * dh + d] as f64,
                            dh,
                        );
                        let at = base + row * dh;
                        assert_close(&got[at..at + dh], &want, DT_F32, 2e-5);
                    }
                }
            }
        }

        let (b, s, heads) = (2usize, 29usize, 3usize);
        for hd in [72usize, 136] {
            for causal in [false, true] {
                let row = 3 * heads * hd + 5;
                let x = values(b * s * row, 40 + hd as u64, 2.0);
                let px = dev.upload(&x, DT_F32);
                let el = |off: usize| px + (off * 4) as u64;
                let n_out = b * s * heads * hd;
                let po = dev.upload(&vec![5.0f32; n_out], DT_F32);
                let sm_scale = 0.3f32;
                unsafe {
                    dk_strided_sdpa_f32(
                        px as _,
                        row as i64,
                        el(heads * hd) as _,
                        row as i64,
                        el(2 * heads * hd) as _,
                        row as i64,
                        po as _,
                        b as i32,
                        s as i32,
                        heads as i32,
                        hd as i32,
                        sm_scale,
                        causal as i32,
                        dev.stream(),
                    )
                };
                let got = dev.download(po, n_out, DT_F32);
                if hd > 128 {
                    assert!(got.iter().all(|&g| g == 5.0));
                    continue;
                }
                let at = |bi: usize, r: usize, part: usize, h: usize, d: usize| {
                    x[(bi * s + r) * row + part * heads * hd + h * hd + d] as f64
                };
                for bi in 0..b {
                    for r in 0..s {
                        for h in 0..heads {
                            let want = attend(
                                0..if causal { r + 1 } else { s },
                                |j| {
                                    (0..hd)
                                        .map(|d| at(bi, r, 0, h, d) * at(bi, j, 1, h, d))
                                        .sum::<f64>()
                                        * sm_scale as f64
                                },
                                |j, d| at(bi, j, 2, h, d),
                                hd,
                            );
                            let o = ((bi * s + r) * heads + h) * hd;
                            assert_close(&got[o..o + hd], &want, DT_F32, 2e-5);
                        }
                    }
                }
            }
        }
    }

    fn t5_bucket(rel: i64, buckets: i64, max_distance: i64) -> usize {
        let half = buckets / 2;
        let exact = half / 2;
        let base = if rel > 0 { half } else { 0 };
        let dist = rel.abs();
        if dist < exact {
            return (base + dist) as usize;
        }
        // The nudge keeps ratios that are integers in exact arithmetic (log(4) / log(16) * 8)
        // from truncating one bucket low through FP64 rounding.
        let ratio = (dist as f64 / exact as f64).ln() / (max_distance as f64 / exact as f64).ln();
        let scaled = (ratio * (half - exact) as f64 + 1e-9) as i64;
        (base + (exact + scaled).min(half - 1)) as usize
    }

    /// The T5 bias matches the bucket formula on both sides of `max_distance`, and the
    /// masked/biased BF16 SDPA matches FP64 with a per-head bias and valid key counts
    /// (including a batch with no valid key, which attends to key 0 only), a broadcast
    /// bias with causal masking over packed QKV rows, and no bias at all.
    #[test]
    fn masked_biased_sdpa_and_t5_bias_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let (s, heads, buckets, max_distance) = (150usize, 3usize, 32, 128);
        let table = values(buckets as usize * heads, 50, 3.0);
        let pt = dev.upload(&table, DT_F32);
        let pb = dev.alloc(heads * s * s * 4);
        unsafe {
            dk_t5_rel_pos_bias_f32(
                pt as _,
                pb as _,
                s as i32,
                heads as i32,
                buckets,
                max_distance,
                dev.stream(),
            )
        };
        let got = dev.download(pb, heads * s * s, DT_F32);
        for h in 0..heads {
            for qi in 0..s {
                for ki in 0..s {
                    let bucket =
                        t5_bucket(ki as i64 - qi as i64, buckets as i64, max_distance as i64);
                    assert_eq!(
                        got[(h * s + qi) * s + ki],
                        table[bucket * heads + h],
                        "h {h} q {qi} k {ki}"
                    );
                }
            }
        }

        let (b, s, heads) = (3usize, 37usize, 2usize);
        let valid = [37i32, 20, 0];
        let pvalid = dev.upload_i32(&valid);
        // (head size, causal, bias heads (0 = none), valid lengths, scale)
        let cases = [
            (64usize, false, heads, true, 1.0f32),
            (120, true, 1, false, 1.0 / 120f32.sqrt()),
            (48, true, 0, true, 0.2),
        ];
        for (hd, causal, bias_heads, use_valid, scale) in cases {
            // 4-element aligned rows take the vector loads, the others the scalar ones.
            let row = 3 * heads * hd + if causal { 2 } else { 4 };
            let x = round(&values(b * s * row, 60 + hd as u64, 2.0), DT_BF16);
            let px = dev.upload(&x, DT_BF16);
            let el = |off: usize| px + (off * 2) as u64;
            let bias = values(bias_heads.max(1) * s * s, 70, 2.0);
            let pbias = if bias_heads > 0 {
                dev.upload(&bias, DT_F32)
            } else {
                0
            };
            let n_out = b * s * heads * hd;
            let po = dev.alloc(n_out * 2);
            unsafe {
                dk_masked_biased_sdpa_bf16(
                    px as _,
                    row as i64,
                    el(heads * hd) as _,
                    row as i64,
                    el(2 * heads * hd) as _,
                    row as i64,
                    pbias as _,
                    bias_heads as i32,
                    if use_valid {
                        pvalid as _
                    } else {
                        std::ptr::null()
                    },
                    po as _,
                    b as i32,
                    s as i32,
                    heads as i32,
                    hd as i32,
                    scale,
                    causal as i32,
                    dev.stream(),
                )
            };
            let got = dev.download(po, n_out, DT_BF16);
            let at = |bi: usize, r: usize, part: usize, h: usize, d: usize| {
                x[(bi * s + r) * row + part * heads * hd + h * hd + d] as f64
            };
            for bi in 0..b {
                for r in 0..s {
                    let mut lim = s as i32;
                    if use_valid {
                        lim = lim.min(valid[bi]);
                    }
                    if causal {
                        lim = lim.min(r as i32 + 1);
                    }
                    for h in 0..heads {
                        let bh = if bias_heads == 1 { 0 } else { h };
                        let want = attend(
                            0..lim.max(1) as usize,
                            |j| {
                                let dot: f64 = (0..hd)
                                    .map(|d| at(bi, r, 0, h, d) * at(bi, j, 1, h, d))
                                    .sum();
                                let bv = if bias_heads > 0 {
                                    bias[(bh * s + r) * s + j] as f64
                                } else {
                                    0.0
                                };
                                dot * scale as f64 + bv
                            },
                            |j, d| at(bi, j, 2, h, d),
                            hd,
                        );
                        let o = ((bi * s + r) * heads + h) * hd;
                        assert_close(&got[o..o + hd], &want, DT_BF16, 1e-4);
                    }
                }
            }
        }
    }

    /// GQA decode appends k_new/v_new at the device position (other cache rows untouched)
    /// and attends rows 0..=pos with every query head of a group; without k_new it attends
    /// rows 0..pos with the position clamped into the cache. The vendor probes report
    /// unavailable and the split-KV scratch size follows the CUDA formula.
    #[test]
    fn gqa_decode_and_probes() {
        let Some(dev) = Dev::open() else { return };
        let (hq, hkv, max_kv) = (8usize, 2usize, 40usize);
        for (hd, pos, append) in [(128usize, 23i32, true), (256, 100, false)] {
            let kvw = hkv * hd;
            let kc = round(&values(max_kv * kvw, 80 + hd as u64, 2.0), DT_BF16);
            let vc = round(&values(max_kv * kvw, 81, 1.0), DT_BF16);
            let kn = round(&values(kvw, 82, 2.0), DT_BF16);
            let vn = round(&values(kvw, 83, 1.0), DT_BF16);
            let q = round(&values(hq * hd, 84, 2.0), DT_BF16);
            let (pkc, pvc) = (dev.upload(&kc, DT_BF16), dev.upload(&vc, DT_BF16));
            let (pkn, pvn) = (dev.upload(&kn, DT_BF16), dev.upload(&vn, DT_BF16));
            let pq = dev.upload(&q, DT_BF16);
            let ppos = dev.upload_i32(&[pos]);
            let po = dev.alloc(hq * hd * 2);
            let null = std::ptr::null();
            unsafe {
                dk_gqa_decode_fallback_bf16(
                    pq as _,
                    pkc as _,
                    pvc as _,
                    if append { pkn as _ } else { null },
                    if append { pvn as _ } else { null },
                    ppos as _,
                    po as _,
                    max_kv as i32,
                    hq as i32,
                    hkv as i32,
                    hd as i32,
                    dev.stream(),
                )
            };
            let pos = pos.clamp(0, max_kv as i32 - 1) as usize;
            let (mut kw, mut vw) = (kc.clone(), vc.clone());
            if append {
                kw[pos * kvw..(pos + 1) * kvw].copy_from_slice(&kn);
                vw[pos * kvw..(pos + 1) * kvw].copy_from_slice(&vn);
            }
            assert_eq!(dev.download(pkc, max_kv * kvw, DT_BF16), kw);
            assert_eq!(dev.download(pvc, max_kv * kvw, DT_BF16), vw);
            let got = dev.download(po, hq * hd, DT_BF16);
            let scale = 1.0 / (hd as f64).sqrt();
            for h in 0..hq {
                let hk = h / (hq / hkv);
                let want = attend(
                    0..if append { pos + 1 } else { pos },
                    |t| {
                        (0..hd)
                            .map(|d| q[h * hd + d] as f64 * kw[t * kvw + hk * hd + d] as f64)
                            .sum::<f64>()
                            * scale
                    },
                    |t, d| vw[t * kvw + hk * hd + d] as f64,
                    hd,
                );
                assert_close(&got[h * hd..(h + 1) * hd], &want, DT_BF16, 1e-4);
            }
        }

        let p = std::ptr::null_mut::<c_void>();
        unsafe {
            assert!(!dk_has_cute_fa2());
            assert!(!dk_fa2_splitkv_decode(
                p,
                p,
                p,
                0,
                0,
                0,
                p,
                p,
                0,
                0,
                0,
                std::ptr::null(),
                p,
                p,
                1,
                64,
                8,
                2,
                128,
                0,
                1,
                p
            ));
            assert!(!dk_cudnn_sdpa_fwd(
                p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 1, 64, 64, 8, 8, 128, 1, 0, p
            ));
            assert!(!dk_fa_tma_ws_fwd(
                p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, 1, 64, 64, 8, 8, 128, 1, 0, p
            ));
            assert!(!dk_sage3_nvfp4_attn_fwd(
                p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 1, 64, 64, 8, 8, 128, 1, 0,
                1, p
            ));
            let null_u64 = std::ptr::null_mut();
            assert!(!dk_fp8_pvskip_attn_bf16(
                p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 0, 0, p, 0, 1, 64, 64, 8, 8, 128, 0, 0.0,
                null_u64, null_u64, p
            ));
            assert_eq!(
                dk_fa2_splitkv_scratch_bytes(1, 32, 128, 64),
                8192 + 2048 * 128 * 4
            );
            assert_eq!(
                dk_fa2_splitkv_scratch_bytes(0, 3, 64, 500),
                1536 + 128 * 3 * 64 * 4
            );
        }
    }
}
