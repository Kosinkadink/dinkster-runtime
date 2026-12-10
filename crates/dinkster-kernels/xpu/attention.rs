//! Exact attention (FlashAttention-2 forward, FP32 / masked SDPA, single-token decode), row
//! softmax, T5 relative-position bias, KV-cache writes, the on-device token sampler, the
//! attention workspace registry and the probes for CUDA-only attention backends.

use super::runtime::{Arg, Program};
use super::{groups_for, program, run, run_1d, run_rows, BF16, F16, F32};
use std::cell::Cell;
use std::ffi::c_void;

program!(ATTN, "attention.cl");

/// FlashAttention-2 programs, one per head dimension rounded up to 16 (the XMX K step). Head
/// dimensions 8 and 16 share the 32 program because IGC fails to build a 16-wide one. They use
/// 256 registers per thread so the Q tile, the S tile and the O accumulator stay in registers.
macro_rules! fa_program {
    ($name:ident, $d:literal) => {
        static $name: Program = Program {
            name: concat!("attention.cl (FA_D=", $d, ")"),
            source: concat!(
                include_str!("common.cl"),
                "\n#define FA_D ",
                $d,
                "\n",
                include_str!("attention.cl")
            ),
            options: "-cl-std=CL3.0 -cl-intel-256-GRF-per-thread",
        };
    };
}
fa_program!(FA32, 32);
fa_program!(FA48, 48);
fa_program!(FA64, 64);
fa_program!(FA80, 80);
fa_program!(FA96, 96);
fa_program!(FA112, 112);
fa_program!(FA128, 128);
fa_program!(FA144, 144);
fa_program!(FA160, 160);
fa_program!(FA176, 176);
fa_program!(FA192, 192);
fa_program!(FA256, 256);

/// Query rows per FlashAttention-2 work-group (`FA_ROWS` in attention.cl): 8 per subgroup, or 8
/// per subgroup pair in the 256 program, which splits the head dimension across the pair.
const FA_ROWS: u32 = 256;
const FA_ROWS_SPLIT: u32 = 128;
/// Work-items per FlashAttention-2 work-group (`FA_WG` in attention.cl).
const FA_WG: u32 = 512;

/// Head dimensions the FlashAttention-2 kernel runs: CUDA's (multiples of 8 up to 192) plus 256,
/// which XPU accepts where CUDA's FA2 stops at 192.
fn fa2_head_dim_ok(head_dim: i64) -> bool {
    head_dim > 0 && head_dim % 8 == 0 && (head_dim <= 192 || head_dim == 256)
}

/// Launches the FlashAttention-2 kernel for a head dimension `fa2_head_dim_ok` accepts.
#[allow(clippy::too_many_arguments)]
unsafe fn fa2_launch(
    q: *const c_void,
    qs: [i64; 3],
    k: *const c_void,
    ks: [i64; 3],
    v: *const c_void,
    vs: [i64; 3],
    out: *mut c_void,
    os: [i64; 3],
    b: i32,
    sq: i32,
    skv: i32,
    hq: i32,
    ratio: i32,
    head_dim: i32,
    is_bf16: bool,
    is_causal: bool,
    norm_p: bool,
    stream: *mut c_void,
) {
    let scale = 1.0f32 / (head_dim as f32).sqrt();
    if !super::runtime::stream_supports_xmx16(stream) {
        run(
            stream,
            &ATTN,
            "fa_portable_rows",
            [sq as u32, hq as u32, b as u32],
            [128, 1, 1],
            &[
                Arg::Ptr(q),
                Arg::I64(qs[0]),
                Arg::I64(qs[1]),
                Arg::I64(qs[2]),
                Arg::Ptr(k),
                Arg::I64(ks[0]),
                Arg::I64(ks[1]),
                Arg::I64(ks[2]),
                Arg::Ptr(v),
                Arg::I64(vs[0]),
                Arg::I64(vs[1]),
                Arg::I64(vs[2]),
                Arg::ptr_mut(out),
                Arg::I64(os[0]),
                Arg::I64(os[1]),
                Arg::I64(os[2]),
                Arg::I32(sq),
                Arg::I32(skv),
                Arg::I32(ratio),
                Arg::I32(head_dim),
                Arg::F32(scale),
                Arg::I32(is_causal as i32),
                Arg::I32(is_bf16 as i32),
            ],
        );
        return;
    }
    let (program, rows) = match (head_dim + 15) / 16 * 16 {
        16 | 32 => (&FA32, FA_ROWS),
        48 => (&FA48, FA_ROWS),
        64 => (&FA64, FA_ROWS),
        80 => (&FA80, FA_ROWS),
        96 => (&FA96, FA_ROWS),
        112 => (&FA112, FA_ROWS),
        128 => (&FA128, FA_ROWS),
        144 => (&FA144, FA_ROWS),
        160 => (&FA160, FA_ROWS),
        176 => (&FA176, FA_ROWS),
        192 => (&FA192, FA_ROWS),
        _ => (&FA256, FA_ROWS_SPLIT),
    };
    let scale_log2 = scale * std::f32::consts::LOG2_E;
    run(
        stream,
        program,
        if is_bf16 {
            "fa2_fwd_bf16"
        } else {
            "fa2_fwd_f16"
        },
        [groups_for(sq as i64, rows), hq as u32, b as u32],
        [FA_WG, 1, 1],
        &[
            Arg::Ptr(q),
            Arg::I64(qs[0]),
            Arg::I64(qs[1]),
            Arg::I64(qs[2]),
            Arg::Ptr(k),
            Arg::I64(ks[0]),
            Arg::I64(ks[1]),
            Arg::I64(ks[2]),
            Arg::Ptr(v),
            Arg::I64(vs[0]),
            Arg::I64(vs[1]),
            Arg::I64(vs[2]),
            Arg::ptr_mut(out),
            Arg::I64(os[0]),
            Arg::I64(os[1]),
            Arg::I64(os[2]),
            Arg::I32(sq),
            Arg::I32(skv),
            Arg::I32(ratio),
            Arg::I32(head_dim),
            Arg::F32(scale_log2),
            Arg::I32(is_causal as i32),
            Arg::I32(norm_p as i32),
        ],
    );
}

/// Always true: `dk_fa2_fwd` is available, so the exact-attention hierarchy runs it.
pub unsafe fn dk_has_cute_fa2() -> bool {
    true
}

/// FlashAttention-2 forward over strided `[b, s, h, d]` Q, K, V and O (strides in elements).
/// Accepts the head dimensions CUDA's `dk_fa2_fwd` accepts (multiples of 8 up to 192) and also
/// 256, where CUDA's FA2 stops at 192, and returns false otherwise. GQA maps query head `h` to
/// KV head `h / (hq / hkv)`; the causal mask is aligned to the bottom-right corner when
/// `sq != skv`.
#[allow(clippy::too_many_arguments)]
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
    if !fa2_head_dim_ok(head_dim as i64)
        || b <= 0
        || sq <= 0
        || skv <= 0
        || hq <= 0
        || hkv <= 0
        || hq % hkv != 0
    {
        return false;
    }
    // CUDA's short-sequence BF16 path normalizes P before rounding it to BF16.
    let norm_p = is_bf16 != 0
        && is_causal == 0
        && sq <= 32
        && skv <= 32
        && head_dim <= 160
        && b as i64 * hq as i64 >= 64;
    fa2_launch(
        q,
        [q_stride_b, q_stride_s, q_stride_h],
        k,
        [k_stride_b, k_stride_s, k_stride_h],
        v,
        [v_stride_b, v_stride_s, v_stride_h],
        out,
        [o_stride_b, o_stride_s, o_stride_h],
        b,
        sq,
        skv,
        hq,
        hq / hkv,
        head_dim,
        is_bf16 != 0,
        is_causal != 0,
        norm_p,
        stream,
    );
    true
}

/// `dk_fa2_fwd` into a contiguous `[b, sq, hq, d]` output; when it declines, head dimensions 64
/// and 128 still run (CUDA's WMMA fallback); returns -1 for anything else.
#[allow(clippy::too_many_arguments)]
unsafe fn flash_attn(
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
    is_bf16: bool,
    stream: *mut c_void,
) -> i32 {
    let hd = head_dim as i64;
    let o_stride_s = hq as i64 * hd;
    let o_stride_b = sq as i64 * o_stride_s;
    if dk_fa2_fwd(
        q,
        q_stride_b,
        q_stride_s,
        hd,
        k,
        k_stride_b,
        k_stride_s,
        hd,
        v,
        v_stride_b,
        v_stride_s,
        hd,
        out,
        o_stride_b,
        o_stride_s,
        hd,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        is_bf16 as i32,
        is_causal,
        stream,
    ) {
        return 0;
    }
    if head_dim != 64 && head_dim != 128 {
        return -1;
    }
    // Reached only for shapes dk_fa2_fwd rejects: empty dimensions (nothing to do) or an
    // uneven GQA ratio, which has no KV head mapping and is refused as CUDA refuses it.
    if hkv <= 0 || hq % hkv != 0 {
        return -1;
    }
    if b > 0 && sq > 0 && skv > 0 && hq > 0 {
        fa2_launch(
            q,
            [q_stride_b, q_stride_s, hd],
            k,
            [k_stride_b, k_stride_s, hd],
            v,
            [v_stride_b, v_stride_s, hd],
            out,
            [o_stride_b, o_stride_s, hd],
            b,
            sq,
            skv,
            hq,
            hq / hkv,
            head_dim,
            is_bf16,
            is_causal != 0,
            false,
            stream,
        );
    }
    0
}

#[allow(clippy::too_many_arguments)]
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
    flash_attn(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b,
        sq, skv, hq, hkv, head_dim, is_causal, true, stream,
    )
}

#[allow(clippy::too_many_arguments)]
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
    flash_attn(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s, out, b,
        sq, skv, hq, hkv, head_dim, is_causal, false, stream,
    )
}

/// Per-row SDPA over `[batch, seq, head]`-strided Q, K, V and O; see `sdpa_rows_any`.
#[allow(clippy::too_many_arguments)]
unsafe fn sdpa_rows(
    q: *const c_void,
    qs: [i64; 3],
    k: *const c_void,
    ks: [i64; 3],
    v: *const c_void,
    vs: [i64; 3],
    out: *mut c_void,
    os: [i64; 3],
    bias: *const f32,
    bias_heads: i32,
    valid_lens: *const i32,
    b: i32,
    s_len: i32,
    heads: i32,
    head_dim: i32,
    out_dim: i32,
    q_scale: f32,
    s_scale: f32,
    is_causal: i32,
    m_init: f32,
    m_floor: f32,
    code: i32,
    stream: *mut c_void,
) {
    run(
        stream,
        &ATTN,
        "sdpa_rows_any",
        [s_len as u32, heads as u32, b as u32],
        [128, 1, 1],
        &[
            Arg::Ptr(q),
            Arg::I64(qs[0]),
            Arg::I64(qs[1]),
            Arg::I64(qs[2]),
            Arg::Ptr(k),
            Arg::I64(ks[0]),
            Arg::I64(ks[1]),
            Arg::I64(ks[2]),
            Arg::Ptr(v),
            Arg::I64(vs[0]),
            Arg::I64(vs[1]),
            Arg::I64(vs[2]),
            Arg::ptr_mut(out),
            Arg::I64(os[0]),
            Arg::I64(os[1]),
            Arg::I64(os[2]),
            Arg::ptr(bias),
            Arg::I32(bias_heads),
            Arg::ptr(valid_lens),
            Arg::I32(s_len),
            Arg::I32(head_dim),
            Arg::I32(out_dim),
            Arg::F32(q_scale),
            Arg::F32(s_scale),
            Arg::I32(is_causal),
            Arg::F32(m_init),
            Arg::F32(m_floor),
            Arg::I32(code),
        ],
    );
}

/// FP32 SDPA over contiguous `[B, H, S, Dh]` tensors with scale `1/sqrt(Dh)`; like CUDA, only
/// the first 256 output dimensions are written.
#[allow(clippy::too_many_arguments)]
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
    let st = [
        h as i64 * s as i64 * dh as i64,
        dh as i64,
        s as i64 * dh as i64,
    ];
    sdpa_rows(
        q.cast(),
        st,
        k.cast(),
        st,
        v.cast(),
        st,
        out.cast(),
        st,
        std::ptr::null(),
        0,
        std::ptr::null(),
        b,
        s,
        h,
        dh,
        dh.min(256),
        1.0,
        1.0 / (dh as f32).sqrt(),
        is_causal,
        -1e30,
        -1e29,
        F32,
        stream,
    );
}

/// FP32 SDPA over `[b, s, row]` Q, K, V (head `h` at column `h * head_dim`, row strides given)
/// into contiguous `[b, s, heads * head_dim]`; `head_dim` up to 128.
#[allow(clippy::too_many_arguments)]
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
    if b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128 {
        return;
    }
    let s = s_len as i64;
    let hd = head_dim as i64;
    sdpa_rows(
        q.cast(),
        [s * q_s_stride, q_s_stride, hd],
        k.cast(),
        [s * k_s_stride, k_s_stride, hd],
        v.cast(),
        [s * v_s_stride, v_s_stride, hd],
        out.cast(),
        [s * heads as i64 * hd, heads as i64 * hd, hd],
        std::ptr::null(),
        0,
        std::ptr::null(),
        b_count,
        s_len,
        heads,
        head_dim,
        head_dim,
        sm_scale,
        1.0,
        is_causal,
        -1e30,
        -1e29,
        F32,
        stream,
    );
}

/// BF16 SDPA with an optional FP32 `[bias_heads, s, s]` additive bias (one shared head when
/// `bias_heads == 1`), optional per-batch valid key lengths and an optional causal mask; the
/// layout is that of `dk_strided_sdpa_f32` and `head_dim` is at most 128.
#[allow(clippy::too_many_arguments)]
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
    if b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128 {
        return;
    }
    let s = s_len as i64;
    let hd = head_dim as i64;
    sdpa_rows(
        q_bf16,
        [s * q_s_stride, q_s_stride, hd],
        k_bf16,
        [s * k_s_stride, k_s_stride, hd],
        v_bf16,
        [s * v_s_stride, v_s_stride, hd],
        out_bf16,
        [s * heads as i64 * hd, heads as i64 * hd, hd],
        bias_f32,
        bias_heads,
        valid_lens_dev,
        b_count,
        s_len,
        heads,
        head_dim,
        head_dim,
        sm_scale,
        1.0,
        is_causal,
        f32::MIN,
        f32::MIN,
        BF16,
        stream,
    );
}

pub unsafe fn dk_t5_rel_pos_bias_f32(
    rel_table_f32: *const f32,
    out_bias_f32: *mut f32,
    s_len: i32,
    heads: i32,
    num_buckets: i32,
    max_distance: i32,
    stream: *mut c_void,
) {
    let total = heads as i64 * s_len as i64 * s_len as i64;
    if heads <= 0 || s_len <= 0 {
        return;
    }
    run_1d(
        stream,
        &ATTN,
        "t5_rel_pos_bias_f32",
        total,
        &[
            Arg::ptr(rel_table_f32),
            Arg::ptr_mut(out_bias_f32),
            Arg::I32(s_len),
            Arg::I32(heads),
            Arg::I32(num_buckets),
            Arg::I32(max_distance),
        ],
    );
}

pub unsafe fn dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    run_rows(
        stream,
        &ATTN,
        "softmax_rows_bf16",
        rows as i64,
        &[Arg::ptr_mut(x_bf16), Arg::I32(cols)],
    );
}

/// The `comfy-kitchen` INT8 attention entry point (`CkInt8` and the low-bit policies that fall
/// back to it). XPU has no INT8-quantized attention kernel, so this runs exact non-causal
/// attention in place of CUDA's INT8 one, with the same arguments: strided `[b, s, h, d]` Q, K, V
/// and O in elements, query head `h` reading KV head `h / (h_q / h_kv)`, scale `1/sqrt(head_dim)`,
/// and `dtype_code` 1 = FP16 or 2 = BF16 for inputs and output, on `dk_fa2_fwd`'s kernel (head
/// dimensions 64, 128 and 256 among others). `scratch` is not needed.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ck_int8_sdpa_strided(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    q_stride_h: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    k_stride_h: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    v_stride_h: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    o_stride_h: usize,
    _scratch: *mut u8,
    b: usize,
    lq: usize,
    lk: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    dtype_code: i32,
    stream: *mut c_void,
) {
    if b == 0 || lq == 0 || lk == 0 || h_q == 0 {
        return;
    }
    assert!(
        h_kv > 0
            && h_q % h_kv == 0
            && (dtype_code == F16 || dtype_code == BF16)
            && fa2_head_dim_ok(head_dim as i64),
        "ck_int8_sdpa_strided: unsupported h_q {h_q}, h_kv {h_kv}, head_dim {head_dim}, dtype {dtype_code}"
    );
    fa2_launch(
        q,
        [q_stride_b as i64, q_stride_s as i64, q_stride_h as i64],
        k,
        [k_stride_b as i64, k_stride_s as i64, k_stride_h as i64],
        v,
        [v_stride_b as i64, v_stride_s as i64, v_stride_h as i64],
        out,
        [o_stride_b as i64, o_stride_s as i64, o_stride_h as i64],
        b as i32,
        lq as i32,
        lk as i32,
        h_q as i32,
        (h_q / h_kv) as i32,
        head_dim as i32,
        dtype_code == BF16,
        false,
        false,
        stream,
    );
}

/// SOL sparse attention is not available on XPU yet. An unsatisfiable workspace size makes the
/// dispatcher decline SOL at every head-chunk size and run the fallback policy, so the CUDA SOL
/// launch entry points are never reached.
pub fn sol_attn_workspace_bytes(
    _batch: usize,
    _seq_len: usize,
    _key_len: usize,
    _num_heads: usize,
    _n_tok: usize,
) -> (usize, usize) {
    (usize::MAX, 0)
}

/// Spark sparse attention is not available on XPU yet; like `sol_attn_workspace_bytes`, the
/// unsatisfiable size makes the dispatcher fall back instead of launching it.
pub unsafe fn spark_attn_workspace_bytes(_batch: i32, _seq_len: i32, _num_heads: i32) -> usize {
    usize::MAX
}

/// Single-token decode attention; see `decode_attn_any`.
#[allow(clippy::too_many_arguments)]
unsafe fn decode_attn(
    q: *const c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    kv: [i64; 3],
    k_new: *const c_void,
    v_new: *const c_void,
    knew_stride_b: i64,
    knew_stride_h: i64,
    cache_pos_dev: *const i32,
    out: *mut c_void,
    b: i32,
    max_kv_len: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    clamp_pos: bool,
    round_p: bool,
    code: i32,
    stream: *mut c_void,
) {
    // Eight sub-groups x DECODE_MAX_DN f32 partial rows fill at most 48 KiB of local memory.
    const DECODE_MAX_DN: i32 = 48 * 1024 / (8 * 4);
    let mut d0 = 0;
    while d0 < head_dim {
        let dn = (head_dim - d0).min(DECODE_MAX_DN);
        run(
            stream,
            &ATTN,
            "decode_attn_any",
            [hq as u32, b as u32, 1],
            [128, 1, 1],
            &[
                Arg::Ptr(q),
                Arg::ptr_mut(k_cache),
                Arg::ptr_mut(v_cache),
                Arg::I64(kv[0]),
                Arg::I64(kv[1]),
                Arg::I64(kv[2]),
                Arg::Ptr(k_new),
                Arg::Ptr(v_new),
                Arg::I64(knew_stride_b),
                Arg::I64(knew_stride_h),
                Arg::ptr(cache_pos_dev),
                Arg::ptr_mut(out),
                Arg::I32(max_kv_len),
                Arg::I32(hq),
                Arg::I32(hkv),
                Arg::I32(head_dim),
                Arg::I32(clamp_pos as i32),
                Arg::I32(round_p as i32),
                Arg::I32(code),
                Arg::I32(d0),
                Arg::I32(dn),
                Arg::Local(8 * dn as usize * 4),
            ],
        );
        d0 += dn;
    }
}

/// Scratch bytes CUDA's split-KV decode needs for `max_splits` splits (LSE and O partials).
pub unsafe fn dk_fa2_splitkv_scratch_bytes(
    b: i32,
    hq: i32,
    head_dim: i32,
    max_splits: i32,
) -> usize {
    let ms = max_splits.clamp(1, 128) as usize;
    let elems = ms * b.max(1) as usize * hq.max(1) as usize;
    let lse_bytes = (elems * 4 + 255) & !255usize;
    let o_bytes = (elems * head_dim.max(1) as usize * 4 + 255) & !255usize;
    lse_bytes + o_bytes
}

/// Decode attention of `q` `[b, hq, head_dim]` over `k_cache` / `v_cache` rows
/// `0 .. cache_pos_dev[b]` (plus the new row when `k_new` / `v_new` are given, which is also
/// appended to the caches at that position) into `out` `[b, hq, head_dim]`. Requires head_dim
/// 64 or 128, hq % hkv == 0 and non-null `cache_pos_dev` / `splitkv_scratch`, as CUDA does; the
/// single pass needs no scratch and computes what CUDA's split combine produces.
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_fa2_splitkv_decode(
    q: *const c_void,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    kv_stride_b: i64,
    kv_stride_s: i64,
    kv_stride_h: i64,
    k_new: *const c_void,
    v_new: *const c_void,
    knew_stride_b: i64,
    _knew_stride_s: i64,
    knew_stride_h: i64,
    cache_pos_dev: *const i32,
    out: *mut c_void,
    splitkv_scratch: *mut c_void,
    b: i32,
    max_kv_len: i32,
    hq: i32,
    hkv: i32,
    head_dim: i32,
    _num_splits_override: i32,
    is_bf16: i32,
    stream: *mut c_void,
) -> bool {
    if (head_dim != 64 && head_dim != 128)
        || b <= 0
        || max_kv_len <= 0
        || hq <= 0
        || hkv <= 0
        || hq % hkv != 0
        || cache_pos_dev.is_null()
        || splitkv_scratch.is_null()
    {
        return false;
    }
    decode_attn(
        q,
        k_cache,
        v_cache,
        [kv_stride_b, kv_stride_s, kv_stride_h],
        k_new,
        v_new,
        knew_stride_b,
        knew_stride_h,
        cache_pos_dev,
        out,
        b,
        max_kv_len,
        hq,
        hkv,
        head_dim,
        false,
        true,
        if is_bf16 != 0 { BF16 } else { F16 },
        stream,
    );
    true
}

/// Batch-1 BF16 decode over `[max_kv_len, hkv, head_dim]` caches at `*cache_pos_dev` (clamped
/// into the cache).
#[allow(clippy::too_many_arguments)]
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
    if hq <= 0 || hkv <= 0 || hq < hkv || head_dim <= 0 || max_kv_len <= 0 {
        return;
    }
    let hd = head_dim as i64;
    decode_attn(
        q,
        k_cache,
        v_cache,
        [0, hkv as i64 * hd, hd],
        k_new,
        v_new,
        0,
        hd,
        cache_pos_dev,
        out,
        1,
        max_kv_len,
        hq,
        hkv,
        head_dim,
        true,
        false,
        BF16,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_kv_cache_write_prefill_bf16(
    k_src: *const c_void,
    v_src: *const c_void,
    src_row_stride: i64,
    k_cache: *mut c_void,
    v_cache: *mut c_void,
    start_pos: i32,
    seq_len: i32,
    kv_width: i32,
    stream: *mut c_void,
) {
    if seq_len <= 0 || kv_width <= 0 {
        return;
    }
    run_1d(
        stream,
        &ATTN,
        "kv_cache_write_prefill_bf16",
        seq_len as i64 * kv_width as i64,
        &[
            Arg::Ptr(k_src),
            Arg::Ptr(v_src),
            Arg::I64(src_row_stride),
            Arg::ptr_mut(k_cache),
            Arg::ptr_mut(v_cache),
            Arg::I32(start_pos),
            Arg::I32(seq_len),
            Arg::I32(kv_width),
        ],
    );
}

/// Picks the next token from BF16 logits (greedy argmax, or temperature / top-k / top-p
/// sampling with the xorshift64* state in `rng_state_dev`), writes `cur_tok_dev` and
/// `gen_ids_dev[*step_idx_dev]`, and increments `step_idx_dev` and `cache_pos_dev`.
/// `sampler_scratch_dev` holds 256 candidate values and 256 indices (2048 bytes).
#[allow(clippy::too_many_arguments)]
pub unsafe fn dk_llm_sample_token_bf16(
    logits_bf16: *const c_void,
    sampler_scratch_dev: *mut c_void,
    cur_tok_dev: *mut i32,
    gen_ids_dev: *mut i32,
    step_idx_dev: *mut i32,
    cache_pos_dev: *mut i32,
    rng_state_dev: *mut u64,
    vocab_size: i32,
    max_steps: i32,
    do_sample: i32,
    temperature: f32,
    top_k: i32,
    top_p: f32,
    stream: *mut c_void,
) {
    if vocab_size <= 0 {
        return;
    }
    let cand_vals = sampler_scratch_dev as *mut f32;
    let cand_idxs = cand_vals.add(256) as *mut i32;
    run(
        stream,
        &ATTN,
        "llm_sample_stage1_bf16",
        [64, 1, 1],
        [256, 1, 1],
        &[
            Arg::Ptr(logits_bf16),
            Arg::ptr_mut(cand_vals),
            Arg::ptr_mut(cand_idxs),
            Arg::I32(vocab_size),
        ],
    );
    run(
        stream,
        &ATTN,
        "llm_sample_stage2",
        [1, 1, 1],
        [256, 1, 1],
        &[
            Arg::ptr(cand_vals),
            Arg::ptr(cand_idxs),
            Arg::ptr_mut(cur_tok_dev),
            Arg::ptr_mut(gen_ids_dev),
            Arg::ptr_mut(step_idx_dev),
            Arg::ptr_mut(cache_pos_dev),
            Arg::ptr_mut(rng_state_dev),
            Arg::I32(max_steps),
            Arg::I32(do_sample),
            Arg::F32(temperature),
            Arg::I32(top_k),
            Arg::F32(top_p),
        ],
    );
}

std::thread_local! {
    /// Attention workspace registered by the calling thread, per thread like CUDA's registry
    /// (cudnn_sdpa.cu), so concurrent streams on different threads keep their own buffers.
    static ATTN_WS: Cell<(*mut c_void, usize)> = const { Cell::new((std::ptr::null_mut(), 0)) };
}

pub unsafe fn dk_set_attention_workspace(ptr: *mut c_void, cap_bytes: usize) {
    ATTN_WS.with(|w| w.set((ptr, cap_bytes)));
}

pub unsafe fn dk_get_attention_workspace(out_ptr: *mut *mut c_void, out_cap_bytes: *mut usize) {
    let (ptr, cap) = ATTN_WS.with(|w| w.get());
    if !out_ptr.is_null() {
        *out_ptr = ptr;
    }
    if !out_cap_bytes.is_null() {
        *out_cap_bytes = cap;
    }
}

/// cuDNN SDPA does not exist on XPU; returning false lets callers fall back to `dk_fa2_fwd`.
#[allow(clippy::too_many_arguments)]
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

/// The `sm_90+` TMA warp-specialized kernel does not exist on XPU; always false.
#[allow(clippy::too_many_arguments)]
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

/// FP8 PV-skip attention is not available on XPU; always false so callers run exact attention.
#[allow(clippy::too_many_arguments)]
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

/// NVFP4 SageAttention3 needs Blackwell tensor cores; always false on XPU.
#[allow(clippy::too_many_arguments)]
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::xpu::testutil::{bf16_bits, bf16_val, close, signed, Gpu};

    const NAN_BF16: u16 = 0x7fc0;

    /// f32 -> FP16 bits for values exactly representable as normal FP16 numbers (or zero).
    fn f16_exact(v: f32) -> u16 {
        if v == 0.0 {
            return 0;
        }
        let u = v.to_bits();
        let e = ((u >> 23) & 0xff) as i32 - 127 + 15;
        assert!(
            (1..31).contains(&e) && u & 0x1fff == 0,
            "{v} is not an FP16 normal"
        );
        (((u >> 16) & 0x8000) | ((e as u32) << 10) | ((u >> 13) & 0x3ff)) as u16
    }

    /// BF16 bits (or exactly representable FP16 bits) of `x`, with the values they hold.
    fn encode(x: &[f32], bf: bool) -> (Vec<u16>, Vec<f32>) {
        if bf {
            let bits: Vec<u16> = x.iter().map(|&v| bf16_bits(v)).collect();
            let vals = bits.iter().map(|&h| bf16_val(h)).collect();
            (bits, vals)
        } else {
            let vals: Vec<f32> = x.iter().map(|&v| (v * 512.0).round() / 512.0).collect();
            (vals.iter().map(|&v| f16_exact(v)).collect(), vals)
        }
    }

    /// Scatters logical `[b, s, h, d]` values into a buffer with element strides `st`
    /// (batch, sequence, head); unused slots hold `fill`.
    fn scatter(x: &[u16], dims: [usize; 4], st: [i64; 3], fill: u16) -> Vec<u16> {
        let [b, s, h, d] = dims;
        let len =
            (b - 1) as i64 * st[0] + (s - 1) as i64 * st[1] + (h - 1) as i64 * st[2] + d as i64;
        let mut out = vec![fill; len as usize];
        for (i, &v) in x.iter().enumerate() {
            let (bi, si, hi, di) = (i / (s * h * d), i / (h * d) % s, i / d % h, i % d);
            out[(bi as i64 * st[0] + si as i64 * st[1] + hi as i64 * st[2]) as usize + di] = v;
        }
        out
    }

    /// Exact attention over logical `[b, s, h, d]` inputs; rows without a visible key are zero.
    #[allow(clippy::too_many_arguments)]
    fn attn_ref(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        b: usize,
        sq: usize,
        skv: usize,
        hq: usize,
        hkv: usize,
        d: usize,
        causal: bool,
    ) -> Vec<f64> {
        let scale = 1.0 / (d as f64).sqrt();
        let mut out = vec![0.0f64; b * sq * hq * d];
        for bi in 0..b {
            for h in 0..hq {
                let hk = h / (hq / hkv);
                for i in 0..sq {
                    let qr = &q[((bi * sq + i) * hq + h) * d..][..d];
                    let vis = (0..skv)
                        .filter(|&j| !causal || j as i64 <= i as i64 + skv as i64 - sq as i64)
                        .collect::<Vec<_>>();
                    let s: Vec<f64> = vis
                        .iter()
                        .map(|&j| {
                            let kr = &k[((bi * skv + j) * hkv + hk) * d..][..d];
                            qr.iter()
                                .zip(kr)
                                .map(|(&a, &c)| a as f64 * c as f64)
                                .sum::<f64>()
                                * scale
                        })
                        .collect();
                    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let p: Vec<f64> = s.iter().map(|x| (x - m).exp()).collect();
                    let l: f64 = p.iter().sum();
                    let o = &mut out[((bi * sq + i) * hq + h) * d..][..d];
                    for (&j, &pj) in vis.iter().zip(&p) {
                        let vr = &v[((bi * skv + j) * hkv + hk) * d..][..d];
                        for c in 0..d {
                            o[c] += pj / l * vr[c] as f64;
                        }
                    }
                }
            }
        }
        out
    }

    #[test]
    fn test_xpu_fa2_fwd_matches_reference() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        // (b, sq, skv, hq, hkv, d, bf16, causal): GQA with padded strides, a bottom-right causal
        // diagonal with sq < skv and with sq > skv (leading rows see no key), a head dimension
        // padded to the next multiple of 16, and the short-sequence BF16 path (b * hq >= 64).
        let cases = [
            (
                2usize, 77usize, 130usize, 4usize, 2usize, 128usize, true, false,
            ),
            (1, 50, 93, 2, 2, 64, false, true),
            (1, 70, 20, 3, 1, 72, true, true),
            (16, 20, 27, 4, 4, 64, true, false),
            (1, 33, 65, 2, 1, 192, false, false),
            (2, 9, 300, 1, 1, 16, true, true),
            (1, 70, 130, 4, 2, 256, true, false),
            (2, 90, 61, 4, 1, 256, false, true),
            (1, 41, 300, 2, 2, 256, true, true),
        ];
        for (case, &(b, sq, skv, hq, hkv, d, bf, causal)) in cases.iter().enumerate() {
            let (qn, kn) = (b * sq * hq * d, b * skv * hkv * d);
            let enc = |x: Vec<f32>| encode(&x, bf);
            let (qb, qv) = enc(signed(qn, 10 + case as u32, 3.0));
            let (kb, kv) = enc(signed(kn, 20 + case as u32, 3.0));
            let (vb, vv) = enc(signed(kn, 30 + case as u32, 1.0));
            let pad = (case % 2) as i64 * 24;
            let row_q = (hq * d) as i64 + pad;
            let row_kv = (hkv * d) as i64 + pad + 8;
            let qs = [sq as i64 * row_q + 16, row_q, d as i64];
            let ks = [skv as i64 * row_kv, row_kv, d as i64];
            let os = [sq as i64 * row_q, row_q, d as i64];
            let dq = gpu.upload(&scatter(&qb, [b, sq, hq, d], qs, NAN_BF16));
            let dk = gpu.upload(&scatter(&kb, [b, skv, hkv, d], ks, NAN_BF16));
            let dv = gpu.upload(&scatter(&vb, [b, skv, hkv, d], ks, NAN_BF16));
            let o_init = scatter(&vec![0u16; qn], [b, sq, hq, d], os, NAN_BF16);
            let dout = gpu.upload(&vec![NAN_BF16; o_init.len()]);
            let ran = unsafe {
                dk_fa2_fwd(
                    dq.ptr(),
                    qs[0],
                    qs[1],
                    qs[2],
                    dk.ptr(),
                    ks[0],
                    ks[1],
                    ks[2],
                    dv.ptr(),
                    ks[0],
                    ks[1],
                    ks[2],
                    dout.ptr_mut(),
                    os[0],
                    os[1],
                    os[2],
                    b as i32,
                    sq as i32,
                    skv as i32,
                    hq as i32,
                    hkv as i32,
                    d as i32,
                    bf as i32,
                    causal as i32,
                    s,
                )
            };
            assert!(ran, "case {case} declined");
            let raw = gpu.download(&dout);
            let want = attn_ref(&qv, &kv, &vv, b, sq, skv, hq, hkv, d, causal);
            let (rel, abs) = if bf {
                (1.0 / 128.0, 3e-3)
            } else {
                (1.0 / 1024.0, 6e-4)
            };
            for (i, w) in want.iter().enumerate() {
                let (bi, si, hi, di) = (i / (sq * hq * d), i / (hq * d) % sq, i / d % hq, i % d);
                let off = (bi as i64 * os[0] + si as i64 * os[1] + hi as i64 * os[2]) as usize + di;
                let g = if bf {
                    bf16_val(raw[off])
                } else {
                    crate::xpu::testutil::f16_val(raw[off])
                };
                close(
                    g as f64,
                    *w,
                    rel,
                    abs,
                    &format!("fa2 case {case} [{bi},{si},{hi},{di}]"),
                );
            }
            // Slots between rows and heads are never written.
            let written = o_init.iter().filter(|&&x| x == 0).count();
            assert_eq!(written, qn);
            for (j, (&r, &m)) in raw.iter().zip(&o_init).enumerate() {
                if m == NAN_BF16 {
                    assert_eq!(r, NAN_BF16, "fa2 case {case} wrote padding slot {j}");
                }
            }
        }

        // Head dimensions neither CUDA's FA2 nor the XPU 256 bucket runs, and an uneven GQA ratio.
        let nul = std::ptr::null();
        for (d, hq, hkv) in [(200, 2, 2), (264, 2, 2), (100, 2, 2), (0, 2, 2), (64, 3, 2)] {
            let ran = unsafe {
                dk_fa2_fwd(
                    nul,
                    0,
                    0,
                    0,
                    nul,
                    0,
                    0,
                    0,
                    nul,
                    0,
                    0,
                    0,
                    std::ptr::null_mut(),
                    0,
                    0,
                    0,
                    1,
                    8,
                    8,
                    hq,
                    hkv,
                    d,
                    1,
                    0,
                    s,
                )
            };
            assert!(!ran, "head_dim {d}, hq {hq}, hkv {hkv} must be declined");
        }
        let rc = unsafe {
            dk_flash_attn_bf16(
                nul,
                0,
                0,
                nul,
                0,
                0,
                nul,
                0,
                0,
                std::ptr::null_mut(),
                1,
                8,
                8,
                3,
                2,
                64,
                0,
                s,
            )
        };
        assert_eq!(rc, -1, "an uneven GQA ratio must be refused");
    }

    fn bf16_vec(n: usize, seed: u32, scale: f32) -> (Vec<u16>, Vec<f32>) {
        let bits: Vec<u16> = signed(n, seed, scale)
            .iter()
            .map(|&v| bf16_bits(v))
            .collect();
        let vals = bits.iter().map(|&h| bf16_val(h)).collect();
        (bits, vals)
    }

    #[test]
    fn test_xpu_exact_attention_dispatch_and_probes() {
        use crate::{AttentionPrecisionPolicy as P, AttentionStepGuard};
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let nul = std::ptr::null();
        let nm = std::ptr::null_mut();
        unsafe {
            assert!(dk_has_cute_fa2());
            assert!(!dk_cudnn_sdpa_fwd(
                nul, 0, 0, 0, nul, 0, 0, 0, nul, 0, 0, 0, nm, 0, 0, 0, nm, 0, 1, 8, 8, 2, 2, 64, 1,
                0, s
            ));
            assert!(!dk_fa_tma_ws_fwd(
                nul, 0, 0, 0, nul, 0, 0, 0, nul, 0, 0, 0, nm, 0, 0, 0, 1, 8, 8, 2, 2, 64, 1, 0, s
            ));
            assert!(!dk_fp8_pvskip_attn_bf16(
                nul,
                0,
                0,
                0,
                nul,
                0,
                0,
                0,
                nul,
                0,
                0,
                0,
                nm,
                0,
                0,
                0,
                nm,
                0,
                1,
                8,
                8,
                2,
                2,
                64,
                0,
                0.0,
                nm.cast(),
                nm.cast(),
                s
            ));
            assert!(!dk_sage3_nvfp4_attn_fwd(
                nul, 0, 0, 0, nul, 0, 0, 0, nul, 0, 0, 0, nm, 0, 0, 0, nm, 0, 1, 8, 8, 2, 2, 64, 1,
                0, 1, s
            ));

            // The workspace registry is per thread, as in cudnn_sdpa.cu.
            let fake = 0x1000usize as *mut c_void;
            dk_set_attention_workspace(fake, 4096);
            let (mut p, mut c) = (nm, 0usize);
            dk_get_attention_workspace(&mut p, &mut c);
            assert_eq!((p, c), (fake, 4096));
            let other = std::thread::spawn(|| {
                let (mut p, mut c) = (std::ptr::null_mut(), 7usize);
                dk_get_attention_workspace(&mut p, &mut c);
                (p as usize, c)
            })
            .join()
            .unwrap();
            assert_eq!(other, (0, 0));
            dk_set_attention_workspace(nm, 0);
        }

        // Every policy reaches dk_fa2_fwd through the dispatcher without touching a CUDA stub
        // when no attention workspace is registered.
        let (b, sq, hq, hkv, d) = (1usize, 40usize, 2usize, 1usize, 64usize);
        let (qb, qv) = bf16_vec(b * sq * hq * d, 51, 3.0);
        let (kb, kv) = bf16_vec(b * sq * hkv * d, 52, 3.0);
        let (vb, vv) = bf16_vec(b * sq * hkv * d, 53, 1.0);
        let (dq, dk, dv) = (gpu.upload(&qb), gpu.upload(&kb), gpu.upload(&vb));
        let dout = gpu.alloc::<u16>(qb.len());
        let want = attn_ref(&qv, &kv, &vv, b, sq, sq, hq, hkv, d, false);
        let policies = [
            P::AutoExact,
            P::BuiltinTmaBf16,
            P::BuiltinFa2Bf16,
            P::CudnnBf16,
            P::Sage2Fp8,
            P::Sage3NvFp4,
            P::HybridLossless,
            P::CkInt8,
            P::SolSparse,
            P::SparkSparse,
        ];
        for policy in policies {
            let _g = AttentionStepGuard::new(policy, 1, 4);
            gpu.write(&dout, &vec![NAN_BF16; qb.len()]);
            unsafe {
                crate::flash_attn_bf16_checked(
                    dq.ptr(),
                    sq * hq * d,
                    hq * d,
                    dk.ptr(),
                    sq * hkv * d,
                    hkv * d,
                    dv.ptr(),
                    sq * hkv * d,
                    hkv * d,
                    dout.ptr_mut(),
                    b,
                    sq,
                    sq,
                    hq,
                    hkv,
                    d,
                    false,
                    s,
                )
            }
            .unwrap_or_else(|e| panic!("{}: {e}", policy.as_str()));
            for (g, w) in gpu.download_bf16(&dout).iter().zip(&want) {
                close(*g as f64, *w, 1.0 / 128.0, 3e-3, policy.as_str());
            }
        }
        // No exact kernel runs head_dim 200 (CUDA's FA2 stops at 192, XPU adds only 256): the
        // contiguous entry point returns -1 and the dispatcher reports an error, not a panic.
        unsafe {
            let rc = dk_flash_attn_bf16(
                dq.ptr(),
                0,
                200,
                dk.ptr(),
                0,
                200,
                dv.ptr(),
                0,
                200,
                dout.ptr_mut(),
                1,
                2,
                2,
                1,
                1,
                200,
                0,
                s,
            );
            assert_eq!(rc, -1);
            let r = crate::flash_attn_bf16_checked(
                dq.ptr(),
                0,
                200,
                dk.ptr(),
                0,
                200,
                dv.ptr(),
                0,
                200,
                dout.ptr_mut(),
                1,
                2,
                2,
                1,
                1,
                200,
                false,
                s,
            );
            assert!(r.is_err());
        }

        // AutoExact GQA at sq, skv >= 2048 first probes cuDNN and the TMA kernel, then runs FA2.
        let (sl, hq, hkv) = (2048usize, 2usize, 1usize);
        let (qb, qv) = bf16_vec(sl * hq * d, 54, 3.0);
        let (kb, kv) = bf16_vec(sl * hkv * d, 55, 3.0);
        let (vb, vv) = bf16_vec(sl * hkv * d, 56, 1.0);
        let (dq, dk, dv) = (gpu.upload(&qb), gpu.upload(&kb), gpu.upload(&vb));
        let dout = gpu.alloc::<u16>(qb.len());
        let _g = AttentionStepGuard::new(P::AutoExact, 0, 1);
        unsafe {
            crate::flash_attn_bf16_checked(
                dq.ptr(),
                sl * hq * d,
                hq * d,
                dk.ptr(),
                sl * hkv * d,
                hkv * d,
                dv.ptr(),
                sl * hkv * d,
                hkv * d,
                dout.ptr_mut(),
                1,
                sl,
                sl,
                hq,
                hkv,
                d,
                true,
                s,
            )
        }
        .unwrap();
        let got = gpu.download_bf16(&dout);
        let scale = 1.0 / (d as f64).sqrt();
        for (i, h) in [(0usize, 1usize), (1000, 0), (2047, 1)] {
            let qr = &qv[(i * hq + h) * d..][..d];
            let sc: Vec<f64> = (0..=i)
                .map(|j| {
                    let kr = &kv[j * d..][..d];
                    qr.iter()
                        .zip(kr)
                        .map(|(&a, &c)| a as f64 * c as f64)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let p: Vec<f64> = sc.iter().map(|x| (x - m).exp()).collect();
            let l: f64 = p.iter().sum();
            for c in 0..d {
                let w: f64 = p
                    .iter()
                    .enumerate()
                    .map(|(j, pj)| pj / l * vv[j * d + c] as f64)
                    .sum();
                close(
                    got[(i * hq + h) * d + c] as f64,
                    w,
                    1.0 / 128.0,
                    3e-3,
                    "gqa 2048",
                );
            }
        }

        // With an attention workspace registered, the low-bit and sparse policies pass their
        // gates (non-causal, sq and skv >= 1024). CkInt8, the non-causal Sage2Fp8 / Sage3NvFp4
        // fallback and HybridLossless interior steps run ck_int8_sdpa_strided as exact attention;
        // SolSparse / SparkSparse (head_dim 128, hq == hkv) decline and fall back to AutoExact.
        // The second CkInt8 case registers one byte less than the full INT8 scratch size, so the
        // dispatcher splits the call per batch and KV-head chunk. The last two run head_dim 256
        // under AutoExact and under Sage2Fp8, whose low-bit gate (head_dim 64 / 128) sends it
        // straight to the exact hierarchy.
        const WS_BYTES: usize = 4 << 20;
        let ws = gpu.alloc::<u8>(WS_BYTES);
        let cases = [
            (
                P::CkInt8,
                1usize,
                1024usize,
                1100usize,
                4usize,
                2usize,
                256usize,
                true,
                false,
            ),
            (P::CkInt8, 2, 1024, 1024, 4, 2, 64, false, true),
            (P::Sage2Fp8, 1, 1024, 1024, 4, 2, 128, true, false),
            (P::Sage3NvFp4, 1, 1024, 1056, 2, 1, 64, false, false),
            (P::HybridLossless, 1, 1024, 1024, 2, 1, 256, true, false),
            (P::SolSparse, 1, 1024, 1024, 2, 2, 128, true, false),
            (P::SparkSparse, 1, 1024, 1024, 2, 2, 128, false, false),
            (P::AutoExact, 1, 1024, 1024, 4, 2, 256, true, false),
            (P::Sage2Fp8, 1, 1024, 1024, 2, 2, 256, false, false),
        ];
        for (case, &(policy, b, sq, skv, hq, hkv, d, bf, split)) in cases.iter().enumerate() {
            let what = format!("{} case {case}", policy.as_str());
            let full = crate::ck_int8_sdpa_scratch_bytes(b, hq, sq, hkv, skv, d);
            assert!(full <= WS_BYTES, "{what}: scratch {full}");
            let cap = if split { full - 1 } else { WS_BYTES };
            let (qb, qv) = encode(&signed(b * sq * hq * d, 90 + case as u32, 3.0), bf);
            let (kb, kv) = encode(&signed(b * skv * hkv * d, 100 + case as u32, 3.0), bf);
            let (vb, vv) = encode(&signed(b * skv * hkv * d, 110 + case as u32, 1.0), bf);
            let row_q = (hq * d + 8) as i64;
            let row_kv = (hkv * d + 24) as i64;
            let qs = [sq as i64 * row_q + 16, row_q, d as i64];
            let ks = [skv as i64 * row_kv, row_kv, d as i64];
            let os = [sq as i64 * row_q, row_q, d as i64];
            let dq = gpu.upload(&scatter(&qb, [b, sq, hq, d], qs, NAN_BF16));
            let dk = gpu.upload(&scatter(&kb, [b, skv, hkv, d], ks, NAN_BF16));
            let dv = gpu.upload(&scatter(&vb, [b, skv, hkv, d], ks, NAN_BF16));
            let o_init = scatter(&vec![0u16; qb.len()], [b, sq, hq, d], os, NAN_BF16);
            let dout = gpu.upload(&vec![NAN_BF16; o_init.len()]);
            let attn = if bf {
                crate::flash_attn_bf16_strided_out_checked
            } else {
                crate::flash_attn_f16_strided_out_checked
            };
            {
                let _g = AttentionStepGuard::new(policy, 1, 4);
                unsafe {
                    dk_set_attention_workspace(ws.ptr_mut(), cap);
                    let r = attn(
                        dq.ptr(),
                        qs[0] as usize,
                        qs[1] as usize,
                        dk.ptr(),
                        ks[0] as usize,
                        ks[1] as usize,
                        dv.ptr(),
                        ks[0] as usize,
                        ks[1] as usize,
                        dout.ptr_mut(),
                        os[0] as usize,
                        os[1] as usize,
                        b,
                        sq,
                        skv,
                        hq,
                        hkv,
                        d,
                        false,
                        s,
                    );
                    dk_set_attention_workspace(nm, 0);
                    r.unwrap_or_else(|e| panic!("{what}: {e}"));
                }
            }
            let raw = gpu.download(&dout);
            for (j, (&r, &m)) in raw.iter().zip(&o_init).enumerate() {
                if m == NAN_BF16 {
                    assert_eq!(r, NAN_BF16, "{what} wrote padding slot {j}");
                }
            }
            let (rel, abs) = if bf {
                (1.0 / 128.0, 3e-3)
            } else {
                (1.0 / 1024.0, 6e-4)
            };
            let scale = 1.0 / (d as f64).sqrt();
            for bi in 0..b {
                for h in 0..hq {
                    let hk = h / (hq / hkv);
                    for i in [0, 1, sq / 3, sq / 2 + 7, sq - 1] {
                        let qr = &qv[((bi * sq + i) * hq + h) * d..][..d];
                        let krow = |j: usize| ((bi * skv + j) * hkv + hk) * d;
                        let sc: Vec<f64> = (0..skv)
                            .map(|j| {
                                let kr = &kv[krow(j)..][..d];
                                qr.iter()
                                    .zip(kr)
                                    .map(|(&a, &c)| a as f64 * c as f64)
                                    .sum::<f64>()
                                    * scale
                            })
                            .collect();
                        let want = softmax_dot(&sc, |j, c| vv[krow(j) + c] as f64, d);
                        let at = (bi as i64 * os[0] + i as i64 * os[1] + h as i64 * os[2]) as usize;
                        for c in 0..d {
                            let g = if bf {
                                bf16_val(raw[at + c])
                            } else {
                                crate::xpu::testutil::f16_val(raw[at + c])
                            };
                            close(
                                g as f64,
                                want[c],
                                rel,
                                abs,
                                &format!("{what} [{bi},{i},{h},{c}]"),
                            );
                        }
                    }
                }
            }
        }
    }

    /// Online-softmax-free reference for one SDPA row: `scores` already scaled and biased.
    fn softmax_dot(scores: &[f64], vrow: impl Fn(usize, usize) -> f64, out_dim: usize) -> Vec<f64> {
        let m = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let p: Vec<f64> = scores.iter().map(|x| (x - m).exp()).collect();
        let l: f64 = p.iter().sum();
        (0..out_dim)
            .map(|c| {
                p.iter()
                    .enumerate()
                    .map(|(j, pj)| pj / l * vrow(j, c))
                    .sum()
            })
            .collect()
    }

    #[test]
    fn test_xpu_sdpa_rows_softmax_and_t5_bias() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();

        // dk_sdpa_f32 over contiguous [B, H, S, Dh].
        let (bb, h, sl, dh) = (2usize, 3usize, 37usize, 72usize);
        let n = bb * h * sl * dh;
        let (q, k, v) = (signed(n, 61, 2.0), signed(n, 62, 2.0), signed(n, 63, 1.0));
        let (dq, dk, dv) = (gpu.upload(&q), gpu.upload(&k), gpu.upload(&v));
        let dout = gpu.alloc::<f32>(n);
        for causal in [0, 1] {
            unsafe {
                dk_sdpa_f32(
                    dq.ptr().cast(),
                    dk.ptr().cast(),
                    dv.ptr().cast(),
                    dout.ptr_mut().cast(),
                    bb as i32,
                    h as i32,
                    sl as i32,
                    dh as i32,
                    causal,
                    s,
                )
            };
            let got = gpu.download::<f32>(&dout);
            for bh in 0..bb * h {
                for i in 0..sl {
                    let lim = if causal == 1 { i + 1 } else { sl };
                    let base = bh * sl * dh;
                    let sc: Vec<f64> = (0..lim)
                        .map(|j| {
                            (0..dh)
                                .map(|c| q[base + i * dh + c] as f64 * k[base + j * dh + c] as f64)
                                .sum::<f64>()
                                / (dh as f64).sqrt()
                        })
                        .collect();
                    let want = softmax_dot(&sc, |j, c| v[base + j * dh + c] as f64, dh);
                    for c in 0..dh {
                        close(
                            got[base + i * dh + c] as f64,
                            want[c],
                            1e-4,
                            1e-5,
                            "sdpa_f32",
                        );
                    }
                }
            }
        }

        // dk_strided_sdpa_f32 reading Q, K, V out of one packed [b, s, 3 * heads * hd] buffer.
        let (bb, sl, heads, hd, sm) = (2usize, 29usize, 3usize, 40usize, 0.37f32);
        let row = 3 * heads * hd;
        let qkv = signed(bb * sl * row, 64, 2.0);
        let dqkv = gpu.upload(&qkv);
        let dout = gpu.alloc::<f32>(bb * sl * heads * hd);
        let base = dqkv.ptr() as *const f32;
        unsafe {
            dk_strided_sdpa_f32(
                base,
                row as i64,
                base.add(heads * hd),
                row as i64,
                base.add(2 * heads * hd),
                row as i64,
                dout.ptr_mut().cast(),
                bb as i32,
                sl as i32,
                heads as i32,
                hd as i32,
                sm,
                1,
                s,
            )
        };
        let got = gpu.download::<f32>(&dout);
        for b in 0..bb {
            for hh in 0..heads {
                for i in 0..sl {
                    let at = |t: usize, part: usize, c: usize| {
                        qkv[(b * sl + t) * row + part * heads * hd + hh * hd + c] as f64
                    };
                    let sc: Vec<f64> = (0..=i)
                        .map(|j| (0..hd).map(|c| at(i, 0, c) * sm as f64 * at(j, 1, c)).sum())
                        .collect();
                    let want = softmax_dot(&sc, |j, c| at(j, 2, c), hd);
                    for c in 0..hd {
                        let g = got[((b * sl + i) * heads + hh) * hd + c] as f64;
                        close(g, want[c], 1e-4, 1e-5, "strided_sdpa_f32");
                    }
                }
            }
        }

        // dk_masked_biased_sdpa_bf16: per-head bias with valid lengths (one batch with none
        // valid keeps key 0), then a shared bias head with a causal mask.
        let (bb, sl, heads, hd) = (2usize, 23usize, 2usize, 64usize);
        let n = bb * sl * heads * hd;
        let (qb, qv) = bf16_vec(n, 65, 1.0);
        let (kb, kv) = bf16_vec(n, 66, 1.0);
        let (vb, vv) = bf16_vec(n, 67, 1.0);
        let bias = signed(heads * sl * sl, 68, 2.0);
        let (dq, dk, dv) = (gpu.upload(&qb), gpu.upload(&kb), gpu.upload(&vb));
        let dbias = gpu.upload(&bias);
        let dlens = gpu.upload(&[17i32, 0]);
        let dout = gpu.alloc::<u16>(n);
        let rs = (heads * hd) as i64;
        for (bias_heads, causal, lens, sm) in [(2i32, 0i32, true, 1.0f32), (1, 1, false, 0.125)] {
            unsafe {
                dk_masked_biased_sdpa_bf16(
                    dq.ptr(),
                    rs,
                    dk.ptr(),
                    rs,
                    dv.ptr(),
                    rs,
                    dbias.ptr().cast(),
                    bias_heads,
                    if lens {
                        dlens.ptr().cast()
                    } else {
                        std::ptr::null()
                    },
                    dout.ptr_mut(),
                    bb as i32,
                    sl as i32,
                    heads as i32,
                    hd as i32,
                    sm,
                    causal,
                    s,
                )
            };
            let got = gpu.download_bf16(&dout);
            for b in 0..bb {
                for hh in 0..heads {
                    for i in 0..sl {
                        let mut lim = if lens { [17usize, 0][b] } else { sl };
                        if causal == 1 {
                            lim = lim.min(i + 1);
                        }
                        let lim = lim.max(1);
                        let at = |x: &[f32], t: usize, c: usize| {
                            x[((b * sl + t) * heads + hh) * hd + c] as f64
                        };
                        let bh = if bias_heads == 1 { 0 } else { hh };
                        let sc: Vec<f64> = (0..lim)
                            .map(|j| {
                                (0..hd)
                                    .map(|c| at(&qv, i, c) * sm as f64 * at(&kv, j, c))
                                    .sum::<f64>()
                                    + bias[(bh * sl + i) * sl + j] as f64
                            })
                            .collect();
                        let want = softmax_dot(&sc, |j, c| at(&vv, j, c), hd);
                        for c in 0..hd {
                            let g = got[((b * sl + i) * heads + hh) * hd + c] as f64;
                            close(g, want[c], 1.0 / 128.0, 2e-3, "masked_biased_sdpa");
                        }
                    }
                }
            }
        }

        // T5 relative-position buckets, bit-exact against the same FP32 bucket formula.
        let (sl, heads, nb, maxd) = (140usize, 3usize, 32i32, 128i32);
        let table = signed(nb as usize * heads, 69, 1.0);
        let dtable = gpu.upload(&table);
        let dbias = gpu.alloc::<f32>(heads * sl * sl);
        unsafe {
            dk_t5_rel_pos_bias_f32(
                dtable.ptr().cast(),
                dbias.ptr_mut().cast(),
                sl as i32,
                heads as i32,
                nb,
                maxd,
                s,
            )
        };
        let got = gpu.download::<f32>(&dbias);
        let half = nb / 2;
        let max_exact = half / 2;
        for h in 0..heads {
            for i in 0..sl {
                for j in 0..sl {
                    let rel = j as i32 - i as i32;
                    let mut bucket = if rel > 0 { half } else { 0 };
                    let a = rel.abs();
                    if a < max_exact {
                        bucket += a;
                    } else {
                        let ratio = a as f32 / max_exact as f32;
                        let denom = (maxd as f32 / max_exact as f32).ln();
                        let val =
                            max_exact + (ratio.ln() / denom * (half - max_exact) as f32) as i32;
                        bucket += val.min(half - 1);
                    }
                    let want = table[bucket as usize * heads + h];
                    assert_eq!(got[(h * sl + i) * sl + j], want, "t5 bias h{h} q{i} k{j}");
                }
            }
        }

        // In-place BF16 row softmax.
        let (rows, cols) = (3usize, 1000usize);
        let (xb, xv) = bf16_vec(rows * cols, 70, 6.0);
        let dx = gpu.upload(&xb);
        unsafe { dk_softmax_rows_bf16(dx.ptr_mut(), rows as i32, cols as i32, s) };
        let got = gpu.download_bf16(&dx);
        for r in 0..rows {
            let x = &xv[r * cols..][..cols];
            let m = x.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let l: f64 = x.iter().map(|&v| (v as f64 - m).exp()).sum();
            for c in 0..cols {
                let want = (x[c] as f64 - m).exp() / l;
                close(
                    got[r * cols + c] as f64,
                    want,
                    1.0 / 128.0,
                    1e-7,
                    "softmax_rows",
                );
            }
        }
    }

    /// Reference decode for one query head: `keys` / `vals` give row t of its KV head.
    fn decode_ref(
        qrow: &[f32],
        len: usize,
        key: impl Fn(usize, usize) -> f64,
        val: impl Fn(usize, usize) -> f64,
        dims: usize,
    ) -> Vec<f64> {
        let scale = 1.0 / (qrow.len() as f64).sqrt();
        let sc: Vec<f64> = (0..len)
            .map(|t| (0..dims).map(|c| qrow[c] as f64 * key(t, c)).sum::<f64>() * scale)
            .collect();
        if len == 0 {
            return vec![0.0; dims];
        }
        softmax_dot(&sc, val, dims)
    }

    #[test]
    fn test_xpu_decode_attention_and_kv_cache() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let nm = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                dk_fa2_splitkv_scratch_bytes(1, 32, 128, 64),
                8192 + 1_048_576
            );
            assert_eq!(dk_fa2_splitkv_scratch_bytes(0, 0, 0, 0), 512);
            assert_eq!(dk_fa2_splitkv_scratch_bytes(2, 3, 64, 500), 3072 + 196_608);
        }

        // Split-KV decode: batch 2 with its own cache positions, GQA 8:2, fused append.
        let (b, hq, hkv, hd, maxl) = (2usize, 8usize, 2usize, 128usize, 50usize);
        let kvn = b * maxl * hkv * hd;
        let (kcb, kcv) = bf16_vec(kvn, 71, 2.0);
        let (vcb, vcv) = bf16_vec(kvn, 72, 1.0);
        let (qb, qv) = bf16_vec(b * hq * hd, 73, 2.0);
        let (knb, knv) = bf16_vec(b * hkv * hd, 74, 2.0);
        let (vnb, vnv) = bf16_vec(b * hkv * hd, 75, 1.0);
        let (dkc, dvc) = (gpu.upload(&kcb), gpu.upload(&vcb));
        let (dq, dkn, dvn) = (gpu.upload(&qb), gpu.upload(&knb), gpu.upload(&vnb));
        let scratch = gpu.alloc::<u8>(4096);
        let dout = gpu.alloc::<u16>(b * hq * hd);
        let kv_st = [(maxl * hkv * hd) as i64, (hkv * hd) as i64, hd as i64];
        for (with_new, pos) in [(true, [17i32, 33]), (false, [5, 49])] {
            let dpos = gpu.upload(&pos);
            let (kn, vn) = if with_new {
                (dkn.ptr(), dvn.ptr())
            } else {
                (std::ptr::null(), std::ptr::null())
            };
            let ran = unsafe {
                dk_fa2_splitkv_decode(
                    dq.ptr(),
                    dkc.ptr_mut(),
                    dvc.ptr_mut(),
                    kv_st[0],
                    kv_st[1],
                    kv_st[2],
                    kn,
                    vn,
                    (hkv * hd) as i64,
                    (hkv * hd) as i64,
                    hd as i64,
                    dpos.ptr().cast(),
                    dout.ptr_mut(),
                    scratch.ptr_mut(),
                    b as i32,
                    maxl as i32,
                    hq as i32,
                    hkv as i32,
                    hd as i32,
                    0,
                    1,
                    s,
                )
            };
            assert!(ran);
            let got = gpu.download_bf16(&dout);
            let kc_now = gpu.download(&dkc);
            for bi in 0..b {
                let p = pos[bi] as usize;
                for h in 0..hq {
                    let hk = h / (hq / hkv);
                    let row = |src: &[f32], new: &[f32], t: usize, c: usize| {
                        if with_new && t == p {
                            new[(bi * hkv + hk) * hd + c] as f64
                        } else {
                            src[((bi * maxl + t) * hkv + hk) * hd + c] as f64
                        }
                    };
                    let len = if with_new { p + 1 } else { p };
                    let want = decode_ref(
                        &qv[(bi * hq + h) * hd..][..hd],
                        len,
                        |t, c| row(&kcv, &knv, t, c),
                        |t, c| row(&vcv, &vnv, t, c),
                        hd,
                    );
                    for c in 0..hd {
                        close(
                            got[(bi * hq + h) * hd + c] as f64,
                            want[c],
                            1.0 / 128.0,
                            2e-3,
                            "splitkv",
                        );
                    }
                }
                // The new row is appended at the batch's position; other rows are untouched.
                for t in 0..maxl {
                    for c in 0..hkv * hd {
                        let at = (bi * maxl + t) * hkv * hd + c;
                        let want = if with_new && t == p {
                            knb[bi * hkv * hd + c]
                        } else {
                            kcb[at]
                        };
                        assert_eq!(kc_now[at], want, "k cache b{bi} t{t} c{c}");
                    }
                }
            }
            if with_new {
                gpu.write(&dkc, &kcb);
                gpu.write(&dvc, &vcb);
            }
        }
        let dpos = gpu.upload(&[3i32, 3]);
        for (hd_bad, scr) in [(96i32, scratch.ptr_mut()), (128, nm)] {
            let ran = unsafe {
                dk_fa2_splitkv_decode(
                    dq.ptr(),
                    dkc.ptr_mut(),
                    dvc.ptr_mut(),
                    kv_st[0],
                    kv_st[1],
                    kv_st[2],
                    std::ptr::null(),
                    std::ptr::null(),
                    0,
                    0,
                    0,
                    dpos.ptr().cast(),
                    dout.ptr_mut(),
                    scr,
                    b as i32,
                    maxl as i32,
                    hq as i32,
                    hkv as i32,
                    hd_bad,
                    0,
                    1,
                    s,
                )
            };
            assert!(!ran);
        }

        // GQA decode fallback: batch 1, [max_kv_len, hkv, hd] caches, position from the device.
        // head_dim 1600 needs two launches to keep the partial rows within 48 KiB of local memory.
        for hd in [64usize, 1600] {
            let (hq, hkv, maxl, pos) = (4usize, 1usize, 30usize, 12usize);
            let (kcb, kcv) = bf16_vec(maxl * hkv * hd, 76, 2.0);
            let (vcb, vcv) = bf16_vec(maxl * hkv * hd, 77, 1.0);
            let (qb, qv) = bf16_vec(hq * hd, 78, 2.0);
            let (knb, knv) = bf16_vec(hkv * hd, 79, 2.0);
            let (vnb, vnv) = bf16_vec(hkv * hd, 80, 1.0);
            let (dkc, dvc) = (gpu.upload(&kcb), gpu.upload(&vcb));
            let (dq, dkn, dvn) = (gpu.upload(&qb), gpu.upload(&knb), gpu.upload(&vnb));
            let dpos = gpu.upload(&[pos as i32]);
            let dout = gpu.alloc::<u16>(hq * hd);
            unsafe {
                dk_gqa_decode_fallback_bf16(
                    dq.ptr(),
                    dkc.ptr_mut(),
                    dvc.ptr_mut(),
                    dkn.ptr(),
                    dvn.ptr(),
                    dpos.ptr().cast(),
                    dout.ptr_mut(),
                    maxl as i32,
                    hq as i32,
                    hkv as i32,
                    hd as i32,
                    s,
                )
            };
            let got = gpu.download_bf16(&dout);
            for h in 0..hq {
                let row = |src: &[f32], new: &[f32], t: usize, c: usize| {
                    if t == pos {
                        new[c] as f64
                    } else {
                        src[t * hd + c] as f64
                    }
                };
                let want = decode_ref(
                    &qv[h * hd..][..hd],
                    pos + 1,
                    |t, c| row(&kcv, &knv, t, c),
                    |t, c| row(&vcv, &vnv, t, c),
                    hd,
                );
                for c in 0..hd {
                    close(
                        got[h * hd + c] as f64,
                        want[c],
                        1.0 / 128.0,
                        2e-3,
                        "gqa_decode_fallback",
                    );
                }
            }
            assert_eq!(&gpu.download(&dvc)[pos * hd..(pos + 1) * hd], &vnb[..]);
        }

        // Prefill KV-cache write from strided rows.
        let (seq, width, stride, start, maxl) = (5usize, 48usize, 100usize, 3usize, 10usize);
        let src_k: Vec<u16> = (0..seq * stride).map(|i| i as u16).collect();
        let src_v: Vec<u16> = (0..seq * stride).map(|i| 40000 - i as u16).collect();
        let (dsk, dsv) = (gpu.upload(&src_k), gpu.upload(&src_v));
        let (dkc, dvc) = (
            gpu.upload(&vec![7u16; maxl * width]),
            gpu.upload(&vec![7u16; maxl * width]),
        );
        unsafe {
            dk_kv_cache_write_prefill_bf16(
                dsk.ptr(),
                dsv.ptr(),
                stride as i64,
                dkc.ptr_mut(),
                dvc.ptr_mut(),
                start as i32,
                seq as i32,
                width as i32,
                s,
            )
        };
        let (kc, vc) = (gpu.download(&dkc), gpu.download(&dvc));
        for t in 0..maxl {
            for c in 0..width {
                let (wk, wv) = if (start..start + seq).contains(&t) {
                    (
                        src_k[(t - start) * stride + c],
                        src_v[(t - start) * stride + c],
                    )
                } else {
                    (7, 7)
                };
                assert_eq!(
                    (kc[t * width + c], vc[t * width + c]),
                    (wk, wv),
                    "kv prefill t{t} c{c}"
                );
            }
        }
    }

    /// Candidates CUDA's 64 x 256 first stage produces: the top 4 of each block's strided shard,
    /// larger value first and the smaller index among equal values, padded with (-1e30, -1).
    fn sampler_candidates(logits: &[f32]) -> Vec<(f32, i32)> {
        let mut out = Vec::new();
        for bid in 0..64usize {
            let mut shard: Vec<(f32, i32)> = (0..logits.len())
                .filter(|i| (i / 256) % 64 == bid && logits[*i] > -1e30)
                .map(|i| (logits[i], i as i32))
                .collect();
            shard.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
            shard.resize(4.max(shard.len()), (-1e30, -1));
            out.extend_from_slice(&shard[..4]);
        }
        out
    }

    /// CUDA's second stage in f32: returns the chosen token and the advanced RNG state.
    fn sample_ref(
        cands: &[(f32, i32)],
        rng: u64,
        temperature: f32,
        top_k: i32,
        top_p: f32,
    ) -> (i32, u64) {
        let mut sorted: Vec<(f32, i32)> = cands.iter().copied().filter(|c| c.1 >= 0).collect();
        sorted.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
        let eff_k = if top_k > 0 && top_k < 64 {
            top_k as usize
        } else {
            64
        };
        sorted.truncate(eff_k);
        let inv_t = 1.0f32 / temperature;
        let max_logit = sorted[0].0 * inv_t;
        let probs: Vec<f32> = sorted
            .iter()
            .map(|c| c.0.mul_add(inv_t, -max_logit).exp())
            .collect();
        let sum_p: f32 = probs.iter().fold(0.0, |a, &p| a + p);
        let mut keep = probs.len();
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
        let kept: f32 = probs[..keep].iter().fold(0.0, |a, &p| a + p);
        let mut st = if rng == 0 { 0x9e37_79b9_7f4a_7c15 } else { rng };
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        let rnd = st.wrapping_mul(0x2545_F491_4F6C_DD1D);
        let u = ((rnd >> 40) as f32 * (1.0 / 16_777_216.0)) * kept;
        let mut acc = 0.0f32;
        for k in 0..keep {
            acc += probs[k];
            if u <= acc || k == keep - 1 {
                return (sorted[k].1, st);
            }
        }
        unreachable!()
    }

    #[test]
    fn test_xpu_llm_sampler_matches_cuda_semantics() {
        let Some(gpu) = Gpu::open() else { return };
        let s = gpu.stream();
        let vocab = 70_001usize;
        let mut logits: Vec<u16> = signed(vocab, 81, 6.0)
            .iter()
            .map(|&v| bf16_bits(v))
            .collect();
        // Two equal maxima: greedy picks the smaller index. One block's shard holds five of the
        // largest values, so its fifth (6.75) is not a candidate.
        logits[30_001] = bf16_bits(9.5);
        logits[777] = bf16_bits(9.5);
        for (j, v) in [7.0f32, 7.5, 7.25, 6.75, 8.0].iter().enumerate() {
            logits[100 + j * 16_384] = bf16_bits(*v);
        }
        let vals: Vec<f32> = logits.iter().map(|&h| bf16_val(h)).collect();
        let dl = gpu.upload(&logits);
        let scratch = gpu.alloc::<u8>(2048);
        let (cur, gen) = (gpu.alloc::<i32>(1), gpu.upload(&[-1i32; 4]));
        let (step, pos) = (gpu.upload(&[2i32]), gpu.upload(&[10i32]));
        let rng = gpu.upload(&[0u64]);
        let call = |do_sample: i32, t: f32, k: i32, p: f32| unsafe {
            dk_llm_sample_token_bf16(
                dl.ptr(),
                scratch.ptr_mut(),
                cur.ptr_mut().cast(),
                gen.ptr_mut().cast(),
                step.ptr_mut().cast(),
                pos.ptr_mut().cast(),
                rng.ptr_mut().cast(),
                vocab as i32,
                4,
                do_sample,
                t,
                k,
                p,
                s,
            )
        };

        // Greedy (do_sample = 0, and the temperature / top_k == 1 shortcuts): exact argmax,
        // counters advance, gen_ids is written only below max_steps, the RNG is untouched.
        call(0, 1.0, 0, 1.0);
        call(1, 1e-6, 40, 0.9);
        call(1, 1.0, 1, 0.9);
        assert_eq!(gpu.download(&cur), vec![777]);
        assert_eq!(gpu.download(&gen), vec![-1, -1, 777, 777]);
        assert_eq!(gpu.download(&step), vec![5]);
        assert_eq!(gpu.download(&pos), vec![13]);
        assert_eq!(gpu.download(&rng), vec![0]);

        let cands = sampler_candidates(&vals);
        assert!(!cands.iter().any(|c| c.1 == 100 + 3 * 16_384));
        let mut state = 0u64;
        let mut seen = std::collections::HashSet::new();
        for (i, (t, k, p)) in [(0.8f32, 40i32, 0.9f32), (1.5, 0, 1.0), (2.0, 7, 0.5)]
            .iter()
            .cycle()
            .take(24)
            .enumerate()
        {
            call(1, *t, *k, *p);
            let (want_tok, want_state) = sample_ref(&cands, state, *t, *k, *p);
            state = want_state;
            assert_eq!(gpu.download(&rng), vec![state], "rng after draw {i}");
            assert_eq!(gpu.download(&cur), vec![want_tok], "token of draw {i}");
            seen.insert(want_tok);
        }
        assert!(seen.len() > 4, "sampling should vary: {seen:?}");
        assert_eq!(gpu.download(&step), vec![29]);
        assert_eq!(gpu.download(&pos), vec![37]);
    }
}
