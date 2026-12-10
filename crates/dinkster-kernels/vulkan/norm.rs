//! RMSNorm, LayerNorm, softmax, RoPE, AdaLN modulation and gated-residual kernels
//! (`kernels.cu` sections 2, 3 and 9, the NextDiT/WanVAE helpers of `vae3d_dit_te.cu`, the fused
//! QK-norm kernels of `implicit_conv.cu` and the PDD head combine of `quant4.cu`).
//!
//! Row kernels (`norm_rows.comp`) run one 256-wide workgroup per row and per-head kernels
//! (`norm_heads.comp`) one 64-wide workgroup per (row, head); both reduce in FP32 through shared
//! memory. Everything else is an elementwise grid-stride loop (`norm_elem.comp`).

use super::shaders::{
    NORM_BIAS_RESIDUAL, NORM_DUAL_QKV_JOINT_PACK, NORM_FLUX_MLP_ACT, NORM_GATED_RESIDUAL_ADALN,
    NORM_HEAD_SIGMOID_GATE, NORM_LN, NORM_LN_ADALN, NORM_PDD_COMBINE, NORM_QK_ROPE_2X2_INPLACE,
    NORM_QK_ROPE_SPLIT_HALF, NORM_RESIDUAL, NORM_RMS, NORM_RMS_ADALN_SEG, NORM_RMS_MODULATE,
    NORM_RMS_ROPE_2X2_HEAD, NORM_RMS_ROPE_2X2_ROW, NORM_RMS_TANH_GATED, NORM_RMS_TANH_RESID_MOD,
    NORM_ROPE_PER_HEAD, NORM_SCALE_SHIFT_SEG, NORM_SOFTMAX, NORM_STRIDED_RMS_ROPE, NORM_VISION_ACT,
    NORM_WAN_RMS, NORM_ZERO_MASKED_TAIL,
};
use super::{addr, elems, launch, rows, stream, DT_BF16, DT_F16, DT_F32};
use dinkster_hal::vulkan::{grid, Kernel};
use std::ffi::c_void;

// Argument blocks, field for field the `Args` push constants of the matching shader variant.

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsArgs {
    x: u64,
    w: u64,
    out: u64,
    rows: u64,
    dim: u64,
    eps: f32,
    add_one: i32,
    dt: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LnArgs {
    x: u64,
    w: u64,
    b: u64,
    out: u64,
    rows: u64,
    dim: u64,
    eps: f32,
    dt: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsAdalnSegArgs {
    x: u64,
    w: u64,
    shift: u64,
    scale: u64,
    seg: u64,
    out: u64,
    rows: u64,
    dim: u64,
    eps: f32,
    out_f32: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct StridedRmsRopeArgs {
    src: u64,
    src_stride: u64,
    w: u64,
    cos: u64,
    sin: u64,
    dst: u64,
    rows: u64,
    dim: u64,
    heads: i32,
    head_dim: i32,
    eps: f32,
    has_rope: i32,
}

/// `NORM_RMS_ROPE_2X2_ROW`; `mode` is 1 to RMS-normalize the whole row first.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Rope2x2Args {
    src: u64,
    src_b: i64,
    src_s: i64,
    w: u64,
    freqs: u64,
    dst: u64,
    dst_b: i64,
    dst_s: i64,
    rows: u32,
    s_count: i32,
    heads: i32,
    head_dim: i32,
    mode: i32,
    freqs_b: i32,
    rot_pairs: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Rope2x2HeadArgs {
    src: u64,
    src_b: i64,
    src_s: i64,
    w: u64,
    freqs: u64,
    dst: u64,
    dst_b: i64,
    dst_s: i64,
    rows: u32,
    s_count: i32,
    heads: i32,
    head_dim: i32,
    freqs_b: i32,
    rot_pairs: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LnAdalnArgs {
    x: u64,
    w: u64,
    b: u64,
    shift: u64,
    scale: u64,
    base_shift: u64,
    base_scale: u64,
    out: u64,
    shift_b: i64,
    shift_s: i64,
    scale_b: i64,
    scale_s: i64,
    rows: u32,
    mod_s: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    pad: i32,
}

/// `NORM_RMS_MODULATE` (x, w, scale, out) and `NORM_RMS_TANH_GATED` (x, branch, w, gate).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsRowArgs {
    p0: u64,
    p1: u64,
    p2: u64,
    p3: u64,
    b_stride: i64,
    rows: u32,
    s_count: i32,
    dim: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsTanhResidModArgs {
    x: u64,
    branch: u64,
    res_w: u64,
    gate: u64,
    mod_w: u64,
    scale: u64,
    out: u64,
    gate_b: i64,
    scale_b: i64,
    rows: u32,
    s_count: i32,
    dim: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WanRmsArgs {
    x: u64,
    gamma: u64,
    out: u64,
    rows: u64,
    c: i32,
    apply_silu: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SoftmaxArgs {
    x: u64,
    rows: u32,
    cols: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkSplitArgs {
    q: u64,
    q_ss: i64,
    k: u64,
    k_ss: i64,
    qw: u64,
    kw: u64,
    cos: u64,
    sin: u64,
    seq_len: u64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    dt: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkInplaceArgs {
    qkv: u64,
    qkv_b: i64,
    qkv_s: i64,
    k_out: u64,
    qw: u64,
    kw: u64,
    freqs: u64,
    k_off: i32,
    freqs_b: i32,
    rot_pairs: i32,
    rows: u32,
    s_count: i32,
    n_q: i32,
    n_kv: i32,
    head_dim: i32,
    eps: f32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct JointPackArgs {
    qkv: u64,
    qkv_b: i64,
    qkv_s: i64,
    qw: u64,
    kw: u64,
    pe: u64,
    jq: u64,
    jk: u64,
    jv: u64,
    joint_b: i64,
    freqs_b: i32,
    rot_pairs: i32,
    b_count: i32,
    s_len: i32,
    s_off: i32,
    heads: i32,
    head_dim: i32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ScaleShiftSegArgs {
    x: u64,
    shift: u64,
    scale: u64,
    seg: u64,
    out: u64,
    total: u64,
    dim: u64,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct HeadGateArgs {
    out: u64,
    gate: u64,
    total: u64,
    inner: u64,
    heads: i32,
    head_dim: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RopePerHeadArgs {
    x: u64,
    cos: u64,
    sin: u64,
    total: u64,
    pairs: i32,
    head_dim: i32,
    split_pe: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ResidualArgs {
    x: u64,
    branch: u64,
    gate: u64,
    seg: u64,
    total: u64,
    dim: u64,
    dt: i32,
    dt_gate: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GatedResidualAdalnArgs {
    x: u64,
    branch: u64,
    branch_b: i64,
    branch_s: i64,
    gate: u64,
    gate_b: i64,
    gate_s: i64,
    base_gate: u64,
    total: u64,
    mod_s: i32,
    s_count: i32,
    dim: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FluxMlpActArgs {
    src: u64,
    src_stride: i64,
    dst: u64,
    dst_stride: i64,
    total: u64,
    hidden: i32,
    act: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct BiasResidualArgs {
    y: u64,
    bias: u64,
    resid: u64,
    total: u64,
    cols: i32,
    resid_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ZeroTailArgs {
    x: u64,
    lens: u64,
    total: u64,
    s_len: i32,
    dim: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VisionActArgs {
    x: u64,
    out: u64,
    n: u64,
    act: i32,
    pad: i32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PddArgs {
    raw: u64,
    out: u64,
    total: u64,
    steps: i32,
    patch_dim: i32,
    w: [f32; 8],
}

unsafe fn rms_norm(
    x: u64,
    w: u64,
    out: u64,
    n_rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    dt: i32,
    st: *mut c_void,
) {
    if n_rows <= 0 {
        return;
    }
    let args = RmsArgs {
        x,
        w,
        out,
        rows: n_rows as u64,
        dim: dim.max(0) as u64,
        eps,
        add_one,
        dt,
        pad: 0,
    };
    launch(stream(st), &NORM_RMS, &args, rows(n_rows as u64));
}

unsafe fn layer_norm(
    x: u64,
    w: u64,
    b: u64,
    out: u64,
    n_rows: i64,
    dim: i64,
    eps: f32,
    dt: i32,
    st: *mut c_void,
) {
    if n_rows <= 0 {
        return;
    }
    let args = LnArgs {
        x,
        w,
        b,
        out,
        rows: n_rows as u64,
        dim: dim.max(0) as u64,
        eps,
        dt,
    };
    launch(stream(st), &NORM_LN, &args, rows(n_rows as u64));
}

unsafe fn residual(
    x: u64,
    branch: u64,
    gate: u64,
    seg: u64,
    n_rows: i64,
    dim: i64,
    dt: i32,
    dt_gate: i32,
    st: *mut c_void,
) {
    let total = n_rows * dim;
    if total <= 0 {
        return;
    }
    let args = ResidualArgs {
        x,
        branch,
        gate,
        seg,
        total: total as u64,
        dim: dim as u64,
        dt,
        dt_gate,
    };
    launch(stream(st), &NORM_RESIDUAL, &args, elems(total as u64));
}

unsafe fn qk_rms_rope_split_half(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    dt: i32,
    st: *mut c_void,
) {
    let heads = (h_q + h_k).max(0) as u64;
    if seq_len <= 0 || heads == 0 {
        return;
    }
    let args = QkSplitArgs {
        q: addr(q_base),
        q_ss: q_stride_s,
        k: addr(k_base),
        k_ss: k_stride_s,
        qw: addr(q_norm_w),
        kw: addr(k_norm_w),
        cos: addr(cos_table),
        sin: addr(sin_table),
        seq_len: seq_len as u64,
        h_q,
        h_k,
        head_dim,
        rot_dim,
        eps,
        add_one,
        dt,
        pad: 0,
    };
    launch(
        stream(st),
        &NORM_QK_ROPE_SPLIT_HALF,
        &args,
        grid(seq_len as u64 * heads),
    );
}

/// Launches `NORM_RMS_MODULATE` or `NORM_RMS_TANH_GATED` (pointers in their `Args` order) over
/// `b_count * s_count` rows.
unsafe fn rms_row(
    k: &'static Kernel,
    p: [u64; 4],
    b_stride: i64,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    st: *mut c_void,
) {
    let n_rows = b_count.wrapping_mul(s_count);
    if n_rows <= 0 || dim <= 0 {
        return;
    }
    let args = RmsRowArgs {
        p0: p[0],
        p1: p[1],
        p2: p[2],
        p3: p[3],
        b_stride,
        rows: n_rows as u32,
        s_count,
        dim,
        eps,
    };
    launch(stream(st), k, &args, rows(n_rows as u64));
}

pub unsafe fn dk_rms_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    rms_norm(
        addr(x),
        addr(w_bf16),
        addr(out),
        rows,
        dim,
        eps,
        add_one,
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_rms_norm_f16(
    x: *const c_void,
    w_f16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    rms_norm(
        addr(x),
        addr(w_f16),
        addr(out),
        rows,
        dim,
        eps,
        add_one,
        DT_F16,
        stream,
    );
}

pub unsafe fn dk_layer_norm_bf16(
    x: *const c_void,
    w_bf16: *const c_void,
    b_bf16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(
        addr(x),
        addr(w_bf16),
        addr(b_bf16),
        addr(out),
        rows,
        dim,
        eps,
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_layer_norm_f16(
    x: *const c_void,
    w_f16: *const c_void,
    b_f16: *const c_void,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(
        addr(x),
        addr(w_f16),
        addr(b_f16),
        addr(out),
        rows,
        dim,
        eps,
        DT_F16,
        stream,
    );
}

pub unsafe fn dk_layer_norm_f32(
    x: *const f32,
    w: *const f32,
    b: *const f32,
    out: *mut f32,
    rows: i64,
    dim: i64,
    eps: f32,
    stream: *mut c_void,
) {
    layer_norm(
        addr(x),
        addr(w),
        addr(b),
        addr(out),
        rows,
        dim,
        eps,
        DT_F32,
        stream,
    );
}

/// `seg_ids` is required: row `m` uses table row `seg_ids[m]` of `shift_table`/`scale_table`.
pub unsafe fn dk_rms_adaln_segmented_bf16(
    x: *const c_void,
    norm_w_bf16: *const c_void,
    shift_table: *const f32,
    scale_table: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    eps: f32,
    out_is_f32: i32,
    stream: *mut c_void,
) {
    if rows <= 0 {
        return;
    }
    let args = RmsAdalnSegArgs {
        x: addr(x),
        w: addr(norm_w_bf16),
        shift: addr(shift_table),
        scale: addr(scale_table),
        seg: addr(seg_ids),
        out: addr(out),
        rows: rows as u64,
        dim: dim.max(0) as u64,
        eps,
        out_f32: (out_is_f32 != 0) as i32,
    };
    launch(
        self::stream(stream),
        &NORM_RMS_ADALN_SEG,
        &args,
        super::rows(rows as u64),
    );
}

pub unsafe fn dk_scale_shift_segmented_bf16(
    x: *const c_void,
    shift_table: *const f32,
    scale_table: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    let total = rows * dim;
    if total <= 0 {
        return;
    }
    let args = ScaleShiftSegArgs {
        x: addr(x),
        shift: addr(shift_table),
        scale: addr(scale_table),
        seg: addr(seg_ids),
        out: addr(out),
        total: total as u64,
        dim: dim as u64,
    };
    launch(
        self::stream(stream),
        &NORM_SCALE_SHIFT_SEG,
        &args,
        elems(total as u64),
    );
}

pub unsafe fn dk_apply_head_sigmoid_gate_bf16(
    out: *mut c_void,
    gate_logits: *const c_void,
    rows: i64,
    heads: i32,
    head_dim: i32,
    stream: *mut c_void,
) {
    let inner = heads as i64 * head_dim as i64;
    let total = rows * inner;
    if total <= 0 {
        return;
    }
    let args = HeadGateArgs {
        out: addr(out),
        gate: addr(gate_logits),
        total: total as u64,
        inner: inner as u64,
        heads,
        head_dim,
    };
    launch(
        self::stream(stream),
        &NORM_HEAD_SIGMOID_GATE,
        &args,
        elems(total as u64),
    );
}

pub unsafe fn dk_rope_per_head_bf16(
    x: *mut c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    rows: i64,
    heads: i32,
    head_dim: i32,
    split_pe: i32,
    stream: *mut c_void,
) {
    let pairs = head_dim / 2;
    let total = rows * heads as i64 * pairs as i64;
    if total <= 0 {
        return;
    }
    let args = RopePerHeadArgs {
        x: addr(x),
        cos: addr(cos_table),
        sin: addr(sin_table),
        total: total as u64,
        pairs,
        head_dim,
        split_pe,
        pad: 0,
    };
    launch(
        self::stream(stream),
        &NORM_ROPE_PER_HEAD,
        &args,
        elems(total as u64),
    );
}

/// `x[m, d] += gate_table[seg_ids[m] * dim + d] * branch[m, d]`.
pub unsafe fn dk_gated_residual_segmented_bf16(
    x: *mut c_void,
    branch: *const c_void,
    gate_table: *const f32,
    seg_ids: *const i32,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    residual(
        addr(x),
        addr(branch),
        addr(gate_table),
        addr(seg_ids),
        rows,
        dim,
        DT_BF16,
        DT_F32,
        stream,
    );
}

/// `x[m, d] += scale[d] * branch[m, d]`.
pub unsafe fn dk_scaled_residual_f16(
    x: *mut c_void,
    branch: *const c_void,
    scale: *const f32,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    residual(
        addr(x),
        addr(branch),
        addr(scale),
        0,
        rows,
        dim,
        DT_F16,
        DT_F32,
        stream,
    );
}

/// `x[m, d] += gate[d] * branch[m, d]` with a BF16 gate row.
pub unsafe fn dk_uniform_gated_residual_bf16(
    x: *mut c_void,
    branch: *const c_void,
    gate_bf16: *const c_void,
    rows: i64,
    dim: i64,
    stream: *mut c_void,
) {
    residual(
        addr(x),
        addr(branch),
        addr(gate_bf16),
        0,
        rows,
        dim,
        DT_BF16,
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_qk_rms_rope_split_half_bf16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    qk_rms_rope_split_half(
        q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len,
        h_q, h_k, head_dim, rot_dim, eps, add_one, DT_BF16, stream,
    );
}

pub unsafe fn dk_qk_rms_rope_split_half_f16(
    q_base: *mut c_void,
    q_stride_s: i64,
    k_base: *mut c_void,
    k_stride_s: i64,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    seq_len: i64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    rot_dim: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    qk_rms_rope_split_half(
        q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w, cos_table, sin_table, seq_len,
        h_q, h_k, head_dim, rot_dim, eps, add_one, DT_F16, stream,
    );
}

/// RoPE runs only when both `cos_table` and `sin_table` are given.
pub unsafe fn dk_strided_rms_split_rope_bf16(
    src: *const c_void,
    src_stride: i64,
    rms_w_bf16: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    dst: *mut c_void,
    rows: i64,
    dim: i64,
    heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if rows <= 0 || dim <= 0 {
        return;
    }
    let args = StridedRmsRopeArgs {
        src: addr(src),
        src_stride: src_stride as u64,
        w: addr(rms_w_bf16),
        cos: addr(cos_table),
        sin: addr(sin_table),
        dst: addr(dst),
        rows: rows as u64,
        dim: dim as u64,
        heads,
        head_dim,
        eps,
        has_rope: (!cos_table.is_null() && !sin_table.is_null()) as i32,
    };
    launch(
        self::stream(stream),
        &NORM_STRIDED_RMS_ROPE,
        &args,
        super::rows(rows as u64),
    );
}

/// `norm_mode` 1 normalizes each head, 2 the whole `heads * head_dim` row, anything else skips
/// the norm; the RoPE uses ComfyUI `[freqs_b, S, rot_pairs, 2, 2]` matrices.
pub unsafe fn dk_rms_rope_2x2_strided_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    src_s_stride: i64,
    rms_w_bf16: *const c_void,
    freqs_2x2: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_s_stride: i64,
    b_count: i32,
    s_count: i32,
    heads: i32,
    head_dim: i32,
    norm_mode: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let n_rows = b_count.wrapping_mul(s_count);
    if n_rows <= 0 || heads <= 0 || head_dim <= 0 {
        return;
    }
    let s = self::stream(stream);
    if norm_mode == 1 {
        let args = Rope2x2HeadArgs {
            src: addr(src_bf16),
            src_b: src_b_stride,
            src_s: src_s_stride,
            w: addr(rms_w_bf16),
            freqs: addr(freqs_2x2),
            dst: addr(dst_bf16),
            dst_b: dst_b_stride,
            dst_s: dst_s_stride,
            rows: n_rows as u32,
            s_count,
            heads,
            head_dim,
            freqs_b,
            rot_pairs,
            eps,
            pad: 0,
        };
        launch(
            s,
            &NORM_RMS_ROPE_2X2_HEAD,
            &args,
            grid(n_rows as u64 * heads as u64),
        );
    } else {
        let args = Rope2x2Args {
            src: addr(src_bf16),
            src_b: src_b_stride,
            src_s: src_s_stride,
            w: addr(rms_w_bf16),
            freqs: addr(freqs_2x2),
            dst: addr(dst_bf16),
            dst_b: dst_b_stride,
            dst_s: dst_s_stride,
            rows: n_rows as u32,
            s_count,
            heads,
            head_dim,
            mode: (norm_mode == 2) as i32,
            freqs_b,
            rot_pairs,
            eps,
        };
        launch(s, &NORM_RMS_ROPE_2X2_ROW, &args, rows(n_rows as u64));
    }
}

pub unsafe fn dk_layernorm_adaln_bf16(
    x_bf16: *const c_void,
    norm_w_bf16: *const c_void,
    norm_b_bf16: *const c_void,
    shift_bf16: *const c_void,
    shift_b_stride: i64,
    shift_s_stride: i64,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    scale_s_stride: i64,
    base_shift_bf16: *const c_void,
    base_scale_bf16: *const c_void,
    mod_s: i32,
    out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let n_rows = b_count.wrapping_mul(s_count);
    if n_rows <= 0 || dim <= 0 {
        return;
    }
    let args = LnAdalnArgs {
        x: addr(x_bf16),
        w: addr(norm_w_bf16),
        b: addr(norm_b_bf16),
        shift: addr(shift_bf16),
        scale: addr(scale_bf16),
        base_shift: addr(base_shift_bf16),
        base_scale: addr(base_scale_bf16),
        out: addr(out_bf16),
        shift_b: shift_b_stride,
        shift_s: shift_s_stride,
        scale_b: scale_b_stride,
        scale_s: scale_s_stride,
        rows: n_rows as u32,
        mod_s,
        s_count,
        dim,
        eps,
        pad: 0,
    };
    launch(
        self::stream(stream),
        &NORM_LN_ADALN,
        &args,
        rows(n_rows as u64),
    );
}

pub unsafe fn dk_gated_residual_adaln_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    branch_b_stride: i64,
    branch_s_stride: i64,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    gate_s_stride: i64,
    base_gate_bf16: *const c_void,
    mod_s: i32,
    b_count: i32,
    s_count: i32,
    dim: i32,
    stream: *mut c_void,
) {
    let total = b_count as i64 * s_count as i64 * dim as i64;
    if total <= 0 {
        return;
    }
    let args = GatedResidualAdalnArgs {
        x: addr(x_bf16),
        branch: addr(branch_bf16),
        branch_b: branch_b_stride,
        branch_s: branch_s_stride,
        gate: addr(gate_bf16),
        gate_b: gate_b_stride,
        gate_s: gate_s_stride,
        base_gate: addr(base_gate_bf16),
        total: total as u64,
        mod_s,
        s_count,
        dim,
        pad: 0,
    };
    launch(
        self::stream(stream),
        &NORM_GATED_RESIDUAL_ADALN,
        &args,
        elems(total as u64),
    );
}

/// `act_type` 1: `silu(x1) * x2`, 2: `silu(x2) * x1`, otherwise `gelu_tanh(x1)`, where `x1` and
/// `x2` are the two `mlp_hidden_dim` halves of each source row.
pub unsafe fn dk_flux_mlp_act_strided_bf16(
    src_bf16: *const c_void,
    src_row_stride: i64,
    dst_bf16: *mut c_void,
    dst_row_stride: i64,
    rows: i64,
    mlp_hidden_dim: i32,
    act_type: i32,
    stream: *mut c_void,
) {
    let total = rows * mlp_hidden_dim as i64;
    if total <= 0 {
        return;
    }
    let args = FluxMlpActArgs {
        src: addr(src_bf16),
        src_stride: src_row_stride,
        dst: addr(dst_bf16),
        dst_stride: dst_row_stride,
        total: total as u64,
        hidden: mlp_hidden_dim,
        act: act_type,
    };
    launch(
        self::stream(stream),
        &NORM_FLUX_MLP_ACT,
        &args,
        elems(total as u64),
    );
}

/// `y[r, c] += bias[c] + resid_scale * resid[r, c]`; either term may be absent.
pub unsafe fn dk_bias_add_residual_bf16(
    y_bf16: *mut c_void,
    bias_f32: *const f32,
    resid_bf16: *const c_void,
    rows: i64,
    cols: i32,
    resid_scale: f32,
    stream: *mut c_void,
) {
    let total = rows * cols as i64;
    if total <= 0 {
        return;
    }
    let args = BiasResidualArgs {
        y: addr(y_bf16),
        bias: addr(bias_f32),
        resid: addr(resid_bf16),
        total: total as u64,
        cols,
        resid_scale,
    };
    launch(
        self::stream(stream),
        &NORM_BIAS_RESIDUAL,
        &args,
        elems(total as u64),
    );
}

pub unsafe fn dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void) {
    if rows <= 0 || cols <= 0 {
        return;
    }
    let args = SoftmaxArgs {
        x: addr(x_bf16),
        rows: rows as u32,
        cols,
    };
    launch(
        self::stream(stream),
        &NORM_SOFTMAX,
        &args,
        super::rows(rows as u64),
    );
}

/// `out = RMSNorm(x) * rms_w * (1 + scale[b])`; the weight and scale are optional.
pub unsafe fn dk_rms_modulate_bf16(
    x_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    rms_row(
        &NORM_RMS_MODULATE,
        [
            addr(x_bf16),
            addr(rms_w_bf16),
            addr(scale_bf16),
            addr(out_bf16),
        ],
        scale_b_stride,
        b_count,
        s_count,
        dim,
        eps,
        stream,
    );
}

/// `x += tanh(gate[b]) * RMSNorm(branch) * rms_w`; the weight and gate are optional.
pub unsafe fn dk_rms_tanh_gated_residual_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    rms_w_bf16: *const c_void,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    rms_row(
        &NORM_RMS_TANH_GATED,
        [
            addr(x_bf16),
            addr(branch_bf16),
            addr(rms_w_bf16),
            addr(gate_bf16),
        ],
        gate_b_stride,
        b_count,
        s_count,
        dim,
        eps,
        stream,
    );
}

/// The tanh-gated residual of `dk_rms_tanh_gated_residual_bf16` on `x`, then
/// `mod_out = RMSNorm(x) * mod_rms_w * (1 + scale[b])` of the updated row.
pub unsafe fn dk_rms_tanh_resid_rms_modulate_bf16(
    x_bf16: *mut c_void,
    branch_bf16: *const c_void,
    res_rms_w_bf16: *const c_void,
    gate_bf16: *const c_void,
    gate_b_stride: i64,
    mod_rms_w_bf16: *const c_void,
    scale_bf16: *const c_void,
    scale_b_stride: i64,
    mod_out_bf16: *mut c_void,
    b_count: i32,
    s_count: i32,
    dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let n_rows = b_count.wrapping_mul(s_count);
    if n_rows <= 0 || dim <= 0 {
        return;
    }
    let args = RmsTanhResidModArgs {
        x: addr(x_bf16),
        branch: addr(branch_bf16),
        res_w: addr(res_rms_w_bf16),
        gate: addr(gate_bf16),
        mod_w: addr(mod_rms_w_bf16),
        scale: addr(scale_bf16),
        out: addr(mod_out_bf16),
        gate_b: gate_b_stride,
        scale_b: scale_b_stride,
        rows: n_rows as u32,
        s_count,
        dim,
        eps,
    };
    launch(
        self::stream(stream),
        &NORM_RMS_TANH_RESID_MOD,
        &args,
        rows(n_rows as u64),
    );
}

/// `F.normalize(x, dim=-1, eps=1e-12) * sqrt(c) * gamma`, then SiLU when `apply_silu`.
pub unsafe fn dk_wan_rms_norm_nthwc_bf16(
    x_bf16: *const c_void,
    gamma_f32: *const f32,
    out_bf16: *mut c_void,
    rows: i64,
    c: i32,
    apply_silu: i32,
    stream: *mut c_void,
) {
    if rows <= 0 || c <= 0 {
        return;
    }
    let args = WanRmsArgs {
        x: addr(x_bf16),
        gamma: addr(gamma_f32),
        out: addr(out_bf16),
        rows: rows as u64,
        c,
        apply_silu,
    };
    launch(
        self::stream(stream),
        &NORM_WAN_RMS,
        &args,
        super::rows(rows as u64),
    );
}

pub unsafe fn dk_fused_qk_rms_rope_2x2_inplace_bf16(
    qkv_bf16: *mut c_void,
    qkv_b_stride: i64,
    qkv_s_stride: i64,
    k_elem_offset: i32,
    k_compact_out_bf16: *mut c_void,
    q_rms_w_bf16: *const c_void,
    k_rms_w_bf16: *const c_void,
    freqs_2x2: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    b_count: i32,
    s_count: i32,
    n_q_heads: i32,
    n_kv_heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let n_rows = b_count.wrapping_mul(s_count);
    let heads = n_q_heads + n_kv_heads;
    if n_rows <= 0 || heads <= 0 || head_dim <= 0 {
        return;
    }
    let args = QkInplaceArgs {
        qkv: addr(qkv_bf16),
        qkv_b: qkv_b_stride,
        qkv_s: qkv_s_stride,
        k_out: addr(k_compact_out_bf16),
        qw: addr(q_rms_w_bf16),
        kw: addr(k_rms_w_bf16),
        freqs: addr(freqs_2x2),
        k_off: k_elem_offset,
        freqs_b,
        rot_pairs,
        rows: n_rows as u32,
        s_count,
        n_q: n_q_heads,
        n_kv: n_kv_heads,
        head_dim,
        eps,
        pad: 0,
    };
    launch(
        self::stream(stream),
        &NORM_QK_ROPE_2X2_INPLACE,
        &args,
        grid(n_rows as u64 * heads as u64),
    );
}

/// The text and image rows are independent, so each stream is one dispatch that writes its rows
/// of the joint `[B, S_txt + S_img, D]` outputs.
pub unsafe fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
    txt_qkv_bf16: *const c_void,
    txt_b_stride: i64,
    txt_s_stride: i64,
    txt_q_w_bf16: *const c_void,
    txt_k_w_bf16: *const c_void,
    pe_txt: *const f32,
    img_qkv_bf16: *const c_void,
    img_b_stride: i64,
    img_s_stride: i64,
    img_q_w_bf16: *const c_void,
    img_k_w_bf16: *const c_void,
    pe_img: *const f32,
    freqs_b: i32,
    rot_pairs: i32,
    joint_q_bf16: *mut c_void,
    joint_k_bf16: *mut c_void,
    joint_v_bf16: *mut c_void,
    joint_b_stride: i64,
    b_count: i32,
    s_txt: i32,
    s_img: i32,
    num_heads: i32,
    head_dim: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if b_count.wrapping_mul(s_txt + s_img) <= 0 || num_heads <= 0 || head_dim <= 0 {
        return;
    }
    let s = self::stream(stream);
    let parts = [
        (
            txt_qkv_bf16,
            txt_b_stride,
            txt_s_stride,
            txt_q_w_bf16,
            txt_k_w_bf16,
            pe_txt,
            s_txt,
            0,
        ),
        (
            img_qkv_bf16,
            img_b_stride,
            img_s_stride,
            img_q_w_bf16,
            img_k_w_bf16,
            pe_img,
            s_img,
            s_txt,
        ),
    ];
    for (qkv, qkv_b, qkv_s, qw, kw, pe, s_len, s_off) in parts {
        if s_len <= 0 {
            continue;
        }
        let args = JointPackArgs {
            qkv: addr(qkv),
            qkv_b,
            qkv_s,
            qw: addr(qw),
            kw: addr(kw),
            pe: addr(pe),
            jq: addr(joint_q_bf16),
            jk: addr(joint_k_bf16),
            jv: addr(joint_v_bf16),
            joint_b: joint_b_stride,
            freqs_b,
            rot_pairs,
            b_count,
            s_len,
            s_off,
            heads: num_heads,
            head_dim,
            eps,
        };
        let items = b_count as u64 * s_len as u64 * 3 * num_heads as u64;
        launch(s, &NORM_DUAL_QKV_JOINT_PACK, &args, grid(items));
    }
}

/// Zeroes `x[b, s, :]` for `s >= valid_lens_dev[b]`; nothing happens without lengths.
pub unsafe fn dk_zero_masked_tail_bf16(
    x_bf16: *mut c_void,
    valid_lens_dev: *const i32,
    b_count: i32,
    s_len: i32,
    dim: i32,
    stream: *mut c_void,
) {
    let total = b_count as i64 * s_len as i64 * dim as i64;
    if total <= 0 || valid_lens_dev.is_null() {
        return;
    }
    let args = ZeroTailArgs {
        x: addr(x_bf16),
        lens: addr(valid_lens_dev),
        total: total as u64,
        s_len,
        dim,
    };
    launch(
        self::stream(stream),
        &NORM_ZERO_MASKED_TAIL,
        &args,
        elems(total as u64),
    );
}

/// `act_mode` 0 exact GELU, 1 QuickGELU, otherwise tanh GELU.
pub unsafe fn dk_vision_act_f32(
    x: *const f32,
    out: *mut f32,
    n: i64,
    act_mode: i32,
    stream: *mut c_void,
) {
    if n <= 0 {
        return;
    }
    let args = VisionActArgs {
        x: addr(x),
        out: addr(out),
        n: n as u64,
        act: act_mode,
        pad: 0,
    };
    launch(
        self::stream(stream),
        &NORM_VISION_ACT,
        &args,
        elems(n as u64),
    );
}

/// `out[r, d] = sum_k w[k] * raw_pdd[r, k, d]` over `k < min(pdd_steps, 8)`. `host_weights8` is
/// a host array of 8 weights read at call time (null means `[1, 0, ...]`); it travels in the
/// push constants.
pub unsafe fn dk_pdd_head_combine_f32(
    raw_pdd: *const f32,
    out_f32: *mut f32,
    rows: i64,
    pdd_steps: i32,
    patch_dim: i32,
    host_weights8: *const f32,
    stream: *mut c_void,
) {
    let total = rows * patch_dim as i64;
    if total <= 0 {
        return;
    }
    let mut w = [0.0f32; 8];
    if host_weights8.is_null() {
        w[0] = 1.0;
    } else {
        w.copy_from_slice(std::slice::from_raw_parts(host_weights8, 8));
    }
    let args = PddArgs {
        raw: addr(raw_pdd),
        out: addr(out_f32),
        total: total as u64,
        steps: pdd_steps,
        patch_dim,
        w,
    };
    launch(
        self::stream(stream),
        &NORM_PDD_COMBINE,
        &args,
        elems(total as u64),
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;

    fn rt(v: f32, dt: i32) -> f32 {
        round(&[v], dt)[0]
    }

    fn bf(v: f32) -> f32 {
        rt(v, DT_BF16)
    }

    /// Inputs already representable in `dt`.
    fn input(n: usize, seed: u64, scale: f32, dt: i32) -> Vec<f32> {
        round(&values(n, seed, scale), dt)
    }

    /// `1 / sqrt(mean(x^2) + eps)` in FP64.
    fn inv_rms(x: &[f32], eps: f32) -> f32 {
        let ms = x.iter().map(|&v| v as f64 * v as f64).sum::<f64>() / x.len() as f64;
        (1.0 / (ms + eps as f64).sqrt()) as f32
    }

    fn silu(x: f32) -> f32 {
        x / (1.0 + (-x).exp())
    }

    fn gelu_tanh(x: f32) -> f32 {
        0.5 * x * (1.0 + (0.797_884_6 * (x + 0.044715 * x * x * x)).tanh())
    }

    /// Row RMSNorm and LayerNorm in every element type, the WanVAE L2 norm and row softmax, on
    /// rows wider than a workgroup, narrower than one, and more rows than one grid dimension.
    #[test]
    fn row_norms_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        for (rows, dim) in [(5usize, 300usize), (66_000, 5)] {
            for dt in [DT_BF16, DT_F16] {
                let x = input(rows * dim, 1, 3.0, dt);
                let w = input(dim, 2, 1.5, dt);
                let (px, pw, po) = (
                    dev.upload(&x, dt),
                    dev.upload(&w, dt),
                    dev.alloc(x.len() * 2),
                );
                for (use_w, add_one) in [(true, 0), (false, 1), (true, 1)] {
                    let f = if dt == DT_BF16 {
                        dk_rms_norm_bf16
                    } else {
                        dk_rms_norm_f16
                    };
                    let wp = if use_w { pw } else { 0 };
                    unsafe {
                        f(
                            px as _,
                            wp as _,
                            po as _,
                            rows as i64,
                            dim as i64,
                            1e-5,
                            add_one,
                            st,
                        )
                    };
                    let mut want = vec![0.0; x.len()];
                    for r in 0..rows {
                        let row = &x[r * dim..][..dim];
                        let inv = inv_rms(row, 1e-5);
                        for d in 0..dim {
                            let g = if use_w { w[d] } else { 1.0 } + add_one as f32;
                            want[r * dim + d] = row[d] * inv * g;
                        }
                    }
                    assert_close(&dev.download(po, x.len(), dt), &want, dt, 1e-6);
                }
            }
        }

        let (rows, dim) = (4usize, 777usize);
        for dt in [DT_BF16, DT_F16, DT_F32] {
            let x: Vec<f32> = round(&values(rows * dim, 3, 2.0), dt)
                .iter()
                .map(|v| v + 1.5)
                .collect();
            let x = round(&x, dt);
            let w = input(dim, 4, 2.0, dt);
            let b = input(dim, 5, 1.0, dt);
            let sz = size(dt);
            let (px, pw, pb) = (dev.upload(&x, dt), dev.upload(&w, dt), dev.upload(&b, dt));
            let po = dev.alloc(x.len() * sz);
            for (use_w, use_b) in [(true, true), (false, true), (true, false)] {
                let (wp, bp) = (if use_w { pw } else { 0 }, if use_b { pb } else { 0 });
                unsafe {
                    match dt {
                        DT_BF16 => {
                            dk_layer_norm_bf16(px as _, wp as _, bp as _, po as _, 4, 777, 1e-5, st)
                        }
                        DT_F16 => {
                            dk_layer_norm_f16(px as _, wp as _, bp as _, po as _, 4, 777, 1e-5, st)
                        }
                        _ => {
                            dk_layer_norm_f32(px as _, wp as _, bp as _, po as _, 4, 777, 1e-5, st)
                        }
                    }
                }
                let mut want = vec![0.0; x.len()];
                for r in 0..rows {
                    let row = &x[r * dim..][..dim];
                    let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
                    let var =
                        row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
                    let inv = 1.0 / (var + 1e-5).sqrt();
                    for d in 0..dim {
                        let n = ((row[d] as f64 - mean) * inv) as f32;
                        let ww = if use_w { w[d] } else { 1.0 };
                        let bb = if use_b { b[d] } else { 0.0 };
                        want[r * dim + d] = n * ww + bb;
                    }
                }
                assert_close(&dev.download(po, x.len(), dt), &want, dt, 2e-5);
            }
        }

        let (rows, c) = (7usize, 96usize);
        let x = input(rows * c, 6, 2.0, DT_BF16);
        let gamma = values(c, 7, 1.5);
        let (px, pg, po) = (
            dev.upload(&x, DT_BF16),
            dev.upload(&gamma, DT_F32),
            dev.alloc(rows * c * 2),
        );
        for act in [0, 1] {
            unsafe {
                dk_wan_rms_norm_nthwc_bf16(
                    px as _,
                    pg as _,
                    po as _,
                    rows as i64,
                    c as i32,
                    act,
                    st,
                )
            };
            let mut want = vec![0.0; x.len()];
            for r in 0..rows {
                let row = &x[r * c..][..c];
                let l2 = row
                    .iter()
                    .map(|&v| v as f64 * v as f64)
                    .sum::<f64>()
                    .sqrt()
                    .max(1e-12);
                for i in 0..c {
                    let v = (row[i] as f64 / l2 * (c as f64).sqrt()) as f32 * gamma[i];
                    want[r * c + i] = if act != 0 { silu(v) } else { v };
                }
            }
            assert_close(&dev.download(po, x.len(), DT_BF16), &want, DT_BF16, 1e-5);
        }

        // The second row is all negative, the third spans a wide range.
        let (rows, cols) = (3usize, 1000usize);
        let mut x = input(rows * cols, 8, 4.0, DT_BF16);
        for v in &mut x[cols..2 * cols] {
            *v = bf(-v.abs() - 3.0);
        }
        for v in &mut x[2 * cols..] {
            *v = bf(*v * 5.0);
        }
        let px = dev.upload(&x, DT_BF16);
        unsafe { dk_softmax_rows_bf16(px as _, rows as i32, cols as i32, st) };
        let mut want = vec![0.0; x.len()];
        for r in 0..rows {
            let row = &x[r * cols..][..cols];
            let m = row.iter().cloned().fold(f32::MIN, f32::max) as f64;
            let s: f64 = row.iter().map(|&v| (v as f64 - m).exp()).sum();
            for i in 0..cols {
                want[r * cols + i] = ((row[i] as f64 - m).exp() / s) as f32;
            }
        }
        assert_close(&dev.download(px, x.len(), DT_BF16), &want, DT_BF16, 1e-7);
    }

    /// Segmented RMS-AdaLN and scale/shift (BF16 rounding points, both output types), LayerNorm
    /// AdaLN with strided and broadcast modulation rows, and the NextDiT RMS modulation and
    /// tanh-gated residual kernels with and without their optional operands.
    #[test]
    fn adaln_and_modulation_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (rows, dim, nseg) = (5usize, 300usize, 3usize);
        let x = input(rows * dim, 11, 2.0, DT_BF16);
        let w = input(dim, 12, 1.5, DT_BF16);
        let shift = values(nseg * dim, 13, 0.5);
        let scale = values(nseg * dim, 14, 0.5);
        let seg = [2, 0, 1, 2, 0];
        let px = dev.upload(&x, DT_BF16);
        let pw = dev.upload(&w, DT_BF16);
        let psh = dev.upload(&shift, DT_F32);
        let psc = dev.upload(&scale, DT_F32);
        let pseg = dev.upload_i32(&seg);
        let po = dev.alloc(rows * dim * 4);
        for out_f32 in [0, 1] {
            unsafe {
                dk_rms_adaln_segmented_bf16(
                    px as _,
                    pw as _,
                    psh as _,
                    psc as _,
                    pseg as _,
                    po as _,
                    rows as i64,
                    dim as i64,
                    1e-6,
                    out_f32,
                    st,
                )
            };
            let mut want = vec![0.0; x.len()];
            for r in 0..rows {
                let inv = inv_rms(&x[r * dim..][..dim], 1e-6);
                for d in 0..dim {
                    let t = seg[r] as usize * dim + d;
                    let h = bf(x[r * dim + d] * inv * w[d]);
                    want[r * dim + d] = if out_f32 != 0 {
                        h * (1.0 + scale[t]) + shift[t]
                    } else {
                        bf(h * (1.0 + bf(scale[t]))) + bf(shift[t])
                    };
                }
            }
            let dt = if out_f32 != 0 { DT_F32 } else { DT_BF16 };
            assert_close(&dev.download(po, x.len(), dt), &want, dt, 0.02);
        }
        for use_seg in [true, false] {
            let sp = if use_seg { pseg } else { 0 };
            unsafe {
                dk_scale_shift_segmented_bf16(
                    px as _,
                    psh as _,
                    psc as _,
                    sp as _,
                    po as _,
                    rows as i64,
                    dim as i64,
                    st,
                )
            };
            let want: Vec<f32> = (0..x.len())
                .map(|i| {
                    let s = if use_seg { seg[i / dim] as usize } else { 0 };
                    let t = s * dim + i % dim;
                    bf(x[i] * (1.0 + bf(scale[t]))) + bf(shift[t])
                })
                .collect();
            assert_close(&dev.download(po, x.len(), DT_BF16), &want, DT_BF16, 0.01);
        }

        // LayerNorm AdaLN: [2, 3] rows of 203, modulation rows at [b, s % 2] with padded strides.
        let (bc, sc, dim, mod_s) = (2usize, 3usize, 203usize, 2usize);
        let (ms_stride, mb_stride) = (dim + 5, 2 * (dim + 5) + 3);
        let n = bc * sc * dim;
        let x: Vec<f32> = input(n, 15, 2.0, DT_BF16)
            .iter()
            .map(|v| bf(v - 0.7))
            .collect();
        let lw = input(dim, 16, 1.5, DT_BF16);
        let lb = input(dim, 17, 0.5, DT_BF16);
        let msh = input(bc * mb_stride, 18, 0.5, DT_BF16);
        let msc = input(bc * mb_stride, 19, 0.5, DT_BF16);
        let bsh = input(dim, 20, 0.3, DT_BF16);
        let bsc = input(dim, 21, 0.3, DT_BF16);
        let up = |v: &[f32]| dev.upload(v, DT_BF16);
        let (px, plw, plb) = (up(&x), up(&lw), up(&lb));
        let (pmsh, pmsc, pbsh, pbsc) = (up(&msh), up(&msc), up(&bsh), up(&bsc));
        let po = dev.alloc(n * 2);
        for with_mod in [true, false] {
            let m = |p: u64| if with_mod { p } else { 0 };
            unsafe {
                dk_layernorm_adaln_bf16(
                    px as _,
                    plw as _,
                    if with_mod { plb } else { 0 } as _,
                    m(pmsh) as _,
                    mb_stride as i64,
                    ms_stride as i64,
                    m(pmsc) as _,
                    mb_stride as i64,
                    ms_stride as i64,
                    m(pbsh) as _,
                    m(pbsc) as _,
                    mod_s as i32,
                    po as _,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let mut want = vec![0.0; n];
            for row in 0..bc * sc {
                let (b, s) = (row / sc, row % sc);
                let xr = &x[row * dim..][..dim];
                let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
                let var = xr.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64;
                let inv = 1.0 / (var + 1e-6).sqrt();
                let mrow = b * mb_stride + (s % mod_s) * ms_stride;
                for c in 0..dim {
                    let mut y = ((xr[c] as f64 - mean) * inv) as f32 * lw[c];
                    if with_mod {
                        y += lb[c];
                        y = y * (1.0 + msc[mrow + c] + bsc[c]) + msh[mrow + c] + bsh[c];
                    }
                    want[row * dim + c] = y;
                }
            }
            assert_close(&dev.download(po, n, DT_BF16), &want, DT_BF16, 1e-5);
        }

        // NextDiT RMS modulation and tanh-gated residuals over [2, 3] rows of 300.
        let (bc, sc, dim) = (2usize, 3usize, 300usize);
        let b_stride = dim + 10;
        let n = bc * sc * dim;
        let x = input(n, 22, 2.0, DT_BF16);
        let br = input(n, 23, 3.0, DT_BF16);
        let rw = input(dim, 24, 1.5, DT_BF16);
        let mw = input(dim, 25, 1.5, DT_BF16);
        let gate = input(bc * b_stride, 26, 2.0, DT_BF16);
        let scale = input(bc * b_stride, 27, 0.5, DT_BF16);
        let (pbr, prw, pmw) = (up(&br), up(&rw), up(&mw));
        let (pgate, pscale) = (up(&gate), up(&scale));
        let po = dev.alloc(n * 2);
        let modulate = |src: &[f32], wt: Option<&[f32]>, sc_t: Option<&[f32]>| -> Vec<f32> {
            let mut out = vec![0.0; n];
            for row in 0..bc * sc {
                let inv = inv_rms(&src[row * dim..][..dim], 1e-6);
                for d in 0..dim {
                    let ww = wt.map_or(1.0, |w| w[d]);
                    let m = sc_t.map_or(1.0, |s| 1.0 + s[(row / sc) * b_stride + d]);
                    out[row * dim + d] = src[row * dim + d] * inv * ww * m;
                }
            }
            out
        };
        let gated = |x: &[f32], wt: Option<&[f32]>, g: Option<&[f32]>| -> Vec<f32> {
            let normed = modulate(&br, wt, None);
            (0..n)
                .map(|i| {
                    let gg = g.map_or(1.0, |g| g[(i / dim / sc) * b_stride + i % dim].tanh());
                    x[i] + gg * normed[i]
                })
                .collect()
        };
        for full in [true, false] {
            let o = |p: u64| if full { p } else { 0 };
            let (wo, so) = (full.then_some(&rw[..]), full.then_some(&scale[..]));
            let px = up(&x);
            unsafe {
                dk_rms_modulate_bf16(
                    px as _,
                    o(prw) as _,
                    o(pscale) as _,
                    b_stride as i64,
                    po as _,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            assert_close(
                &dev.download(po, n, DT_BF16),
                &modulate(&x, wo, so),
                DT_BF16,
                1e-5,
            );

            let go = full.then_some(&gate[..]);
            unsafe {
                dk_rms_tanh_gated_residual_bf16(
                    px as _,
                    pbr as _,
                    o(prw) as _,
                    o(pgate) as _,
                    b_stride as i64,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let x1 = gated(&x, wo, go);
            assert_close(&dev.download(px, n, DT_BF16), &x1, DT_BF16, 0.01);

            let px = up(&x);
            unsafe {
                dk_rms_tanh_resid_rms_modulate_bf16(
                    px as _,
                    pbr as _,
                    o(prw) as _,
                    o(pgate) as _,
                    b_stride as i64,
                    o(pmw) as _,
                    o(pscale) as _,
                    b_stride as i64,
                    po as _,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    1e-6,
                    st,
                )
            };
            let got_x = dev.download(px, n, DT_BF16);
            assert_close(&got_x, &x1, DT_BF16, 0.01);
            let want = modulate(&round(&x1, DT_BF16), full.then_some(&mw[..]), so);
            assert_close(&dev.download(po, n, DT_BF16), &want, DT_BF16, 0.02);
        }
    }

    /// Applies the ComfyUI 2x2 rotation `[f0 f1; f2 f3]` to pairs `p < rot_pairs` of a head.
    fn rot2x2(h: &mut [f32], f: &[f32], rot_pairs: usize) {
        for p in 0..h.len() / 2 {
            if p < rot_pairs {
                let (a, b) = (h[2 * p], h[2 * p + 1]);
                let m = &f[p * 4..][..4];
                h[2 * p] = m[0] * a + m[1] * b;
                h[2 * p + 1] = m[2] * a + m[3] * b;
            }
        }
    }

    /// Per-head RMSNorm (optional weight) followed by `rot2x2`.
    fn rms_rot2x2(h: &[f32], w: Option<&[f32]>, f: Option<&[f32]>, rp: usize) -> Vec<f32> {
        let inv = inv_rms(h, 1e-6);
        let mut v: Vec<f32> = (0..h.len())
            .map(|d| h[d] * inv * w.map_or(1.0, |w| w[d]))
            .collect();
        if let Some(f) = f {
            rot2x2(&mut v, f, rp);
        }
        v
    }

    /// Every RoPE kernel: per-head tables (split and interleaved), split-half QK norm on strided
    /// Q/K heads with a partial rotary dimension, full-row RMS + split RoPE, and the 2x2 RoPE
    /// kernels with per-head, whole-row and no norm, in place and packed into joint QKV.
    /// Elements outside the addressed heads must stay untouched.
    #[test]
    fn rope_kernels_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();

        let (rows, heads, hd) = (3usize, 5usize, 12usize);
        let pairs = hd / 2;
        let x = input(rows * heads * hd, 31, 2.0, DT_BF16);
        let ang = values(rows * heads * pairs, 32, 3.0);
        let cos: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
        let (pc, ps) = (dev.upload(&cos, DT_F32), dev.upload(&sin, DT_F32));
        for split in [0, 1] {
            let px = dev.upload(&x, DT_BF16);
            unsafe {
                dk_rope_per_head_bf16(
                    px as _,
                    pc as _,
                    ps as _,
                    rows as i64,
                    heads as i32,
                    hd as i32,
                    split,
                    st,
                )
            };
            let mut want = x.clone();
            for rh in 0..rows * heads {
                for p in 0..pairs {
                    let (i0, i1) = if split != 0 {
                        (p, p + pairs)
                    } else {
                        (2 * p, 2 * p + 1)
                    };
                    let (a, b) = (x[rh * hd + i0], x[rh * hd + i1]);
                    let (c, s) = (cos[rh * pairs + p], sin[rh * pairs + p]);
                    want[rh * hd + i0] = c * a - s * b;
                    want[rh * hd + i1] = s * a + c * b;
                }
            }
            assert_close(&dev.download(px, x.len(), DT_BF16), &want, DT_BF16, 1e-5);
        }

        // Split-half QK RMSNorm + partial RoPE on strided heads; head_dim spans two passes.
        let (seq, hq, hk, hd, rot) = (5usize, 3usize, 2usize, 72usize, 40usize);
        let (qs, ks) = (hq * hd + 7, hk * hd + 3);
        let pairs = rot / 2;
        let ang = values(seq * pairs, 33, 3.0);
        let cos: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
        let (pc, ps) = (dev.upload(&cos, DT_F32), dev.upload(&sin, DT_F32));
        for (dt, rope, add_one) in [(DT_BF16, true, 0), (DT_F16, false, 1)] {
            let q = input(seq * qs, 34, 3.0, dt);
            let k = input(seq * ks, 35, 3.0, dt);
            let qw = input(hd, 36, 1.0, dt);
            let (pq, pk, pqw) = (dev.upload(&q, dt), dev.upload(&k, dt), dev.upload(&qw, dt));
            let (c, s) = if rope { (pc, ps) } else { (0, 0) };
            let f = if dt == DT_BF16 {
                dk_qk_rms_rope_split_half_bf16
            } else {
                dk_qk_rms_rope_split_half_f16
            };
            unsafe {
                f(
                    pq as _,
                    qs as i64,
                    pk as _,
                    ks as i64,
                    pqw as _,
                    std::ptr::null(),
                    c as _,
                    s as _,
                    seq as i64,
                    hq as i32,
                    hk as i32,
                    hd as i32,
                    rot as i32,
                    1e-6,
                    add_one,
                    st,
                )
            };
            let head = |buf: &[f32], off: usize, w: Option<&[f32]>, si: usize| -> Vec<f32> {
                let h = &buf[off..][..hd];
                let inv = inv_rms(h, 1e-6);
                let n: Vec<f32> = (0..hd)
                    .map(|d| rt(h[d] * inv * (w.map_or(1.0, |w| w[d]) + add_one as f32), dt))
                    .collect();
                let mut o = n.clone();
                if rope {
                    for p in 0..pairs {
                        let (cc, ss) = (cos[si * pairs + p], sin[si * pairs + p]);
                        o[p] = cc * n[p] - ss * n[p + pairs];
                        o[p + pairs] = ss * n[p] + cc * n[p + pairs];
                    }
                }
                o
            };
            let (mut wq, mut wk) = (q.clone(), k.clone());
            for si in 0..seq {
                for h in 0..hq {
                    let off = si * qs + h * hd;
                    wq[off..off + hd].copy_from_slice(&head(&q, off, Some(&qw), si));
                }
                for h in 0..hk {
                    let off = si * ks + h * hd;
                    wk[off..off + hd].copy_from_slice(&head(&k, off, None, si));
                }
            }
            assert_close(&dev.download(pq, q.len(), dt), &wq, dt, 1e-5);
            assert_close(&dev.download(pk, k.len(), dt), &wk, dt, 1e-5);
        }

        // Full-row RMSNorm + split-half RoPE from a strided source.
        let (rows, heads, hd, stride) = (4usize, 3usize, 20usize, 75usize);
        let (dim, half) = (heads * hd, hd / 2);
        let src = input(rows * stride, 37, 2.0, DT_BF16);
        let w = input(dim, 38, 1.5, DT_BF16);
        let ang = values(rows * heads * half, 39, 3.0);
        let cos: Vec<f32> = ang.iter().map(|a| a.cos()).collect();
        let sin: Vec<f32> = ang.iter().map(|a| a.sin()).collect();
        let (psrc, pw) = (dev.upload(&src, DT_BF16), dev.upload(&w, DT_BF16));
        let (pc, ps) = (dev.upload(&cos, DT_F32), dev.upload(&sin, DT_F32));
        let pd = dev.alloc(rows * dim * 2);
        for rope in [true, false] {
            let (c, s, wp) = if rope { (pc, ps, pw) } else { (0, 0, 0) };
            unsafe {
                dk_strided_rms_split_rope_bf16(
                    psrc as _,
                    stride as i64,
                    wp as _,
                    c as _,
                    s as _,
                    pd as _,
                    rows as i64,
                    dim as i64,
                    heads as i32,
                    hd as i32,
                    1e-6,
                    st,
                )
            };
            let mut want = vec![0.0; rows * dim];
            for r in 0..rows {
                let row = &src[r * stride..][..dim];
                let inv = inv_rms(row, 1e-6);
                if !rope {
                    for d in 0..dim {
                        want[r * dim + d] = row[d] * inv;
                    }
                    continue;
                }
                let n: Vec<f32> = (0..dim).map(|d| bf(row[d] * inv * w[d])).collect();
                for h in 0..heads {
                    for p in 0..half {
                        let (i0, i1) = (h * hd + p, h * hd + p + half);
                        let t = r * heads * half + h * half + p;
                        want[r * dim + i0] = cos[t] * n[i0] - sin[t] * n[i1];
                        want[r * dim + i1] = cos[t] * n[i1] + sin[t] * n[i0];
                    }
                }
            }
            assert_close(&dev.download(pd, rows * dim, DT_BF16), &want, DT_BF16, 1e-5);
        }

        // 2x2 RoPE over [2, 3] rows of 3 heads x 10 from a strided source into a dense output;
        // only the first 4 of 5 pairs rotate, and the tables differ per batch (freqs_b = 2).
        let (bc, sc, heads, hd, rp, fbn) = (2usize, 3usize, 3usize, 10usize, 4usize, 2usize);
        let dim = heads * hd;
        let (ss, bs) = (dim + 4, 3 * (dim + 4) + 2);
        let src = input(bc * bs, 40, 2.0, DT_BF16);
        let w = input(dim, 41, 1.5, DT_BF16);
        let freqs = values(fbn * sc * rp * 4, 42, 1.0);
        let (psrc, pw, pf) = (
            dev.upload(&src, DT_BF16),
            dev.upload(&w, DT_BF16),
            dev.upload(&freqs, DT_F32),
        );
        let pd = dev.alloc(bc * sc * dim * 2);
        for mode in [0, 1, 2] {
            unsafe {
                dk_rms_rope_2x2_strided_bf16(
                    psrc as _,
                    bs as i64,
                    ss as i64,
                    pw as _,
                    pf as _,
                    fbn as i32,
                    rp as i32,
                    pd as _,
                    (sc * dim) as i64,
                    dim as i64,
                    bc as i32,
                    sc as i32,
                    heads as i32,
                    hd as i32,
                    mode,
                    1e-6,
                    st,
                )
            };
            let mut want = vec![0.0; bc * sc * dim];
            for b in 0..bc {
                for s in 0..sc {
                    let row = &src[b * bs + s * ss..][..dim];
                    let f = &freqs[((b % fbn) * sc + s) * rp * 4..][..rp * 4];
                    let out = &mut want[(b * sc + s) * dim..][..dim];
                    let inv = inv_rms(row, 1e-6);
                    for h in 0..heads {
                        let r = &row[h * hd..][..hd];
                        // The per-head norm takes a [head_dim] weight, the row norm a [dim] one.
                        let wh = &w[h * hd..][..hd];
                        let v = match mode {
                            1 => rms_rot2x2(r, Some(&w[..hd]), Some(f), rp),
                            2 => {
                                let mut v: Vec<f32> = (0..hd).map(|d| r[d] * inv * wh[d]).collect();
                                rot2x2(&mut v, f, rp);
                                v
                            }
                            _ => {
                                let mut v = r.to_vec();
                                rot2x2(&mut v, f, rp);
                                v
                            }
                        };
                        out[h * hd..][..hd].copy_from_slice(&v);
                    }
                }
            }
            assert_close(&dev.download(pd, want.len(), DT_BF16), &want, DT_BF16, 1e-5);
        }

        // In-place QK RMSNorm + 2x2 RoPE on packed QKV rows; K either in place or compacted.
        let (bc, sc, nq, nkv, hd, rp) = (2usize, 3usize, 3usize, 2usize, 16usize, 6usize);
        let ss = (nq + 2 * nkv) * hd + 6;
        let bs = sc * ss + 2;
        let k_off = nq * hd;
        let qkv = input(bc * bs, 43, 2.0, DT_BF16);
        let qw = input(hd, 44, 1.5, DT_BF16);
        let kw = input(hd, 45, 1.5, DT_BF16);
        let freqs = values(sc * rp * 4, 46, 1.0);
        let (pqw, pkw, pf) = (
            dev.upload(&qw, DT_BF16),
            dev.upload(&kw, DT_BF16),
            dev.upload(&freqs, DT_F32),
        );
        let pk = dev.alloc(bc * sc * nkv * hd * 2);
        for compact in [false, true] {
            let pqkv = dev.upload(&qkv, DT_BF16);
            unsafe {
                dk_fused_qk_rms_rope_2x2_inplace_bf16(
                    pqkv as _,
                    bs as i64,
                    ss as i64,
                    k_off as i32,
                    if compact { pk } else { 0 } as _,
                    pqw as _,
                    pkw as _,
                    pf as _,
                    1,
                    rp as i32,
                    bc as i32,
                    sc as i32,
                    nq as i32,
                    nkv as i32,
                    hd as i32,
                    1e-6,
                    st,
                )
            };
            let mut want = qkv.clone();
            let mut want_k = vec![0.0; bc * sc * nkv * hd];
            for b in 0..bc {
                for s in 0..sc {
                    let f = &freqs[s * rp * 4..][..rp * 4];
                    let base = b * bs + s * ss;
                    for h in 0..nq + nkv {
                        let is_k = h >= nq;
                        let off = base + if is_k { k_off + (h - nq) * hd } else { h * hd };
                        let w = if is_k { &kw } else { &qw };
                        let v = rms_rot2x2(&qkv[off..][..hd], Some(w), Some(f), rp);
                        if is_k && compact {
                            want_k[((b * sc + s) * nkv + h - nq) * hd..][..hd].copy_from_slice(&v);
                        } else {
                            want[off..][..hd].copy_from_slice(&v);
                        }
                    }
                }
            }
            assert_close(
                &dev.download(pqkv, qkv.len(), DT_BF16),
                &want,
                DT_BF16,
                1e-5,
            );
            if compact {
                assert_close(
                    &dev.download(pk, want_k.len(), DT_BF16),
                    &want_k,
                    DT_BF16,
                    1e-5,
                );
            }
        }

        // Dual-stream pack: text rows then image rows of [B, S, 3 * D] into joint Q/K/V.
        let (bc, s_txt, s_img, nh, hd, rp) = (2usize, 3usize, 4usize, 2usize, 12usize, 5usize);
        let d = nh * hd;
        let s_tot = s_txt + s_img;
        let (t_ss, i_ss) = (3 * d + 2, 3 * d + 5);
        let (t_bs, i_bs) = (s_txt * t_ss + 1, s_img * i_ss + 3);
        let joint_bs = s_tot * d + 4;
        let txt = input(bc * t_bs, 47, 2.0, DT_BF16);
        let img = input(bc * i_bs, 48, 2.0, DT_BF16);
        let ws: Vec<Vec<f32>> = (0..3).map(|i| input(hd, 49 + i, 1.5, DT_BF16)).collect();
        let pe_t = values(s_txt * rp * 4, 52, 1.0);
        let pe_i = values(s_img * rp * 4, 53, 1.0);
        let up = |v: &[f32], dt| dev.upload(v, dt);
        let (ptxt, pimg) = (up(&txt, DT_BF16), up(&img, DT_BF16));
        let pws: Vec<u64> = ws.iter().map(|w| up(w, DT_BF16)).collect();
        let (ppt, ppi) = (up(&pe_t, DT_F32), up(&pe_i, DT_F32));
        let fill = vec![7.0f32; bc * joint_bs];
        let (pjq, pjk, pjv) = (up(&fill, DT_BF16), up(&fill, DT_BF16), up(&fill, DT_BF16));
        unsafe {
            dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
                ptxt as _,
                t_bs as i64,
                t_ss as i64,
                pws[0] as _,
                pws[1] as _,
                ppt as _,
                pimg as _,
                i_bs as i64,
                i_ss as i64,
                pws[2] as _,
                std::ptr::null(),
                ppi as _,
                1,
                rp as i32,
                pjq as _,
                pjk as _,
                pjv as _,
                joint_bs as i64,
                bc as i32,
                s_txt as i32,
                s_img as i32,
                nh as i32,
                hd as i32,
                1e-6,
                st,
            )
        };
        let (mut wq, mut wk, mut wv) = (fill.clone(), fill.clone(), fill.clone());
        for b in 0..bc {
            for sj in 0..s_tot {
                let is_img = sj >= s_txt;
                let sl = if is_img { sj - s_txt } else { sj };
                let (row, pe) = if is_img {
                    (&img[b * i_bs + sl * i_ss..], &pe_i)
                } else {
                    (&txt[b * t_bs + sl * t_ss..], &pe_t)
                };
                let f = &pe[sl * rp * 4..][..rp * 4];
                let (qwt, kwt) = if is_img {
                    (Some(&ws[2][..]), None)
                } else {
                    (Some(&ws[0][..]), Some(&ws[1][..]))
                };
                for h in 0..nh {
                    let dst = b * joint_bs + sj * d + h * hd;
                    wq[dst..][..hd].copy_from_slice(&rms_rot2x2(
                        &row[h * hd..][..hd],
                        qwt,
                        Some(f),
                        rp,
                    ));
                    wk[dst..][..hd].copy_from_slice(&rms_rot2x2(
                        &row[d + h * hd..][..hd],
                        kwt,
                        Some(f),
                        rp,
                    ));
                    wv[dst..][..hd].copy_from_slice(&row[2 * d + h * hd..][..hd]);
                }
            }
        }
        assert_close(&dev.download(pjq, wq.len(), DT_BF16), &wq, DT_BF16, 1e-5);
        assert_close(&dev.download(pjk, wk.len(), DT_BF16), &wk, DT_BF16, 1e-5);
        assert_eq!(dev.download(pjv, wv.len(), DT_BF16), wv);
    }

    /// Head gates, the residual variants (segmented, per-column scale, uniform gate, AdaLN gate
    /// with broadcast rows), the strided Flux MLP activations, bias + residual, masked tails,
    /// vision activations and the PDD head combine with host weights.
    #[test]
    fn residual_and_elementwise_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();

        let (rows, heads, hd) = (5usize, 3usize, 7usize);
        let out = input(rows * heads * hd, 61, 2.0, DT_BF16);
        let gl = input(rows * heads, 62, 3.0, DT_BF16);
        let (po, pg) = (dev.upload(&out, DT_BF16), dev.upload(&gl, DT_BF16));
        unsafe {
            dk_apply_head_sigmoid_gate_bf16(
                po as _,
                pg as _,
                rows as i64,
                heads as i32,
                hd as i32,
                st,
            )
        };
        let want: Vec<f32> = (0..out.len())
            .map(|i| out[i] * bf(2.0 / (1.0 + (-gl[i / hd]).exp())))
            .collect();
        assert_close(&dev.download(po, out.len(), DT_BF16), &want, DT_BF16, 1e-6);

        let (rows, dim) = (4usize, 301usize);
        let seg = [1, 0, 1, 1];
        let gate_tab = values(2 * dim, 63, 1.5);
        let gate_row = input(dim, 64, 1.5, DT_BF16);
        let pt = dev.upload(&gate_tab, DT_F32);
        let pr = dev.upload(&gate_row, DT_BF16);
        let pseg = dev.upload_i32(&seg);
        for case in 0..3 {
            let dt = if case == 1 { DT_F16 } else { DT_BF16 };
            let x = input(rows * dim, 65, 2.0, dt);
            let br = input(rows * dim, 66, 2.0, dt);
            let (px, pb) = (dev.upload(&x, dt), dev.upload(&br, dt));
            let g: Box<dyn Fn(usize) -> f32> = unsafe {
                match case {
                    0 => {
                        dk_gated_residual_segmented_bf16(
                            px as _,
                            pb as _,
                            pt as _,
                            pseg as _,
                            rows as i64,
                            dim as i64,
                            st,
                        );
                        Box::new(|i| gate_tab[seg[i / dim] as usize * dim + i % dim])
                    }
                    1 => {
                        dk_scaled_residual_f16(
                            px as _,
                            pb as _,
                            pt as _,
                            rows as i64,
                            dim as i64,
                            st,
                        );
                        Box::new(|i| gate_tab[i % dim])
                    }
                    _ => {
                        dk_uniform_gated_residual_bf16(
                            px as _,
                            pb as _,
                            pr as _,
                            rows as i64,
                            dim as i64,
                            st,
                        );
                        Box::new(|i| gate_row[i % dim])
                    }
                }
            };
            let want: Vec<f32> = (0..x.len()).map(|i| x[i] + g(i) * br[i]).collect();
            assert_close(&dev.download(px, x.len(), dt), &want, dt, 1e-6);
        }

        // AdaLN gated residual with strided branch rows and gate rows at [b, s % 2].
        let (bc, sc, dim, mod_s) = (2usize, 3usize, 37usize, 2usize);
        let n = bc * sc * dim;
        let (br_ss, br_bs) = (dim + 3, sc * (dim + 3) + 1);
        let (g_ss, g_bs) = (dim + 2, mod_s * (dim + 2) + 5);
        let x = input(n, 67, 2.0, DT_BF16);
        let br = input(bc * br_bs, 68, 2.0, DT_BF16);
        let gate = input(bc * g_bs, 69, 1.0, DT_BF16);
        let base = input(dim, 70, 1.0, DT_BF16);
        let (pbr, pgate, pbase) = (
            dev.upload(&br, DT_BF16),
            dev.upload(&gate, DT_BF16),
            dev.upload(&base, DT_BF16),
        );
        for with_gate in [true, false] {
            let px = dev.upload(&x, DT_BF16);
            let o = |p: u64| if with_gate { p } else { 0 };
            unsafe {
                dk_gated_residual_adaln_bf16(
                    px as _,
                    pbr as _,
                    br_bs as i64,
                    br_ss as i64,
                    o(pgate) as _,
                    g_bs as i64,
                    g_ss as i64,
                    o(pbase) as _,
                    mod_s as i32,
                    bc as i32,
                    sc as i32,
                    dim as i32,
                    st,
                )
            };
            let want: Vec<f32> = (0..n)
                .map(|i| {
                    let (row, c) = (i / dim, i % dim);
                    let (b, s) = (row / sc, row % sc);
                    let g = if with_gate {
                        gate[b * g_bs + (s % mod_s) * g_ss + c] + base[c]
                    } else {
                        1.0
                    };
                    x[i] + br[b * br_bs + s * br_ss + c] * g
                })
                .collect();
            assert_close(&dev.download(px, n, DT_BF16), &want, DT_BF16, 1e-6);
        }

        // Flux MLP activations from [rows, 2 * hidden (+3)] into the middle of wider rows.
        let (rows, hidden, s_stride, d_stride) = (3usize, 50usize, 103usize, 60usize);
        let src = input(rows * s_stride, 71, 3.0, DT_BF16);
        let ps = dev.upload(&src, DT_BF16);
        for act in [0, 1, 2] {
            let fill = vec![5.0f32; rows * d_stride];
            let pd = dev.upload(&fill, DT_BF16);
            unsafe {
                dk_flux_mlp_act_strided_bf16(
                    ps as _,
                    s_stride as i64,
                    pd as _,
                    d_stride as i64,
                    rows as i64,
                    hidden as i32,
                    act,
                    st,
                )
            };
            let mut want = fill.clone();
            for r in 0..rows {
                for c in 0..hidden {
                    let (x1, x2) = (src[r * s_stride + c], src[r * s_stride + hidden + c]);
                    want[r * d_stride + c] = match act {
                        1 => silu(x1) * x2,
                        2 => silu(x2) * x1,
                        _ => gelu_tanh(x1),
                    };
                }
            }
            assert_close(&dev.download(pd, want.len(), DT_BF16), &want, DT_BF16, 1e-5);
        }

        let (rows, cols) = (3usize, 37usize);
        let y = input(rows * cols, 72, 2.0, DT_BF16);
        let bias = values(cols, 73, 1.0);
        let res = input(rows * cols, 74, 2.0, DT_BF16);
        let (pbias, pres) = (dev.upload(&bias, DT_F32), dev.upload(&res, DT_BF16));
        for (ub, ur) in [(true, true), (false, true), (true, false)] {
            let py = dev.upload(&y, DT_BF16);
            let (bp, rp) = (if ub { pbias } else { 0 }, if ur { pres } else { 0 });
            unsafe {
                dk_bias_add_residual_bf16(
                    py as _,
                    bp as _,
                    rp as _,
                    rows as i64,
                    cols as i32,
                    -0.5,
                    st,
                )
            };
            let want: Vec<f32> = (0..y.len())
                .map(|i| {
                    y[i] + if ub { bias[i % cols] } else { 0.0 }
                        - if ur { 0.5 * res[i] } else { 0.0 }
                })
                .collect();
            assert_close(&dev.download(py, y.len(), DT_BF16), &want, DT_BF16, 1e-6);
        }

        let (bc, sl, dim) = (3usize, 5usize, 7usize);
        let lens = [5, 2, 0];
        let x = input(bc * sl * dim, 75, 2.0, DT_BF16);
        let (px, pl) = (dev.upload(&x, DT_BF16), dev.upload_i32(&lens));
        unsafe { dk_zero_masked_tail_bf16(px as _, pl as _, bc as i32, sl as i32, dim as i32, st) };
        let want: Vec<f32> = (0..x.len())
            .map(|i| {
                if (i / dim) % sl >= lens[i / dim / sl] as usize {
                    0.0
                } else {
                    x[i]
                }
            })
            .collect();
        assert_eq!(dev.download(px, x.len(), DT_BF16), want);

        let n = 1000usize;
        let x = values(n, 76, 5.0);
        let (px, py) = (dev.upload(&x, DT_F32), dev.alloc(n * 4));
        for act in [0, 1, 2] {
            unsafe { dk_vision_act_f32(px as _, py as _, n as i64, act, st) };
            let want: Vec<f32> = x
                .iter()
                .map(|&v| match act {
                    0 => 0.5 * v * (1.0 + erf(v / 2f32.sqrt())),
                    1 => v / (1.0 + (-1.702 * v).exp()),
                    _ => gelu_tanh(v),
                })
                .collect();
            assert_close(&dev.download(py, n, DT_F32), &want, DT_F32, 2e-6);
        }

        let (rows, steps, pd) = (3usize, 3usize, 10usize);
        let raw = values(rows * steps * pd, 77, 2.0);
        let w8 = [0.5f32, -1.0, 2.0, 100.0, 100.0, 100.0, 100.0, 100.0];
        let (praw, pout) = (dev.upload(&raw, DT_F32), dev.alloc(rows * pd * 4));
        for host_w in [Some(&w8), None] {
            let wp = host_w.map_or(std::ptr::null(), |w| w.as_ptr());
            unsafe {
                dk_pdd_head_combine_f32(
                    praw as _,
                    pout as _,
                    rows as i64,
                    steps as i32,
                    pd as i32,
                    wp,
                    st,
                )
            };
            let want: Vec<f32> = (0..rows * pd)
                .map(|i| {
                    let (r, d) = (i / pd, i % pd);
                    let ws = host_w.map_or([1.0, 0.0, 0.0], |w| [w[0], w[1], w[2]]);
                    (0..steps)
                        .map(|k| ws[k] * raw[(r * steps + k) * pd + d])
                        .sum()
                })
                .collect();
            assert_close(&dev.download(pout, rows * pd, DT_F32), &want, DT_F32, 1e-6);
        }
    }
}
