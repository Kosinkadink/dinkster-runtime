//! AnimateDiff and N-D context windows, adapter and control-slot kernels, and the LLM decode
//! helpers (`kernels.cu` and `implicit_conv.cu`).
//!
//! The window scatter-accumulate entry points add into FP32 accumulators without float
//! atomics, which Vulkan does not guarantee (`shaderBufferFloat32AtomicAdd`). The dispatch
//! covers the window elements as in CUDA, but only the first window element that maps to a
//! given accumulator (first in index-list order on every axis) writes it: it adds every
//! window element with the same target, including repeated indices of looped or wrapped
//! windows, in index order. Accumulators therefore get one writer each, and repeated indices
//! still count once per occurrence. The AnimateDiff `[b, F, S*C]` window kernels run as the
//! N-D kernels with `mid_c = S*C` and unit spatial axes.

use super::shaders::{
    WIN_ADAIN, WIN_AD_LN, WIN_AD_PERM, WIN_CTRL_ACCUM, WIN_KV_PREFILL, WIN_LORA_SCALE,
    WIN_ND_FINALIZE, WIN_ND_GATHER, WIN_ND_SCATTER, WIN_QK_ROPE, WIN_SAMPLE_PICK,
    WIN_SAMPLE_SHARDS,
};
use super::{addr, dt_vae3d, elems, launch, rows, stream, DT_BF16};
use dinkster_hal::vulkan::Stream;
use std::ffi::c_void;

/// `p` or the null page, and `bit` when `p` is present (see `IF_SET` in `common.glsl`).
fn opt(s: &Stream, p: u64, bit: i32) -> (u64, i32) {
    (s.or_null_page(p), if p != 0 { bit } else { 0 })
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct NdArgs {
    src: u64,
    dst: u64,
    acc_w: u64,
    t_idx: u64,
    h_idx: u64,
    w_idx: u64,
    t_wt: u64,
    h_wt: u64,
    w_wt: u64,
    mid_c: u64,
    outer: i32,
    full_t: i32,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_t_raw: i32,
    t_skip: i32,
    sub_h: i32,
    sub_w: i32,
    dt: i32,
    flags: i32,
    mode: i32,
}

/// Window geometry of `[outer, T, mid_c, H, W]` tensors.
#[derive(Clone, Copy)]
struct Nd {
    outer: i32,
    full_t: i32,
    mid_c: i64,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_h: i32,
    sub_w: i32,
}

impl Nd {
    /// AnimateDiff `[b, F, S*C]` windows of `sub_f` frames.
    fn frames(b_cond: i32, full_f: i32, sub_f: i32, s_c: i64) -> Self {
        Self {
            outer: b_cond,
            full_t: full_f,
            mid_c: s_c,
            full_h: 1,
            full_w: 1,
            sub_t: sub_f,
            sub_h: 1,
            sub_w: 1,
        }
    }

    fn window_elems(&self) -> i64 {
        self.outer as i64 * self.sub_t as i64 * self.mid_c * self.sub_h as i64 * self.sub_w as i64
    }

    fn full_elems(&self) -> i64 {
        self.outer as i64
            * self.full_t as i64
            * self.mid_c
            * self.full_h as i64
            * self.full_w as i64
    }

    fn args(&self, s: &Stream, src: u64, dst: u64, dt: i32) -> NdArgs {
        let null = s.or_null_page(0);
        NdArgs {
            src,
            dst,
            acc_w: null,
            t_idx: null,
            h_idx: null,
            w_idx: null,
            t_wt: null,
            h_wt: null,
            w_wt: null,
            mid_c: self.mid_c as u64,
            outer: self.outer,
            full_t: self.full_t,
            full_h: self.full_h,
            full_w: self.full_w,
            sub_t: self.sub_t,
            sub_t_raw: self.sub_t,
            t_skip: 0,
            sub_h: self.sub_h,
            sub_w: self.sub_w,
            dt,
            flags: 0,
            mode: 0,
        }
    }
}

const T_IDX: i32 = 1;
const H_IDX: i32 = 2;
const W_IDX: i32 = 4;
const T_WT: i32 = 8;
const H_WT: i32 = 16;
const W_WT: i32 = 32;
/// Finalize: divide by the weight clamped to 1e-12 instead of writing 0 where it is not positive.
const CLAMP_WEIGHT: i32 = 1;

unsafe fn gather(nd: Nd, src: u64, idxs: [u64; 3], dst: u64, dt: i32, st: *mut c_void) {
    let total = nd.window_elems();
    if total <= 0 {
        return;
    }
    let s = stream(st);
    let mut a = nd.args(s, src, dst, dt);
    let (t, ft) = opt(s, idxs[0], T_IDX);
    let (h, fh) = opt(s, idxs[1], H_IDX);
    let (w, fw) = opt(s, idxs[2], W_IDX);
    (a.t_idx, a.h_idx, a.w_idx, a.flags) = (t, h, w, ft | fh | fw);
    launch(s, &WIN_ND_GATHER, &a, elems(total as u64));
}

/// Adds window values times the per-axis weights into `acc_val` and the weights into `acc_w`.
unsafe fn scatter_add(
    nd: Nd,
    src: u64,
    sub_t_raw: i32,
    t_skip: i32,
    idxs: [u64; 3],
    weights: [u64; 3],
    acc: [u64; 2],
    dt: i32,
    st: *mut c_void,
) {
    let total = nd.window_elems();
    if total <= 0 {
        return;
    }
    let s = stream(st);
    let mut a = nd.args(s, src, acc[0], dt);
    a.acc_w = acc[1];
    a.sub_t_raw = sub_t_raw;
    a.t_skip = t_skip;
    let mut flags = 0;
    let mut slot = |p: u64, bit: i32| {
        let (q, f) = opt(s, p, bit);
        flags |= f;
        q
    };
    a.t_idx = slot(idxs[0], T_IDX);
    a.h_idx = slot(idxs[1], H_IDX);
    a.w_idx = slot(idxs[2], W_IDX);
    a.t_wt = slot(weights[0], T_WT);
    a.h_wt = slot(weights[1], H_WT);
    a.w_wt = slot(weights[2], W_WT);
    a.flags = flags;
    launch(s, &WIN_ND_SCATTER, &a, elems(total as u64));
}

unsafe fn finalize(
    nd: Nd,
    acc_val: u64,
    acc_w: u64,
    dst: u64,
    dt: i32,
    mode: i32,
    st: *mut c_void,
) {
    let total = nd.full_elems();
    if total <= 0 {
        return;
    }
    let s = stream(st);
    let mut a = nd.args(s, acc_val, dst, dt);
    a.acc_w = acc_w;
    a.mode = mode;
    launch(s, &WIN_ND_FINALIZE, &a, elems(total as u64));
}

pub unsafe fn dk_ad_gather_window_bf16(
    src_bfsc_bf16: *const c_void,
    sub_idxs_dev: *const i32,
    dst_sub_bf16: *mut c_void,
    b_cond: i32,
    full_f: i32,
    sub_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    gather(
        Nd::frames(b_cond, full_f, sub_f, s_c),
        addr(src_bfsc_bf16),
        [addr(sub_idxs_dev), 0, 0],
        addr(dst_sub_bf16),
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_ad_scatter_add_window_f32(
    sub_bfsc_bf16: *const c_void,
    sub_idxs_dev: *const i32,
    weights_f32: *const f32,
    acc_val_f32: *mut f32,
    acc_w_f32: *mut f32,
    b_cond: i32,
    full_f: i32,
    sub_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    scatter_add(
        Nd::frames(b_cond, full_f, sub_f, s_c),
        addr(sub_bfsc_bf16),
        sub_f,
        0,
        [addr(sub_idxs_dev), 0, 0],
        [addr(weights_f32), 0, 0],
        [addr(acc_val_f32), addr(acc_w_f32)],
        DT_BF16,
        stream,
    );
}

pub unsafe fn dk_ad_finalize_window_bf16(
    acc_val_f32: *const f32,
    acc_w_f32: *const f32,
    dst_bfsc_bf16: *mut c_void,
    b_cond: i32,
    full_f: i32,
    s_c: i64,
    stream: *mut c_void,
) {
    finalize(
        Nd::frames(b_cond, full_f, 1, s_c),
        addr(acc_val_f32),
        addr(acc_w_f32),
        addr(dst_bfsc_bf16),
        DT_BF16,
        CLAMP_WEIGHT,
        stream,
    );
}

/// `dtype_code` follows `vae3d_dit_te.cu`: 0 FP32, 1 BF16, 2 FP16.
pub unsafe fn dk_window_gather_nd(
    src: *const c_void,
    t_idxs: *const i32,
    h_idxs: *const i32,
    w_idxs: *const i32,
    dst: *mut c_void,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_h: i32,
    sub_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let nd = Nd {
        outer,
        full_t,
        mid_c: mid_c as i64,
        full_h,
        full_w,
        sub_t,
        sub_h,
        sub_w,
    };
    gather(
        nd,
        addr(src),
        [addr(t_idxs), addr(h_idxs), addr(w_idxs)],
        addr(dst),
        dt_vae3d(dtype_code),
        stream,
    );
}

pub unsafe fn dk_window_scatter_add_nd_f32(
    sub_src: *const c_void,
    t_idxs: *const i32,
    h_idxs: *const i32,
    w_idxs: *const i32,
    t_weights: *const f32,
    h_weights: *const f32,
    w_weights: *const f32,
    acc_val_f32: *mut f32,
    acc_w_f32: *mut f32,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    sub_t: i32,
    sub_t_raw: i32,
    t_skip_front: i32,
    sub_h: i32,
    sub_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let nd = Nd {
        outer,
        full_t,
        mid_c: mid_c as i64,
        full_h,
        full_w,
        sub_t,
        sub_h,
        sub_w,
    };
    scatter_add(
        nd,
        addr(sub_src),
        sub_t_raw,
        t_skip_front,
        [addr(t_idxs), addr(h_idxs), addr(w_idxs)],
        [addr(t_weights), addr(h_weights), addr(w_weights)],
        [addr(acc_val_f32), addr(acc_w_f32)],
        dt_vae3d(dtype_code),
        stream,
    );
}

pub unsafe fn dk_window_finalize_nd(
    acc_val_f32: *const f32,
    acc_w_f32: *const f32,
    dst: *mut c_void,
    outer: i32,
    full_t: i32,
    mid_c: i32,
    full_h: i32,
    full_w: i32,
    dtype_code: i32,
    stream: *mut c_void,
) {
    let nd = Nd {
        outer,
        full_t,
        mid_c: mid_c as i64,
        full_h,
        full_w,
        sub_t: 1,
        sub_h: 1,
        sub_w: 1,
    };
    finalize(
        nd,
        addr(acc_val_f32),
        addr(acc_w_f32),
        addr(dst),
        dt_vae3d(dtype_code),
        0,
        stream,
    );
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AdArgs {
    src: u64,
    dst: u64,
    pe: u64,
    ln_w: u64,
    ln_b: u64,
    b: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    op: i32,
    flags: i32,
    eps: f32,
}

const AD_TO_BSFC_PE: i32 = 0;
const AD_TO_BFSC: i32 = 1;
const AD_TO_BFSC_ADD: i32 = 2;

unsafe fn ad_perm(
    src: u64,
    dst: u64,
    pe: u64,
    b: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    op: i32,
    st: *mut c_void,
) {
    let total = b as i64 * f as i64 * s as i64 * c as i64;
    if total <= 0 {
        return;
    }
    let sm = stream(st);
    let (pe, flags) = opt(sm, pe, 1);
    let null = sm.or_null_page(0);
    let args = AdArgs {
        src,
        dst,
        pe,
        ln_w: null,
        ln_b: null,
        b,
        f,
        s,
        c,
        pe_len,
        op,
        flags,
        eps: 0.0,
    };
    launch(sm, &WIN_AD_PERM, &args, elems(total as u64));
}

pub unsafe fn dk_ad_bfsc_to_bsfc_pe_bf16(
    src_bf16: *const c_void,
    pe_f32: *const f32,
    dst_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    stream: *mut c_void,
) {
    ad_perm(
        addr(src_bf16),
        addr(dst_bf16),
        addr(pe_f32),
        b_cond,
        f,
        s,
        c,
        pe_len,
        AD_TO_BSFC_PE,
        stream,
    );
}

pub unsafe fn dk_ad_bsfc_to_bfsc_bf16(
    src_bf16: *const c_void,
    dst_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    stream: *mut c_void,
) {
    ad_perm(
        addr(src_bf16),
        addr(dst_bf16),
        0,
        b_cond,
        f,
        s,
        c,
        0,
        AD_TO_BFSC,
        stream,
    );
}

pub unsafe fn dk_ad_bsfc_to_bfsc_add_bf16(
    src_bsfc_bf16: *const c_void,
    dst_bfsc_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    stream: *mut c_void,
) {
    if c <= 0 {
        return;
    }
    ad_perm(
        addr(src_bsfc_bf16),
        addr(dst_bfsc_bf16),
        0,
        b_cond,
        f,
        s,
        c,
        0,
        AD_TO_BFSC_ADD,
        stream,
    );
}

pub unsafe fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(
    src_bfsc_bf16: *const c_void,
    ln_w_bf16: *const c_void,
    ln_b_bf16: *const c_void,
    pe_f32: *const f32,
    dst_bsfc_bf16: *mut c_void,
    b_cond: i32,
    f: i32,
    s: i32,
    c: i32,
    pe_len: i32,
    eps: f32,
    stream: *mut c_void,
) {
    let total_rows = b_cond as i64 * f as i64 * s as i64;
    if total_rows <= 0 || c <= 0 {
        return;
    }
    let sm = super::stream(stream);
    let (pe, f_pe) = opt(sm, addr(pe_f32), 1);
    let (ln_b, f_b) = opt(sm, addr(ln_b_bf16), 2);
    let args = AdArgs {
        src: addr(src_bfsc_bf16),
        dst: addr(dst_bsfc_bf16),
        pe,
        ln_w: addr(ln_w_bf16),
        ln_b,
        b: b_cond,
        f,
        s,
        c,
        pe_len,
        op: 0,
        flags: f_pe | f_b,
        eps,
    };
    launch(sm, &WIN_AD_LN, &args, rows(total_rows as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct LoraArgs {
    mid: u64,
    scales: u64,
    ids: u64,
    mask: u64,
    b_lanes: i32,
    s_tokens: i32,
    rank_sum: i32,
    num_adapters: i32,
    mask_lane: i32,
    flags: i32,
}

pub unsafe fn dk_scale_bypass_lora_lanes_bf16(
    mid_bf16: *mut c_void,
    d_hook_scales: *const f32,
    adapter_ids: *const i32,
    spatial_mask: *const f32,
    b_lanes: i32,
    s_tokens: i32,
    rank_sum: i32,
    num_adapters: i32,
    mask_has_lane_dim: i32,
    stream: *mut c_void,
) {
    let total = b_lanes as i64 * s_tokens as i64 * rank_sum as i64;
    if total <= 0 {
        return;
    }
    let s = super::stream(stream);
    let (mask, flags) = opt(s, addr(spatial_mask), 1);
    let args = LoraArgs {
        mid: addr(mid_bf16),
        scales: addr(d_hook_scales),
        ids: addr(adapter_ids),
        mask,
        b_lanes,
        s_tokens,
        rank_sum,
        num_adapters,
        mask_lane: mask_has_lane_dim,
        flags,
    };
    launch(s, &WIN_LORA_SCALE, &args, elems(total as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AccumArgs {
    src: u64,
    dst: u64,
    lane_frame_scales: u64,
    block_weights: u64,
    mask: u64,
    src_b_stride: i64,
    dst_b_stride: i64,
    dst_tok_offset: i64,
    block_idx: i32,
    scalar_block_weight: f32,
    b_lanes: i32,
    src_b: i32,
    f: i32,
    h_dst: i32,
    w_dst: i32,
    c: i32,
    mask_f: i32,
    h_mask: i32,
    w_mask: i32,
    accumulate: i32,
    flags: i32,
    pad: i32,
}

pub unsafe fn dk_accum_modulated_control_bf16(
    src_bf16: *const c_void,
    src_b_stride: i64,
    dst_bf16: *mut c_void,
    dst_b_stride: i64,
    dst_tok_offset: i64,
    d_lane_frame_scales: *const f32,
    d_block_weights: *const f32,
    block_idx: i32,
    scalar_block_weight: f32,
    d_mask_f32: *const f32,
    b_lanes: i32,
    src_b: i32,
    f: i32,
    h_dst: i32,
    w_dst: i32,
    c: i32,
    mask_f: i32,
    h_mask: i32,
    w_mask: i32,
    accumulate: i32,
    stream: *mut c_void,
) {
    let total = b_lanes as i64 * f as i64 * h_dst as i64 * w_dst as i64 * c as i64;
    if total <= 0 {
        return;
    }
    let s = super::stream(stream);
    let (lane_frame_scales, f1) = opt(s, addr(d_lane_frame_scales), 1);
    let (block_weights, f2) = opt(s, addr(d_block_weights), 2);
    let (mask, f4) = opt(s, addr(d_mask_f32), 4);
    let args = AccumArgs {
        src: addr(src_bf16),
        dst: addr(dst_bf16),
        lane_frame_scales,
        block_weights,
        mask,
        src_b_stride,
        dst_b_stride,
        dst_tok_offset,
        block_idx,
        scalar_block_weight,
        b_lanes,
        src_b,
        f,
        h_dst,
        w_dst,
        c,
        mask_f,
        h_mask,
        w_mask,
        accumulate,
        flags: f1 | f2 | f4,
        pad: 0,
    };
    launch(s, &WIN_CTRL_ACCUM, &args, elems(total as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AdainArgs {
    x: u64,
    ref_: u64,
    lane_scales: u64,
    block_weights: u64,
    mask: u64,
    x_b_stride: i64,
    ref_b_stride: i64,
    block_idx: i32,
    scalar_block_weight: f32,
    b_lanes: i32,
    ref_b: i32,
    h_dst: i32,
    w_dst: i32,
    s_ref: i32,
    c: i32,
    h_mask: i32,
    w_mask: i32,
    eps: f32,
    flags: i32,
}

pub unsafe fn dk_adain_spatial_blend_bf16(
    x_bf16: *mut c_void,
    x_b_stride: i64,
    ref_bf16: *const c_void,
    ref_b_stride: i64,
    d_lane_scales: *const f32,
    d_block_weights: *const f32,
    block_idx: i32,
    scalar_block_weight: f32,
    d_mask_f32: *const f32,
    b_lanes: i32,
    ref_b: i32,
    h_dst: i32,
    w_dst: i32,
    s_ref: i32,
    c: i32,
    h_mask: i32,
    w_mask: i32,
    eps: f32,
    stream: *mut c_void,
) {
    if b_lanes <= 0 || c <= 0 || h_dst <= 0 || w_dst <= 0 || s_ref <= 0 {
        return;
    }
    let s = super::stream(stream);
    let (lane_scales, f1) = opt(s, addr(d_lane_scales), 1);
    let (block_weights, f2) = opt(s, addr(d_block_weights), 2);
    let (mask, f4) = opt(s, addr(d_mask_f32), 4);
    let args = AdainArgs {
        x: addr(x_bf16),
        ref_: addr(ref_bf16),
        lane_scales,
        block_weights,
        mask,
        x_b_stride,
        ref_b_stride,
        block_idx,
        scalar_block_weight,
        b_lanes,
        ref_b,
        h_dst,
        w_dst,
        s_ref,
        c,
        h_mask,
        w_mask,
        eps,
        flags: f1 | f2 | f4,
    };
    launch(s, &WIN_ADAIN, &args, rows(b_lanes as u64 * c as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct KvArgs {
    k_src: u64,
    v_src: u64,
    k_cache: u64,
    v_cache: u64,
    src_row_stride: i64,
    start_pos: i32,
    seq_len: i32,
    kv_width: i32,
    pad: i32,
}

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
    let total = seq_len as i64 * kv_width as i64;
    if total <= 0 {
        return;
    }
    let args = KvArgs {
        k_src: addr(k_src),
        v_src: addr(v_src),
        k_cache: addr(k_cache),
        v_cache: addr(v_cache),
        src_row_stride,
        start_pos,
        seq_len,
        kv_width,
        pad: 0,
    };
    launch(
        super::stream(stream),
        &WIN_KV_PREFILL,
        &args,
        elems(total as u64),
    );
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct QkArgs {
    q: u64,
    k: u64,
    q_w: u64,
    k_w: u64,
    cos_t: u64,
    sin_t: u64,
    cache_pos: u64,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    max_seq_len: i32,
    add_one: i32,
    flags: i32,
    eps: f32,
    pad: i32,
}

pub unsafe fn dk_qk_rms_rope_decode_bf16(
    q_ptr: *mut c_void,
    k_ptr: *mut c_void,
    q_norm_w: *const c_void,
    k_norm_w: *const c_void,
    cos_table: *const f32,
    sin_table: *const f32,
    cache_pos_dev: *const i32,
    h_q: i32,
    h_k: i32,
    head_dim: i32,
    max_seq_len: i32,
    eps: f32,
    add_one: i32,
    stream: *mut c_void,
) {
    if h_q + h_k <= 0 {
        return;
    }
    let s = super::stream(stream);
    let (q_w, f1) = opt(s, addr(q_norm_w), 1);
    let (k_w, f2) = opt(s, addr(k_norm_w), 2);
    let args = QkArgs {
        q: addr(q_ptr),
        k: addr(k_ptr),
        q_w,
        k_w,
        cos_t: addr(cos_table),
        sin_t: addr(sin_table),
        cache_pos: addr(cache_pos_dev),
        h_q,
        h_k,
        head_dim,
        max_seq_len,
        add_one,
        flags: f1 | f2,
        eps,
        pad: 0,
    };
    launch(s, &WIN_QK_ROPE, &args, rows((h_q + h_k) as u64));
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SampleArgs {
    logits: u64,
    scratch: u64,
    cur_tok: u64,
    gen_ids: u64,
    step_idx: u64,
    cache_pos: u64,
    rng: u64,
    vocab: i32,
    max_steps: i32,
    do_sample: i32,
    top_k: i32,
    temperature: f32,
    inv_t: f32,
    top_p: f32,
    pad: i32,
}

/// Workgroups of the first sampler stage; each keeps 4 candidates, 256 in total.
const SAMPLE_SHARDS: u32 = 64;

/// Picks the next token from BF16 logits on the device. `sampler_scratch_dev` holds at
/// least 2048 bytes (256 candidate values and indices).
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
    let s = super::stream(stream);
    let args = SampleArgs {
        logits: addr(logits_bf16),
        scratch: addr(sampler_scratch_dev),
        cur_tok: addr(cur_tok_dev),
        gen_ids: addr(gen_ids_dev),
        step_idx: addr(step_idx_dev),
        cache_pos: addr(cache_pos_dev),
        rng: addr(rng_state_dev),
        vocab: vocab_size,
        max_steps,
        do_sample,
        top_k,
        temperature,
        inv_t: 1.0 / temperature,
        top_p,
        pad: 0,
    };
    launch(s, &WIN_SAMPLE_SHARDS, &args, [SAMPLE_SHARDS, 1, 1]);
    launch(s, &WIN_SAMPLE_PICK, &args, [1, 1, 1]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::testutil::*;
    use crate::vulkan::DT_F32;
    use std::ptr::null;

    fn bf(v: f32) -> f32 {
        round(&[v], DT_BF16)[0]
    }

    /// Frame-major <-> token-major AnimateDiff layouts, with positional encodings on the first
    /// `pe_len` frames only, the in-place add back, and the fused LayerNorm with and without
    /// bias across a channel count larger than one workgroup.
    #[test]
    fn ad_layout_kernels_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (b, f, s, c, pe_len) = (2usize, 5usize, 7usize, 37usize, 3usize);
        let n = b * f * s * c;
        let x = round(&values(n, 11, 3.0), DT_BF16);
        let pe = values(f * c, 12, 0.5);
        let px = dev.upload(&x, DT_BF16);
        let ppe = dev.upload(&pe, DT_F32);
        let py = dev.alloc(n * 2);
        let bfsc = |bi: usize, fr: usize, sp: usize, ch: usize| ((bi * f + fr) * s + sp) * c + ch;
        let bsfc = |bi: usize, fr: usize, sp: usize, ch: usize| ((bi * s + sp) * f + fr) * c + ch;
        let all = || {
            (0..b).flat_map(move |bi| {
                (0..f).flat_map(move |fr| {
                    (0..s).flat_map(move |sp| (0..c).map(move |ch| (bi, fr, sp, ch)))
                })
            })
        };

        unsafe {
            dk_ad_bfsc_to_bsfc_pe_bf16(
                px as _,
                ppe as _,
                py as _,
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                pe_len as i32,
                st,
            )
        };
        let mut want = vec![0.0; n];
        for (bi, fr, sp, ch) in all() {
            let add = if fr < pe_len { pe[fr * c + ch] } else { 0.0 };
            want[bsfc(bi, fr, sp, ch)] = bf(x[bfsc(bi, fr, sp, ch)] + add);
        }
        assert_eq!(dev.download(py, n, DT_BF16), want);

        unsafe {
            dk_ad_bfsc_to_bsfc_pe_bf16(
                px as _,
                null(),
                py as _,
                b as i32,
                f as i32,
                s as i32,
                c as i32,
                pe_len as i32,
                st,
            )
        };
        let mut moved = vec![0.0; n];
        for (bi, fr, sp, ch) in all() {
            moved[bsfc(bi, fr, sp, ch)] = x[bfsc(bi, fr, sp, ch)];
        }
        assert_eq!(dev.download(py, n, DT_BF16), moved);

        let pback = dev.alloc(n * 2);
        unsafe {
            dk_ad_bsfc_to_bfsc_bf16(
                py as _, pback as _, b as i32, f as i32, s as i32, c as i32, st,
            )
        };
        assert_eq!(dev.download(pback, n, DT_BF16), x);

        let base = round(&values(n, 13, 2.0), DT_BF16);
        let pbase = dev.upload(&base, DT_BF16);
        unsafe {
            dk_ad_bsfc_to_bfsc_add_bf16(
                py as _, pbase as _, b as i32, f as i32, s as i32, c as i32, st,
            )
        };
        let want: Vec<f32> = base.iter().zip(&x).map(|(a, v)| bf(a + v)).collect();
        assert_eq!(dev.download(pbase, n, DT_BF16), want);

        for (c, with_bias, with_pe) in [(200usize, true, true), (37, false, false)] {
            let n = b * f * s * c;
            let x = round(&values(n, 14, 3.0), DT_BF16);
            let w = round(&values(c, 15, 1.5), DT_BF16);
            let bias = round(&values(c, 16, 0.5), DT_BF16);
            let pe = values(f * c, 17, 0.5);
            let (px, pw, pb, ppe) = (
                dev.upload(&x, DT_BF16),
                dev.upload(&w, DT_BF16),
                dev.upload(&bias, DT_BF16),
                dev.upload(&pe, DT_F32),
            );
            let py = dev.alloc(n * 2);
            let eps = 1e-5;
            unsafe {
                dk_ad_ln_bfsc_to_bsfc_pe_bf16(
                    px as _,
                    pw as _,
                    if with_bias { pb as _ } else { null() },
                    if with_pe { ppe as _ } else { null() },
                    py as _,
                    b as i32,
                    f as i32,
                    s as i32,
                    c as i32,
                    pe_len as i32,
                    eps,
                    st,
                )
            };
            let mut want = vec![0.0; n];
            for bi in 0..b {
                for fr in 0..f {
                    for sp in 0..s {
                        let row = &x[((bi * f + fr) * s + sp) * c..][..c];
                        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / c as f64;
                        let var =
                            row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / c as f64;
                        let out = ((bi * s + sp) * f + fr) * c;
                        for ch in 0..c {
                            let mut y =
                                (row[ch] as f64 - mean) / (var + eps as f64).sqrt() * w[ch] as f64;
                            if with_bias {
                                y += bias[ch] as f64;
                            }
                            if with_pe && fr < pe_len {
                                y += pe[fr * c + ch] as f64;
                            }
                            want[out + ch] = y as f32;
                        }
                    }
                }
            }
            assert_close(&dev.download(py, n, DT_BF16), &want, DT_BF16, 1e-3);
        }
    }

    /// Two overlapping AnimateDiff frame windows, the second wrapping around and repeating a
    /// frame, accumulate weighted values and per-frame weights; frames no window covers
    /// finalize to zero.
    #[test]
    fn ad_context_windows_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (b, full_f, sub_f, s_c) = (2usize, 9usize, 5usize, 301usize);
        let full = round(&values(b * full_f * s_c, 21, 2.0), DT_BF16);
        let pfull = dev.upload(&full, DT_BF16);
        let windows: [([i32; 5], [f32; 5]); 2] = [
            ([0, 1, 2, 3, 4], [0.5, 1.0, 1.0, 1.0, 0.5]),
            ([7, 8, 0, 1, 0], [0.25, 1.0, 0.75, 1.0, 0.5]),
        ];
        let sub_n = b * sub_f * s_c;
        let psub = dev.alloc(sub_n * 2);
        let pacc = dev.upload(&vec![0.0; b * full_f * s_c], DT_F32);
        let pacc_w = dev.upload(&vec![0.0; full_f], DT_F32);
        let mut acc = vec![0.0f32; b * full_f * s_c];
        let mut acc_w = vec![0.0f32; full_f];
        for (k, (idxs, wts)) in windows.iter().enumerate() {
            let pidx = dev.upload_i32(idxs);
            let pw = dev.upload(wts, DT_F32);
            unsafe {
                dk_ad_gather_window_bf16(
                    pfull as _,
                    pidx as _,
                    psub as _,
                    b as i32,
                    full_f as i32,
                    sub_f as i32,
                    s_c as i64,
                    st,
                )
            };
            let got = dev.download(psub, sub_n, DT_BF16);
            for bi in 0..b {
                for (sf, &ff) in idxs.iter().enumerate() {
                    for e in 0..s_c {
                        assert_eq!(
                            got[(bi * sub_f + sf) * s_c + e],
                            full[(bi * full_f + ff as usize) * s_c + e]
                        );
                    }
                }
            }

            let sub = round(&values(sub_n, 22 + k as u64, 3.0), DT_BF16);
            let psrc = dev.upload(&sub, DT_BF16);
            unsafe {
                dk_ad_scatter_add_window_f32(
                    psrc as _,
                    pidx as _,
                    pw as _,
                    pacc as _,
                    pacc_w as _,
                    b as i32,
                    full_f as i32,
                    sub_f as i32,
                    s_c as i64,
                    st,
                )
            };
            for bi in 0..b {
                for (sf, &ff) in idxs.iter().enumerate() {
                    for e in 0..s_c {
                        acc[(bi * full_f + ff as usize) * s_c + e] +=
                            sub[(bi * sub_f + sf) * s_c + e] * wts[sf];
                    }
                }
            }
            for (sf, &ff) in idxs.iter().enumerate() {
                acc_w[ff as usize] += wts[sf];
            }
        }
        assert_close(&dev.download(pacc, acc.len(), DT_F32), &acc, DT_F32, 1e-6);
        assert_close(&dev.download(pacc_w, full_f, DT_F32), &acc_w, DT_F32, 0.0);
        assert_eq!(acc_w[5], 0.0);
        assert_eq!(acc_w[0], 1.75);

        let pout = dev.alloc(full.len() * 2);
        unsafe {
            dk_ad_finalize_window_bf16(
                pacc as _,
                pacc_w as _,
                pout as _,
                b as i32,
                full_f as i32,
                s_c as i64,
                st,
            )
        };
        let want: Vec<f32> = acc
            .iter()
            .enumerate()
            .map(|(i, &v)| v / acc_w[(i / s_c) % full_f].max(1e-12))
            .collect();
        assert_close(
            &dev.download(pout, full.len(), DT_BF16),
            &want,
            DT_BF16,
            1e-6,
        );
    }

    /// N-D windows in every element type: repeated time and height indices, identity width,
    /// a mix of present and absent per-axis weights, a skipped front anchor and a trailing
    /// guide frame in the window source, accumulation onto non-zero values, and finalize
    /// writing zero where no weight landed.
    #[test]
    fn nd_windows_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();
        let (outer, full_t, mid_c, full_h, full_w) = (2usize, 6usize, 3usize, 5usize, 7usize);
        let (sub_t, sub_h, sub_w, sub_t_raw, t_skip) = (4usize, 3usize, 7usize, 6usize, 1usize);
        let t_idx = [4i32, 5, 0, 5];
        let h_idx = [3i32, 4, 3];
        let t_wt = [0.5f32, 1.0, 0.75, 0.25];
        let w_wt: Vec<f32> = (0..sub_w).map(|i| 0.5 + 0.1 * i as f32).collect();
        let full_n = outer * full_t * mid_c * full_h * full_w;
        let full_at = |o: usize, t: usize, m: usize, h: usize, w: usize| {
            (((o * full_t + t) * mid_c + m) * full_h + h) * full_w + w
        };
        let (pt, ph) = (dev.upload_i32(&t_idx), dev.upload_i32(&h_idx));
        let (ptw, pww) = (dev.upload(&t_wt, DT_F32), dev.upload(&w_wt, DT_F32));

        for code in [0, 1, 2] {
            let dt = dt_vae3d(code);
            let full = round(&values(full_n, 31, 2.0), dt);
            let pfull = dev.upload(&full, dt);
            let win_n = outer * sub_t * mid_c * sub_h * sub_w;
            let pwin = dev.alloc(win_n * 4);
            unsafe {
                dk_window_gather_nd(
                    pfull as _,
                    pt as _,
                    ph as _,
                    null(),
                    pwin as _,
                    outer as i32,
                    full_t as i32,
                    mid_c as i32,
                    full_h as i32,
                    full_w as i32,
                    sub_t as i32,
                    sub_h as i32,
                    sub_w as i32,
                    code,
                    st,
                )
            };
            let got = dev.download(pwin, win_n, dt);
            let mut i = 0;
            for o in 0..outer {
                for &t in &t_idx {
                    for m in 0..mid_c {
                        for &h in &h_idx {
                            for w in 0..sub_w {
                                assert_eq!(got[i], full[full_at(o, t as usize, m, h as usize, w)]);
                                i += 1;
                            }
                        }
                    }
                }
            }

            let raw_n = outer * sub_t_raw * mid_c * sub_h * sub_w;
            let src = round(&values(raw_n, 32, 3.0), dt);
            let psrc = dev.upload(&src, dt);
            let mut acc = values(full_n, 33, 1.0);
            let mut acc_w = vec![0.0f32; full_t * full_h * full_w];
            let pacc = dev.upload(&acc, DT_F32);
            let pacc_w = dev.upload(&acc_w, DT_F32);
            unsafe {
                dk_window_scatter_add_nd_f32(
                    psrc as _,
                    pt as _,
                    ph as _,
                    null(),
                    ptw as _,
                    null(),
                    pww as _,
                    pacc as _,
                    pacc_w as _,
                    outer as i32,
                    full_t as i32,
                    mid_c as i32,
                    full_h as i32,
                    full_w as i32,
                    sub_t as i32,
                    sub_t_raw as i32,
                    t_skip as i32,
                    sub_h as i32,
                    sub_w as i32,
                    code,
                    st,
                )
            };
            for o in 0..outer {
                for (ti, &t) in t_idx.iter().enumerate() {
                    for m in 0..mid_c {
                        for (hi, &h) in h_idx.iter().enumerate() {
                            for w in 0..sub_w {
                                let wp = t_wt[ti] * w_wt[w];
                                let v = src[(((o * sub_t_raw + ti + t_skip) * mid_c + m) * sub_h
                                    + hi)
                                    * sub_w
                                    + w];
                                acc[full_at(o, t as usize, m, h as usize, w)] += v * wp;
                                if o == 0 && m == 0 {
                                    acc_w[(t as usize * full_h + h as usize) * full_w + w] += wp;
                                }
                            }
                        }
                    }
                }
            }
            assert_close(&dev.download(pacc, full_n, DT_F32), &acc, DT_F32, 1e-6);
            assert_close(
                &dev.download(pacc_w, acc_w.len(), DT_F32),
                &acc_w,
                DT_F32,
                0.0,
            );

            let pout = dev.alloc(full_n * 4);
            unsafe {
                dk_window_finalize_nd(
                    pacc as _,
                    pacc_w as _,
                    pout as _,
                    outer as i32,
                    full_t as i32,
                    mid_c as i32,
                    full_h as i32,
                    full_w as i32,
                    code,
                    st,
                )
            };
            let want: Vec<f32> = (0..full_n)
                .map(|i| {
                    let w = i % full_w;
                    let h = (i / full_w) % full_h;
                    let t = (i / (full_w * full_h * mid_c)) % full_t;
                    let d = acc_w[(t * full_h + h) * full_w + w];
                    if d > 0.0 {
                        acc[i] / d
                    } else {
                        0.0
                    }
                })
                .collect();
            assert!(want.iter().filter(|&&v| v == 0.0).count() > full_n / 2);
            assert_close(&dev.download(pout, full_n, dt), &want, dt, 1e-6);
        }
    }

    /// Bilinear resize of a mask plane, align_corners = false, as `F.interpolate` does it.
    fn resize(
        plane: &[f32],
        hm: usize,
        wm: usize,
        hd: usize,
        wd: usize,
        y: usize,
        x: usize,
    ) -> f32 {
        let src = |d: usize, n_src: usize, n_dst: usize| {
            let s = ((d as f64 + 0.5) * n_src as f64 / n_dst as f64 - 0.5).max(0.0);
            let i0 = (s.floor() as usize).min(n_src - 1);
            (i0, (i0 + 1).min(n_src - 1), s - i0 as f64)
        };
        let (y0, y1, fy) = src(y, hm, hd);
        let (x0, x1, fx) = src(x, wm, wd);
        let at = |yy: usize, xx: usize| plane[yy * wm + xx] as f64;
        let top = at(y0, x0) * (1.0 - fx) + at(y0, x1) * fx;
        let bot = at(y1, x0) * (1.0 - fx) + at(y1, x1) * fx;
        (top * (1.0 - fy) + bot * fy) as f32
    }

    /// Bypass-LoRA rank scaling with and without masks, modulated control accumulation with
    /// lane/frame scales, block weights, a resampled per-frame mask, strided and offset
    /// lanes and skipped zero-scale lanes, and AdaIN blending with a resampled mask and an
    /// untouched zero-scale lane.
    #[test]
    fn control_slot_kernels_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();

        let (lanes, toks, rank, adapters) = (3usize, 10usize, 13usize, 3usize);
        let ids: Vec<i32> = (0..rank).map(|r| (r * 7 % adapters) as i32).collect();
        let scales = values(lanes * adapters, 41, 2.0);
        let mask = values(lanes * toks, 42, 1.0);
        let mid = round(&values(lanes * toks * rank, 43, 3.0), DT_BF16);
        let (pids, pscales, pmask) = (
            dev.upload_i32(&ids),
            dev.upload(&scales, DT_F32),
            dev.upload(&mask, DT_F32),
        );
        for mode in 0..3 {
            let pmid = dev.upload(&mid, DT_BF16);
            let mask_ptr = if mode == 0 {
                null()
            } else {
                pmask as *const f32
            };
            unsafe {
                dk_scale_bypass_lora_lanes_bf16(
                    pmid as _,
                    pscales as _,
                    pids as _,
                    mask_ptr,
                    lanes as i32,
                    toks as i32,
                    rank as i32,
                    adapters as i32,
                    (mode == 2) as i32,
                    st,
                )
            };
            let want: Vec<f32> = (0..mid.len())
                .map(|i| {
                    let (lane, s, r) = (i / (toks * rank), (i / rank) % toks, i % rank);
                    let m = match mode {
                        0 => 1.0,
                        1 => mask[s],
                        _ => mask[lane * toks + s],
                    };
                    bf(mid[i] * (scales[lane * adapters + ids[r] as usize] * m))
                })
                .collect();
            assert_eq!(dev.download(pmid, mid.len(), DT_BF16), want);
        }

        // Control residual accumulation.
        let (src_b, f, h, w, c) = (2usize, 3usize, 5usize, 6usize, 10usize);
        let (mask_f, hm, wm) = (2usize, 3usize, 4usize);
        let tok = f * h * w;
        let (src_stride, dst_stride, tok_off) = (tok * c + 7, (tok + 6) * c, 4usize);
        let src = round(&values(src_b * src_stride, 44, 2.0), DT_BF16);
        let dst0 = round(&values(lanes * dst_stride, 45, 4.0), DT_BF16);
        let mut lfs = values(lanes * f, 46, 1.0);
        lfs[2 * f + 1] = 0.0;
        let bws = [2.0f32, 0.5];
        let cmask = values(mask_f * hm * wm, 47, 1.0);
        let (psrc, plfs, pbw, pcm) = (
            dev.upload(&src, DT_BF16),
            dev.upload(&lfs, DT_F32),
            dev.upload(&bws, DT_F32),
            dev.upload(&cmask, DT_F32),
        );
        for accumulate in [1, 0] {
            let pdst = dev.upload(&dst0, DT_BF16);
            let full = accumulate == 1;
            unsafe {
                dk_accum_modulated_control_bf16(
                    psrc as _,
                    src_stride as i64,
                    pdst as _,
                    dst_stride as i64,
                    tok_off as i64,
                    if full { plfs as _ } else { null() },
                    if full { pbw as _ } else { null() },
                    1,
                    0.75,
                    if full { pcm as _ } else { null() },
                    lanes as i32,
                    src_b as i32,
                    f as i32,
                    h as i32,
                    w as i32,
                    c as i32,
                    mask_f as i32,
                    hm as i32,
                    wm as i32,
                    accumulate,
                    st,
                )
            };
            let mut want = dst0.clone();
            for lane in 0..lanes {
                for t in 0..tok {
                    let (fi, y, x) = (t / (h * w), (t / w) % h, t % w);
                    let sc = if full {
                        let plane = &cmask[(fi % mask_f) * hm * wm..][..hm * wm];
                        lfs[lane * f + fi] * bws[1] * resize(plane, hm, wm, h, w, y, x)
                    } else {
                        0.75
                    };
                    if full && sc == 0.0 {
                        continue;
                    }
                    for ch in 0..c {
                        let s = src[(lane % src_b) * src_stride + t * c + ch];
                        let d = &mut want[lane * dst_stride + (tok_off + t) * c + ch];
                        *d = if full { *d + sc * s } else { sc * s };
                    }
                }
            }
            assert_close(
                &dev.download(pdst, want.len(), DT_BF16),
                &want,
                DT_BF16,
                1e-4,
            );
        }

        // AdaIN blend; lane 1 has scale 0 and stays as it was.
        let (ref_b, h, w, s_ref, c) = (2usize, 20usize, 15usize, 270usize, 5usize);
        let s_x = h * w;
        let (x_stride, ref_stride) = (s_x * c + 3, s_ref * c);
        let (hm, wm) = (4usize, 5usize);
        let x = round(&values(lanes * x_stride, 48, 2.0), DT_BF16);
        let r: Vec<f32> = round(&values(ref_b * ref_stride, 49, 1.5), DT_BF16)
            .iter()
            .map(|v| bf(v + 5.0))
            .collect();
        let lane_scales = [1.0f32, 0.0, 0.6];
        let amask = values(hm * wm, 50, 1.0);
        let (px, pr, pls, pam) = (
            dev.upload(&x, DT_BF16),
            dev.upload(&r, DT_BF16),
            dev.upload(&lane_scales, DT_F32),
            dev.upload(&amask, DT_F32),
        );
        let eps = 1e-5f64;
        unsafe {
            dk_adain_spatial_blend_bf16(
                px as _,
                x_stride as i64,
                pr as _,
                ref_stride as i64,
                pls as _,
                null(),
                0,
                0.8,
                pam as _,
                lanes as i32,
                ref_b as i32,
                h as i32,
                w as i32,
                s_ref as i32,
                c as i32,
                hm as i32,
                wm as i32,
                eps as f32,
                st,
            )
        };
        let stats = |v: &mut dyn Iterator<Item = f32>| {
            let all: Vec<f64> = v.map(|e| e as f64).collect();
            let mean = all.iter().sum::<f64>() / all.len() as f64;
            let var = all.iter().map(|e| (e - mean).powi(2)).sum::<f64>() / all.len() as f64;
            (mean, var)
        };
        let mut want = x.clone();
        for lane in 0..lanes {
            let alpha = lane_scales[lane] as f64 * 0.8;
            if alpha == 0.0 {
                continue;
            }
            for ch in 0..c {
                let (mx, vx) = stats(&mut (0..s_x).map(|s| x[lane * x_stride + s * c + ch]));
                let rl = lane % ref_b;
                let (mr, vr) = stats(&mut (0..s_ref).map(|s| r[rl * ref_stride + s * c + ch]));
                for s in 0..s_x {
                    let a = alpha * resize(&amask, hm, wm, h, w, s / w, s % w) as f64;
                    let xv = x[lane * x_stride + s * c + ch] as f64;
                    let styled = (xv - mx) / (vx + eps).sqrt() * (vr + eps).sqrt() + mr;
                    want[lane * x_stride + s * c + ch] = (xv + a * (styled - xv)) as f32;
                }
            }
        }
        assert_close(&dev.download(px, want.len(), DT_BF16), &want, DT_BF16, 1e-3);
    }

    fn i32s(dev: &Dev, p: u64, n: usize) -> Vec<i32> {
        bytemuck::cast_slice(&dev.download_bytes(p, n * 4)).to_vec()
    }

    /// xorshift64* as documented for the sampler: returns the new state and a draw in [0, 1).
    fn draw(state: u64) -> (u64, f64) {
        let mut s = if state == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            state
        };
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        let r = s.wrapping_mul(0x2545_f491_4f6c_dd1d);
        (s, (r >> 40) as f64 / (1u64 << 24) as f64)
    }

    /// KV-cache prefill from strided rows at an offset, the decode QK RMSNorm + RoPE with
    /// and without norm weights at a clamped cache position, and the token sampler: greedy
    /// with an index tie and top-k = 1, and seeded temperature / top-k / top-p sampling over
    /// several steps, including steps past `max_steps` that must not write `gen_ids`.
    #[test]
    fn llm_decode_helpers_match_reference() {
        let Some(dev) = Dev::open() else { return };
        let st = dev.stream();

        let (seq, width, stride, start, max_len) = (5usize, 300usize, 700usize, 3usize, 10usize);
        let k_src = round(&values(seq * stride, 51, 2.0), DT_BF16);
        let v_src = round(&values(seq * stride, 52, 2.0), DT_BF16);
        let cache0 = round(&values(max_len * width, 53, 9.0), DT_BF16);
        let (pk, pv) = (dev.upload(&k_src, DT_BF16), dev.upload(&v_src, DT_BF16));
        let (pkc, pvc) = (dev.upload(&cache0, DT_BF16), dev.upload(&cache0, DT_BF16));
        unsafe {
            dk_kv_cache_write_prefill_bf16(
                pk as _,
                pv as _,
                stride as i64,
                pkc as _,
                pvc as _,
                start as i32,
                seq as i32,
                width as i32,
                st,
            )
        };
        for (src, p) in [(&k_src, pkc), (&v_src, pvc)] {
            let mut want = cache0.clone();
            for s in 0..seq {
                want[(start + s) * width..][..width].copy_from_slice(&src[s * stride..][..width]);
            }
            assert_eq!(dev.download(p, want.len(), DT_BF16), want);
        }

        let (h_q, h_k, dim, max_seq) = (3usize, 2usize, 160usize, 8usize);
        let half = dim / 2;
        let q = round(&values(h_q * dim, 54, 2.0), DT_BF16);
        let k = round(&values(h_k * dim, 55, 2.0), DT_BF16);
        let qw = round(&values(dim, 56, 0.5), DT_BF16);
        let cos: Vec<f32> = (0..max_seq * half)
            .map(|i| (i as f32 * 0.37).cos())
            .collect();
        let sin: Vec<f32> = (0..max_seq * half)
            .map(|i| (i as f32 * 0.37).sin())
            .collect();
        let (pq, pkk, pqw) = (
            dev.upload(&q, DT_BF16),
            dev.upload(&k, DT_BF16),
            dev.upload(&qw, DT_BF16),
        );
        let (pcos, psin) = (dev.upload(&cos, DT_F32), dev.upload(&sin, DT_F32));
        let ppos = dev.upload_i32(&[11]);
        let eps = 1e-6f32;
        unsafe {
            dk_qk_rms_rope_decode_bf16(
                pq as _,
                pkk as _,
                pqw as _,
                null(),
                pcos as _,
                psin as _,
                ppos as _,
                h_q as i32,
                h_k as i32,
                dim as i32,
                max_seq as i32,
                eps,
                1,
                st,
            )
        };
        let pos = max_seq - 1;
        for (vals, p, norm) in [(&q, pq, true), (&k, pkk, false)] {
            let mut want = vec![0.0; vals.len()];
            for (hv, out) in vals.chunks(dim).zip(want.chunks_mut(dim)) {
                let ms = hv.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / dim as f64;
                let rstd = (1.0 / (ms + eps as f64).sqrt()) as f32;
                let normed: Vec<f32> = (0..dim)
                    .map(|d| {
                        if norm {
                            bf(bf(hv[d] * rstd) * (qw[d] + 1.0))
                        } else {
                            hv[d]
                        }
                    })
                    .collect();
                for j in 0..half {
                    let (cv, sv) = (cos[pos * half + j], sin[pos * half + j]);
                    let (a, b) = (normed[j], normed[half + j]);
                    out[j] = a * cv - b * sv;
                    out[half + j] = b * cv + a * sv;
                }
            }
            assert_close(&dev.download(p, want.len(), DT_BF16), &want, DT_BF16, 2e-2);
        }

        // Sampler. Peaks sit in distinct shards of 256 * 64 interleaved logits, far above the
        // background, so the candidates hold every peak.
        let vocab = 40_001usize;
        let peaks = [
            (9_999usize, 6.0f32),
            (123, 5.5),
            (17_000, 5.25),
            (30_303, 6.0),
        ];
        let more = [
            (5_000usize, 5.0f32),
            (22_222, 4.75),
            (35_000, 4.5),
            (40_000, 4.25),
        ];
        let mut logits = round(&values(vocab, 57, 1.0), DT_BF16);
        for &(i, v) in peaks.iter().chain(&more) {
            logits[i] = v;
        }
        let plog = dev.upload(&logits, DT_BF16);
        let scratch = dev.alloc(2048);
        let (max_steps, steps) = (20usize, 24usize);
        let cur = dev.upload_i32(&[-7]);
        let gen = dev.upload_i32(&vec![-1; steps]);
        let step = dev.upload_i32(&[0]);
        let cpos = dev.upload_i32(&[100]);
        let seed = 0x1234_5678_9abc_def0u64;
        let rng = dev.upload_bytes(&seed.to_le_bytes());
        let sample = |do_sample: i32, temperature: f32, top_k: i32, top_p: f32| unsafe {
            dk_llm_sample_token_bf16(
                plog as _,
                scratch as _,
                cur as _,
                gen as _,
                step as _,
                cpos as _,
                rng as _,
                vocab as i32,
                max_steps as i32,
                do_sample,
                temperature,
                top_k,
                top_p,
                st,
            )
        };
        // Greedy: the tie at 6.0 goes to the smaller index; top_k = 1 is greedy as well.
        sample(0, 1.0, 0, 1.0);
        sample(1, 0.7, 1, 0.9);
        assert_eq!(i32s(&dev, gen, 2), [9_999, 9_999]);

        let (temp, top_k, top_p) = (0.7f32, 6usize, 0.9f64);
        let mut sorted: Vec<(usize, f32)> = peaks.iter().chain(&more).copied().collect();
        sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let top = &sorted[..top_k];
        let probs: Vec<f64> = top
            .iter()
            .map(|&(_, v)| ((v - top[0].1) as f64 / temp as f64).exp())
            .collect();
        let total: f64 = probs.iter().sum();
        let mut cum = 0.0;
        let keep = probs
            .iter()
            .position(|p| {
                cum += p / total;
                cum >= top_p
            })
            .map_or(top_k, |k| k + 1);
        assert!(keep > 1 && keep < top_k && (cum - top_p).abs() > 1e-4);
        let kept: f64 = probs[..keep].iter().sum();

        let mut state = seed;
        let mut want = vec![9_999, 9_999];
        for _ in 2..steps {
            let (next, u01) = draw(state);
            state = next;
            let u = u01 * kept;
            let mut acc = 0.0;
            let mut pick = top[keep - 1].0;
            for (k, p) in probs[..keep].iter().enumerate() {
                acc += p;
                assert!(
                    (u - acc).abs() > 1e-4,
                    "draw too close to a bucket edge for a stable test"
                );
                if u <= acc {
                    pick = top[k].0;
                    break;
                }
            }
            want.push(pick as i32);
            sample(1, temp, top_k as i32, top_p as f32);
        }
        assert!(
            want[2..].iter().any(|&t| t != want[2]),
            "the draws should pick several tokens"
        );
        let mut want_gen = want[..max_steps].to_vec();
        want_gen.resize(steps, -1);
        assert_eq!(i32s(&dev, gen, steps), want_gen);
        assert_eq!(i32s(&dev, cur, 1), [want[steps - 1]]);
        assert_eq!(i32s(&dev, step, 1), [steps as i32]);
        assert_eq!(i32s(&dev, cpos, 1), [100 + steps as i32]);
        assert_eq!(dev.download_bytes(rng, 8), state.to_le_bytes());
    }
}
