//! Fused GPU Kernel Bindings (`dinkster-kernels`).

use anyhow::{bail, Result};
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputAct {
    None = 0,
    SwiGlu = 1,
    RmsNorm = 2,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpilogueMode {
    None = 0,
    SegmentedGate = 1,
    ChannelScale = 2,
    AddResidual = 3,
}

#[allow(improper_ctypes)]
extern "C" {
    pub fn dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
    pub fn dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
    pub fn dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_transpose_to_f32(
        src: *const c_void,
        dst: *mut f32,
        rows: i64,
        cols: i64,
        dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_transpose_to_bf16(
        src: *const c_void,
        dst: *mut c_void,
        rows: i64,
        cols: i64,
        dtype_code: i32,
        stream: *mut c_void,
    );

    pub fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
    pub fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
    pub fn dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);

    pub fn dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
    pub fn dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
    pub fn dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);

    pub fn dk_gated_residual_segmented_bf16(
        x: *mut c_void,
        branch: *const c_void,
        gate_table: *const f32,
        seg_ids: *const i32,
        rows: i64,
        dim: i64,
        stream: *mut c_void,
    );
    pub fn dk_scaled_residual_f16(
        x: *mut c_void,
        branch: *const c_void,
        scale: *const f32,
        rows: i64,
        dim: i64,
        stream: *mut c_void,
    );

    pub fn dk_rms_norm_bf16(
        x: *const c_void,
        w_bf16: *const c_void,
        out: *mut c_void,
        rows: i64,
        dim: i64,
        eps: f32,
        add_one: i32,
        stream: *mut c_void,
    );
    pub fn dk_rms_norm_f16(
        x: *const c_void,
        w_f16: *const c_void,
        out: *mut c_void,
        rows: i64,
        dim: i64,
        eps: f32,
        add_one: i32,
        stream: *mut c_void,
    );
    pub fn dk_layer_norm_f16(
        x: *const c_void,
        w_f16: *const c_void,
        b_f16: *const c_void,
        out: *mut c_void,
        rows: i64,
        dim: i64,
        eps: f32,
        stream: *mut c_void,
    );
    pub fn dk_layer_norm_f32(
        x: *const f32,
        w: *const f32,
        b: *const f32,
        out: *mut f32,
        rows: i64,
        dim: i64,
        eps: f32,
        stream: *mut c_void,
    );

    pub fn dk_rms_adaln_segmented_bf16(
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
    );

    pub fn dk_qk_rms_rope_split_half_bf16(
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
    );
    pub fn dk_qk_rms_rope_split_half_f16(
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
    );

    pub fn dk_flash_attn_bf16(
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
    ) -> i32;

    pub fn dk_flash_attn_f16(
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
    ) -> i32;

    pub fn dk_sdpa_f32(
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
    );

    pub fn dk_hadamard_quant_int8_bf16(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        q_out: *mut i8,
        row_scales: *mut f32,
        m: i64,
        k: i64,
        group_size: i32,
        act_mode: i32,
        rms_eps: f32,
        stream: *mut c_void,
    );
    pub fn dk_hadamard_quant_int8_f16(
        x_f16: *const c_void,
        rms_w_f16: *const c_void,
        q_out: *mut i8,
        row_scales: *mut f32,
        m: i64,
        k: i64,
        group_size: i32,
        act_mode: i32,
        rms_eps: f32,
        stream: *mut c_void,
    );

    pub fn dk_int8_dequant_epilogue_bf16(
        c_i32: *const i32,
        row_scales: *const f32,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        bias_f32: *const f32,
        residual: *const c_void,
        gate_or_scale: *const f32,
        seg_ids: *const i32,
        out: *mut c_void,
        m: i64,
        n: i64,
        epilogue_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_int8_dequant_epilogue_f16(
        c_i32: *const i32,
        row_scales: *const f32,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        bias_f32: *const f32,
        residual: *const c_void,
        gate_or_scale: *const f32,
        seg_ids: *const i32,
        out: *mut c_void,
        m: i64,
        n: i64,
        epilogue_mode: i32,
        stream: *mut c_void,
    );

    pub fn dk_int8_embedding_gather_bf16(
        weight: *const i8,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        token_ids: *const i64,
        out_bf16: *mut c_void,
        num_tokens: i64,
        dim: i64,
        stream: *mut c_void,
    );

    pub fn dk_dequant_convrot_i8_to_f32(
        q_weight: *const i8,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        out_f32: *mut f32,
        n: i64,
        k: i64,
        group_size: i32,
        stream: *mut c_void,
    );
    pub fn dk_rotate_quant_f32_to_i8(
        w_f32: *const f32,
        q_out: *mut i8,
        w_scales: *mut f32,
        n: i64,
        k: i64,
        group_size: i32,
        sr_seed: u64,
        stream: *mut c_void,
    );

    pub fn dk_conv1d_f32(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        b: i32,
        cin: i32,
        lin: i32,
        cout: i32,
        lout: i32,
        k: i32,
        stride: i32,
        pad_left: i32,
        dilation: i32,
        groups: i32,
        pad_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_conv_transpose1d_f32(
        x: *const f32,
        weight: *const f32,
        bias: *const f32,
        out: *mut f32,
        b: i32,
        cin: i32,
        lin: i32,
        cout: i32,
        lout: i32,
        k: i32,
        stride: i32,
        pad: i32,
        groups: i32,
        scale_mul: f32,
        stream: *mut c_void,
    );
    pub fn dk_snake_f32(
        x: *const f32,
        alpha: *const f32,
        beta: *const f32,
        out: *mut f32,
        b: i32,
        c: i32,
        l: i32,
        is_log: i32,
        stream: *mut c_void,
    );
    pub fn dk_upsample1d_kaiser2x12_f32(
        x: *const f32,
        filter12: *const f32,
        out: *mut f32,
        b: i32,
        c: i32,
        lin: i32,
        stream: *mut c_void,
    );
    pub fn dk_clamp_scale_f32(
        x: *mut f32,
        scale: f32,
        lo: f32,
        hi: f32,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_conv3d_f16(
        x: *const c_void,
        weight: *const c_void,
        bias: *const c_void,
        out: *mut c_void,
        b: i32,
        cin: i32,
        tin: i32,
        hin: i32,
        win: i32,
        cout: i32,
        tout: i32,
        hout: i32,
        wout: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        st: i32,
        sh: i32,
        sw: i32,
        front_pad_t: i32,
        pad_h_top: i32,
        pad_w_left: i32,
        reflect_spatial: i32,
        stream: *mut c_void,
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_bf16_checked(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    let rc = dk_flash_attn_bf16(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        out,
        b as i32,
        sq as i32,
        skv as i32,
        hq as i32,
        hkv as i32,
        head_dim as i32,
        i32::from(is_causal),
        stream,
    );
    if rc != 0 {
        bail!("dk_flash_attn_bf16 unsupported head_dim={head_dim}");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_f16_checked(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    let rc = dk_flash_attn_f16(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        out,
        b as i32,
        sq as i32,
        skv as i32,
        hq as i32,
        hkv as i32,
        head_dim as i32,
        i32::from(is_causal),
        stream,
    );
    if rc != 0 {
        bail!("dk_flash_attn_f16 unsupported head_dim={head_dim}");
    }
    Ok(())
}
