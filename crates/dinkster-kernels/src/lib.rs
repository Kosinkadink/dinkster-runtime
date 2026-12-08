//! Fused GPU Kernel Bindings (`dinkster-kernels`).

use anyhow::{bail, Result};
use std::ffi::c_void;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputAct {
    None = 0,
    SwiGlu = 1,
    RmsNorm = 2,
    GeluTanh = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EpilogueMode {
    None = 0,
    SegmentedGate = 1,
    ChannelScale = 2,
    AddResidual = 3,
    UniformGateBf16 = 4,
}

#[cfg(not(dk_no_cuda))]
#[allow(improper_ctypes)]
extern "C" {
    pub fn cutlass_int8_selected_config(m: i64, n: i64, k: i64) -> i32;
    pub fn dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize);
    pub fn launch_cutlass_int8_dequant(
        a: *const c_void,
        b: *const c_void,
        xs: *const c_void,
        ws: *const c_void,
        bias: *const c_void,
        d: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        out_dtype_code: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn launch_cutlass_int8_dequant_residual(
        a: *const c_void,
        b: *const c_void,
        xs: *const c_void,
        ws: *const c_void,
        bias: *const c_void,
        rscale: *const c_void,
        resid: *const c_void,
        d: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        out_dtype_code: i32,
        stream: *mut c_void,
    ) -> bool;

    pub fn launch_quantize_int8_rowwise_convrot64_kernel(
        input: *const c_void,
        output: *mut c_void,
        scales: *mut c_void,
        num_rows: i64,
        num_cols: i64,
        group_size: i32,
        input_dtype_code: i32,
        stochastic: bool,
        act_code: i32,
        seed: u64,
        act_weight: *const c_void,
        act_eps: f32,
        stream: *mut c_void,
    );

    pub fn launch_quant_qk_per_thread_int8(
        q: *const c_void,
        q_int8: *mut c_void,
        q_scale: *mut c_void,
        k: *const c_void,
        k_int8: *mut c_void,
        k_scale: *mut c_void,
        b: i32,
        h_q: i32,
        lq: i32,
        h_kv: i32,
        lk: i32,
        c: i32,
        blkq: i32,
        warpq: i32,
        blkk: i32,
        warpk: i32,
        q_stride_b: i64,
        q_stride_h: i64,
        q_stride_n: i64,
        k_stride_b: i64,
        k_stride_h: i64,
        k_stride_n: i64,
        input_dtype_code: i32,
        anchor_indices: *mut c_void,
        stream: *mut c_void,
    );
    pub fn launch_quant_v_int8_kernel(
        v: *const c_void,
        out: *mut c_void,
        scale: *mut c_void,
        b: i32,
        h: i32,
        n: i32,
        d: i32,
        padded_n: i32,
        sb: i64,
        sh: i64,
        sn: i64,
        input_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn launch_sage_attn_kernel(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        q_scale: *const c_void,
        k_scale: *const c_void,
        v_scale: *const c_void,
        mask: *const c_void,
        mask_stride_b: i64,
        mask_stride_h: i64,
        mask_stride_q: i64,
        mask_stride_k: i64,
        mask_dtype_code: i32,
        cta_k: i32,
        b: i32,
        lq: i32,
        lk: i32,
        h_q: i32,
        h_kv: i32,
        d: i32,
        q_st_bz: i64,
        q_st_n: i32,
        q_st_h: i64,
        k_st_bz: i64,
        k_st_n: i32,
        k_st_h: i64,
        v_st_bz: i64,
        v_st_h: i64,
        v_st_d: i32,
        o_st_bz: i64,
        o_st_n: i32,
        o_st_h: i64,
        sm_scale: f32,
        output_dtype_code: i32,
        stream: *mut c_void,
        mask_tile_bias: *const f32,
    );

    pub fn sol_attn_plan(
        batch: i32,
        seq_len: i32,
        key_len: i32,
        num_heads: i32,
        n_tok: i32,
        out: *mut i64,
        cap: i32,
    ) -> i32;
    pub fn sol_producer_begin(
        workspace: *mut c_void,
        batch: i32,
        seq_len: i32,
        num_heads: i32,
        n_tok: i32,
        stream: *mut c_void,
    );
    pub fn sol_producer_chunk(
        workspace: *mut c_void,
        qkv: *const c_void,
        fab: *const c_void,
        qw: *const c_void,
        kw: *const c_void,
        kmean: *const c_void,
        vscale: *const c_void,
        blen: *const c_void,
        rope_eps: f32,
        rot_dim: i32,
        split_half: bool,
        t0: i32,
        m: i32,
        batch: i32,
        seq_len: i32,
        num_heads: i32,
        n_tok: i32,
        stream: *mut c_void,
        staging: *mut c_void,
    );
    pub fn launch_sol_attn_core(
        workspace: *mut c_void,
        out: *mut c_void,
        vscale: *const c_void,
        kmean_next: *mut c_void,
        vamax_out: *mut c_void,
        blen: *const c_void,
        tail: i32,
        batch: i32,
        seq_len: i32,
        num_heads: i32,
        tau: f32,
        scale: f32,
        sink_start: i32,
        sink_end: i32,
        sink_q_start: i32,
        sink_q_end: i32,
        n_tok: i32,
        stream: *mut c_void,
        order: *const c_void,
        topk_count: i32,
    );
    pub fn launch_sol_attn(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        out: *mut c_void,
        workspace: *mut c_void,
        batch: i32,
        seq_len: i32,
        key_len: i32,
        num_heads: i32,
        head_dim: i32,
        elem: i32,
        tau: f32,
        scale: f32,
        key_bias: *const c_void,
        blen: *const c_void,
        tail: i32,
        sink_start: i32,
        sink_end: i32,
        sink_q_start: i32,
        sink_q_end: i32,
        q_offset: i32,
        qs_b: i64,
        qs_t: i64,
        qs_h: i64,
        ks_b: i64,
        ks_t: i64,
        ks_h: i64,
        vs_b: i64,
        vs_t: i64,
        vs_h: i64,
        n_tok: i32,
        stream: *mut c_void,
        order: *const c_void,
        topk_count: i32,
    );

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
    pub fn dk_transpose_from_bf16(
        src_bf16: *const c_void,
        dst: *mut c_void,
        rows: i64,
        cols: i64,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_strided_rms_split_rope_bf16(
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
    );
    pub fn dk_uniform_gated_residual_bf16(
        x: *mut c_void,
        branch: *const c_void,
        gate_bf16: *const c_void,
        rows: i64,
        dim: i64,
        stream: *mut c_void,
    );
    pub fn dk_ltx_audio_patchify_to_bf16(
        src: *const c_void,
        dst_bf16: *mut c_void,
        aud_t: i64,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_ltx_audio_unpatchify_from_bf16(
        src_bf16: *const c_void,
        dst: *mut c_void,
        aud_t: i64,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_h3_patchify_video_to_f32(
        src: *const c_void,
        dst_f32: *mut f32,
        vid_t: i32,
        orig_h: i32,
        orig_w: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_h3_unpatchify_neg_video_from_f32(
        src_f32: *const f32,
        dst: *mut c_void,
        vid_t: i32,
        orig_h: i32,
        orig_w: i32,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_h3_pack_audio_to_f32(
        src: *const c_void,
        dst_f32: *mut f32,
        aud_t: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_h3_unpack_neg_audio_from_f32(
        src_f32: *const f32,
        dst: *mut c_void,
        aud_t: i32,
        out_dtype_code: i32,
        stream: *mut c_void,
    );

    pub fn dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
    pub fn dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
    pub fn dk_scale_shift_segmented_bf16(
        x: *const c_void,
        shift_table: *const f32,
        scale_table: *const f32,
        seg_ids: *const i32,
        out: *mut c_void,
        rows: i64,
        dim: i64,
        stream: *mut c_void,
    );
    pub fn dk_apply_head_sigmoid_gate_bf16(
        out: *mut c_void,
        gate_logits: *const c_void,
        rows: i64,
        heads: i32,
        head_dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_rope_per_head_bf16(
        x: *mut c_void,
        cos_table: *const f32,
        sin_table: *const f32,
        rows: i64,
        heads: i32,
        head_dim: i32,
        split_pe: i32,
        stream: *mut c_void,
    );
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
    pub fn dk_layer_norm_bf16(
        x: *const c_void,
        w_bf16: *const c_void,
        b_bf16: *const c_void,
        out: *mut c_void,
        rows: i64,
        dim: i64,
        eps: f32,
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
    pub fn dk_has_cute_fa2() -> bool;
    pub fn dk_fa2_fwd(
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
    ) -> bool;
    pub fn dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize;
    pub fn dk_fa2_splitkv_decode(
        q: *const c_void,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        kv_stride_b: i64,
        kv_stride_s: i64,
        kv_stride_h: i64,
        k_new: *const c_void,
        v_new: *const c_void,
        knew_stride_b: i64,
        knew_stride_s: i64,
        knew_stride_h: i64,
        cache_pos_dev: *const i32,
        out: *mut c_void,
        splitkv_scratch: *mut c_void,
        b: i32,
        max_kv_len: i32,
        hq: i32,
        hkv: i32,
        head_dim: i32,
        num_splits_override: i32,
        is_bf16: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_int8_gemv_convrot_fused(
        input: *const c_void,
        input_dtype_code: i32,
        act_code: i32,
        act_weight: *const c_void,
        act_eps: f32,
        weight: *const c_void,
        weight_scales: *const c_void,
        bias: *const c_void,
        has_bias: bool,
        output: *mut c_void,
        output_dtype_code: i32,
        n: i64,
        k: i64,
        weight_scale_size: i64,
        residual: *const c_void,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_bf16_gemv_fused(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        rms_eps: f32,
        weight_bf16: *const c_void,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_llm_embed_gather_bf16(
        weight: *const c_void,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        is_int8: i32,
        convrot_group_size: i32,
        token_ids_dev: *const i32,
        out_bf16: *mut c_void,
        num_tokens: i32,
        vocab_size: i32,
        dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_qk_rms_rope_decode_bf16(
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
    );
    pub fn dk_kv_cache_write_prefill_bf16(
        k_src: *const c_void,
        v_src: *const c_void,
        src_row_stride: i64,
        k_cache: *mut c_void,
        v_cache: *mut c_void,
        start_pos: i32,
        seq_len: i32,
        kv_width: i32,
        stream: *mut c_void,
    );
    pub fn dk_gqa_decode_fallback_bf16(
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
    );
    pub fn dk_llm_sample_token_bf16(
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

    pub fn dk_rms_rope_2x2_strided_bf16(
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
    );
    pub fn dk_layernorm_adaln_bf16(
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
    );
    pub fn dk_gated_residual_adaln_bf16(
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
    );
    pub fn dk_flux_mlp_act_strided_bf16(
        src_bf16: *const c_void,
        src_row_stride: i64,
        dst_bf16: *mut c_void,
        dst_row_stride: i64,
        rows: i64,
        mlp_hidden_dim: i32,
        act_type: i32,
        stream: *mut c_void,
    );
    pub fn dk_copy_2d_strided_bf16(
        src_bf16: *const c_void,
        src_b_stride: i64,
        src_s_stride: i64,
        dst_bf16: *mut c_void,
        dst_b_stride: i64,
        dst_s_stride: i64,
        b_count: i32,
        s_count: i32,
        cols: i32,
        stream: *mut c_void,
    );
    pub fn dk_nchw_to_nhwc_bf16(
        src: *const c_void,
        dst_bf16: *mut c_void,
        n: i32,
        c: i32,
        hw: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_nhwc_bf16_to_nchw(
        src_bf16: *const c_void,
        dst: *mut c_void,
        n: i32,
        c: i32,
        hw: i32,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_groupnorm_silu_nhwc_bf16(
        x_bf16: *const c_void,
        w_f32: *const f32,
        b_f32: *const f32,
        out_bf16: *mut c_void,
        n: i32,
        hw: i32,
        c: i32,
        num_groups: i32,
        eps: f32,
        apply_silu: i32,
        stream: *mut c_void,
    );
    pub fn dk_im2col_2d_slice_nhwc_bf16(
        x_bf16: *const c_void,
        col_bf16: *mut c_void,
        row_offset: i64,
        row_count: i64,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        h_out: i32,
        w_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_top: i32,
        pad_left: i32,
        stream: *mut c_void,
    );
    pub fn dk_im2col_2d_nhwc_bf16(
        x_bf16: *const c_void,
        col_bf16: *mut c_void,
        n: i32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        h_out: i32,
        w_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_top: i32,
        pad_left: i32,
        stream: *mut c_void,
    );
    pub fn dk_bias_add_residual_bf16(
        y_bf16: *mut c_void,
        bias_f32: *const f32,
        resid_bf16: *const c_void,
        rows: i64,
        cols: i32,
        resid_scale: f32,
        stream: *mut c_void,
    );
    pub fn dk_add_emb_nhwc_bf16(
        h_bf16: *mut c_void,
        emb_bf16: *const c_void,
        n: i32,
        n_emb: i32,
        hw: i32,
        c: i32,
        is_scale_shift: i32,
        stream: *mut c_void,
    );
    pub fn dk_upsample2x_nearest_nhwc_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        n: i32,
        h_in: i32,
        w_in: i32,
        c: i32,
        stream: *mut c_void,
    );
    pub fn dk_avgpool2x_nhwc_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        n: i32,
        h_in: i32,
        w_in: i32,
        c: i32,
        stream: *mut c_void,
    );
    pub fn dk_concat_last_dim_bf16(
        a_bf16: *const c_void,
        c_a: i32,
        b_bf16: *const c_void,
        c_b: i32,
        out_bf16: *mut c_void,
        rows: i64,
        stream: *mut c_void,
    );
    pub fn dk_geglu_bf16(
        proj_bf16: *const c_void,
        out_bf16: *mut c_void,
        rows: i64,
        dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_gelu_exact_bf16(
        x_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_scale_bf16(
        x_bf16: *mut c_void,
        scale: f32,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_ad_bfsc_to_bsfc_pe_bf16(
        src_bf16: *const c_void,
        pe_f32: *const f32,
        dst_bf16: *mut c_void,
        b_cond: i32,
        f: i32,
        s: i32,
        c: i32,
        pe_len: i32,
        stream: *mut c_void,
    );
    pub fn dk_ad_bsfc_to_bfsc_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        b_cond: i32,
        f: i32,
        s: i32,
        c: i32,
        stream: *mut c_void,
    );
    pub fn dk_ad_gather_window_bf16(
        src_bfsc_bf16: *const c_void,
        sub_idxs_dev: *const i32,
        dst_sub_bf16: *mut c_void,
        b_cond: i32,
        full_f: i32,
        sub_f: i32,
        s_c: i64,
        stream: *mut c_void,
    );
    pub fn dk_ad_scatter_add_window_f32(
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
    );
    pub fn dk_ad_finalize_window_bf16(
        acc_val_f32: *const f32,
        acc_w_f32: *const f32,
        dst_bfsc_bf16: *mut c_void,
        b_cond: i32,
        full_f: i32,
        s_c: i64,
        stream: *mut c_void,
    );
    pub fn dk_softmax_rows_bf16(
        x_bf16: *mut c_void,
        rows: i32,
        cols: i32,
        stream: *mut c_void,
    );
    pub fn dk_patchify_3d_to_bf16(
        src: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        c_in: i32,
        f_in: i32,
        h_in: i32,
        w_in: i32,
        pt: i32,
        ph: i32,
        pw: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_unpatchify_3d_from_bf16(
        src_bf16: *const c_void,
        src_b_stride: i64,
        dst: *mut c_void,
        b_count: i32,
        c_out: i32,
        f_out: i32,
        h_out: i32,
        w_out: i32,
        pt: i32,
        ph: i32,
        pw: i32,
        c_innermost: i32,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_scale_bypass_lora_lanes_bf16(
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
    );
    pub fn dk_window_gather_nd(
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
    );
    pub fn dk_window_scatter_add_nd_f32(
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
    );
    pub fn dk_window_finalize_nd(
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
    );
    pub fn dk_mgpu_allreduce_1cta_bf16(
        local_src: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        ring_bases_host: *const *mut c_void,
        local_seq_dev: *mut u64,
        ready_flags_dev: *mut u64,
        ack_flags_dev: *mut u64,
        rank: i32,
        world_size: i32,
        slot_stride_elems: i32,
        count: i32,
        stream: *mut c_void,
    );
    pub fn dk_mgpu_system_barrier(
        local_seq_dev: *mut u64,
        ready_flags_dev: *mut u64,
        rank: i32,
        world_size: i32,
        stream: *mut c_void,
    );
    pub fn dk_mgpu_reduce_peers_bf16(
        peer_srcs_host: *const *mut c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        world_size: i32,
        count: i64,
        stream: *mut c_void,
    );
    pub fn dk_mgpu_bcast_sampled_token(
        cur_tok_dev: *mut i32,
        gen_ids_dev: *mut i32,
        step_idx_dev: *mut i32,
        cache_pos_dev: *mut i32,
        tok_ring_dev: *mut i32,
        local_tok_seq_dev: *mut u64,
        tok_ready_flag_dev: *mut u64,
        rank: i32,
        max_steps: i32,
        stream: *mut c_void,
    );
    pub fn dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        src_bf16: *const c_void,
        src_b_stride: i64,
        src_s_stride: i64,
        peer_recv_bufs_host: *const *mut c_void,
        rank: i32,
        world_size: i32,
        b_count: i32,
        s_local: i32,
        h_local: i32,
        head_dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_ulysses_scatter_heads_to_seq_p2p_bf16(
        local_attn_bf16: *const c_void,
        peer_out_bufs_host: *const *mut c_void,
        dst_b_stride: i64,
        dst_s_stride: i64,
        rank: i32,
        world_size: i32,
        b_count: i32,
        s_local: i32,
        h_local: i32,
        head_dim: i32,
        stream: *mut c_void,
    );

    pub fn dk_llm_embed_gather_fp8_bf16(
        w_fp8: *const u8,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        token_ids_dev: *const i32,
        out_bf16: *mut c_void,
        num_tokens: i32,
        vocab_size: i32,
        dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_fp8_dequant_tile(
        w_fp8: *const u8,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        out_tile: *mut c_void,
        dtype_code: i32,
        row_offset: i64,
        row_count: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_nvfp4_quant_act(
        x: *const c_void,
        dtype_code: i32,
        act_mode: i32,
        rms_w: *const c_void,
        rms_eps: f32,
        pre_quant_scale: *const c_void,
        smooth_scale: *const c_void,
        x_act_out: *mut c_void,
        q_fp4_out: *mut u8,
        sfa_ue4m3_out: *mut u8,
        act_scale2_out: *mut f32,
        m_real: i64,
        m_pad: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_nvfp4_gemm(
        a_fp4: *const u8,
        b_fp4: *const u8,
        sfa_ue4m3: *const u8,
        sfb_ue4m3: *const u8,
        act_scale2: *const f32,
        w_scale2: *const f32,
        bias_f32: *const f32,
        residual: *const c_void,
        gate_or_scale: *const f32,
        seg_ids: *const i32,
        out: *mut c_void,
        dtype_code: i32,
        m_real: i64,
        m_pad: i64,
        n: i64,
        k: i64,
        epilogue_mode: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_nvfp4_dequant_tile(
        w_fp4: *const u8,
        sfb_ue4m3: *const u8,
        w_scale2: *const f32,
        out_tile: *mut c_void,
        dtype_code: i32,
        row_offset: i64,
        row_count: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_apply_prequant_or_smooth(
        x_in: *const c_void,
        pre_quant_scale: *const c_void,
        smooth_scale: *const c_void,
        x_out: *mut c_void,
        dtype_code: i32,
        rows: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_nvfp4_gemv_fused_bf16(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        rms_eps: f32,
        pre_quant_scale_bf16: *const c_void,
        smooth_scale_bf16: *const c_void,
        x_act_out_bf16: *mut c_void,
        w_fp4: *const u8,
        sfb_ue4m3: *const u8,
        w_scale2: *const f32,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_fp8_quant_act(
        x: *const c_void,
        dtype_code: i32,
        act_mode: i32,
        rms_w: *const c_void,
        rms_eps: f32,
        d_static_input_scale: *const f32,
        act_cache_scratch: *mut c_void,
        q_fp8_out: *mut u8,
        d_scale_out: *mut f32,
        m: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_fp8_gemv_fused_bf16(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        rms_eps: f32,
        w_fp8: *const u8,
        w_scales: *const f32,
        w_scale_is_scalar: i32,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_w4a8_gemv_i8act_bf16(
        q_act_i8: *const i8,
        d_row_scale: *const f32,
        w_q4: *const u8,
        s_rel_e4m3: *const u8,
        s_channel: *const f32,
        codebook16: *const f32,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        group_size: i32,
        stream: *mut c_void,
    );
    pub fn dk_w4a8_unpack_i8_tile(
        w_q4: *const u8,
        s_rel_e4m3: *const u8,
        codebook16: *const f32,
        out_i8_tile: *mut i8,
        row_offset: i64,
        row_count: i64,
        k: i64,
        group_size: i32,
        stream: *mut c_void,
    );
    pub fn dk_w4a8_mma_gemm(
        a_i8: *const i8,
        row_scales: *const f32,
        b_q4: *const u8,
        s_rel_e4m3: *const u8,
        s_channel: *const f32,
        codebook16: *const f32,
        bias_f32: *const f32,
        residual: *const c_void,
        gate_or_scale: *const f32,
        seg_ids: *const i32,
        out: *mut c_void,
        dtype_code: i32,
        m: i64,
        n: i64,
        k: i64,
        group_size: i32,
        epilogue_mode: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_svd_residual_m1_bf16(
        x_act_bf16: *const c_void,
        down_bf16: *const c_void,
        up_bf16: *const c_void,
        mid_f32_scratch: *mut f32,
        y_inout_bf16: *mut c_void,
        n: i32,
        k: i32,
        r: i32,
        stream: *mut c_void,
    );
    pub fn dk_fp8_pvskip_attn_bf16(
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
        k_fp8_scratch: *mut c_void,
        k_fp8_scratch_bytes: usize,
        b: i32,
        sq: i32,
        skv: i32,
        hq: i32,
        hkv: i32,
        head_dim: i32,
        is_causal: i32,
        pv_skip_eps: f32,
        skipped_tiles_out: *mut u64,
        total_tiles_out: *mut u64,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_nvfp4_w4a16_mma_gemm(
        a: *const c_void,
        b_fp4: *const u8,
        sfb: *const u8,
        w_scale2: *const f32,
        bias_f32: *const f32,
        out: *mut c_void,
        dtype_code: i32,
        m: i64,
        n: i64,
        k: i64,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_quantize_f32_to_nvfp4_hi_first(
        w_f32: *const f32,
        per_tensor_scale: f32,
        q_hi_first_out: *mut u8,
        scale_unsw_out: *mut u8,
        n: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_quantize_f32_to_w4a8_convrot256(
        w_f32: *const f32,
        codebook16: *const f32,
        q_w4_out: *mut u8,
        s_rel_e4m3_out: *mut u8,
        s_channel_out: *mut f32,
        w_rot_scratch: *mut f32,
        n: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_pdd_head_combine_f32(
        raw_pdd: *const f32,
        out_f32: *mut f32,
        rows: i64,
        pdd_steps: i32,
        patch_dim: i32,
        host_weights8: *const f32,
        stream: *mut c_void,
    );
    pub fn dk_patchify_3d_ex_to_bf16(
        src: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        c_in: i32,
        f_in: i32,
        h_in: i32,
        w_in: i32,
        pt: i32,
        ph: i32,
        pw: i32,
        c_innermost: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void);
    pub fn dk_scaled_add_bf16(
        dst: *mut c_void,
        src: *const c_void,
        scale: f32,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_rms_modulate_bf16(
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
    );
    pub fn dk_rms_tanh_gated_residual_bf16(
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
    );
    pub fn dk_wan_rms_norm_nthwc_bf16(
        x_bf16: *const c_void,
        gamma_f32: *const f32,
        out_bf16: *mut c_void,
        rows: i64,
        c: i32,
        apply_silu: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_causal_im2col_3d_slice_bf16(
        x_bf16: *const c_void,
        t_x: i32,
        cache_bf16: *const c_void,
        t_cache: i32,
        col_bf16: *mut c_void,
        row_offset: i64,
        row_count: i64,
        t_pad_zeros: i32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        t_out: i32,
        h_out: i32,
        w_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        st: i32,
        sh: i32,
        sw: i32,
        pad_h_top: i32,
        pad_w_left: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_time_upsample2x_interleave_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        t_in: i32,
        hw: i32,
        c: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_avg_down_3d_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        c_out: i32,
        factor_t: i32,
        factor_s: i32,
        add_to_dst: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_dup_up_3d_bf16(
        src_bf16: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        t_in: i32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        c_out: i32,
        factor_t: i32,
        factor_s: i32,
        first_chunk: i32,
        add_to_dst: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_ncthw_to_nthwc_patchify_bf16(
        src: *const c_void,
        dst_bf16: *mut c_void,
        b_count: i32,
        c_in: i32,
        t_len: i32,
        h_in: i32,
        w_in: i32,
        patch_size: i32,
        in_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_wan_nthwc_unpatchify_to_ncthw(
        src_bf16: *const c_void,
        dst: *mut c_void,
        b_count: i32,
        c_out: i32,
        t_len: i32,
        h_p: i32,
        w_p: i32,
        patch_size: i32,
        out_dtype_code: i32,
        stream: *mut c_void,
    );
    pub fn dk_quick_gelu_bf16(
        x_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_geglu_split_bf16(
        wi0_wi1_bf16: *const c_void,
        out_bf16: *mut c_void,
        rows: i64,
        ff_dim: i32,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_masked_biased_sdpa_bf16(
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
    );
    pub fn dk_t5_rel_pos_bias_f32(
        rel_table_f32: *const f32,
        out_bias_f32: *mut f32,
        s_len: i32,
        heads: i32,
        num_buckets: i32,
        max_distance: i32,
        stream: *mut c_void,
    );
    pub fn dk_zero_masked_tail_bf16(
        x_bf16: *mut c_void,
        valid_lens_dev: *const i32,
        b_count: i32,
        s_len: i32,
        dim: i32,
        stream: *mut c_void,
    );
    pub fn dk_implicit_gemm_conv3d_causal_bf16(
        x_bf16: *const c_void,
        b_count: i32,
        t_x: i32,
        cache_bf16: *const c_void,
        t_cache: i32,
        t_pad_zeros: i32,
        w_bf16: *const c_void,
        bias_f32: *const f32,
        resid_bf16: *const c_void,
        resid_scale: f32,
        out_bf16: *mut c_void,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        c_out: i32,
        t_out: i32,
        h_out: i32,
        w_out: i32,
        kt: i32,
        kh: i32,
        kw: i32,
        st: i32,
        sh: i32,
        sw: i32,
        pad_h_top: i32,
        pad_w_left: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_implicit_gemm_conv2d_nhwc_bf16(
        x_bf16: *const c_void,
        w_bf16: *const c_void,
        bias_f32: *const f32,
        resid_bf16: *const c_void,
        resid_scale: f32,
        out_bf16: *mut c_void,
        n: i32,
        h_in: i32,
        w_in: i32,
        c_in: i32,
        c_out: i32,
        h_out: i32,
        w_out: i32,
        kh: i32,
        kw: i32,
        stride_h: i32,
        stride_w: i32,
        pad_top: i32,
        pad_left: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_fused_qk_rms_rope_2x2_inplace_bf16(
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
    );
    pub fn dk_rms_tanh_resid_rms_modulate_bf16(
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
    );
    pub fn dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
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
    );
    pub fn dk_ad_ln_bfsc_to_bsfc_pe_bf16(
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
    );
    pub fn dk_ad_bsfc_to_bfsc_add_bf16(
        src_bsfc_bf16: *const c_void,
        dst_bfsc_bf16: *mut c_void,
        b_cond: i32,
        f: i32,
        s: i32,
        c: i32,
        stream: *mut c_void,
    );
    pub fn dk_mxfp8_dequant_tile(
        w_e4m3: *const u8,
        scale_e8m0: *const u8,
        out_tile: *mut c_void,
        dtype_code: i32,
        row_offset: i64,
        row_count: i64,
        k: i64,
        stream: *mut c_void,
    );
    pub fn dk_mxfp8_quantize_act_swizzled(
        x_in: *const c_void,
        dtype_code: i32,
        act_mode: i32,
        q_fp8_out: *mut u8,
        scale_swiz_out: *mut u8,
        m_rows: i64,
        k_cols: i64,
        stream: *mut c_void,
    );
    pub fn dk_mxfp8_gemv_fused_bf16(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        rms_eps: f32,
        w_e4m3: *const u8,
        scale_e8m0: *const u8,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_gguf_dequant_tile(
        raw_blocks: *const u8,
        ggml_type: u32,
        out_tile: *mut c_void,
        dtype_code: i32,
        row_offset: i64,
        row_count: i64,
        k: i64,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_gguf_gemv_fused_bf16(
        x_bf16: *const c_void,
        rms_w_bf16: *const c_void,
        rms_eps: f32,
        raw_blocks: *const u8,
        ggml_type: u32,
        bias_bf16: *const c_void,
        residual_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i32,
        k: i32,
        act_mode: i32,
        stream: *mut c_void,
    ) -> bool;
    pub fn dk_relu_bf16(
        x_bf16: *const c_void,
        out_bf16: *mut c_void,
        n: i64,
        stream: *mut c_void,
    );
    pub fn dk_accum_modulated_control_bf16(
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
    );
    pub fn dk_adain_spatial_blend_bf16(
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
    );
    pub fn dk_patchify_2d_nchw_f32(
        src_nchw: *const f32,
        dst_patches: *mut f32,
        b_count: i32,
        c_in: i32,
        h_in: i32,
        w_in: i32,
        patch_size: i32,
        stream: *mut c_void,
    );
    pub fn dk_vision_act_f32(
        x: *const f32,
        out: *mut f32,
        n: i64,
        act_mode: i32,
        stream: *mut c_void,
    );
    pub fn dk_strided_sdpa_f32(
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
    );
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn flash_attn_bf16_strided_out_checked(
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
    o_stride_b: usize,
    o_stride_s: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()> {
    if dk_fa2_fwd(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        head_dim as i64,
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        head_dim as i64,
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        head_dim as i64,
        out,
        o_stride_b as i64,
        o_stride_s as i64,
        head_dim as i64,
        b as i32,
        sq as i32,
        skv as i32,
        hq as i32,
        hkv as i32,
        head_dim as i32,
        1,
        i32::from(is_causal),
        stream,
    ) {
        return Ok(());
    }
    if o_stride_s == hq * head_dim && o_stride_b == sq * hq * head_dim {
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
        if rc == 0 {
            return Ok(());
        }
    }
    bail!("flash_attn_bf16_strided_out_checked unsupported head_dim={head_dim} or output stride");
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
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    flash_attn_bf16_strided_out_checked(
        q,
        q_stride_b,
        q_stride_s,
        k,
        k_stride_b,
        k_stride_s,
        v,
        v_stride_b,
        v_stride_s,
        out,
        o_stride_b,
        o_stride_s,
        b,
        sq,
        skv,
        hq,
        hkv,
        head_dim,
        is_causal,
        stream,
    )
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
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    if dk_fa2_fwd(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        head_dim as i64,
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        head_dim as i64,
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        head_dim as i64,
        out,
        o_stride_b as i64,
        o_stride_s as i64,
        head_dim as i64,
        b as i32,
        sq as i32,
        skv as i32,
        hq as i32,
        hkv as i32,
        head_dim as i32,
        0,
        i32::from(is_causal),
        stream,
    ) {
        return Ok(());
    }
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

/// Computes the 256-byte-aligned scratch buffer byte size required by `ck_int8_sdpa_strided`.
pub fn ck_int8_sdpa_scratch_bytes(
    b: usize,
    h_q: usize,
    lq: usize,
    h_kv: usize,
    lk: usize,
    head_dim: usize,
) -> usize {
    let align256 = |x: usize| (x + 255) & !255;
    let cta_k = if head_dim >= 128 && lk > 1024 { 128 } else { 64 };
    let padded_lk = ((lk + cta_k - 1) / cta_k) * cta_k;
    let q_scales_per_block = if head_dim == 256 { 64 } else { 32 };

    let mut off = 0usize;
    off = align256(off + b * h_q * lq * head_dim); // q_int8
    off = align256(off + b * h_kv * lk * head_dim); // k_int8
    off = align256(off + b * h_kv * head_dim * padded_lk); // v_int8
    off = align256(off + b * h_q * ((lq + 127) / 128) * q_scales_per_block * 4); // q_scale
    off = align256(off + b * h_kv * ((lk + cta_k - 1) / cta_k) * 4 * 4); // k_scale
    off = align256(off + b * h_kv * head_dim * 4); // v_scale
    off = align256(off + b * h_kv * 4); // anchor_indices
    off
}

/// Runs `comfy_kitchen_int8` attention directly from strided `(q, k, v)` into strided `out`
/// using a caller-owned VMM `scratch` buffer (zero heap/CUDA allocations, 100% `CUgraph` safe!).
#[cfg(not(dk_no_cuda))]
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
    scratch: *mut u8,
    b: usize,
    lq: usize,
    lk: usize,
    h_q: usize,
    h_kv: usize,
    head_dim: usize,
    dtype_code: i32, // 1 = FP16, 2 = BF16
    stream: *mut c_void,
) {
    let align256 = |x: usize| (x + 255) & !255;
    let cta_k = if head_dim >= 128 && lk > 1024 { 128 } else { 64 };
    let padded_lk = ((lk + cta_k - 1) / cta_k) * cta_k;
    let q_scales_per_block = if head_dim == 256 { 64 } else { 32 };
    let warpq = if head_dim == 256 { 16 } else { 32 };

    let off_qi = 0usize;
    let off_ki = align256(off_qi + b * h_q * lq * head_dim);
    let off_vi = align256(off_ki + b * h_kv * lk * head_dim);
    let off_qs = align256(off_vi + b * h_kv * head_dim * padded_lk);
    let off_ks = align256(off_qs + b * h_q * ((lq + 127) / 128) * q_scales_per_block * 4);
    let off_vs = align256(off_ks + b * h_kv * ((lk + cta_k - 1) / cta_k) * 4 * 4);
    let off_anc = align256(off_vs + b * h_kv * head_dim * 4);

    let q_int8 = scratch.add(off_qi) as *mut c_void;
    let k_int8 = scratch.add(off_ki) as *mut c_void;
    let v_int8 = scratch.add(off_vi) as *mut c_void;
    let q_scale = scratch.add(off_qs) as *mut c_void;
    let k_scale = scratch.add(off_ks) as *mut c_void;
    let v_scale = scratch.add(off_vs) as *mut c_void;
    let anchor = scratch.add(off_anc) as *mut c_void;

    launch_quant_qk_per_thread_int8(
        q,
        q_int8,
        q_scale,
        k,
        k_int8,
        k_scale,
        b as i32,
        h_q as i32,
        lq as i32,
        h_kv as i32,
        lk as i32,
        head_dim as i32,
        128,
        warpq,
        cta_k as i32,
        cta_k as i32,
        q_stride_b as i64,
        q_stride_h as i64,
        q_stride_s as i64,
        k_stride_b as i64,
        k_stride_h as i64,
        k_stride_s as i64,
        dtype_code,
        anchor,
        stream,
    );

    launch_quant_v_int8_kernel(
        v,
        v_int8,
        v_scale,
        b as i32,
        h_kv as i32,
        lk as i32,
        head_dim as i32,
        padded_lk as i32,
        v_stride_b as i64,
        v_stride_h as i64,
        v_stride_s as i64,
        dtype_code,
        stream,
    );

    let qi_st_h = (lq * head_dim) as i64;
    let qi_st_bz = (h_q as i64) * qi_st_h;
    let ki_st_h = (lk * head_dim) as i64;
    let ki_st_bz = (h_kv as i64) * ki_st_h;
    let v_st_d = padded_lk as i32;
    let v_st_h = (head_dim * padded_lk) as i64;
    let v_st_bz = (h_kv as i64) * v_st_h;
    let sm_scale = 1.0f32 / (head_dim as f32).sqrt();

    launch_sage_attn_kernel(
        q_int8,
        k_int8,
        v_int8,
        out,
        q_scale,
        k_scale,
        v_scale,
        std::ptr::null(),
        0,
        0,
        0,
        0,
        0,
        cta_k as i32,
        b as i32,
        lq as i32,
        lk as i32,
        h_q as i32,
        h_kv as i32,
        head_dim as i32,
        qi_st_bz,
        head_dim as i32,
        qi_st_h,
        ki_st_bz,
        head_dim as i32,
        ki_st_h,
        v_st_bz,
        v_st_h,
        v_st_d,
        o_stride_b as i64,
        o_stride_s as i32,
        o_stride_h as i64,
        sm_scale,
        dtype_code,
        stream,
        std::ptr::null(),
    );
}

/// Queries `sol_attn_plan` to return `(workspace_total_bytes, stage_bytes)`.
#[cfg(not(dk_no_cuda))]
pub fn sol_attn_workspace_bytes(
    batch: usize,
    seq_len: usize,
    key_len: usize,
    num_heads: usize,
    n_tok: usize,
) -> (usize, usize) {
    let mut vals = [0i64; 64];
    let n = unsafe {
        sol_attn_plan(
            batch as i32,
            seq_len as i32,
            key_len as i32,
            num_heads as i32,
            n_tok as i32,
            vals.as_mut_ptr(),
            vals.len() as i32,
        )
    } as usize;
    assert!(n >= 2 && n <= vals.len(), "sol_attn_plan unexpected count {n}");
    let stage = vals[n - 2] as usize;
    let total = vals[n - 1] as usize;
    (((total + 255) & !255), ((stage + 255) & !255))
}

#[cfg(not(dk_no_cuda))]
pub fn has_cutlass_int8() -> bool {
    unsafe { cutlass_int8_selected_config(128, 256, 256) >= 0 }
}

#[cfg(dk_no_cuda)]
pub fn has_cutlass_int8() -> bool {
    false
}

#[cfg(dk_no_cuda)]
mod cpu_stubs {
    use super::*;
    macro_rules! unimpl_cuda {
        ($($name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? ;)*) => {
            $(
                #[allow(clippy::too_many_arguments, unused_variables)]
                pub unsafe fn $name($($arg: $ty),*) $(-> $ret)? {
                    panic!("CUDA kernel {} called on a build compiled without CUDA Toolkit", stringify!($name))
                }
            )*
        };
    }
    unimpl_cuda! {
        dk_set_cutlass_workspace(ptr: *mut c_void, cap: usize);
        launch_cutlass_int8_dequant(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        launch_cutlass_int8_dequant_residual(a: *const c_void, b: *const c_void, xs: *const c_void, ws: *const c_void, bias: *const c_void, rscale: *const c_void, resid: *const c_void, d: *mut c_void, m: i64, n: i64, k: i64, out_dtype_code: i32, stream: *mut c_void) -> bool;
        launch_quantize_int8_rowwise_convrot64_kernel(input: *const c_void, output: *mut c_void, scales: *mut c_void, num_rows: i64, num_cols: i64, group_size: i32, input_dtype_code: i32, stochastic: bool, act_code: i32, seed: u64, act_weight: *const c_void, act_eps: f32, stream: *mut c_void);
        launch_sol_attn(q: *const c_void, k: *const c_void, v: *const c_void, out: *mut c_void, workspace: *mut c_void, batch: i32, seq_len: i32, key_len: i32, num_heads: i32, head_dim: i32, elem: i32, tau: f32, scale: f32, key_bias: *const c_void, blen: *const c_void, tail: i32, sink_start: i32, sink_end: i32, sink_q_start: i32, sink_q_end: i32, q_offset: i32, qs_b: i64, qs_t: i64, qs_h: i64, ks_b: i64, ks_t: i64, ks_h: i64, vs_b: i64, vs_t: i64, vs_h: i64, n_tok: i32, stream: *mut c_void, order: *const c_void, topk_count: i32);
        dk_cast_f32_to_bf16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        dk_cast_bf16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        dk_cast_f32_to_f16(src: *const f32, dst: *mut c_void, n: i64, stream: *mut c_void);
        dk_cast_f16_to_f32(src: *const c_void, dst: *mut f32, n: i64, stream: *mut c_void);
        dk_cast_f16_to_bf16(src: *const c_void, dst: *mut c_void, n: i64, stream: *mut c_void);
        dk_transpose_to_f32(src: *const c_void, dst: *mut f32, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        dk_transpose_to_bf16(src: *const c_void, dst: *mut c_void, rows: i64, cols: i64, dtype_code: i32, stream: *mut c_void);
        dk_transpose_from_bf16(src_bf16: *const c_void, dst: *mut c_void, rows: i64, cols: i64, out_dtype_code: i32, stream: *mut c_void);
        dk_strided_rms_split_rope_bf16(src: *const c_void, src_stride: i64, rms_w_bf16: *const c_void, cos_table: *const f32, sin_table: *const f32, dst: *mut c_void, rows: i64, dim: i64, heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        dk_uniform_gated_residual_bf16(x: *mut c_void, branch: *const c_void, gate_bf16: *const c_void, rows: i64, dim: i64, stream: *mut c_void);
        dk_ltx_audio_patchify_to_bf16(src: *const c_void, dst_bf16: *mut c_void, aud_t: i64, in_dtype_code: i32, stream: *mut c_void);
        dk_ltx_audio_unpatchify_from_bf16(src_bf16: *const c_void, dst: *mut c_void, aud_t: i64, out_dtype_code: i32, stream: *mut c_void);
        dk_h3_patchify_video_to_f32(src: *const c_void, dst_f32: *mut f32, vid_t: i32, orig_h: i32, orig_w: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_h3_unpatchify_neg_video_from_f32(src_f32: *const f32, dst: *mut c_void, vid_t: i32, orig_h: i32, orig_w: i32, out_dtype_code: i32, stream: *mut c_void);
        dk_h3_pack_audio_to_f32(src: *const c_void, dst_f32: *mut f32, aud_t: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_h3_unpack_neg_audio_from_f32(src_f32: *const f32, dst: *mut c_void, aud_t: i32, out_dtype_code: i32, stream: *mut c_void);
        dk_silu_f32(x: *const f32, y: *mut f32, n: i64, stream: *mut c_void);
        dk_silu_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        dk_gelu_tanh_bf16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        dk_gelu_tanh_f16(x: *const c_void, y: *mut c_void, n: i64, stream: *mut c_void);
        dk_scale_shift_segmented_bf16(x: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, stream: *mut c_void);
        dk_apply_head_sigmoid_gate_bf16(out: *mut c_void, gate_logits: *const c_void, rows: i64, heads: i32, head_dim: i32, stream: *mut c_void);
        dk_rope_per_head_bf16(x: *mut c_void, cos_table: *const f32, sin_table: *const f32, rows: i64, heads: i32, head_dim: i32, split_pe: i32, stream: *mut c_void);
        dk_swiglu_bf16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        dk_swiglu_f16(x: *const c_void, out: *mut c_void, rows: i64, half_dim: i64, stream: *mut c_void);
        dk_add_inplace_bf16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        dk_add_inplace_f16(dst: *mut c_void, src: *const c_void, n: i64, stream: *mut c_void);
        dk_add_inplace_f32(dst: *mut f32, src: *const f32, n: i64, stream: *mut c_void);
        dk_gated_residual_segmented_bf16(x: *mut c_void, branch: *const c_void, gate_table: *const f32, seg_ids: *const i32, rows: i64, dim: i64, stream: *mut c_void);
        dk_scaled_residual_f16(x: *mut c_void, branch: *const c_void, scale: *const f32, rows: i64, dim: i64, stream: *mut c_void);
        dk_rms_norm_bf16(x: *const c_void, w_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        dk_rms_norm_f16(x: *const c_void, w_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, add_one: i32, stream: *mut c_void);
        dk_layer_norm_bf16(x: *const c_void, w_bf16: *const c_void, b_bf16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        dk_layer_norm_f16(x: *const c_void, w_f16: *const c_void, b_f16: *const c_void, out: *mut c_void, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        dk_layer_norm_f32(x: *const f32, w: *const f32, b: *const f32, out: *mut f32, rows: i64, dim: i64, eps: f32, stream: *mut c_void);
        dk_rms_adaln_segmented_bf16(x: *const c_void, norm_w_bf16: *const c_void, shift_table: *const f32, scale_table: *const f32, seg_ids: *const i32, out: *mut c_void, rows: i64, dim: i64, eps: f32, out_is_f32: i32, stream: *mut c_void);
        dk_qk_rms_rope_split_half_bf16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        dk_qk_rms_rope_split_half_f16(q_base: *mut c_void, q_stride_s: i64, k_base: *mut c_void, k_stride_s: i64, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, seq_len: i64, h_q: i32, h_k: i32, head_dim: i32, rot_dim: i32, eps: f32, add_one: i32, stream: *mut c_void);
        dk_flash_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        dk_flash_attn_f16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, out: *mut c_void, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, stream: *mut c_void) -> i32;
        dk_sdpa_f32(q: *const f32, k: *const f32, v: *const f32, out: *mut f32, b: i32, h: i32, s: i32, dh: i32, is_causal: i32, stream: *mut c_void);
        dk_has_cute_fa2() -> bool;
        dk_fa2_fwd(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_bf16: i32, is_causal: i32, stream: *mut c_void) -> bool;
        dk_fa2_splitkv_scratch_bytes(b: i32, hq: i32, head_dim: i32, max_splits: i32) -> usize;
        dk_fa2_splitkv_decode(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, kv_stride_b: i64, kv_stride_s: i64, kv_stride_h: i64, k_new: *const c_void, v_new: *const c_void, knew_stride_b: i64, knew_stride_s: i64, knew_stride_h: i64, cache_pos_dev: *const i32, out: *mut c_void, splitkv_scratch: *mut c_void, b: i32, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, num_splits_override: i32, is_bf16: i32, stream: *mut c_void) -> bool;
        dk_int8_gemv_convrot_fused(input: *const c_void, input_dtype_code: i32, act_code: i32, act_weight: *const c_void, act_eps: f32, weight: *const c_void, weight_scales: *const c_void, bias: *const c_void, has_bias: bool, output: *mut c_void, output_dtype_code: i32, n: i64, k: i64, weight_scale_size: i64, residual: *const c_void, stream: *mut c_void) -> bool;
        dk_bf16_gemv_fused(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, weight_bf16: *const c_void, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        dk_llm_embed_gather_bf16(weight: *const c_void, w_scales: *const f32, w_scale_is_scalar: i32, is_int8: i32, convrot_group_size: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        dk_qk_rms_rope_decode_bf16(q_ptr: *mut c_void, k_ptr: *mut c_void, q_norm_w: *const c_void, k_norm_w: *const c_void, cos_table: *const f32, sin_table: *const f32, cache_pos_dev: *const i32, h_q: i32, h_k: i32, head_dim: i32, max_seq_len: i32, eps: f32, add_one: i32, stream: *mut c_void);
        dk_kv_cache_write_prefill_bf16(k_src: *const c_void, v_src: *const c_void, src_row_stride: i64, k_cache: *mut c_void, v_cache: *mut c_void, start_pos: i32, seq_len: i32, kv_width: i32, stream: *mut c_void);
        dk_gqa_decode_fallback_bf16(q: *const c_void, k_cache: *mut c_void, v_cache: *mut c_void, k_new: *const c_void, v_new: *const c_void, cache_pos_dev: *const i32, out: *mut c_void, max_kv_len: i32, hq: i32, hkv: i32, head_dim: i32, stream: *mut c_void);
        dk_llm_sample_token_bf16(logits_bf16: *const c_void, sampler_scratch_dev: *mut c_void, cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, rng_state_dev: *mut u64, vocab_size: i32, max_steps: i32, do_sample: i32, temperature: f32, top_k: i32, top_p: f32, stream: *mut c_void);
        dk_hadamard_quant_int8_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        dk_hadamard_quant_int8_f16(x_f16: *const c_void, rms_w_f16: *const c_void, q_out: *mut i8, row_scales: *mut f32, m: i64, k: i64, group_size: i32, act_mode: i32, rms_eps: f32, stream: *mut c_void);
        dk_int8_dequant_epilogue_bf16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        dk_int8_dequant_epilogue_f16(c_i32: *const i32, row_scales: *const f32, w_scales: *const f32, w_scale_is_scalar: i32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, m: i64, n: i64, epilogue_mode: i32, stream: *mut c_void);
        dk_int8_embedding_gather_bf16(weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids: *const i64, out_bf16: *mut c_void, num_tokens: i64, dim: i64, stream: *mut c_void);
        dk_dequant_convrot_i8_to_f32(q_weight: *const i8, w_scales: *const f32, w_scale_is_scalar: i32, out_f32: *mut f32, n: i64, k: i64, group_size: i32, stream: *mut c_void);
        dk_rotate_quant_f32_to_i8(w_f32: *const f32, q_out: *mut i8, w_scales: *mut f32, n: i64, k: i64, group_size: i32, sr_seed: u64, stream: *mut c_void);
        dk_conv1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad_left: i32, dilation: i32, groups: i32, pad_mode: i32, stream: *mut c_void);
        dk_conv_transpose1d_f32(x: *const f32, weight: *const f32, bias: *const f32, out: *mut f32, b: i32, cin: i32, lin: i32, cout: i32, lout: i32, k: i32, stride: i32, pad: i32, groups: i32, scale_mul: f32, stream: *mut c_void);
        dk_snake_f32(x: *const f32, alpha: *const f32, beta: *const f32, out: *mut f32, b: i32, c: i32, l: i32, is_log: i32, stream: *mut c_void);
        dk_upsample1d_kaiser2x12_f32(x: *const f32, filter12: *const f32, out: *mut f32, b: i32, c: i32, lin: i32, stream: *mut c_void);
        dk_clamp_scale_f32(x: *mut f32, scale: f32, lo: f32, hi: f32, n: i64, stream: *mut c_void);
        dk_conv3d_f16(x: *const c_void, weight: *const c_void, bias: *const c_void, out: *mut c_void, b: i32, cin: i32, tin: i32, hin: i32, win: i32, cout: i32, tout: i32, hout: i32, wout: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, front_pad_t: i32, pad_h_top: i32, pad_w_left: i32, reflect_spatial: i32, stream: *mut c_void);
        dk_rms_rope_2x2_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, heads: i32, head_dim: i32, norm_mode: i32, eps: f32, stream: *mut c_void);
        dk_layernorm_adaln_bf16(x_bf16: *const c_void, norm_w_bf16: *const c_void, norm_b_bf16: *const c_void, shift_bf16: *const c_void, shift_b_stride: i64, shift_s_stride: i64, scale_bf16: *const c_void, scale_b_stride: i64, scale_s_stride: i64, base_shift_bf16: *const c_void, base_scale_bf16: *const c_void, mod_s: i32, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        dk_gated_residual_adaln_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, branch_b_stride: i64, branch_s_stride: i64, gate_bf16: *const c_void, gate_b_stride: i64, gate_s_stride: i64, base_gate_bf16: *const c_void, mod_s: i32, b_count: i32, s_count: i32, dim: i32, stream: *mut c_void);
        dk_flux_mlp_act_strided_bf16(src_bf16: *const c_void, src_row_stride: i64, dst_bf16: *mut c_void, dst_row_stride: i64, rows: i64, mlp_hidden_dim: i32, act_type: i32, stream: *mut c_void);
        dk_copy_2d_strided_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_s_stride: i64, b_count: i32, s_count: i32, cols: i32, stream: *mut c_void);
        dk_nchw_to_nhwc_bf16(src: *const c_void, dst_bf16: *mut c_void, n: i32, c: i32, hw: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_nhwc_bf16_to_nchw(src_bf16: *const c_void, dst: *mut c_void, n: i32, c: i32, hw: i32, out_dtype_code: i32, stream: *mut c_void);
        dk_groupnorm_silu_nhwc_bf16(x_bf16: *const c_void, w_f32: *const f32, b_f32: *const f32, out_bf16: *mut c_void, n: i32, hw: i32, c: i32, num_groups: i32, eps: f32, apply_silu: i32, stream: *mut c_void);
        dk_im2col_2d_slice_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, row_offset: i64, row_count: i64, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        dk_im2col_2d_nhwc_bf16(x_bf16: *const c_void, col_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void);
        dk_bias_add_residual_bf16(y_bf16: *mut c_void, bias_f32: *const f32, resid_bf16: *const c_void, rows: i64, cols: i32, resid_scale: f32, stream: *mut c_void);
        dk_add_emb_nhwc_bf16(h_bf16: *mut c_void, emb_bf16: *const c_void, n: i32, n_emb: i32, hw: i32, c: i32, is_scale_shift: i32, stream: *mut c_void);
        dk_upsample2x_nearest_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        dk_avgpool2x_nhwc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c: i32, stream: *mut c_void);
        dk_concat_last_dim_bf16(a_bf16: *const c_void, c_a: i32, b_bf16: *const c_void, c_b: i32, out_bf16: *mut c_void, rows: i64, stream: *mut c_void);
        dk_geglu_bf16(proj_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, dim: i32, stream: *mut c_void);
        dk_gelu_exact_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        dk_scale_bf16(x_bf16: *mut c_void, scale: f32, n: i64, stream: *mut c_void);
        dk_ad_bfsc_to_bsfc_pe_bf16(src_bf16: *const c_void, pe_f32: *const f32, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, stream: *mut c_void);
        dk_ad_bsfc_to_bfsc_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        dk_ad_gather_window_bf16(src_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, dst_sub_bf16: *mut c_void, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        dk_ad_scatter_add_window_f32(sub_bfsc_bf16: *const c_void, sub_idxs_dev: *const i32, weights_f32: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, b_cond: i32, full_f: i32, sub_f: i32, s_c: i64, stream: *mut c_void);
        dk_ad_finalize_window_bf16(acc_val_f32: *const f32, acc_w_f32: *const f32, dst_bfsc_bf16: *mut c_void, b_cond: i32, full_f: i32, s_c: i64, stream: *mut c_void);
        dk_softmax_rows_bf16(x_bf16: *mut c_void, rows: i32, cols: i32, stream: *mut c_void);
        dk_patchify_3d_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_unpatchify_3d_from_bf16(src_bf16: *const c_void, src_b_stride: i64, dst: *mut c_void, b_count: i32, c_out: i32, f_out: i32, h_out: i32, w_out: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, out_dtype_code: i32, stream: *mut c_void);
        dk_scale_bypass_lora_lanes_bf16(mid_bf16: *mut c_void, d_hook_scales: *const f32, adapter_ids: *const i32, spatial_mask: *const f32, b_lanes: i32, s_tokens: i32, rank_sum: i32, num_adapters: i32, mask_has_lane_dim: i32, stream: *mut c_void);
        dk_window_gather_nd(src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        dk_window_scatter_add_nd_f32(sub_src: *const c_void, t_idxs: *const i32, h_idxs: *const i32, w_idxs: *const i32, t_weights: *const f32, h_weights: *const f32, w_weights: *const f32, acc_val_f32: *mut f32, acc_w_f32: *mut f32, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, sub_t: i32, sub_t_raw: i32, t_skip_front: i32, sub_h: i32, sub_w: i32, dtype_code: i32, stream: *mut c_void);
        dk_window_finalize_nd(acc_val_f32: *const f32, acc_w_f32: *const f32, dst: *mut c_void, outer: i32, full_t: i32, mid_c: i32, full_h: i32, full_w: i32, dtype_code: i32, stream: *mut c_void);
        dk_mgpu_allreduce_1cta_bf16(local_src: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, ring_bases_host: *const *mut c_void, local_seq_dev: *mut u64, ready_flags_dev: *mut u64, ack_flags_dev: *mut u64, rank: i32, world_size: i32, slot_stride_elems: i32, count: i32, stream: *mut c_void);
        dk_mgpu_system_barrier(local_seq_dev: *mut u64, ready_flags_dev: *mut u64, rank: i32, world_size: i32, stream: *mut c_void);
        dk_mgpu_reduce_peers_bf16(peer_srcs_host: *const *mut c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, world_size: i32, count: i64, stream: *mut c_void);
        dk_mgpu_bcast_sampled_token(cur_tok_dev: *mut i32, gen_ids_dev: *mut i32, step_idx_dev: *mut i32, cache_pos_dev: *mut i32, tok_ring_dev: *mut i32, local_tok_seq_dev: *mut u64, tok_ready_flag_dev: *mut u64, rank: i32, max_steps: i32, stream: *mut c_void);
        dk_ulysses_scatter_seq_to_heads_p2p_bf16(src_bf16: *const c_void, src_b_stride: i64, src_s_stride: i64, peer_recv_bufs_host: *const *mut c_void, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        dk_ulysses_scatter_heads_to_seq_p2p_bf16(local_attn_bf16: *const c_void, peer_out_bufs_host: *const *mut c_void, dst_b_stride: i64, dst_s_stride: i64, rank: i32, world_size: i32, b_count: i32, s_local: i32, h_local: i32, head_dim: i32, stream: *mut c_void);
        ck_int8_sdpa_strided(q: *const c_void, q_stride_b: usize, q_stride_s: usize, q_stride_h: usize, k: *const c_void, k_stride_b: usize, k_stride_s: usize, k_stride_h: usize, v: *const c_void, v_stride_b: usize, v_stride_s: usize, v_stride_h: usize, out: *mut c_void, o_stride_b: usize, o_stride_s: usize, o_stride_h: usize, scratch: *mut u8, b: usize, lq: usize, lk: usize, h_q: usize, h_kv: usize, head_dim: usize, dtype_code: i32, stream: *mut c_void);
        dk_llm_embed_gather_fp8_bf16(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, token_ids_dev: *const i32, out_bf16: *mut c_void, num_tokens: i32, vocab_size: i32, dim: i32, stream: *mut c_void);
        dk_fp8_dequant_tile(w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        dk_nvfp4_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_act_out: *mut c_void, q_fp4_out: *mut u8, sfa_ue4m3_out: *mut u8, act_scale2_out: *mut f32, m_real: i64, m_pad: i64, k: i64, stream: *mut c_void);
        dk_nvfp4_gemm(a_fp4: *const u8, b_fp4: *const u8, sfa_ue4m3: *const u8, sfb_ue4m3: *const u8, act_scale2: *const f32, w_scale2: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m_real: i64, m_pad: i64, n: i64, k: i64, epilogue_mode: i32, stream: *mut c_void) -> bool;
        dk_nvfp4_dequant_tile(w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        dk_apply_prequant_or_smooth(x_in: *const c_void, pre_quant_scale: *const c_void, smooth_scale: *const c_void, x_out: *mut c_void, dtype_code: i32, rows: i64, k: i64, stream: *mut c_void);
        dk_nvfp4_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, pre_quant_scale_bf16: *const c_void, smooth_scale_bf16: *const c_void, x_act_out_bf16: *mut c_void, w_fp4: *const u8, sfb_ue4m3: *const u8, w_scale2: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        dk_fp8_quant_act(x: *const c_void, dtype_code: i32, act_mode: i32, rms_w: *const c_void, rms_eps: f32, d_static_input_scale: *const f32, act_cache_scratch: *mut c_void, q_fp8_out: *mut u8, d_scale_out: *mut f32, m: i64, k: i64, stream: *mut c_void);
        dk_fp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_fp8: *const u8, w_scales: *const f32, w_scale_is_scalar: i32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        dk_w4a8_gemv_i8act_bf16(q_act_i8: *const i8, d_row_scale: *const f32, w_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, group_size: i32, stream: *mut c_void);
        dk_w4a8_unpack_i8_tile(w_q4: *const u8, s_rel_e4m3: *const u8, codebook16: *const f32, out_i8_tile: *mut i8, row_offset: i64, row_count: i64, k: i64, group_size: i32, stream: *mut c_void);
        dk_w4a8_mma_gemm(a_i8: *const i8, row_scales: *const f32, b_q4: *const u8, s_rel_e4m3: *const u8, s_channel: *const f32, codebook16: *const f32, bias_f32: *const f32, residual: *const c_void, gate_or_scale: *const f32, seg_ids: *const i32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, group_size: i32, epilogue_mode: i32, stream: *mut c_void) -> bool;
        dk_svd_residual_m1_bf16(x_act_bf16: *const c_void, down_bf16: *const c_void, up_bf16: *const c_void, mid_f32_scratch: *mut f32, y_inout_bf16: *mut c_void, n: i32, k: i32, r: i32, stream: *mut c_void);
        dk_fp8_pvskip_attn_bf16(q: *const c_void, q_stride_b: i64, q_stride_s: i64, q_stride_h: i64, k: *const c_void, k_stride_b: i64, k_stride_s: i64, k_stride_h: i64, v: *const c_void, v_stride_b: i64, v_stride_s: i64, v_stride_h: i64, out: *mut c_void, o_stride_b: i64, o_stride_s: i64, o_stride_h: i64, k_fp8_scratch: *mut c_void, k_fp8_scratch_bytes: usize, b: i32, sq: i32, skv: i32, hq: i32, hkv: i32, head_dim: i32, is_causal: i32, pv_skip_eps: f32, skipped_tiles_out: *mut u64, total_tiles_out: *mut u64, stream: *mut c_void) -> bool;
        dk_nvfp4_w4a16_mma_gemm(a: *const c_void, b_fp4: *const u8, sfb: *const u8, w_scale2: *const f32, bias_f32: *const f32, out: *mut c_void, dtype_code: i32, m: i64, n: i64, k: i64, stream: *mut c_void) -> bool;
        dk_quantize_f32_to_nvfp4_hi_first(w_f32: *const f32, per_tensor_scale: f32, q_hi_first_out: *mut u8, scale_unsw_out: *mut u8, n: i64, k: i64, stream: *mut c_void);
        dk_quantize_f32_to_w4a8_convrot256(w_f32: *const f32, codebook16: *const f32, q_w4_out: *mut u8, s_rel_e4m3_out: *mut u8, s_channel_out: *mut f32, w_rot_scratch: *mut f32, n: i64, k: i64, stream: *mut c_void);
        dk_pdd_head_combine_f32(raw_pdd: *const f32, out_f32: *mut f32, rows: i64, pdd_steps: i32, patch_dim: i32, host_weights8: *const f32, stream: *mut c_void);
        dk_patchify_3d_ex_to_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, f_in: i32, h_in: i32, w_in: i32, pt: i32, ph: i32, pw: i32, c_innermost: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_negate_inplace_any(dst: *mut c_void, n: i64, dtype_code: i32, stream: *mut c_void);
        dk_scaled_add_bf16(dst: *mut c_void, src: *const c_void, scale: f32, n: i64, stream: *mut c_void);
        dk_rms_modulate_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        dk_rms_tanh_gated_residual_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        dk_wan_rms_norm_nthwc_bf16(x_bf16: *const c_void, gamma_f32: *const f32, out_bf16: *mut c_void, rows: i64, c: i32, apply_silu: i32, stream: *mut c_void);
        dk_wan_causal_im2col_3d_slice_bf16(x_bf16: *const c_void, t_x: i32, cache_bf16: *const c_void, t_cache: i32, col_bf16: *mut c_void, row_offset: i64, row_count: i64, t_pad_zeros: i32, h_in: i32, w_in: i32, c_in: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void);
        dk_wan_time_upsample2x_interleave_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, hw: i32, c: i32, stream: *mut c_void);
        dk_wan_avg_down_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, add_to_dst: i32, stream: *mut c_void);
        dk_wan_dup_up_3d_bf16(src_bf16: *const c_void, dst_bf16: *mut c_void, b_count: i32, t_in: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, factor_t: i32, factor_s: i32, first_chunk: i32, add_to_dst: i32, stream: *mut c_void);
        dk_wan_ncthw_to_nthwc_patchify_bf16(src: *const c_void, dst_bf16: *mut c_void, b_count: i32, c_in: i32, t_len: i32, h_in: i32, w_in: i32, patch_size: i32, in_dtype_code: i32, stream: *mut c_void);
        dk_wan_nthwc_unpatchify_to_ncthw(src_bf16: *const c_void, dst: *mut c_void, b_count: i32, c_out: i32, t_len: i32, h_p: i32, w_p: i32, patch_size: i32, out_dtype_code: i32, stream: *mut c_void);
        dk_quick_gelu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        dk_geglu_split_bf16(wi0_wi1_bf16: *const c_void, out_bf16: *mut c_void, rows: i64, ff_dim: i32, act_mode: i32, stream: *mut c_void);
        dk_masked_biased_sdpa_bf16(q_bf16: *const c_void, q_s_stride: i64, k_bf16: *const c_void, k_s_stride: i64, v_bf16: *const c_void, v_s_stride: i64, bias_f32: *const f32, bias_heads: i32, valid_lens_dev: *const i32, out_bf16: *mut c_void, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
        dk_t5_rel_pos_bias_f32(rel_table_f32: *const f32, out_bias_f32: *mut f32, s_len: i32, heads: i32, num_buckets: i32, max_distance: i32, stream: *mut c_void);
        dk_zero_masked_tail_bf16(x_bf16: *mut c_void, valid_lens_dev: *const i32, b_count: i32, s_len: i32, dim: i32, stream: *mut c_void);
        dk_implicit_gemm_conv3d_causal_bf16(x_bf16: *const c_void, b_count: i32, t_x: i32, cache_bf16: *const c_void, t_cache: i32, t_pad_zeros: i32, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, h_in: i32, w_in: i32, c_in: i32, c_out: i32, t_out: i32, h_out: i32, w_out: i32, kt: i32, kh: i32, kw: i32, st: i32, sh: i32, sw: i32, pad_h_top: i32, pad_w_left: i32, stream: *mut c_void) -> bool;
        dk_implicit_gemm_conv2d_nhwc_bf16(x_bf16: *const c_void, w_bf16: *const c_void, bias_f32: *const f32, resid_bf16: *const c_void, resid_scale: f32, out_bf16: *mut c_void, n: i32, h_in: i32, w_in: i32, c_in: i32, c_out: i32, h_out: i32, w_out: i32, kh: i32, kw: i32, stride_h: i32, stride_w: i32, pad_top: i32, pad_left: i32, stream: *mut c_void) -> bool;
        dk_fused_qk_rms_rope_2x2_inplace_bf16(qkv_bf16: *mut c_void, qkv_b_stride: i64, qkv_s_stride: i64, k_elem_offset: i32, k_compact_out_bf16: *mut c_void, q_rms_w_bf16: *const c_void, k_rms_w_bf16: *const c_void, freqs_2x2: *const f32, freqs_b: i32, rot_pairs: i32, b_count: i32, s_count: i32, n_q_heads: i32, n_kv_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        dk_rms_tanh_resid_rms_modulate_bf16(x_bf16: *mut c_void, branch_bf16: *const c_void, res_rms_w_bf16: *const c_void, gate_bf16: *const c_void, gate_b_stride: i64, mod_rms_w_bf16: *const c_void, scale_bf16: *const c_void, scale_b_stride: i64, mod_out_bf16: *mut c_void, b_count: i32, s_count: i32, dim: i32, eps: f32, stream: *mut c_void);
        dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(txt_qkv_bf16: *const c_void, txt_b_stride: i64, txt_s_stride: i64, txt_q_w_bf16: *const c_void, txt_k_w_bf16: *const c_void, pe_txt: *const f32, img_qkv_bf16: *const c_void, img_b_stride: i64, img_s_stride: i64, img_q_w_bf16: *const c_void, img_k_w_bf16: *const c_void, pe_img: *const f32, freqs_b: i32, rot_pairs: i32, joint_q_bf16: *mut c_void, joint_k_bf16: *mut c_void, joint_v_bf16: *mut c_void, joint_b_stride: i64, b_count: i32, s_txt: i32, s_img: i32, num_heads: i32, head_dim: i32, eps: f32, stream: *mut c_void);
        dk_ad_ln_bfsc_to_bsfc_pe_bf16(src_bfsc_bf16: *const c_void, ln_w_bf16: *const c_void, ln_b_bf16: *const c_void, pe_f32: *const f32, dst_bsfc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, pe_len: i32, eps: f32, stream: *mut c_void);
        dk_ad_bsfc_to_bfsc_add_bf16(src_bsfc_bf16: *const c_void, dst_bfsc_bf16: *mut c_void, b_cond: i32, f: i32, s: i32, c: i32, stream: *mut c_void);
        dk_mxfp8_dequant_tile(w_e4m3: *const u8, scale_e8m0: *const u8, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void);
        dk_mxfp8_quantize_act_swizzled(x_in: *const c_void, dtype_code: i32, act_mode: i32, q_fp8_out: *mut u8, scale_swiz_out: *mut u8, m_rows: i64, k_cols: i64, stream: *mut c_void);
        dk_mxfp8_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, w_e4m3: *const u8, scale_e8m0: *const u8, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void);
        dk_gguf_dequant_tile(raw_blocks: *const u8, ggml_type: u32, out_tile: *mut c_void, dtype_code: i32, row_offset: i64, row_count: i64, k: i64, stream: *mut c_void) -> bool;
        dk_gguf_gemv_fused_bf16(x_bf16: *const c_void, rms_w_bf16: *const c_void, rms_eps: f32, raw_blocks: *const u8, ggml_type: u32, bias_bf16: *const c_void, residual_bf16: *const c_void, out_bf16: *mut c_void, n: i32, k: i32, act_mode: i32, stream: *mut c_void) -> bool;
        dk_relu_bf16(x_bf16: *const c_void, out_bf16: *mut c_void, n: i64, stream: *mut c_void);
        dk_accum_modulated_control_bf16(src_bf16: *const c_void, src_b_stride: i64, dst_bf16: *mut c_void, dst_b_stride: i64, dst_tok_offset: i64, d_lane_frame_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, src_b: i32, f: i32, h_dst: i32, w_dst: i32, c: i32, mask_f: i32, h_mask: i32, w_mask: i32, accumulate: i32, stream: *mut c_void);
        dk_adain_spatial_blend_bf16(x_bf16: *mut c_void, x_b_stride: i64, ref_bf16: *const c_void, ref_b_stride: i64, d_lane_scales: *const f32, d_block_weights: *const f32, block_idx: i32, scalar_block_weight: f32, d_mask_f32: *const f32, b_lanes: i32, ref_b: i32, h_dst: i32, w_dst: i32, s_ref: i32, c: i32, h_mask: i32, w_mask: i32, eps: f32, stream: *mut c_void);
        dk_patchify_2d_nchw_f32(src_nchw: *const f32, dst_patches: *mut f32, b_count: i32, c_in: i32, h_in: i32, w_in: i32, patch_size: i32, stream: *mut c_void);
        dk_vision_act_f32(x: *const f32, out: *mut f32, n: i64, act_mode: i32, stream: *mut c_void);
        dk_strided_sdpa_f32(q: *const f32, q_s_stride: i64, k: *const f32, k_s_stride: i64, v: *const f32, v_s_stride: i64, out: *mut f32, b_count: i32, s_len: i32, heads: i32, head_dim: i32, sm_scale: f32, is_causal: i32, stream: *mut c_void);
    }
    pub fn sol_attn_workspace_bytes(_batch: usize, _seq_len: usize, _key_len: usize, _num_heads: usize, _n_tok: usize) -> (usize, usize) {
        (0, 0)
    }
}
#[cfg(dk_no_cuda)]
pub use cpu_stubs::*;
