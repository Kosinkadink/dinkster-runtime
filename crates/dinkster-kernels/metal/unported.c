// Kernel entry points of the CUDA C ABI that have no Metal implementation. They exist so a
// Metal build links every symbol `src/lib.rs` declares, and each fails the way its callers
// already handle: capability probes and `bool` launchers report "unsupported" so callers take
// their portable fallback, size probes report 0 bytes, status-returning launchers report an
// error, and `void` launchers stop the process with the kernel's name rather than leave an
// output buffer unwritten. None of them reads its arguments, so they are declared without
// parameters; every port deletes its line here and defines the real signature in
// `metal_kernels.m`.

#include <stdbool.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>

static void dk_unported(const char* name) {
    fprintf(stderr, "dinkster-kernels: %s has no Metal implementation\n", name);
    abort();
}

#define DK_UNPORTED_FALSE(name) bool name(void) { return false; }
#define DK_UNPORTED_ZERO(name) size_t name(void) { return 0; }
#define DK_UNPORTED_ERR(name) int name(void) { return -1; }
#define DK_UNPORTED_ABORT(name) void name(void) { dk_unported(#name); }

DK_UNPORTED_FALSE(launch_cutlass_int8_dequant)
DK_UNPORTED_FALSE(launch_cutlass_int8_dequant_residual)
DK_UNPORTED_FALSE(dk_has_cute_fa2)
DK_UNPORTED_FALSE(dk_fa2_fwd)
DK_UNPORTED_FALSE(dk_fa2_splitkv_decode)
DK_UNPORTED_FALSE(dk_int8_gemv_convrot_fused)
DK_UNPORTED_FALSE(dk_nvfp4_gemm)
DK_UNPORTED_FALSE(dk_w4a8_mma_gemm)
DK_UNPORTED_FALSE(dk_fp8_pvskip_attn_bf16)
DK_UNPORTED_FALSE(dk_nvfp4_w4a16_mma_gemm)
DK_UNPORTED_FALSE(dk_implicit_gemm_conv3d_causal_bf16)
DK_UNPORTED_FALSE(dk_implicit_gemm_conv2d_nhwc_bf16)
DK_UNPORTED_FALSE(dk_has_cudnn_sdpa)
DK_UNPORTED_FALSE(dk_cudnn_sdpa_fwd)
DK_UNPORTED_FALSE(dk_fa_tma_ws_fwd)
DK_UNPORTED_FALSE(dk_has_sage3_nvfp4)
DK_UNPORTED_FALSE(dk_sage3_nvfp4_attn_fwd)
DK_UNPORTED_ZERO(spark_attn_workspace_bytes)
DK_UNPORTED_ZERO(dk_fa2_splitkv_scratch_bytes)
DK_UNPORTED_ZERO(dk_cudnn_version)
DK_UNPORTED_ZERO(dk_sage3_nvfp4_scratch_bytes)
DK_UNPORTED_ERR(dk_flash_attn_bf16)
DK_UNPORTED_ERR(dk_flash_attn_f16)
DK_UNPORTED_ABORT(launch_quantize_int8_rowwise_convrot64_kernel)
DK_UNPORTED_ABORT(launch_quant_qk_per_thread_int8)
DK_UNPORTED_ABORT(launch_quant_v_int8_kernel)
DK_UNPORTED_ABORT(launch_sage_attn_kernel)
DK_UNPORTED_ABORT(sol_producer_begin)
DK_UNPORTED_ABORT(sol_producer_chunk)
DK_UNPORTED_ABORT(launch_sol_attn_core)
DK_UNPORTED_ABORT(launch_sol_attn)
DK_UNPORTED_ABORT(launch_sol_attn_strided)
DK_UNPORTED_ABORT(launch_spark_attn_strided)
DK_UNPORTED_ABORT(dk_strided_rms_split_rope_bf16)
DK_UNPORTED_ABORT(dk_rope_per_head_bf16)
DK_UNPORTED_ABORT(dk_rms_norm_bf16)
DK_UNPORTED_ABORT(dk_rms_norm_f16)
DK_UNPORTED_ABORT(dk_layer_norm_bf16)
DK_UNPORTED_ABORT(dk_layer_norm_f16)
DK_UNPORTED_ABORT(dk_layer_norm_f32)
DK_UNPORTED_ABORT(dk_rms_adaln_segmented_bf16)
DK_UNPORTED_ABORT(dk_qk_rms_rope_split_half_bf16)
DK_UNPORTED_ABORT(dk_qk_rms_rope_split_half_f16)
DK_UNPORTED_ABORT(dk_sdpa_f32)
DK_UNPORTED_ABORT(dk_llm_embed_gather_bf16)
DK_UNPORTED_ABORT(dk_qk_rms_rope_decode_bf16)
DK_UNPORTED_ABORT(dk_kv_cache_write_prefill_bf16)
DK_UNPORTED_ABORT(dk_gqa_decode_fallback_bf16)
DK_UNPORTED_ABORT(dk_llm_sample_token_bf16)
DK_UNPORTED_ABORT(dk_hadamard_quant_int8_bf16)
DK_UNPORTED_ABORT(dk_hadamard_quant_int8_f16)
DK_UNPORTED_ABORT(dk_int8_dequant_epilogue_bf16)
DK_UNPORTED_ABORT(dk_int8_dequant_epilogue_f16)
DK_UNPORTED_ABORT(dk_int8_embedding_gather_bf16)
DK_UNPORTED_ABORT(dk_dequant_convrot_i8_to_f32)
DK_UNPORTED_ABORT(dk_rotate_quant_f32_to_i8)
DK_UNPORTED_ABORT(dk_rms_rope_2x2_strided_bf16)
DK_UNPORTED_ABORT(dk_layernorm_adaln_bf16)
DK_UNPORTED_ABORT(dk_gated_residual_adaln_bf16)
DK_UNPORTED_ABORT(dk_groupnorm_silu_nhwc_bf16)
DK_UNPORTED_ABORT(dk_mgpu_allreduce_1cta_bf16)
DK_UNPORTED_ABORT(dk_mgpu_system_barrier)
DK_UNPORTED_ABORT(dk_mgpu_reduce_peers_bf16)
DK_UNPORTED_ABORT(dk_mgpu_bcast_sampled_token)
DK_UNPORTED_ABORT(dk_ulysses_scatter_seq_to_heads_p2p_bf16)
DK_UNPORTED_ABORT(dk_ulysses_scatter_heads_to_seq_p2p_bf16)
DK_UNPORTED_ABORT(dk_llm_embed_gather_fp8_bf16)
DK_UNPORTED_ABORT(dk_nvfp4_quant_act)
DK_UNPORTED_ABORT(dk_nvfp4_dequant_tile)
DK_UNPORTED_ABORT(dk_nvfp4_gemv_fused_bf16)
DK_UNPORTED_ABORT(dk_w4a8_gemv_i8act_bf16)
DK_UNPORTED_ABORT(dk_w4a8_unpack_i8_tile)
DK_UNPORTED_ABORT(dk_quantize_f32_to_nvfp4_hi_first)
DK_UNPORTED_ABORT(dk_quantize_f32_to_w4a8_convrot256)
DK_UNPORTED_ABORT(dk_rms_modulate_bf16)
DK_UNPORTED_ABORT(dk_rms_tanh_gated_residual_bf16)
DK_UNPORTED_ABORT(dk_wan_rms_norm_nthwc_bf16)
DK_UNPORTED_ABORT(dk_masked_biased_sdpa_bf16)
DK_UNPORTED_ABORT(dk_t5_rel_pos_bias_f32)
DK_UNPORTED_ABORT(dk_fused_qk_rms_rope_2x2_inplace_bf16)
DK_UNPORTED_ABORT(dk_rms_tanh_resid_rms_modulate_bf16)
DK_UNPORTED_ABORT(dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16)
DK_UNPORTED_ABORT(dk_strided_sdpa_f32)
