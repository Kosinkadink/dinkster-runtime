// Metal launchers for the normalization kernels of `norm.metal`: RMSNorm, LayerNorm, GroupNorm,
// AdaLN modulation and gated residuals, and the fused RMSNorm + RoPE kernels. Each params struct
// matches its MSL counterpart field for field; early returns follow the CUDA launchers.

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

static const MTLSize kNormRowGroup = {256, 1, 1};
static const MTLSize kNormSimdGroup = {32, 1, 1};
static const MTLSize kNormFourSimdGroups = {128, 1, 1};

static MTLSize dk_norm_rows(int64_t rows) { return MTLSizeMake((NSUInteger)rows, 1, 1); }

// ---------------------------------------------------------------------------------------------
// RMSNorm and LayerNorm
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t dim;
    float eps;
    int32_t add_one;
    int32_t has_w;
} DkNormRmsParams;

static void dk_norm_rms(const char* fn, const void* x, const void* w, void* out, int64_t rows, int64_t dim,
                        float eps, int add_one, void* stream) {
    if (rows <= 0) {
        return;
    }
    DkNormRmsParams p = {dim, eps, add_one, w != NULL};
    const void* ptrs[3] = {x, w, out};
    dk_k_launch(fn, stream, ptrs, 3, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup, 0);
}

void dk_rms_norm_bf16(const void* x, const void* w_bf16, void* out, int64_t rows, int64_t dim, float eps,
                      int add_one, void* stream) {
    dk_norm_rms("dk_rms_norm_bf16", x, w_bf16, out, rows, dim, eps, add_one, stream);
}

void dk_rms_norm_f16(const void* x, const void* w_f16, void* out, int64_t rows, int64_t dim, float eps, int add_one,
                     void* stream) {
    dk_norm_rms("dk_rms_norm_f16", x, w_f16, out, rows, dim, eps, add_one, stream);
}

typedef struct {
    int64_t dim;
    float eps;
    int32_t has_w;
    int32_t has_b;
} DkNormLayerParams;

static void dk_norm_layer(const char* fn, const void* x, const void* w, const void* b, void* out, int64_t rows,
                          int64_t dim, float eps, void* stream) {
    if (rows <= 0) {
        return;
    }
    DkNormLayerParams p = {dim, eps, w != NULL, b != NULL};
    const void* ptrs[4] = {x, w, b, out};
    dk_k_launch(fn, stream, ptrs, 4, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup, 0);
}

void dk_layer_norm_bf16(const void* x, const void* w_bf16, const void* b_bf16, void* out, int64_t rows, int64_t dim,
                        float eps, void* stream) {
    dk_norm_layer("dk_layer_norm_bf16", x, w_bf16, b_bf16, out, rows, dim, eps, stream);
}

void dk_layer_norm_f16(const void* x, const void* w_f16, const void* b_f16, void* out, int64_t rows, int64_t dim,
                       float eps, void* stream) {
    dk_norm_layer("dk_layer_norm_f16", x, w_f16, b_f16, out, rows, dim, eps, stream);
}

void dk_layer_norm_f32(const float* x, const float* w, const float* b, float* out, int64_t rows, int64_t dim,
                       float eps, void* stream) {
    dk_norm_layer("dk_layer_norm_f32", x, w, b, out, rows, dim, eps, stream);
}

// ---------------------------------------------------------------------------------------------
// AdaLN modulation and gated residuals
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t dim;
    float eps;
    int32_t has_w;
    int32_t out_is_f32;
} DkNormRmsAdalnSegParams;

void dk_rms_adaln_segmented_bf16(const void* x, const void* norm_w_bf16, const float* shift_table,
                                 const float* scale_table, const int32_t* seg_ids, void* out, int64_t rows,
                                 int64_t dim, float eps, int out_is_f32, void* stream) {
    if (rows <= 0) {
        return;
    }
    DkNormRmsAdalnSegParams p = {dim, eps, norm_w_bf16 != NULL, out_is_f32 != 0};
    const void* ptrs[6] = {x, norm_w_bf16, shift_table, scale_table, seg_ids, out};
    dk_k_launch("dk_rms_adaln_segmented_bf16", stream, ptrs, 6, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup,
                0);
}

typedef struct {
    int64_t shift_b_stride;
    int64_t shift_s_stride;
    int64_t scale_b_stride;
    int64_t scale_s_stride;
    int32_t mod_s;
    int32_t s_count;
    int32_t dim;
    float eps;
    int32_t has_w;
    int32_t has_b;
    int32_t has_shift;
    int32_t has_scale;
    int32_t has_base_shift;
    int32_t has_base_scale;
} DkNormLnAdalnParams;

void dk_layernorm_adaln_bf16(const void* x_bf16, const void* norm_w_bf16, const void* norm_b_bf16,
                             const void* shift_bf16, int64_t shift_b_stride, int64_t shift_s_stride,
                             const void* scale_bf16, int64_t scale_b_stride, int64_t scale_s_stride,
                             const void* base_shift_bf16, const void* base_scale_bf16, int mod_s, void* out_bf16,
                             int b_count, int s_count, int dim, float eps, void* stream) {
    const int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) {
        return;
    }
    DkNormLnAdalnParams p = {shift_b_stride,
                             shift_s_stride,
                             scale_b_stride,
                             scale_s_stride,
                             mod_s,
                             s_count,
                             dim,
                             eps,
                             norm_w_bf16 != NULL,
                             norm_b_bf16 != NULL,
                             shift_bf16 != NULL,
                             scale_bf16 != NULL,
                             base_shift_bf16 != NULL,
                             base_scale_bf16 != NULL};
    const void* ptrs[8] = {x_bf16,     norm_w_bf16,     norm_b_bf16,     shift_bf16,
                           scale_bf16, base_shift_bf16, base_scale_bf16, out_bf16};
    dk_k_launch("dk_layernorm_adaln_bf16", stream, ptrs, 8, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup, 0);
}

typedef struct {
    int64_t branch_b_stride;
    int64_t branch_s_stride;
    int64_t gate_b_stride;
    int64_t gate_s_stride;
    uint64_t total;
    int32_t mod_s;
    int32_t s_count;
    int32_t dim;
    int32_t has_gate;
    int32_t has_base_gate;
} DkNormGatedAdalnParams;

void dk_gated_residual_adaln_bf16(void* x_bf16, const void* branch_bf16, int64_t branch_b_stride,
                                  int64_t branch_s_stride, const void* gate_bf16, int64_t gate_b_stride,
                                  int64_t gate_s_stride, const void* base_gate_bf16, int mod_s, int b_count,
                                  int s_count, int dim, void* stream) {
    const int64_t total = (int64_t)b_count * s_count * dim;
    if (total <= 0) {
        return;
    }
    DkNormGatedAdalnParams p = {branch_b_stride, branch_s_stride, gate_b_stride,     gate_s_stride,
                                (uint64_t)total, mod_s,           s_count,           dim,
                                gate_bf16 != NULL, base_gate_bf16 != NULL};
    const void* ptrs[4] = {x_bf16, branch_bf16, gate_bf16, base_gate_bf16};
    dk_k_linear("dk_gated_residual_adaln_bf16", stream, ptrs, 4, &p, sizeof(p), p.total);
}

typedef struct {
    int64_t scale_b_stride;
    int32_t s_count;
    int32_t dim;
    float eps;
    int32_t has_w;
    int32_t has_scale;
} DkNormRmsModParams;

void dk_rms_modulate_bf16(const void* x_bf16, const void* rms_w_bf16, const void* scale_bf16, int64_t scale_b_stride,
                          void* out_bf16, int b_count, int s_count, int dim, float eps, void* stream) {
    const int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) {
        return;
    }
    DkNormRmsModParams p = {scale_b_stride, s_count, dim, eps, rms_w_bf16 != NULL, scale_bf16 != NULL};
    const void* ptrs[4] = {x_bf16, rms_w_bf16, scale_bf16, out_bf16};
    dk_k_launch("dk_rms_modulate_bf16", stream, ptrs, 4, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup, 0);
}

typedef struct {
    int64_t gate_b_stride;
    int32_t s_count;
    int32_t dim;
    float eps;
    int32_t has_w;
    int32_t has_gate;
} DkNormRmsTanhParams;

void dk_rms_tanh_gated_residual_bf16(void* x_bf16, const void* branch_bf16, const void* rms_w_bf16,
                                     const void* gate_bf16, int64_t gate_b_stride, int b_count, int s_count, int dim,
                                     float eps, void* stream) {
    const int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) {
        return;
    }
    DkNormRmsTanhParams p = {gate_b_stride, s_count, dim, eps, rms_w_bf16 != NULL, gate_bf16 != NULL};
    const void* ptrs[4] = {x_bf16, branch_bf16, rms_w_bf16, gate_bf16};
    dk_k_launch("dk_rms_tanh_gated_residual_bf16", stream, ptrs, 4, &p, sizeof(p), dk_norm_rows(rows),
                kNormRowGroup, 0);
}

typedef struct {
    int64_t gate_b_stride;
    int64_t scale_b_stride;
    int32_t s_count;
    int32_t dim;
    float eps;
    int32_t has_res_w;
    int32_t has_gate;
    int32_t has_mod_w;
    int32_t has_scale;
} DkNormTanhResidModParams;

void dk_rms_tanh_resid_rms_modulate_bf16(void* x_bf16, const void* branch_bf16, const void* res_rms_w_bf16,
                                         const void* gate_bf16, int64_t gate_b_stride, const void* mod_rms_w_bf16,
                                         const void* scale_bf16, int64_t scale_b_stride, void* mod_out_bf16,
                                         int b_count, int s_count, int dim, float eps, void* stream) {
    const int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) {
        return;
    }
    DkNormTanhResidModParams p = {gate_b_stride,         scale_b_stride,    s_count,
                                  dim,                   eps,               res_rms_w_bf16 != NULL,
                                  gate_bf16 != NULL,     mod_rms_w_bf16 != NULL, scale_bf16 != NULL};
    const void* ptrs[7] = {x_bf16, branch_bf16, res_rms_w_bf16, gate_bf16, mod_rms_w_bf16, scale_bf16, mod_out_bf16};
    dk_k_launch("dk_rms_tanh_resid_rms_modulate_bf16", stream, ptrs, 7, &p, sizeof(p), dk_norm_rows(rows),
                kNormRowGroup, 0);
}

typedef struct {
    int32_t c;
    int32_t apply_silu;
} DkNormWanRmsParams;

void dk_wan_rms_norm_nthwc_bf16(const void* x_bf16, const float* gamma_f32, void* out_bf16, int64_t rows, int c,
                                int apply_silu, void* stream) {
    if (rows <= 0 || c <= 0) {
        return;
    }
    DkNormWanRmsParams p = {c, apply_silu};
    const void* ptrs[3] = {x_bf16, gamma_f32, out_bf16};
    dk_k_launch("dk_wan_rms_norm_nthwc_bf16", stream, ptrs, 3, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup, 0);
}

typedef struct {
    int32_t hw;
    int32_t c;
    int32_t num_groups;
    float eps;
    int32_t apply_silu;
    int32_t has_w;
    int32_t has_b;
    int32_t pair_terms;
} DkNormGroupParams;

void dk_groupnorm_silu_nhwc_bf16(const void* x_bf16, const float* w_f32, const float* b_f32, void* out_bf16, int n,
                                 int hw, int c, int num_groups, float eps, int apply_silu, void* stream) {
    const int total_groups = n * num_groups;
    if (total_groups <= 0 || hw <= 0 || c <= 0) {
        return;
    }
    // The CUDA kernel's BF16-pair path (same condition) sums each channel pair in FP32 first.
    const int c_per_g = c / num_groups;
    const int pair_terms = (c_per_g & 1) == 0 && (c & 1) == 0 &&
                           (((uintptr_t)x_bf16 | (uintptr_t)out_bf16) & 3u) == 0u &&
                           (int64_t)hw * (c_per_g >> 1) < (int64_t)INT_MAX;
    DkNormGroupParams p = {hw, c, num_groups, eps, apply_silu, w_f32 != NULL, b_f32 != NULL, pair_terms};
    const void* ptrs[4] = {x_bf16, w_f32, b_f32, out_bf16};
    dk_k_launch("dk_groupnorm_silu_nhwc_bf16", stream, ptrs, 4, &p, sizeof(p), dk_norm_rows(total_groups),
                kNormRowGroup, 0);
}

// ---------------------------------------------------------------------------------------------
// RMSNorm + RoPE
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t head_dim;
    int32_t split_pe;
} DkNormRopeHeadParams;

void dk_rope_per_head_bf16(void* x, const float* cos_table, const float* sin_table, int64_t rows, int heads,
                           int head_dim, int split_pe, void* stream) {
    const int64_t total_pairs = rows * (int64_t)heads * (head_dim / 2);
    if (total_pairs <= 0) {
        return;
    }
    DkNormRopeHeadParams p = {(uint64_t)total_pairs, head_dim, split_pe};
    const void* ptrs[3] = {x, cos_table, sin_table};
    dk_k_linear("dk_rope_per_head_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    int64_t q_stride_s;
    int64_t k_stride_s;
    int32_t h_q;
    int32_t h_k;
    int32_t head_dim;
    int32_t rot_dim;
    float eps;
    int32_t add_one;
    int32_t has_qw;
    int32_t has_kw;
    int32_t has_rope;
} DkNormQkSplitParams;

static void dk_norm_qk_split(const char* fn, void* q_base, int64_t q_stride_s, void* k_base, int64_t k_stride_s,
                             const void* q_norm_w, const void* k_norm_w, const float* cos_table,
                             const float* sin_table, int64_t seq_len, int h_q, int h_k, int head_dim, int rot_dim,
                             float eps, int add_one, void* stream) {
    if (seq_len <= 0 || h_q + h_k <= 0) {
        return;
    }
    DkNormQkSplitParams p = {q_stride_s, k_stride_s, h_q,       h_k,       head_dim, rot_dim,
                             eps,        add_one,    q_norm_w != NULL, k_norm_w != NULL,
                             cos_table != NULL && sin_table != NULL};
    const void* ptrs[6] = {q_base, k_base, q_norm_w, k_norm_w, cos_table, sin_table};
    // The normalized head is staged as FP32 in threadgroup memory.
    const NSUInteger staged = (NSUInteger)(head_dim > 0 ? head_dim : 1) * sizeof(float);
    dk_k_launch(fn, stream, ptrs, 6, &p, sizeof(p), MTLSizeMake((NSUInteger)seq_len, (NSUInteger)(h_q + h_k), 1),
                kNormSimdGroup, staged);
}

void dk_qk_rms_rope_split_half_bf16(void* q_base, int64_t q_stride_s, void* k_base, int64_t k_stride_s,
                                    const void* q_norm_w, const void* k_norm_w, const float* cos_table,
                                    const float* sin_table, int64_t seq_len, int h_q, int h_k, int head_dim,
                                    int rot_dim, float eps, int add_one, void* stream) {
    dk_norm_qk_split("dk_qk_rms_rope_split_half_bf16", q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w,
                     cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream);
}

void dk_qk_rms_rope_split_half_f16(void* q_base, int64_t q_stride_s, void* k_base, int64_t k_stride_s,
                                   const void* q_norm_w, const void* k_norm_w, const float* cos_table,
                                   const float* sin_table, int64_t seq_len, int h_q, int h_k, int head_dim,
                                   int rot_dim, float eps, int add_one, void* stream) {
    dk_norm_qk_split("dk_qk_rms_rope_split_half_f16", q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w,
                     cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream);
}

void dk_qk_rms_rope_split_half_f32(void* q_base, int64_t q_stride_s, void* k_base, int64_t k_stride_s,
                                   const void* q_norm_w, const void* k_norm_w, const float* cos_table,
                                   const float* sin_table, int64_t seq_len, int h_q, int h_k, int head_dim,
                                   int rot_dim, float eps, int add_one, void* stream) {
    dk_norm_qk_split("dk_qk_rms_rope_split_half_f32", q_base, q_stride_s, k_base, k_stride_s, q_norm_w, k_norm_w,
                     cos_table, sin_table, seq_len, h_q, h_k, head_dim, rot_dim, eps, add_one, stream);
}

typedef struct {
    int64_t src_stride;
    int64_t dim;
    int32_t heads;
    int32_t head_dim;
    float eps;
    int32_t has_w;
    int32_t has_rope;
} DkNormStridedRopeParams;

void dk_strided_rms_split_rope_bf16(const void* src, int64_t src_stride, const void* rms_w_bf16,
                                    const float* cos_table, const float* sin_table, void* dst, int64_t rows,
                                    int64_t dim, int heads, int head_dim, float eps, void* stream) {
    if (rows <= 0 || dim <= 0) {
        return;
    }
    DkNormStridedRopeParams p = {src_stride, dim, heads, head_dim, eps, rms_w_bf16 != NULL,
                                 cos_table != NULL && sin_table != NULL};
    const void* ptrs[5] = {src, rms_w_bf16, cos_table, sin_table, dst};
    dk_k_launch("dk_strided_rms_split_rope_bf16", stream, ptrs, 5, &p, sizeof(p), dk_norm_rows(rows), kNormRowGroup,
                0);
}

typedef struct {
    int64_t src_b_stride;
    int64_t src_s_stride;
    int64_t dst_b_stride;
    int64_t dst_s_stride;
    int32_t freqs_b;
    int32_t rot_pairs;
    int32_t s_count;
    int32_t heads;
    int32_t head_dim;
    int32_t do_full_rms;
    float eps;
    int32_t has_w;
    int32_t has_freqs;
} DkNormRope2x2Params;

// norm_mode 1 normalizes each head, 2 the whole row, anything else applies only the rotation.
void dk_rms_rope_2x2_strided_bf16(const void* src_bf16, int64_t src_b_stride, int64_t src_s_stride,
                                  const void* rms_w_bf16, const float* freqs_2x2, int freqs_b, int rot_pairs,
                                  void* dst_bf16, int64_t dst_b_stride, int64_t dst_s_stride, int b_count,
                                  int s_count, int heads, int head_dim, int norm_mode, float eps, void* stream) {
    const int rows = b_count * s_count;
    if (rows <= 0 || heads <= 0 || head_dim <= 0) {
        return;
    }
    DkNormRope2x2Params p = {src_b_stride, src_s_stride, dst_b_stride, dst_s_stride, freqs_b,
                             rot_pairs,    s_count,      heads,        head_dim,     norm_mode == 2,
                             eps,          rms_w_bf16 != NULL,          freqs_2x2 != NULL};
    const void* ptrs[4] = {src_bf16, rms_w_bf16, freqs_2x2, dst_bf16};
    if (norm_mode == 1) {
        dk_k_launch("dk_rms_rope_2x2_strided_bf16_per_head", stream, ptrs, 4, &p, sizeof(p),
                    MTLSizeMake((NSUInteger)rows, (NSUInteger)heads, 1), kNormSimdGroup, 0);
    } else {
        dk_k_launch("dk_rms_rope_2x2_strided_bf16_full", stream, ptrs, 4, &p, sizeof(p), dk_norm_rows(rows),
                    kNormRowGroup, 0);
    }
}

typedef struct {
    int64_t qkv_b_stride;
    int64_t qkv_s_stride;
    int32_t k_elem_offset;
    int32_t freqs_b;
    int32_t rot_pairs;
    int32_t s_count;
    int32_t n_q_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    float eps;
    int32_t has_k_compact;
    int32_t has_qw;
    int32_t has_kw;
    int32_t has_freqs;
} DkNormQkInplaceParams;

void dk_fused_qk_rms_rope_2x2_inplace_bf16(void* qkv_bf16, int64_t qkv_b_stride, int64_t qkv_s_stride,
                                           int k_elem_offset, void* k_compact_out_bf16, const void* q_rms_w_bf16,
                                           const void* k_rms_w_bf16, const float* freqs_2x2, int freqs_b,
                                           int rot_pairs, int b_count, int s_count, int n_q_heads, int n_kv_heads,
                                           int head_dim, float eps, void* stream) {
    const int rows = b_count * s_count;
    const int total_qk = n_q_heads + n_kv_heads;
    if (rows <= 0 || total_qk <= 0 || head_dim <= 0) {
        return;
    }
    DkNormQkInplaceParams p = {qkv_b_stride,
                               qkv_s_stride,
                               k_elem_offset,
                               freqs_b,
                               rot_pairs,
                               s_count,
                               n_q_heads,
                               n_kv_heads,
                               head_dim,
                               eps,
                               k_compact_out_bf16 != NULL,
                               q_rms_w_bf16 != NULL,
                               k_rms_w_bf16 != NULL,
                               freqs_2x2 != NULL};
    const void* ptrs[5] = {qkv_bf16, k_compact_out_bf16, q_rms_w_bf16, k_rms_w_bf16, freqs_2x2};
    dk_k_launch("dk_fused_qk_rms_rope_2x2_inplace_bf16", stream, ptrs, 5, &p, sizeof(p),
                MTLSizeMake((NSUInteger)rows, (NSUInteger)((total_qk + 3) / 4), 1), kNormFourSimdGroups, 0);
}

typedef struct {
    int64_t txt_b_stride;
    int64_t txt_s_stride;
    int64_t img_b_stride;
    int64_t img_s_stride;
    int64_t joint_b_stride;
    int32_t freqs_b;
    int32_t rot_pairs;
    int32_t s_txt;
    int32_t s_img;
    int32_t num_heads;
    int32_t head_dim;
    float eps;
    int32_t has_txt_q_w;
    int32_t has_txt_k_w;
    int32_t has_pe_txt;
    int32_t has_img_q_w;
    int32_t has_img_k_w;
    int32_t has_pe_img;
} DkNormJointPackParams;

void dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(
    const void* txt_qkv_bf16, int64_t txt_b_stride, int64_t txt_s_stride, const void* txt_q_w_bf16,
    const void* txt_k_w_bf16, const float* pe_txt, const void* img_qkv_bf16, int64_t img_b_stride,
    int64_t img_s_stride, const void* img_q_w_bf16, const void* img_k_w_bf16, const float* pe_img, int freqs_b,
    int rot_pairs, void* joint_q_bf16, void* joint_k_bf16, void* joint_v_bf16, int64_t joint_b_stride, int b_count,
    int s_txt, int s_img, int num_heads, int head_dim, float eps, void* stream) {
    const int rows = b_count * (s_txt + s_img);
    if (rows <= 0 || num_heads <= 0 || head_dim <= 0) {
        return;
    }
    DkNormJointPackParams p = {txt_b_stride,
                               txt_s_stride,
                               img_b_stride,
                               img_s_stride,
                               joint_b_stride,
                               freqs_b,
                               rot_pairs,
                               s_txt,
                               s_img,
                               num_heads,
                               head_dim,
                               eps,
                               txt_q_w_bf16 != NULL,
                               txt_k_w_bf16 != NULL,
                               pe_txt != NULL,
                               img_q_w_bf16 != NULL,
                               img_k_w_bf16 != NULL,
                               pe_img != NULL};
    const void* ptrs[11] = {txt_qkv_bf16, txt_q_w_bf16, txt_k_w_bf16, pe_txt,       img_qkv_bf16, img_q_w_bf16,
                            img_k_w_bf16, pe_img,       joint_q_bf16, joint_k_bf16, joint_v_bf16};
    dk_k_launch("dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16", stream, ptrs, 11, &p, sizeof(p),
                MTLSizeMake((NSUInteger)rows, (NSUInteger)((3 * num_heads + 3) / 4), 1), kNormFourSimdGroups, 0);
}
