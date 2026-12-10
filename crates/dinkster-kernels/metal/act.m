// Metal launchers for the elementwise kernels in `act.metal`: activations, residual and gate
// epilogues, scaling, transposes, concatenation and row softmax. Early returns and dtype codes
// follow the CUDA entry points of the same names.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

// Storage dtype codes of `common.metal`.
enum { ACT_DT_F32 = 0, ACT_DT_F16 = 1, ACT_DT_BF16 = 2 };

// ---------------------------------------------------------------------------------------------
// Unary activations
// ---------------------------------------------------------------------------------------------

void dk_silu_f32(const float* x, float* y, int64_t n, void* stream) {
    dk_k_unary("dk_silu_f32", x, y, n, stream);
}

void dk_silu_bf16(const void* x, void* y, int64_t n, void* stream) {
    dk_k_unary("dk_silu_bf16", x, y, n, stream);
}

void dk_gelu_tanh_bf16(const void* x, void* y, int64_t n, void* stream) {
    dk_k_unary("dk_gelu_tanh_bf16", x, y, n, stream);
}

void dk_gelu_tanh_f16(const void* x, void* y, int64_t n, void* stream) {
    dk_k_unary("dk_gelu_tanh_f16", x, y, n, stream);
}

void dk_relu_bf16(const void* x_bf16, void* out_bf16, int64_t n, void* stream) {
    dk_k_unary("dk_relu_bf16", x_bf16, out_bf16, n, stream);
}

void dk_gelu_exact_bf16(const void* x_bf16, void* out_bf16, int64_t n, void* stream) {
    dk_k_unary("dk_gelu_exact_bf16", x_bf16, out_bf16, n, stream);
}

void dk_quick_gelu_bf16(const void* x_bf16, void* out_bf16, int64_t n, void* stream) {
    dk_k_unary("dk_quick_gelu_bf16", x_bf16, out_bf16, n, stream);
}

typedef struct {
    uint64_t n;
    int32_t act_mode;
} ActVisionParams;

void dk_vision_act_f32(const float* x, float* out, int64_t n, int act_mode, void* stream) {
    if (n <= 0) {
        return;
    }
    ActVisionParams p = {(uint64_t)n, act_mode};
    const void* ptrs[2] = {x, out};
    dk_k_linear("dk_vision_act_f32", stream, ptrs, 2, &p, sizeof(p), p.n);
}

// ---------------------------------------------------------------------------------------------
// Gated activations
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int64_t half_dim;
} ActSwigluParams;

static void act_swiglu(const char* fn, const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    const int64_t total = rows * half_dim;
    if (total <= 0) {
        return;
    }
    ActSwigluParams p = {(uint64_t)total, half_dim};
    const void* ptrs[2] = {x, out};
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p.total);
}

void dk_swiglu_bf16(const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    act_swiglu("dk_swiglu_bf16", x, out, rows, half_dim, stream);
}

void dk_swiglu_f16(const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    act_swiglu("dk_swiglu_f16", x, out, rows, half_dim, stream);
}

typedef struct {
    uint64_t total;
    int32_t dim;
    int32_t act_mode;
} ActGegluParams;

static void act_geglu(const char* fn, const void* in, void* out, int64_t rows, int dim, int act_mode,
                      void* stream) {
    const int64_t total = rows * (int64_t)dim;
    if (total <= 0) {
        return;
    }
    ActGegluParams p = {(uint64_t)total, dim, act_mode};
    const void* ptrs[2] = {in, out};
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p.total);
}

void dk_geglu_bf16(const void* proj_bf16, void* out_bf16, int64_t rows, int dim, void* stream) {
    // Device pointers are buffer contents addresses, so host alignment is device alignment.
    const int vec = dim % 8 == 0 && (((uintptr_t)proj_bf16 | (uintptr_t)out_bf16) & 15) == 0 &&
                    rows * (int64_t)dim / 4 <= UINT32_MAX;
    if (vec && rows > 0) {
        ActGegluParams p = {(uint64_t)(rows * (int64_t)dim), dim, 0};
        const void* ptrs[2] = {proj_bf16, out_bf16};
        dk_k_linear("dk_geglu_bf16_v8", stream, ptrs, 2, &p, sizeof(p), p.total / 8);
        return;
    }
    act_geglu("dk_geglu_bf16", proj_bf16, out_bf16, rows, dim, 0, stream);
}

void dk_geglu_split_bf16(const void* wi0_wi1_bf16, void* out_bf16, int64_t rows, int ff_dim, int act_mode,
                         void* stream) {
    act_geglu("dk_geglu_split_bf16", wi0_wi1_bf16, out_bf16, rows, ff_dim, act_mode, stream);
}

typedef struct {
    int64_t src_row_stride;
    int64_t dst_row_stride;
    uint64_t total;
    int32_t hidden;
    int32_t act_type;
} ActFluxMlpParams;

void dk_flux_mlp_act_strided_bf16(const void* src_bf16, int64_t src_row_stride, void* dst_bf16,
                                  int64_t dst_row_stride, int64_t rows, int mlp_hidden_dim, int act_type,
                                  void* stream) {
    const int64_t total = rows * mlp_hidden_dim;
    if (total <= 0) {
        return;
    }
    ActFluxMlpParams p = {src_row_stride, dst_row_stride, (uint64_t)total, mlp_hidden_dim, act_type};
    const void* ptrs[2] = {src_bf16, dst_bf16};
    if ((mlp_hidden_dim | src_row_stride | dst_row_stride) % 8 == 0 &&
        (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15) == 0 && p.total / 8 <= UINT32_MAX) {
        dk_k_linear("dk_flux_mlp_act_strided_bf16_v8", stream, ptrs, 2, &p, sizeof(p), p.total / 8);
        return;
    }
    dk_k_linear("dk_flux_mlp_act_strided_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// Residual adds and gates
// ---------------------------------------------------------------------------------------------

static void act_add_inplace(const char* fn, void* dst, const void* src, int64_t n, void* stream) {
    if (n <= 0) {
        return;
    }
    const uint64_t p = (uint64_t)n;
    const void* ptrs[2] = {dst, src};
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p);
}

void dk_add_inplace_bf16(void* dst, const void* src, int64_t n, void* stream) {
    act_add_inplace("dk_add_inplace_bf16", dst, src, n, stream);
}

void dk_add_inplace_f16(void* dst, const void* src, int64_t n, void* stream) {
    act_add_inplace("dk_add_inplace_f16", dst, src, n, stream);
}

void dk_add_inplace_f32(float* dst, const float* src, int64_t n, void* stream) {
    act_add_inplace("dk_add_inplace_f32", dst, src, n, stream);
}

typedef struct {
    uint64_t total;
    int64_t dim;
} ActRowsDimParams;

void dk_gated_residual_segmented_bf16(void* x, const void* branch, const float* gate_table, const int32_t* seg_ids,
                                      int64_t rows, int64_t dim, void* stream) {
    const int64_t total = rows * dim;
    if (total <= 0) {
        return;
    }
    ActRowsDimParams p = {(uint64_t)total, dim};
    const void* ptrs[4] = {x, branch, gate_table, seg_ids};
    dk_k_linear("dk_gated_residual_segmented_bf16", stream, ptrs, 4, &p, sizeof(p), p.total);
}

void dk_uniform_gated_residual_bf16(void* x, const void* branch, const void* gate_bf16, int64_t rows, int64_t dim,
                                    void* stream) {
    const int64_t total = rows * dim;
    if (total <= 0) {
        return;
    }
    ActRowsDimParams p = {(uint64_t)total, dim};
    const void* ptrs[3] = {x, branch, gate_bf16};
    dk_k_linear("dk_uniform_gated_residual_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

void dk_scaled_residual_f16(void* x, const void* branch, const float* scale, int64_t rows, int64_t dim,
                            void* stream) {
    const int64_t total = rows * dim;
    if (total <= 0) {
        return;
    }
    ActRowsDimParams p = {(uint64_t)total, dim};
    const void* ptrs[3] = {x, branch, scale};
    dk_k_linear("dk_scaled_residual_f16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int64_t dim;
    int32_t has_seg_ids;
} ActScaleShiftParams;

void dk_scale_shift_segmented_bf16(const void* x, const float* shift_table, const float* scale_table,
                                   const int32_t* seg_ids, void* out, int64_t rows, int64_t dim, void* stream) {
    const int64_t total = rows * dim;
    if (total <= 0) {
        return;
    }
    ActScaleShiftParams p = {(uint64_t)total, dim, seg_ids != NULL};
    const void* ptrs[5] = {x, shift_table, scale_table, seg_ids, out};
    dk_k_linear("dk_scale_shift_segmented_bf16", stream, ptrs, 5, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t heads;
    int32_t head_dim;
} ActHeadGateParams;

void dk_apply_head_sigmoid_gate_bf16(void* out, const void* gate_logits, int64_t rows, int heads, int head_dim,
                                     void* stream) {
    const int64_t total = rows * (int64_t)heads * head_dim;
    if (total <= 0) {
        return;
    }
    ActHeadGateParams p = {(uint64_t)total, heads, head_dim};
    const void* ptrs[2] = {out, gate_logits};
    dk_k_linear("dk_apply_head_sigmoid_gate_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t cols;
    float resid_scale;
    int32_t has_bias;
    int32_t has_resid;
} ActBiasResidParams;

void dk_bias_add_residual_bf16(void* y_bf16, const float* bias_f32, const void* resid_bf16, int64_t rows, int cols,
                               float resid_scale, void* stream) {
    const int64_t total = rows * cols;
    if (total <= 0) {
        return;
    }
    ActBiasResidParams p = {(uint64_t)total, cols, resid_scale, bias_f32 != NULL, resid_bf16 != NULL};
    const void* ptrs[3] = {y_bf16, bias_f32, resid_bf16};
    // Device pointers are buffer contents addresses, so host alignment is device alignment.
    const int vec = cols % 8 == 0 && (((uintptr_t)y_bf16 | (uintptr_t)bias_f32 | (uintptr_t)resid_bf16) & 15) == 0 &&
                    total / 8 <= UINT32_MAX;
    dk_k_linear(vec ? "dk_bias_add_residual_bf16_v8" : "dk_bias_add_residual_bf16", stream, ptrs, 3, &p, sizeof(p),
                vec ? p.total / 8 : p.total);
}

// ---------------------------------------------------------------------------------------------
// Scaling
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t n;
    float scale;
} ActScaleParams;

void dk_scale_bf16(void* x_bf16, float scale, int64_t n, void* stream) {
    if (n <= 0) {
        return;
    }
    ActScaleParams p = {(uint64_t)n, scale};
    const void* ptrs[1] = {x_bf16};
    dk_k_linear("dk_scale_bf16", stream, ptrs, 1, &p, sizeof(p), p.n);
}

void dk_scaled_add_bf16(void* dst, const void* src, float scale, int64_t n, void* stream) {
    if (n <= 0 || scale == 0.0f) {
        return;
    }
    ActScaleParams p = {(uint64_t)n, scale};
    const void* ptrs[2] = {dst, src};
    dk_k_linear("dk_scaled_add_bf16", stream, ptrs, 2, &p, sizeof(p), p.n);
}

typedef struct {
    uint64_t n;
    uint32_t dtype;
} ActNegateParams;

// `dtype_code` uses this entry point's CUDA convention: 1 = BF16, 2 = FP16, anything else FP32.
void dk_negate_inplace_any(void* dst, int64_t n, int dtype_code, void* stream) {
    if (n <= 0) {
        return;
    }
    const uint32_t dt = dtype_code == 1 ? ACT_DT_BF16 : dtype_code == 2 ? ACT_DT_F16 : ACT_DT_F32;
    ActNegateParams p = {(uint64_t)n, dt};
    const void* ptrs[1] = {dst};
    dk_k_linear("dk_negate_inplace_any", stream, ptrs, 1, &p, sizeof(p), p.n);
}

typedef struct {
    uint64_t n;
    float scale;
    float lo;
    float hi;
} ActClampScaleParams;

void dk_clamp_scale_f32(float* x, float scale, float lo, float hi, int64_t n, void* stream) {
    if (n <= 0) {
        return;
    }
    ActClampScaleParams p = {(uint64_t)n, scale, lo, hi};
    const void* ptrs[1] = {x};
    dk_k_linear("dk_clamp_scale_f32", stream, ptrs, 1, &p, sizeof(p), p.n);
}

typedef struct {
    uint64_t total;
    int32_t s_tokens;
    int32_t rank_sum;
    int32_t num_adapters;
    int32_t mask_has_lane_dim;
    int32_t has_mask;
} ActLoraLanesParams;

void dk_scale_bypass_lora_lanes_bf16(void* mid_bf16, const float* d_hook_scales, const int32_t* adapter_ids,
                                     const float* spatial_mask, int b_lanes, int s_tokens, int rank_sum,
                                     int num_adapters, int mask_has_lane_dim, void* stream) {
    const int64_t total = (int64_t)b_lanes * s_tokens * rank_sum;
    if (total <= 0) {
        return;
    }
    ActLoraLanesParams p = {(uint64_t)total, s_tokens, rank_sum, num_adapters, mask_has_lane_dim,
                            spatial_mask != NULL};
    const void* ptrs[4] = {mid_bf16, d_hook_scales, adapter_ids, spatial_mask};
    dk_k_linear("dk_scale_bypass_lora_lanes_bf16", stream, ptrs, 4, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t pdd_steps;
    int32_t patch_dim;
    float w[8];
} ActPddParams;

// `host_weights8` is host memory read here; without it the first step passes through unchanged.
void dk_pdd_head_combine_f32(const float* raw_pdd, float* out_f32, int64_t rows, int pdd_steps, int patch_dim,
                             const float* host_weights8, void* stream) {
    const int64_t total = rows * patch_dim;
    if (total <= 0) {
        return;
    }
    ActPddParams p = {(uint64_t)total, pdd_steps, patch_dim, {0}};
    for (int i = 0; i < 8; ++i) {
        p.w[i] = host_weights8 != NULL ? host_weights8[i] : (i == 0 ? 1.0f : 0.0f);
    }
    const void* ptrs[2] = {raw_pdd, out_f32};
    dk_k_linear("dk_pdd_head_combine_f32", stream, ptrs, 2, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t c;
    int32_t l;
    int32_t is_log;
} ActSnakeParams;

void dk_snake_f32(const float* x, const float* alpha, const float* beta, float* out, int b, int c, int l,
                  int is_log, void* stream) {
    const int64_t total = (int64_t)b * c * l;
    if (total <= 0) {
        return;
    }
    ActSnakeParams p = {(uint64_t)total, c, l, is_log};
    const void* ptrs[4] = {x, alpha, beta, out};
    dk_k_linear("dk_snake_f32", stream, ptrs, 4, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// Layout: masking, concatenation, transposes, row softmax
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t s_len;
    int32_t dim;
} ActMaskedTailParams;

void dk_zero_masked_tail_bf16(void* x_bf16, const int32_t* valid_lens_dev, int b_count, int s_len, int dim,
                              void* stream) {
    const int64_t total = (int64_t)b_count * s_len * dim;
    if (total <= 0 || valid_lens_dev == NULL) {
        return;
    }
    ActMaskedTailParams p = {(uint64_t)total, s_len, dim};
    const void* ptrs[2] = {x_bf16, valid_lens_dev};
    dk_k_linear("dk_zero_masked_tail_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t c_a;
    int32_t c_b;
} ActConcatParams;

void dk_concat_last_dim_bf16(const void* a_bf16, int c_a, const void* b_bf16, int c_b, void* out_bf16, int64_t rows,
                             void* stream) {
    const int64_t total = rows * (c_a + c_b);
    if (total <= 0) {
        return;
    }
    ActConcatParams p = {(uint64_t)total, c_a, c_b};
    const void* ptrs[3] = {a_bf16, b_bf16, out_bf16};
    dk_k_linear("dk_concat_last_dim_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    int64_t rows;
    int64_t cols;
    uint64_t total;
    uint32_t src_dtype;
    uint32_t dst_dtype;
} ActTransposeParams;

// Dtype codes 0 = FP32 and 1 = FP16; every other code selects BF16, as in the CUDA launchers.
static uint32_t act_transpose_dtype(int code) {
    return code == 0 ? ACT_DT_F32 : code == 1 ? ACT_DT_F16 : ACT_DT_BF16;
}

static void act_transpose(const char* fn, const void* src, void* dst, int64_t rows, int64_t cols, uint32_t src_dtype,
                          uint32_t dst_dtype, void* stream) {
    const int64_t total = rows * cols;
    if (total <= 0) {
        return;
    }
    ActTransposeParams p = {rows, cols, (uint64_t)total, src_dtype, dst_dtype};
    const void* ptrs[2] = {src, dst};
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p.total);
}

void dk_transpose_to_f32(const void* src, float* dst, int64_t rows, int64_t cols, int dtype_code, void* stream) {
    act_transpose("dk_transpose_to_f32", src, dst, rows, cols, act_transpose_dtype(dtype_code), ACT_DT_F32, stream);
}

void dk_transpose_to_bf16(const void* src, void* dst, int64_t rows, int64_t cols, int dtype_code, void* stream) {
    act_transpose("dk_transpose_to_bf16", src, dst, rows, cols, act_transpose_dtype(dtype_code), ACT_DT_BF16,
                  stream);
}

void dk_transpose_from_bf16(const void* src_bf16, void* dst, int64_t rows, int64_t cols, int out_dtype_code,
                            void* stream) {
    act_transpose("dk_transpose_from_bf16", src_bf16, dst, rows, cols, ACT_DT_BF16,
                  act_transpose_dtype(out_dtype_code), stream);
}

void dk_softmax_rows_bf16(void* x_bf16, int rows, int cols, void* stream) {
    if (rows <= 0 || cols <= 0) {
        return;
    }
    const int32_t p = cols;
    const void* ptrs[1] = {x_bf16};
    dk_k_launch("dk_softmax_rows_bf16", stream, ptrs, 1, &p, sizeof(p), MTLSizeMake((NSUInteger)rows, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}
