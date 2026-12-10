// Metal launchers for the INT8 ConvRot, NVFP4 and W4A8 entry points (kernels in `lowbit.metal`
// and `lowbit_fp4.metal`). Each one keeps the CUDA launcher's early returns, path selection and
// status codes; params structs mirror their MSL counterparts field for field.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dk_kernels_launch.h"

// Threadgroup memory a kernel may stage into: 32 KiB on every Apple GPU, less a margin for the
// kernels' static threadgroup arrays.
#define LOWBIT_STAGE_MAX_BYTES (32768 - 1024)

static NSUInteger lowbit_groups(int64_t items, int64_t per_group) {
    int64_t g = (items + per_group - 1) / per_group;
    return (NSUInteger)(g > 65536 ? 65536 : g);
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot row quantizers
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t k;
    uint64_t sr_seed;
    float rms_eps;
    uint32_t dtype;
    int32_t act_mode;
    int32_t rot;
    int32_t has_rms_w;
    int32_t src_f32;
    int32_t round_rot;
    int32_t scale_div;
    int32_t cap_f16;
} LowbitRowQuantParams;

// The CUDA launchers rotate 256-groups with one warp per group up to K = 28672 (512 threads past
// K = 14336); every other shape runs the 256-thread fallback, which rotates only 64-groups.
static NSUInteger lowbit_row_quant_path(LowbitRowQuantParams* p, int64_t k, int group_size) {
    if (group_size == 256 && k % 256 == 0 && k <= 28672) {
        p->rot = 256;
        return k <= 14336 ? 256 : 512;
    }
    p->rot = group_size == 64 ? 64 : 0;
    return 256;
}

static void lowbit_hadamard_quant(const void* x, const void* rms_w, int8_t* q_out, float* row_scales, int64_t M,
                                  int64_t K, int group_size, int act_mode, float rms_eps, uint32_t dtype,
                                  void* stream) {
    if (M <= 0) {
        return;
    }
    LowbitRowQuantParams p = {K, 0, rms_eps, dtype, act_mode, 0, rms_w != NULL, 0, 0, 0, 0};
    const NSUInteger threads = lowbit_row_quant_path(&p, K, group_size);
    p.scale_div = p.rot != 256;
    const void* ptrs[4] = {x, rms_w, q_out, row_scales};
    dk_k_launch("dk_hadamard_quant_int8", stream, ptrs, 4, &p, sizeof(p), MTLSizeMake((NSUInteger)M, 1, 1),
                MTLSizeMake(threads, 1, 1), 0);
}

void dk_hadamard_quant_int8_bf16(const void* x_bf16, const void* rms_w_bf16, int8_t* q_out, float* row_scales,
                                 int64_t M, int64_t K, int group_size, int act_mode, float rms_eps, void* stream) {
    lowbit_hadamard_quant(x_bf16, rms_w_bf16, q_out, row_scales, M, K, group_size, act_mode, rms_eps, 2, stream);
}

void dk_hadamard_quant_int8_f16(const void* x_f16, const void* rms_w_f16, int8_t* q_out, float* row_scales,
                                int64_t M, int64_t K, int group_size, int act_mode, float rms_eps, void* stream) {
    lowbit_hadamard_quant(x_f16, rms_w_f16, q_out, row_scales, M, K, group_size, act_mode, rms_eps, 1, stream);
}

void dk_rotate_quant_f32_to_i8(const float* w_f32, int8_t* q_out, float* w_scales, int64_t N, int64_t K,
                               int group_size, uint64_t sr_seed, void* stream) {
    if (N <= 0) {
        return;
    }
    LowbitRowQuantParams p = {K, sr_seed, 0.0f, 1, 0, 0, 0, 1, 0, 0, 1};
    const NSUInteger threads = lowbit_row_quant_path(&p, K, group_size);
    p.round_rot = p.rot == 256;
    const void* ptrs[3] = {w_f32, q_out, w_scales};
    dk_k_launch("dk_rotate_quant_f32_to_i8", stream, ptrs, 3, &p, sizeof(p), MTLSizeMake((NSUInteger)N, 1, 1),
                MTLSizeMake(threads, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot dequantization, GEMM epilogue and embedding gather
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t n;
    int64_t k;
    int32_t group_size;
    int32_t w_scale_is_scalar;
} LowbitDequantRotParams;

void dk_dequant_convrot_i8_to_f32(const int8_t* q_weight, const float* w_scales, int w_scale_is_scalar,
                                  float* out_f32, int64_t N, int64_t K, int group_size, void* stream) {
    if (N <= 0) {
        return;
    }
    LowbitDequantRotParams p = {N, K, group_size, w_scale_is_scalar};
    const void* ptrs[3] = {q_weight, w_scales, out_f32};
    if (group_size == 256 && K % 256 == 0) {
        const int64_t items = N * (K / 256);
        if (items <= 0) {
            return;
        }
        dk_k_launch("dk_dequant_convrot_i8_to_f32_g256", stream, ptrs, 3, &p, sizeof(p),
                    MTLSizeMake(lowbit_groups(items, 8), 1, 1), MTLSizeMake(256, 1, 1), 0);
        return;
    }
    dk_k_launch("dk_dequant_convrot_i8_to_f32", stream, ptrs, 3, &p, sizeof(p), MTLSizeMake((NSUInteger)N, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}

typedef struct {
    int64_t m;
    int64_t n;
    uint64_t total;
    uint32_t dtype;
    int32_t mode;
    int32_t w_scale_is_scalar;
    int32_t has_bias;
} LowbitEpilogueParams;

static void lowbit_epilogue(const int32_t* c_i32, const float* row_scales, const float* w_scales,
                            int w_scale_is_scalar, const float* bias_f32, const void* residual,
                            const float* gate_or_scale, const int32_t* seg_ids, void* out, int64_t M, int64_t N,
                            int epilogue_mode, uint32_t dtype, void* stream) {
    const int64_t total = M * N;
    if (total <= 0) {
        return;
    }
    LowbitEpilogueParams p = {M, N, (uint64_t)total, dtype, epilogue_mode, w_scale_is_scalar, bias_f32 != NULL};
    const void* ptrs[8] = {c_i32, row_scales, w_scales, bias_f32, residual, gate_or_scale, seg_ids, out};
    dk_k_linear("dk_int8_dequant_epilogue", stream, ptrs, 8, &p, sizeof(p), p.total);
}

void dk_int8_dequant_epilogue_bf16(const int32_t* c_i32, const float* row_scales, const float* w_scales,
                                   int w_scale_is_scalar, const float* bias_f32, const void* residual,
                                   const float* gate_or_scale, const int32_t* seg_ids, void* out, int64_t M,
                                   int64_t N, int epilogue_mode, void* stream) {
    lowbit_epilogue(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out,
                    M, N, epilogue_mode, 2, stream);
}

void dk_int8_dequant_epilogue_f16(const int32_t* c_i32, const float* row_scales, const float* w_scales,
                                  int w_scale_is_scalar, const float* bias_f32, const void* residual,
                                  const float* gate_or_scale, const int32_t* seg_ids, void* out, int64_t M,
                                  int64_t N, int epilogue_mode, void* stream) {
    lowbit_epilogue(c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32, residual, gate_or_scale, seg_ids, out,
                    M, N, epilogue_mode, 1, stream);
}

typedef struct {
    int64_t dim;
    uint64_t total;
    int32_t w_scale_is_scalar;
} LowbitEmbedParams;

void dk_int8_embedding_gather_bf16(const int8_t* weight, const float* w_scales, int w_scale_is_scalar,
                                   const int64_t* token_ids, void* out_bf16, int64_t num_tokens, int64_t dim,
                                   void* stream) {
    const int64_t total = num_tokens * dim;
    if (total <= 0) {
        return;
    }
    LowbitEmbedParams p = {dim, (uint64_t)total, w_scale_is_scalar};
    const void* ptrs[4] = {weight, w_scales, token_ids, out_bf16};
    dk_k_linear("dk_int8_embedding_gather_bf16", stream, ptrs, 4, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot fused GEMV
// ---------------------------------------------------------------------------------------------

typedef struct {
    int32_t n;
    int32_t k;
    float act_eps;
    uint32_t in_dtype;
    uint32_t out_dtype;
    int32_t act;
    int32_t scale_per_col;
    int32_t has_bias;
    int32_t has_residual;
} LowbitConvrotGemvParams;

// Returns false for every shape the CUDA launcher rejects, and for K whose INT8 row does not fit
// in threadgroup memory.
bool dk_int8_gemv_convrot_fused(const void* input, int input_dtype_code, int act_code, const void* act_weight,
                                float act_eps, const void* weight, const void* weight_scales, const void* bias,
                                bool has_bias, void* output, int output_dtype_code, int64_t N, int64_t K,
                                int64_t weight_scale_size, const void* residual, void* stream) {
    if (N == 0 || K == 0) {
        return true;
    }
    if (N < 0 || K < 0 || N > INT_MAX || K > INT_MAX || K % 256 != 0 || ((uintptr_t)weight & 15) != 0) {
        return false;
    }
    if (weight_scale_size != 1 && weight_scale_size != N) {
        return false;
    }
    if (act_code < 0 || act_code > 4 || (act_code == 3 && act_weight == NULL)) {
        return false;
    }
    if (input_dtype_code < 0 || input_dtype_code > 2 || output_dtype_code < 0 || output_dtype_code > 2) {
        return false;
    }
    if (K > LOWBIT_STAGE_MAX_BYTES) {
        return false;
    }
    LowbitConvrotGemvParams p = {(int32_t)N,
                                 (int32_t)K,
                                 act_eps,
                                 (uint32_t)input_dtype_code,
                                 (uint32_t)output_dtype_code,
                                 act_code,
                                 weight_scale_size != 1,
                                 has_bias && bias != NULL,
                                 residual != NULL};
    const void* ptrs[7] = {input, act_weight, weight, weight_scales, bias, residual, output};
    int64_t groups = (N + 15) / 16;
    if (groups > 64) {
        groups = 64;
    }
    dk_k_launch("dk_int8_gemv_convrot_fused", stream, ptrs, 7, &p, sizeof(p), MTLSizeMake((NSUInteger)groups, 1, 1),
                MTLSizeMake(512, 1, 1), (NSUInteger)K);
    return true;
}

typedef struct {
    LowbitConvrotGemvParams g;
    uint64_t seed;
    int32_t stochastic;
} LowbitConvrot64QuantParams;

static void lowbit_convrot64_reject(const char* why) {
    fprintf(stderr, "launch_quantize_int8_rowwise_convrot64_kernel: %s\n", why);
    abort();
}

// Stops the process on the inputs the CUDA launcher throws for.
void launch_quantize_int8_rowwise_convrot64_kernel(const void* input, void* output, void* scales, int64_t num_rows,
                                                   int64_t num_cols, int group_size, int input_dtype_code,
                                                   bool stochastic, int act_code, uint64_t seed,
                                                   const void* act_weight, float act_eps, void* stream) {
    if (num_rows == 0 || num_cols == 0) {
        return;
    }
    if (group_size != 256) {
        lowbit_convrot64_reject("only group_size 256 is supported");
    }
    if (num_cols % 256 != 0) {
        lowbit_convrot64_reject("K must be divisible by 256");
    }
    if (num_rows < 0 || num_cols < 0 || num_cols > INT_MAX || num_rows > UINT32_MAX) {
        lowbit_convrot64_reject("unsupported shape");
    }
    if (act_code < 0 || act_code > 4) {
        lowbit_convrot64_reject("unsupported input activation code");
    }
    if (act_code == 3 && act_weight == NULL) {
        lowbit_convrot64_reject("rms_norm activation requires a weight");
    }
    if (input_dtype_code < 0 || input_dtype_code > 2) {
        lowbit_convrot64_reject("unsupported input dtype");
    }
    LowbitConvrot64QuantParams p = {{0, (int32_t)num_cols, act_eps, (uint32_t)input_dtype_code, 0, act_code, 0, 0, 0},
                                    seed,
                                    stochastic ? 1 : 0};
    const void* ptrs[4] = {input, act_weight, output, scales};
    dk_k_launch("dk_quantize_int8_rowwise_convrot64", stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)num_rows, 1, 1), MTLSizeMake(512, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// NVFP4
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t m_real;
    int64_t k;
    float rms_eps;
    uint32_t dtype;
    int32_t act_mode;
    int32_t has_rms_w;
    int32_t has_pre;
    int32_t has_smooth;
    int32_t has_act_out;
} LowbitNvfp4ActParams;

void dk_nvfp4_quant_act(const void* x, int dtype_code, int act_mode, const void* rms_w, float rms_eps,
                        const void* pre_quant_scale, const void* smooth_scale, void* x_act_out, uint8_t* q_fp4_out,
                        uint8_t* sfa_ue4m3_out, float* act_scale2_out, int64_t m_real, int64_t m_pad, int64_t k,
                        void* stream) {
    if (m_pad <= 0 || k <= 0 || (dtype_code != 1 && dtype_code != 2)) {
        return;
    }
    LowbitNvfp4ActParams p = {m_real,          k,
                              rms_eps,         (uint32_t)dtype_code,
                              act_mode,        rms_w != NULL,
                              pre_quant_scale != NULL, smooth_scale != NULL,
                              x_act_out != NULL};
    const void* ptrs[8] = {x, rms_w, pre_quant_scale, smooth_scale, x_act_out, q_fp4_out, sfa_ue4m3_out,
                           act_scale2_out};
    dk_k_launch("dk_nvfp4_quant_act", stream, ptrs, 8, &p, sizeof(p), MTLSizeMake((NSUInteger)m_pad, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}

typedef struct {
    int64_t row_offset;
    int64_t k;
    uint64_t total_blocks;
    uint32_t dtype;
} LowbitNvfp4DequantParams;

void dk_nvfp4_dequant_tile(const uint8_t* w_fp4, const uint8_t* sfb_ue4m3, const float* w_scale2, void* out_tile,
                           int dtype_code, int64_t row_offset, int64_t row_count, int64_t k, void* stream) {
    const int64_t total_blocks = row_count * (k >> 4);
    if (total_blocks <= 0 || (dtype_code != 1 && dtype_code != 2)) {
        return;
    }
    LowbitNvfp4DequantParams p = {row_offset, k, (uint64_t)total_blocks, (uint32_t)dtype_code};
    const void* ptrs[4] = {w_fp4, sfb_ue4m3, w_scale2, out_tile};
    dk_k_linear("dk_nvfp4_dequant_tile", stream, ptrs, 4, &p, sizeof(p), p.total_blocks);
}

typedef struct {
    int32_t n;
    int32_t k;
    float rms_eps;
    int32_t act_mode;
    int32_t staged;
    int32_t vec;
    int32_t has_rms_w;
    int32_t has_pre;
    int32_t has_smooth;
    int32_t has_act_out;
    int32_t has_bias;
    int32_t has_residual;
} LowbitNvfp4GemvParams;

// The CUDA kernel takes its two-blocks-per-step path when K % 32 == 0 and the weight rows are
// 16-byte aligned. Row n starts n * K / 2 bytes in, so with K % 32 == 0 that is the alignment of
// `w_fp4`; Metal buffers are page aligned, so the host address has the GPU address's alignment.
void dk_nvfp4_gemv_fused_bf16(const void* x_bf16, const void* rms_w_bf16, float rms_eps,
                              const void* pre_quant_scale_bf16, const void* smooth_scale_bf16, void* x_act_out_bf16,
                              const uint8_t* w_fp4, const uint8_t* sfb_ue4m3, const float* w_scale2,
                              const void* bias_bf16, const void* residual_bf16, void* out_bf16, int n, int k,
                              int act_mode, void* stream) {
    if (n <= 0 || k <= 0) {
        return;
    }
    const int staged = (int64_t)k * 2 <= LOWBIT_STAGE_MAX_BYTES;
    LowbitNvfp4GemvParams p = {n,
                               k,
                               rms_eps,
                               (act_mode >= 1 && act_mode <= 3) ? act_mode : 0,
                               staged,
                               (k & 31) == 0 && ((uintptr_t)w_fp4 & 15) == 0,
                               rms_w_bf16 != NULL,
                               pre_quant_scale_bf16 != NULL,
                               smooth_scale_bf16 != NULL,
                               x_act_out_bf16 != NULL,
                               bias_bf16 != NULL,
                               residual_bf16 != NULL};
    const void* ptrs[11] = {x_bf16, rms_w_bf16, pre_quant_scale_bf16, smooth_scale_bf16, x_act_out_bf16, w_fp4,
                            sfb_ue4m3, w_scale2, bias_bf16, residual_bf16, out_bf16};
    const NSUInteger tgmem = staged ? (((NSUInteger)k * 2 + 15) & ~(NSUInteger)15) : 16;
    dk_k_launch("dk_nvfp4_gemv_fused_bf16", stream, ptrs, 11, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((n + 7) / 8), 1, 1), MTLSizeMake(256, 1, 1), tgmem);
}

typedef struct {
    int64_t k;
    uint64_t total;
    float per_tensor_scale;
} LowbitNvfp4QuantParams;

void dk_quantize_f32_to_nvfp4_hi_first(const float* w_f32, float per_tensor_scale, uint8_t* q_hi_first_out,
                                       uint8_t* scale_unsw_out, int64_t n, int64_t k, void* stream) {
    const int64_t total = n * (k >> 4);
    if (total <= 0) {
        return;
    }
    LowbitNvfp4QuantParams p = {k, (uint64_t)total, per_tensor_scale};
    const void* ptrs[3] = {w_f32, q_hi_first_out, scale_unsw_out};
    dk_k_linear("dk_quantize_f32_to_nvfp4_hi_first", stream, ptrs, 3, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// W4A8 ConvRot
// ---------------------------------------------------------------------------------------------

typedef struct {
    int32_t n;
    int32_t k;
    int32_t group_size;
    int32_t has_bias;
    int32_t has_residual;
} LowbitW4a8GemvParams;

// A non-positive group size has no CUDA meaning (it divides by it); it launches nothing.
void dk_w4a8_gemv_i8act_bf16(const int8_t* q_act_i8, const float* d_row_scale, const uint8_t* w_q4,
                             const uint8_t* s_rel_e4m3, const float* s_channel, const float* codebook16,
                             const void* bias_bf16, const void* residual_bf16, void* out_bf16, int n, int k,
                             int group_size, void* stream) {
    if (n <= 0 || k <= 0 || group_size <= 0) {
        return;
    }
    LowbitW4a8GemvParams p = {n, k, group_size, bias_bf16 != NULL, residual_bf16 != NULL};
    const void* ptrs[9] = {q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16,
                           bias_bf16, residual_bf16, out_bf16};
    dk_k_launch("dk_w4a8_gemv_i8act_bf16", stream, ptrs, 9, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((n + 7) / 8), 1, 1), MTLSizeMake(256, 1, 1), 0);
}

typedef struct {
    int64_t row_offset;
    int64_t k;
    uint64_t total;
    int32_t group_size;
} LowbitW4a8UnpackParams;

void dk_w4a8_unpack_i8_tile(const uint8_t* w_q4, const uint8_t* s_rel_e4m3, const float* codebook16,
                            int8_t* out_i8_tile, int64_t row_offset, int64_t row_count, int64_t k, int group_size,
                            void* stream) {
    const int64_t total = row_count * (k >> 4);
    if (total <= 0 || group_size <= 0) {
        return;
    }
    LowbitW4a8UnpackParams p = {row_offset, k, (uint64_t)total, group_size};
    const void* ptrs[4] = {w_q4, s_rel_e4m3, codebook16, out_i8_tile};
    dk_k_linear("dk_w4a8_unpack_i8_tile", stream, ptrs, 4, &p, sizeof(p), p.total);
}

void dk_quantize_f32_to_w4a8_convrot256(const float* w_f32, const float* codebook16, uint8_t* q_w4_out,
                                        uint8_t* s_rel_e4m3_out, float* s_channel_out, float* w_rot_scratch,
                                        int64_t n, int64_t k, void* stream) {
    if (n <= 0 || k <= 0) {
        return;
    }
    const int64_t p = k;
    const void* ptrs[6] = {w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch};
    dk_k_launch("dk_quantize_f32_to_w4a8_convrot256", stream, ptrs, 6, &p, sizeof(p),
                MTLSizeMake((NSUInteger)n, 1, 1), MTLSizeMake(256, 1, 1), 0);
}
