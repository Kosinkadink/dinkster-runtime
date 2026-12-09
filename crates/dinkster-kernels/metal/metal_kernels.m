// Apple Metal implementations of the `dinkster-kernels` C ABI (the entry points the CUDA
// sources in `cuda/` export). Each launcher resolves the HAL stream it is given, compiles its
// MSL function once per device, and dispatches through the stream so it is ordered with HAL
// copies and recorded during graph capture. Entry points without a Metal version live in
// `unported.c`.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dk_metal.h"
#include "dk_kernels_msl.h"

static id<DkMtlStream> dk_k_stream(void* stream) {
    if (stream != NULL) {
        return (__bridge id<DkMtlStream>)stream;
    }
    Class<DkMtlStreamClass> cls = (Class<DkMtlStreamClass>)NSClassFromString(@"DkMtlStream");
    return cls != Nil ? [cls defaultStream] : nil;
}

// A launch that cannot be encoded (no device, a pointer outside every Metal allocation, a
// pipeline that does not compile) is a programming error with no status to return through the
// C ABI, so it stops the process instead of leaving outputs unwritten.
static void dk_k_fail(const char* fn, int rc) {
    fprintf(stderr, "dinkster-kernels: Metal launch of %s failed (%d)\n", fn, rc);
    abort();
}

static void dk_k_launch(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                        size_t length, MTLSize groups, MTLSize threads, NSUInteger tgmem) {
    @autoreleasepool {
        id<DkMtlStream> s = dk_k_stream(stream);
        if (s == nil) {
            dk_k_fail(fn, -1);
        }
        id<MTLComputePipelineState> pso = [s pipelineNamed:fn source:DK_MSL_KERNELS];
        if (pso == nil) {
            dk_k_fail(fn, -4);
        }
        int rc = [s dispatch:pso
                     buffers:ptrs
                       count:count
                      params:params
                      length:length
                threadgroups:groups
             threadsPerGroup:threads
           threadgroupMemory:tgmem];
        if (rc != 0) {
            dk_k_fail(fn, rc);
        }
    }
}

// Grid-stride launch over `n` items in 256-thread groups (at most 4096 groups).
static void dk_k_linear(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                        size_t length, uint64_t n) {
    if (n == 0) {
        return;
    }
    uint64_t groups = (n + 255) / 256;
    if (groups > 4096) {
        groups = 4096;
    }
    dk_k_launch(fn, stream, ptrs, count, params, length, MTLSizeMake((NSUInteger)groups, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// Workspaces, plans and capability probes
// ---------------------------------------------------------------------------------------------

static void* g_attn_ws;
static size_t g_attn_ws_cap;

void dk_set_attention_workspace(void* ptr, size_t cap_bytes) {
    g_attn_ws = ptr;
    g_attn_ws_cap = cap_bytes;
}

void dk_get_attention_workspace(void** out_ptr, size_t* out_cap_bytes) {
    if (out_ptr != NULL) {
        *out_ptr = g_attn_ws;
    }
    if (out_cap_bytes != NULL) {
        *out_cap_bytes = g_attn_ws_cap;
    }
}

void dk_set_cutlass_workspace(void* ptr, size_t cap) {
    (void)ptr;
    (void)cap;
}

// No CUTLASS INT8 configuration exists on Metal, so `has_cutlass_int8()` reports false.
int cutlass_int8_selected_config(int64_t m, int64_t n, int64_t k) {
    (void)m;
    (void)n;
    (void)k;
    return -1;
}

// SOL attention needs no planned workspace on Metal: report (stage, total) = (0, 0).
int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok, int64_t* out, int cap) {
    (void)batch;
    (void)seq_len;
    (void)key_len;
    (void)num_heads;
    (void)n_tok;
    if (out == NULL || cap < 2) {
        return -1;
    }
    out[0] = 0;
    out[1] = 0;
    return 2;
}

void dk_prewarm_ck_int8(void) {}
void dk_prewarm_cudnn_sdpa(void) {}
void dk_prewarm_fa_tma_ws(void) {}
void dk_prewarm_sage3_nvfp4(void) {}

// ---------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------

static void dk_k_unary(const char* fn, const void* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) {
        return;
    }
    const void* ptrs[2] = {src, dst};
    uint64_t p = (uint64_t)n;
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p);
}

void dk_cast_f32_to_bf16(const float* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f32_to_bf16", src, dst, n, stream);
}

void dk_cast_bf16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_bf16_to_f32", src, dst, n, stream);
}

void dk_cast_f32_to_f16(const float* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f32_to_f16", src, dst, n, stream);
}

void dk_cast_f16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f16_to_f32", src, dst, n, stream);
}

void dk_cast_f16_to_bf16(const void* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f16_to_bf16", src, dst, n, stream);
}

typedef struct {
    int64_t src_b_stride;
    int64_t src_s_stride;
    int64_t dst_b_stride;
    int64_t dst_s_stride;
    uint64_t total;
    int32_t s_count;
    int32_t cols;
} DkCopy2dParams;

void dk_copy_2d_strided_bf16(const void* src_bf16, int64_t src_b_stride, int64_t src_s_stride, void* dst_bf16,
                             int64_t dst_b_stride, int64_t dst_s_stride, int b_count, int s_count, int cols,
                             void* stream) {
    if (b_count <= 0 || s_count <= 0 || cols <= 0) {
        return;
    }
    DkCopy2dParams p = {src_b_stride, src_s_stride, dst_b_stride, dst_s_stride,
                        (uint64_t)b_count * (uint64_t)s_count * (uint64_t)cols, s_count, cols};
    const void* ptrs[2] = {src_bf16, dst_bf16};
    dk_k_linear("dk_copy_2d_strided_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// Control injection
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t src_b_stride;
    int64_t dst_b_stride;
    int64_t dst_tok_offset;
    uint64_t total;
    float scalar_block_weight;
    int32_t block_idx;
    int32_t src_b;
    int32_t f;
    int32_t h_dst;
    int32_t w_dst;
    int32_t c;
    int32_t mask_f;
    int32_t h_mask;
    int32_t w_mask;
    int32_t accumulate;
    int32_t has_lane_frame_scales;
    int32_t has_block_weights;
    int32_t has_mask;
} DkAccumControlParams;

void dk_accum_modulated_control_bf16(const void* src_bf16, int64_t src_b_stride, void* dst_bf16,
                                     int64_t dst_b_stride, int64_t dst_tok_offset, const float* d_lane_frame_scales,
                                     const float* d_block_weights, int block_idx, float scalar_block_weight,
                                     const float* d_mask_f32, int b_lanes, int src_b, int f, int h_dst, int w_dst,
                                     int c, int mask_f, int h_mask, int w_mask, int accumulate, void* stream) {
    if (b_lanes <= 0 || f <= 0 || h_dst <= 0 || w_dst <= 0 || c <= 0) {
        return;
    }
    DkAccumControlParams p = {src_b_stride,
                              dst_b_stride,
                              dst_tok_offset,
                              (uint64_t)b_lanes * (uint64_t)f * (uint64_t)h_dst * (uint64_t)w_dst * (uint64_t)c,
                              scalar_block_weight,
                              block_idx,
                              src_b,
                              f,
                              h_dst,
                              w_dst,
                              c,
                              mask_f,
                              h_mask,
                              w_mask,
                              accumulate,
                              d_lane_frame_scales != NULL,
                              d_block_weights != NULL,
                              d_mask_f32 != NULL};
    const void* ptrs[5] = {src_bf16, dst_bf16, d_lane_frame_scales, d_block_weights, d_mask_f32};
    dk_k_linear("dk_accum_modulated_control_bf16", stream, ptrs, 5, &p, sizeof(p), p.total);
}

typedef struct {
    int64_t x_b_stride;
    int64_t ref_b_stride;
    float scalar_block_weight;
    float eps;
    int32_t block_idx;
    int32_t ref_b;
    int32_t h_dst;
    int32_t w_dst;
    int32_t s_ref;
    int32_t c;
    int32_t h_mask;
    int32_t w_mask;
    int32_t has_lane_scales;
    int32_t has_block_weights;
    int32_t has_mask;
} DkAdainParams;

void dk_adain_spatial_blend_bf16(void* x_bf16, int64_t x_b_stride, const void* ref_bf16, int64_t ref_b_stride,
                                 const float* d_lane_scales, const float* d_block_weights, int block_idx,
                                 float scalar_block_weight, const float* d_mask_f32, int b_lanes, int ref_b,
                                 int h_dst, int w_dst, int s_ref, int c, int h_mask, int w_mask, float eps,
                                 void* stream) {
    if (b_lanes <= 0 || c <= 0 || h_dst <= 0 || w_dst <= 0 || s_ref <= 0) {
        return;
    }
    DkAdainParams p = {x_b_stride, ref_b_stride, scalar_block_weight, eps, block_idx, ref_b, h_dst, w_dst,
                       s_ref,      c,            h_mask,              w_mask, d_lane_scales != NULL,
                       d_block_weights != NULL,   d_mask_f32 != NULL};
    const void* ptrs[5] = {x_bf16, ref_bf16, d_lane_scales, d_block_weights, d_mask_f32};
    dk_k_launch("dk_adain_spatial_blend_bf16", stream, ptrs, 5, &p, sizeof(p),
                MTLSizeMake((NSUInteger)b_lanes, (NSUInteger)c, 1), MTLSizeMake(256, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// M = 1 GEMV and FP8 activation quantization
// ---------------------------------------------------------------------------------------------

// Weight formats and layout shared with `quant.metal`.
enum { DK_W_BF16 = 0, DK_W_MXFP8 = 1, DK_W_FP8 = 2, DK_W_GGUF = 3 };

typedef struct {
    int64_t k;
    int32_t format;
    uint32_t ggml_type;
    int32_t blk_elems;
    int32_t blk_bytes;
    int32_t scale_is_scalar;
} DkWeightLayout;

// Elements and bytes per block of the GGUF types the decoder supports.
static bool dk_gguf_block(uint32_t ggml_type, int* elems, int* bytes) {
    static const struct {
        uint32_t type;
        int elems;
        int bytes;
    } kBlocks[] = {{2, 32, 18},   {3, 32, 20},   {6, 32, 22},   {7, 32, 24},   {8, 32, 34},  {10, 256, 84},
                   {11, 256, 110}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210}, {20, 32, 18}, {23, 256, 136}};
    for (size_t i = 0; i < sizeof(kBlocks) / sizeof(kBlocks[0]); ++i) {
        if (kBlocks[i].type == ggml_type) {
            *elems = kBlocks[i].elems;
            *bytes = kBlocks[i].bytes;
            return true;
        }
    }
    return false;
}

typedef struct {
    DkWeightLayout w;
    int64_t row_offset;
    uint64_t total;
    uint32_t out_dtype;
} DkDequantParams;

static void dk_k_dequant(DkWeightLayout w, const void* weight, const void* scale, void* out,
                         int dtype_code, int64_t row_offset, int64_t row_count, void* stream) {
    if (row_count <= 0 || w.k <= 0 || (dtype_code != 1 && dtype_code != 2)) {
        return;
    }
    DkDequantParams p = {w, row_offset, (uint64_t)row_count * (uint64_t)w.k, (uint32_t)dtype_code};
    const void* ptrs[3] = {weight, scale, out};
    dk_k_linear("dk_dequant_tile", stream, ptrs, 3, &p, sizeof(p), p.total);
}

void dk_fp8_dequant_tile(const uint8_t* w_fp8, const float* w_scales, int w_scale_is_scalar, void* out_tile,
                         int dtype_code, int64_t row_offset, int64_t row_count, int64_t k, void* stream) {
    DkWeightLayout w = {k, DK_W_FP8, 0, 0, 0, w_scale_is_scalar};
    dk_k_dequant(w, w_fp8, w_scales, out_tile, dtype_code, row_offset, row_count, stream);
}

void dk_mxfp8_dequant_tile(const uint8_t* w_e4m3, const uint8_t* scale_e8m0, void* out_tile, int dtype_code,
                           int64_t row_offset, int64_t row_count, int64_t k, void* stream) {
    DkWeightLayout w = {k, DK_W_MXFP8, 0, 0, 0, 0};
    dk_k_dequant(w, w_e4m3, scale_e8m0, out_tile, dtype_code, row_offset, row_count,
                 stream);
}

bool dk_gguf_dequant_tile(const uint8_t* raw_blocks, uint32_t ggml_type, void* out_tile, int dtype_code,
                          int64_t row_offset, int64_t row_count, int64_t k, void* stream) {
    int elems = 0;
    int bytes = 0;
    if (!dk_gguf_block(ggml_type, &elems, &bytes) || k % elems != 0 || (dtype_code != 1 && dtype_code != 2)) {
        return false;
    }
    DkWeightLayout w = {k, DK_W_GGUF, ggml_type, elems, bytes, 0};
    dk_k_dequant(w, raw_blocks, NULL, out_tile, dtype_code, row_offset, row_count, stream);
    return true;
}

typedef struct {
    DkWeightLayout w;
    int32_t n;
    int32_t act_mode;
    int32_t staged;
    int32_t has_rms_w;
    int32_t has_bias;
    int32_t has_residual;
    float rms_eps;
} DkGemvParams;

// Largest K whose BF16 activation the group stages in threadgroup memory (32 KiB on every Apple GPU).
#define DK_GEMV_STAGE_MAX_K 16384

static void dk_k_gemv(DkWeightLayout w, const void* x, const void* rms_w, float rms_eps, const void* weight,
                      const void* scale, const void* bias, const void* residual, void* out, int n, int act_mode,
                      void* stream) {
    if (n <= 0 || w.k <= 0) {
        return;
    }
    const int staged = w.k <= DK_GEMV_STAGE_MAX_K;
    DkGemvParams p = {w, n, act_mode, staged, rms_w != NULL, bias != NULL, residual != NULL, rms_eps};
    const void* ptrs[7] = {x, rms_w, weight, scale, bias, residual, out};
    dk_k_launch("dk_gemv_fused_bf16", stream, ptrs, 7, &p, sizeof(p), MTLSizeMake((NSUInteger)((n + 7) / 8), 1, 1),
                MTLSizeMake(256, 1, 1), staged ? (NSUInteger)w.k * 2 : 16);
}

void dk_bf16_gemv_fused(const void* x_bf16, const void* rms_w_bf16, float rms_eps, const void* weight_bf16,
                        const void* bias_bf16, const void* residual_bf16, void* out_bf16, int N, int K, int act_mode,
                        void* stream) {
    DkWeightLayout w = {K, DK_W_BF16, 0, 0, 0, 0};
    dk_k_gemv(w, x_bf16, rms_w_bf16, rms_eps, weight_bf16, NULL, bias_bf16, residual_bf16, out_bf16, N, act_mode,
              stream);
}

void dk_mxfp8_gemv_fused_bf16(const void* x_bf16, const void* rms_w_bf16, float rms_eps, const uint8_t* w_e4m3,
                              const uint8_t* scale_e8m0, const void* bias_bf16, const void* residual_bf16,
                              void* out_bf16, int n, int k, int act_mode, void* stream) {
    DkWeightLayout w = {k, DK_W_MXFP8, 0, 0, 0, 0};
    dk_k_gemv(w, x_bf16, rms_w_bf16, rms_eps, w_e4m3, scale_e8m0, bias_bf16, residual_bf16, out_bf16, n, act_mode,
              stream);
}

void dk_fp8_gemv_fused_bf16(const void* x_bf16, const void* rms_w_bf16, float rms_eps, const uint8_t* w_fp8,
                            const float* w_scales, int w_scale_is_scalar, const void* bias_bf16,
                            const void* residual_bf16, void* out_bf16, int n, int k, int act_mode, void* stream) {
    DkWeightLayout w = {k, DK_W_FP8, 0, 0, 0, w_scale_is_scalar};
    dk_k_gemv(w, x_bf16, rms_w_bf16, rms_eps, w_fp8, w_scales, bias_bf16, residual_bf16, out_bf16, n, act_mode,
              stream);
}

bool dk_gguf_gemv_fused_bf16(const void* x_bf16, const void* rms_w_bf16, float rms_eps, const uint8_t* raw_blocks,
                             uint32_t ggml_type, const void* bias_bf16, const void* residual_bf16, void* out_bf16,
                             int n, int k, int act_mode, void* stream) {
    int elems = 0;
    int bytes = 0;
    if (!dk_gguf_block(ggml_type, &elems, &bytes) || k % elems != 0) {
        return false;
    }
    DkWeightLayout w = {k, DK_W_GGUF, ggml_type, elems, bytes, 0};
    dk_k_gemv(w, x_bf16, rms_w_bf16, rms_eps, raw_blocks, NULL, bias_bf16, residual_bf16, out_bf16, n, act_mode,
              stream);
    return true;
}

typedef struct {
    int32_t n;
    int32_t k;
    int32_t r;
} DkSvdParams;

void dk_svd_residual_m1_bf16(const void* x_act_bf16, const void* down_bf16, const void* up_bf16,
                             float* mid_f32_scratch, void* y_inout_bf16, int n, int k, int r, void* stream) {
    if (n <= 0 || k <= 0 || r <= 0) {
        return;
    }
    DkSvdParams p = {n, k, r};
    const void* down_ptrs[3] = {x_act_bf16, down_bf16, mid_f32_scratch};
    dk_k_launch("dk_svd_down_m1_bf16", stream, down_ptrs, 3, &p, sizeof(p), MTLSizeMake((NSUInteger)((r + 7) / 8), 1, 1),
                MTLSizeMake(256, 1, 1), 0);
    const void* up_ptrs[3] = {mid_f32_scratch, up_bf16, y_inout_bf16};
    dk_k_linear("dk_svd_up_add_m1_bf16", stream, up_ptrs, 3, &p, sizeof(p), (uint64_t)n);
}

typedef struct {
    uint64_t total;
    int64_t k;
    uint32_t dtype;
    int32_t has_pre_quant;
    int32_t has_smooth;
} DkSmoothParams;

void dk_apply_prequant_or_smooth(const void* x_in, const void* pre_quant_scale, const void* smooth_scale, void* x_out,
                                 int dtype_code, int64_t rows, int64_t k, void* stream) {
    if (rows <= 0 || k <= 0 || (dtype_code != 1 && dtype_code != 2)) {
        return;
    }
    DkSmoothParams p = {(uint64_t)(rows * k), k, (uint32_t)dtype_code, pre_quant_scale != NULL, smooth_scale != NULL};
    const void* ptrs[4] = {x_in, pre_quant_scale, smooth_scale, x_out};
    dk_k_linear("dk_apply_prequant_or_smooth", stream, ptrs, 4, &p, sizeof(p), p.total);
}

typedef struct {
    int64_t m;
    int64_t k;
    int64_t kb_count;
    int64_t c_tiles;
    uint32_t dtype;
    int32_t act_mode;
} DkMxQuantParams;

void dk_mxfp8_quantize_act_swizzled(const void* x_in, int dtype_code, int act_mode, uint8_t* q_fp8_out,
                                    uint8_t* scale_swiz_out, int64_t m_rows, int64_t k_cols, void* stream) {
    if (m_rows <= 0 || k_cols <= 0 || (k_cols & 31) != 0) {
        return;
    }
    const int64_t kb = k_cols >> 5;
    DkMxQuantParams p = {m_rows, k_cols, kb, (kb + 3) >> 2, (uint32_t)dtype_code, act_mode};
    const void* ptrs[3] = {x_in, q_fp8_out, scale_swiz_out};
    const int64_t tiles = m_rows * p.c_tiles;
    dk_k_launch("dk_mxfp8_quantize_act_swizzled", stream, ptrs, 3, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((tiles + 7) / 8), 1, 1), MTLSizeMake(256, 1, 1), 0);
}

typedef struct {
    int64_t m;
    int64_t k;
    int32_t act_mode;
    uint32_t dtype;
    int32_t has_rms_w;
    float rms_eps;
} DkFp8ActParams;

void dk_fp8_quant_act(const void* x, int dtype_code, int act_mode, const void* rms_w, float rms_eps,
                      const float* d_static_input_scale, void* act_cache_scratch, uint8_t* q_fp8_out,
                      float* d_scale_out, int64_t m, int64_t k, void* stream) {
    if (m <= 0 || k <= 0) {
        return;
    }
    DkFp8ActParams p = {m, k, act_mode, dtype_code == 2 ? 2u : 1u, rms_w != NULL, rms_eps};
    const MTLSize rows = MTLSizeMake((NSUInteger)m, 1, 1);
    const MTLSize group = MTLSizeMake(256, 1, 1);
    if (d_static_input_scale != NULL) {
        const void* ptrs[4] = {x, rms_w, d_static_input_scale, q_fp8_out};
        dk_k_launch("dk_fp8_quant_static", stream, ptrs, 4, &p, sizeof(p), rows, group, 0);
        return;
    }
    // The dynamic scale needs the activated rows cached between the max pass and the quantize pass.
    if (act_cache_scratch == NULL || d_scale_out == NULL) {
        dk_k_fail("dk_fp8_quant_act", -2);
    }
    const MTLSize one = MTLSizeMake(1, 1, 1);
    const void* scale_ptr[1] = {d_scale_out};
    int32_t init = 1;
    dk_k_launch("dk_fp8_scale_step", stream, scale_ptr, 1, &init, sizeof(init), one, one, 0);
    const void* absmax_ptrs[4] = {x, rms_w, act_cache_scratch, d_scale_out + 1};
    dk_k_launch("dk_fp8_absmax", stream, absmax_ptrs, 4, &p, sizeof(p), rows, group, 0);
    init = 0;
    dk_k_launch("dk_fp8_scale_step", stream, scale_ptr, 1, &init, sizeof(init), one, one, 0);
    const void* quant_ptrs[3] = {act_cache_scratch, d_scale_out, q_fp8_out};
    dk_k_linear("dk_fp8_quant_cached", stream, quant_ptrs, 3, &p, sizeof(p), (uint64_t)(m * k));
}

// ---------------------------------------------------------------------------------------------
// LLM decode and the W4A8 ConvRot GEMV (`decode.metal`)
// ---------------------------------------------------------------------------------------------

typedef struct {
    int32_t h_q;
    int32_t head_dim;
    int32_t max_seq_len;
    int32_t add_one;
    int32_t has_q_norm;
    int32_t has_k_norm;
    float eps;
} DkAttnQkDecodeParams;

void dk_qk_rms_rope_decode_bf16(void* q_ptr, void* k_ptr, const void* q_norm_w, const void* k_norm_w,
                                const float* cos_table, const float* sin_table, const int32_t* cache_pos_dev, int h_q,
                                int h_k, int head_dim, int max_seq_len, float eps, int add_one, void* stream) {
    if (h_q + h_k <= 0) {
        return;
    }
    DkAttnQkDecodeParams p = {h_q, head_dim, max_seq_len, add_one, q_norm_w != NULL, k_norm_w != NULL, eps};
    const void* ptrs[7] = {q_ptr, k_ptr, q_norm_w, k_norm_w, cos_table, sin_table, cache_pos_dev};
    dk_k_launch("dk_qk_rms_rope_decode_bf16", stream, ptrs, 7, &p, sizeof(p), MTLSizeMake((NSUInteger)(h_q + h_k), 1, 1),
                MTLSizeMake(32, 1, 1), 0);
}

typedef struct {
    int32_t max_kv_len;
    int32_t hq;
    int32_t hkv;
    int32_t head_dim;
    int32_t has_k_new;
    int32_t has_v_new;
} DkAttnGqaParams;

void dk_gqa_decode_fallback_bf16(const void* q, void* k_cache, void* v_cache, const void* k_new, const void* v_new,
                                 const int32_t* cache_pos_dev, void* out, int max_kv_len, int hq, int hkv,
                                 int head_dim, void* stream) {
    if (hq <= 0) {
        return;
    }
    DkAttnGqaParams p = {max_kv_len, hq, hkv, head_dim, k_new != NULL, v_new != NULL};
    const void* ptrs[7] = {q, k_cache, v_cache, k_new, v_new, cache_pos_dev, out};
    dk_k_launch("dk_gqa_decode_fallback_bf16", stream, ptrs, 7, &p, sizeof(p), MTLSizeMake((NSUInteger)hq, 1, 1),
                MTLSizeMake(128, 1, 1), 0);
}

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
