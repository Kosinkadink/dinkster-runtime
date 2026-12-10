// Metal launchers for the 4-bit weight GEMMs in `w4gemm.metal`: dk_w4a8_mma_gemm,
// dk_nvfp4_gemm and dk_nvfp4_w4a16_mma_gemm. Each keeps the CUDA launcher's early returns and
// shape and dtype checks, so it returns true for every shape the CUDA version runs; the params
// struct mirrors its MSL counterpart field for field.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "dk_kernels_launch.h"

typedef struct {
    uint32_t m;
    uint32_t m_load;
    uint32_t n;
    uint32_t k;
    uint32_t dtype;
    int32_t mode;
    uint32_t has_bias;
    uint32_t has_seg;
} W4GemmParams;

// Buffer slots: a, sa, a_scale, b, sb, chan, lut, bias, residual, gate, seg, out.
static void w4gemm_launch(const char* prefix, const void* const ptrs[12], const W4GemmParams* p, void* stream) {
    // Tile by M (see DK_W4GEMM_TILES): 64 x 64 once there are enough rows to fill it; smaller
    // tiles for decode-sized batches, where 64 rows would mostly multiply zeros, and the
    // 32-column split-K tiles for M <= 16, which would otherwise launch too few groups.
    uint32_t bm = 64;
    uint32_t bn = 64;
    if (p->m <= 8) {
        bm = 8;
        bn = 16;
    } else if (p->m <= 16) {
        bm = 16;
        bn = 32;
    } else if (p->m <= 32) {
        bm = 32;
    }
    char fn[64];
    snprintf(fn, sizeof(fn), "%s_%u", prefix, bm);
    dk_k_launch(fn, stream, ptrs, 12, p, sizeof(*p),
                MTLSizeMake((NSUInteger)((p->n + bn - 1) / bn), (NSUInteger)((p->m + bm - 1) / bm), 1),
                MTLSizeMake(128, 1, 1), 0);
}

bool dk_w4a8_mma_gemm(const int8_t* a_i8, const float* row_scales, const uint8_t* b_q4, const uint8_t* s_rel_e4m3,
                      const float* s_channel, const float* codebook16, const float* bias_f32, const void* residual,
                      const float* gate_or_scale, const int32_t* seg_ids, void* out, int dtype_code, int64_t m,
                      int64_t n, int64_t k, int group_size, int epilogue_mode, void* stream) {
    if (group_size != 16 || (k & 31) != 0) {
        return false;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return true;
    }
    if (dtype_code != 1 && dtype_code != 2) {
        return false;
    }
    // The CUDA kernel stores nothing for an epilogue mode outside 0..4.
    if (epilogue_mode < 0 || epilogue_mode > 4) {
        return true;
    }
    W4GemmParams p = {(uint32_t)m,          (uint32_t)m,   (uint32_t)n,      (uint32_t)k,
                      (uint32_t)dtype_code, epilogue_mode, bias_f32 != NULL, seg_ids != NULL};
    const void* ptrs[12] = {a_i8,       NULL,     row_scales, b_q4,          s_rel_e4m3, s_channel,
                            codebook16, bias_f32, residual,   gate_or_scale, seg_ids,    out};
    w4gemm_launch("dk_w4a8_gemm", ptrs, &p, stream);
    return true;
}

// CUDA runs this only on sm_120 tensor cores; on Metal every K % 64 == 0 shape runs.
bool dk_nvfp4_gemm(const uint8_t* a_fp4, const uint8_t* b_fp4, const uint8_t* sfa_ue4m3, const uint8_t* sfb_ue4m3,
                   const float* act_scale2, const float* w_scale2, const float* bias_f32, const void* residual,
                   const float* gate_or_scale, const int32_t* seg_ids, void* out, int dtype_code, int64_t m_real,
                   int64_t m_pad, int64_t n, int64_t k, int epilogue_mode, void* stream) {
    if (m_real <= 0 || n <= 0 || k <= 0) {
        return true;
    }
    if ((k & 63) != 0) {
        return false;
    }
    if (dtype_code != 1 && dtype_code != 2) {
        return false;
    }
    if (epilogue_mode < 0 || epilogue_mode > 4) {
        return true;
    }
    // Rows from m_pad up are the zeros the CUDA kernel loads past the padded activation.
    const int64_t m_load = m_pad < m_real ? (m_pad > 0 ? m_pad : 0) : m_real;
    W4GemmParams p = {(uint32_t)m_real,     (uint32_t)m_load, (uint32_t)n,      (uint32_t)k,
                      (uint32_t)dtype_code, epilogue_mode,    bias_f32 != NULL, seg_ids != NULL};
    const void* ptrs[12] = {a_fp4, sfa_ue4m3, act_scale2, b_fp4,         sfb_ue4m3, w_scale2,
                            NULL,  bias_f32,  residual,   gate_or_scale, seg_ids,   out};
    w4gemm_launch("dk_nvfp4_gemm", ptrs, &p, stream);
    return true;
}

bool dk_nvfp4_w4a16_mma_gemm(const void* a, const uint8_t* b_fp4, const uint8_t* sfb, const float* w_scale2,
                             const float* bias_f32, void* out, int dtype_code, int64_t m, int64_t n, int64_t k,
                             void* stream) {
    if ((k & 15) != 0) {
        return false;
    }
    if (m <= 0 || n <= 0 || k <= 0) {
        return true;
    }
    if (dtype_code != 1 && dtype_code != 2) {
        return false;
    }
    W4GemmParams p = {(uint32_t)m, (uint32_t)m, (uint32_t)n, (uint32_t)k, (uint32_t)dtype_code, 0, bias_f32 != NULL,
                      0};
    const void* ptrs[12] = {a, NULL, NULL, b_fp4, sfb, w_scale2, NULL, bias_f32, NULL, NULL, NULL, out};
    w4gemm_launch(dtype_code == 1 ? "dk_nvfp4_w4a16_gemm_f16" : "dk_nvfp4_w4a16_gemm_bf16", ptrs, &p, stream);
    return true;
}
