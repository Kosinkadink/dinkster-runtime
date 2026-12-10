// Metal launchers for INT8 SageAttention (`sage.metal`) and FP8 attention with PV skipping
// (`fp8_attn.metal`). Each keeps the CUDA launcher's shape checks, kernel selection, scale layouts
// and workspace layout; params structs mirror their MSL counterparts field for field.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <limits.h>
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dk_kernels_launch.h"

// The CUDA launchers throw on these arguments; across the C ABI that ends the process.
static void sage_reject(const char* fn, const char* why) {
    fprintf(stderr, "dinkster-kernels: %s: %s\n", fn, why);
    abort();
}

// ---------------------------------------------------------------------------------------------
// Per-thread INT8 Q / K quantization
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t stride_b;
    int64_t stride_h;
    int64_t stride_n;
    int32_t lk;
    int32_t c;
    int32_t h_kv;
    uint32_t dtype;
} SageAnchorParams;

typedef struct {
    int64_t stride_b;
    int64_t stride_h;
    int64_t stride_n;
    int32_t len;
    int32_t c;
    int32_t heads;
    int32_t sc_per_h;
    int32_t warp_rows;
    int32_t rot;
    uint32_t dtype;
    int32_t is_k;
} SageQkQuantParams;

// Q [B, Hq, Lq, C] and K [B, Hkv, Lk, C] (element strides) to contiguous INT8 with one scale per
// row group: Q scales [B, Hq, ceil(Lq / 128) * (128 / WARPQ) * 8], K scales
// [B, Hkv, ceil(Lk / BLKK) * 4]. `anchor_indices` receives the K anchor per (batch, KV head).
void launch_quant_qk_per_thread_int8(const void* q, void* q_int8, void* q_scale, const void* k, void* k_int8,
                                     void* k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
                                     int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
                                     int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h, int64_t k_stride_n,
                                     int input_dtype_code, void* anchor_indices, void* stream) {
    static const char* fn = "quant_qk_per_thread_int8";
    if (C != 64 && C != 128 && C != 256) {
        sage_reject(fn, "padded head_dim must be 64, 128, or 256");
    }
    const int expected_warpq = C == 256 ? 16 : 32;
    if (BLKQ != 128 || WARPQ != expected_warpq || (BLKK != 64 && BLKK != 128) || WARPK != BLKK ||
        (C == 64 && BLKK != 64)) {
        sage_reject(fn, "unsupported block/warp configuration");
    }
    if (anchor_indices == NULL) {
        sage_reject(fn, "anchor_indices scratch is required");
    }
    if (input_dtype_code < 0 || input_dtype_code > 2) {
        sage_reject(fn, "unsupported input dtype");
    }
    if (B <= 0) {
        return;
    }
    // Keys up to 256 use the per-lane H4; longer keys a 64- or 128-channel Hadamard.
    const int rot = Lk <= 256 ? 4 : C == 64 ? 64 : C == 128 ? 128 : 129;
    const int q_oblk = (Lq + BLKQ - 1) / BLKQ * (BLKQ / WARPQ);
    const int k_oblk = (Lk + BLKK - 1) / BLKK * (BLKK / WARPK);
    if (Lk > 0 && H_kv > 0) {
        SageAnchorParams ap = {k_stride_b, k_stride_h, k_stride_n, Lk, C, H_kv, (uint32_t)input_dtype_code};
        const void* aptrs[2] = {k, anchor_indices};
        dk_k_launch("dk_sage_k_anchor", stream, aptrs, 2, &ap, sizeof(ap),
                    MTLSizeMake((NSUInteger)H_kv, (NSUInteger)B, 1), MTLSizeMake(128, 1, 1), 0);
    }
    if (q_oblk > 0 && H_q > 0) {
        SageQkQuantParams qp = {q_stride_b, q_stride_h, q_stride_n, Lq, C, H_q, q_oblk * 8, WARPQ, rot,
                                (uint32_t)input_dtype_code, 0};
        const void* qptrs[4] = {q, q_int8, q_scale, anchor_indices};
        dk_k_launch("dk_sage_quant_qk", stream, qptrs, 4, &qp, sizeof(qp),
                    MTLSizeMake((NSUInteger)q_oblk, (NSUInteger)H_q, (NSUInteger)B), MTLSizeMake(128, 1, 1), 0);
    }
    if (k_oblk > 0 && H_kv > 0) {
        SageQkQuantParams kp = {k_stride_b, k_stride_h, k_stride_n, Lk, C, H_kv, k_oblk * 4, WARPK, rot,
                                (uint32_t)input_dtype_code, 1};
        const void* kptrs[4] = {k, k_int8, k_scale, anchor_indices};
        dk_k_launch("dk_sage_quant_qk", stream, kptrs, 4, &kp, sizeof(kp),
                    MTLSizeMake((NSUInteger)k_oblk, (NSUInteger)H_kv, (NSUInteger)B), MTLSizeMake(128, 1, 1), 0);
    }
}

// ---------------------------------------------------------------------------------------------
// Per-channel INT8 V quantization
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t sb;
    int64_t sh;
    int64_t sn;
    int32_t n;
    int32_t padded_n;
    int32_t h;
    int32_t d;
    uint32_t dtype;
} SageVQuantParams;

// V [B, H, N, D] (element strides) to INT8 [B, H, D, padded_N] in the 16-key permuted MMA order,
// zero past N, with one FP32 scale per (batch, head, channel).
void launch_quant_v_int8_kernel(const void* v, void* out, void* scale, int B, int H, int N, int D, int padded_N,
                                int64_t sb, int64_t sh, int64_t sn, int input_dtype_code, void* stream) {
    static const char* fn = "quant_v_int8";
    if (D <= 0 || D % 8 != 0) {
        sage_reject(fn, "head_dim must be a positive multiple of 8");
    }
    if (input_dtype_code < 0 || input_dtype_code > 2) {
        sage_reject(fn, "unsupported input dtype");
    }
    if (B <= 0 || H <= 0) {
        return;
    }
    SageVQuantParams p = {sb, sh, sn, N, padded_N, H, D, (uint32_t)input_dtype_code};
    const void* ptrs[3] = {v, out, scale};
    dk_k_launch("dk_sage_quant_v", stream, ptrs, 3, &p, sizeof(p),
                MTLSizeMake((NSUInteger)B * (NSUInteger)H * (NSUInteger)(D / 8), 1, 1), MTLSizeMake(256, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// INT8 attention
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t q_st_bz;
    int64_t q_st_h;
    int64_t k_st_bz;
    int64_t k_st_h;
    int64_t v_st_bz;
    int64_t v_st_h;
    int64_t o_st_bz;
    int64_t o_st_h;
    int64_t mask_st_b;
    int64_t mask_st_h;
    int64_t mask_st_q;
    int64_t mask_st_k;
    int32_t q_st_n;
    int32_t k_st_n;
    int32_t v_st_d;
    int32_t o_st_n;
    int32_t lq;
    int32_t lk;
    int32_t hq;
    int32_t hkv;
    int32_t q_groups;
    int32_t k_tiles;
    int32_t mask_mode;
    int32_t mask_dtype;
    int32_t out_f16;
    float sm_scale;
} SageAttnParams;

// Attention over INT8 Q [.., Lq, D], K [.., Lk, D] and permuted V [.., D, padded] with the scale
// layouts the quantizers above write, into FP16 (`output_dtype_code` 1) or BF16 O. Q, K and V rows
// move in 16-byte chunks, as the CUDA kernel's asynchronous copies require. Keys run in tiles of
// `cta_k`; a mask (FP32, FP16, BF16 bias or uint8 keep flags) is per (query, key), or per key when
// `mask_stride_q` is 0, and `mask_tile_bias` selects prepared per-key FP32 bias rows.
void launch_sage_attn_kernel(const void* q, const void* k, const void* v, void* o, const void* q_scale,
                             const void* k_scale, const void* v_scale, const void* mask, int64_t mask_stride_b,
                             int64_t mask_stride_h, int64_t mask_stride_q, int64_t mask_stride_k, int mask_dtype_code,
                             int cta_k, int batch_size, int qo_len, int kv_len, int num_qo_heads, int num_kv_heads,
                             int head_dim, int64_t stride_bz_q, int stride_seq_q, int64_t stride_h_q,
                             int64_t stride_bz_k, int stride_seq_k, int64_t stride_h_k, int64_t stride_bz_v,
                             int64_t stride_h_v, int stride_d_v, int64_t stride_bz_o, int stride_seq_o,
                             int64_t stride_h_o, float sm_scale, int output_dtype_code, void* stream,
                             const float* mask_tile_bias) {
    static const char* fn = "sage_attn";
    if (cta_k != 64 && cta_k != 128) {
        sage_reject(fn, "cta_k must be 64 or 128");
    }
    if (cta_k == 128 && (head_dim == 64 || (mask != NULL && mask_tile_bias == NULL))) {
        sage_reject(fn, "cta_k 128 requires unmasked head_dim 128/256 or a prepared key mask");
    }
    if ((int64_t)qo_len * stride_seq_q > INT_MAX || (int64_t)kv_len * stride_seq_k > INT_MAX ||
        (int64_t)head_dim * stride_d_v > INT_MAX || (int64_t)qo_len * stride_seq_o > INT_MAX) {
        sage_reject(fn, "within-head offsets exceed int32 range; reduce sequence length");
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        sage_reject(fn, "unsupported head_dim");
    }
    if (mask_tile_bias != NULL && cta_k != (head_dim == 64 ? 64 : 128)) {
        sage_reject(fn, "incompatible head dimension or tile size for prepared mask");
    }
    if (mask != NULL && mask_tile_bias == NULL && (mask_dtype_code < 0 || mask_dtype_code > 3)) {
        sage_reject(fn, "unsupported mask dtype");
    }
    const int64_t align = (int64_t)(((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15) | stride_seq_q | stride_seq_k |
                          stride_d_v | stride_bz_q | stride_h_q | stride_bz_k | stride_h_k | stride_bz_v | stride_h_v;
    if ((align & 15) != 0) {
        sage_reject(fn, "INT8 Q/K/V bases and strides must be multiples of 16 bytes");
    }
    if (batch_size <= 0 || qo_len <= 0 || num_qo_heads <= 0 || num_kv_heads <= 0 || kv_len <= 0) {
        return;
    }
    static const char* const kNames[3][2] = {{"dk_sage_attn_d64_k64", "dk_sage_attn_d64_k64"},
                                             {"dk_sage_attn_d128_k64", "dk_sage_attn_d128_k128"},
                                             {"dk_sage_attn_d256_k64", "dk_sage_attn_d256_k128"}};
    const int slot = head_dim == 64 ? 0 : head_dim == 128 ? 1 : 2;
    const int quant_rows = head_dim == 256 ? 16 : 32;
    const int mask_mode = mask_tile_bias != NULL ? 4 : mask != NULL ? (mask_stride_q == 0 ? 3 : 2) : 0;
    SageAttnParams p = {stride_bz_q,
                        stride_h_q,
                        stride_bz_k,
                        stride_h_k,
                        stride_bz_v,
                        stride_h_v,
                        stride_bz_o,
                        stride_h_o,
                        mask_stride_b,
                        mask_stride_h,
                        mask_stride_q,
                        mask_stride_k,
                        stride_seq_q,
                        stride_seq_k,
                        stride_d_v,
                        stride_seq_o,
                        qo_len,
                        kv_len,
                        num_qo_heads,
                        num_kv_heads,
                        (qo_len + 127) / 128 * (128 / quant_rows),
                        (kv_len + cta_k - 1) / cta_k,
                        mask_mode,
                        mask_dtype_code,
                        output_dtype_code == 1,
                        sm_scale};
    const void* ptrs[9] = {q, k, v, o, q_scale, k_scale, v_scale, mask, mask_tile_bias};
    // 64 query rows (8 simdgroups) per group up to head_dim 128, 32 rows at 256.
    const int rows = head_dim == 256 ? 32 : 64;
    dk_k_launch(kNames[slot][cta_k == 128], stream, ptrs, 9, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((qo_len + rows - 1) / rows), (NSUInteger)num_qo_heads, (NSUInteger)batch_size),
                MTLSizeMake((NSUInteger)rows * 4, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// FP8 attention with PV skipping
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t k_stride_b;
    int64_t k_stride_s;
    int64_t k_stride_h;
    int64_t rows;
    int32_t skv;
    int32_t hkv;
    int32_t d;
} Fp8PvKParams;

typedef struct {
    int64_t v_stride_b;
    int64_t v_stride_s;
    int64_t v_stride_h;
    int32_t skv;
    int32_t skv_pad64;
    int32_t hkv;
    int32_t d;
} Fp8PvVParams;

typedef struct {
    int64_t q_stride_b;
    int64_t q_stride_s;
    int64_t q_stride_h;
    int64_t o_stride_b;
    int64_t o_stride_s;
    int64_t o_stride_h;
    int32_t sq;
    int32_t skv;
    int32_t skv_pad64;
    int32_t hq;
    int32_t hkv;
    int32_t is_causal;
    int32_t enable_skip;
    int32_t count_skipped;
    int32_t count_total;
    float log2_eps;
    float sm_scale_log2;
} Fp8PvAttnParams;

static size_t fp8pv_align256(size_t x) { return (x + 255u) & ~(size_t)255u; }

// BF16 Q, K, V [B, S, H, head_dim] views (element strides) to BF16 O. The scratch holds FP8 K
// [B, Hkv, Skv, D] and its row scales, FP8 V^T [B, Hkv, D, Skv padded to 64] and its channel
// scales; when it is too small the call splits the batch, then halves the KV heads, as CUDA does.
// A tile is skipped for 16 query rows when every row's tile maximum is more than log2(eps) below
// its running maximum (eps > 0); the optional u64 counters add skipped and visited (tile, 16-row)
// pairs. Returns false for head dims other than 64 / 128, Hq not a multiple of Hkv, a missing
// scratch, or a scratch too small for one KV head.
bool dk_fp8_pvskip_attn_bf16(const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h, const void* k,
                             int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h, const void* v,
                             int64_t v_stride_b, int64_t v_stride_s, int64_t v_stride_h, void* out,
                             int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h, void* k_fp8_scratch,
                             size_t k_fp8_scratch_bytes, int b, int sq, int skv, int hq, int hkv, int head_dim,
                             int is_causal, float pv_skip_eps, uint64_t* skipped_tiles_out, uint64_t* total_tiles_out,
                             void* stream) {
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0) {
        return true;
    }
    if ((hq % hkv) != 0 || (head_dim != 64 && head_dim != 128) || k_fp8_scratch == NULL) {
        return false;
    }
    const int skv_pad64 = ((skv + 63) / 64) * 64;
    const size_t bh_kv = (size_t)b * (size_t)hkv;
    const size_t total_k_rows = bh_kv * (size_t)skv;
    const size_t k_fp8_bytes = fp8pv_align256(total_k_rows * (size_t)head_dim);
    const size_t k_scale_bytes = fp8pv_align256(total_k_rows * sizeof(float));
    const size_t vt_fp8_bytes = fp8pv_align256(bh_kv * (size_t)head_dim * (size_t)skv_pad64);
    const size_t v_scale_bytes = fp8pv_align256(bh_kv * (size_t)head_dim * sizeof(float));
    const size_t v_amax_bytes = fp8pv_align256(bh_kv * (size_t)head_dim * sizeof(uint32_t));
    const size_t total_need = k_fp8_bytes + k_scale_bytes + vt_fp8_bytes + v_scale_bytes + v_amax_bytes;
    if (k_fp8_scratch_bytes < total_need) {
        const uint8_t* qb = (const uint8_t*)q;
        const uint8_t* kb = (const uint8_t*)k;
        const uint8_t* vb = (const uint8_t*)v;
        uint8_t* ob = (uint8_t*)out;
        if (b > 1) {
            for (int bi = 0; bi < b; ++bi) {
                if (!dk_fp8_pvskip_attn_bf16(qb + (int64_t)bi * q_stride_b * 2, q_stride_b, q_stride_s, q_stride_h,
                                             kb + (int64_t)bi * k_stride_b * 2, k_stride_b, k_stride_s, k_stride_h,
                                             vb + (int64_t)bi * v_stride_b * 2, v_stride_b, v_stride_s, v_stride_h,
                                             ob + (int64_t)bi * o_stride_b * 2, o_stride_b, o_stride_s, o_stride_h,
                                             k_fp8_scratch, k_fp8_scratch_bytes, 1, sq, skv, hq, hkv, head_dim,
                                             is_causal, pv_skip_eps, skipped_tiles_out, total_tiles_out, stream)) {
                    return false;
                }
            }
            return true;
        }
        if (hkv > 1) {
            const int ratio = hq / hkv;
            const int ch_hkv = hkv / 2;
            for (int hk0 = 0; hk0 < hkv; hk0 += ch_hkv) {
                const int cur_hkv = (hkv - hk0 < ch_hkv) ? (hkv - hk0) : ch_hkv;
                const int cur_hq = cur_hkv * ratio;
                const int hq0 = hk0 * ratio;
                if (!dk_fp8_pvskip_attn_bf16(qb + (int64_t)hq0 * q_stride_h * 2, q_stride_b, q_stride_s, q_stride_h,
                                             kb + (int64_t)hk0 * k_stride_h * 2, k_stride_b, k_stride_s, k_stride_h,
                                             vb + (int64_t)hk0 * v_stride_h * 2, v_stride_b, v_stride_s, v_stride_h,
                                             ob + (int64_t)hq0 * o_stride_h * 2, o_stride_b, o_stride_s, o_stride_h,
                                             k_fp8_scratch, k_fp8_scratch_bytes, b, sq, skv, cur_hq, cur_hkv,
                                             head_dim, is_causal, pv_skip_eps, skipped_tiles_out, total_tiles_out,
                                             stream)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    uint8_t* k_fp8 = (uint8_t*)k_fp8_scratch;
    float* k_scale = (float*)(k_fp8 + k_fp8_bytes);
    uint8_t* vt_fp8 = k_fp8 + k_fp8_bytes + k_scale_bytes;
    float* v_scale = (float*)(vt_fp8 + vt_fp8_bytes);

    Fp8PvKParams kp = {k_stride_b, k_stride_s, k_stride_h, (int64_t)total_k_rows, skv, hkv, head_dim};
    const void* kptrs[3] = {k, k_fp8, k_scale};
    dk_k_launch("dk_fp8pv_quant_k", stream, kptrs, 3, &kp, sizeof(kp),
                MTLSizeMake((NSUInteger)((total_k_rows + 7) / 8), 1, 1), MTLSizeMake(256, 1, 1), 0);

    Fp8PvVParams vp = {v_stride_b, v_stride_s, v_stride_h, skv, skv_pad64, hkv, head_dim};
    const void* vptrs[3] = {v, vt_fp8, v_scale};
    dk_k_launch("dk_fp8pv_quant_vt", stream, vptrs, 3, &vp, sizeof(vp),
                MTLSizeMake((NSUInteger)((head_dim + 31) / 32), (NSUInteger)bh_kv, 1), MTLSizeMake(256, 1, 1), 0);

    const int enable_skip = pv_skip_eps > 0.0f ? 1 : 0;
    Fp8PvAttnParams ap = {q_stride_b,
                          q_stride_s,
                          q_stride_h,
                          o_stride_b,
                          o_stride_s,
                          o_stride_h,
                          sq,
                          skv,
                          skv_pad64,
                          hq,
                          hkv,
                          is_causal != 0,
                          enable_skip,
                          skipped_tiles_out != NULL,
                          total_tiles_out != NULL,
                          enable_skip ? log2f(pv_skip_eps) : -1e30f,
                          (1.0f / sqrtf((float)head_dim)) * 1.4426950408889634f};
    const void* aptrs[8] = {q, k_fp8, k_scale, vt_fp8, v_scale, out, skipped_tiles_out, total_tiles_out};
    dk_k_launch(head_dim == 64 ? "dk_fp8pv_attn_d64" : "dk_fp8pv_attn_d128", stream, aptrs, 8, &ap, sizeof(ap),
                MTLSizeMake((NSUInteger)((sq + 63) / 64), (NSUInteger)hq, (NSUInteger)b), MTLSizeMake(128, 1, 1), 0);
    return true;
}
