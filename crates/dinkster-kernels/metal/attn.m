// Metal launchers for dense attention (`attn.metal`) and the LLM decode helpers
// (`attn_decode.metal`). Params structs mirror their MSL counterparts field for field.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

// ---------------------------------------------------------------------------------------------
// Flash attention
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t q_stride_b;
    int64_t q_stride_s;
    int64_t q_stride_h;
    int64_t k_stride_b;
    int64_t k_stride_s;
    int64_t k_stride_h;
    int64_t v_stride_b;
    int64_t v_stride_s;
    int64_t v_stride_h;
    int64_t o_stride_b;
    int64_t o_stride_s;
    int64_t o_stride_h;
    int32_t sq;
    int32_t skv;
    int32_t hq;
    int32_t hkv;
    int32_t head_dim;
    int32_t is_causal;
    int32_t vec8;
    float scale_log2;
} DkAttnFlashParams;

// Exact FlashAttention-2 forward over [B, S, H, head_dim] views with element strides for batch,
// sequence and head of Q, K, V and O. Returns false for shapes no kernel covers (head_dim outside
// 1..256, an empty problem, or Hq not a multiple of Hkv) so callers take their next path.
bool dk_fa2_fwd(const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h, const void* k,
                int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h, const void* v, int64_t v_stride_b,
                int64_t v_stride_s, int64_t v_stride_h, void* out, int64_t o_stride_b, int64_t o_stride_s,
                int64_t o_stride_h, int b, int sq, int skv, int hq, int hkv, int head_dim, int is_bf16, int is_causal,
                void* stream) {
    // SD1.5's head sizes 40 and 80 have their own kernels so they do not pad to 64 and 96.
    static const int kDims[] = {32, 40, 64, 80, 96, 128, 160, 192, 256};
    static const char* const kBf16[] = {"dk_flash_attn_bf16_d32",  "dk_flash_attn_bf16_d40",  "dk_flash_attn_bf16_d64",
                                        "dk_flash_attn_bf16_d80",  "dk_flash_attn_bf16_d96",  "dk_flash_attn_bf16_d128",
                                        "dk_flash_attn_bf16_d160", "dk_flash_attn_bf16_d192", "dk_flash_attn_bf16_d256"};
    static const char* const kF16[] = {"dk_flash_attn_f16_d32",  "dk_flash_attn_f16_d40",  "dk_flash_attn_f16_d64",
                                       "dk_flash_attn_f16_d80",  "dk_flash_attn_f16_d96",  "dk_flash_attn_f16_d128",
                                       "dk_flash_attn_f16_d160", "dk_flash_attn_f16_d192", "dk_flash_attn_f16_d256"};
    if (head_dim <= 0 || head_dim > 256 || b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || hq % hkv != 0) {
        return false;
    }
    int slot = 0;
    while (kDims[slot] < head_dim) {
        ++slot;
    }
    // Device pointers are buffer contents addresses, so host alignment is device alignment.
    const int64_t elems = (int64_t)head_dim | q_stride_b | q_stride_s | q_stride_h | k_stride_b | k_stride_s |
                          k_stride_h | v_stride_b | v_stride_s | v_stride_h;
    const int vec8 = (elems & 7) == 0 && (((uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15) == 0;
    DkAttnFlashParams p = {q_stride_b, q_stride_s, q_stride_h, k_stride_b, k_stride_s, k_stride_h,
                           v_stride_b, v_stride_s, v_stride_h, o_stride_b, o_stride_s, o_stride_h,
                           sq,         skv,        hq,         hkv,        head_dim,   is_causal != 0,
                           vec8,       (1.0f / sqrtf((float)head_dim)) * 1.4426950408889634f};
    const void* ptrs[4] = {q, k, v, out};
    // Matches the kernels in attn.metal: native BF16 at head dim 128 covers 64 query rows.
    const int rows = (is_bf16 != 0 && kDims[slot] == 128 && dk_k_native_bf16(stream)) ? 64 : 32;
    dk_k_launch(is_bf16 != 0 ? kBf16[slot] : kF16[slot], stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((sq + rows - 1) / rows), (NSUInteger)b * (NSUInteger)hq, 1),
                MTLSizeMake((NSUInteger)rows * 4, 1, 1), 0);
    return true;
}

// Heads packed at head_dim in Q / K / V rows and a contiguous [B, Sq, Hq, head_dim] output.
// Returns 0 on success (an empty batch, query or head count is a no-op) and -1 for shapes no
// kernel covers.
static int dk_attn_flash_packed(int is_bf16, const void* q, int64_t q_stride_b, int64_t q_stride_s, const void* k,
                                int64_t k_stride_b, int64_t k_stride_s, const void* v, int64_t v_stride_b,
                                int64_t v_stride_s, void* out, int b, int sq, int skv, int hq, int hkv, int head_dim,
                                int is_causal, void* stream) {
    if (head_dim <= 0 || head_dim > 256 || hkv <= 0 || hq % hkv != 0) {
        return -1;
    }
    if (b <= 0 || sq <= 0 || hq <= 0 || skv <= 0) {
        return 0;
    }
    const int64_t o_stride_s = (int64_t)hq * head_dim;
    dk_fa2_fwd(q, q_stride_b, q_stride_s, head_dim, k, k_stride_b, k_stride_s, head_dim, v, v_stride_b, v_stride_s,
               head_dim, out, (int64_t)sq * o_stride_s, o_stride_s, head_dim, b, sq, skv, hq, hkv, head_dim, is_bf16,
               is_causal, stream);
    return 0;
}

int dk_flash_attn_bf16(const void* q, int64_t q_stride_b, int64_t q_stride_s, const void* k, int64_t k_stride_b,
                       int64_t k_stride_s, const void* v, int64_t v_stride_b, int64_t v_stride_s, void* out, int B,
                       int Sq, int Skv, int Hq, int Hkv, int head_dim, int is_causal, void* stream) {
    return dk_attn_flash_packed(1, q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s,
                                out, B, Sq, Skv, Hq, Hkv, head_dim, is_causal, stream);
}

int dk_flash_attn_f16(const void* q, int64_t q_stride_b, int64_t q_stride_s, const void* k, int64_t k_stride_b,
                      int64_t k_stride_s, const void* v, int64_t v_stride_b, int64_t v_stride_s, void* out, int B,
                      int Sq, int Skv, int Hq, int Hkv, int head_dim, int is_causal, void* stream) {
    return dk_attn_flash_packed(0, q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s,
                                out, B, Sq, Skv, Hq, Hkv, head_dim, is_causal, stream);
}

// ---------------------------------------------------------------------------------------------
// Per-row SDPA and the T5 bias
// ---------------------------------------------------------------------------------------------

typedef struct {
    int32_t s;
    int32_t dh;
    int32_t is_causal;
    float scale;
} DkAttnSdpaF32Params;

void dk_sdpa_f32(const float* q, const float* k, const float* v, float* out, int B, int H, int S, int Dh,
                 int is_causal, void* stream) {
    if (B <= 0 || H <= 0 || S <= 0 || Dh <= 0) {
        return;
    }
    DkAttnSdpaF32Params p = {S, Dh, is_causal, 1.0f / sqrtf((float)Dh)};
    const void* ptrs[4] = {q, k, v, out};
    dk_k_launch("dk_sdpa_f32", stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)S, (NSUInteger)B * (NSUInteger)H, 1), MTLSizeMake(32, 1, 1), 0);
}

typedef struct {
    int64_t q_s_stride;
    int64_t k_s_stride;
    int64_t v_s_stride;
    int32_t s_len;
    int32_t heads;
    int32_t head_dim;
    int32_t is_causal;
    int32_t bias_heads;
    int32_t has_bias;
    int32_t has_valid_lens;
    float sm_scale;
} DkAttnRowSdpaParams;

void dk_strided_sdpa_f32(const float* q, int64_t q_s_stride, const float* k, int64_t k_s_stride, const float* v,
                         int64_t v_s_stride, float* out, int b_count, int s_len, int heads, int head_dim,
                         float sm_scale, int is_causal, void* stream) {
    if (b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128) {
        return;
    }
    DkAttnRowSdpaParams p = {q_s_stride, k_s_stride, v_s_stride, s_len, heads, head_dim, is_causal, 0, 0, 0,
                             sm_scale};
    const void* ptrs[4] = {q, k, v, out};
    dk_k_launch("dk_strided_sdpa_f32", stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)s_len, (NSUInteger)heads, (NSUInteger)b_count), MTLSizeMake(128, 1, 1), 0);
}

void dk_masked_biased_sdpa_bf16(const void* q_bf16, int64_t q_s_stride, const void* k_bf16, int64_t k_s_stride,
                                const void* v_bf16, int64_t v_s_stride, const float* bias_f32, int bias_heads,
                                const int32_t* valid_lens_dev, void* out_bf16, int b_count, int s_len, int heads,
                                int head_dim, float sm_scale, int is_causal, void* stream) {
    if (b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128) {
        return;
    }
    DkAttnRowSdpaParams p = {q_s_stride, k_s_stride,       v_s_stride,         s_len,   heads, head_dim, is_causal,
                             bias_heads, bias_f32 != NULL, valid_lens_dev != NULL, sm_scale};
    const void* ptrs[6] = {q_bf16, k_bf16, v_bf16, bias_f32, valid_lens_dev, out_bf16};
    dk_k_launch("dk_masked_biased_sdpa_bf16", stream, ptrs, 6, &p, sizeof(p),
                MTLSizeMake((NSUInteger)s_len, (NSUInteger)heads, (NSUInteger)b_count), MTLSizeMake(128, 1, 1), 0);
}

typedef struct {
    uint64_t total;
    int32_t s_len;
    int32_t heads;
    int32_t num_buckets;
    int32_t max_distance;
} DkAttnT5BiasParams;

void dk_t5_rel_pos_bias_f32(const float* rel_table_f32, float* out_bias_f32, int s_len, int heads, int num_buckets,
                            int max_distance, void* stream) {
    const int64_t total = (int64_t)heads * s_len * s_len;
    if (total <= 0) {
        return;
    }
    DkAttnT5BiasParams p = {(uint64_t)total, s_len, heads, num_buckets, max_distance};
    const void* ptrs[2] = {rel_table_f32, out_bias_f32};
    dk_k_linear("dk_t5_rel_pos_bias_f32", stream, ptrs, 2, &p, sizeof(p), p.total);
}

// ---------------------------------------------------------------------------------------------
// LLM decode helpers
// ---------------------------------------------------------------------------------------------

typedef struct {
    int32_t vocab_size;
    int32_t dim;
    int32_t w_scale_is_scalar;
    int32_t is_int8;
    int32_t convrot_group_size;
} DkAttnEmbedParams;

void dk_llm_embed_gather_bf16(const void* weight, const float* w_scales, int w_scale_is_scalar, int is_int8,
                              int convrot_group_size, const int32_t* token_ids_dev, void* out_bf16, int num_tokens,
                              int vocab_size, int dim, void* stream) {
    if (num_tokens <= 0 || dim <= 0) {
        return;
    }
    DkAttnEmbedParams p = {vocab_size, dim, w_scale_is_scalar, is_int8, convrot_group_size};
    const void* ptrs[4] = {weight, w_scales, token_ids_dev, out_bf16};
    dk_k_launch("dk_llm_embed_gather_bf16", stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)num_tokens, (NSUInteger)((dim + 255) / 256), 1), MTLSizeMake(256, 1, 1), 0);
}

void dk_llm_embed_gather_fp8_bf16(const uint8_t* w_fp8, const float* w_scales, int w_scale_is_scalar,
                                  const int32_t* token_ids_dev, void* out_bf16, int num_tokens, int vocab_size,
                                  int dim, void* stream) {
    if (num_tokens <= 0 || dim <= 0) {
        return;
    }
    DkAttnEmbedParams p = {vocab_size, dim, w_scale_is_scalar, 0, 0};
    const void* ptrs[4] = {w_fp8, w_scales, token_ids_dev, out_bf16};
    dk_k_launch("dk_llm_embed_gather_fp8_bf16", stream, ptrs, 4, &p, sizeof(p),
                MTLSizeMake((NSUInteger)num_tokens, (NSUInteger)((dim + 255) / 256), 1), MTLSizeMake(256, 1, 1), 0);
}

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
    int64_t src_row_stride;
    uint64_t total;
    int32_t start_pos;
    int32_t kv_width;
} DkAttnKvWriteParams;

void dk_kv_cache_write_prefill_bf16(const void* k_src, const void* v_src, int64_t src_row_stride, void* k_cache,
                                    void* v_cache, int start_pos, int seq_len, int kv_width, void* stream) {
    const int64_t total = (int64_t)seq_len * kv_width;
    if (total <= 0) {
        return;
    }
    DkAttnKvWriteParams p = {src_row_stride, (uint64_t)total, start_pos, kv_width};
    const void* ptrs[4] = {k_src, v_src, k_cache, v_cache};
    dk_k_linear("dk_kv_cache_write_prefill_bf16", stream, ptrs, 4, &p, sizeof(p), p.total);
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
    // Four simdgroup partial output rows of head_dim floats, rounded up to Metal's 16-byte granule.
    const NSUInteger tgmem = ((NSUInteger)4 * (NSUInteger)head_dim * sizeof(float) + 15) & ~(NSUInteger)15;
    dk_k_launch("dk_gqa_decode_fallback_bf16", stream, ptrs, 7, &p, sizeof(p), MTLSizeMake((NSUInteger)hq, 1, 1),
                MTLSizeMake(128, 1, 1), tgmem);
}

typedef struct {
    int32_t max_steps;
    int32_t do_sample;
    int32_t top_k;
    float temperature;
    float top_p;
} DkAttnSampleParams;

// `sampler_scratch_dev` holds 256 candidate values (FP32) followed by their 256 indices (INT32).
void dk_llm_sample_token_bf16(const void* logits_bf16, void* sampler_scratch_dev, int32_t* cur_tok_dev,
                              int32_t* gen_ids_dev, int32_t* step_idx_dev, int32_t* cache_pos_dev,
                              uint64_t* rng_state_dev, int vocab_size, int max_steps, int do_sample, float temperature,
                              int top_k, float top_p, void* stream) {
    if (vocab_size <= 0) {
        return;
    }
    float* cand_vals = (float*)sampler_scratch_dev;
    int32_t* cand_idxs = (int32_t*)(cand_vals + 256);
    int32_t vocab = vocab_size;
    const void* top4_ptrs[3] = {logits_bf16, cand_vals, cand_idxs};
    dk_k_launch("dk_llm_sample_token_bf16_top4", stream, top4_ptrs, 3, &vocab, sizeof(vocab), MTLSizeMake(64, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
    DkAttnSampleParams p = {max_steps, do_sample, top_k, temperature, top_p};
    const void* pick_ptrs[7] = {cand_vals, cand_idxs, cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev,
                                rng_state_dev};
    dk_k_launch("dk_llm_sample_token_bf16_pick", stream, pick_ptrs, 7, &p, sizeof(p), MTLSizeMake(1, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}
