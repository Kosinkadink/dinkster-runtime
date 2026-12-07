// SPDX-License-Identifier: BSD-3-Clause
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <algorithm>

#ifdef COMFY_HAVE_CUTLASS
#include "fa2_config.h"
#include "cutlass/numeric_types.h"
#include "hardware_info.h"
#include "flash.h"

namespace {

constexpr float kLog2e = 1.4426950408889634074f;

inline int round_up_mult(int x, int m) {
    return ((x + m - 1) / m) * m;
}

inline int choose_splitkv_splits(int batch_nheads_mblocks, int max_k_blocks, int num_sm) {
    if (max_k_blocks <= 1) {
        return 1;
    }
    int max_splits = std::min({128, max_k_blocks, std::max(1, num_sm)});
    float best_eff = 0.0f;
    std::vector<float> eff;
    eff.reserve(max_splits);
    for (int s = 1; s <= max_splits; ++s) {
        float n_waves = float(batch_nheads_mblocks * s) / float(num_sm);
        float e = n_waves / std::ceil(n_waves);
        if (e > best_eff) {
            best_eff = e;
        }
        eff.push_back(e);
    }
    for (int s = 1; s <= max_splits; ++s) {
        if (eff[s - 1] >= 0.85f * best_eff) {
            return s;
        }
    }
    return 1;
}

} // namespace
#endif

extern "C" {

bool dk_has_cute_fa2() {
#ifdef COMFY_HAVE_CUTLASS
    return true;
#else
    return false;
#endif
}

// High-occupancy CUTLASS CuTe FlashAttention-2 forward (`hdim=64` or `128`, `BF16` or `FP16`, `2` CTAs/SM on Ada & Blackwell!).
// Zero LSE HBM write (`softmax_lse_ptr = nullptr`), saving `[B, H, Sq] * 4` bytes vs PyTorch cuDNN SDPA!
bool dk_fa2_fwd(
    const void* q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const void* k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const void* v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    void* out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int is_bf16,
    int is_causal,
    void* stream
) {
#ifdef COMFY_HAVE_CUTLASS
    if ((head_dim != 64 && head_dim != 128) || b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    (void)cc_minor;
    if (cc_major < 8) {
        return false;
    }

    dk_fa2::Flash_fwd_params params = {};
    params.is_bf16 = (is_bf16 != 0);
    params.q_ptr = const_cast<void*>(q);
    params.k_ptr = const_cast<void*>(k);
    params.v_ptr = const_cast<void*>(v);
    params.o_ptr = out;

    params.q_batch_stride = q_stride_b;
    params.q_row_stride = q_stride_s;
    params.q_head_stride = q_stride_h;

    params.k_batch_stride = k_stride_b;
    params.k_row_stride = k_stride_s;
    params.k_head_stride = k_stride_h;

    params.v_batch_stride = v_stride_b;
    params.v_row_stride = v_stride_s;
    params.v_head_stride = v_stride_h;

    params.o_batch_stride = o_stride_b;
    params.o_row_stride = o_stride_s;
    params.o_head_stride = o_stride_h;

    params.b = b;
    params.h = hq;
    params.h_k = hkv;
    params.h_h_k_ratio = hq / hkv;
    params.seqlen_q = sq;
    params.seqlen_k = skv;
    params.seqlen_q_rounded = round_up_mult(sq, 128);
    params.seqlen_k_rounded = round_up_mult(skv, 128);
    params.d = head_dim;
    params.d_rounded = head_dim;

    const float scale = 1.0f / std::sqrt(float(head_dim));
    params.scale_softmax = scale;
    params.scale_softmax_log2 = scale * kLog2e;
    params.softcap = 0.0f;

    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    params.scale_softmax_rp_dropout = scale;

    params.is_causal = (is_causal != 0);
    params.window_size_left = -1;
    params.window_size_right = params.is_causal ? 0 : -1;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (head_dim == 64) {
        if (params.is_bf16) {
            if (params.is_causal) {
                dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 64, true>(params, cu_stream);
            } else {
                dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 64, false>(params, cu_stream);
            }
        } else {
            if (params.is_causal) {
                dk_fa2::run_mha_fwd_<cutlass::half_t, 64, true>(params, cu_stream);
            } else {
                dk_fa2::run_mha_fwd_<cutlass::half_t, 64, false>(params, cu_stream);
            }
        }
        return true;
    }
    if (head_dim == 128) {
        if (params.is_bf16) {
            if (params.is_causal) {
                dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 128, true>(params, cu_stream);
            } else {
                dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 128, false>(params, cu_stream);
            }
        } else {
            if (params.is_causal) {
                dk_fa2::run_mha_fwd_<cutlass::half_t, 128, true>(params, cu_stream);
            } else {
                dk_fa2::run_mha_fwd_<cutlass::half_t, 128, false>(params, cu_stream);
            }
        }
        return true;
    }
    return false;
#else
    (void)q; (void)q_stride_b; (void)q_stride_s; (void)q_stride_h;
    (void)k; (void)k_stride_b; (void)k_stride_s; (void)k_stride_h;
    (void)v; (void)v_stride_b; (void)v_stride_s; (void)v_stride_h;
    (void)out; (void)o_stride_b; (void)o_stride_s; (void)o_stride_h;
    (void)b; (void)sq; (void)skv; (void)hq; (void)hkv; (void)head_dim;
    (void)is_bf16; (void)is_causal; (void)stream;
    return false;
#endif
}

// Returns required byte size for `splitkv_scratch` (`lse_accum` + `o_accum`, up to 128 splits).
size_t dk_fa2_splitkv_scratch_bytes(int b, int hq, int head_dim, int max_splits) {
    int ms = std::max(1, std::min(128, max_splits));
    size_t elems = size_t(ms) * size_t(std::max(1, b)) * size_t(std::max(1, hq));
    size_t lse_bytes = ((elems * sizeof(float)) + 255) & ~size_t(255);
    size_t o_bytes = ((elems * size_t(std::max(1, head_dim)) * sizeof(float)) + 255) & ~size_t(255);
    return lse_bytes + o_bytes;
}

// Tensor-Core GQA Split-KV FlashDecoding with device-resident `const int32_t* cache_pos_dev`
// and optional fused KV-cache append (`knew_ptr`, `vnew_ptr`). 100% `CUgraph`-capturable!
// - `q`: `[b, 1, hq, head_dim]` contiguous
// - `k_cache`, `v_cache`: `[b, max_kv_len, hkv, head_dim]` (with arbitrary `kv_stride_b`, `kv_stride_s`, `kv_stride_h`)
// - `k_new`, `v_new`: optional `[b, 1, hkv, head_dim]` (with `knew_stride_s`, `knew_stride_h`); if non-null, writes `k_new`/`v_new` into `k_cache[*cache_pos_dev]` and attends over `0 .. *cache_pos_dev + 1`!
// - If `k_new` is null, attends over `0 .. *cache_pos_dev`!
bool dk_fa2_splitkv_decode(
    const void* q,
    void* k_cache,
    void* v_cache,
    int64_t kv_stride_b,
    int64_t kv_stride_s,
    int64_t kv_stride_h,
    const void* k_new,
    const void* v_new,
    int64_t knew_stride_b,
    int64_t knew_stride_s,
    int64_t knew_stride_h,
    const int32_t* cache_pos_dev,
    void* out,
    void* splitkv_scratch,
    int b,
    int max_kv_len,
    int hq,
    int hkv,
    int head_dim,
    int num_splits_override,
    int is_bf16,
    void* stream
) {
#ifdef COMFY_HAVE_CUTLASS
    if ((head_dim != 64 && head_dim != 128) || b <= 0 || max_kv_len <= 0 || hq <= 0 || hkv <= 0 || (hq % hkv) != 0 || cache_pos_dev == nullptr || splitkv_scratch == nullptr) {
        return false;
    }
    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    (void)cc_minor;
    if (cc_major < 8) {
        return false;
    }

    dk_fa2::Flash_fwd_params params = {};
    params.is_bf16 = (is_bf16 != 0);
    params.q_ptr = const_cast<void*>(q);
    params.k_ptr = k_cache;
    params.v_ptr = v_cache;
    params.o_ptr = out;

    const int ngroups = hq / hkv;
    const bool swap_gqa = (ngroups > 1);
    const int eff_sq = swap_gqa ? ngroups : 1;
    const int eff_h = swap_gqa ? hkv : hq;

    params.q_batch_stride = int64_t(hq) * head_dim;
    params.q_row_stride = swap_gqa ? head_dim : int64_t(hq) * head_dim;
    params.q_head_stride = swap_gqa ? int64_t(ngroups) * head_dim : head_dim;

    params.o_batch_stride = int64_t(hq) * head_dim;
    params.o_row_stride = params.q_row_stride;
    params.o_head_stride = params.q_head_stride;

    params.k_batch_stride = kv_stride_b;
    params.k_row_stride = kv_stride_s;
    params.k_head_stride = kv_stride_h;
    params.v_batch_stride = kv_stride_b;
    params.v_row_stride = kv_stride_s;
    params.v_head_stride = kv_stride_h;

    params.b = b;
    params.h = eff_h;
    params.h_k = hkv;
    params.h_h_k_ratio = eff_h / hkv;
    params.seqlen_q = eff_sq;
    params.seqlen_k = max_kv_len;
    params.seqlen_q_rounded = round_up_mult(eff_sq, 128);
    params.seqlen_k_rounded = round_up_mult(max_kv_len, 128);
    params.d = head_dim;
    params.d_rounded = head_dim;
    params.seqlenq_ngroups_swapped = swap_gqa;

    const float scale = 1.0f / std::sqrt(float(head_dim));
    params.scale_softmax = scale;
    params.scale_softmax_log2 = scale * kLog2e;
    params.softcap = 0.0f;
    params.p_dropout = 1.0f;
    params.p_dropout_in_uint8_t = 255;
    params.rp_dropout = 1.0f;
    params.scale_softmax_rp_dropout = scale;

    params.is_causal = false;
    params.window_size_left = -1;
    params.window_size_right = -1;

    params.cu_seqlens_k = const_cast<int*>(cache_pos_dev);
    params.is_seqlens_k_cumulative = false;

    if (k_new != nullptr && v_new != nullptr) {
        params.seqlen_knew = 1;
        params.knew_ptr = const_cast<void*>(k_new);
        params.vnew_ptr = const_cast<void*>(v_new);
        params.knew_batch_stride = knew_stride_b;
        params.vnew_batch_stride = knew_stride_b;
        params.knew_row_stride = knew_stride_s;
        params.vnew_row_stride = knew_stride_s;
        params.knew_head_stride = knew_stride_h;
        params.vnew_head_stride = knew_stride_h;
    }

    const int k_block_n = (head_dim <= 64) ? 256 : 128;
    const int max_k_blocks = (max_kv_len + k_block_n - 1) / k_block_n;
    const int num_m_blocks = (eff_sq + 63) / 64;
    const int num_sm = get_num_sm(get_current_device());
    int splits = (num_splits_override >= 1)
        ? std::min(128, std::min(num_splits_override, std::max(1, max_k_blocks)))
        : choose_splitkv_splits(b * eff_h * num_m_blocks, max_k_blocks, num_sm);
    if (splits < 2) {
        // Ensure at least 2 splits when max_k_blocks >= 2 so `kBlockN=128/256` Split-KV path is used consistently
        splits = (max_k_blocks >= 2) ? 2 : 1;
    }
    params.num_splits = splits;

    if (splits > 1) {
        size_t elems = size_t(splits) * size_t(b) * size_t(hq);
        size_t lse_bytes = ((elems * sizeof(float)) + 255) & ~size_t(255);
        uint8_t* base = reinterpret_cast<uint8_t*>(splitkv_scratch);
        params.softmax_lseaccum_ptr = base;
        params.oaccum_ptr = base + lse_bytes;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    if (head_dim == 64) {
        if (params.is_bf16) {
            dk_fa2::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 64, false>(params, cu_stream);
        } else {
            dk_fa2::run_mha_fwd_splitkv_dispatch<cutlass::half_t, 64, false>(params, cu_stream);
        }
        return true;
    }
    if (head_dim == 128) {
        if (params.is_bf16) {
            dk_fa2::run_mha_fwd_splitkv_dispatch<cutlass::bfloat16_t, 128, false>(params, cu_stream);
        } else {
            dk_fa2::run_mha_fwd_splitkv_dispatch<cutlass::half_t, 128, false>(params, cu_stream);
        }
        return true;
    }
    return false;
#else
    (void)q; (void)k_cache; (void)v_cache; (void)kv_stride_b; (void)kv_stride_s; (void)kv_stride_h;
    (void)k_new; (void)v_new; (void)knew_stride_b; (void)knew_stride_s; (void)knew_stride_h;
    (void)cache_pos_dev; (void)out; (void)splitkv_scratch; (void)b; (void)max_kv_len;
    (void)hq; (void)hkv; (void)head_dim; (void)num_splits_override; (void)is_bf16; (void)stream;
    return false;
#endif
}

} // extern "C"
