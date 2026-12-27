// SPDX-License-Identifier: BSD-3-Clause
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>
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

template<int D_PAD, int S_PAD, int NWARPS>
struct __align__(16) ShortSeqWarpSmem {
    static constexpr int D_STRIDE = D_PAD + 8;
    static constexpr int P_STRIDE = S_PAD + 8;
    union {
        __nv_bfloat16 q[S_PAD * D_STRIDE];
        float s[S_PAD * S_PAD];
    } u;
    __nv_bfloat16 b[S_PAD * D_STRIDE];
    __nv_bfloat16 p[S_PAD * P_STRIDE];
};

template<int D_PAD, int S_PAD, int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) fa2_short_seq_wmma_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const __nv_bfloat16* __restrict__ k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const __nv_bfloat16* __restrict__ v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    __nv_bfloat16* __restrict__ out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int b,
    int sq,
    int skv,
    int hq,
    int h_h_k_ratio,
    int head_dim,
    float scale
) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace nvcuda;
    constexpr int D_STRIDE = ShortSeqWarpSmem<D_PAD, S_PAD, NWARPS>::D_STRIDE;
    constexpr int P_STRIDE = ShortSeqWarpSmem<D_PAD, S_PAD, NWARPS>::P_STRIDE;
    constexpr int D_VEC = D_PAD / 8;
    __shared__ ShortSeqWarpSmem<D_PAD, S_PAD, NWARPS> smem[NWARPS];

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t head_idx = int64_t(blockIdx.x) * NWARPS + warp_id;
    if (head_idx >= int64_t(b) * int64_t(hq)) {
        return;
    }

    auto& ws = smem[warp_id];
    const int bidb = int(head_idx / hq);
    const int bidh = int(head_idx - int64_t(bidb) * hq);
    const int bidh_kv = bidh / h_h_k_ratio;

    const __nv_bfloat16* gQ = q + int64_t(bidb) * q_stride_b + int64_t(bidh) * q_stride_h;
    const __nv_bfloat16* gK = k + int64_t(bidb) * k_stride_b + int64_t(bidh_kv) * k_stride_h;
    const __nv_bfloat16* gV = v + int64_t(bidb) * v_stride_b + int64_t(bidh_kv) * v_stride_h;
    __nv_bfloat16* gO = out + int64_t(bidb) * o_stride_b + int64_t(bidh) * o_stride_h;

    const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
    const bool vec16 = ((reinterpret_cast<uintptr_t>(gQ)
                       | reinterpret_cast<uintptr_t>(gK)
                       | reinterpret_cast<uintptr_t>(gV)
                       | reinterpret_cast<uintptr_t>(gO)) & 15u) == 0u
                    && ((q_stride_s | k_stride_s | v_stride_s | o_stride_s) & 7) == 0;

    if (vec16) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int v_idx = lane; v_idx < S_PAD * D_VEC; v_idx += 32) {
            const int r = v_idx / D_VEC;
            const int c = (v_idx - r * D_VEC) * 8;
            *reinterpret_cast<uint4*>(&ws.u.q[r * D_STRIDE + c]) =
                (r < sq && c < head_dim) ? *reinterpret_cast<const uint4*>(&gQ[int64_t(r) * q_stride_s + c]) : zero4;
            *reinterpret_cast<uint4*>(&ws.b[r * D_STRIDE + c]) =
                (r < skv && c < head_dim) ? *reinterpret_cast<const uint4*>(&gK[int64_t(r) * k_stride_s + c]) : zero4;
        }
    } else {
        for (int idx = lane; idx < S_PAD * D_PAD; idx += 32) {
            const int r = idx / D_PAD;
            const int c = idx - r * D_PAD;
            ws.u.q[r * D_STRIDE + c] = (r < sq && c < head_dim) ? gQ[int64_t(r) * q_stride_s + c] : zero_bf16;
            ws.b[r * D_STRIDE + c]   = (r < skv && c < head_dim) ? gK[int64_t(r) * k_stride_s + c] : zero_bf16;
        }
    }
    __syncwarp();

    constexpr int M_TILES = S_PAD / 16;
    constexpr int N_TILES = S_PAD / 16;
    constexpr int K_TILES = D_PAD / 16;

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_s[M_TILES][N_TILES];
    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            wmma::fill_fragment(acc_s[mi][ni], 0.0f);
        }
    }

    #pragma unroll
    for (int kd = 0; kd < K_TILES; ++kd) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_q[M_TILES];
        #pragma unroll
        for (int mi = 0; mi < M_TILES; ++mi) {
            wmma::load_matrix_sync(frag_q[mi], ws.u.q + (mi * 16) * D_STRIDE + kd * 16, D_STRIDE);
        }
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::col_major> frag_kt;
            wmma::load_matrix_sync(frag_kt, ws.b + (ni * 16) * D_STRIDE + kd * 16, D_STRIDE);
            #pragma unroll
            for (int mi = 0; mi < M_TILES; ++mi) {
                wmma::mma_sync(acc_s[mi][ni], frag_q[mi], frag_kt, acc_s[mi][ni]);
            }
        }
    }
    __syncwarp();

    #pragma unroll
    for (int mi = 0; mi < M_TILES; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            wmma::store_matrix_sync(ws.u.s + (mi * 16) * S_PAD + ni * 16, acc_s[mi][ni], S_PAD, wmma::mem_row_major);
        }
    }
    if (vec16) {
        const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (int v_idx = lane; v_idx < S_PAD * D_VEC; v_idx += 32) {
            const int r = v_idx / D_VEC;
            const int c = (v_idx - r * D_VEC) * 8;
            *reinterpret_cast<uint4*>(&ws.b[r * D_STRIDE + c]) =
                (r < skv && c < head_dim) ? *reinterpret_cast<const uint4*>(&gV[int64_t(r) * v_stride_s + c]) : zero4;
        }
    } else {
        for (int idx = lane; idx < S_PAD * D_PAD; idx += 32) {
            const int r = idx / D_PAD;
            const int c = idx - r * D_PAD;
            ws.b[r * D_STRIDE + c] = (r < skv && c < head_dim) ? gV[int64_t(r) * v_stride_s + c] : zero_bf16;
        }
    }
    __syncwarp();

    constexpr int HALF_COLS = S_PAD / 2;
    const int sub = lane & 1;
    #pragma unroll
    for (int r_base = 0; r_base < S_PAD; r_base += 16) {
        const int r = r_base + (lane >> 1);
        float vals[HALF_COLS];
        float m_local = -INFINITY;
        #pragma unroll
        for (int j = 0; j < HALF_COLS; ++j) {
            const int c = sub * HALF_COLS + j;
            const float v_raw = (r < sq && c < skv) ? (ws.u.s[r * S_PAD + c] * scale) : -INFINITY;
            vals[j] = v_raw;
            m_local = fmaxf(m_local, v_raw);
        }
        const float m_row = fmaxf(m_local, __shfl_xor_sync(0xffffffff, m_local, 1));
        float sum_local = 0.0f;
        #pragma unroll
        for (int j = 0; j < HALF_COLS; ++j) {
            const int c = sub * HALF_COLS + j;
            const float e_val = (r < sq && c < skv) ? __expf(vals[j] - m_row) : 0.0f;
            vals[j] = e_val;
            sum_local += e_val;
        }
        const float sum_row = sum_local + __shfl_xor_sync(0xffffffff, sum_local, 1);
        const float inv_sum = (sum_row > 0.0f) ? (1.0f / sum_row) : 0.0f;
        #pragma unroll
        for (int j = 0; j < HALF_COLS; ++j) {
            const int c = sub * HALF_COLS + j;
            ws.p[r * P_STRIDE + c] = (r < sq) ? __float2bfloat16(vals[j] * inv_sum) : zero_bf16;
        }
    }
    __syncwarp();

    for (int mi = 0; mi < M_TILES; ++mi) {
        if (mi * 16 >= sq) {
            break;
        }
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_p[N_TILES];
        #pragma unroll
        for (int ni = 0; ni < N_TILES; ++ni) {
            wmma::load_matrix_sync(frag_p[ni], ws.p + (mi * 16) * P_STRIDE + ni * 16, P_STRIDE);
        }
        for (int di = 0; di < K_TILES; ++di) {
            if (di * 16 >= head_dim) {
                break;
            }
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc_o;
            wmma::fill_fragment(acc_o, 0.0f);
            #pragma unroll
            for (int ni = 0; ni < N_TILES; ++ni) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __nv_bfloat16, wmma::row_major> frag_v;
                wmma::load_matrix_sync(frag_v, ws.b + (ni * 16) * D_STRIDE + di * 16, D_STRIDE);
                wmma::mma_sync(acc_o, frag_p[ni], frag_v, acc_o);
            }
            wmma::store_matrix_sync(ws.u.s, acc_o, 16, wmma::mem_row_major);
            __syncwarp();
            if (vec16) {
                const int r = lane >> 1;
                const int c0 = (lane & 1) * 8;
                const int gr = mi * 16 + r;
                const int gc = di * 16 + c0;
                if (gr < sq && gc < head_dim) {
                    const float* sr = &ws.u.s[r * 16 + c0];
                    union {
                        uint4 u;
                        __nv_bfloat162 b2[4];
                    } pack;
                    pack.b2[0] = __floats2bfloat162_rn(sr[0], sr[1]);
                    pack.b2[1] = __floats2bfloat162_rn(sr[2], sr[3]);
                    pack.b2[2] = __floats2bfloat162_rn(sr[4], sr[5]);
                    pack.b2[3] = __floats2bfloat162_rn(sr[6], sr[7]);
                    *reinterpret_cast<uint4*>(&gO[int64_t(gr) * o_stride_s + gc]) = pack.u;
                }
            } else {
                for (int idx = lane; idx < 256; idx += 32) {
                    const int r = idx >> 4;
                    const int c = idx & 15;
                    const int gr = mi * 16 + r;
                    const int gc = di * 16 + c;
                    if (gr < sq && gc < head_dim) {
                        gO[int64_t(gr) * o_stride_s + gc] = __float2bfloat16(ws.u.s[idx]);
                    }
                }
            }
            __syncwarp();
        }
    }
#endif
}

template<int D_PAD>
inline void launch_short_seq_bf16_by_s(
    const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h,
    const void* k, int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h,
    const void* v, int64_t v_stride_b, int64_t v_stride_s, int64_t v_stride_h,
    void* out, int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h,
    int b, int sq, int skv, int hq, int h_h_k_ratio, int head_dim, float scale, cudaStream_t stream
) {
    const int64_t total_heads = int64_t(b) * int64_t(hq);
    if (sq <= 16 && skv <= 16) {
        constexpr int NWARPS = 4;
        const unsigned int blocks = static_cast<unsigned int>((total_heads + NWARPS - 1) / NWARPS);
        fa2_short_seq_wmma_bf16_kernel<D_PAD, 16, NWARPS><<<blocks, NWARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q), q_stride_b, q_stride_s, q_stride_h,
            reinterpret_cast<const __nv_bfloat16*>(k), k_stride_b, k_stride_s, k_stride_h,
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            reinterpret_cast<__nv_bfloat16*>(out), o_stride_b, o_stride_s, o_stride_h,
            b, sq, skv, hq, h_h_k_ratio, head_dim, scale
        );
    } else {
        constexpr int NWARPS = 2;
        const unsigned int blocks = static_cast<unsigned int>((total_heads + NWARPS - 1) / NWARPS);
        fa2_short_seq_wmma_bf16_kernel<D_PAD, 32, NWARPS><<<blocks, NWARPS * 32, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(q), q_stride_b, q_stride_s, q_stride_h,
            reinterpret_cast<const __nv_bfloat16*>(k), k_stride_b, k_stride_s, k_stride_h,
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            reinterpret_cast<__nv_bfloat16*>(out), o_stride_b, o_stride_s, o_stride_h,
            b, sq, skv, hq, h_h_k_ratio, head_dim, scale
        );
    }
}

} // namespace
#endif

namespace {
// What `dk_fa2_tiles_as` named for this thread; 0 when it named nothing.
thread_local int tl_tiles_heads = 0;
thread_local int tl_tiles_rows = 0;
} // namespace

extern "C" {

// Until called with zeros, attention this thread launches through `dk_fa2_fwd` chooses
// its tiles as a call of `heads` heads and `rows` query rows would. A rank of a sequence
// split names the call one device would make for what the rank computes a share of.
void dk_fa2_tiles_as(int heads, int rows) {
    tl_tiles_heads = heads;
    tl_tiles_rows = rows;
}

bool dk_has_cute_fa2() {
#ifdef COMFY_HAVE_CUTLASS
    return true;
#else
    return false;
#endif
}

bool dk_fa2_fwd_lse(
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
    float* out_lse,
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
    if (head_dim <= 0 || head_dim > 256 || (head_dim % 8) != 0 || b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    auto [cc_major, cc_minor] = get_compute_capability(get_current_device());
    (void)cc_minor;
    if (cc_major < 8) {
        return false;
    }

    // Fast 1-warp-per-head Tensor Core WMMA path for short-sequence batched attention
    // (only when LSE output is not requested).
    if (out_lse == nullptr && is_bf16 != 0 && is_causal == 0 && sq <= 32 && skv <= 32 && head_dim <= 160 && (int64_t(b) * int64_t(hq)) >= 64) {
        const float scale = 1.0f / std::sqrt(float(head_dim));
        const int ratio = hq / hkv;
        cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
        if (head_dim <= 48) {
            launch_short_seq_bf16_by_s<48>(
                q, q_stride_b, q_stride_s, q_stride_h,
                k, k_stride_b, k_stride_s, k_stride_h,
                v, v_stride_b, v_stride_s, v_stride_h,
                out, o_stride_b, o_stride_s, o_stride_h,
                b, sq, skv, hq, ratio, head_dim, scale, cu_stream
            );
        } else if (head_dim <= 64) {
            launch_short_seq_bf16_by_s<64>(
                q, q_stride_b, q_stride_s, q_stride_h,
                k, k_stride_b, k_stride_s, k_stride_h,
                v, v_stride_b, v_stride_s, v_stride_h,
                out, o_stride_b, o_stride_s, o_stride_h,
                b, sq, skv, hq, ratio, head_dim, scale, cu_stream
            );
        } else if (head_dim <= 80) {
            launch_short_seq_bf16_by_s<80>(
                q, q_stride_b, q_stride_s, q_stride_h,
                k, k_stride_b, k_stride_s, k_stride_h,
                v, v_stride_b, v_stride_s, v_stride_h,
                out, o_stride_b, o_stride_s, o_stride_h,
                b, sq, skv, hq, ratio, head_dim, scale, cu_stream
            );
        } else if (head_dim <= 128) {
            launch_short_seq_bf16_by_s<128>(
                q, q_stride_b, q_stride_s, q_stride_h,
                k, k_stride_b, k_stride_s, k_stride_h,
                v, v_stride_b, v_stride_s, v_stride_h,
                out, o_stride_b, o_stride_s, o_stride_h,
                b, sq, skv, hq, ratio, head_dim, scale, cu_stream
            );
        } else {
            launch_short_seq_bf16_by_s<160>(
                q, q_stride_b, q_stride_s, q_stride_h,
                k, k_stride_b, k_stride_s, k_stride_h,
                v, v_stride_b, v_stride_s, v_stride_h,
                out, o_stride_b, o_stride_s, o_stride_h,
                b, sq, skv, hq, ratio, head_dim, scale, cu_stream
            );
        }
        return true;
    }

    const int d_rounded = (head_dim <= 64) ? 64 : ((head_dim <= 96) ? 96 : ((head_dim <= 128) ? 128 : ((head_dim <= 192) ? 192 : 256)));

    dk_fa2::Flash_fwd_params params = {};
    params.is_bf16 = (is_bf16 != 0);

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

    params.h = hq;
    params.h_k = hkv;
    params.h_h_k_ratio = hq / hkv;
    params.seqlen_q = sq;
    params.seqlen_k = skv;
    params.seqlen_q_rounded = round_up_mult(sq, 128);
    params.seqlen_k_rounded = round_up_mult(skv, 128);
    params.d = head_dim;
    params.d_rounded = d_rounded;
    params.tiles_h = tl_tiles_heads;
    params.tiles_seqlen_q = tl_tiles_rows;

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
    // Chunk batch dimension by <= 32768 so CUDA gridDim.y (max 65535) never overflows
    // on high-res temporal attention (e.g. AnimateDiff B_cfg * H * W > 65535).
    constexpr int kMaxGridBatch = 32768;
    const uint8_t* q_bytes = reinterpret_cast<const uint8_t*>(q);
    const uint8_t* k_bytes = reinterpret_cast<const uint8_t*>(k);
    const uint8_t* v_bytes = reinterpret_cast<const uint8_t*>(v);
    uint8_t* o_bytes = reinterpret_cast<uint8_t*>(out);
    for (int b0 = 0; b0 < b; b0 += kMaxGridBatch) {
        const int cur_b = std::min(kMaxGridBatch, b - b0);
        params.b = cur_b;
        params.q_ptr = const_cast<uint8_t*>(q_bytes + int64_t(b0) * q_stride_b * 2);
        params.k_ptr = const_cast<uint8_t*>(k_bytes + int64_t(b0) * k_stride_b * 2);
        params.v_ptr = const_cast<uint8_t*>(v_bytes + int64_t(b0) * v_stride_b * 2);
        params.o_ptr = o_bytes + int64_t(b0) * o_stride_b * 2;
        params.softmax_lse_ptr = (out_lse != nullptr)
            ? reinterpret_cast<void*>(out_lse + int64_t(b0) * int64_t(hq) * int64_t(sq))
            : nullptr;
        if (d_rounded == 64) {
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
        } else if (d_rounded == 96) {
            if (params.is_bf16) {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 96, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 96, false>(params, cu_stream);
                }
            } else {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 96, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 96, false>(params, cu_stream);
                }
            }
        } else if (d_rounded == 128) {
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
        } else if (d_rounded == 192) {
            if (params.is_bf16) {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 192, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 192, false>(params, cu_stream);
                }
            } else {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 192, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 192, false>(params, cu_stream);
                }
            }
        } else if (d_rounded == 256) {
            if (params.is_bf16) {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 256, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::bfloat16_t, 256, false>(params, cu_stream);
                }
            } else {
                if (params.is_causal) {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 256, true>(params, cu_stream);
                } else {
                    dk_fa2::run_mha_fwd_<cutlass::half_t, 256, false>(params, cu_stream);
                }
            }
        } else {
            return false;
        }
    }
    return true;
#else
    (void)q; (void)q_stride_b; (void)q_stride_s; (void)q_stride_h;
    (void)k; (void)k_stride_b; (void)k_stride_s; (void)k_stride_h;
    (void)v; (void)v_stride_b; (void)v_stride_s; (void)v_stride_h;
    (void)out; (void)o_stride_b; (void)o_stride_s; (void)o_stride_h;
    (void)b; (void)sq; (void)skv; (void)hq; (void)hkv; (void)head_dim;
    (void)out_lse; (void)is_bf16; (void)is_causal; (void)stream;
    return false;
#endif
}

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
    return dk_fa2_fwd_lse(
        q, q_stride_b, q_stride_s, q_stride_h,
        k, k_stride_b, k_stride_s, k_stride_h,
        v, v_stride_b, v_stride_s, v_stride_h,
        out, o_stride_b, o_stride_s, o_stride_h,
        nullptr,
        b, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream
    );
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
