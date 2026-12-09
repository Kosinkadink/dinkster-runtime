// SPDX-License-Identifier: Apache-2.0
// Zero-PyTorch / Zero-Triton native Blackwell (sm_120a) SageAttention3 NVFP4
// preprocessing, micro-scaled E2M1/UE4M3 quantization, outlier mean-smoothing
// delta_s synthesis, and TMA Warp-Specialized launcher.

#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>

#include "sage3_headers.cuh"

namespace {

inline size_t align256_sz(size_t x) {
    return (x + 255u) & ~size_t(255u);
}

inline int round_up128(int x) {
    return ((x + 127) / 128) * 128;
}

#if defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)

constexpr float kLog2e = 1.4426950408889634074f;

template <typename T>
__device__ __forceinline__ float to_f32(T v);

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

__device__ __forceinline__ uint32_t pack8_f32_to_e2m1(const float vals[8]) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
    uint32_t out;
    asm volatile(
        "{\n"
        ".reg .b8 b0;\n"
        ".reg .b8 b1;\n"
        ".reg .b8 b2;\n"
        ".reg .b8 b3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "mov.b32 %0, {b0, b1, b2, b3};\n"
        "}"
        : "=r"(out)
        : "f"(vals[0]), "f"(vals[1]), "f"(vals[2]), "f"(vals[3]),
          "f"(vals[4]), "f"(vals[5]), "f"(vals[6]), "f"(vals[7]));
    return out;
#else
    (void)vals;
    return 0;
#endif
}

__device__ __forceinline__ void quant16_f32_to_fp4(
    const float vals[16],
    uint64_t* out_packed16,
    uint8_t* out_sf_ue4m3
) {
    float vmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vmax = fmaxf(vmax, fabsf(vals[i]));
    }
    float sf = vmax / 6.0f;
    __nv_fp8_e4m3 sf_fp8 = __nv_fp8_e4m3(sf);
    uint8_t sf_raw = *reinterpret_cast<const uint8_t*>(&sf_fp8);
    float sf_q = float(sf_fp8);
    float sf_inv = (sf_q == 0.0f) ? 0.0f : (1.0f / sf_q);

    float scaled[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        scaled[i] = vals[i] * sf_inv;
    }
    uint32_t lo = pack8_f32_to_e2m1(scaled);
    uint32_t hi = pack8_f32_to_e2m1(scaled + 8);
    *out_packed16 = (uint64_t(hi) << 32) | uint64_t(lo);
    *out_sf_ue4m3 = sf_raw;
}

// Computes whole-sequence per-head mean: out_mean[b, h, d] = mean_{s=0..seq_len-1} X[b, s, h, d].
template <typename T, int HeadDim>
__global__ void __launch_bounds__(256) sage3_seq_mean_kernel(
    const T* __restrict__ x,
    int64_t stride_b,
    int64_t stride_s,
    int64_t stride_h,
    float* __restrict__ out_mean,
    int seq_len,
    int num_heads
) {
    const int hid = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    constexpr int kVec = 8; // 8 x T = 16 bytes
    constexpr int kGroupsPerTok = HeadDim / kVec;
    constexpr int kTokThreads = 256 / kGroupsPerTok;

    const int grp = tid % kGroupsPerTok;
    const int tok_lane = tid / kGroupsPerTok;
    const int d_base = grp * kVec;

    const T* base = x + int64_t(bid) * stride_b + int64_t(hid) * stride_h;
    float sum[kVec] = {0.0f};

    for (int s = tok_lane; s < seq_len; s += kTokThreads) {
        uint4 raw = *reinterpret_cast<const uint4*>(base + int64_t(s) * stride_s + d_base);
        const T* elems = reinterpret_cast<const T*>(&raw);
        #pragma unroll
        for (int j = 0; j < kVec; ++j) {
            sum[j] += to_f32(elems[j]);
        }
    }

    __shared__ float smem_sum[kTokThreads][HeadDim];
    #pragma unroll
    for (int j = 0; j < kVec; ++j) {
        smem_sum[tok_lane][d_base + j] = sum[j];
    }
    __syncthreads();

    if (tid < HeadDim) {
        float total = 0.0f;
        #pragma unroll
        for (int r = 0; r < kTokThreads; ++r) {
            total += smem_sum[r][tid];
        }
        out_mean[(int64_t(bid) * num_heads + hid) * HeadDim + tid] = total / float(seq_len);
    }
}

// Fused per-128-token Q block mean + mean subtraction + NVFP4 packing + UE4M3 swizzled scale.
// When PerBlockMean == false, reads precomputed whole-sequence qm[b, h, 0, d] instead.
template <typename T, int HeadDim, bool PerBlockMean>
__global__ void __launch_bounds__(128 * HeadDim / 16) sage3_q_mean_quant_fp4_kernel(
    const T* __restrict__ q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    float* __restrict__ qm_inout,
    uint8_t* __restrict__ q_fp4_out,
    uint8_t* __restrict__ sfq_out,
    int sq,
    int sq_pad,
    int hq
) {
    constexpr int kBlockSize = 128;
    constexpr int kThreadsPerTok = HeadDim / 16;
    const int blk_id = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int hid = int(blockIdx.z);
    const int num_q_blks = sq_pad / kBlockSize;

    const int local_tok = int(threadIdx.x) / kThreadsPerTok;
    const int col_grp = int(threadIdx.x) % kThreadsPerTok;
    const int tok_id = blk_id * kBlockSize + local_tok;
    const int d_base = col_grp * 16;

    float vals[16] = {0.0f};
    if (tok_id < sq) {
        const T* ptr = q + int64_t(bid) * q_stride_b + int64_t(hid) * q_stride_h + int64_t(tok_id) * q_stride_s + d_base;
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const T* e0 = reinterpret_cast<const T*>(&v0);
        const T* e1 = reinterpret_cast<const T*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = to_f32(e0[i]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] = to_f32(e1[i]);
    }

    __shared__ float s_mean[HeadDim];
    if constexpr (PerBlockMean) {
        // Reduce block mean across valid tokens in this 128-row query block.
        __shared__ float s_warp_sums[32][HeadDim];
        const int n_threads = kBlockSize * kThreadsPerTok;
        const int n_warps = n_threads / 32;
        const int warp_id = int(threadIdx.x) >> 5;
        const int lane = int(threadIdx.x) & 31;

        // Within each warp, 32 / kThreadsPerTok tokens share the same col_grp.
        float wsum[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = vals[i];
            #pragma unroll
            for (int off = kThreadsPerTok; off < 32; off <<= 1) {
                x += __shfl_xor_sync(0xffffffffu, x, off);
            }
            wsum[i] = x;
        }
        if (lane < kThreadsPerTok) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                s_warp_sums[warp_id][col_grp * 16 + i] = wsum[i];
            }
        }
        __syncthreads();

        const int valid_in_blk = max(1, min(kBlockSize, sq - blk_id * kBlockSize));
        if (int(threadIdx.x) < HeadDim) {
            int d = int(threadIdx.x);
            float total = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                total += s_warp_sums[w][d];
            }
            float m = total / float(valid_in_blk);
            s_mean[d] = m;
            qm_inout[((int64_t(bid) * hq + hid) * num_q_blks + blk_id) * HeadDim + d] = m;
        }
        __syncthreads();
    } else {
        if (int(threadIdx.x) < HeadDim) {
            int d = int(threadIdx.x);
            s_mean[d] = qm_inout[(int64_t(bid) * hq + hid) * HeadDim + d];
        }
        __syncthreads();
    }

    if (tok_id < sq) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] -= s_mean[d_base + i];
        }
    }

    uint64_t packed16 = 0;
    uint8_t sf_raw = 0;
    quant16_f32_to_fp4(vals, &packed16, &sf_raw);

    const int64_t out_stride_s = HeadDim / 2;
    const int64_t out_stride_h = int64_t(sq_pad) * out_stride_s;
    const int64_t out_stride_b = int64_t(hq) * out_stride_h;
    *reinterpret_cast<uint64_t*>(
        q_fp4_out + int64_t(bid) * out_stride_b + int64_t(hid) * out_stride_h + int64_t(tok_id) * out_stride_s + col_grp * 8
    ) = packed16;

    const int64_t sf_stride_s = HeadDim / 16;
    const int64_t sf_stride_h = int64_t(sq_pad) * sf_stride_s;
    const int64_t sf_stride_b = int64_t(hq) * sf_stride_h;
    uint8_t* sf_base = sfq_out + int64_t(bid) * sf_stride_b + int64_t(hid) * sf_stride_h + int64_t(tok_id / 64) * 64 * sf_stride_s;
    uint32_t tok_local = uint32_t(tok_id % 64);
    uint32_t col_local = uint32_t(col_grp);
    uint32_t off_local = (col_local / 4u) * 256u + (col_local % 4u) + (tok_local / 16u) * 4u + (tok_local % 16u) * 16u;
    sf_base[off_local] = sf_raw;
}

// Fused K mean subtraction + 32-row MMA permutation + NVFP4 packing + UE4M3 swizzled scale.
template <typename T, int HeadDim>
__global__ void __launch_bounds__(128 * HeadDim / 16) sage3_k_sub_permute_quant_fp4_kernel(
    const T* __restrict__ k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const float* __restrict__ km,
    uint8_t* __restrict__ k_fp4_out,
    uint8_t* __restrict__ sfk_out,
    int skv,
    int skv_pad,
    int hkv
) {
    constexpr int kBlockSize = 128;
    constexpr int kThreadsPerTok = HeadDim / 16;
    const int blk_id = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int hid = int(blockIdx.z);

    __shared__ float s_km[HeadDim];
    if (int(threadIdx.x) < HeadDim) {
        int d = int(threadIdx.x);
        s_km[d] = km[(int64_t(bid) * hkv + hid) * HeadDim + d];
    }
    __syncthreads();

    const int local_tok = int(threadIdx.x) / kThreadsPerTok;
    const int col_grp = int(threadIdx.x) % kThreadsPerTok;
    const int tok_id = blk_id * kBlockSize + local_tok;
    const int d_base = col_grp * 16;

    const int r32 = local_tok % 32;
    const int load_tok = blk_id * kBlockSize + (local_tok / 32) * 32
                       + (r32 / 8) * 2 + ((r32 % 8) / 2) * 8 + (r32 % 2);

    float vals[16] = {0.0f};
    if (load_tok < skv) {
        const T* ptr = k + int64_t(bid) * k_stride_b + int64_t(hid) * k_stride_h + int64_t(load_tok) * k_stride_s + d_base;
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const T* e0 = reinterpret_cast<const T*>(&v0);
        const T* e1 = reinterpret_cast<const T*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[i] = to_f32(e0[i]) - s_km[d_base + i];
        #pragma unroll
        for (int i = 0; i < 8; ++i) vals[8 + i] = to_f32(e1[i]) - s_km[d_base + 8 + i];
    }

    uint64_t packed16 = 0;
    uint8_t sf_raw = 0;
    quant16_f32_to_fp4(vals, &packed16, &sf_raw);

    const int64_t out_stride_s = HeadDim / 2;
    const int64_t out_stride_h = int64_t(skv_pad) * out_stride_s;
    const int64_t out_stride_b = int64_t(hkv) * out_stride_h;
    *reinterpret_cast<uint64_t*>(
        k_fp4_out + int64_t(bid) * out_stride_b + int64_t(hid) * out_stride_h + int64_t(tok_id) * out_stride_s + col_grp * 8
    ) = packed16;

    const int64_t sf_stride_s = HeadDim / 16;
    const int64_t sf_stride_h = int64_t(skv_pad) * sf_stride_s;
    const int64_t sf_stride_b = int64_t(hkv) * sf_stride_h;
    uint8_t* sf_base = sfk_out + int64_t(bid) * sf_stride_b + int64_t(hid) * sf_stride_h + int64_t(tok_id / 64) * 64 * sf_stride_s;
    uint32_t tok_local = uint32_t(tok_id % 64);
    uint32_t col_local = uint32_t(col_grp);
    uint32_t off_local = (col_local / 4u) * 256u + (col_local % 4u) + (tok_local / 16u) * 4u + (tok_local % 16u) * 16u;
    sf_base[off_local] = sf_raw;
}

// Fused shared-memory 128xHeadDim transpose + NVFP4 packing + UE4M3 swizzled scale for V^T.
template <typename T, int HeadDim>
__global__ void __launch_bounds__(128 * HeadDim / 16) sage3_vt_quant_fp4_kernel(
    const T* __restrict__ v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    uint8_t* __restrict__ vt_fp4_out,
    uint8_t* __restrict__ sfvt_out,
    int skv,
    int skv_pad,
    int hkv
) {
    constexpr int kBlockSize = 128;
    constexpr int kThreadsPerTok = HeadDim / 16;
    constexpr int kThreadsPerSeq = kBlockSize / 16; // 8
    constexpr int kSmemStride = HeadDim + 2; // odd number of 32-bit banks (65 or 33) -> zero column-read bank conflicts, <= 33.3 KB

    const int blk_id = int(blockIdx.x);
    const int bid = int(blockIdx.y);
    const int hid = int(blockIdx.z);

    const int local_tok = int(threadIdx.x) / kThreadsPerTok;
    const int col_grp = int(threadIdx.x) % kThreadsPerTok;
    const int tok_id = blk_id * kBlockSize + local_tok;
    const int d_base = col_grp * 16;

    __shared__ T smem_tile[kBlockSize][kSmemStride];
    if (tok_id < skv) {
        const T* ptr = v + int64_t(bid) * v_stride_b + int64_t(hid) * v_stride_h + int64_t(tok_id) * v_stride_s + d_base;
        const uint4 v0 = *reinterpret_cast<const uint4*>(ptr);
        const uint4 v1 = *reinterpret_cast<const uint4*>(ptr + 8);
        const T* e0 = reinterpret_cast<const T*>(&v0);
        const T* e1 = reinterpret_cast<const T*>(&v1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem_tile[local_tok][d_base + i] = e0[i];
        #pragma unroll
        for (int i = 0; i < 8; ++i) smem_tile[local_tok][d_base + 8 + i] = e1[i];
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            *reinterpret_cast<uint16_t*>(&smem_tile[local_tok][d_base + i]) = 0u;
        }
    }
    __syncthreads();

    const int d_row = int(threadIdx.x) / kThreadsPerSeq; // 0..HeadDim-1
    const int seq_grp = int(threadIdx.x) % kThreadsPerSeq; // 0..7
    float vals[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = to_f32(smem_tile[seq_grp * 16 + i][d_row]);
    }

    uint64_t packed16 = 0;
    uint8_t sf_raw = 0;
    quant16_f32_to_fp4(vals, &packed16, &sf_raw);

    const int64_t out_stride_d = skv_pad / 2;
    const int64_t out_stride_h = int64_t(HeadDim) * out_stride_d;
    const int64_t out_stride_b = int64_t(hkv) * out_stride_h;
    *reinterpret_cast<uint64_t*>(
        vt_fp4_out + int64_t(bid) * out_stride_b + int64_t(hid) * out_stride_h +
        int64_t(d_row) * out_stride_d + (blk_id * kBlockSize + seq_grp * 16) / 2
    ) = packed16;

    const int64_t sf_stride_d = skv_pad / 16;
    const int64_t sf_stride_h = int64_t(HeadDim) * sf_stride_d;
    const int64_t sf_stride_b = int64_t(hkv) * sf_stride_h;
    uint8_t* sf_base = sfvt_out + int64_t(bid) * sf_stride_b + int64_t(hid) * sf_stride_h +
                       int64_t(d_row / 64) * 64 * sf_stride_d;
    uint32_t row_local = uint32_t(d_row % 64);
    uint32_t col_local = uint32_t(blk_id * kThreadsPerSeq + seq_grp);
    uint32_t off_local = (col_local / 4u) * 256u + (col_local % 4u) + (row_local / 16u) * 4u + (row_local % 16u) * 16u;
    sf_base[off_local] = sf_raw;
}

// Synthesizes delta_s[b, hq, q_blk, k_idx] = dot(qm[b, hq, q_blk, :], K[b, k_idx, hkv, :] - km[b, hkv, :])
// using dot(qm, K) - dot(qm, km) so K remains 100% read-only.
template <typename T, int HeadDim>
__global__ void __launch_bounds__(256) sage3_delta_s_kernel(
    const float* __restrict__ qm,
    const T* __restrict__ k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const float* __restrict__ km,
    float* __restrict__ delta_s_out,
    int num_q_rows,
    int skv,
    int skv_pad,
    int hq,
    int hkv
) {
    const int k_blk = int(blockIdx.x); // 256 K tokens per CTA
    const int q_row = int(blockIdx.y); // 0..num_q_rows-1
    const int bh = int(blockIdx.z);    // b * hq + hid_q
    const int bid = bh / hq;
    const int hid_q = bh - bid * hq;
    const int hid_kv = hid_q / (hq / hkv);

    __shared__ float s_qm[HeadDim];
    __shared__ float s_qm_dot_km;
    __shared__ float s_partial[8];

    const int tid = int(threadIdx.x);
    if (tid < HeadDim) {
        s_qm[tid] = qm[(int64_t(bh) * num_q_rows + q_row) * HeadDim + tid];
    }
    __syncthreads();

    // Compute scalar dot(qm, km) across HeadDim threads.
    float prod = (tid < HeadDim) ? (s_qm[tid] * km[(int64_t(bid) * hkv + hid_kv) * HeadDim + tid]) : 0.0f;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        prod += __shfl_xor_sync(0xffffffffu, prod, off);
    }
    if ((tid & 31) == 0) {
        s_partial[tid >> 5] = prod;
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        constexpr int kActiveWarps = HeadDim / 32;
        #pragma unroll
        for (int w = 0; w < kActiveWarps; ++w) {
            acc += s_partial[w];
        }
        s_qm_dot_km = acc;
    }
    __syncthreads();

    const int k_idx = k_blk * 256 + tid;
    if (k_idx >= skv_pad) return;

    float val = 0.0f;
    if (k_idx < skv) {
        const T* k_ptr = k + int64_t(bid) * k_stride_b + int64_t(hid_kv) * k_stride_h + int64_t(k_idx) * k_stride_s;
        float dot_qk = 0.0f;
        #pragma unroll
        for (int d = 0; d < HeadDim; d += 8) {
            uint4 raw = *reinterpret_cast<const uint4*>(k_ptr + d);
            const T* e = reinterpret_cast<const T*>(&raw);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot_qk += s_qm[d + j] * to_f32(e[j]);
            }
        }
        val = dot_qk - s_qm_dot_km;
    }
    delta_s_out[(int64_t(bh) * num_q_rows + q_row) * skv_pad + k_idx] = val;
}

template <typename Ktraits, bool IsCausal>
bool ensure_sage3_smem_attr(int dev, int max_smem, cudaStream_t stream) {
    using Scheduler = dk_sage3::StaticPersistentTileScheduler;
    constexpr int kSmemBytes = sizeof(typename Ktraits::SharedStorage);
    if (kSmemBytes > max_smem) return false;
    static std::atomic<uint32_t> attr_mask{0};
    const uint32_t bit = 1u << (dev & 31);
    if ((attr_mask.load(std::memory_order_relaxed) & bit) != 0) {
        return true;
    }
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
            return false;
        }
    }
    if (kSmemBytes >= 48 * 1024) {
        if (cudaFuncSetAttribute(
                dk_sage3::sage3_compute_attn_ws_kernel<Ktraits, IsCausal, Scheduler>,
                cudaFuncAttributeMaxDynamicSharedMemorySize,
                kSmemBytes) != cudaSuccess) {
            return false;
        }
    }
    attr_mask.fetch_or(bit, std::memory_order_relaxed);
    return true;
}

template <typename Ktraits, bool IsCausal>
bool launch_sage3_ws(
    const uint8_t* q_fp4,
    const uint8_t* k_fp4,
    const uint8_t* vt_fp4,
    const uint8_t* sfq,
    const uint8_t* sfk,
    const uint8_t* sfvt,
    const float* delta_s,
    void* out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int b,
    int sq,
    int sq_pad,
    int skv,
    int skv_pad,
    int hq,
    int hkv,
    int num_sm,
    cudaStream_t stream
) {
    using Element = typename Ktraits::Element;
    using ElementSF = typename Ktraits::ElementSF;
    using ElementOut = typename Ktraits::ElementOut;
    using Mainloop = dk_sage3::CollectiveMainloopFwd<Ktraits, IsCausal>;
    using Epilogue = dk_sage3::CollectiveEpilogueFwd<Ktraits>;
    using Scheduler = dk_sage3::StaticPersistentTileScheduler;

    constexpr int kHeadDim = Ktraits::kHeadDim;
    constexpr int kSmemBytes = sizeof(typename Ktraits::SharedStorage);

    int dev = 0;
    cudaGetDevice(&dev);
    static int dev_max_smem[16] = {0};
    if (dev_max_smem[dev & 15] == 0) {
        int ms = 0;
        cudaDeviceGetAttribute(&ms, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        dev_max_smem[dev & 15] = ms;
    }
    if (!ensure_sage3_smem_attr<Ktraits, IsCausal>(dev, dev_max_smem[dev & 15], stream)) {
        return false;
    }

    const int64_t q_row_st = kHeadDim;
    const int64_t q_head_st = int64_t(sq_pad) * kHeadDim;
    const int64_t q_batch_st = int64_t(hq) * q_head_st;

    const int64_t k_row_st = kHeadDim;
    const int64_t k_head_st = int64_t(skv_pad) * kHeadDim;
    const int64_t k_batch_st = int64_t(hkv) * k_head_st;

    const int64_t vt_row_st = skv_pad;
    const int64_t vt_head_st = int64_t(kHeadDim) * skv_pad;
    const int64_t vt_batch_st = int64_t(hkv) * vt_head_st;

    const int32_t seqlen_s = Ktraits::BlockMean ? sq_pad : 128;
    const float scale_log2 = (1.0f / std::sqrt(static_cast<float>(kHeadDim))) * kLog2e;

    typename Mainloop::Params mp = Mainloop::to_underlying_arguments({
        reinterpret_cast<Element const*>(q_fp4),
        {sq_pad, kHeadDim, hq, b},
        {q_row_st, cute::_1{}, q_head_st, q_batch_st},
        sq,
        reinterpret_cast<Element const*>(k_fp4),
        {skv_pad, kHeadDim, hkv, b},
        {k_row_st, cute::_1{}, k_head_st, k_batch_st},
        skv,
        reinterpret_cast<Element const*>(vt_fp4),
        {kHeadDim, skv_pad, hkv, b},
        {vt_row_st, cute::_1{}, vt_head_st, vt_batch_st},
        reinterpret_cast<ElementSF const*>(sfq),
        {sq_pad, kHeadDim, hq, b},
        reinterpret_cast<ElementSF const*>(sfk),
        {skv_pad, kHeadDim, hkv, b},
        reinterpret_cast<ElementSF const*>(sfvt),
        {kHeadDim, skv_pad, hkv, b},
        delta_s,
        {seqlen_s, skv_pad, hq, b},
        int32_t(hq / hkv),
        scale_log2
    });

    typename Epilogue::Params ep = Epilogue::to_underlying_arguments({
        reinterpret_cast<ElementOut*>(out),
        {sq, kHeadDim, hq, b},
        {o_stride_s, cute::_1{}, o_stride_h, o_stride_b}
    });

    const int num_blocks_m = (sq + Ktraits::kBlockM - 1) / Ktraits::kBlockM;
    typename Scheduler::Arguments sched_args{num_blocks_m, hq, b};
    typename Scheduler::Params sp = Scheduler::to_underlying_arguments(sched_args);
    dim3 grid = Scheduler::get_grid_dim(sched_args, num_sm);

    dk_sage3::sage3_compute_attn_ws_kernel<Ktraits, IsCausal, Scheduler>
        <<<grid, Ktraits::kNThreads, kSmemBytes, stream>>>(mp, ep, sp);
    return cudaGetLastError() == cudaSuccess;
}

template <typename InT, typename OutCutlassT, int HeadDim>
bool run_sage3_chunk(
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
    uint8_t* scratch,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    bool is_causal,
    bool per_block_mean,
    int num_sm,
    cudaStream_t stream
) {
    const int sq_pad = round_up128(sq);
    const int skv_pad = round_up128(skv);
    const int num_q_blks = sq_pad / 128;
    const int num_k_blks = skv_pad / 128;
    const int num_q_rows = per_block_mean ? num_q_blks : 1;

    size_t off = 0;
    uint8_t* q_fp4 = scratch + off;
    off = align256_sz(off + size_t(b) * hq * sq_pad * (HeadDim / 2));
    uint8_t* sfq = scratch + off;
    off = align256_sz(off + size_t(b) * hq * sq_pad * (HeadDim / 16));
    uint8_t* k_fp4 = scratch + off;
    off = align256_sz(off + size_t(b) * hkv * skv_pad * (HeadDim / 2));
    uint8_t* sfk = scratch + off;
    off = align256_sz(off + size_t(b) * hkv * skv_pad * (HeadDim / 16));
    uint8_t* vt_fp4 = scratch + off;
    off = align256_sz(off + size_t(b) * hkv * HeadDim * (skv_pad / 2));
    uint8_t* sfvt = scratch + off;
    off = align256_sz(off + size_t(b) * hkv * HeadDim * (skv_pad / 16));
    float* qm_f32 = reinterpret_cast<float*>(scratch + off);
    off = align256_sz(off + size_t(b) * hq * num_q_rows * HeadDim * sizeof(float));
    float* km_f32 = reinterpret_cast<float*>(scratch + off);
    off = align256_sz(off + size_t(b) * hkv * HeadDim * sizeof(float));
    float* delta_s = reinterpret_cast<float*>(scratch + off);

    constexpr int kQuantThreads = 128 * HeadDim / 16;

    // 1. K sequence mean + K mean-subtracted permuted NVFP4 quantize.
    sage3_seq_mean_kernel<InT, HeadDim><<<dim3(uint32_t(hkv), uint32_t(b)), 256, 0, stream>>>(
        reinterpret_cast<const InT*>(k), k_stride_b, k_stride_s, k_stride_h, km_f32, skv, hkv
    );
    sage3_k_sub_permute_quant_fp4_kernel<InT, HeadDim>
        <<<dim3(uint32_t(num_k_blks), uint32_t(b), uint32_t(hkv)), kQuantThreads, 0, stream>>>(
            reinterpret_cast<const InT*>(k), k_stride_b, k_stride_s, k_stride_h,
            km_f32, k_fp4, sfk, skv, skv_pad, hkv
        );

    // 2. Q (block or sequence) mean + Q mean-subtracted NVFP4 quantize.
    if (per_block_mean) {
        sage3_q_mean_quant_fp4_kernel<InT, HeadDim, true>
            <<<dim3(uint32_t(num_q_blks), uint32_t(b), uint32_t(hq)), kQuantThreads, 0, stream>>>(
                reinterpret_cast<const InT*>(q), q_stride_b, q_stride_s, q_stride_h,
                qm_f32, q_fp4, sfq, sq, sq_pad, hq
            );
    } else {
        sage3_seq_mean_kernel<InT, HeadDim><<<dim3(uint32_t(hq), uint32_t(b)), 256, 0, stream>>>(
            reinterpret_cast<const InT*>(q), q_stride_b, q_stride_s, q_stride_h, qm_f32, sq, hq
        );
        sage3_q_mean_quant_fp4_kernel<InT, HeadDim, false>
            <<<dim3(uint32_t(num_q_blks), uint32_t(b), uint32_t(hq)), kQuantThreads, 0, stream>>>(
                reinterpret_cast<const InT*>(q), q_stride_b, q_stride_s, q_stride_h,
                qm_f32, q_fp4, sfq, sq, sq_pad, hq
            );
    }

    // 3. V^T transposed NVFP4 quantize + delta_s dot product.
    sage3_vt_quant_fp4_kernel<InT, HeadDim>
        <<<dim3(uint32_t(num_k_blks), uint32_t(b), uint32_t(hkv)), kQuantThreads, 0, stream>>>(
            reinterpret_cast<const InT*>(v), v_stride_b, v_stride_s, v_stride_h,
            vt_fp4, sfvt, skv, skv_pad, hkv
        );

    dim3 ds_grid(uint32_t((skv_pad + 255) / 256), uint32_t(num_q_rows), uint32_t(b * hq));
    sage3_delta_s_kernel<InT, HeadDim><<<ds_grid, 256, 0, stream>>>(
        qm_f32,
        reinterpret_cast<const InT*>(k), k_stride_b, k_stride_s, k_stride_h,
        km_f32, delta_s, num_q_rows, skv, skv_pad, hq, hkv
    );

    // 4. TMA Warp-Specialized NVFP4 block-scaled FMHA.
    if (per_block_mean) {
        using Traits = dk_sage3::Sage3KernelTraits<HeadDim, 128, 128, 3, true, OutCutlassT>;
        return is_causal
            ? launch_sage3_ws<Traits, true>(q_fp4, k_fp4, vt_fp4, sfq, sfk, sfvt, delta_s,
                                            out, o_stride_b, o_stride_s, o_stride_h,
                                            b, sq, sq_pad, skv, skv_pad, hq, hkv, num_sm, stream)
            : launch_sage3_ws<Traits, false>(q_fp4, k_fp4, vt_fp4, sfq, sfk, sfvt, delta_s,
                                             out, o_stride_b, o_stride_s, o_stride_h,
                                             b, sq, sq_pad, skv, skv_pad, hq, hkv, num_sm, stream);
    } else {
        using Traits = dk_sage3::Sage3KernelTraits<HeadDim, 128, 128, 3, false, OutCutlassT>;
        return is_causal
            ? launch_sage3_ws<Traits, true>(q_fp4, k_fp4, vt_fp4, sfq, sfk, sfvt, delta_s,
                                            out, o_stride_b, o_stride_s, o_stride_h,
                                            b, sq, sq_pad, skv, skv_pad, hq, hkv, num_sm, stream)
            : launch_sage3_ws<Traits, false>(q_fp4, k_fp4, vt_fp4, sfq, sfk, sfvt, delta_s,
                                             out, o_stride_b, o_stride_s, o_stride_h,
                                             b, sq, sq_pad, skv, skv_pad, hq, hkv, num_sm, stream);
    }
}

template <typename Ktraits, bool IsCausal>
void prewarm_one_sage3(int dev, int max_smem) {
    (void)ensure_sage3_smem_attr<Ktraits, IsCausal>(dev, max_smem, nullptr);
}

#endif // defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)

} // namespace

extern "C" {

void dk_prewarm_sage3_nvfp4() {
#if defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::atomic<uint32_t> prewarm_mask{0};
    const uint32_t bit = 1u << (dev & 31);
    if ((prewarm_mask.load(std::memory_order_relaxed) & bit) != 0) return;

    int maj = 0, minr = 0, max_smem = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
    if (maj != 12 || minr != 0) {
        prewarm_mask.fetch_or(bit, std::memory_order_relaxed);
        return;
    }
    cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);

    using BF16 = cutlass::bfloat16_t;
    using FP16 = cutlass::half_t;
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, true, BF16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, true, BF16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, false, BF16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, false, BF16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, true, FP16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, true, FP16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, false, FP16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<64, 128, 128, 3, false, FP16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, true, BF16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, true, BF16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, false, BF16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, false, BF16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, true, FP16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, true, FP16>, true>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, false, FP16>, false>(dev, max_smem);
    prewarm_one_sage3<dk_sage3::Sage3KernelTraits<128, 128, 128, 3, false, FP16>, true>(dev, max_smem);
    (void)cudaGetLastError();
    prewarm_mask.fetch_or(bit, std::memory_order_relaxed);
#endif
}

size_t dk_sage3_nvfp4_scratch_bytes(
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int per_block_mean
) {
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || (head_dim != 64 && head_dim != 128)) {
        return 0;
    }
    const size_t sq_pad = static_cast<size_t>(round_up128(sq));
    const size_t skv_pad = static_cast<size_t>(round_up128(skv));
    const size_t num_q_rows = per_block_mean ? (sq_pad / 128u) : 1u;
    const size_t d = static_cast<size_t>(head_dim);
    const size_t bz = static_cast<size_t>(b);
    const size_t nh_q = static_cast<size_t>(hq);
    const size_t nh_kv = static_cast<size_t>(hkv);

    size_t off = 0;
    off = align256_sz(off + bz * nh_q * sq_pad * (d / 2));
    off = align256_sz(off + bz * nh_q * sq_pad * (d / 16));
    off = align256_sz(off + bz * nh_kv * skv_pad * (d / 2));
    off = align256_sz(off + bz * nh_kv * skv_pad * (d / 16));
    off = align256_sz(off + bz * nh_kv * d * (skv_pad / 2));
    off = align256_sz(off + bz * nh_kv * d * (skv_pad / 16));
    off = align256_sz(off + bz * nh_q * num_q_rows * d * sizeof(float));
    off = align256_sz(off + bz * nh_kv * d * sizeof(float));
    off = align256_sz(off + bz * nh_q * num_q_rows * skv_pad * sizeof(float));
    return off;
}

bool dk_has_sage3_nvfp4() {
#if defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    int maj = 0, minr = 0;
    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
    return (maj == 12 && minr == 0);
#else
    return false;
#endif
}

bool dk_sage3_nvfp4_attn_fwd(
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
    void* scratch,
    size_t scratch_bytes,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int is_bf16,
    int is_causal,
    int per_block_mean,
    void* stream
) {
#if defined(DK_HAVE_SM120A_FP4) && defined(COMFY_HAVE_CUTLASS)
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    if ((head_dim != 64 && head_dim != 128) || scratch == nullptr || scratch_bytes == 0) {
        return false;
    }
    const uintptr_t ptr_bits = reinterpret_cast<uintptr_t>(q)
                             | reinterpret_cast<uintptr_t>(k)
                             | reinterpret_cast<uintptr_t>(v)
                             | reinterpret_cast<uintptr_t>(out)
                             | reinterpret_cast<uintptr_t>(scratch);
    const int64_t stride_bits = q_stride_b | q_stride_s | q_stride_h
                              | k_stride_b | k_stride_s | k_stride_h
                              | v_stride_b | v_stride_s | v_stride_h
                              | o_stride_b | o_stride_s | o_stride_h;
    if ((ptr_bits & 15u) != 0u || (stride_bits & 7) != 0) {
        return false;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    static int dev_cc[16] = {0};
    static int dev_sms[16] = {0};
    if (dev_cc[dev & 15] == 0) {
        int maj = 0, minr = 0, sms = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        dev_cc[dev & 15] = maj * 10 + minr;
        dev_sms[dev & 15] = std::max(1, sms);
    }
    if (dev_cc[dev & 15] != 120) {
        return false;
    }
    const int num_sm = dev_sms[dev & 15];

    // Automatically fit into fixed VMM scratch by adapting per_block_mean or chunking batch / KV head groups.
    int use_pbm = per_block_mean ? 1 : 0;
    size_t need = dk_sage3_nvfp4_scratch_bytes(b, sq, skv, hq, hkv, head_dim, use_pbm);
    if (need > scratch_bytes && use_pbm == 1) {
        size_t need_seq_mean = dk_sage3_nvfp4_scratch_bytes(b, sq, skv, hq, hkv, head_dim, 0);
        if (need_seq_mean <= scratch_bytes) {
            use_pbm = 0;
            need = need_seq_mean;
        }
    }

    if (need > scratch_bytes && b > 1) {
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
        uint8_t* ob = reinterpret_cast<uint8_t*>(out);
        for (int bi = 0; bi < b; ++bi) {
            if (!dk_sage3_nvfp4_attn_fwd(
                    qb + int64_t(bi) * q_stride_b * 2, q_stride_b, q_stride_s, q_stride_h,
                    kb + int64_t(bi) * k_stride_b * 2, k_stride_b, k_stride_s, k_stride_h,
                    vb + int64_t(bi) * v_stride_b * 2, v_stride_b, v_stride_s, v_stride_h,
                    ob + int64_t(bi) * o_stride_b * 2, o_stride_b, o_stride_s, o_stride_h,
                    scratch, scratch_bytes,
                    1, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, per_block_mean, stream)) {
                return false;
            }
        }
        return true;
    }

    if (need > scratch_bytes && hkv > 1) {
        const int ratio = hq / hkv;
        int chunk_hkv = hkv / 2;
        while (chunk_hkv > 1 &&
               dk_sage3_nvfp4_scratch_bytes(1, sq, skv, chunk_hkv * ratio, chunk_hkv, head_dim, 0) > scratch_bytes) {
            chunk_hkv /= 2;
        }
        if (dk_sage3_nvfp4_scratch_bytes(1, sq, skv, chunk_hkv * ratio, chunk_hkv, head_dim, 0) > scratch_bytes) {
            return false;
        }
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
        uint8_t* ob = reinterpret_cast<uint8_t*>(out);
        for (int hk0 = 0; hk0 < hkv; hk0 += chunk_hkv) {
            int cur_hkv = std::min(chunk_hkv, hkv - hk0);
            int cur_hq = cur_hkv * ratio;
            int hq0 = hk0 * ratio;
            if (!dk_sage3_nvfp4_attn_fwd(
                    qb + int64_t(hq0) * q_stride_h * 2, q_stride_b, q_stride_s, q_stride_h,
                    kb + int64_t(hk0) * k_stride_h * 2, k_stride_b, k_stride_s, k_stride_h,
                    vb + int64_t(hk0) * v_stride_h * 2, v_stride_b, v_stride_s, v_stride_h,
                    ob + int64_t(hq0) * o_stride_h * 2, o_stride_b, o_stride_s, o_stride_h,
                    scratch, scratch_bytes,
                    b, sq, skv, cur_hq, cur_hkv, head_dim, is_bf16, is_causal, per_block_mean, stream)) {
                return false;
            }
        }
        return true;
    }

    if (need > scratch_bytes) {
        return false;
    }

    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    uint8_t* sc = reinterpret_cast<uint8_t*>(scratch);

    if (head_dim == 64) {
        return is_bf16
            ? run_sage3_chunk<__nv_bfloat16, cutlass::bfloat16_t, 64>(
                  q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                  v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                  sc, b, sq, skv, hq, hkv, is_causal != 0, use_pbm != 0, num_sm, cu_s)
            : run_sage3_chunk<__half, cutlass::half_t, 64>(
                  q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                  v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                  sc, b, sq, skv, hq, hkv, is_causal != 0, use_pbm != 0, num_sm, cu_s);
    }
    if (head_dim == 128) {
        return is_bf16
            ? run_sage3_chunk<__nv_bfloat16, cutlass::bfloat16_t, 128>(
                  q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                  v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                  sc, b, sq, skv, hq, hkv, is_causal != 0, use_pbm != 0, num_sm, cu_s)
            : run_sage3_chunk<__half, cutlass::half_t, 128>(
                  q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                  v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h,
                  sc, b, sq, skv, hq, hkv, is_causal != 0, use_pbm != 0, num_sm, cu_s);
    }
    return false;
#else
    (void)q; (void)q_stride_b; (void)q_stride_s; (void)q_stride_h;
    (void)k; (void)k_stride_b; (void)k_stride_s; (void)k_stride_h;
    (void)v; (void)v_stride_b; (void)v_stride_s; (void)v_stride_h;
    (void)out; (void)o_stride_b; (void)o_stride_s; (void)o_stride_h;
    (void)scratch; (void)scratch_bytes;
    (void)b; (void)sq; (void)skv; (void)hq; (void)hkv; (void)head_dim;
    (void)is_bf16; (void)is_causal; (void)per_block_mean; (void)stream;
    return false;
#endif
}

} // extern "C"
