// Exact attention forward for AMD GPUs: `dk_fa2_fwd`, which CUDA builds take from CUTLASS
// FlashAttention-2, and the per-thread attention workspace registry.
//
// out = softmax(q k^T / sqrt(head_dim)) v with an online (FlashAttention-2) softmax in FP32:
// - strided Q / K / V / O in elements with a contiguous head dimension,
// - grouped-query attention (`hq % hkv == 0`, query head h reads key / value head h / (hq / hkv)),
// - causal masking aligned to the bottom-right corner as in FlashAttention-2: query i sees keys
//   j <= i + skv - sq, and a query row that sees no key is written as zeros,
// - head_dim a multiple of 8 up to 256, BF16 or FP16 in and out.
//
// Four threads share a query row and split its head dimension, so the kernel uses no warp-size
// assumption beyond groups of four lanes and runs unchanged on wave32 and wave64.

#include "dk_cuda_compat.h"

namespace {

constexpr int kRows = 64;     // query rows per block
constexpr int kKeys = 32;     // keys per shared-memory tile
constexpr int kSplit = 4;     // threads per query row
constexpr int kThreads = kRows * kSplit;

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}
template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <typename T, int DMAX>
__global__ void __launch_bounds__(kThreads) dk_attn_fwd_kernel(
    const T* __restrict__ q, int64_t q_sb, int64_t q_ss, int64_t q_sh,
    const T* __restrict__ k, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    const T* __restrict__ v, int64_t v_sb, int64_t v_ss, int64_t v_sh,
    T* __restrict__ out, int64_t o_sb, int64_t o_ss, int64_t o_sh,
    int sq, int skv, int hq, int hkv, int head_dim, float scale_log2, int is_causal, int vec8) {
    constexpr int SMAX = DMAX / kSplit;
    __shared__ __attribute__((aligned(16))) T k_tile[kKeys][DMAX];
    __shared__ __attribute__((aligned(16))) T v_tile[kKeys][DMAX];

    const int bi = blockIdx.z;
    const int h = blockIdx.y;
    const int hk = h / (hq / hkv);
    const int q0 = blockIdx.x * kRows;
    const int tid = threadIdx.x;
    const int row = tid / kSplit;
    const int part = tid % kSplit;
    const int qi = q0 + row;
    const int slice = (head_dim + kSplit - 1) / kSplit;
    const int d0 = part * slice;
    const bool row_live = qi < sq;
    const int shift = skv - sq;

    float qf[SMAX];
    float o[SMAX];
#pragma unroll
    for (int i = 0; i < SMAX; ++i) {
        qf[i] = 0.0f;
        o[i] = 0.0f;
        if (row_live && i < slice && (d0 + i) < head_dim) {
            qf[i] = to_f32(q[bi * q_sb + (int64_t)qi * q_ss + h * q_sh + d0 + i]) * scale_log2;
        }
    }
    float m = -INFINITY;
    float l = 0.0f;

    int kv_end = skv;
    if (is_causal) kv_end = min(skv, q0 + kRows + shift);
    const T* kb = k + bi * k_sb + hk * k_sh;
    const T* vb = v + bi * v_sb + hk * v_sh;
    for (int t0 = 0; t0 < kv_end; t0 += kKeys) {
        // Cooperative tile load; rows past the end are zero-filled.
        if (vec8) {
            const int vecs = head_dim / 8;
            for (int idx = tid; idx < kKeys * vecs; idx += kThreads) {
                const int j = idx / vecs;
                const int c = (idx % vecs) * 8;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + j < skv) {
                    kv4 = *reinterpret_cast<const uint4*>(kb + (int64_t)(t0 + j) * k_ss + c);
                    vv4 = *reinterpret_cast<const uint4*>(vb + (int64_t)(t0 + j) * v_ss + c);
                }
                *reinterpret_cast<uint4*>(&k_tile[j][c]) = kv4;
                *reinterpret_cast<uint4*>(&v_tile[j][c]) = vv4;
            }
        } else {
            const T z = from_f32<T>(0.0f);
            for (int idx = tid; idx < kKeys * head_dim; idx += kThreads) {
                const int j = idx / head_dim;
                const int c = idx - j * head_dim;
                if (t0 + j < skv) {
                    k_tile[j][c] = kb[(int64_t)(t0 + j) * k_ss + c];
                    v_tile[j][c] = vb[(int64_t)(t0 + j) * v_ss + c];
                } else {
                    k_tile[j][c] = z;
                    v_tile[j][c] = z;
                }
            }
        }
        __syncthreads();

        float s[kKeys];
        float tile_max = -INFINITY;
#pragma unroll
        for (int j = 0; j < kKeys; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < SMAX; ++i) {
                if (i < slice && (d0 + i) < head_dim) acc = fmaf(qf[i], to_f32(k_tile[j][d0 + i]), acc);
            }
            acc += __shfl_xor(acc, 1, kSplit);
            acc += __shfl_xor(acc, 2, kSplit);
            const int kj = t0 + j;
            const bool ok = kj < skv && (!is_causal || kj <= qi + shift);
            s[j] = ok ? acc : -INFINITY;
            tile_max = fmaxf(tile_max, s[j]);
        }
        const float m_new = fmaxf(m, tile_max);
        if (m_new != -INFINITY) {
            const float alpha = exp2f(m - m_new);
            l *= alpha;
#pragma unroll
            for (int i = 0; i < SMAX; ++i) o[i] *= alpha;
#pragma unroll
            for (int j = 0; j < kKeys; ++j) {
                const float p = exp2f(s[j] - m_new);
                l += p;
#pragma unroll
                for (int i = 0; i < SMAX; ++i) {
                    if (i < slice && (d0 + i) < head_dim) o[i] = fmaf(p, to_f32(v_tile[j][d0 + i]), o[i]);
                }
            }
            m = m_new;
        }
        __syncthreads();
    }

    if (!row_live) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    T* ob = out + bi * o_sb + (int64_t)qi * o_ss + h * o_sh + d0;
#pragma unroll
    for (int i = 0; i < SMAX; ++i) {
        if (i < slice && (d0 + i) < head_dim) ob[i] = from_f32<T>(o[i] * inv);
    }
}

template <typename T, int DMAX>
void launch_attn(const void* q, int64_t q_sb, int64_t q_ss, int64_t q_sh, const void* k, int64_t k_sb, int64_t k_ss,
                 int64_t k_sh, const void* v, int64_t v_sb, int64_t v_ss, int64_t v_sh, void* out, int64_t o_sb,
                 int64_t o_ss, int64_t o_sh, int b, int sq, int skv, int hq, int hkv, int head_dim, int is_causal,
                 int vec8, hipStream_t stream) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)head_dim);
    dim3 grid((unsigned)((sq + kRows - 1) / kRows), (unsigned)hq, (unsigned)b);
    dk_attn_fwd_kernel<T, DMAX><<<grid, kThreads, 0, stream>>>(
        (const T*)q, q_sb, q_ss, q_sh, (const T*)k, k_sb, k_ss, k_sh, (const T*)v, v_sb, v_ss, v_sh, (T*)out, o_sb,
        o_ss, o_sh, sq, skv, hq, hkv, head_dim, scale_log2, is_causal, vec8);
}

thread_local void* g_attn_ws_ptr = nullptr;
thread_local size_t g_attn_ws_cap = 0;

}  // namespace

extern "C" {

bool dk_fa2_fwd(const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h, const void* k,
                int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h, const void* v, int64_t v_stride_b,
                int64_t v_stride_s, int64_t v_stride_h, void* out, int64_t o_stride_b, int64_t o_stride_s,
                int64_t o_stride_h, int b, int sq, int skv, int hq, int hkv, int head_dim, int is_bf16,
                int is_causal, void* stream) {
    if (head_dim <= 0 || head_dim > 256 || b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 ||
        hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    // Use 16-byte vector tile loads when K / V pointers, strides, and head_dim are 16-byte aligned;
    // otherwise fall back to cooperative elementwise tile loads inside the kernel.
    const uintptr_t align = (uintptr_t)k | (uintptr_t)v;
    const int64_t strides = k_stride_b | k_stride_s | k_stride_h | v_stride_b | v_stride_s | v_stride_h;
    const int vec8 = ((head_dim % 8) == 0 && (align & 15u) == 0 && (strides & 7) == 0) ? 1 : 0;
    hipStream_t s = (hipStream_t)stream;
#define DK_ATTN(T, DMAX)                                                                                      \
    launch_attn<T, DMAX>(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v,    \
                         v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, \
                         hq, hkv, head_dim, is_causal, vec8, s)
    if (is_bf16) {
        if (head_dim <= 64) DK_ATTN(__hip_bfloat16, 64);
        else if (head_dim <= 128) DK_ATTN(__hip_bfloat16, 128);
        else DK_ATTN(__hip_bfloat16, 256);
    } else {
        if (head_dim <= 64) DK_ATTN(__half, 64);
        else if (head_dim <= 128) DK_ATTN(__half, 128);
        else DK_ATTN(__half, 256);
    }
#undef DK_ATTN
    return hipGetLastError() == hipSuccess;
}

void dk_set_attention_workspace(void* ptr, size_t cap_bytes) {
    g_attn_ws_ptr = ptr;
    g_attn_ws_cap = cap_bytes;
}

void dk_get_attention_workspace(void** out_ptr, size_t* out_cap_bytes) {
    if (out_ptr) *out_ptr = g_attn_ws_ptr;
    if (out_cap_bytes) *out_cap_bytes = g_attn_ws_cap;
}

}  // extern "C"
