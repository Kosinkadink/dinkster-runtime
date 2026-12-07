#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <math.h>
#include <stdint.h>
#include <type_traits>

using namespace nvcuda;

namespace {

template <typename T> __device__ __forceinline__ float to_f32(T v);
template <> __device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ float to_f32<__half>(__half v) { return __half2float(v); }
template <> __device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T> __device__ __forceinline__ T from_f32(float v);
template <> __device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <> __device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half_rn(v); }
template <> __device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float k0 = 0.7978845608028654f; // sqrt(2/pi)
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem_8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_8[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem_8[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem_8[0] = val;
    __syncthreads();
    return smem_8[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem_8) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem_8[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem_8[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_max(val);
    if (threadIdx.x == 0) smem_8[0] = val;
    __syncthreads();
    return smem_8[0];
}

// ============================================================================
// 1. Cast & Elementwise Kernels
// ============================================================================

template <typename Src, typename Dst>
__global__ void cast_kernel(const Src* __restrict__ src, Dst* __restrict__ dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_f32<Dst>(to_f32<Src>(src[idx]));
    }
}

template <typename T>
__global__ void silu_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = from_f32<T>(silu_f(to_f32<T>(x[idx])));
    }
}

template <typename T>
__global__ void gelu_tanh_kernel(const T* __restrict__ x, T* __restrict__ y, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        y[idx] = from_f32<T>(gelu_tanh_f(to_f32<T>(x[idx])));
    }
}

template <typename T>
__global__ void swiglu_kernel(const T* __restrict__ x, T* __restrict__ out, int64_t rows, int64_t half_dim) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * half_dim;
    if (idx < total) {
        int64_t r = idx / half_dim;
        int64_t c = idx % half_dim;
        float gate = to_f32<T>(x[r * (2 * half_dim) + c]);
        float up = to_f32<T>(x[r * (2 * half_dim) + half_dim + c]);
        out[idx] = from_f32<T>(silu_f(gate) * up);
    }
}

template <typename T>
__global__ void add_inplace_kernel(T* __restrict__ dst, const T* __restrict__ src, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = from_f32<T>(to_f32<T>(dst[idx]) + to_f32<T>(src[idx]));
    }
}

// x[m, d] += gate_table[seg_ids[m] * D + d] * branch[m, d]
template <typename T>
__global__ void gated_residual_segmented_kernel(
    T* __restrict__ x,
    const T* __restrict__ branch,
    const float* __restrict__ gate_table,
    const int32_t* __restrict__ seg_ids,
    int64_t rows,
    int64_t dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * dim;
    if (idx < total) {
        int64_t m = idx / dim;
        int64_t d = idx % dim;
        int32_t seg = seg_ids[m];
        float g = gate_table[(int64_t)seg * dim + d];
        float v = to_f32<T>(x[idx]) + g * to_f32<T>(branch[idx]);
        x[idx] = from_f32<T>(v);
    }
}

// x[m, d] += scale[d] * branch[m, d]
template <typename T>
__global__ void scaled_residual_kernel(
    T* __restrict__ x,
    const T* __restrict__ branch,
    const float* __restrict__ scale,
    int64_t rows,
    int64_t dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * dim;
    if (idx < total) {
        int64_t d = idx % dim;
        float v = to_f32<T>(x[idx]) + scale[d] * to_f32<T>(branch[idx]);
        x[idx] = from_f32<T>(v);
    }
}

// out[m, d] = x[m, d] * (1 + scale[seg[m], d]) + shift[seg[m], d] (without RMSNorm)
template <typename T>
__global__ void scale_shift_segmented_kernel(
    const T* __restrict__ x,
    const float* __restrict__ shift_table,
    const float* __restrict__ scale_table,
    const int32_t* __restrict__ seg_ids,
    T* __restrict__ out,
    int64_t rows,
    int64_t dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * dim;
    if (idx < total) {
        int64_t m = idx / dim;
        int64_t d = idx % dim;
        int32_t seg = seg_ids ? seg_ids[m] : 0;
        float xv = to_f32<T>(x[idx]);
        float sc = to_f32<T>(from_f32<T>(scale_table[(int64_t)seg * dim + d]));
        float sh = to_f32<T>(from_f32<T>(shift_table[(int64_t)seg * dim + d]));
        float m1 = to_f32<T>(from_f32<T>(xv * (1.0f + sc)));
        out[idx] = from_f32<T>(m1 + sh);
    }
}

// out[r, h, d] *= 2.0f * sigmoid(gate_logits[r, h])
template <typename T>
__global__ void apply_head_sigmoid_gate_kernel(
    T* __restrict__ out,
    const T* __restrict__ gate_logits,
    int64_t rows,
    int heads,
    int head_dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t inner = (int64_t)heads * head_dim;
    int64_t total = rows * inner;
    if (idx < total) {
        int64_t r = idx / inner;
        int h = (int)((idx % inner) / head_dim);
        float gl = to_f32<T>(gate_logits[r * heads + h]);
        float gate = to_f32<T>(from_f32<T>(2.0f / (1.0f + expf(-gl))));
        out[idx] = from_f32<T>(to_f32<T>(out[idx]) * gate);
    }
}

// Per-head RoPE: x [rows, heads, head_dim], cos/sin [rows, heads, head_dim / 2]
template <typename T>
__global__ void rope_per_head_inplace_kernel(
    T* __restrict__ x,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    int64_t rows,
    int heads,
    int head_dim,
    int split_pe
) {
    int pairs = head_dim / 2;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total_pairs = rows * (int64_t)heads * pairs;
    if (idx < total_pairs) {
        int p = (int)(idx % pairs);
        int64_t rh = idx / pairs;
        T* head_ptr = x + rh * head_dim;
        float c = cos_table[idx];
        float s = sin_table[idx];
        if (split_pe) {
            float x0 = to_f32<T>(head_ptr[p]);
            float x1 = to_f32<T>(head_ptr[p + pairs]);
            head_ptr[p] = from_f32<T>(c * x0 - s * x1);
            head_ptr[p + pairs] = from_f32<T>(s * x0 + c * x1);
        } else {
            float x0 = to_f32<T>(head_ptr[2 * p]);
            float x1 = to_f32<T>(head_ptr[2 * p + 1]);
            head_ptr[2 * p] = from_f32<T>(c * x0 - s * x1);
            head_ptr[2 * p + 1] = from_f32<T>(s * x0 + c * x1);
        }
    }
}

// ============================================================================
// 2. Fused RMSNorm, LayerNorm, and Segmented RMS-AdaLN
// ============================================================================

template <typename T, typename W>
__global__ void rms_norm_kernel(
    const T* __restrict__ x,
    const W* __restrict__ weight,
    T* __restrict__ out,
    int64_t dim,
    float eps,
    int add_one
) {
    __shared__ float smem[8];
    int64_t row = blockIdx.x;
    const T* x_row = x + row * dim;
    T* out_row = out + row * dim;

    float sum_sq = 0.0f;
    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float v = to_f32<T>(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(sum_sq / (float)dim + eps);

    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float w = weight ? to_f32<W>(weight[d]) : 1.0f;
        if (add_one) w += 1.0f;
        // Preserve PyTorch rms_norm materialization semantics
        float normed = to_f32<T>(x_row[d]) * inv_rms;
        out_row[d] = from_f32<T>(normed * w);
    }
}

template <typename T, typename W>
__global__ void layer_norm_kernel(
    const T* __restrict__ x,
    const W* __restrict__ weight,
    const W* __restrict__ bias,
    T* __restrict__ out,
    int64_t dim,
    float eps
) {
    __shared__ float smem[8];
    int64_t row = blockIdx.x;
    const T* x_row = x + row * dim;
    T* out_row = out + row * dim;

    float sum = 0.0f;
    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        sum += to_f32<T>(x_row[d]);
    }
    float mean = block_reduce_sum_256(sum, smem) / (float)dim;

    float var_sum = 0.0f;
    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float diff = to_f32<T>(x_row[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var_sum, smem) / (float)dim + eps);

    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float n = (to_f32<T>(x_row[d]) - mean) * inv_std;
        float w = weight ? to_f32<W>(weight[d]) : 1.0f;
        float b = bias ? to_f32<W>(bias[d]) : 0.0f;
        out_row[d] = from_f32<T>(n * w + b);
    }
}

// Single-pass RMSNorm(x) * (1 + scale[seg[m], d]) + shift[seg[m], d]
template <typename T, typename W, typename OutT>
__global__ void rms_adaln_segmented_kernel(
    const T* __restrict__ x,
    const W* __restrict__ norm_weight,
    const float* __restrict__ shift_table,
    const float* __restrict__ scale_table,
    const int32_t* __restrict__ seg_ids,
    OutT* __restrict__ out,
    int64_t dim,
    float eps
) {
    __shared__ float smem[8];
    int64_t m = blockIdx.x;
    const T* x_row = x + m * dim;
    OutT* out_row = out + m * dim;
    int32_t seg = seg_ids[m];
    const float* sh_row = shift_table + (int64_t)seg * dim;
    const float* sc_row = scale_table + (int64_t)seg * dim;

    float sum_sq = 0.0f;
    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float v = to_f32<T>(x_row[d]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float inv_rms = rsqrtf(block_reduce_sum_256(sum_sq, smem) / (float)dim + eps);

    for (int64_t d = threadIdx.x; d < dim; d += 256) {
        float w = norm_weight ? to_f32<W>(norm_weight[d]) : 1.0f;
        float h = to_f32<T>(from_f32<T>(to_f32<T>(x_row[d]) * inv_rms * w));
        if constexpr (std::is_same<OutT, float>::value) {
            out_row[d] = h * (1.0f + sc_row[d]) + sh_row[d];
        } else {
            float sc_t = to_f32<OutT>(from_f32<OutT>(sc_row[d]));
            float sh_t = to_f32<OutT>(from_f32<OutT>(sh_row[d]));
            float m1 = to_f32<OutT>(from_f32<OutT>(h * (1.0f + sc_t)));
            out_row[d] = from_f32<OutT>(m1 + sh_t);
        }
    }
}

// ============================================================================
// 3. Fused In-Place Strided QK-RMSNorm + Split-Half Partial RoPE
// ============================================================================
// Grid: (S, H_q + H_k), Block: 32 (1 warp per head!)
template <typename T, typename W>
__global__ void qk_rms_rope_split_half_inplace_kernel(
    T* __restrict__ q_base,
    int64_t q_stride_s,
    T* __restrict__ k_base,
    int64_t k_stride_s,
    const W* __restrict__ q_norm_w,
    const W* __restrict__ k_norm_w,
    const float* __restrict__ cos_table, // [S, pairs] where pairs = rot_dim / 2, or nullptr if rope skipped
    const float* __restrict__ sin_table, // [S, pairs]
    int h_q,
    int h_k,
    int head_dim,
    int rot_dim,
    float eps,
    int add_one
) {
    int64_t s = blockIdx.x;
    int head_idx = blockIdx.y;
    int lane = threadIdx.x; // 0..31

    bool is_q = (head_idx < h_q);
    int local_h = is_q ? head_idx : (head_idx - h_q);
    T* row = is_q ? (q_base + s * q_stride_s + (int64_t)local_h * head_dim)
                  : (k_base + s * k_stride_s + (int64_t)local_h * head_dim);
    const W* nw = is_q ? q_norm_w : k_norm_w;

    float inv_rms = 1.0f;
    if (nw != nullptr || eps > 0.0f) {
        float sum_sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float v = to_f32<T>(row[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = warp_reduce_sum(sum_sq);
        sum_sq = __shfl_sync(0xffffffffu, sum_sq, 0);
        inv_rms = rsqrtf(sum_sq / (float)head_dim + eps);
    }

    // Normalize in registers / shared 128-element buffer
    __shared__ float sh_head[256];
    for (int d = lane; d < head_dim; d += 32) {
        float w = nw ? to_f32<W>(nw[d]) : 1.0f;
        if (add_one) w += 1.0f;
        float val = (nw != nullptr || eps > 0.0f) ? (to_f32<T>(row[d]) * inv_rms * w) : to_f32<T>(row[d]);
        // Match intermediate dtype rounding of x_norm before RoPE
        sh_head[d] = to_f32<T>(from_f32<T>(val));
    }
    __syncwarp();

    int pairs = rot_dim / 2;
    if (cos_table != nullptr && sin_table != nullptr && pairs > 0) {
        const float* c_ptr = cos_table + s * pairs;
        const float* s_ptr = sin_table + s * pairs;
        for (int p = lane; p < pairs; p += 32) {
            float x0 = sh_head[p];
            float x1 = sh_head[p + pairs];
            float c = c_ptr[p];
            float sn = s_ptr[p];
            row[p] = from_f32<T>(c * x0 - sn * x1);
            row[p + pairs] = from_f32<T>(sn * x0 + c * x1);
        }
        for (int d = rot_dim + lane; d < head_dim; d += 32) {
            row[d] = from_f32<T>(sh_head[d]);
        }
    } else {
        for (int d = lane; d < head_dim; d += 32) {
            row[d] = from_f32<T>(sh_head[d]);
        }
    }
}

// ============================================================================
// 4. Register-Resident PTX m16n8k16 FlashAttention-2 Kernel (BF16 & FP16, Dh=64 & Dh=128)
// ============================================================================
// BR = 64 (4 warps x 16 Q-rows), BC = 64.
// Q, S, P, and O accumulators stay 100% in warp registers!
// Shared memory is ONLY 18.4 KB (`kv_smem`), reused for row-major K [64, Dh+8] then transposed V^T [Dh, 72],
// enabling 5 concurrent CTAs/SM on Ampere/Ada/Hopper/Blackwell with zero bank conflicts!

template <typename T> __device__ __forceinline__ uint16_t to_raw16(T v);
template <> __device__ __forceinline__ uint16_t to_raw16<__half>(__half v) { return __half_as_ushort(v); }
template <> __device__ __forceinline__ uint16_t to_raw16<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat16_as_ushort(v); }

template <typename T> __device__ __forceinline__ uint32_t pack2_raw(T v0, T v1) {
    return (uint32_t)to_raw16<T>(v0) | ((uint32_t)to_raw16<T>(v1) << 16);
}

template <typename T> __device__ __forceinline__ uint32_t pack2_f32(float f0, float f1);
template <> __device__ __forceinline__ uint32_t pack2_f32<__half>(float f0, float f1) {
    half2 h2 = __floats2half2_rn(f0, f1);
    uint32_t r;
    memcpy(&r, &h2, 4);
    return r;
}
template <> __device__ __forceinline__ uint32_t pack2_f32<__nv_bfloat16>(float f0, float f1) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(f0, f1);
    uint32_t r;
    memcpy(&r, &b2, 4);
    return r;
}

template <typename T>
__device__ __forceinline__ void mma_m16n8k16_f32(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
#if __CUDA_ARCH__ >= 800
    if constexpr (std::is_same<T, __nv_bfloat16>::value) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
            : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
              "r"(b[0]), "r"(b[1]),
              "f"(d[0]), "f"(d[1]), "f"(d[2]), "f"(d[3])
        );
    }
#endif
}

__device__ __forceinline__ void cp_async16_zfill(void* smem_ptr, const void* gmem_ptr, bool valid) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n"
        :
        : "r"(smem_u32), "l"(gmem_ptr), "r"((int)valid)
        : "memory"
    );
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t (&b)[2], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(smem_u32)
    );
#endif
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(uint32_t (&b)[2], const void* smem_ptr) {
#if __CUDA_ARCH__ >= 800
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(smem_u32)
    );
#endif
}

template <typename T, int HEAD_DIM>
__global__ void __launch_bounds__(256, (HEAD_DIM <= 64 ? 2 : 1)) flash_attn_wmma_kernel(
    const T* __restrict__ q_ptr, int64_t q_stride_b, int64_t q_stride_s,
    const T* __restrict__ k_ptr, int64_t k_stride_b, int64_t k_stride_s,
    const T* __restrict__ v_ptr, int64_t v_stride_b, int64_t v_stride_s,
    T* __restrict__ out_ptr,
    int B, int Sq, int Skv, int Hq, int Hkv,
    float scale, int is_causal
) {
    constexpr int BR = 128;                  // 8 warps x 16 Q-rows -> 50% less K/V DRAM traffic!
    constexpr int BC = 64;
    constexpr int K_TILES = HEAD_DIM / 16;   // 8 for Dh=128, 4 for Dh=64
    constexpr int D_TILES = HEAD_DIM / 8;    // 16 for Dh=128, 8 for Dh=64
    constexpr int N_TILES = BC / 8;          // 8
    constexpr int K_LD = HEAD_DIM + 8;       // 136 or 72 (16B aligned, 4 mod 32 banks -> zero bank conflicts!)
    constexpr int VECS_PER_HEAD = HEAD_DIM / 8;

    int q_tile_idx = blockIdx.x;
    int bh = blockIdx.y;
    int b = bh / Hq;
    int hq = bh % Hq;
    int hkv = hq / (Hq / Hkv);

    int tid = threadIdx.x;       // 0..255
    int warp_id = tid >> 5;      // 0..7
    int lane = tid & 31;         // 0..31
    int g = lane >> 2;           // 0..7
    int qd = lane & 3;           // 0..3

    int block_q0 = q_tile_idx * BR;
    if (block_q0 >= Sq) return;

    __shared__ __align__(16) T k_smem[BC * K_LD];
    __shared__ __align__(16) T v_smem[BC * K_LD];

    const T* q_batch = q_ptr + (int64_t)b * q_stride_b + (int64_t)hq * HEAD_DIM;
    const T* k_batch = k_ptr + (int64_t)b * k_stride_b + (int64_t)hkv * HEAD_DIM;
    const T* v_batch = v_ptr + (int64_t)b * v_stride_b + (int64_t)hkv * HEAD_DIM;

    int q_row0 = block_q0 + warp_id * 16 + g;
    int q_row1 = q_row0 + 8;

    // Load Q directly into warp registers across K_TILES!
    uint32_t q_reg[K_TILES][4];
    #pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
        int c0 = kt * 16 + qd * 2;
        int c1 = c0 + 8;
        if (q_row0 < Sq) {
            const T* r0 = q_batch + (int64_t)q_row0 * q_stride_s;
            q_reg[kt][0] = *reinterpret_cast<const uint32_t*>(r0 + c0);
            q_reg[kt][2] = *reinterpret_cast<const uint32_t*>(r0 + c1);
        } else {
            q_reg[kt][0] = 0u;
            q_reg[kt][2] = 0u;
        }
        if (q_row1 < Sq) {
            const T* r1 = q_batch + (int64_t)q_row1 * q_stride_s;
            q_reg[kt][1] = *reinterpret_cast<const uint32_t*>(r1 + c0);
            q_reg[kt][3] = *reinterpret_cast<const uint32_t*>(r1 + c1);
        } else {
            q_reg[kt][1] = 0u;
            q_reg[kt][3] = 0u;
        }
    }

    float o_acc[D_TILES][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        o_acc[dt][0] = 0.0f;
        o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f;
        o_acc[dt][3] = 0.0f;
    }

    float m_prev[2] = {-1e30f, -1e30f};
    float l_prev[2] = {0.0f, 0.0f};
    float scale_log2 = scale * 1.4426950408889634f; // M_LOG2E for 1-cycle SFU exp2f!

    int max_kv = is_causal ? min(Skv, block_q0 + BR) : Skv;
    if (max_kv <= 0) return;

    // Async prefetch K[0] into k_smem
    #pragma unroll
    for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 256) {
        int kr = v_idx / VECS_PER_HEAD;
        int kc8 = (v_idx % VECS_PER_HEAD) * 8;
        int gk_row = kr;
        cp_async16_zfill(k_smem + kr * K_LD + kc8, k_batch + (int64_t)gk_row * k_stride_s + kc8, gk_row < Skv);
    }
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    int k_ldm_r = lane & 7;
    int k_ldm_c8 = ((lane >> 3) & 1) * 8;
    int v_ldm_r = lane & 15;

    for (int kv0 = 0; kv0 < max_kv; kv0 += BC) {
        // 1. Overlap async prefetch of V[kv0] into v_smem WHILE computing Q @ K^T + online softmax!
        #pragma unroll
        for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 256) {
            int vr = v_idx / VECS_PER_HEAD;
            int vc8 = (v_idx % VECS_PER_HEAD) * 8;
            int gv_row = kv0 + vr;
            cp_async16_zfill(v_smem + vr * K_LD + vc8, v_batch + (int64_t)gv_row * v_stride_s + vc8, gv_row < Skv);
        }
        cp_async_commit();

        // 2. Compute S [16, 64] = Q [16, Dh] @ K [64, Dh]^T via hardware ldmatrix + mma.sync
        float s_acc[N_TILES][4];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            s_acc[nt][0] = 0.0f;
            s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f;
            s_acc[nt][3] = 0.0f;
            const T* k_base_row = k_smem + (nt * 8 + k_ldm_r) * K_LD + k_ldm_c8;
            #pragma unroll
            for (int kt = 0; kt < K_TILES; ++kt) {
                uint32_t b_frag[2];
                ldmatrix_x2_b16(b_frag, k_base_row + kt * 16);
                mma_m16n8k16_f32<T>(s_acc[nt], q_reg[kt], b_frag);
            }
        }

        // 3. Register-only Online Softmax via 1-cycle SFU exp2f!
        float row_max[2] = {-1e30f, -1e30f};
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            int col0 = kv0 + nt * 8 + qd * 2;
            int col1 = col0 + 1;

            bool v00 = (col0 < Skv) && (!is_causal || col0 <= q_row0);
            bool v01 = (col1 < Skv) && (!is_causal || col1 <= q_row0);
            bool v10 = (col0 < Skv) && (!is_causal || col0 <= q_row1);
            bool v11 = (col1 < Skv) && (!is_causal || col1 <= q_row1);

            s_acc[nt][0] = v00 ? (s_acc[nt][0] * scale_log2) : -1e30f;
            s_acc[nt][1] = v01 ? (s_acc[nt][1] * scale_log2) : -1e30f;
            s_acc[nt][2] = v10 ? (s_acc[nt][2] * scale_log2) : -1e30f;
            s_acc[nt][3] = v11 ? (s_acc[nt][3] * scale_log2) : -1e30f;

            row_max[0] = fmaxf(row_max[0], fmaxf(s_acc[nt][0], s_acc[nt][1]));
            row_max[1] = fmaxf(row_max[1], fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 1));
            row_max[r] = fmaxf(row_max[r], __shfl_xor_sync(0xffffffffu, row_max[r], 2));
        }

        float m_new[2] = {fmaxf(m_prev[0], row_max[0]), fmaxf(m_prev[1], row_max[1])};
        float alpha[2] = {
            (m_prev[0] <= -1e29f) ? 0.0f : exp2f(m_prev[0] - m_new[0]),
            (m_prev[1] <= -1e29f) ? 0.0f : exp2f(m_prev[1] - m_new[1])
        };

        if (kv0 > 0) {
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                o_acc[dt][0] *= alpha[0];
                o_acc[dt][1] *= alpha[0];
                o_acc[dt][2] *= alpha[1];
                o_acc[dt][3] *= alpha[1];
            }
        }

        float row_sum[2] = {0.0f, 0.0f};
        uint32_t p_reg[BC / 16][4];
        #pragma unroll
        for (int kc = 0; kc < BC / 16; ++kc) {
            int nt0 = 2 * kc;
            int nt1 = 2 * kc + 1;
            float p00 = (s_acc[nt0][0] <= -1e29f) ? 0.0f : exp2f(s_acc[nt0][0] - m_new[0]);
            float p01 = (s_acc[nt0][1] <= -1e29f) ? 0.0f : exp2f(s_acc[nt0][1] - m_new[0]);
            float p10 = (s_acc[nt0][2] <= -1e29f) ? 0.0f : exp2f(s_acc[nt0][2] - m_new[1]);
            float p11 = (s_acc[nt0][3] <= -1e29f) ? 0.0f : exp2f(s_acc[nt0][3] - m_new[1]);

            float q00 = (s_acc[nt1][0] <= -1e29f) ? 0.0f : exp2f(s_acc[nt1][0] - m_new[0]);
            float q01 = (s_acc[nt1][1] <= -1e29f) ? 0.0f : exp2f(s_acc[nt1][1] - m_new[0]);
            float q10 = (s_acc[nt1][2] <= -1e29f) ? 0.0f : exp2f(s_acc[nt1][2] - m_new[1]);
            float q11 = (s_acc[nt1][3] <= -1e29f) ? 0.0f : exp2f(s_acc[nt1][3] - m_new[1]);

            row_sum[0] += (p00 + p01) + (q00 + q01);
            row_sum[1] += (p10 + p11) + (q10 + q11);

            p_reg[kc][0] = pack2_f32<T>(p00, p01);
            p_reg[kc][1] = pack2_f32<T>(p10, p11);
            p_reg[kc][2] = pack2_f32<T>(q00, q01);
            p_reg[kc][3] = pack2_f32<T>(q10, q11);
        }

        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 1);
            row_sum[r] += __shfl_xor_sync(0xffffffffu, row_sum[r], 2);
            m_prev[r] = m_new[r];
            l_prev[r] = l_prev[r] * alpha[r] + row_sum[r];
        }

        // Wait for V[kv0] prefetch to land in v_smem
        cp_async_wait<0>();
        __syncthreads();

        // 4. Overlap async prefetch of K[kv0 + BC] into k_smem WHILE computing P @ V!
        int next_kv0 = kv0 + BC;
        if (next_kv0 < max_kv) {
            #pragma unroll
            for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 256) {
                int kr = v_idx / VECS_PER_HEAD;
                int kc8 = (v_idx % VECS_PER_HEAD) * 8;
                int gk_row = next_kv0 + kr;
                cp_async16_zfill(k_smem + kr * K_LD + kc8, k_batch + (int64_t)gk_row * k_stride_s + kc8, gk_row < Skv);
            }
            cp_async_commit();
        }

        // 5. O [16, HEAD_DIM] += P [16, 64] @ V [64, HEAD_DIM] via hardware transposed ldmatrix!
        #pragma unroll
        for (int kc = 0; kc < BC / 16; ++kc) {
            const T* v_base_row = v_smem + (kc * 16 + v_ldm_r) * K_LD;
            #pragma unroll
            for (int dt = 0; dt < D_TILES; ++dt) {
                uint32_t vb[2];
                ldmatrix_x2_trans_b16(vb, v_base_row + dt * 8);
                mma_m16n8k16_f32<T>(o_acc[dt], p_reg[kc], vb);
            }
        }

        if (next_kv0 < max_kv) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    float inv_l0 = (l_prev[0] > 0.0f) ? (1.0f / l_prev[0]) : 0.0f;
    float inv_l1 = (l_prev[1] > 0.0f) ? (1.0f / l_prev[1]) : 0.0f;
    T* out_batch = out_ptr + (int64_t)b * Sq * Hq * HEAD_DIM + (int64_t)hq * HEAD_DIM;

    #pragma unroll
    for (int dt = 0; dt < D_TILES; ++dt) {
        int col = dt * 8 + qd * 2;
        if (q_row0 < Sq) {
            *reinterpret_cast<uint32_t*>(out_batch + (int64_t)q_row0 * (Hq * HEAD_DIM) + col) =
                pack2_f32<T>(o_acc[dt][0] * inv_l0, o_acc[dt][1] * inv_l0);
        }
        if (q_row1 < Sq) {
            *reinterpret_cast<uint32_t*>(out_batch + (int64_t)q_row1 * (Hq * HEAD_DIM) + col) =
                pack2_f32<T>(o_acc[dt][2] * inv_l1, o_acc[dt][3] * inv_l1);
        }
    }
}

// Generic FP32 SDPA fallback for Audio VAE encoder (small seq, arbitrary Dh like 256)
__global__ void sdpa_f32_kernel(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int B, int H, int S, int Dh, float scale, int is_causal
) {
    int q_row = blockIdx.x;
    int bh = blockIdx.y;
    if (q_row >= S) return;
    int lane = threadIdx.x; // 0..31

    const float* q_vec = q + ((int64_t)bh * S + q_row) * Dh;
    const float* k_mat = k + (int64_t)bh * S * Dh;
    const float* v_mat = v + (int64_t)bh * S * Dh;
    float* o_vec = out + ((int64_t)bh * S + q_row) * Dh;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc[8] = {0.0f}; // up to Dh <= 256 (8 per lane)

    int limit = is_causal ? (q_row + 1) : S;
    for (int kv = 0; kv < limit; ++kv) {
        const float* k_vec = k_mat + (int64_t)kv * Dh;
        float dot = 0.0f;
        for (int d = lane; d < Dh; d += 32) {
            dot = fmaf(q_vec[d], k_vec[d], dot);
        }
        dot = warp_reduce_sum(dot);
        dot = __shfl_sync(0xffffffffu, dot, 0) * scale;

        float m_new = fmaxf(m_prev, dot);
        float alpha = (m_prev <= -1e29f) ? 0.0f : expf(m_prev - m_new);
        float p = expf(dot - m_new);
        l_prev = l_prev * alpha + p;
        m_prev = m_new;

        const float* v_vec = v_mat + (int64_t)kv * Dh;
        for (int i = 0; i * 32 + lane < Dh && i < 8; ++i) {
            acc[i] = acc[i] * alpha + p * v_vec[i * 32 + lane];
        }
    }
    float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i * 32 + lane < Dh && i < 8; ++i) {
        o_vec[i * 32 + lane] = acc[i] * inv_l;
    }
}

// ============================================================================
// 5. Warp-Shuffle Register Hadamard ConvRot (Zero LMEM Spills!) & Epilogue
// ============================================================================
__device__ __forceinline__ float h4_bfly(int d, float m0, float m1, float m2, float m3) {
    int neg = 3 - d;
    float y0 = (neg == 0) ? -m0 : m0;
    float y1 = (neg == 1) ? -m1 : m1;
    float y2 = (neg == 2) ? -m2 : m2;
    float y3 = (neg == 3) ? -m3 : m3;
    return 0.5f * (((y0 + y1) + y2) + y3);
}

// Fast warp-shuffle kernel for group_size == 256 (covers 100% of Qwen3-VL, MiniMax H3 DiT, and Video VAE!).
// Compile-time `MAX_GROUPS_PER_WARP` keeps `v[MAX_GROUPS_PER_WARP][8]` strictly in hardware registers!
template <typename T, typename W, int BLOCK_THREADS, int MAX_GROUPS_PER_WARP>
__global__ void __launch_bounds__(BLOCK_THREADS) hadamard_quant_convrot256_warp_kernel(
    const T* __restrict__ x,
    const W* __restrict__ rms_weight,
    int8_t* __restrict__ q_out,
    float* __restrict__ row_scales,
    int64_t K,
    int act_mode,
    float rms_eps
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float warp_smem[NUM_WARPS];
    __shared__ float block_val;

    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t in_stride = (act_mode == 1) ? (2 * K) : K;
    const T* x_row = x + row * in_stride;

    float inv_rms = 1.0f;
    if (act_mode == 2) {
        float sq = 0.0f;
        for (int64_t c = tid; c < K; c += BLOCK_THREADS) {
            float val = to_f32<T>(x_row[c]);
            sq = fmaf(val, val, sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) warp_smem[wid] = sq;
        __syncthreads();
        if (wid == 0) {
            float tot = (lane < NUM_WARPS) ? warp_smem[lane] : 0.0f;
            tot = warp_reduce_sum(tot);
            if (lane == 0) block_val = rsqrtf(tot / (float)K + rms_eps);
        }
        __syncthreads();
        inv_rms = block_val;
    }

    int n_groups = (int)(K / 256);
    int d0 = lane & 3;
    int d1 = (lane >> 2) & 3;
    int e_of[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d2 = ((lane >> 4) & 1) | ((j & 1) << 1);
        int d3 = j >> 1;
        e_of[j] = d0 + 4 * d1 + 16 * d2 + 64 * d3;
    }

    float v[MAX_GROUPS_PER_WARP][8];
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx < n_groups) {
            int64_t base = (int64_t)g_idx * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int64_t col = base + e_of[j];
                float val;
                if (act_mode == 0) {
                    val = to_f32<T>(x_row[col]);
                } else if (act_mode == 1) {
                    float gate = to_f32<T>(x_row[col]);
                    float up = to_f32<T>(x_row[K + col]);
                    val = to_f32<T>(from_f32<T>(silu_f(gate) * up));
                } else if (act_mode == 3) {
                    val = to_f32<T>(from_f32<T>(gelu_tanh_f(to_f32<T>(x_row[col]))));
                } else {
                    float rw = rms_weight ? to_f32<W>(rms_weight[col]) : 1.0f;
                    val = to_f32<T>(from_f32<T>(to_f32<T>(x_row[col]) * inv_rms * rw));
                }
                v[it][j] = val;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[it][j] = 0.0f;
        }
    }

    // 4-stage Regular Hadamard butterfly 100% in registers via warp shuffles!
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        if (it * NUM_WARPS + wid >= n_groups) continue;

        #pragma unroll
        for (int stage = 0; stage < 2; ++stage) {
            int sh = (stage == 0) ? 1 : 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s0 = v[it][j];
                float a1 = __shfl_xor_sync(0xffffffffu, s0, sh);
                float a2 = __shfl_xor_sync(0xffffffffu, s0, 2 * sh);
                float a3 = __shfl_xor_sync(0xffffffffu, s0, 3 * sh);
                // Since 3 - d == d ^ 3 for 2-bit d, m[3 - d] is always a3! Zero stack frame, zero branches!
                v[it][j] = 0.5f * ((s0 + a1) + (a2 - a3));
            }
        }

        float nv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s0 = v[it][j];
            float p_lane = __shfl_xor_sync(0xffffffffu, s0, 16);
            float s1 = v[it][j ^ 1];
            float p_both = __shfl_xor_sync(0xffffffffu, s1, 16);
            nv[j] = 0.5f * ((s0 + p_lane) + (s1 - p_both));
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d3 = j >> 1;
            int j0 = j & 1;
            v[it][j] = h4_bfly(d3, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6]);
        }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        if (it * NUM_WARPS + wid >= n_groups) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_max = fmaxf(local_max, fabsf(v[it][j]));
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) warp_smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float rmax = (lane < NUM_WARPS) ? warp_smem[lane] : 0.0f;
        rmax = warp_reduce_max(rmax);
        if (lane == 0) {
            float sc = fmaxf(rmax * (1.0f / 127.0f), 1e-30f);
            row_scales[row] = sc;
            block_val = to_f32<T>(from_f32<T>(sc));
        }
    }
    __syncthreads();
    float sc_t = block_val;

    int8_t* q_row = q_out + row * K;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx >= n_groups) continue;
        int64_t base = (int64_t)g_idx * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float val_t = to_f32<T>(from_f32<T>(v[it][j]));
            float scaled = to_f32<T>(from_f32<T>(val_t / sc_t));
            int qv = (int)nearbyintf(scaled);
            q_row[base + e_of[j]] = (int8_t)max(-128, min(127, qv));
        }
    }
}

// Fallback kernel for group_size == 64 or non-256-multiple K (used only on small-M adaln_proj at load time)
template <typename T, typename W>
__global__ void __launch_bounds__(256) hadamard_quant_int8_rowwise_fallback_kernel(
    const T* __restrict__ x,
    const W* __restrict__ rms_weight,
    int8_t* __restrict__ q_out,
    float* __restrict__ row_scales,
    int64_t K,
    int group_size,
    int act_mode,
    float rms_eps
) {
    __shared__ float smem_rot[256];
    __shared__ float smem_red[8];

    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int64_t in_stride = (act_mode == 1) ? (2 * K) : K;
    const T* x_row = x + row * in_stride;

    float inv_rms = 1.0f;
    if (act_mode == 2) {
        float sq = 0.0f;
        for (int64_t c = tid; c < K; c += 256) {
            float v = to_f32<T>(x_row[c]);
            sq = fmaf(v, v, sq);
        }
        inv_rms = rsqrtf(block_reduce_sum_256(sq, smem_red) / (float)K + rms_eps);
    }

    int num_blocks = (int)((K + 255) / 256);
    float local_max = 0.0f;

    // Pass 1: find row_max without vals[] spill
    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = 0.0f;
        if (col < K) {
            if (act_mode == 0) v = to_f32<T>(x_row[col]);
            else if (act_mode == 1) v = silu_f(to_f32<T>(x_row[col])) * to_f32<T>(x_row[K + col]);
            else if (act_mode == 3) v = gelu_tanh_f(to_f32<T>(x_row[col]));
            else v = to_f32<T>(from_f32<T>(to_f32<T>(x_row[col]) * inv_rms * (rms_weight ? to_f32<W>(rms_weight[col]) : 1.0f)));
            v = to_f32<T>(from_f32<T>(v));
        }
        if (group_size == 64) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 16; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = 0.5f * (((smem_rot[base] + smem_rot[base + stride]) + smem_rot[base + 2 * stride]) + smem_rot[base + 3 * stride]
                          - 2.0f * smem_rot[base + (3 - q) * stride]);
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid];
        }
        if (col < K) local_max = fmaxf(local_max, fabsf(v));
        __syncthreads();
    }

    float sc = fmaxf(block_reduce_max_256(local_max, smem_red) / 127.0f, 1e-30f);
    if (tid == 0) row_scales[row] = sc;
    float sc_t = to_f32<T>(from_f32<T>(sc));

    int8_t* q_row = q_out + row * K;
    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = 0.0f;
        if (col < K) {
            if (act_mode == 0) v = to_f32<T>(x_row[col]);
            else if (act_mode == 1) v = silu_f(to_f32<T>(x_row[col])) * to_f32<T>(x_row[K + col]);
            else if (act_mode == 3) v = gelu_tanh_f(to_f32<T>(x_row[col]));
            else v = to_f32<T>(from_f32<T>(to_f32<T>(x_row[col]) * inv_rms * (rms_weight ? to_f32<W>(rms_weight[col]) : 1.0f)));
            v = to_f32<T>(from_f32<T>(v));
        }
        if (group_size == 64) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 16; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = 0.5f * (((smem_rot[base] + smem_rot[base + stride]) + smem_rot[base + 2 * stride]) + smem_rot[base + 3 * stride]
                          - 2.0f * smem_rot[base + (3 - q) * stride]);
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid];
        }
        if (col < K) {
            float val_t = to_f32<T>(from_f32<T>(v));
            float scaled = to_f32<T>(from_f32<T>(val_t / sc_t));
            q_row[col] = (int8_t)max(-128, min(127, (int)nearbyintf(scaled)));
        }
        __syncthreads();
    }
}

// epilogue_mode:
// 0 = out[m, n] = val
// 1 = out[m, n] = residual[m, n] + gate_table[seg_ids[m] * N + n] * val
// 2 = out[m, n] = residual[m, n] + res_scale[n] * val
// 3 = out[m, n] = residual[m, n] + val
template <typename OutT>
__global__ void int8_dequant_epilogue_kernel(
    const int32_t* __restrict__ c_i32,
    const float* __restrict__ row_scales,
    const float* __restrict__ w_scales, // [N] or [1]
    int w_scale_is_scalar,
    const float* __restrict__ bias_f32, // optional [N] in FP32
    const OutT* __restrict__ residual,  // optional [M, N]
    const float* __restrict__ gate_or_scale, // [num_segs, N] for mode 1, [N] for mode 2
    const int32_t* __restrict__ seg_ids,     // [M] for mode 1
    OutT* __restrict__ out,
    int64_t M,
    int64_t N,
    int epilogue_mode
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = M * N;
    if (idx < total) {
        int64_t m = idx / N;
        int64_t n = idx % N;
        float ws = w_scale_is_scalar ? w_scales[0] : w_scales[n];
        float val = (float)c_i32[idx] * row_scales[m] * ws;
        if (bias_f32) val += to_f32<OutT>(from_f32<OutT>(bias_f32[n]));
        val = to_f32<OutT>(from_f32<OutT>(val));

        if (epilogue_mode == 1) {
            int32_t seg = seg_ids[m];
            float g = to_f32<OutT>(from_f32<OutT>(gate_or_scale[(int64_t)seg * N + n]));
            val = to_f32<OutT>(residual[idx]) + g * val;
        } else if (epilogue_mode == 2) {
            float s = to_f32<OutT>(from_f32<OutT>(gate_or_scale[n]));
            val = to_f32<OutT>(residual[idx]) + s * val;
        } else if (epilogue_mode == 3) {
            val = to_f32<OutT>(residual[idx]) + val;
        }
        out[idx] = from_f32<OutT>(val);
    }
}

// ============================================================================
// 6. INT8 / BF16 Embedding Gather & LoRA Weight Merge Kernels
// ============================================================================

template <typename OutT>
__global__ void int8_embedding_gather_kernel(
    const int8_t* __restrict__ weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    const int64_t* __restrict__ token_ids,
    OutT* __restrict__ out,
    int64_t num_tokens,
    int64_t dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = num_tokens * dim;
    if (idx < total) {
        int64_t t = idx / dim;
        int64_t d = idx % dim;
        int64_t tok = token_ids[t];
        float ws = w_scale_is_scalar ? w_scales[0] : w_scales[tok];
        out[idx] = from_f32<OutT>((float)weight[tok * dim + d] * ws);
    }
}

// Dequantize rotated INT8 weight [N, K] back to unrotated FP32 [N, K]: W = (Q * w_scale) @ H^T (Note H is symmetric: H == H^T!)
__global__ void __launch_bounds__(256) dequant_convrot_i8_to_f32_kernel(
    const int8_t* __restrict__ q_weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    float* __restrict__ out_f32,
    int64_t K,
    int group_size
) {
    __shared__ float smem_rot[256];
    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    float ws = w_scale_is_scalar ? w_scales[0] : w_scales[row];

    int num_blocks = (int)((K + 255) / 256);
    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = (col < K) ? ((float)q_weight[row * K + col] * ws) : 0.0f;

        if (group_size == 256) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 64; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = (smem_rot[base] + smem_rot[base + stride] + smem_rot[base + 2 * stride] + smem_rot[base + 3 * stride])
                          - 2.0f * smem_rot[base + (3 - q) * stride];
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid] * 0.0625f;
        } else if (group_size == 64) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 16; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = (smem_rot[base] + smem_rot[base + stride] + smem_rot[base + 2 * stride] + smem_rot[base + 3 * stride])
                          - 2.0f * smem_rot[base + (3 - q) * stride];
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid] * 0.125f;
        }

        if (col < K) {
            out_f32[row * K + col] = v;
        }
        __syncthreads();
    }
}

// Fast warp-shuffle dequantizer for group_size == 256: 1 warp per (row, 256-group), zero SMEM, zero barriers!
__global__ void __launch_bounds__(32) dequant_convrot256_i8_to_f32_warp_kernel(
    const int8_t* __restrict__ q_weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    float* __restrict__ out_f32,
    int64_t K
) {
    int64_t row = blockIdx.x;
    int g_idx = blockIdx.y;
    int lane = threadIdx.x;
    float ws = w_scale_is_scalar ? w_scales[0] : w_scales[row];

    int d0 = lane & 3;
    int d1 = (lane >> 2) & 3;
    int e_of[8];
    float v[8];
    int64_t base = row * K + (int64_t)g_idx * 256;

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d2 = ((lane >> 4) & 1) | ((j & 1) << 1);
        int d3 = j >> 1;
        e_of[j] = d0 + 4 * d1 + 16 * d2 + 64 * d3;
        v[j] = (float)q_weight[base + e_of[j]] * ws;
    }

    #pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        int sh = (stage == 0) ? 1 : 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s0 = v[j];
            float a1 = __shfl_xor_sync(0xffffffffu, s0, sh);
            float a2 = __shfl_xor_sync(0xffffffffu, s0, 2 * sh);
            float a3 = __shfl_xor_sync(0xffffffffu, s0, 3 * sh);
            v[j] = 0.5f * ((s0 + a1) + (a2 - a3));
        }
    }

    float nv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float s0 = v[j];
        float p_lane = __shfl_xor_sync(0xffffffffu, s0, 16);
        float s1 = v[j ^ 1];
        float p_both = __shfl_xor_sync(0xffffffffu, s1, 16);
        nv[j] = 0.5f * ((s0 + p_lane) + (s1 - p_both));
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d3 = j >> 1;
        int j0 = j & 1;
        float out_v = h4_bfly(d3, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6]);
        out_f32[base + e_of[j]] = __half2float(__float2half_rn(out_v));
    }
}

// Exact PCG-32 stochastic rounding matching `comfy_kitchen/backends/cuda/ops/int8_linear.cu` (`InputType = __half` for CUDA LoRA merge!)
__device__ __forceinline__ uint32_t ck_pcg_hash(uint32_t x) {
    uint32_t state = x * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

template <int BLOCK_THREADS, int MAX_GROUPS_PER_WARP>
__global__ void __launch_bounds__(BLOCK_THREADS) rotate_quant_convrot256_f32_to_i8_warp_kernel(
    const float* __restrict__ w_f32,
    int8_t* __restrict__ q_out,
    float* __restrict__ w_scales,
    int64_t K,
    uint64_t sr_seed
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float warp_smem[NUM_WARPS];
    __shared__ float block_sc_h;

    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_groups = (int)(K / 256);

    int d0 = lane & 3;
    int d1 = (lane >> 2) & 3;
    int e_of[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d2 = ((lane >> 4) & 1) | ((j & 1) << 1);
        int d3 = j >> 1;
        e_of[j] = d0 + 4 * d1 + 16 * d2 + 64 * d3;
    }

    float v[MAX_GROUPS_PER_WARP][8];
    const float* w_row = w_f32 + row * K;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx < n_groups) {
            int64_t base = (int64_t)g_idx * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[it][j] = __half2float(__float2half_rn(w_row[base + e_of[j]]));
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[it][j] = 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        if (it * NUM_WARPS + wid >= n_groups) continue;

        #pragma unroll
        for (int stage = 0; stage < 2; ++stage) {
            int sh = (stage == 0) ? 1 : 4;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float s0 = v[it][j];
                float a1 = __shfl_xor_sync(0xffffffffu, s0, sh);
                float a2 = __shfl_xor_sync(0xffffffffu, s0, 2 * sh);
                float a3 = __shfl_xor_sync(0xffffffffu, s0, 3 * sh);
                // Since 3 - d == d ^ 3 for 2-bit d, m[3 - d] is always a3! Zero stack frame, zero branches!
                v[it][j] = 0.5f * ((s0 + a1) + (a2 - a3));
            }
        }

        float nv[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float s0 = v[it][j];
            float p_lane = __shfl_xor_sync(0xffffffffu, s0, 16);
            float s1 = v[it][j ^ 1];
            float p_both = __shfl_xor_sync(0xffffffffu, s1, 16);
            nv[j] = 0.5f * ((s0 + p_lane) + (s1 - p_both));
        }

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int d3 = j >> 1;
            int j0 = j & 1;
            v[it][j] = __half2float(__float2half_rn(h4_bfly(d3, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6])));
        }
    }

    float local_max = 0.0f;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        if (it * NUM_WARPS + wid >= n_groups) continue;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            local_max = fmaxf(local_max, fabsf(v[it][j]));
        }
    }

    local_max = warp_reduce_max(local_max);
    if (lane == 0) warp_smem[wid] = local_max;
    __syncthreads();
    if (wid == 0) {
        float rmax = (lane < NUM_WARPS) ? warp_smem[lane] : 0.0f;
        rmax = warp_reduce_max(rmax);
        if (lane == 0) {
            float abs_max = fminf(rmax, 65504.0f);
            float sc = fmaxf(abs_max * (1.0f / 127.0f), 1e-30f);
            w_scales[row] = sc;
            block_sc_h = __half2float(__float2half_rn(sc));
        }
    }
    __syncthreads();
    float sc_h = block_sc_h;

    int8_t* q_row = q_out + row * K;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx >= n_groups) continue;
        int64_t base = (int64_t)g_idx * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int64_t col = base + e_of[j];
            int64_t idx = row * K + col;
            float val_h = __half2float(__float2half_rn(v[it][j]));
            float scaled = __half2float(__float2half_rn(val_h / sc_h));
            int qv;
            if (sr_seed != 0) {
                uint64_t key = (uint64_t)idx + sr_seed;
                uint32_t folded = (uint32_t)key ^ (uint32_t)(key >> 32);
                __half noise = __float2half_rn((float)(ck_pcg_hash(folded) >> 8) * 0x1.0p-24f);
                qv = (int)floorf(__half2float(__hadd(__float2half_rn(scaled), noise)));
            } else {
                qv = (int)nearbyintf(scaled);
            }
            q_row[col] = (int8_t)max(-128, min(127, qv));
        }
    }
}

__global__ void __launch_bounds__(256) rotate_quant_f32_to_i8_fallback_kernel(
    const float* __restrict__ w_f32,
    int8_t* __restrict__ q_out,
    float* __restrict__ w_scales,
    int64_t K,
    int group_size,
    uint64_t sr_seed
) {
    __shared__ float smem_rot[256];
    __shared__ float smem_red[8];

    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int num_blocks = (int)((K + 255) / 256);
    float local_max = 0.0f;

    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = (col < K) ? __half2float(__float2half_rn(w_f32[row * K + col])) : 0.0f;
        if (group_size == 64) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 16; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = 0.5f * (((smem_rot[base] + smem_rot[base + stride]) + smem_rot[base + 2 * stride]) + smem_rot[base + 3 * stride]
                          - 2.0f * smem_rot[base + (3 - q) * stride]);
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid];
        }
        if (col < K) local_max = fmaxf(local_max, fabsf(v));
        __syncthreads();
    }

    float abs_max = fminf(block_reduce_max_256(local_max, smem_red), 65504.0f);
    float sc = fmaxf(abs_max * (1.0f / 127.0f), 1e-30f);
    if (tid == 0) w_scales[row] = sc;
    float sc_h = __half2float(__float2half_rn(sc));

    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = (col < K) ? __half2float(__float2half_rn(w_f32[row * K + col])) : 0.0f;
        if (group_size == 64) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride <= 16; stride *= 4) {
                int q = (tid / stride) & 3;
                int base = tid - q * stride;
                float nxt = 0.5f * (((smem_rot[base] + smem_rot[base + stride]) + smem_rot[base + 2 * stride]) + smem_rot[base + 3 * stride]
                          - 2.0f * smem_rot[base + (3 - q) * stride]);
                __syncthreads();
                smem_rot[tid] = nxt;
                __syncthreads();
            }
            v = smem_rot[tid];
        }
        if (col < K) {
            int64_t idx = row * K + col;
            float val_h = __half2float(__float2half_rn(v));
            float scaled = __half2float(__float2half_rn(val_h / sc_h));
            int qv;
            if (sr_seed != 0) {
                uint64_t key = (uint64_t)idx + sr_seed;
                uint32_t folded = (uint32_t)key ^ (uint32_t)(key >> 32);
                __half noise = __float2half_rn((float)(ck_pcg_hash(folded) >> 8) * 0x1.0p-24f);
                qv = (int)floorf(__half2float(__hadd(__float2half_rn(scaled), noise)));
            } else {
                qv = (int)nearbyintf(scaled);
            }
            q_out[idx] = (int8_t)max(-128, min(127, qv));
        }
        __syncthreads();
    }
}

// ============================================================================
// 7. Video VAE & Audio VAE Kernels (Conv3d, Conv1d, ConvTranspose1d, SnakeBeta)
// ============================================================================

// 1D Convolution: x [B, Cin, Lin], weight [Cout, Cin/groups, K], bias [Cout] -> out [B, Cout, Lout]
// pad_mode: 0 = zero pad, 1 = replicate pad
__global__ void conv1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int Cin, int Lin, int Cout, int Lout,
    int K, int stride, int pad_left, int dilation, int groups, int pad_mode
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * Cout * Lout;
    if (idx >= total) return;

    int l_out = (int)(idx % Lout);
    int64_t tmp = idx / Lout;
    int c_out = (int)(tmp % Cout);
    int b = (int)(tmp / Cout);

    int cin_per_g = Cin / groups;
    int cout_per_g = Cout / groups;
    int g = c_out / cout_per_g;
    int cin_start = g * cin_per_g;

    float sum = bias ? bias[c_out] : 0.0f;
    const float* w_ptr = weight + (int64_t)c_out * cin_per_g * K;
    const float* x_b = x + (int64_t)b * Cin * Lin;

    for (int ci = 0; ci < cin_per_g; ++ci) {
        const float* x_c = x_b + (int64_t)(cin_start + ci) * Lin;
        const float* w_c = w_ptr + (int64_t)ci * K;
        for (int k = 0; k < K; ++k) {
            int l_in = l_out * stride - pad_left + k * dilation;
            float xv = 0.0f;
            if (l_in >= 0 && l_in < Lin) {
                xv = x_c[l_in];
            } else if (pad_mode == 1) {
                int clamped = max(0, min(Lin - 1, l_in));
                xv = x_c[clamped];
            }
            sum = fmaf(xv, w_c[k], sum);
        }
    }
    out[idx] = sum;
}

// 1D Transposed Convolution: x [B, Cin, Lin], weight [Cin, Cout/groups, K] -> out [B, Cout, Lout]
// Optional crop_left on output so BigVGAN UpSample1d needs zero extra buffer!
__global__ void conv_transpose1d_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ weight,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int B, int Cin, int Lin, int Cout, int Lout,
    int K, int stride, int pad, int groups, float scale_mul
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * Cout * Lout;
    if (idx >= total) return;

    int l_out = (int)(idx % Lout);
    int64_t tmp = idx / Lout;
    int c_out = (int)(tmp % Cout);
    int b = (int)(tmp / Cout);

    int cin_per_g = Cin / groups;
    int cout_per_g = Cout / groups;
    int g = c_out / cout_per_g;
    int c_out_local = c_out % cout_per_g;
    int cin_start = g * cin_per_g;

    float sum = bias ? bias[c_out] : 0.0f;
    const float* x_b = x + (int64_t)b * Cin * Lin;

    // l_out + pad = l_in * stride + k  =>  l_in = (l_out + pad - k) / stride
    int t_shifted = l_out + pad;
    for (int k = 0; k < K; ++k) {
        int diff = t_shifted - k;
        if (diff >= 0 && (diff % stride) == 0) {
            int l_in = diff / stride;
            if (l_in < Lin) {
                for (int ci = 0; ci < cin_per_g; ++ci) {
                    int cin_idx = cin_start + ci;
                    float wv = weight[((int64_t)cin_idx * cout_per_g + c_out_local) * K + k];
                    sum = fmaf(x_b[(int64_t)cin_idx * Lin + l_in], wv, sum);
                }
            }
        }
    }
    out[idx] = sum * scale_mul;
}

// SnakeBeta activation: out = x + (1 / (exp(beta) + 1e-9)) * sin^2(exp(alpha) * x)
// If is_log == 0 (Snake1d), alpha == beta directly without exp!
__global__ void snake_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ alpha,
    const float* __restrict__ beta,
    float* __restrict__ out,
    int B, int C, int L, int is_log
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * C * L;
    if (idx >= total) return;
    int c = (int)((idx / L) % C);
    float a = is_log ? expf(alpha[c]) : alpha[c];
    float b_val = is_log ? expf(beta[c]) : beta[c];
    float xv = x[idx];
    float s = sinf(a * xv);
    out[idx] = xv + (s * s) / (b_val + 1e-9f);
}

// Fused BigVGAN UpSample1d (ratio=2, K=12): replicate pad (5, 5) + depthwise conv_transpose1d(stride=2) * 2.0 + crop [15:-15] -> [B, C, 2*Lin]
__global__ void upsample1d_kaiser2x12_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ filter12,
    float* __restrict__ out,
    int B, int C, int Lin
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int Lout = 2 * Lin;
    int64_t total = (int64_t)B * C * Lout;
    if (idx >= total) return;

    int y_i = (int)(idx % Lout);
    int64_t bc = idx / Lout;
    const float* x_bc = x + bc * Lin;

    int full_t = y_i + 15;
    int k_start = full_t & 1;
    float sum = 0.0f;
    #pragma unroll
    for (int k = k_start; k < 12; k += 2) {
        int m = (full_t - k) >> 1; // in [2, Lin + 7]
        int orig = max(0, min(Lin - 1, m - 5));
        sum = fmaf(x_bc[orig], filter12[k], sum);
    }
    out[idx] = sum * 2.0f;
}

__global__ void clamp_scale_f32_kernel(float* __restrict__ x, float scale, float lo, float hi, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx] * scale;
        x[idx] = fminf(hi, fmaxf(lo, v));
    }
}

// 3D Convolution (used for post_quant_conv 1x1x1 and EncoderFCN3D)
template <typename T>
__global__ void conv3d_kernel(
    const T* __restrict__ x,
    const T* __restrict__ weight,
    const T* __restrict__ bias,
    T* __restrict__ out,
    int B, int Cin, int Tin, int Hin, int Win,
    int Cout, int Tout, int Hout, int Wout,
    int Kt, int Kh, int Kw,
    int st, int sh, int sw,
    int front_pad_t, int pad_h_top, int pad_w_left, int reflect_spatial
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)B * Cout * Tout * Hout * Wout;
    if (idx >= total) return;

    int wo = (int)(idx % Wout);
    int64_t t1 = idx / Wout;
    int ho = (int)(t1 % Hout);
    int64_t t2 = t1 / Hout;
    int to = (int)(t2 % Tout);
    int64_t t3 = t2 / Tout;
    int co = (int)(t3 % Cout);
    int b = (int)(t3 / Cout);

    float sum = bias ? to_f32<T>(bias[co]) : 0.0f;
    const T* w_co = weight + (int64_t)co * Cin * Kt * Kh * Kw;
    const T* x_b = x + (int64_t)b * Cin * Tin * Hin * Win;

    for (int ci = 0; ci < Cin; ++ci) {
        const T* x_c = x_b + (int64_t)ci * Tin * Hin * Win;
        const T* w_c = w_co + (int64_t)ci * Kt * Kh * Kw;
        for (int kt = 0; kt < Kt; ++kt) {
            int ti = to * st - front_pad_t + kt;
            if (ti < 0 || ti >= Tin) continue; // causal front zero pad
            for (int kh = 0; kh < Kh; ++kh) {
                int hi = ho * sh - pad_h_top + kh;
                if (reflect_spatial) {
                    if (hi < 0) hi = -hi;
                    if (hi >= Hin) hi = 2 * Hin - 2 - hi;
                } else if (hi < 0 || hi >= Hin) continue;
                for (int kw = 0; kw < Kw; ++kw) {
                    int wi = wo * sw - pad_w_left + kw;
                    if (reflect_spatial) {
                        if (wi < 0) wi = -wi;
                        if (wi >= Win) wi = 2 * Win - 2 - wi;
                    } else if (wi < 0 || wi >= Win) continue;
                    float xv = to_f32<T>(x_c[((int64_t)ti * Hin + hi) * Win + wi]);
                    float wv = to_f32<T>(w_c[(kt * Kh + kh) * Kw + kw]);
                    sum = fmaf(xv, wv, sum);
                }
            }
        }
    }
    out[idx] = from_f32<T>(sum);
}

// GPU 2D transpose + cast to FP32 or BF16: src [rows, cols] -> dst [cols, rows]
template <typename Src, typename Dst>
__global__ void transpose_cast_kernel(const Src* __restrict__ src, Dst* __restrict__ dst, int64_t rows, int64_t cols) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * cols;
    if (idx < total) {
        int64_t r = idx / cols;
        int64_t c = idx % cols;
        dst[c * rows + r] = from_f32<Dst>(to_f32<Src>(src[idx]));
    }
}

template <typename T>
static void dispatch_hadamard_quant(
    const T* x, const T* rms_w, int8_t* q_out, float* row_scales,
    int64_t M, int64_t K, int group_size, int act_mode, float rms_eps, cudaStream_t stream
) {
    if (M <= 0) return;
    if (group_size == 256 && (K % 256) == 0) {
        if (K <= 6144) {
            hadamard_quant_convrot256_warp_kernel<T, T, 256, 3><<<M, 256, 0, stream>>>(
                x, rms_w, q_out, row_scales, K, act_mode, rms_eps);
            return;
        } else if (K <= 8192) {
            hadamard_quant_convrot256_warp_kernel<T, T, 256, 4><<<M, 256, 0, stream>>>(
                x, rms_w, q_out, row_scales, K, act_mode, rms_eps);
            return;
        } else if (K <= 14336) {
            hadamard_quant_convrot256_warp_kernel<T, T, 256, 7><<<M, 256, 0, stream>>>(
                x, rms_w, q_out, row_scales, K, act_mode, rms_eps);
            return;
        } else if (K <= 28672) {
            hadamard_quant_convrot256_warp_kernel<T, T, 512, 7><<<M, 512, 0, stream>>>(
                x, rms_w, q_out, row_scales, K, act_mode, rms_eps);
            return;
        }
    }
    hadamard_quant_int8_rowwise_fallback_kernel<T, T><<<M, 256, 0, stream>>>(
        x, rms_w, q_out, row_scales, K, group_size, act_mode, rms_eps);
}

} // namespace

extern "C" {

void dk_cast_f32_to_bf16(const float* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    cast_kernel<float, __nv_bfloat16><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, (__nv_bfloat16*)dst, n);
}

void dk_cast_bf16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    cast_kernel<__nv_bfloat16, float><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, dst, n);
}

void dk_cast_f32_to_f16(const float* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    cast_kernel<float, __half><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(src, (__half*)dst, n);
}

void dk_cast_f16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    cast_kernel<__half, float><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __half*)src, dst, n);
}

void dk_cast_f16_to_bf16(const void* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) return;
    cast_kernel<__half, __nv_bfloat16><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __half*)src, (__nv_bfloat16*)dst, n);
}

void dk_silu_f32(const float* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    silu_kernel<float><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, y, n);
}

void dk_silu_bf16(const void* x, void* y, int64_t n, void* stream) {
    if (n <= 0) return;
    silu_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, n);
}

void dk_gelu_tanh_bf16(const void* x, void* y, int64_t n, void* stream) {
    if (n <= 0) return;
    gelu_tanh_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)y, n);
}

void dk_gelu_tanh_f16(const void* x, void* y, int64_t n, void* stream) {
    if (n <= 0) return;
    gelu_tanh_kernel<__half><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __half*)x, (__half*)y, n);
}

void dk_scale_shift_segmented_bf16(
    const void* x, const float* shift_table, const float* scale_table, const int32_t* seg_ids,
    void* out, int64_t rows, int64_t dim, void* stream
) {
    int64_t total = rows * dim;
    if (total <= 0) return;
    scale_shift_segmented_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, shift_table, scale_table, seg_ids, (__nv_bfloat16*)out, rows, dim
    );
}

void dk_apply_head_sigmoid_gate_bf16(
    void* out, const void* gate_logits, int64_t rows, int heads, int head_dim, void* stream
) {
    int64_t total = rows * (int64_t)heads * head_dim;
    if (total <= 0) return;
    apply_head_sigmoid_gate_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)out, (const __nv_bfloat16*)gate_logits, rows, heads, head_dim
    );
}

void dk_rope_per_head_bf16(
    void* x, const float* cos_table, const float* sin_table,
    int64_t rows, int heads, int head_dim, int split_pe, void* stream
) {
    int64_t total_pairs = rows * (int64_t)heads * (head_dim / 2);
    if (total_pairs <= 0) return;
    rope_per_head_inplace_kernel<__nv_bfloat16><<<(total_pairs + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x, cos_table, sin_table, rows, heads, head_dim, split_pe
    );
}

void dk_swiglu_bf16(const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    int64_t total = rows * half_dim;
    if (total <= 0) return;
    swiglu_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)out, rows, half_dim);
}

void dk_swiglu_f16(const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    int64_t total = rows * half_dim;
    if (total <= 0) return;
    swiglu_kernel<__half><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __half*)x, (__half*)out, rows, half_dim);
}

void dk_add_inplace_bf16(void* dst, const void* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_inplace_kernel<__nv_bfloat16><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((__nv_bfloat16*)dst, (const __nv_bfloat16*)src, n);
}

void dk_add_inplace_f16(void* dst, const void* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_inplace_kernel<__half><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>((__half*)dst, (const __half*)src, n);
}

void dk_add_inplace_f32(float* dst, const float* src, int64_t n, void* stream) {
    if (n <= 0) return;
    add_inplace_kernel<float><<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(dst, src, n);
}

void dk_gated_residual_segmented_bf16(
    void* x, const void* branch, const float* gate_table, const int32_t* seg_ids,
    int64_t rows, int64_t dim, void* stream
) {
    int64_t total = rows * dim;
    if (total <= 0) return;
    gated_residual_segmented_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)branch, gate_table, seg_ids, rows, dim
    );
}

void dk_scaled_residual_f16(void* x, const void* branch, const float* scale, int64_t rows, int64_t dim, void* stream) {
    int64_t total = rows * dim;
    if (total <= 0) return;
    scaled_residual_kernel<__half><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (__half*)x, (const __half*)branch, scale, rows, dim
    );
}

void dk_rms_norm_bf16(const void* x, const void* w_bf16, void* out, int64_t rows, int64_t dim, float eps, int add_one, void* stream) {
    if (rows <= 0) return;
    rms_norm_kernel<__nv_bfloat16, __nv_bfloat16><<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w_bf16, (__nv_bfloat16*)out, dim, eps, add_one
    );
}

void dk_rms_norm_f16(const void* x, const void* w_f16, void* out, int64_t rows, int64_t dim, float eps, int add_one, void* stream) {
    if (rows <= 0) return;
    rms_norm_kernel<__half, __half><<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)w_f16, (__half*)out, dim, eps, add_one
    );
}

void dk_layer_norm_bf16(const void* x, const void* w_bf16, const void* b_bf16, void* out, int64_t rows, int64_t dim, float eps, void* stream) {
    if (rows <= 0) return;
    layer_norm_kernel<__nv_bfloat16, __nv_bfloat16><<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x, (const __nv_bfloat16*)w_bf16, (const __nv_bfloat16*)b_bf16, (__nv_bfloat16*)out, dim, eps
    );
}

void dk_layer_norm_f16(const void* x, const void* w_f16, const void* b_f16, void* out, int64_t rows, int64_t dim, float eps, void* stream) {
    if (rows <= 0) return;
    layer_norm_kernel<__half, __half><<<rows, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)w_f16, (const __half*)b_f16, (__half*)out, dim, eps
    );
}

void dk_layer_norm_f32(const float* x, const float* w, const float* b, float* out, int64_t rows, int64_t dim, float eps, void* stream) {
    if (rows <= 0) return;
    layer_norm_kernel<float, float><<<rows, 256, 0, (cudaStream_t)stream>>>(x, w, b, out, dim, eps);
}

void dk_rms_adaln_segmented_bf16(
    const void* x, const void* norm_w_bf16,
    const float* shift_table, const float* scale_table, const int32_t* seg_ids,
    void* out, int64_t rows, int64_t dim, float eps, int out_is_f32, void* stream
) {
    if (rows <= 0) return;
    if (out_is_f32) {
        rms_adaln_segmented_kernel<__nv_bfloat16, __nv_bfloat16, float><<<rows, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w_bf16, shift_table, scale_table, seg_ids, (float*)out, dim, eps
        );
    } else {
        rms_adaln_segmented_kernel<__nv_bfloat16, __nv_bfloat16, __nv_bfloat16><<<rows, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (const __nv_bfloat16*)norm_w_bf16, shift_table, scale_table, seg_ids, (__nv_bfloat16*)out, dim, eps
        );
    }
}

void dk_qk_rms_rope_split_half_bf16(
    void* q_base, int64_t q_stride_s,
    void* k_base, int64_t k_stride_s,
    const void* q_norm_w, const void* k_norm_w,
    const float* cos_table, const float* sin_table,
    int64_t seq_len, int h_q, int h_k, int head_dim, int rot_dim,
    float eps, int add_one, void* stream
) {
    if (seq_len <= 0) return;
    dim3 grid((unsigned int)seq_len, (unsigned int)(h_q + h_k));
    qk_rms_rope_split_half_inplace_kernel<__nv_bfloat16, __nv_bfloat16><<<grid, 32, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)q_base, q_stride_s, (__nv_bfloat16*)k_base, k_stride_s,
        (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
        cos_table, sin_table, h_q, h_k, head_dim, rot_dim, eps, add_one
    );
}

void dk_qk_rms_rope_split_half_f16(
    void* q_base, int64_t q_stride_s,
    void* k_base, int64_t k_stride_s,
    const void* q_norm_w, const void* k_norm_w,
    const float* cos_table, const float* sin_table,
    int64_t seq_len, int h_q, int h_k, int head_dim, int rot_dim,
    float eps, int add_one, void* stream
) {
    if (seq_len <= 0) return;
    dim3 grid((unsigned int)seq_len, (unsigned int)(h_q + h_k));
    qk_rms_rope_split_half_inplace_kernel<__half, __half><<<grid, 32, 0, (cudaStream_t)stream>>>(
        (__half*)q_base, q_stride_s, (__half*)k_base, k_stride_s,
        (const __half*)q_norm_w, (const __half*)k_norm_w,
        cos_table, sin_table, h_q, h_k, head_dim, rot_dim, eps, add_one
    );
}

int dk_flash_attn_bf16(
    const void* q, int64_t q_stride_b, int64_t q_stride_s,
    const void* k, int64_t k_stride_b, int64_t k_stride_s,
    const void* v, int64_t v_stride_b, int64_t v_stride_s,
    void* out, int B, int Sq, int Skv, int Hq, int Hkv, int head_dim,
    int is_causal, void* stream
) {
    float scale = rsqrtf((float)head_dim);
    dim3 grid((unsigned int)((Sq + 127) / 128), (unsigned int)(B * Hq));
    if (head_dim == 128) {
        flash_attn_wmma_kernel<__nv_bfloat16, 128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)q, q_stride_b, q_stride_s,
            (const __nv_bfloat16*)k, k_stride_b, k_stride_s,
            (const __nv_bfloat16*)v, v_stride_b, v_stride_s,
            (__nv_bfloat16*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    } else if (head_dim == 64) {
        flash_attn_wmma_kernel<__nv_bfloat16, 64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)q, q_stride_b, q_stride_s,
            (const __nv_bfloat16*)k, k_stride_b, k_stride_s,
            (const __nv_bfloat16*)v, v_stride_b, v_stride_s,
            (__nv_bfloat16*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    }
    return -1;
}

int dk_flash_attn_f16(
    const void* q, int64_t q_stride_b, int64_t q_stride_s,
    const void* k, int64_t k_stride_b, int64_t k_stride_s,
    const void* v, int64_t v_stride_b, int64_t v_stride_s,
    void* out, int B, int Sq, int Skv, int Hq, int Hkv, int head_dim,
    int is_causal, void* stream
) {
    float scale = rsqrtf((float)head_dim);
    dim3 grid((unsigned int)((Sq + 127) / 128), (unsigned int)(B * Hq));
    if (head_dim == 64) {
        flash_attn_wmma_kernel<__half, 64><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __half*)q, q_stride_b, q_stride_s,
            (const __half*)k, k_stride_b, k_stride_s,
            (const __half*)v, v_stride_b, v_stride_s,
            (__half*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    } else if (head_dim == 128) {
        flash_attn_wmma_kernel<__half, 128><<<grid, 256, 0, (cudaStream_t)stream>>>(
            (const __half*)q, q_stride_b, q_stride_s,
            (const __half*)k, k_stride_b, k_stride_s,
            (const __half*)v, v_stride_b, v_stride_s,
            (__half*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    }
    return -1;
}

void dk_sdpa_f32(
    const float* q, const float* k, const float* v, float* out,
    int B, int H, int S, int Dh, int is_causal, void* stream
) {
    dim3 grid((unsigned int)S, (unsigned int)(B * H));
    sdpa_f32_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(q, k, v, out, B, H, S, Dh, rsqrtf((float)Dh), is_causal);
}

void dk_hadamard_quant_int8_bf16(
    const void* x_bf16, const void* rms_w_bf16,
    int8_t* q_out, float* row_scales,
    int64_t M, int64_t K, int group_size, int act_mode, float rms_eps, void* stream
) {
    dispatch_hadamard_quant<__nv_bfloat16>(
        (const __nv_bfloat16*)x_bf16, (const __nv_bfloat16*)rms_w_bf16,
        q_out, row_scales, M, K, group_size, act_mode, rms_eps, (cudaStream_t)stream
    );
}

void dk_hadamard_quant_int8_f16(
    const void* x_f16, const void* rms_w_f16,
    int8_t* q_out, float* row_scales,
    int64_t M, int64_t K, int group_size, int act_mode, float rms_eps, void* stream
) {
    dispatch_hadamard_quant<__half>(
        (const __half*)x_f16, (const __half*)rms_w_f16,
        q_out, row_scales, M, K, group_size, act_mode, rms_eps, (cudaStream_t)stream
    );
}

void dk_int8_dequant_epilogue_bf16(
    const int32_t* c_i32, const float* row_scales, const float* w_scales, int w_scale_is_scalar,
    const float* bias_f32, const void* residual, const float* gate_or_scale, const int32_t* seg_ids,
    void* out, int64_t M, int64_t N, int epilogue_mode, void* stream
) {
    int64_t total = M * N;
    if (total <= 0) return;
    int8_dequant_epilogue_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32,
        (const __nv_bfloat16*)residual, gate_or_scale, seg_ids, (__nv_bfloat16*)out, M, N, epilogue_mode
    );
}

void dk_int8_dequant_epilogue_f16(
    const int32_t* c_i32, const float* row_scales, const float* w_scales, int w_scale_is_scalar,
    const float* bias_f32, const void* residual, const float* gate_or_scale, const int32_t* seg_ids,
    void* out, int64_t M, int64_t N, int epilogue_mode, void* stream
) {
    int64_t total = M * N;
    if (total <= 0) return;
    int8_dequant_epilogue_kernel<__half><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        c_i32, row_scales, w_scales, w_scale_is_scalar, bias_f32,
        (const __half*)residual, gate_or_scale, seg_ids, (__half*)out, M, N, epilogue_mode
    );
}

void dk_int8_embedding_gather_bf16(
    const int8_t* weight, const float* w_scales, int w_scale_is_scalar,
    const int64_t* token_ids, void* out_bf16, int64_t num_tokens, int64_t dim, void* stream
) {
    int64_t total = num_tokens * dim;
    if (total <= 0) return;
    int8_embedding_gather_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        weight, w_scales, w_scale_is_scalar, token_ids, (__nv_bfloat16*)out_bf16, num_tokens, dim
    );
}

void dk_dequant_convrot_i8_to_f32(
    const int8_t* q_weight, const float* w_scales, int w_scale_is_scalar,
    float* out_f32, int64_t N, int64_t K, int group_size, void* stream
) {
    if (N <= 0) return;
    if (group_size == 256 && (K % 256) == 0) {
        dim3 grid((unsigned int)N, (unsigned int)(K / 256));
        dequant_convrot256_i8_to_f32_warp_kernel<<<grid, 32, 0, (cudaStream_t)stream>>>(
            q_weight, w_scales, w_scale_is_scalar, out_f32, K
        );
        return;
    }
    dequant_convrot_i8_to_f32_kernel<<<N, 256, 0, (cudaStream_t)stream>>>(
        q_weight, w_scales, w_scale_is_scalar, out_f32, K, group_size
    );
}

void dk_rotate_quant_f32_to_i8(
    const float* w_f32, int8_t* q_out, float* w_scales,
    int64_t N, int64_t K, int group_size, uint64_t sr_seed, void* stream
) {
    if (N <= 0) return;
    cudaStream_t s = (cudaStream_t)stream;
    if (group_size == 256 && (K % 256) == 0) {
        if (K <= 6144) {
            rotate_quant_convrot256_f32_to_i8_warp_kernel<256, 3><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 8192) {
            rotate_quant_convrot256_f32_to_i8_warp_kernel<256, 4><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 14336) {
            rotate_quant_convrot256_f32_to_i8_warp_kernel<256, 7><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 28672) {
            rotate_quant_convrot256_f32_to_i8_warp_kernel<512, 7><<<N, 512, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        }
    }
    rotate_quant_f32_to_i8_fallback_kernel<<<N, 256, 0, s>>>(
        w_f32, q_out, w_scales, K, group_size, sr_seed
    );
}

void dk_conv1d_f32(
    const float* x, const float* weight, const float* bias, float* out,
    int B, int Cin, int Lin, int Cout, int Lout,
    int K, int stride, int pad_left, int dilation, int groups, int pad_mode, void* stream
) {
    int64_t total = (int64_t)B * Cout * Lout;
    if (total <= 0) return;
    conv1d_f32_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        x, weight, bias, out, B, Cin, Lin, Cout, Lout, K, stride, pad_left, dilation, groups, pad_mode
    );
}

void dk_conv_transpose1d_f32(
    const float* x, const float* weight, const float* bias, float* out,
    int B, int Cin, int Lin, int Cout, int Lout,
    int K, int stride, int pad, int groups, float scale_mul, void* stream
) {
    int64_t total = (int64_t)B * Cout * Lout;
    if (total <= 0) return;
    conv_transpose1d_f32_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        x, weight, bias, out, B, Cin, Lin, Cout, Lout, K, stride, pad, groups, scale_mul
    );
}

void dk_snake_f32(
    const float* x, const float* alpha, const float* beta, float* out,
    int B, int C, int L, int is_log, void* stream
) {
    int64_t total = (int64_t)B * C * L;
    if (total <= 0) return;
    snake_f32_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        x, alpha, beta, out, B, C, L, is_log
    );
}

void dk_upsample1d_kaiser2x12_f32(
    const float* x, const float* filter12, float* out,
    int B, int C, int Lin, void* stream
) {
    int64_t total = (int64_t)B * C * (2 * Lin);
    if (total <= 0) return;
    upsample1d_kaiser2x12_f32_kernel<<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        x, filter12, out, B, C, Lin
    );
}

void dk_clamp_scale_f32(float* x, float scale, float lo, float hi, int64_t n, void* stream) {
    if (n <= 0) return;
    clamp_scale_f32_kernel<<<(n + 255) / 256, 256, 0, (cudaStream_t)stream>>>(x, scale, lo, hi, n);
}

void dk_conv3d_f16(
    const void* x, const void* weight, const void* bias, void* out,
    int B, int Cin, int Tin, int Hin, int Win,
    int Cout, int Tout, int Hout, int Wout,
    int Kt, int Kh, int Kw, int st, int sh, int sw,
    int front_pad_t, int pad_h_top, int pad_w_left, int reflect_spatial, void* stream
) {
    int64_t total = (int64_t)B * Cout * Tout * Hout * Wout;
    if (total <= 0) return;
    conv3d_kernel<__half><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (const __half*)x, (const __half*)weight, (const __half*)bias, (__half*)out,
        B, Cin, Tin, Hin, Win, Cout, Tout, Hout, Wout,
        Kt, Kh, Kw, st, sh, sw, front_pad_t, pad_h_top, pad_w_left, reflect_spatial
    );
}

void dk_transpose_to_f32(const void* src, float* dst, int64_t rows, int64_t cols, int dtype_code, void* stream) {
    int64_t total = rows * cols;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (dtype_code == 0) {
        transpose_cast_kernel<float, float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)src, dst, rows, cols);
    } else if (dtype_code == 1) {
        transpose_cast_kernel<__half, float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __half*)src, dst, rows, cols);
    } else {
        transpose_cast_kernel<__nv_bfloat16, float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, dst, rows, cols);
    }
}

void dk_transpose_to_bf16(const void* src, void* dst, int64_t rows, int64_t cols, int dtype_code, void* stream) {
    int64_t total = rows * cols;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (dtype_code == 0) {
        transpose_cast_kernel<float, __nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)src, (__nv_bfloat16*)dst, rows, cols);
    } else if (dtype_code == 1) {
        transpose_cast_kernel<__half, __nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __half*)src, (__nv_bfloat16*)dst, rows, cols);
    } else {
        transpose_cast_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, (__nv_bfloat16*)dst, rows, cols);
    }
}

} // extern "C"
