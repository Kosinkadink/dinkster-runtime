#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <float.h>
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

// Butterfly reduction: every lane ends with the sum, which callers such as the decode kernels
// read in all lanes.
__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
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

// The largest of a warp's values, in every lane.
__device__ __forceinline__ float warp_reduce_max_all(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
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
    float res = smem_8[0];
    __syncthreads();
    return res;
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
    float res = smem_8[0];
    __syncthreads();
    return res;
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

__global__ void swiglu_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t total_v8,
    int half_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int64_t r = vid / half_v8;
    int cv = (int)(vid - r * half_v8);
    const uint4* x_row = reinterpret_cast<const uint4*>(x) + r * (2 * half_v8);
    uint4 ug = x_row[cv];
    uint4 uu = x_row[half_v8 + cv];
    const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&ug);
    const __nv_bfloat16* pu = reinterpret_cast<const __nv_bfloat16*>(&uu);
    uint4 uo;
    __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        po[k] = __float2bfloat16(silu_f(__bfloat162float(pg[k])) * __bfloat162float(pu[k]));
    }
    reinterpret_cast<uint4*>(out)[vid] = uo;
}

__global__ void add_inplace_vec8_bf16_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, int64_t n_v8) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= n_v8) return;
    uint4 ud = dst[vid];
    uint4 us = src[vid];
    __nv_bfloat16* pd = reinterpret_cast<__nv_bfloat16*>(&ud);
    const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(&us);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        pd[k] = __float2bfloat16(__bfloat162float(pd[k]) + __bfloat162float(ps[k]));
    }
    dst[vid] = ud;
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

// The input of a matrix product over FP32 activations, a block of 256 threads per row: the
// row's prologue (`act_mode` 0 none, 1 tanh GELU, 2 SwiGLU of `[gate | up]`, 3 RMSNorm), then an
// optional scale per column. Written as FP32 to `out_f32` and as two BF16 values whose sum is
// the FP32 value to 16 significant bits to `hi` and `lo`; `out_f32`, the pair or `lo` alone may
// be null, and `hi` alone is the value rounded to BF16. Two BF16 products summed in FP32 then
// stand for the FP32 product on the tensor cores.
template <typename W>
__global__ void act_f32_split_kernel(
    const float* __restrict__ x,
    const W* __restrict__ rms_w,
    const W* __restrict__ col_scale,
    float* __restrict__ out_f32,
    __nv_bfloat16* __restrict__ hi,
    __nv_bfloat16* __restrict__ lo,
    int64_t k,
    int act_mode,
    float eps
) {
    __shared__ float smem[8];
    int64_t row = blockIdx.x;
    const float* x_row = x + row * (act_mode == 2 ? 2 * k : k);
    float inv_rms = 1.0f;
    if (act_mode == 3) {
        float sum_sq = 0.0f;
        for (int64_t d = threadIdx.x; d < k; d += 256) {
            float v = x_row[d];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum_256(sum_sq, smem);
        inv_rms = rsqrtf(sum_sq / (float)k + eps);
    }
    for (int64_t d = threadIdx.x; d < k; d += 256) {
        float v = x_row[d];
        if (act_mode == 3) {
            v = v * inv_rms;
            if (rms_w) v *= to_f32<W>(rms_w[d]);
        } else if (act_mode == 2) {
            v = silu_f(v) * x_row[k + d];
        } else if (act_mode == 1) {
            v = gelu_tanh_f(v);
        }
        if (col_scale) v *= to_f32<W>(col_scale[d]);
        int64_t at = row * k + d;
        if (out_f32) out_f32[at] = v;
        if (hi) {
            __nv_bfloat16 h = __float2bfloat16_rn(v);
            hi[at] = h;
            if (lo) lo[at] = __float2bfloat16_rn(v - __bfloat162float(h));
        }
    }
}

// `act_f32_split_kernel`'s values as FP16 for a product on the tensor cores: a row's values
// times the power of two that puts the largest of them in `[2^14, 2^15)`, and in `row_scale`
// that power's inverse, which the row's products are to be multiplied by. No finite row
// overflows FP16, and a value keeps its 11 bits down to a 2^28th of its row's largest.
template <typename W>
__global__ void act_f32_to_scaled_f16_kernel(
    const float* __restrict__ x,
    const W* __restrict__ rms_w,
    const W* __restrict__ col_scale,
    __half* __restrict__ out,
    float* __restrict__ row_scale,
    int64_t k,
    int act_mode,
    float eps
) {
    __shared__ float smem[8];
    int64_t row = blockIdx.x;
    const float* x_row = x + row * (act_mode == 2 ? 2 * k : k);
    float inv_rms = 1.0f;
    if (act_mode == 3) {
        float sum_sq = 0.0f;
        for (int64_t d = threadIdx.x; d < k; d += 256) {
            float v = x_row[d];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = block_reduce_sum_256(sum_sq, smem);
        inv_rms = rsqrtf(sum_sq / (float)k + eps);
    }
    auto value = [&](int64_t d) -> float {
        float v = x_row[d];
        if (act_mode == 3) {
            v = v * inv_rms;
            if (rms_w) v *= to_f32<W>(rms_w[d]);
        } else if (act_mode == 2) {
            v = silu_f(v) * x_row[k + d];
        } else if (act_mode == 1) {
            v = gelu_tanh_f(v);
        }
        if (col_scale) v *= to_f32<W>(col_scale[d]);
        return v;
    };
    float largest = 0.0f;
    for (int64_t d = threadIdx.x; d < k; d += 256) {
        largest = fmaxf(largest, fabsf(value(d)));
    }
    largest = block_reduce_max_256(largest, smem);
    // `largest` is in `[2^e, 2^(e + 1))`. A row of zeros or of values under 2^-112 is scaled
    // by no more than 2^126, which a float holds.
    const int e = (int)((__float_as_uint(largest) >> 23) & 0xFFu) - 127;
    const int up = largest > 0.0f ? min(14 - e, 126) : 0;
    const float scale = __uint_as_float((unsigned int)(127 + up) << 23);
    for (int64_t d = threadIdx.x; d < k; d += 256) {
        out[row * k + d] = __float2half_rn(value(d) * scale);
    }
    if (threadIdx.x == 0) row_scale[row] = __uint_as_float((unsigned int)(127 - up) << 23);
}

// `dst[r, j] = row_scale[r] * src[r, j] + beta * dst[r, j] (+ bias[j])` over rows of `n`
// values; a row of `dst` starts `dst_stride` values after the one before. Grid: 256 values
// of a row to a block, a row to each `y`.
__global__ void scale_rows_add_f32_kernel(
    const float* __restrict__ src,
    const float* __restrict__ row_scale,
    const float* __restrict__ bias,
    float* __restrict__ dst,
    int64_t dst_stride,
    int64_t n,
    float beta
) {
    const int64_t r = blockIdx.y;
    const int64_t j = (int64_t)blockIdx.x * 256 + threadIdx.x;
    if (j >= n) return;
    float v = row_scale[r] * src[r * n + j];
    if (bias) v += bias[j];
    float* d = dst + r * dst_stride + j;
    *d = beta != 0.0f ? fmaf(beta, *d, v) : v;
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
// Group adjacent heads to reuse the position tables and keep strided QKV loads local.
template <typename T, typename W, int Warps = 1>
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
    int64_t s = Warps == 1 ? blockIdx.x : blockIdx.y;
    int head_idx = Warps == 1 ? blockIdx.y : blockIdx.x * Warps + threadIdx.y;
    if (head_idx >= h_q + h_k) return;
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

    __shared__ float heads[Warps][256];
    float* sh_head = heads[threadIdx.y];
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
__global__ void __launch_bounds__(128, 2) flash_attn_wmma_kernel(
    const T* __restrict__ q_ptr, int64_t q_stride_b, int64_t q_stride_s,
    const T* __restrict__ k_ptr, int64_t k_stride_b, int64_t k_stride_s,
    const T* __restrict__ v_ptr, int64_t v_stride_b, int64_t v_stride_s,
    T* __restrict__ out_ptr,
    int B, int Sq, int Skv, int Hq, int Hkv,
    float scale, int is_causal
) {
    constexpr int BR = 64;                   // 4 warps x 16 Q-rows -> 2 CTAs/SM!
    constexpr int BC = 32;
    constexpr int K_TILES = HEAD_DIM / 16;   // 8 for Dh=128, 4 for Dh=64
    constexpr int D_TILES = HEAD_DIM / 8;    // 16 for Dh=128, 8 for Dh=64
    constexpr int N_TILES = BC / 8;          // 4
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

    const int causal_shift = (Skv > Sq) ? (Skv - Sq) : 0;
    int max_kv = is_causal ? min(Skv, block_q0 + BR + causal_shift) : Skv;
    if (max_kv <= 0) return;

    // Async prefetch K[0] into k_smem
    #pragma unroll
    for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 128) {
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
        for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 128) {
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

            bool v00 = (col0 < Skv) && (!is_causal || col0 <= q_row0 + causal_shift);
            bool v01 = (col1 < Skv) && (!is_causal || col1 <= q_row0 + causal_shift);
            bool v10 = (col0 < Skv) && (!is_causal || col0 <= q_row1 + causal_shift);
            bool v11 = (col1 < Skv) && (!is_causal || col1 <= q_row1 + causal_shift);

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
            for (int v_idx = tid; v_idx < BC * VECS_PER_HEAD; v_idx += 128) {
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
// 5. Warp-Shuffle Register Hadamard ConvRot (Zero LMEM Spills) & Epilogue
// ============================================================================
__device__ __forceinline__ float h4_bfly(int d, float m0, float m1, float m2, float m3) {
    int neg = 3 - d;
    float y0 = (neg == 0) ? -m0 : m0;
    float y1 = (neg == 1) ? -m1 : m1;
    float y2 = (neg == 2) ? -m2 : m2;
    float y3 = (neg == 3) ? -m3 : m3;
    return 0.5f * (((y0 + y1) + y2) + y3);
}

// Fast warp-shuffle kernel for group_size == 256 (covers 100% of Qwen3-VL, MiniMax H3 DiT, and Video VAE).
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
// 4 = out[m, n] = residual[m, n] + gate_out[n] * val
// 5 = out[m, n] = residual[m, n] + val, with val unrounded so the sum rounds once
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
        if (epilogue_mode == 5) {
            out[idx] = from_f32<OutT>(to_f32<OutT>(residual[idx]) + val);
            return;
        }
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
        } else if (epilogue_mode == 4) {
            const OutT* gate_out = reinterpret_cast<const OutT*>(gate_or_scale);
            val = to_f32<OutT>(residual[idx]) + to_f32<OutT>(gate_out[n]) * val;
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

// Dequantize rotated INT8 weight [N, K] back to unrotated OutT [N, K]: W = (Q * w_scale) @ H^T (Note H is symmetric: H == H^T)
template <typename OutT>
__global__ void __launch_bounds__(256) dequant_convrot_i8_kernel(
    const int8_t* __restrict__ q_weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    OutT* __restrict__ out_w,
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
            out_w[row * K + col] = from_f32<OutT>(v);
        }
        __syncthreads();
    }
}

// Keep the four terms in column order: reassociation can change the row scale.
__device__ __forceinline__ void rotate_weight_group(float (&v)[8], int lane) {
    #pragma unroll
    for (int stage = 0; stage < 2; ++stage) {
        int sh = (stage == 0) ? 1 : 4;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = (lane / sh) & 3;
            const int first = lane - d * sh;
            v[j] = h4_bfly(d, __shfl_sync(0xffffffffu, v[j], first),
                __shfl_sync(0xffffffffu, v[j], first + sh),
                __shfl_sync(0xffffffffu, v[j], first + 2 * sh),
                __shfl_sync(0xffffffffu, v[j], first + 3 * sh));
        }
    }

    float nv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int lo = j & ~1;
        nv[j] = h4_bfly((lane >> 4) + 2 * (j & 1),
            __shfl_sync(0xffffffffu, v[lo], lane & 15), __shfl_sync(0xffffffffu, v[lo], lane | 16),
            __shfl_sync(0xffffffffu, v[lo+1], lane & 15), __shfl_sync(0xffffffffu, v[lo+1], lane | 16));
    }

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int d3 = j >> 1;
        int j0 = j & 1;
        v[j] = h4_bfly(d3, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6]);
    }
}

template <typename OutT>
__global__ void __launch_bounds__(32) dequant_convrot256_i8_warp_kernel(
    const int8_t* __restrict__ q_weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    OutT* __restrict__ out_w,
    int64_t K
) {
    int64_t row = blockIdx.x;
    int lane = threadIdx.x;
    float ws = w_scale_is_scalar ? w_scales[0] : w_scales[row];
    int64_t base = row * K + (int64_t)blockIdx.y * 256 + lane;
    float v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = (float)q_weight[base + j * 32] * ws;
    rotate_weight_group(v, lane);
    #pragma unroll
    for (int j = 0; j < 8; ++j) out_w[base + j * 32] = from_f32<OutT>(v[j]);
}

__device__ __forceinline__ uint32_t ck_pcg_hash(uint32_t x) {
    uint32_t state = x * 747796405u + 2891336453u;
    uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Comfy Kitchen keeps the row maximum in FP32 but rounds the divide and
// stochastic addition in the merge dtype, including for BF16 weights.
template <typename T>
__device__ __forceinline__ int8_t quantize_weight(float value, float scale, uint64_t seed, int64_t idx) {
    float scaled = to_f32(from_f32<T>(to_f32(from_f32<T>(value)) / scale));
    if (seed != 0) {
        uint64_t key = (uint64_t)idx + seed;
        uint32_t folded = (uint32_t)key ^ (uint32_t)(key >> 32);
        T noise = from_f32<T>((float)(ck_pcg_hash(folded) >> 8) * 0x1.0p-24f);
        scaled = floorf(to_f32(from_f32<T>(scaled + to_f32(noise))));
    } else {
        scaled = nearbyintf(scaled);
    }
    return (int8_t)fminf(127.f, fmaxf(-128.f, scaled));
}

template <typename InT, int BLOCK_THREADS, int MAX_GROUPS_PER_WARP>
__global__ void __launch_bounds__(BLOCK_THREADS) rotate_quant_convrot256_to_i8_warp_kernel(
    const InT* __restrict__ w_in,
    int8_t* __restrict__ q_out,
    float* __restrict__ w_scales,
    int64_t K,
    uint64_t sr_seed
) {
    constexpr int NUM_WARPS = BLOCK_THREADS / 32;
    __shared__ float warp_smem[NUM_WARPS];
    __shared__ float block_scale;

    int64_t row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_groups = (int)(K / 256);

    float v[MAX_GROUPS_PER_WARP][8];
    const InT* w_row = w_in + row * K;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx < n_groups) {
            int64_t base = (int64_t)g_idx * 256;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                v[it][j] = to_f32(w_row[base + lane + j * 32]);
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[it][j] = 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        if (it * NUM_WARPS + wid >= n_groups) continue;

        rotate_weight_group(v[it], lane);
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
            float abs_max = fminf(rmax, std::is_same_v<InT, float> ? FLT_MAX : 3.38953139e38f);
            float sc = fmaxf(abs_max * (1.0f / 127.0f), 1e-30f);
            w_scales[row] = sc;
            block_scale = to_f32(from_f32<InT>(sc));
        }
    }
    __syncthreads();

    int8_t* q_row = q_out + row * K;
    #pragma unroll
    for (int it = 0; it < MAX_GROUPS_PER_WARP; ++it) {
        int g_idx = it * NUM_WARPS + wid;
        if (g_idx >= n_groups) continue;
        int64_t base = (int64_t)g_idx * 256;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            int64_t col = base + lane + j * 32;
            q_row[col] = quantize_weight<InT>(v[it][j], block_scale, sr_seed, row * K + col);
        }
    }
}

template <typename InT>
__global__ void __launch_bounds__(256) rotate_quant_to_i8_fallback_kernel(
    const InT* __restrict__ w_in,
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
        float v = (col < K) ? to_f32(w_in[row * K + col]) : 0.0f;
        if (group_size == 64 || group_size == 256) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride < group_size; stride *= 4) {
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

    float abs_max = fminf(block_reduce_max_256(local_max, smem_red), std::is_same_v<InT, float> ? FLT_MAX : 3.38953139e38f);
    float sc = fmaxf(abs_max * (1.0f / 127.0f), 1e-30f);
    if (tid == 0) w_scales[row] = sc;
    float scale = to_f32(from_f32<InT>(sc));

    for (int b = 0; b < num_blocks; ++b) {
        int64_t col = (int64_t)b * 256 + tid;
        float v = (col < K) ? to_f32(w_in[row * K + col]) : 0.0f;
        if (group_size == 64 || group_size == 256) {
            smem_rot[tid] = v;
            __syncthreads();
            #pragma unroll
            for (int stride = 1; stride < group_size; stride *= 4) {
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
            q_out[idx] = quantize_weight<InT>(v, scale, sr_seed, idx);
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

// Fused Strided QKV Slice + Full-Width RMSNorm + Optional Split-Half RoPE -> Contiguous `[rows, dim]`.
// Eliminates 6x `cudaMemcpy2DAsync` + separate RMSNorm + separate RoPE launches in LTX-2.5.
template <typename T>
__global__ void __launch_bounds__(256) strided_rms_split_rope_kernel(
    const T* __restrict__ src,
    int64_t src_stride,
    const T* __restrict__ rms_w,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    T* __restrict__ dst,
    int64_t rows,
    int64_t dim,
    int heads,
    int head_dim,
    float eps
) {
    __shared__ float warp_smem[8];
    __shared__ float s_inv_rms;

    int64_t row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;

    const T* s_row = src + row * src_stride;
    T* d_row = dst + row * dim;

    float sq = 0.0f;
    for (int64_t c = tid; c < dim; c += 256) {
        float v = to_f32<T>(s_row[c]);
        sq = fmaf(v, v, sq);
    }
    float total_sq = block_reduce_sum_256(sq, warp_smem);
    if (tid == 0) {
        s_inv_rms = rsqrtf(total_sq / (float)dim + eps);
    }
    __syncthreads();
    float inv_rms = s_inv_rms;

    if (cos_tab != nullptr && sin_tab != nullptr) {
        int half_hd = head_dim >> 1;
        int64_t total_pairs = (int64_t)heads * half_hd;
        const float* c_row = cos_tab + row * total_pairs;
        const float* sn_row = sin_tab + row * total_pairs;
        for (int64_t p_idx = tid; p_idx < total_pairs; p_idx += 256) {
            int h = (int)(p_idx / half_hd);
            int p = (int)(p_idx % half_hd);
            int i0 = h * head_dim + p;
            int i1 = i0 + half_hd;
            float w0 = rms_w ? to_f32<T>(rms_w[i0]) : 1.0f;
            float w1 = rms_w ? to_f32<T>(rms_w[i1]) : 1.0f;
            float x0 = to_f32<T>(from_f32<T>(to_f32<T>(s_row[i0]) * inv_rms * w0));
            float x1 = to_f32<T>(from_f32<T>(to_f32<T>(s_row[i1]) * inv_rms * w1));
            float cs = c_row[p_idx];
            float sn = sn_row[p_idx];
            d_row[i0] = from_f32<T>(cs * x0 - sn * x1);
            d_row[i1] = from_f32<T>(cs * x1 + sn * x0);
        }
    } else {
        for (int64_t c = tid; c < dim; c += 256) {
            float w = rms_w ? to_f32<T>(rms_w[c]) : 1.0f;
            d_row[c] = from_f32<T>(to_f32<T>(s_row[c]) * inv_rms * w);
        }
    }
}

template <typename T>
__global__ void uniform_gated_residual_kernel(
    T* __restrict__ x,
    const T* __restrict__ branch,
    const T* __restrict__ gate_row,
    int64_t rows,
    int64_t dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * dim;
    if (idx < total) {
        int64_t c = idx % dim;
        x[idx] = from_f32<T>(to_f32<T>(x[idx]) + to_f32<T>(gate_row[c]) * to_f32<T>(branch[idx]));
    }
}

// LTX-2.5 Audio Patchify `[8, aud_t, 16]` -> `[aud_t, 128]` BF16 & Unpatchify `[aud_t, 128]` BF16 -> `[8, aud_t, 16]`
template <typename Src>
__global__ void ltx_audio_patchify_to_bf16_kernel(
    const Src* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t aud_t
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = aud_t * 128;
    if (idx < total) {
        int64_t t = idx / 128;
        int64_t cf = idx % 128;
        int64_t c = cf / 16;
        int64_t f = cf % 16;
        dst[idx] = from_f32<__nv_bfloat16>(to_f32<Src>(src[(c * aud_t + t) * 16 + f]));
    }
}

template <typename Dst>
__global__ void ltx_audio_unpatchify_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    Dst* __restrict__ dst,
    int64_t aud_t
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = aud_t * 128;
    if (idx < total) {
        int64_t t = idx / 128;
        int64_t cf = idx % 128;
        int64_t c = cf / 16;
        int64_t f = cf % 16;
        dst[(c * aud_t + t) * 16 + f] = from_f32<Dst>(to_f32<__nv_bfloat16>(src[idx]));
    }
}

template <typename Src>
__global__ void h3_patchify_video_to_f32_kernel(
    const Src* __restrict__ src,
    float* __restrict__ dst_f32,
    int vid_t,
    int orig_h,
    int orig_w,
    int hp,
    int wp
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)vid_t * hp * wp * 96;
    if (idx < total) {
        int64_t r = idx / 96;
        int col = (int)(idx % 96);
        int w = (int)(r % wp);
        int h = (int)((r / wp) % hp);
        int t = (int)(r / ((int64_t)hp * wp));
        int q = col & 1;
        int p = (col >> 1) & 1;
        int c = col >> 2;
        int yh = 2 * h + p;
        int xw = 2 * w + q;
        // Circular padding completes a partial 2x2 patch from the opposite edge.
        if (yh == orig_h) yh = 0;
        if (xw == orig_w) xw = 0;
        int64_t src_idx = (((int64_t)c * vid_t + t) * orig_h + yh) * orig_w + xw;
        dst_f32[idx] = to_f32<Src>(src[src_idx]);
    }
}

template <typename Dst>
__global__ void h3_unpatchify_neg_video_from_f32_kernel(
    const float* __restrict__ src_f32,
    Dst* __restrict__ dst,
    int vid_t,
    int orig_h,
    int orig_w,
    int hp,
    int wp
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t plane_hw = (int64_t)orig_h * orig_w;
    int64_t plane_thw = (int64_t)vid_t * plane_hw;
    int64_t total = 24 * plane_thw;
    if (idx < total) {
        int xw = (int)(idx % orig_w);
        int yh = (int)((idx / orig_w) % orig_h);
        int t = (int)((idx / plane_hw) % vid_t);
        int c = (int)(idx / plane_thw);
        int h = yh >> 1;
        int p = yh & 1;
        int w = xw >> 1;
        int q = xw & 1;
        int64_t r = ((int64_t)t * hp + h) * wp + w;
        int col = (c * 2 + p) * 2 + q;
        dst[idx] = from_f32<Dst>(-src_f32[r * 96 + col]);
    }
}

template <typename Src>
__global__ void h3_pack_audio_to_f32_kernel(
    const Src* __restrict__ src,
    float* __restrict__ dst_f32,
    int aud_t
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)2 * aud_t * 32;
    if (idx < total) {
        int64_t r = idx >> 5;
        int c = (int)(idx & 31);
        int ch = (int)(r / aud_t);
        int t = (int)(r % aud_t);
        dst_f32[idx] = to_f32<Src>(src[((int64_t)(c * 2 + ch) * aud_t) + t]);
    }
}

template <typename Dst>
__global__ void h3_unpack_neg_audio_from_f32_kernel(
    const float* __restrict__ src_f32,
    Dst* __restrict__ dst,
    int aud_t
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)32 * 2 * aud_t;
    if (idx < total) {
        int t = (int)(idx % aud_t);
        int ch = (int)((idx / aud_t) & 1);
        int c = (int)(idx / (2 * (int64_t)aud_t));
        int64_t r = (int64_t)ch * aud_t + t;
        dst[idx] = from_f32<Dst>(-src_f32[r * 32 + c]);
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
    if ((half_dim & 7) == 0 && half_dim <= 65536 && (((uintptr_t)x | (uintptr_t)out) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        swiglu_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)x, (__nv_bfloat16*)out, total_v8, (int)(half_dim >> 3)
        );
        return;
    }
    swiglu_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)x, (__nv_bfloat16*)out, rows, half_dim);
}

void dk_swiglu_f16(const void* x, void* out, int64_t rows, int64_t half_dim, void* stream) {
    int64_t total = rows * half_dim;
    if (total <= 0) return;
    swiglu_kernel<__half><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>((const __half*)x, (__half*)out, rows, half_dim);
}

void dk_add_inplace_bf16(void* dst, const void* src, int64_t n, void* stream) {
    if (n <= 0) return;
    if ((n & 7) == 0 && (((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u) {
        int64_t n_v8 = n >> 3;
        add_inplace_vec8_bf16_kernel<<<(unsigned int)((n_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (uint4*)dst, (const uint4*)src, n_v8
        );
        return;
    }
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
    // Longer sequences need the larger grid.x range for the sequence axis.
    if (seq_len <= 65535) {
        constexpr int warps = 4;
        dim3 grouped((h_q + h_k + warps - 1) / warps, seq_len);
        qk_rms_rope_split_half_inplace_kernel<__nv_bfloat16, __nv_bfloat16, warps><<<grouped, dim3(32, warps), 0, (cudaStream_t)stream>>>(
            (__nv_bfloat16*)q_base, q_stride_s, (__nv_bfloat16*)k_base, k_stride_s,
            (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
            cos_table, sin_table, h_q, h_k, head_dim, rot_dim, eps, add_one
        );
        return;
    }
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

void dk_qk_rms_rope_split_half_f32(
    void* q_base, int64_t q_stride_s,
    void* k_base, int64_t k_stride_s,
    const void* q_norm_w, const void* k_norm_w,
    const float* cos_table, const float* sin_table,
    int64_t seq_len, int h_q, int h_k, int head_dim, int rot_dim,
    float eps, int add_one, void* stream
) {
    if (seq_len <= 0) return;
    dim3 grid((unsigned int)seq_len, (unsigned int)(h_q + h_k));
    qk_rms_rope_split_half_inplace_kernel<float, float><<<grid, 32, 0, (cudaStream_t)stream>>>(
        (float*)q_base, q_stride_s, (float*)k_base, k_stride_s,
        (const float*)q_norm_w, (const float*)k_norm_w,
        cos_table, sin_table, h_q, h_k, head_dim, rot_dim, eps, add_one
    );
}

void dk_qk_rms_rope_split_half_f32_w16(
    void* q_base, int64_t q_stride_s,
    void* k_base, int64_t k_stride_s,
    const void* q_norm_w, const void* k_norm_w,
    const float* cos_table, const float* sin_table,
    int64_t seq_len, int h_q, int h_k, int head_dim, int rot_dim,
    float eps, int add_one, void* stream
) {
    if (seq_len <= 0) return;
    dim3 grid((unsigned int)seq_len, (unsigned int)(h_q + h_k));
    qk_rms_rope_split_half_inplace_kernel<float, __nv_bfloat16><<<grid, 32, 0, (cudaStream_t)stream>>>(
        (float*)q_base, q_stride_s, (float*)k_base, k_stride_s,
        (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
        cos_table, sin_table, h_q, h_k, head_dim, rot_dim, eps, add_one
    );
}

void dk_act_f32_split(
    const float* x, const void* rms_w_bf16, const void* col_scale_bf16,
    float* out_f32, void* hi_bf16, void* lo_bf16,
    int64_t rows, int64_t k, int act_mode, float rms_eps, void* stream
) {
    if (rows <= 0 || k <= 0) return;
    act_f32_split_kernel<__nv_bfloat16><<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        x, (const __nv_bfloat16*)rms_w_bf16, (const __nv_bfloat16*)col_scale_bf16,
        out_f32, (__nv_bfloat16*)hi_bf16, (__nv_bfloat16*)lo_bf16, k, act_mode, rms_eps
    );
}

void dk_act_f32_to_scaled_f16(
    const float* x, const void* rms_w_bf16, const void* col_scale_bf16,
    void* out_f16, float* row_scale,
    int64_t rows, int64_t k, int act_mode, float rms_eps, void* stream
) {
    if (rows <= 0 || k <= 0) return;
    act_f32_to_scaled_f16_kernel<__nv_bfloat16><<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        x, (const __nv_bfloat16*)rms_w_bf16, (const __nv_bfloat16*)col_scale_bf16,
        (__half*)out_f16, row_scale, k, act_mode, rms_eps
    );
}

void dk_scale_rows_add_f32(
    const float* src, const float* row_scale, const float* bias, float* dst,
    int64_t dst_stride, int64_t m, int64_t n, float beta, void* stream
) {
    if (m <= 0 || n <= 0) return;
    // A grid has at most 65535 rows.
    for (int64_t r0 = 0; r0 < m; r0 += 65535) {
        const int64_t rows = (m - r0 < 65535) ? (m - r0) : 65535;
        const dim3 grid((unsigned int)((n + 255) / 256), (unsigned int)rows);
        scale_rows_add_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
            src + r0 * n, row_scale + r0, bias, dst + r0 * dst_stride, dst_stride, n, beta
        );
    }
}

bool dk_fa2_fwd(
    const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h,
    const void* k, int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h,
    const void* v, int64_t v_stride_b, int64_t v_stride_s, int64_t v_stride_h,
    void* out, int64_t o_stride_b, int64_t o_stride_s, int64_t o_stride_h,
    int b, int sq, int skv, int hq, int hkv, int head_dim, int is_bf16, int is_causal, void* stream
);

int dk_flash_attn_bf16(
    const void* q, int64_t q_stride_b, int64_t q_stride_s,
    const void* k, int64_t k_stride_b, int64_t k_stride_s,
    const void* v, int64_t v_stride_b, int64_t v_stride_s,
    void* out, int B, int Sq, int Skv, int Hq, int Hkv, int head_dim,
    int is_causal, void* stream
) {
    if (Hkv <= 0 || Hq % Hkv != 0) return -1;
    int64_t o_stride_s = (int64_t)Hq * head_dim;
    int64_t o_stride_b = (int64_t)Sq * o_stride_s;
    if (dk_fa2_fwd(
        q, q_stride_b, q_stride_s, head_dim,
        k, k_stride_b, k_stride_s, head_dim,
        v, v_stride_b, v_stride_s, head_dim,
        out, o_stride_b, o_stride_s, head_dim,
        B, Sq, Skv, Hq, Hkv, head_dim, /*is_bf16=*/1, is_causal, stream
    )) {
        return 0;
    }
    float scale = rsqrtf((float)head_dim);
    dim3 grid((unsigned int)((Sq + 63) / 64), (unsigned int)(B * Hq));
    if (head_dim == 128) {
        flash_attn_wmma_kernel<__nv_bfloat16, 128><<<grid, 128, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)q, q_stride_b, q_stride_s,
            (const __nv_bfloat16*)k, k_stride_b, k_stride_s,
            (const __nv_bfloat16*)v, v_stride_b, v_stride_s,
            (__nv_bfloat16*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    } else if (head_dim == 64) {
        flash_attn_wmma_kernel<__nv_bfloat16, 64><<<grid, 128, 0, (cudaStream_t)stream>>>(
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
    if (Hkv <= 0 || Hq % Hkv != 0) return -1;
    int64_t o_stride_s = (int64_t)Hq * head_dim;
    int64_t o_stride_b = (int64_t)Sq * o_stride_s;
    if (dk_fa2_fwd(
        q, q_stride_b, q_stride_s, head_dim,
        k, k_stride_b, k_stride_s, head_dim,
        v, v_stride_b, v_stride_s, head_dim,
        out, o_stride_b, o_stride_s, head_dim,
        B, Sq, Skv, Hq, Hkv, head_dim, /*is_bf16=*/0, is_causal, stream
    )) {
        return 0;
    }
    float scale = rsqrtf((float)head_dim);
    dim3 grid((unsigned int)((Sq + 63) / 64), (unsigned int)(B * Hq));
    if (head_dim == 64) {
        flash_attn_wmma_kernel<__half, 64><<<grid, 128, 0, (cudaStream_t)stream>>>(
            (const __half*)q, q_stride_b, q_stride_s,
            (const __half*)k, k_stride_b, k_stride_s,
            (const __half*)v, v_stride_b, v_stride_s,
            (__half*)out, B, Sq, Skv, Hq, Hkv, scale, is_causal
        );
        return 0;
    } else if (head_dim == 128) {
        flash_attn_wmma_kernel<__half, 128><<<grid, 128, 0, (cudaStream_t)stream>>>(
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
        dequant_convrot256_i8_warp_kernel<float><<<grid, 32, 0, (cudaStream_t)stream>>>(
            q_weight, w_scales, w_scale_is_scalar, out_f32, K
        );
        return;
    }
    dequant_convrot_i8_kernel<float><<<N, 256, 0, (cudaStream_t)stream>>>(
        q_weight, w_scales, w_scale_is_scalar, out_f32, K, group_size
    );
}

void dk_cuda_dequant_convrot_i8_to_bf16(
    const int8_t* q_weight, const float* w_scales, int w_scale_is_scalar,
    void* out_bf16, int64_t N, int64_t K, int group_size, void* stream
) {
    if (N <= 0) return;
    __nv_bfloat16* out_p = (__nv_bfloat16*)out_bf16;
    if (group_size == 256 && (K % 256) == 0) {
        dim3 grid((unsigned int)N, (unsigned int)(K / 256));
        dequant_convrot256_i8_warp_kernel<__nv_bfloat16><<<grid, 32, 0, (cudaStream_t)stream>>>(
            q_weight, w_scales, w_scale_is_scalar, out_p, K
        );
        return;
    }
    dequant_convrot_i8_kernel<__nv_bfloat16><<<N, 256, 0, (cudaStream_t)stream>>>(
        q_weight, w_scales, w_scale_is_scalar, out_p, K, group_size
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
            rotate_quant_convrot256_to_i8_warp_kernel<float, 256, 3><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 8192) {
            rotate_quant_convrot256_to_i8_warp_kernel<float, 256, 4><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 14336) {
            rotate_quant_convrot256_to_i8_warp_kernel<float, 256, 7><<<N, 256, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 28672) {
            rotate_quant_convrot256_to_i8_warp_kernel<float, 512, 7><<<N, 512, 0, s>>>(w_f32, q_out, w_scales, K, sr_seed);
            return;
        }
    }
    rotate_quant_to_i8_fallback_kernel<float><<<N, 256, 0, s>>>(
        w_f32, q_out, w_scales, K, group_size, sr_seed
    );
}

void dk_cuda_rotate_quant_bf16_to_i8(
    const void* w_bf16, int8_t* q_out, float* w_scales,
    int64_t N, int64_t K, int group_size, uint64_t sr_seed, void* stream
) {
    if (N <= 0) return;
    cudaStream_t s = (cudaStream_t)stream;
    const __nv_bfloat16* w_p = (const __nv_bfloat16*)w_bf16;
    if (group_size == 256 && (K % 256) == 0) {
        if (K <= 6144) {
            rotate_quant_convrot256_to_i8_warp_kernel<__nv_bfloat16, 256, 3><<<N, 256, 0, s>>>(w_p, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 8192) {
            rotate_quant_convrot256_to_i8_warp_kernel<__nv_bfloat16, 256, 4><<<N, 256, 0, s>>>(w_p, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 14336) {
            rotate_quant_convrot256_to_i8_warp_kernel<__nv_bfloat16, 256, 7><<<N, 256, 0, s>>>(w_p, q_out, w_scales, K, sr_seed);
            return;
        } else if (K <= 28672) {
            rotate_quant_convrot256_to_i8_warp_kernel<__nv_bfloat16, 512, 7><<<N, 512, 0, s>>>(w_p, q_out, w_scales, K, sr_seed);
            return;
        }
    }
    rotate_quant_to_i8_fallback_kernel<__nv_bfloat16><<<N, 256, 0, s>>>(
        w_p, q_out, w_scales, K, group_size, sr_seed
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

void dk_transpose_from_bf16(const void* src_bf16, void* dst, int64_t rows, int64_t cols, int out_dtype_code, void* stream) {
    int64_t total = rows * cols;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (out_dtype_code == 0) {
        transpose_cast_kernel<__nv_bfloat16, float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (float*)dst, rows, cols);
    } else if (out_dtype_code == 1) {
        transpose_cast_kernel<__nv_bfloat16, __half><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (__half*)dst, rows, cols);
    } else {
        transpose_cast_kernel<__nv_bfloat16, __nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst, rows, cols);
    }
}

void dk_strided_rms_split_rope_bf16(
    const void* src, int64_t src_stride, const void* rms_w_bf16,
    const float* cos_table, const float* sin_table,
    void* dst, int64_t rows, int64_t dim, int heads, int head_dim, float eps, void* stream
) {
    if (rows <= 0 || dim <= 0) return;
    strided_rms_split_rope_kernel<__nv_bfloat16><<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src, src_stride, (const __nv_bfloat16*)rms_w_bf16,
        cos_table, sin_table, (__nv_bfloat16*)dst, rows, dim, heads, head_dim, eps
    );
}

void dk_uniform_gated_residual_bf16(
    void* x, const void* branch, const void* gate_bf16, int64_t rows, int64_t dim, void* stream
) {
    int64_t total = rows * dim;
    if (total <= 0) return;
    uniform_gated_residual_kernel<__nv_bfloat16><<<(total + 255) / 256, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x, (const __nv_bfloat16*)branch, (const __nv_bfloat16*)gate_bf16, rows, dim
    );
}

void dk_ltx_audio_patchify_to_bf16(const void* src, void* dst_bf16, int64_t aud_t, int in_dtype_code, void* stream) {
    int64_t total = aud_t * 128;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (in_dtype_code == 0) {
        ltx_audio_patchify_to_bf16_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)src, (__nv_bfloat16*)dst_bf16, aud_t);
    } else if (in_dtype_code == 1) {
        ltx_audio_patchify_to_bf16_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __half*)src, (__nv_bfloat16*)dst_bf16, aud_t);
    } else {
        ltx_audio_patchify_to_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, (__nv_bfloat16*)dst_bf16, aud_t);
    }
}

void dk_ltx_audio_unpatchify_from_bf16(const void* src_bf16, void* dst, int64_t aud_t, int out_dtype_code, void* stream) {
    int64_t total = aud_t * 128;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (out_dtype_code == 0) {
        ltx_audio_unpatchify_from_bf16_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (float*)dst, aud_t);
    } else if (out_dtype_code == 1) {
        ltx_audio_unpatchify_from_bf16_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (__half*)dst, aud_t);
    } else {
        ltx_audio_unpatchify_from_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst, aud_t);
    }
}

void dk_h3_patchify_video_to_f32(const void* src, float* dst_f32, int vid_t, int orig_h, int orig_w, int in_dtype_code, void* stream) {
    int hp = (orig_h + 1) / 2;
    int wp = (orig_w + 1) / 2;
    int64_t total = (int64_t)vid_t * hp * wp * 96;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (in_dtype_code == 0) {
        h3_patchify_video_to_f32_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)src, dst_f32, vid_t, orig_h, orig_w, hp, wp);
    } else if (in_dtype_code == 1) {
        h3_patchify_video_to_f32_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __half*)src, dst_f32, vid_t, orig_h, orig_w, hp, wp);
    } else {
        h3_patchify_video_to_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, dst_f32, vid_t, orig_h, orig_w, hp, wp);
    }
}

void dk_h3_unpatchify_neg_video_from_f32(const float* src_f32, void* dst, int vid_t, int orig_h, int orig_w, int out_dtype_code, void* stream) {
    int hp = (orig_h + 1) / 2;
    int wp = (orig_w + 1) / 2;
    int64_t total = (int64_t)24 * vid_t * orig_h * orig_w;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (out_dtype_code == 0) {
        h3_unpatchify_neg_video_from_f32_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (float*)dst, vid_t, orig_h, orig_w, hp, wp);
    } else if (out_dtype_code == 1) {
        h3_unpatchify_neg_video_from_f32_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (__half*)dst, vid_t, orig_h, orig_w, hp, wp);
    } else {
        h3_unpatchify_neg_video_from_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (__nv_bfloat16*)dst, vid_t, orig_h, orig_w, hp, wp);
    }
}

void dk_h3_pack_audio_to_f32(const void* src, float* dst_f32, int aud_t, int in_dtype_code, void* stream) {
    int64_t total = (int64_t)2 * aud_t * 32;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (in_dtype_code == 0) {
        h3_pack_audio_to_f32_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>((const float*)src, dst_f32, aud_t);
    } else if (in_dtype_code == 1) {
        h3_pack_audio_to_f32_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __half*)src, dst_f32, aud_t);
    } else {
        h3_pack_audio_to_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>((const __nv_bfloat16*)src, dst_f32, aud_t);
    }
}

void dk_h3_unpack_neg_audio_from_f32(const float* src_f32, void* dst, int aud_t, int out_dtype_code, void* stream) {
    int64_t total = (int64_t)32 * 2 * aud_t;
    if (total <= 0) return;
    int blocks = (int)((total + 255) / 256);
    if (out_dtype_code == 0) {
        h3_unpack_neg_audio_from_f32_kernel<float><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (float*)dst, aud_t);
    } else if (out_dtype_code == 1) {
        h3_unpack_neg_audio_from_f32_kernel<__half><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (__half*)dst, aud_t);
    } else {
        h3_unpack_neg_audio_from_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, (cudaStream_t)stream>>>(src_f32, (__nv_bfloat16*)dst, aud_t);
    }
}

} // extern "C"

// ============================================================================
// 8. SOTA Autoregressive LLM Decode Kernels (`M = 1` Fused BF16 GEMV,
//    ConvRot/BF16 On-Device Embed Gather, On-Device `cache_pos` QK-RMSNorm+RoPE,
//    KV-Cache Prefill Write, GQA Decode Fallback, and On-Device Argmax/Top-K/Top-P)
// ============================================================================

namespace {

// `act_mode`: 0 = None, 1 = SwiGlu (`[1, 2*K]` -> `[1, K]`), 2 = RmsNorm (`[1, K]` + `rms_w`), 3 = GeluTanh
template <int WARPS_PER_BLOCK, int ACT_MODE>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) bf16_gemv_fused_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;
    extern __shared__ __align__(16) unsigned char raw_smem[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(raw_smem);
    __shared__ float s_red[WARPS_PER_BLOCK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            float v = __bfloat162float(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float total_sq = (tid < WARPS_PER_BLOCK) ? s_red[lane] : 0.0f;
        if (warp == 0) total_sq = warp_reduce_sum(total_sq);
        if (tid == 0) s_red[0] = rsqrtf(total_sq / (float)K + rms_eps);
        __syncthreads();
        const float rstd = s_red[0];
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            float v = __bfloat162float(x[c]) * rstd;
            float wv = rms_w ? __bfloat162float(rms_w[c]) : 1.0f;
            // Match `RMSNorm` BF16 output rounding before GEMV!
            s_x[c] = __float2bfloat16(__bfloat162float(__float2bfloat16(v)) * wv);
        }
    } else if constexpr (ACT_MODE == 1) {
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            float g = __bfloat162float(x[c]);
            float u = __bfloat162float(x[K + c]);
            float sg = __bfloat162float(__float2bfloat16(silu_f(g)));
            s_x[c] = __float2bfloat16(sg * u);
        }
    } else if constexpr (ACT_MODE == 3) {
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            s_x[c] = __float2bfloat16(gelu_tanh_f(__bfloat162float(x[c])));
        }
    } else {
        const int K8 = K >> 3;
        const uint4* x8 = reinterpret_cast<const uint4*>(x);
        uint4* sx8 = reinterpret_cast<uint4*>(s_x);
        for (int i = tid; i < K8; i += BLOCK_THREADS) {
            sx8[i] = x8[i];
        }
        for (int c = (K8 << 3) + tid; c < K; c += BLOCK_THREADS) {
            s_x[c] = x[c];
        }
    }
    __syncthreads();

    const int n = (int)blockIdx.x * WARPS_PER_BLOCK + warp;
    if (n >= N) return;

    const __nv_bfloat16* __restrict__ w_row = weight + (int64_t)n * K;
    float acc = 0.0f;

    if ((K & 7) == 0 && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0)) {
        const int K8 = K >> 3;
        const uint4* __restrict__ w_vec = reinterpret_cast<const uint4*>(w_row);
        const uint4* __restrict__ x_vec = reinterpret_cast<const uint4*>(s_x);
        #pragma unroll 4
        for (int i = lane; i < K8; i += 32) {
            const uint4 wv = w_vec[i];
            const uint4 xv = x_vec[i];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(wp[p]);
                float2 xf = __bfloat1622float2(xp[p]);
                acc = fmaf(wf.x, xf.x, acc);
                acc = fmaf(wf.y, xf.y, acc);
            }
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            acc = fmaf(__bfloat162float(w_row[c]), __bfloat162float(s_x[c]), acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += __bfloat162float(bias[n]);
        }
        if (residual != nullptr) {
            acc = __bfloat162float(residual[n]) + __bfloat162float(__float2bfloat16(acc));
        }
        out[n] = __float2bfloat16(acc);
    }
}

// Gathers `num_tokens` rows from either BF16 `[vocab, dim]` or INT8 `[vocab, dim]` (+ optional ConvRot256 un-rotation).
// Grid: `dim3(num_tokens, (dim + 255) / 256)`, Block: `256` threads.
__global__ void __launch_bounds__(256) llm_embed_gather_bf16_kernel(
    const void* __restrict__ weight,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    int is_int8,
    int convrot_group_size,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out_bf16,
    int vocab_size,
    int dim
) {
    __shared__ float smem_rot[256];
    const int t = (int)blockIdx.x;
    const int g = (int)blockIdx.y;
    const int tid = threadIdx.x;
    const int col = g * 256 + tid;

    int32_t tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;

    if (!is_int8) {
        if (col < dim) {
            const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(weight);
            out_bf16[(int64_t)t * dim + col] = w_bf16[(int64_t)tok * dim + col];
        }
        return;
    }

    const int8_t* w_i8 = reinterpret_cast<const int8_t*>(weight);
    const float ws = w_scale_is_scalar ? w_scales[0] : w_scales[tok];
    float v = (col < dim) ? ((float)w_i8[(int64_t)tok * dim + col] * ws) : 0.0f;

    if (convrot_group_size == 256) {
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
    }

    if (col < dim) {
        out_bf16[(int64_t)t * dim + col] = __float2bfloat16(v);
    }
}

// Fused `M = 1` QK per-head RMSNorm + Split-Half RoPE reading `*cache_pos_dev` on GPU (100% CUgraph-capturable).
// Grid: `dim3(h_q + h_k)`, Block: `32` threads (1 warp per head).
__global__ void __launch_bounds__(32) qk_rms_rope_decode_bf16_kernel(
    __nv_bfloat16* __restrict__ q_ptr,
    __nv_bfloat16* __restrict__ k_ptr,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ cache_pos_dev,
    int h_q,
    int head_dim,
    int max_seq_len,
    float eps,
    int add_one
) {
    const int head_idx = (int)blockIdx.x;
    const int lane = threadIdx.x;
    const bool is_q = (head_idx < h_q);
    const int local_h = is_q ? head_idx : (head_idx - h_q);
    __nv_bfloat16* vec = (is_q ? q_ptr : k_ptr) + (int64_t)local_h * head_dim;
    const __nv_bfloat16* nw = is_q ? q_norm_w : k_norm_w;

    int pos = *cache_pos_dev;
    if (pos < 0) pos = 0;
    if (pos >= max_seq_len) pos = max_seq_len - 1;

    float rstd = 1.0f;
    if (nw != nullptr) {
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            float v = __bfloat162float(vec[d]);
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        rstd = rsqrtf(sq / (float)head_dim + eps);
    }

    const int half = head_dim >> 1;
    const float* c_row = cos_table + (int64_t)pos * half;
    const float* s_row = sin_table + (int64_t)pos * half;

    for (int p = lane; p < half; p += 32) {
        float x0 = __bfloat162float(vec[p]);
        float x1 = __bfloat162float(vec[half + p]);
        if (nw != nullptr) {
            float w0 = __bfloat162float(nw[p]) + (add_one ? 1.0f : 0.0f);
            float w1 = __bfloat162float(nw[half + p]) + (add_one ? 1.0f : 0.0f);
            x0 = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(x0 * rstd)) * w0));
            x1 = __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16(x1 * rstd)) * w1));
        }
        float cv = c_row[p];
        float sv = s_row[p];
        vec[p] = __float2bfloat16(x0 * cv - x1 * sv);
        vec[half + p] = __float2bfloat16(x1 * cv + x0 * sv);
    }
}

// Writes `[seq_len, hkv * head_dim]` strided K & V from `[seq_len, qkv_stride]` into `[max_kv_len, hkv, head_dim]` at `start_pos`.
__global__ void kv_cache_write_prefill_bf16_kernel(
    const __nv_bfloat16* __restrict__ k_src,
    const __nv_bfloat16* __restrict__ v_src,
    int64_t src_row_stride,
    __nv_bfloat16* __restrict__ k_cache,
    __nv_bfloat16* __restrict__ v_cache,
    int start_pos,
    int seq_len,
    int kv_width
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)seq_len * kv_width;
    if (idx < total) {
        int s = (int)(idx / kv_width);
        int c = (int)(idx % kv_width);
        int64_t dst_off = (int64_t)(start_pos + s) * kv_width + c;
        int64_t src_off = (int64_t)s * src_row_stride + c;
        k_cache[dst_off] = k_src[src_off];
        v_cache[dst_off] = v_src[src_off];
    }
}

// Pure-CUDA GQA Decode fallback (used only when compiled without CUTLASS):
// Appends `k_new`, `v_new` into `k_cache[*cache_pos_dev]`, `v_cache[*cache_pos_dev]` (via block 0..hkv-1)
// and computes exact online-softmax GQA attention over `0 .. *cache_pos_dev + 1`.
template <typename T>
__global__ void __launch_bounds__(128) gqa_decode_fallback_kernel(
    const T* __restrict__ q,
    T* __restrict__ k_cache,
    T* __restrict__ v_cache,
    const T* __restrict__ k_new,
    const T* __restrict__ v_new,
    const int32_t* __restrict__ cache_pos_dev,
    T* __restrict__ out,
    int max_kv_len,
    int hq,
    int hkv,
    int head_dim
) {
    const int head_q = (int)blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int ngroups = hq / hkv;
    const int head_kv = head_q / ngroups;
    const int kv_width = hkv * head_dim;

    int pos = *cache_pos_dev;
    if (pos < 0) pos = 0;
    if (pos >= max_kv_len) pos = max_kv_len - 1;

    if ((head_q % ngroups) == 0 && k_new != nullptr && v_new != nullptr) {
        T* kc_dst = k_cache + (int64_t)pos * kv_width + (int64_t)head_kv * head_dim;
        T* vc_dst = v_cache + (int64_t)pos * kv_width + (int64_t)head_kv * head_dim;
        const T* kn_src = k_new + (int64_t)head_kv * head_dim;
        const T* vn_src = v_new + (int64_t)head_kv * head_dim;
        for (int d = tid; d < head_dim; d += 128) {
            kc_dst[d] = kn_src[d];
            vc_dst[d] = vn_src[d];
        }
    }
    __syncthreads();

    const int seq_len = (k_new != nullptr) ? (pos + 1) : pos;
    const float scale = rsqrtf((float)head_dim);
    const T* q_h = q + (int64_t)head_q * head_dim;

    // 4 warps partition `t in 0..seq_len`; each warp keeps its partial output row in shared memory
    // (`4 * head_dim` floats, sized at launch), so any head_dim is covered.
    extern __shared__ float s_o[];
    float* o_w = s_o + warp * head_dim;
    for (int d = lane; d < head_dim; d += 32) o_w[d] = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    for (int t = warp; t < seq_len; t += 4) {
        const T* k_t = k_cache + (int64_t)t * kv_width + (int64_t)head_kv * head_dim;
        const T* v_t = v_cache + (int64_t)t * kv_width + (int64_t)head_kv * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += to_f32<T>(q_h[d]) * to_f32<T>(k_t[d]);
        }
        dot = warp_reduce_sum(dot) * scale;
        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i <= -1e29f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        for (int d = lane; d < head_dim; d += 32) {
            o_w[d] = o_w[d] * alpha + p * to_f32<T>(v_t[d]);
        }
        m_i = m_new;
    }

    __shared__ float s_m[4];
    __shared__ float s_l[4];
    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    __syncthreads();

    if (warp == 0) {
        float g_m = fmaxf(fmaxf(s_m[0], s_m[1]), fmaxf(s_m[2], s_m[3]));
        float g_l = 0.0f;
        float w_sc[4];
        for (int w = 0; w < 4; ++w) {
            w_sc[w] = (s_l[w] > 0.0f && s_m[w] > -1e29f) ? expf(s_m[w] - g_m) : 0.0f;
            g_l += s_l[w] * w_sc[w];
        }
        float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
        T* out_h = out + (int64_t)head_q * head_dim;
        for (int d = lane; d < head_dim; d += 32) {
            float sum = s_o[d] * w_sc[0] + s_o[head_dim + d] * w_sc[1] + s_o[2 * head_dim + d] * w_sc[2] +
                        s_o[3 * head_dim + d] * w_sc[3];
            out_h[d] = from_f32<T>(sum * inv_l);
        }
    }
}

// Stage 1 of On-Device Token Sampler (`64` CTAs x `256` threads):
// Each CTA scans its shard of `vocab_size` and extracts the local top-4 `(val, idx)` pairs!
template <typename T>
__global__ void __launch_bounds__(256) llm_sample_stage1_kernel(
    const T* __restrict__ logits,
    float* __restrict__ cand_vals,   // [64 * 4]
    int32_t* __restrict__ cand_idxs, // [64 * 4]
    int vocab_size
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    const int tid = threadIdx.x;
    const int bid = (int)blockIdx.x;
    const int grid_stride = (int)gridDim.x * 256;

    // Track thread-local top-1 first, then extract top-4 via 4 fast parallel reductions across 256 threads!
    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int32_t best_i[4] = {-1, -1, -1, -1};

    for (int i = bid * 256 + tid; i < vocab_size; i += grid_stride) {
        float v = to_f32<T>(logits[i]);
        if (v > best_v[3]) {
            int pos = 3;
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_i[pos] = i;
        }
    }

    int ptr = 0;
    for (int k = 0; k < 4; ++k) {
        s_val[tid] = best_v[ptr];
        s_idx[tid] = best_i[ptr];
        __syncthreads();

        for (int s = 128; s >= 1; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int32_t oi = s_idx[tid + s];
                float mv = s_val[tid];
                int32_t mi = s_idx[tid];
                if (ov > mv || (ov == mv && oi >= 0 && (mi < 0 || oi < mi))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        int32_t win_i = s_idx[0];
        if (tid == 0) {
            cand_vals[bid * 4 + k] = s_val[0];
            cand_idxs[bid * 4 + k] = win_i;
        }
        if (best_i[ptr] == win_i && ptr < 3) {
            ++ptr;
        } else if (best_i[ptr] == win_i) {
            best_v[ptr] = -1e30f;
            best_i[ptr] = -1;
        }
        __syncthreads();
    }
}

// Stage 2 of On-Device Token Sampler (`1` CTA x `256` threads over `256` candidates):
// Supports exact deterministic Greedy Argmax (`do_sample == 0`) OR `Temperature + Top-K + Top-P` nucleus sampling,
// writes `*cur_tok_dev` & `gen_ids_dev[*step_idx_dev]`, and advances `*step_idx_dev += 1; *cache_pos_dev += 1;`.
__global__ void __launch_bounds__(256) llm_sample_stage2_kernel(
    const float* __restrict__ cand_vals,   // [256]
    const int32_t* __restrict__ cand_idxs, // [256]
    int32_t* __restrict__ cur_tok_dev,
    int32_t* __restrict__ gen_ids_dev,
    int32_t* __restrict__ step_idx_dev,
    int32_t* __restrict__ cache_pos_dev,
    uint64_t* __restrict__ rng_state_dev,
    int max_steps,
    int do_sample,
    float temperature,
    int top_k,
    float top_p
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];
    __shared__ float s_top_v[64];
    __shared__ int32_t s_top_i[64];

    const int tid = threadIdx.x;
    float my_v = cand_vals[tid];
    int32_t my_i = cand_idxs[tid];

    if (!do_sample || temperature <= 1e-5f || top_k == 1) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        __syncthreads();
        for (int s = 128; s >= 1; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int32_t oi = s_idx[tid + s];
                float mv = s_val[tid];
                int32_t mi = s_idx[tid];
                if (ov > mv || (ov == mv && oi >= 0 && (mi < 0 || oi < mi))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            int32_t chosen = (s_idx[0] >= 0) ? s_idx[0] : 0;
            *cur_tok_dev = chosen;
            int32_t step = *step_idx_dev;
            if (step >= 0 && step < max_steps) {
                gen_ids_dev[step] = chosen;
            }
            *step_idx_dev = step + 1;
            *cache_pos_dev = *cache_pos_dev + 1;
        }
        return;
    }

    int eff_k = (top_k > 0 && top_k < 64) ? top_k : 64;
    for (int k = 0; k < eff_k; ++k) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        __syncthreads();
        for (int s = 128; s >= 1; s >>= 1) {
            if (tid < s) {
                float ov = s_val[tid + s];
                int32_t oi = s_idx[tid + s];
                float mv = s_val[tid];
                int32_t mi = s_idx[tid];
                if (ov > mv || (ov == mv && oi >= 0 && (mi < 0 || oi < mi))) {
                    s_val[tid] = ov;
                    s_idx[tid] = oi;
                }
            }
            __syncthreads();
        }
        int32_t win_i = s_idx[0];
        if (tid == 0) {
            s_top_v[k] = s_val[0];
            s_top_i[k] = win_i;
        }
        __syncthreads();
        if (my_i == win_i) {
            my_v = -1e30f;
            my_i = -1;
        }
    }

    if (tid == 0) {
        const float inv_t = 1.0f / temperature;
        const float max_logit = s_top_v[0] * inv_t;
        float probs[64];
        float sum_p = 0.0f;
        int valid_k = 0;
        for (int k = 0; k < eff_k; ++k) {
            if (s_top_i[k] < 0) break;
            float p = expf(s_top_v[k] * inv_t - max_logit);
            probs[k] = p;
            sum_p += p;
            ++valid_k;
        }
        if (valid_k <= 0 || sum_p <= 0.0f) {
            valid_k = 1;
            probs[0] = 1.0f;
            sum_p = 1.0f;
        }

        // Apply Top-P nucleus cutoff on normalized sorted probabilities
        float cum = 0.0f;
        int keep_k = valid_k;
        if (top_p > 0.0f && top_p < 1.0f) {
            for (int k = 0; k < valid_k; ++k) {
                cum += probs[k] / sum_p;
                if (cum >= top_p) {
                    keep_k = k + 1;
                    break;
                }
            }
        }
        float kept_sum = 0.0f;
        for (int k = 0; k < keep_k; ++k) kept_sum += probs[k];

        // xorshift64* PRNG draw in [0, 1)
        uint64_t st = *rng_state_dev;
        if (st == 0) st = 0x9e3779b97f4a7c15ULL;
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        *rng_state_dev = st;
        uint64_t rnd = st * 0x2545F4914F6CDD1DULL;
        float u = ((rnd >> 40) * (1.0f / 16777216.0f)) * kept_sum;

        int32_t chosen = s_top_i[0];
        float acc_p = 0.0f;
        for (int k = 0; k < keep_k; ++k) {
            acc_p += probs[k];
            if (u <= acc_p || k == keep_k - 1) {
                chosen = s_top_i[k];
                break;
            }
        }
        if (chosen < 0) chosen = 0;

        *cur_tok_dev = chosen;
        int32_t step = *step_idx_dev;
        if (step >= 0 && step < max_steps) {
            gen_ids_dev[step] = chosen;
        }
        *step_idx_dev = step + 1;
        *cache_pos_dev = *cache_pos_dev + 1;
    }
}

// `bf16_gemv_fused_kernel` over FP32 activations: `x` is FP32 or FP16, the weights and the
// norm's weights BF16, the residual and the output FP32, and nothing between the input and
// the output is rounded.
template <int WARPS_PER_BLOCK, int ACT_MODE, typename X>
__global__ void __launch_bounds__(WARPS_PER_BLOCK * 32) gemv_fused_f32_kernel(
    const X* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const __nv_bfloat16* __restrict__ weight,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ residual,
    float* __restrict__ out,
    int N,
    int K
) {
    constexpr int BLOCK_THREADS = WARPS_PER_BLOCK * 32;
    extern __shared__ __align__(16) unsigned char raw_smem[];
    float* s_x = reinterpret_cast<float*>(raw_smem);
    __shared__ float s_red[WARPS_PER_BLOCK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            float v = to_f32<X>(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float total_sq = (tid < WARPS_PER_BLOCK) ? s_red[lane] : 0.0f;
        if (warp == 0) total_sq = warp_reduce_sum(total_sq);
        if (tid == 0) s_red[0] = rsqrtf(total_sq / (float)K + rms_eps);
        __syncthreads();
        const float rstd = s_red[0];
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            float wv = rms_w ? __bfloat162float(rms_w[c]) : 1.0f;
            s_x[c] = to_f32<X>(x[c]) * rstd * wv;
        }
    } else if constexpr (ACT_MODE == 1) {
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            s_x[c] = silu_f(to_f32<X>(x[c])) * to_f32<X>(x[K + c]);
        }
    } else if constexpr (ACT_MODE == 3) {
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            s_x[c] = gelu_tanh_f(to_f32<X>(x[c]));
        }
    } else {
        for (int c = tid; c < K; c += BLOCK_THREADS) {
            s_x[c] = to_f32<X>(x[c]);
        }
    }
    __syncthreads();

    const int n = (int)blockIdx.x * WARPS_PER_BLOCK + warp;
    if (n >= N) return;

    const __nv_bfloat16* __restrict__ w_row = weight + (int64_t)n * K;
    float acc = 0.0f;

    if ((K & 7) == 0 && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0)) {
        const int K8 = K >> 3;
        const uint4* __restrict__ w_vec = reinterpret_cast<const uint4*>(w_row);
        const float4* __restrict__ x_vec = reinterpret_cast<const float4*>(s_x);
        #pragma unroll 4
        for (int i = lane; i < K8; i += 32) {
            const uint4 wv = w_vec[i];
            const float4 x0 = x_vec[2 * i];
            const float4 x1 = x_vec[2 * i + 1];
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            const float2 w0 = __bfloat1622float2(wp[0]);
            const float2 w1 = __bfloat1622float2(wp[1]);
            const float2 w2 = __bfloat1622float2(wp[2]);
            const float2 w3 = __bfloat1622float2(wp[3]);
            acc = fmaf(w0.x, x0.x, acc);
            acc = fmaf(w0.y, x0.y, acc);
            acc = fmaf(w1.x, x0.z, acc);
            acc = fmaf(w1.y, x0.w, acc);
            acc = fmaf(w2.x, x1.x, acc);
            acc = fmaf(w2.y, x1.y, acc);
            acc = fmaf(w3.x, x1.z, acc);
            acc = fmaf(w3.y, x1.w, acc);
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            acc = fmaf(__bfloat162float(w_row[c]), s_x[c], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (bias != nullptr) {
            acc += __bfloat162float(bias[n]);
        }
        if (residual != nullptr) {
            acc += residual[n];
        }
        out[n] = acc;
    }
}

// The decode step's queries, keys and values, FP32 as the projection wrote them, to FP16 for
// attention: the per-head norms of the queries and keys and their rotation at
// `*cache_pos_dev` are computed in FP32 and only the result is rounded.
// Grid: `h_q + 2 * h_k` blocks of one warp, a head each.
__global__ void __launch_bounds__(32) qkv_rms_rope_decode_f32_to_f16_kernel(
    const float* __restrict__ qkv,
    __half* __restrict__ qkv_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ cache_pos_dev,
    int h_q,
    int h_k,
    int head_dim,
    int max_seq_len,
    float eps,
    int add_one
) {
    const int head_idx = (int)blockIdx.x;
    const int lane = threadIdx.x;
    const float* vec = qkv + (int64_t)head_idx * head_dim;
    __half* dst = qkv_out + (int64_t)head_idx * head_dim;
    if (head_idx >= h_q + h_k) {
        for (int d = lane; d < head_dim; d += 32) {
            dst[d] = __float2half_rn(vec[d]);
        }
        return;
    }
    const __nv_bfloat16* nw = (head_idx < h_q) ? q_norm_w : k_norm_w;

    int pos = *cache_pos_dev;
    if (pos < 0) pos = 0;
    if (pos >= max_seq_len) pos = max_seq_len - 1;

    float rstd = 1.0f;
    if (nw != nullptr) {
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            sq += vec[d] * vec[d];
        }
        sq = warp_reduce_sum(sq);
        rstd = rsqrtf(sq / (float)head_dim + eps);
    }

    const int half = head_dim >> 1;
    const float* c_row = cos_table + (int64_t)pos * half;
    const float* s_row = sin_table + (int64_t)pos * half;
    for (int p = lane; p < half; p += 32) {
        float x0 = vec[p];
        float x1 = vec[half + p];
        if (nw != nullptr) {
            x0 = x0 * rstd * (__bfloat162float(nw[p]) + (add_one ? 1.0f : 0.0f));
            x1 = x1 * rstd * (__bfloat162float(nw[half + p]) + (add_one ? 1.0f : 0.0f));
        }
        const float cv = c_row[p];
        const float sv = s_row[p];
        dst[p] = __float2half_rn(x0 * cv - x1 * sv);
        dst[half + p] = __float2half_rn(x1 * cv + x0 * sv);
    }
}

// Eight FP16 values read as one.
struct alignas(16) HalfOctet {
    __half2 pair[4];
};

// A decode step's attention in one launch, from the FP32 queries, keys and values of the
// projection, `[h_q | h_k | h_k]` heads of `HD` elements: the per-head norms of a query and of
// its key and their rotation at `*cache_pos_dev` in FP32, the new key and value rounded to
// FP16 as the caches hold them and appended there, and the query over positions `0 ..= pos`.
// The scores, the softmax and the weighted sum of the values are FP32, as is the output.
//
// Grid: `dim3(h_q, slices)` blocks of 512 threads. A block takes `slice_len` positions of one
// query head, so that a long cache is read by many blocks at once, and leaves at
// `parts[head, slice]` its weighted sum of the values, the top score its weights are relative
// to and their sum. The block of a head that finishes last, which `done[head]` counts out,
// puts the head's slices together and writes `out`; `done` is zero before a launch and after
// it. The slice that holds `pos` reads the new key and value from shared memory, and the
// first query head of a key head appends them to the caches. A thread reads eight elements
// of four positions before it computes with any of them, so that the reads are on their way
// from memory together.
// Shared memory: `HD + 4096 + slice_len` floats, then `2 * HD` FP16 values.
template <int HD>
__global__ void __launch_bounds__(512) llm_decode_attn_f32_kernel(
    const float* __restrict__ qkv,
    __half* __restrict__ k_cache,
    __half* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const float* __restrict__ cos_table,
    const float* __restrict__ sin_table,
    const int32_t* __restrict__ cache_pos_dev,
    float* __restrict__ out,
    int32_t* __restrict__ done,
    float* __restrict__ parts,
    int max_kv_len,
    int slice_len,
    int h_q,
    int h_k,
    float eps,
    int add_one
) {
    constexpr int THREADS = 512;
    constexpr int OCTETS = HD / 8;
    // Positions read at once, `OCTETS` neighbouring lanes each, and at a time by a thread.
    constexpr int SLOTS = THREADS / OCTETS;
    constexpr int AHEAD = 4;
    constexpr int HALF = HD / 2;
    // A slice's partial output, then its top score and its sum of weights.
    constexpr int PART = HD + 8;
    extern __shared__ __align__(16) float s_attn[];
    // The query, normed and rotated; eight partial outputs per thread; a score, then a
    // weight, per position of the slice; the new key and value as the caches hold them.
    float* s_q = s_attn;
    float* s_o = s_q + HD;
    float* s_p = s_o + THREADS * 8;
    __half* s_k = reinterpret_cast<__half*>(s_p + slice_len);
    __half* s_v = s_k + HD;
    __shared__ float s_max[16];
    __shared__ float s_sum[16];
    __shared__ float s_scale[32];
    __shared__ float s_denom;
    __shared__ int s_last;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int head_q = (int)blockIdx.x;
    const int slice = (int)blockIdx.y;
    const int slices = (int)gridDim.y;
    const int groups = h_q / h_k;
    const int head_kv = head_q / groups;
    const int kv_width = h_k * HD;

    int pos = *cache_pos_dev;
    if (pos < 0) pos = 0;
    if (pos >= max_kv_len) pos = max_kv_len - 1;
    const int t_begin = slice * slice_len;
    if (t_begin > pos) return;
    const int t_last = min(pos, t_begin + slice_len - 1);
    const bool has_new = t_last == pos;
    const int active = pos / slice_len + 1;

    // Warp 0 takes the query and, in the slice of the new position, warp 1 the key and
    // warp 2 the value.
    if (warp == 0 || (warp == 1 && has_new)) {
        const float* vec = qkv + (int64_t)(warp == 0 ? head_q : h_q + head_kv) * HD;
        const __nv_bfloat16* nw = warp == 0 ? q_norm_w : k_norm_w;
        float rstd = 1.0f;
        if (nw != nullptr) {
            float sq = 0.0f;
            for (int d = lane; d < HD; d += 32) {
                sq += vec[d] * vec[d];
            }
            sq = warp_reduce_sum(sq);
            rstd = rsqrtf(sq / (float)HD + eps);
        }
        const float* c_row = cos_table + (int64_t)pos * HALF;
        const float* s_row = sin_table + (int64_t)pos * HALF;
        for (int p = lane; p < HALF; p += 32) {
            float x0 = vec[p];
            float x1 = vec[HALF + p];
            if (nw != nullptr) {
                x0 = x0 * rstd * (__bfloat162float(nw[p]) + (add_one ? 1.0f : 0.0f));
                x1 = x1 * rstd * (__bfloat162float(nw[HALF + p]) + (add_one ? 1.0f : 0.0f));
            }
            const float cv = c_row[p];
            const float sv = s_row[p];
            const float r0 = x0 * cv - x1 * sv;
            const float r1 = x1 * cv + x0 * sv;
            if (warp == 0) {
                s_q[p] = r0;
                s_q[HALF + p] = r1;
            } else {
                s_k[p] = __float2half_rn(r0);
                s_k[HALF + p] = __float2half_rn(r1);
            }
        }
    } else if (warp == 2 && has_new) {
        const float* vec = qkv + (int64_t)(h_q + h_k + head_kv) * HD;
        for (int d = lane; d < HD; d += 32) {
            s_v[d] = __float2half_rn(vec[d]);
        }
    }
    __syncthreads();

    if (has_new && head_q % groups == 0) {
        __half* kc = k_cache + (int64_t)pos * kv_width + (int64_t)head_kv * HD;
        __half* vc = v_cache + (int64_t)pos * kv_width + (int64_t)head_kv * HD;
        for (int d = tid; d < HD; d += THREADS) {
            kc[d] = s_k[d];
            vc[d] = s_v[d];
        }
    }

    // `OCTETS` neighbouring lanes take a position between them, eight elements each, so
    // that a warp reads whole keys; every thread makes the same number of rounds. A position
    // past the slice's last is read from shared memory and counts for nothing.
    const int octet = tid % OCTETS;
    const int slot = tid / OCTETS;
    const float scale = rsqrtf((float)HD);
    const float4 qa = *reinterpret_cast<const float4*>(s_q + octet * 8);
    const float4 qb = *reinterpret_cast<const float4*>(s_q + octet * 8 + 4);
    const __half* k_o = k_cache + (int64_t)head_kv * HD + octet * 8;
    const __half* k_new = s_k + octet * 8;
    float top = -3.0e38f;
    for (int t0 = t_begin; t0 <= t_last; t0 += AHEAD * SLOTS) {
        HalfOctet kk[AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            const int tu = t0 + slot + u * SLOTS;
            const __half* k_t = tu >= t_last && (tu > t_last || has_new)
                ? k_new
                : k_o + (int64_t)tu * kv_width;
            kk[u] = *reinterpret_cast<const HalfOctet*>(k_t);
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            const int tu = t0 + slot + u * SLOTS;
            const float2 k0 = __half22float2(kk[u].pair[0]);
            const float2 k1 = __half22float2(kk[u].pair[1]);
            const float2 k2 = __half22float2(kk[u].pair[2]);
            const float2 k3 = __half22float2(kk[u].pair[3]);
            float dot = (qa.x * k0.x + qa.y * k0.y) + (qa.z * k1.x + qa.w * k1.y)
                      + (qb.x * k2.x + qb.y * k2.y) + (qb.z * k3.x + qb.w * k3.y);
            #pragma unroll
            for (int off = OCTETS / 2; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            dot *= scale;
            if (tu <= t_last) {
                if (octet == 0) s_p[tu - t_begin] = dot;
                top = fmaxf(top, dot);
            }
        }
    }
    top = warp_reduce_max(top);
    if (lane == 0) s_max[warp] = top;
    __syncthreads();
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        top = fmaxf(top, s_max[w]);
    }
    float total = 0.0f;
    for (int i = tid; i <= t_last - t_begin; i += THREADS) {
        const float p = __expf(s_p[i] - top);
        s_p[i] = p;
        total += p;
    }
    total = warp_reduce_sum(total);
    if (lane == 0) s_sum[warp] = total;
    __syncthreads();
    total = 0.0f;
    #pragma unroll
    for (int w = 0; w < 16; ++w) {
        total += s_sum[w];
    }

    // A thread sums eight elements of the values over every `SLOTS`-th position.
    const __half* v_o = v_cache + (int64_t)head_kv * HD + octet * 8;
    const __half* v_new = s_v + octet * 8;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int t0 = t_begin; t0 <= t_last; t0 += AHEAD * SLOTS) {
        HalfOctet vv[AHEAD];
        float weight[AHEAD];
        #pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            const int tu = t0 + slot + u * SLOTS;
            weight[u] = tu <= t_last ? s_p[tu - t_begin] : 0.0f;
            const __half* v_t = tu >= t_last && (tu > t_last || has_new)
                ? v_new
                : v_o + (int64_t)tu * kv_width;
            vv[u] = *reinterpret_cast<const HalfOctet*>(v_t);
        }
        #pragma unroll
        for (int u = 0; u < AHEAD; ++u) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 v2 = __half22float2(vv[u].pair[j]);
                acc[2 * j] = fmaf(weight[u], v2.x, acc[2 * j]);
                acc[2 * j + 1] = fmaf(weight[u], v2.y, acc[2 * j + 1]);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        s_o[slot * HD + octet * 8 + j] = acc[j];
    }
    __syncthreads();
    float o = 0.0f;
    if (tid < HD) {
        for (int s = 0; s < SLOTS; ++s) {
            o += s_o[s * HD + tid];
        }
    }
    float* out_h = out + (int64_t)head_q * HD;
    if (active == 1) {
        if (tid < HD) out_h[tid] = o / total;
        return;
    }

    float* head_parts = parts + (int64_t)head_q * slices * PART;
    if (tid < HD) {
        float* part = head_parts + (int64_t)slice * PART;
        part[tid] = o;
        if (tid == 0) {
            part[HD] = top;
            part[HD + 1] = total;
        }
        __threadfence();
    }
    __syncthreads();
    if (tid == 0) {
        s_last = atomicAdd(done + head_q, 1) + 1 == active ? 1 : 0;
    }
    __syncthreads();
    if (s_last == 0) return;

    // Every slice of the head has left its part: put them on one scale, that of the
    // largest top score, and add them up. There are at most 32 slices, a lane each.
    if (warp == 0) {
        const bool mine = lane < active;
        const float m = mine ? head_parts[(int64_t)lane * PART + HD] : -3.0e38f;
        const float l = mine ? head_parts[(int64_t)lane * PART + HD + 1] : 0.0f;
        const float m_top = warp_reduce_max_all(m);
        const float w = mine ? __expf(m - m_top) : 0.0f;
        s_scale[lane] = w;
        const float denom = warp_reduce_sum(l * w);
        if (lane == 0) {
            s_denom = denom;
            done[head_q] = 0;
        }
    }
    __syncthreads();
    if (tid < HD) {
        float sum = 0.0f;
        for (int s = 0; s < active; ++s) {
            sum = fmaf(head_parts[(int64_t)s * PART + tid], s_scale[s], sum);
        }
        out_h[tid] = sum / s_denom;
    }
}

// Rows `token_ids[t]` of a BF16 `[vocab_size, dim]` table as FP32.
// Grid: `dim3(num_tokens, (dim + 255) / 256)`, Block: `256` threads.
__global__ void __launch_bounds__(256) llm_embed_gather_bf16_to_f32_kernel(
    const __nv_bfloat16* __restrict__ weight,
    const int32_t* __restrict__ token_ids,
    float* __restrict__ out,
    int vocab_size,
    int dim
) {
    const int t = (int)blockIdx.x;
    const int col = (int)blockIdx.y * 256 + threadIdx.x;
    if (col >= dim) return;
    int32_t tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    out[(int64_t)t * dim + col] = __bfloat162float(weight[(int64_t)tok * dim + col]);
}

} // namespace

extern "C" {

void dk_bf16_gemv_fused(
    const void* x_bf16,
    const void* rms_w_bf16,
    float rms_eps,
    const void* weight_bf16,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int N,
    int K,
    int act_mode,
    void* stream
) {
    if (N <= 0 || K <= 0) return;
    constexpr int WARPS = 8;
    const unsigned int blocks = (unsigned int)((N + WARPS - 1) / WARPS);
    const size_t smem_bytes = ((size_t)K * sizeof(__nv_bfloat16) + 15) & ~size_t(15);
    cudaStream_t cu_s = (cudaStream_t)stream;

    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel, auto tag) {
        (void)tag;
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, WARPS * 32, smem_bytes, cu_s>>>(
            (const __nv_bfloat16*)x_bf16,
            (const __nv_bfloat16*)rms_w_bf16,
            rms_eps,
            (const __nv_bfloat16*)weight_bf16,
            (const __nv_bfloat16*)bias_bf16,
            (const __nv_bfloat16*)residual_bf16,
            (__nv_bfloat16*)out_bf16,
            N,
            K
        );
    };

    if (act_mode == 1) {
        launch(bf16_gemv_fused_kernel<WARPS, 1>, (int)1);
    } else if (act_mode == 2) {
        launch(bf16_gemv_fused_kernel<WARPS, 2>, (int)2);
    } else if (act_mode == 3) {
        launch(bf16_gemv_fused_kernel<WARPS, 3>, (int)3);
    } else {
        launch(bf16_gemv_fused_kernel<WARPS, 0>, (int)0);
    }
}

void dk_llm_embed_gather_bf16(
    const void* weight,
    const float* w_scales,
    int w_scale_is_scalar,
    int is_int8,
    int convrot_group_size,
    const int32_t* token_ids_dev,
    void* out_bf16,
    int num_tokens,
    int vocab_size,
    int dim,
    void* stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    dim3 grid((unsigned int)num_tokens, (unsigned int)((dim + 255) / 256));
    llm_embed_gather_bf16_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        weight, w_scales, w_scale_is_scalar, is_int8, convrot_group_size,
        token_ids_dev, (__nv_bfloat16*)out_bf16, vocab_size, dim
    );
}

void dk_qk_rms_rope_decode_bf16(
    void* q_ptr,
    void* k_ptr,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const int32_t* cache_pos_dev,
    int h_q,
    int h_k,
    int head_dim,
    int max_seq_len,
    float eps,
    int add_one,
    void* stream
) {
    if (h_q + h_k <= 0) return;
    qk_rms_rope_decode_bf16_kernel<<<(unsigned int)(h_q + h_k), 32, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)q_ptr, (__nv_bfloat16*)k_ptr,
        (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
        cos_table, sin_table, cache_pos_dev, h_q, head_dim, max_seq_len, eps, add_one
    );
}

void dk_kv_cache_write_prefill_bf16(
    const void* k_src,
    const void* v_src,
    int64_t src_row_stride,
    void* k_cache,
    void* v_cache,
    int start_pos,
    int seq_len,
    int kv_width,
    void* stream
) {
    int64_t total = (int64_t)seq_len * kv_width;
    if (total <= 0) return;
    kv_cache_write_prefill_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)k_src, (const __nv_bfloat16*)v_src, src_row_stride,
        (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache, start_pos, seq_len, kv_width
    );
}

void dk_gqa_decode_fallback_bf16(
    const void* q,
    void* k_cache,
    void* v_cache,
    const void* k_new,
    const void* v_new,
    const int32_t* cache_pos_dev,
    void* out,
    int max_kv_len,
    int hq,
    int hkv,
    int head_dim,
    void* stream
) {
    if (hq <= 0 || head_dim <= 0) return;
    const size_t smem = 4 * (size_t)head_dim * sizeof(float);
    gqa_decode_fallback_kernel<__nv_bfloat16><<<(unsigned int)hq, 128, smem, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)q, (__nv_bfloat16*)k_cache, (__nv_bfloat16*)v_cache,
        (const __nv_bfloat16*)k_new, (const __nv_bfloat16*)v_new,
        cache_pos_dev, (__nv_bfloat16*)out, max_kv_len, hq, hkv, head_dim
    );
}

void dk_llm_sample_token_bf16(
    const void* logits_bf16,
    void* sampler_scratch_dev, // >= 256 * (sizeof(float) + sizeof(int32_t)) = 2048 bytes
    int32_t* cur_tok_dev,
    int32_t* gen_ids_dev,
    int32_t* step_idx_dev,
    int32_t* cache_pos_dev,
    uint64_t* rng_state_dev,
    int vocab_size,
    int max_steps,
    int do_sample,
    float temperature,
    int top_k,
    float top_p,
    void* stream
) {
    if (vocab_size <= 0) return;
    float* cand_vals = reinterpret_cast<float*>(sampler_scratch_dev);
    int32_t* cand_idxs = reinterpret_cast<int32_t*>(cand_vals + 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    llm_sample_stage1_kernel<__nv_bfloat16><<<64, 256, 0, cu_s>>>(
        (const __nv_bfloat16*)logits_bf16, cand_vals, cand_idxs, vocab_size
    );
    llm_sample_stage2_kernel<<<1, 256, 0, cu_s>>>(
        cand_vals, cand_idxs, cur_tok_dev, gen_ids_dev, step_idx_dev,
        cache_pos_dev, rng_state_dev, max_steps, do_sample, temperature, top_k, top_p
    );
}

// `dk_bf16_gemv_fused` over FP32 activations: `x` is FP32, or FP16 when `x_is_f16`.
void dk_gemv_fused_f32(
    const void* x,
    int x_is_f16,
    const void* rms_w_bf16,
    float rms_eps,
    const void* weight_bf16,
    const void* bias_bf16,
    const float* residual_f32,
    float* out_f32,
    int N,
    int K,
    int act_mode,
    void* stream
) {
    if (N <= 0 || K <= 0) return;
    constexpr int WARPS = 8;
    const unsigned int blocks = (unsigned int)((N + WARPS - 1) / WARPS);
    const size_t smem_bytes = ((size_t)K * sizeof(float) + 15) & ~size_t(15);
    cudaStream_t cu_s = (cudaStream_t)stream;

    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel, auto x_typed) {
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, WARPS * 32, smem_bytes, cu_s>>>(
            x_typed,
            (const __nv_bfloat16*)rms_w_bf16,
            rms_eps,
            (const __nv_bfloat16*)weight_bf16,
            (const __nv_bfloat16*)bias_bf16,
            residual_f32,
            out_f32,
            N,
            K
        );
    };
    if (x_is_f16) {
        const __half* xh = (const __half*)x;
        if (act_mode == 1) launch(gemv_fused_f32_kernel<WARPS, 1, __half>, xh);
        else if (act_mode == 2) launch(gemv_fused_f32_kernel<WARPS, 2, __half>, xh);
        else if (act_mode == 3) launch(gemv_fused_f32_kernel<WARPS, 3, __half>, xh);
        else launch(gemv_fused_f32_kernel<WARPS, 0, __half>, xh);
    } else {
        const float* xf = (const float*)x;
        if (act_mode == 1) launch(gemv_fused_f32_kernel<WARPS, 1, float>, xf);
        else if (act_mode == 2) launch(gemv_fused_f32_kernel<WARPS, 2, float>, xf);
        else if (act_mode == 3) launch(gemv_fused_f32_kernel<WARPS, 3, float>, xf);
        else launch(gemv_fused_f32_kernel<WARPS, 0, float>, xf);
    }
}

// `qkv` holds `h_q` query heads, `h_k` key heads and `h_k` value heads of FP32; `qkv_f16`
// receives them as FP16, the queries and keys normed and rotated at `*cache_pos_dev`.
void dk_qkv_rms_rope_decode_f32_to_f16(
    const float* qkv,
    void* qkv_f16,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const int32_t* cache_pos_dev,
    int h_q,
    int h_k,
    int head_dim,
    int max_seq_len,
    float eps,
    int add_one,
    void* stream
) {
    if (h_q + h_k <= 0) return;
    qkv_rms_rope_decode_f32_to_f16_kernel<<<(unsigned int)(h_q + 2 * h_k), 32, 0, (cudaStream_t)stream>>>(
        qkv, (__half*)qkv_f16, (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
        cos_table, sin_table, cache_pos_dev, h_q, h_k, head_dim, max_seq_len, eps, add_one
    );
}

// `dk_gqa_decode_fallback_bf16` with the queries, the caches, the new key and value and the
// output in FP16.
void dk_gqa_decode_fallback_f16(
    const void* q,
    void* k_cache,
    void* v_cache,
    const void* k_new,
    const void* v_new,
    const int32_t* cache_pos_dev,
    void* out,
    int max_kv_len,
    int hq,
    int hkv,
    int head_dim,
    void* stream
) {
    if (hq <= 0 || head_dim <= 0) return;
    const size_t smem = 4 * (size_t)head_dim * sizeof(float);
    gqa_decode_fallback_kernel<__half><<<(unsigned int)hq, 128, smem, (cudaStream_t)stream>>>(
        (const __half*)q, (__half*)k_cache, (__half*)v_cache,
        (const __half*)k_new, (const __half*)v_new,
        cache_pos_dev, (__half*)out, max_kv_len, hq, hkv, head_dim
    );
}

// Bytes at the start of `dk_llm_decode_attn_f32`'s scratch that count each query head's
// finished blocks. Matches `DK_LLM_DECODE_ATTN_COUNTER_BYTES` in `lib.rs`.
constexpr int64_t LLM_DECODE_ATTN_COUNTER_BYTES = 4096;

// A decode step's attention in one launch (`llm_decode_attn_f32_kernel`): `qkv` is the
// projection's FP32 `[h_q | h_k | h_k]` heads, the caches are FP16 `[max_kv_len, h_k * head_dim]`
// and `out` is FP32 `[h_q * head_dim]`. `scratch` holds what the blocks of a launch pass each
// other; its first `LLM_DECODE_ATTN_COUNTER_BYTES` bytes must be zero before the first
// launch, and each launch leaves them zero. Returns false, having launched nothing, for a
// head width, a cache or a scratch size the kernel does not take: a cache of more than 64
// rounds of positions is left to the kernels that split it further.
bool dk_llm_decode_attn_f32(
    const float* qkv,
    void* k_cache,
    void* v_cache,
    const void* q_norm_w,
    const void* k_norm_w,
    const float* cos_table,
    const float* sin_table,
    const int32_t* cache_pos_dev,
    float* out,
    void* scratch,
    int64_t scratch_bytes,
    int max_kv_len,
    int h_q,
    int h_k,
    int head_dim,
    float eps,
    int add_one,
    void* stream
) {
    if (h_q <= 0 || h_k <= 0 || (h_q % h_k) != 0 || max_kv_len <= 0 || cache_pos_dev == nullptr
        || scratch == nullptr || (int64_t)h_q * (int64_t)sizeof(int32_t) > LLM_DECODE_ATTN_COUNTER_BYTES) {
        return false;
    }
    if (head_dim != 64 && head_dim != 128 && head_dim != 256) {
        return false;
    }
    // The kernel reads sixteen bytes of a key or a value at a time.
    if ((reinterpret_cast<uintptr_t>(k_cache) & 15) != 0 || (reinterpret_cast<uintptr_t>(v_cache) & 15) != 0
        || (reinterpret_cast<uintptr_t>(scratch) & 15) != 0) {
        return false;
    }
    // A slice is as many positions as a block reads in one round, or the multiple of that
    // which makes 32 slices of the longest cache.
    const int round_len = 4 * (512 * 8 / head_dim);
    const int slice_len = round_len * ((max_kv_len + round_len * 32 - 1) / (round_len * 32));
    const int slices = (max_kv_len + slice_len - 1) / slice_len;
    // A block that makes many rounds is slower than the kernels that split a cache further.
    if (slice_len > 2 * round_len) {
        return false;
    }
    const int64_t counter_bytes = LLM_DECODE_ATTN_COUNTER_BYTES;
    const int64_t part_bytes = (int64_t)h_q * slices * (head_dim + 8) * (int64_t)sizeof(float);
    if (counter_bytes + part_bytes > scratch_bytes) {
        return false;
    }
    const size_t smem = ((size_t)head_dim + 4096 + (size_t)slice_len) * sizeof(float)
        + 2 * (size_t)head_dim * sizeof(__half);
    if (smem > 48 * 1024) {
        return false;
    }
    int32_t* done = reinterpret_cast<int32_t*>(scratch);
    float* parts = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(scratch) + counter_bytes);
    auto launch = [&](auto kernel) {
        kernel<<<dim3((unsigned int)h_q, (unsigned int)slices), 512, smem, (cudaStream_t)stream>>>(
            qkv, (__half*)k_cache, (__half*)v_cache,
            (const __nv_bfloat16*)q_norm_w, (const __nv_bfloat16*)k_norm_w,
            cos_table, sin_table, cache_pos_dev, out, done, parts,
            max_kv_len, slice_len, h_q, h_k, eps, add_one
        );
    };
    switch (head_dim) {
        case 64:  launch(llm_decode_attn_f32_kernel<64>); break;
        case 128: launch(llm_decode_attn_f32_kernel<128>); break;
        default:  launch(llm_decode_attn_f32_kernel<256>); break;
    }
    return true;
}

// `dk_llm_sample_token_bf16` over FP32 logits.
void dk_llm_sample_token_f32(
    const float* logits,
    void* sampler_scratch_dev,
    int32_t* cur_tok_dev,
    int32_t* gen_ids_dev,
    int32_t* step_idx_dev,
    int32_t* cache_pos_dev,
    uint64_t* rng_state_dev,
    int vocab_size,
    int max_steps,
    int do_sample,
    float temperature,
    int top_k,
    float top_p,
    void* stream
) {
    if (vocab_size <= 0) return;
    float* cand_vals = reinterpret_cast<float*>(sampler_scratch_dev);
    int32_t* cand_idxs = reinterpret_cast<int32_t*>(cand_vals + 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    llm_sample_stage1_kernel<float><<<64, 256, 0, cu_s>>>(logits, cand_vals, cand_idxs, vocab_size);
    llm_sample_stage2_kernel<<<1, 256, 0, cu_s>>>(
        cand_vals, cand_idxs, cur_tok_dev, gen_ids_dev, step_idx_dev,
        cache_pos_dev, rng_state_dev, max_steps, do_sample, temperature, top_k, top_p
    );
}

// Rows `token_ids_dev[t]` of a BF16 `[vocab_size, dim]` table into `out_f32` as FP32.
void dk_llm_embed_gather_bf16_table_f32(
    const void* weight_bf16,
    const int32_t* token_ids_dev,
    float* out_f32,
    int num_tokens,
    int vocab_size,
    int dim,
    void* stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    dim3 grid((unsigned int)num_tokens, (unsigned int)((dim + 255) / 256));
    llm_embed_gather_bf16_to_f32_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)weight_bf16, token_ids_dev, out_f32, vocab_size, dim
    );
}

} // extern "C"

// ============================================================================
// 9. Unified ComfyUI [B, S, D/2, 2, 2] RoPE + Flux/Wan AdaLN + ConvUNet/VAE/AnimateDiff
// ============================================================================

namespace {

__device__ __forceinline__ float gelu_exact_f(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

__device__ __forceinline__ float warp_allreduce_sum(float val) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, mask);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_512(float val, float* smem_16) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem_16[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 16) ? smem_16[lane] : 0.0f;
    if (wid == 0) val = warp_reduce_sum(val);
    if (threadIdx.x == 0) smem_16[0] = val;
    __syncthreads();
    float res = smem_16[0];
    __syncthreads();
    return res;
}

// Per-head RMSNorm(head_dim) + ComfyUI [freqs_b, S, rot_pairs, 2, 2] RoPE (1 warp per (row, head))
__global__ void rms_rope_2x2_per_head_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_b_stride,
    int64_t src_s_stride,
    const __nv_bfloat16* __restrict__ rms_w,
    const float* __restrict__ freqs_2x2,
    int freqs_b,
    int rot_pairs,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int s_count,
    int head_dim,
    float eps
) {
    int row = (int)blockIdx.x; // 0 .. b_count * s_count
    int h = (int)blockIdx.y;
    int lane = (int)threadIdx.x; // 0 .. 31

    int b = row / s_count;
    int s = row - b * s_count;
    const __nv_bfloat16* row_in = src + (int64_t)b * src_b_stride + (int64_t)s * src_s_stride + (int64_t)h * head_dim;
    __nv_bfloat16* row_out = dst + (int64_t)b * dst_b_stride + (int64_t)s * dst_s_stride + (int64_t)h * head_dim;

    float sum_sq = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        float v = to_f32(row_in[d]);
        sum_sq += v * v;
    }
    sum_sq = warp_allreduce_sum(sum_sq);
    float inv_rms = rsqrtf(sum_sq / (float)head_dim + eps);

    int pairs = head_dim >> 1;
    int fb = (freqs_b <= 1) ? 0 : (b % freqs_b);
    const float4* f_row = (freqs_2x2 != nullptr)
        ? (reinterpret_cast<const float4*>(freqs_2x2) + ((int64_t)fb * s_count + s) * rot_pairs)
        : nullptr;

    for (int p = lane; p < pairs; p += 32) {
        int d0 = p << 1;
        int d1 = d0 + 1;
        float x0 = to_f32(row_in[d0]) * inv_rms;
        float x1 = to_f32(row_in[d1]) * inv_rms;
        if (rms_w != nullptr) {
            x0 *= to_f32(rms_w[d0]);
            x1 *= to_f32(rms_w[d1]);
        }
        float y0 = x0;
        float y1 = x1;
        if (f_row != nullptr && p < rot_pairs) {
            float4 f = f_row[p];
            y0 = f.x * x0 + f.y * x1;
            y1 = f.z * x0 + f.w * x1;
        }
        row_out[d0] = from_f32<__nv_bfloat16>(y0);
        row_out[d1] = from_f32<__nv_bfloat16>(y1);
    }
}

// Full-inner RMSNorm(heads * head_dim) or no-norm + ComfyUI [freqs_b, S, rot_pairs, 2, 2] RoPE (256 threads per row)
__global__ void __launch_bounds__(256) rms_rope_2x2_full_or_none_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_b_stride,
    int64_t src_s_stride,
    const __nv_bfloat16* __restrict__ rms_w,
    const float* __restrict__ freqs_2x2,
    int freqs_b,
    int rot_pairs,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int s_count,
    int heads,
    int head_dim,
    int do_full_rms,
    float eps
) {
    __shared__ float smem_red[8];
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int b = row / s_count;
    int s = row - b * s_count;
    int dim = heads * head_dim;

    const __nv_bfloat16* row_in = src + (int64_t)b * src_b_stride + (int64_t)s * src_s_stride;
    __nv_bfloat16* row_out = dst + (int64_t)b * dst_b_stride + (int64_t)s * dst_s_stride;

    float inv_rms = 1.0f;
    if (do_full_rms != 0) {
        float sum_sq = 0.0f;
        for (int d = tid; d < dim; d += 256) {
            float v = to_f32(row_in[d]);
            sum_sq += v * v;
        }
        sum_sq = block_reduce_sum_256(sum_sq, smem_red);
        inv_rms = rsqrtf(sum_sq / (float)dim + eps);
    }

    int total_pairs = dim >> 1;
    int pairs_per_head = head_dim >> 1;
    int fb = (freqs_b <= 1) ? 0 : (b % freqs_b);
    const float4* f_row = (freqs_2x2 != nullptr)
        ? (reinterpret_cast<const float4*>(freqs_2x2) + ((int64_t)fb * s_count + s) * rot_pairs)
        : nullptr;

    for (int gp = tid; gp < total_pairs; gp += 256) {
        int d0 = gp << 1;
        int d1 = d0 + 1;
        int p = gp % pairs_per_head;
        float x0 = to_f32(row_in[d0]);
        float x1 = to_f32(row_in[d1]);
        if (do_full_rms != 0) {
            x0 *= inv_rms;
            x1 *= inv_rms;
            if (rms_w != nullptr) {
                x0 *= to_f32(rms_w[d0]);
                x1 *= to_f32(rms_w[d1]);
            }
        }
        float y0 = x0;
        float y1 = x1;
        if (f_row != nullptr && p < rot_pairs) {
            float4 f = f_row[p];
            y0 = f.x * x0 + f.y * x1;
            y1 = f.z * x0 + f.w * x1;
        }
        row_out[d0] = from_f32<__nv_bfloat16>(y0);
        row_out[d1] = from_f32<__nv_bfloat16>(y1);
    }
}

// Fused LayerNorm(dim, eps, optional affine) + AdaLN modulation `y = norm(x) * (1 + scale + base_scale) + (shift + base_shift)`
__global__ void __launch_bounds__(256) layernorm_adaln_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ norm_b,
    const __nv_bfloat16* __restrict__ shift,
    int64_t shift_b_stride,
    int64_t shift_s_stride,
    const __nv_bfloat16* __restrict__ scale,
    int64_t scale_b_stride,
    int64_t scale_s_stride,
    const __nv_bfloat16* __restrict__ base_shift,
    const __nv_bfloat16* __restrict__ base_scale,
    int mod_s,
    __nv_bfloat16* __restrict__ out,
    int s_count,
    int dim,
    float eps
) {
    __shared__ float smem_red[8];
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int b = row / s_count;
    int s = row - b * s_count;

    const __nv_bfloat16* x_row = x + (int64_t)row * dim;
    __nv_bfloat16* out_row = out + (int64_t)row * dim;
    int ms = (mod_s <= 1) ? 0 : (s % mod_s);
    const __nv_bfloat16* sh_row = (shift != nullptr) ? (shift + (int64_t)b * shift_b_stride + (int64_t)ms * shift_s_stride) : nullptr;
    const __nv_bfloat16* sc_row = (scale != nullptr) ? (scale + (int64_t)b * scale_b_stride + (int64_t)ms * scale_s_stride) : nullptr;
    const bool has_mod = (sh_row != nullptr) || (sc_row != nullptr) || (base_shift != nullptr) || (base_scale != nullptr);

    if (dim <= 8192 && (dim & 7) == 0 &&
        (((uintptr_t)x_row | (uintptr_t)out_row | (uintptr_t)norm_w | (uintptr_t)norm_b |
          (uintptr_t)sh_row | (uintptr_t)sc_row | (uintptr_t)base_shift | (uintptr_t)base_scale) & 15u) == 0u) {
        __shared__ uint4 smem_x[1024];
        const int dim_v8 = dim >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        uint4* ov = reinterpret_cast<uint4*>(out_row);
        const uint4* wv = norm_w ? reinterpret_cast<const uint4*>(norm_w) : nullptr;
        const uint4* bv = norm_b ? reinterpret_cast<const uint4*>(norm_b) : nullptr;
        const uint4* shv = sh_row ? reinterpret_cast<const uint4*>(sh_row) : nullptr;
        const uint4* scv = sc_row ? reinterpret_cast<const uint4*>(sc_row) : nullptr;
        const uint4* bshv = base_shift ? reinterpret_cast<const uint4*>(base_shift) : nullptr;
        const uint4* bscv = base_scale ? reinterpret_cast<const uint4*>(base_scale) : nullptr;

        float sum = 0.0f;
        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ux = xv[i];
            smem_x[i] = ux;
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum += to_f32(px[k]);
            }
        }
        float mean = block_reduce_sum_256(sum, smem_red) / (float)dim;

        float var_sum = 0.0f;
        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ux = smem_x[i];
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float d = to_f32(px[k]) - mean;
                var_sum += d * d;
            }
        }
        float inv_std = rsqrtf(block_reduce_sum_256(var_sum, smem_red) / (float)dim + eps);

        for (int i = tid; i < dim_v8; i += 256) {
            uint4 ux = smem_x[i];
            uint4 uw = wv ? wv[i] : make_uint4(0u, 0u, 0u, 0u);
            uint4 ub = bv ? bv[i] : make_uint4(0u, 0u, 0u, 0u);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            uint4 uo;
            __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
            if (!has_mod) {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float y = (to_f32(px[k]) - mean) * inv_std;
                    if (wv) y *= to_f32(pw[k]);
                    if (bv) y += to_f32(pb[k]);
                    po[k] = from_f32<__nv_bfloat16>(y);
                }
            } else {
                uint4 ush = shv ? shv[i] : make_uint4(0u, 0u, 0u, 0u);
                uint4 usc = scv ? scv[i] : make_uint4(0u, 0u, 0u, 0u);
                uint4 ubsh = bshv ? bshv[i] : make_uint4(0u, 0u, 0u, 0u);
                uint4 ubsc = bscv ? bscv[i] : make_uint4(0u, 0u, 0u, 0u);
                const __nv_bfloat16* psh = reinterpret_cast<const __nv_bfloat16*>(&ush);
                const __nv_bfloat16* psc = reinterpret_cast<const __nv_bfloat16*>(&usc);
                const __nv_bfloat16* pbsh = reinterpret_cast<const __nv_bfloat16*>(&ubsh);
                const __nv_bfloat16* pbsc = reinterpret_cast<const __nv_bfloat16*>(&ubsc);
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float y = (to_f32(px[k]) - mean) * inv_std;
                    if (wv) y *= to_f32(pw[k]);
                    if (bv) y += to_f32(pb[k]);
                    float sc_val = (scv ? to_f32(psc[k]) : 0.0f) + (bscv ? to_f32(pbsc[k]) : 0.0f);
                    float sh_val = (shv ? to_f32(psh[k]) : 0.0f) + (bshv ? to_f32(pbsh[k]) : 0.0f);
                    po[k] = from_f32<__nv_bfloat16>(fmaf(y, 1.0f + sc_val, sh_val));
                }
            }
            ov[i] = uo;
        }
        return;
    }

    float sum = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        sum += to_f32(x_row[c]);
    }
    float mean = block_reduce_sum_256(sum, smem_red) / (float)dim;

    float var_sum = 0.0f;
    for (int c = tid; c < dim; c += 256) {
        float diff = to_f32(x_row[c]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrtf(block_reduce_sum_256(var_sum, smem_red) / (float)dim + eps);

    for (int c = tid; c < dim; c += 256) {
        float y = (to_f32(x_row[c]) - mean) * inv_std;
        if (norm_w != nullptr) {
            y *= to_f32(norm_w[c]);
        }
        if (norm_b != nullptr) {
            y += to_f32(norm_b[c]);
        }
        if (has_mod) {
            float sc = ((sc_row != nullptr) ? to_f32(sc_row[c]) : 0.0f)
                     + ((base_scale != nullptr) ? to_f32(base_scale[c]) : 0.0f);
            float sh = ((sh_row != nullptr) ? to_f32(sh_row[c]) : 0.0f)
                     + ((base_shift != nullptr) ? to_f32(base_shift[c]) : 0.0f);
            y = fmaf(y, 1.0f + sc, sh);
        }
        out_row[c] = from_f32<__nv_bfloat16>(y);
    }
}

__global__ void gated_residual_adaln_vec8_bf16_kernel(
    uint4* __restrict__ x_v8,
    const __nv_bfloat16* __restrict__ branch,
    int64_t branch_b_stride,
    int64_t branch_s_stride,
    const __nv_bfloat16* __restrict__ gate,
    int64_t gate_b_stride,
    int64_t gate_s_stride,
    const uint4* __restrict__ base_gate_v8,
    int mod_s,
    int s_count,
    int dim_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int cv = (int)(vid % dim_v8);
    int row = (int)(vid / dim_v8);
    int b = row / s_count;
    int s = row - b * s_count;
    int ms = (mod_s <= 1) ? 0 : (s % mod_s);

    uint4 ux = x_v8[vid];
    uint4 ubr = *reinterpret_cast<const uint4*>(branch + (int64_t)b * branch_b_stride + (int64_t)s * branch_s_stride + cv * 8);
    uint4 ug = gate ? *reinterpret_cast<const uint4*>(gate + (int64_t)b * gate_b_stride + (int64_t)ms * gate_s_stride + cv * 8) : make_uint4(0u, 0u, 0u, 0u);
    uint4 ubg = base_gate_v8 ? base_gate_v8[cv] : make_uint4(0u, 0u, 0u, 0u);

    __nv_bfloat16* px = reinterpret_cast<__nv_bfloat16*>(&ux);
    const __nv_bfloat16* pbr = reinterpret_cast<const __nv_bfloat16*>(&ubr);
    const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&ug);
    const __nv_bfloat16* pbg = reinterpret_cast<const __nv_bfloat16*>(&ubg);
    const bool has_g = (gate != nullptr) || (base_gate_v8 != nullptr);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float g_val = has_g ? ((gate ? to_f32(pg[k]) : 0.0f) + (base_gate_v8 ? to_f32(pbg[k]) : 0.0f)) : 1.0f;
        px[k] = from_f32<__nv_bfloat16>(fmaf(to_f32(pbr[k]), g_val, to_f32(px[k])));
    }
    x_v8[vid] = ux;
}

__global__ void flux_mlp_act_strided_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_row_stride,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_row_stride,
    int mlp_hidden_dim,
    int dim_v8,
    int act_type,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int64_t r = vid / dim_v8;
    int c = (int)(vid - r * dim_v8) * 8;
    const __nv_bfloat16* s_row = src + r * src_row_stride;
    uint4 u1 = *reinterpret_cast<const uint4*>(s_row + c);
    const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
    uint4 uo;
    __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
    if (act_type == 1 || act_type == 2) {
        uint4 u2 = *reinterpret_cast<const uint4*>(s_row + mlp_hidden_dim + c);
        const __nv_bfloat16* p2 = reinterpret_cast<const __nv_bfloat16*>(&u2);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float x1 = to_f32(p1[k]);
            float x2 = to_f32(p2[k]);
            po[k] = from_f32<__nv_bfloat16>((act_type == 1) ? (silu_f(x1) * x2) : (silu_f(x2) * x1));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            po[k] = from_f32<__nv_bfloat16>(gelu_tanh_f(to_f32(p1[k])));
        }
    }
    *reinterpret_cast<uint4*>(dst + r * dst_row_stride + c) = uo;
}

// Fused gated residual `x[b, s, c] += branch[b, s, c] * (gate[b, ms, c] + base_gate[c])`
__global__ void gated_residual_adaln_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    int64_t branch_b_stride,
    int64_t branch_s_stride,
    const __nv_bfloat16* __restrict__ gate,
    int64_t gate_b_stride,
    int64_t gate_s_stride,
    const __nv_bfloat16* __restrict__ base_gate,
    int mod_s,
    int b_count,
    int s_count,
    int dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_count * s_count * dim;
    if (idx >= total) return;

    int c = (int)(idx % dim);
    int64_t row = idx / dim;
    int b = (int)(row / s_count);
    int s = (int)(row - (int64_t)b * s_count);
    int ms = (mod_s <= 1) ? 0 : (s % mod_s);

    float br = to_f32(branch[(int64_t)b * branch_b_stride + (int64_t)s * branch_s_stride + c]);
    float g = 1.0f;
    if (gate != nullptr || base_gate != nullptr) {
        g = ((gate != nullptr) ? to_f32(gate[(int64_t)b * gate_b_stride + (int64_t)ms * gate_s_stride + c]) : 0.0f)
          + ((base_gate != nullptr) ? to_f32(base_gate[c]) : 0.0f);
    }
    x[idx] = from_f32<__nv_bfloat16>(fmaf(br, g, to_f32(x[idx])));
}

// Strided Flux SingleStreamBlock MLP activation writing directly into `cat_buf[:, D .. D + mlp_hidden_dim]`
__global__ void flux_mlp_act_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_row_stride,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_row_stride,
    int64_t rows,
    int mlp_hidden_dim,
    int act_type
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * mlp_hidden_dim;
    if (idx >= total) return;

    int64_t r = idx / mlp_hidden_dim;
    int c = (int)(idx - r * mlp_hidden_dim);
    const __nv_bfloat16* s_row = src + r * src_row_stride;
    float y;
    if (act_type == 1) {
        // SiLUActivation (Flux.2): x1, x2 = x.chunk(2, dim=-1); silu(x1) * x2
        float x1 = to_f32(s_row[c]);
        float x2 = to_f32(s_row[c + mlp_hidden_dim]);
        y = silu_f(x1) * x2;
    } else if (act_type == 2) {
        // YakMLP: silu(x2) * x1
        float x1 = to_f32(s_row[c]);
        float x2 = to_f32(s_row[c + mlp_hidden_dim]);
        y = silu_f(x2) * x1;
    } else {
        // GELU(approximate="tanh") (Flux.1)
        y = gelu_tanh_f(to_f32(s_row[c]));
    }
    dst[r * dst_row_stride + c] = from_f32<__nv_bfloat16>(y);
}

// Strided 2D/3D BF16 copy `[b_count, s_count, cols]` for zero-alloc joint-attention scatter/gather
__global__ void copy_2d_strided_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_b_stride,
    int64_t src_s_stride,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int s_count,
    int cols_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int cv = (int)(vid % cols_v8);
    int64_t row = vid / cols_v8;
    int b = (int)(row / s_count);
    int s = (int)(row - (int64_t)b * s_count);
    *reinterpret_cast<uint4*>(dst + (int64_t)b * dst_b_stride + (int64_t)s * dst_s_stride + cv * 8) =
        *reinterpret_cast<const uint4*>(src + (int64_t)b * src_b_stride + (int64_t)s * src_s_stride + cv * 8);
}

__global__ void copy_2d_strided_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_b_stride,
    int64_t src_s_stride,
    __nv_bfloat16* __restrict__ dst,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int b_count,
    int s_count,
    int cols
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_count * s_count * cols;
    if (idx >= total) return;
    int c = (int)(idx % cols);
    int64_t row = idx / cols;
    int b = (int)(row / s_count);
    int s = (int)(row - (int64_t)b * s_count);
    dst[(int64_t)b * dst_b_stride + (int64_t)s * dst_s_stride + c] =
        src[(int64_t)b * src_b_stride + (int64_t)s * src_s_stride + c];
}

// Boundary NCHW -> NHWC BF16
template <typename SrcT>
__global__ void nchw_to_nhwc_bf16_kernel(
    const SrcT* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n,
    int c,
    int hw
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n * hw * c;
    if (idx >= total) return;
    int ch = (int)(idx % c);
    int64_t rem = idx / c;
    int sp = (int)(rem % hw);
    int b = (int)(rem / hw);
    dst[idx] = from_f32<__nv_bfloat16>(to_f32<SrcT>(src[((int64_t)b * c + ch) * hw + sp]));
}

// Boundary NHWC BF16 -> NCHW (F32/BF16/F16)
template <typename DstT>
__global__ void nhwc_bf16_to_nchw_kernel(
    const __nv_bfloat16* __restrict__ src,
    DstT* __restrict__ dst,
    int n,
    int c,
    int hw
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n * c * hw;
    if (idx >= total) return;
    int sp = (int)(idx % hw);
    int64_t rem = idx / hw;
    int ch = (int)(rem % c);
    int b = (int)(rem / c);
    dst[idx] = from_f32<DstT>(to_f32(src[((int64_t)b * hw + sp) * c + ch]));
}

// NHWC GroupNorm(num_groups, eps) + optional SiLU (2-HBM-pass FP64-accumulated mean/var + FP32 affine weight/bias)
template <int BLOCK_THREADS>
__device__ __forceinline__ double block_reduce_sum_double(double val, double* smem_16) {
    constexpr int NUM_WARPS = BLOCK_THREADS >> 5;
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) smem_16[wid] = val;
    __syncthreads();
    val = (threadIdx.x < NUM_WARPS) ? smem_16[lane] : 0.0;
    if (wid == 0) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffffu, val, offset);
        }
        if (threadIdx.x == 0) smem_16[0] = val;
    }
    __syncthreads();
    double res = smem_16[0];
    __syncthreads();
    return res;
}

// The three steps of the vectorized group normalization, each written once so that a group
// summed a run of positions at a time is normalized with the arithmetic of a group summed
// whole.

// Adds one pair of values to a thread's sums.
__device__ __forceinline__ void groupnorm_add_pair(__nv_bfloat162 v2, double& local_sum, double& local_sq) {
    float v0 = __bfloat162float(v2.x);
    float v1 = __bfloat162float(v2.y);
    local_sum += (double)(v0 + v1);
    local_sq += (double)(v0 * v0 + v1 * v1);
}

// A group's mean and inverse deviation from its threads' sums.
template <int BLOCK_THREADS>
__device__ __forceinline__ void groupnorm_mean_inv_std(
    double local_sum,
    double local_sq,
    int64_t group_elems,
    float eps,
    double* smem_red_d,
    float& mean,
    float& inv_std
) {
    double mean_d = block_reduce_sum_double<BLOCK_THREADS>(local_sum, smem_red_d) / (double)group_elems;
    double sq_d = block_reduce_sum_double<BLOCK_THREADS>(local_sq, smem_red_d) / (double)group_elems;
    mean = (float)mean_d;
    float var = (float)fmax(0.0, sq_d - mean_d * mean_d);
    inv_std = rsqrtf(var + eps);
}

// One pair of values normalized; `ch0` is the channel of the first.
__device__ __forceinline__ __nv_bfloat162 groupnorm_silu_pair(
    __nv_bfloat162 v2,
    float mean,
    float inv_std,
    const float* w_f32,
    const float* b_f32,
    int ch0,
    int apply_silu
) {
    float y0 = (__bfloat162float(v2.x) - mean) * inv_std;
    float y1 = (__bfloat162float(v2.y) - mean) * inv_std;
    if (w_f32 != nullptr) { y0 *= w_f32[ch0]; y1 *= w_f32[ch0 + 1]; }
    if (b_f32 != nullptr) { y0 += b_f32[ch0]; y1 += b_f32[ch0 + 1]; }
    if (apply_silu != 0) { y0 = silu_f(y0); y1 = silu_f(y1); }
    return __floats2bfloat162_rn(y0, y1);
}

// Normalizes the group of this thread block. Every thread finishes its sums before any
// thread writes, each element is read once and then written at its own index, and a block
// touches only its own group's channels, so `out` may be `x`.
template <int BLOCK_THREADS>
__device__ __forceinline__ void groupnorm_silu_nhwc_bf16_group(
    const __nv_bfloat16* x,
    const float* w_f32,
    const float* b_f32,
    __nv_bfloat16* out,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu,
    double* smem_red_d
) {
    int ng = (int)blockIdx.x; // 0 .. n * num_groups
    int b = ng / num_groups;
    int g = ng - b * num_groups;
    int tid = (int)threadIdx.x;

    int c_per_g = c / num_groups;
    int c_start = g * c_per_g;
    int64_t group_elems = (int64_t)hw * c_per_g;
    const __nv_bfloat16* x_b = x + (int64_t)b * hw * c + c_start;
    __nv_bfloat16* out_b = out + (int64_t)b * hw * c + c_start;

    // Fast 2-HBM-pass vectorized `__nv_bfloat162` path with FP64 reduction (zero 64-bit integer divisions and zero cancellation)
    if ((c_per_g & 1) == 0 && (c & 1) == 0 && (((uintptr_t)x_b | (uintptr_t)out_b) & 3u) == 0u &&
        (int64_t)hw * (c_per_g >> 1) < 2147483647LL) {
        const int c_per_g2 = c_per_g >> 1;
        const int c2 = c >> 1;
        const int group_pairs = hw * c_per_g2;
        const __nv_bfloat162* x_b2 = reinterpret_cast<const __nv_bfloat162*>(x_b);
        __nv_bfloat162* out_b2 = reinterpret_cast<__nv_bfloat162*>(out_b);

        double local_sum = 0.0;
        double local_sq = 0.0;
        if (hw >= BLOCK_THREADS) {
            for (int sp = tid; sp < hw; sp += BLOCK_THREADS) {
                const __nv_bfloat162* xr = x_b2 + (int64_t)sp * c2;
                for (int gc2 = 0; gc2 < c_per_g2; ++gc2) {
                    groupnorm_add_pair(xr[gc2], local_sum, local_sq);
                }
            }
        } else {
            for (int idx2 = tid; idx2 < group_pairs; idx2 += BLOCK_THREADS) {
                int sp = idx2 / c_per_g2;
                int gc2 = idx2 - sp * c_per_g2;
                groupnorm_add_pair(x_b2[(int64_t)sp * c2 + gc2], local_sum, local_sq);
            }
        }

        float mean, inv_std;
        groupnorm_mean_inv_std<BLOCK_THREADS>(local_sum, local_sq, group_elems, eps, smem_red_d, mean, inv_std);

        if (hw >= BLOCK_THREADS) {
            for (int sp = tid; sp < hw; sp += BLOCK_THREADS) {
                const __nv_bfloat162* xr = x_b2 + (int64_t)sp * c2;
                __nv_bfloat162* orow = out_b2 + (int64_t)sp * c2;
                for (int gc2 = 0; gc2 < c_per_g2; ++gc2) {
                    orow[gc2] = groupnorm_silu_pair(
                        xr[gc2], mean, inv_std, w_f32, b_f32, c_start + (gc2 << 1), apply_silu);
                }
            }
        } else {
            for (int idx2 = tid; idx2 < group_pairs; idx2 += BLOCK_THREADS) {
                int sp = idx2 / c_per_g2;
                int gc2 = idx2 - sp * c_per_g2;
                out_b2[(int64_t)sp * c2 + gc2] = groupnorm_silu_pair(
                    x_b2[(int64_t)sp * c2 + gc2], mean, inv_std, w_f32, b_f32, c_start + (gc2 << 1), apply_silu);
            }
        }
        return;
    }

    double local_sum = 0.0;
    double local_sq = 0.0;
    for (int64_t i = tid; i < group_elems; i += BLOCK_THREADS) {
        int64_t sp = i / c_per_g;
        int gc = (int)(i - sp * c_per_g);
        float v = to_f32(x_b[sp * c + gc]);
        local_sum += (double)v;
        local_sq += (double)(v * v);
    }

    double mean_d = block_reduce_sum_double<BLOCK_THREADS>(local_sum, smem_red_d) / (double)group_elems;
    double sq_d = block_reduce_sum_double<BLOCK_THREADS>(local_sq, smem_red_d) / (double)group_elems;
    float mean = (float)mean_d;
    float var = (float)fmax(0.0, sq_d - mean_d * mean_d);
    float inv_std = rsqrtf(var + eps);

    for (int64_t i = tid; i < group_elems; i += BLOCK_THREADS) {
        int64_t sp = i / c_per_g;
        int gc = (int)(i - sp * c_per_g);
        int ch = c_start + gc;
        float v = (to_f32(x_b[sp * c + gc]) - mean) * inv_std;
        if (w_f32 != nullptr) v *= w_f32[ch];
        if (b_f32 != nullptr) v += b_f32[ch];
        if (apply_silu != 0) v = silu_f(v);
        out_b[sp * c + gc] = from_f32<__nv_bfloat16>(v);
    }
}

template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) groupnorm_silu_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    __nv_bfloat16* __restrict__ out,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu
) {
    __shared__ double smem_red_d[16];
    groupnorm_silu_nhwc_bf16_group<BLOCK_THREADS>(x, w_f32, b_f32, out, hw, c, num_groups, eps, apply_silu, smem_red_d);
}

// The same normalization written over its input.
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) groupnorm_silu_nhwc_bf16_inplace_kernel(
    __nv_bfloat16* x,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu
) {
    __shared__ double smem_red_d[16];
    groupnorm_silu_nhwc_bf16_group<BLOCK_THREADS>(x, w_f32, b_f32, x, hw, c, num_groups, eps, apply_silu, smem_red_d);
}

// The sums of the vectorized group normalization of one image, taken a run of positions at
// a time. `sums` holds `[num_groups][BLOCK_THREADS][2]` doubles: the sum and the sum of
// squares each thread of each group has so far. A thread adds the positions it adds when
// the image is summed whole, in the same order, so runs given in order from position 0
// leave it the sums it has there. `rows` holds positions `sp_begin` to `sp_begin + sp_count`.
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) groupnorm_rows_sums_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ rows,
    double* __restrict__ sums,
    int sp_begin,
    int sp_count,
    int c,
    int num_groups
) {
    int g = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int c_per_g = c / num_groups;
    const int c_per_g2 = c_per_g >> 1;
    const int c2 = c >> 1;
    const __nv_bfloat162* x_b2 = reinterpret_cast<const __nv_bfloat162*>(rows + g * c_per_g);
    double* mine = sums + ((int64_t)g * BLOCK_THREADS + tid) * 2;
    double local_sum = sp_begin == 0 ? 0.0 : mine[0];
    double local_sq = sp_begin == 0 ? 0.0 : mine[1];
    // The first position of the run among those this thread adds: `tid`, `tid +
    // BLOCK_THREADS`, and so on, counted from the image's first.
    int first = (tid - sp_begin % BLOCK_THREADS + BLOCK_THREADS) % BLOCK_THREADS;
    for (int sp = first; sp < sp_count; sp += BLOCK_THREADS) {
        const __nv_bfloat162* xr = x_b2 + (int64_t)sp * c2;
        for (int gc2 = 0; gc2 < c_per_g2; ++gc2) {
            groupnorm_add_pair(xr[gc2], local_sum, local_sq);
        }
    }
    mine[0] = local_sum;
    mine[1] = local_sq;
}

// Normalizes `sp_count` positions of one image of `hw` positions over themselves, from the
// sums `groupnorm_rows_sums_nhwc_bf16_kernel` leaves once every position has been added.
template <int BLOCK_THREADS>
__global__ void __launch_bounds__(BLOCK_THREADS) groupnorm_silu_rows_nhwc_bf16_kernel(
    __nv_bfloat16* rows,
    const double* __restrict__ sums,
    const float* __restrict__ w_f32,
    const float* __restrict__ b_f32,
    int sp_count,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu
) {
    __shared__ double smem_red_d[16];
    int g = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int c_per_g = c / num_groups;
    int c_start = g * c_per_g;
    const int c_per_g2 = c_per_g >> 1;
    const int c2 = c >> 1;
    int64_t group_elems = (int64_t)hw * c_per_g;
    const double* mine = sums + ((int64_t)g * BLOCK_THREADS + tid) * 2;
    float mean, inv_std;
    groupnorm_mean_inv_std<BLOCK_THREADS>(mine[0], mine[1], group_elems, eps, smem_red_d, mean, inv_std);
    __nv_bfloat162* x_b2 = reinterpret_cast<__nv_bfloat162*>(rows + c_start);
    for (int sp = tid; sp < sp_count; sp += BLOCK_THREADS) {
        __nv_bfloat162* xr = x_b2 + (int64_t)sp * c2;
        for (int gc2 = 0; gc2 < c_per_g2; ++gc2) {
            xr[gc2] = groupnorm_silu_pair(
                xr[gc2], mean, inv_std, w_f32, b_f32, c_start + (gc2 << 1), apply_silu);
        }
    }
}

// NHWC 2D im2col (`x`: [N, H_in, W_in, C_in] -> `col`: [row_count, kH * kW * C_in] starting at `row_offset`)
// Vectorized 128-bit `uint4` (8 BF16 elements) fast path when `c_in % 8 == 0`.
__global__ void im2col_2d_nhwc_bf16_vec8_kernel(
    const uint4* __restrict__ x_v8,
    uint4* __restrict__ col_v8,
    int64_t row_offset,
    int64_t row_count,
    int h_in,
    int w_in,
    int c_v8,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int k_area = kh * kw;
    int col_width_v8 = k_area * c_v8;
    int64_t total = row_count * col_width_v8;
    if (idx >= total) return;

    int cv = (int)(idx % c_v8);
    int64_t rem1 = idx / c_v8;
    int k_idx = (int)(rem1 % k_area);
    int64_t out_pix = row_offset + (rem1 / k_area);

    int ow = (int)(out_pix % w_out);
    int64_t rem2 = out_pix / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);

    int r = k_idx / kw;
    int s = k_idx - r * kw;
    int ih = oh * stride_h - pad_top + r;
    int iw = ow * stride_w - pad_left + s;

    uint4 val = make_uint4(0u, 0u, 0u, 0u);
    if ((unsigned)ih < (unsigned)h_in && (unsigned)iw < (unsigned)w_in) {
        int64_t in_off = (((int64_t)b * h_in + ih) * w_in + iw) * c_v8 + cv;
        val = x_v8[in_off];
    }
    col_v8[idx] = val;
}

__global__ void im2col_2d_nhwc_bf16_scalar_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ col,
    int64_t row_offset,
    int64_t row_count,
    int h_in,
    int w_in,
    int c_in,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int k_area = kh * kw;
    int col_width = k_area * c_in;
    int64_t total = row_count * col_width;
    if (idx >= total) return;

    int ch = (int)(idx % c_in);
    int64_t rem1 = idx / c_in;
    int k_idx = (int)(rem1 % k_area);
    int64_t out_pix = row_offset + (rem1 / k_area);

    int ow = (int)(out_pix % w_out);
    int64_t rem2 = out_pix / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);

    int r = k_idx / kw;
    int s = k_idx - r * kw;
    int ih = oh * stride_h - pad_top + r;
    int iw = ow * stride_w - pad_left + s;

    __nv_bfloat16 val = from_f32<__nv_bfloat16>(0.0f);
    if ((unsigned)ih < (unsigned)h_in && (unsigned)iw < (unsigned)w_in) {
        val = x[(((int64_t)b * h_in + ih) * w_in + iw) * c_in + ch];
    }
    col[idx] = val;
}

__global__ void bias_add_residual_vec8_bf16_kernel(
    uint4* __restrict__ y_v8,
    const float* __restrict__ bias_f32,
    const uint4* __restrict__ resid_v8,
    int64_t total_v8,
    int cols_v8,
    float resid_scale
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int c0 = (int)(vid % cols_v8) * 8;
    uint4 uy = y_v8[vid];
    uint4 ur = resid_v8 ? resid_v8[vid] : make_uint4(0u, 0u, 0u, 0u);
    __nv_bfloat16* py = reinterpret_cast<__nv_bfloat16*>(&uy);
    const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(&ur);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = to_f32(py[k]);
        if (bias_f32 != nullptr) v += bias_f32[c0 + k];
        if (resid_v8 != nullptr) v = fmaf(resid_scale, to_f32(pr[k]), v);
        py[k] = from_f32<__nv_bfloat16>(v);
    }
    y_v8[vid] = uy;
}

__global__ void add_emb_nhwc_vec8_bf16_kernel(
    uint4* __restrict__ h_v8,
    const __nv_bfloat16* __restrict__ emb,
    int n,
    int n_emb,
    int hw,
    int c,
    int c_v8,
    int is_scale_shift,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int cv = (int)(vid % c_v8);
    int b = (int)((vid / c_v8) / hw);
    int eb = (n_emb <= 1) ? 0 : ((n_emb == n) ? b : ((b * n_emb) / n));
    int ch0 = cv * 8;

    uint4 uh = h_v8[vid];
    __nv_bfloat16* ph = reinterpret_cast<__nv_bfloat16*>(&uh);
    if (is_scale_shift != 0) {
        uint4 usc = *reinterpret_cast<const uint4*>(emb + (int64_t)eb * (2 * c) + ch0);
        uint4 ush = *reinterpret_cast<const uint4*>(emb + (int64_t)eb * (2 * c) + c + ch0);
        const __nv_bfloat16* psc = reinterpret_cast<const __nv_bfloat16*>(&usc);
        const __nv_bfloat16* psh = reinterpret_cast<const __nv_bfloat16*>(&ush);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ph[k] = from_f32<__nv_bfloat16>(silu_f(fmaf(to_f32(ph[k]), 1.0f + to_f32(psc[k]), to_f32(psh[k]))));
        }
    } else {
        uint4 ue = *reinterpret_cast<const uint4*>(emb + (int64_t)eb * c + ch0);
        const __nv_bfloat16* pe = reinterpret_cast<const __nv_bfloat16*>(&ue);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ph[k] = from_f32<__nv_bfloat16>(to_f32(ph[k]) + to_f32(pe[k]));
        }
    }
    h_v8[vid] = uh;
}

__global__ void geglu_vec8_bf16_kernel(
    const uint4* __restrict__ proj_v8,
    uint4* __restrict__ out_v8,
    int64_t total_v8,
    int dim_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int64_t r = vid / dim_v8;
    int cv = (int)(vid - r * dim_v8);
    const uint4* p_row = proj_v8 + r * (2 * dim_v8);
    uint4 ux = p_row[cv];
    uint4 ug = p_row[dim_v8 + cv];
    const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
    const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&ug);
    uint4 uo;
    __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        po[k] = from_f32<__nv_bfloat16>(to_f32(px[k]) * gelu_exact_f(to_f32(pg[k])));
    }
    out_v8[vid] = uo;
}

// Fused conv/linear bias + scaled residual add: `y[r, c] = y[r, c] + bias[c] + resid_scale * resid[r, c]`
__global__ void bias_add_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ y,
    const float* __restrict__ bias_f32,
    const __nv_bfloat16* __restrict__ resid,
    int64_t rows,
    int cols,
    float resid_scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * cols;
    if (idx >= total) return;
    int c = (int)(idx % cols);
    float v = to_f32(y[idx]);
    if (bias_f32 != nullptr) v += bias_f32[c];
    if (resid != nullptr) v = fmaf(resid_scale, to_f32(resid[idx]), v);
    y[idx] = from_f32<__nv_bfloat16>(v);
}

// Broadcast timestep/ADM embedding `[n_emb, C]` (or `[n_emb, 2*C]` if `is_scale_shift != 0`) into NHWC `[n, hw, c]`
__global__ void add_emb_nhwc_bf16_kernel(
    __nv_bfloat16* __restrict__ h,
    const __nv_bfloat16* __restrict__ emb,
    int n,
    int n_emb,
    int hw,
    int c,
    int is_scale_shift
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)n * hw * c;
    if (idx >= total) return;

    int ch = (int)(idx % c);
    int b = (int)((idx / c) / hw);
    int eb = (n_emb <= 1) ? 0 : ((n_emb == n) ? b : ((b * n_emb) / n));

    float hv = to_f32(h[idx]);
    if (is_scale_shift != 0) {
        float sc = to_f32(emb[(int64_t)eb * (2 * c) + ch]);
        float sh = to_f32(emb[(int64_t)eb * (2 * c) + c + ch]);
        h[idx] = from_f32<__nv_bfloat16>(silu_f(fmaf(hv, 1.0f + sc, sh)));
    } else {
        float ev = to_f32(emb[(int64_t)eb * c + ch]);
        h[idx] = from_f32<__nv_bfloat16>(hv + ev);
    }
}

// 2x Nearest-Neighbor Spatial Upsample in NHWC: `[n, h_in, w_in, c] -> [n, 2*h_in, 2*w_in, c]`
__global__ void upsample2x_nearest_nhwc_vec8_bf16_kernel(
    const uint4* __restrict__ src_v8,
    uint4* __restrict__ dst_v8,
    int h_in,
    int w_in,
    int c_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int h_out = h_in << 1;
    int w_out = w_in << 1;
    int cv = (int)(vid % c_v8);
    int64_t rem1 = vid / c_v8;
    int ow = (int)(rem1 % w_out);
    int64_t rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);
    dst_v8[vid] = src_v8[(((int64_t)b * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c_v8 + cv];
}

__global__ void upsample2x_nearest_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n,
    int h_in,
    int w_in,
    int c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = h_in * 2;
    int w_out = w_in * 2;
    int64_t total = (int64_t)n * h_out * w_out * c;
    if (idx >= total) return;

    int ch = (int)(idx % c);
    int64_t rem1 = idx / c;
    int ow = (int)(rem1 % w_out);
    int64_t rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);

    dst[idx] = src[(((int64_t)b * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c + ch];
}

// 2x Average-Pool Spatial Downsample in NHWC: `[n, h_in, w_in, c] -> [n, h_in/2, w_in/2, c]`
__global__ void avgpool2x_nhwc_vec8_bf16_kernel(
    const uint4* __restrict__ src_v8,
    uint4* __restrict__ dst_v8,
    int h_in,
    int w_in,
    int c_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int h_out = h_in >> 1;
    int w_out = w_in >> 1;
    int cv = (int)(vid % c_v8);
    int64_t rem1 = vid / c_v8;
    int ow = (int)(rem1 % w_out);
    int64_t rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);

    int ih = oh << 1;
    int iw = ow << 1;
    uint4 u00 = src_v8[(((int64_t)b * h_in + ih) * w_in + iw) * c_v8 + cv];
    uint4 u01 = src_v8[(((int64_t)b * h_in + ih) * w_in + (iw + 1)) * c_v8 + cv];
    uint4 u10 = src_v8[(((int64_t)b * h_in + (ih + 1)) * w_in + iw) * c_v8 + cv];
    uint4 u11 = src_v8[(((int64_t)b * h_in + (ih + 1)) * w_in + (iw + 1)) * c_v8 + cv];
    const __nv_bfloat16* p00 = reinterpret_cast<const __nv_bfloat16*>(&u00);
    const __nv_bfloat16* p01 = reinterpret_cast<const __nv_bfloat16*>(&u01);
    const __nv_bfloat16* p10 = reinterpret_cast<const __nv_bfloat16*>(&u10);
    const __nv_bfloat16* p11 = reinterpret_cast<const __nv_bfloat16*>(&u11);
    uint4 uo;
    __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        po[k] = from_f32<__nv_bfloat16>(0.25f * ((to_f32(p00[k]) + to_f32(p01[k])) + (to_f32(p10[k]) + to_f32(p11[k]))));
    }
    dst_v8[vid] = uo;
}

__global__ void avgpool2x_nhwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int n,
    int h_in,
    int w_in,
    int c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int h_out = h_in >> 1;
    int w_out = w_in >> 1;
    int64_t total = (int64_t)n * h_out * w_out * c;
    if (idx >= total) return;

    int ch = (int)(idx % c);
    int64_t rem1 = idx / c;
    int ow = (int)(rem1 % w_out);
    int64_t rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);

    int ih = oh << 1;
    int iw = ow << 1;
    float s00 = to_f32(src[(((int64_t)b * h_in + ih) * w_in + iw) * c + ch]);
    float s01 = to_f32(src[(((int64_t)b * h_in + ih) * w_in + (iw + 1)) * c + ch]);
    float s10 = to_f32(src[(((int64_t)b * h_in + (ih + 1)) * w_in + iw) * c + ch]);
    float s11 = to_f32(src[(((int64_t)b * h_in + (ih + 1)) * w_in + (iw + 1)) * c + ch]);
    dst[idx] = from_f32<__nv_bfloat16>(0.25f * ((s00 + s01) + (s10 + s11)));
}

// Concatenate along last dimension in NHWC: `[rows, c_a] + [rows, c_b] -> [rows, c_a + c_b]`
__global__ void concat_last_dim_vec8_bf16_kernel(
    const uint4* __restrict__ a_v8,
    int ca_v8,
    const uint4* __restrict__ b_v8,
    int cb_v8,
    uint4* __restrict__ out_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int ctot_v8 = ca_v8 + cb_v8;
    int64_t r = vid / ctot_v8;
    int cv = (int)(vid - r * ctot_v8);
    out_v8[vid] = (cv < ca_v8) ? a_v8[r * ca_v8 + cv] : b_v8[r * cb_v8 + (cv - ca_v8)];
}

__global__ void concat_last_dim_bf16_kernel(
    const __nv_bfloat16* __restrict__ a,
    int c_a,
    const __nv_bfloat16* __restrict__ b,
    int c_b,
    __nv_bfloat16* __restrict__ out,
    int64_t rows
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int c_tot = c_a + c_b;
    int64_t total = rows * c_tot;
    if (idx >= total) return;
    int64_t r = idx / c_tot;
    int c = (int)(idx - r * c_tot);
    out[idx] = (c < c_a) ? a[r * c_a + c] : b[r * c_b + (c - c_a)];
}

// Exact GEGLU (`comfy/ldm/modules/attention.py:GEGLU`): `x, gate = proj.chunk(2, dim=-1); x * F.gelu(gate)`
__global__ void geglu_bf16_kernel(
    const __nv_bfloat16* __restrict__ proj,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = rows * dim;
    if (idx >= total) return;
    int64_t r = idx / dim;
    int c = (int)(idx - r * dim);
    const __nv_bfloat16* p_row = proj + r * (2 * dim);
    float x = to_f32(p_row[c]);
    float g = to_f32(p_row[c + dim]);
    out[idx] = from_f32<__nv_bfloat16>(x * gelu_exact_f(g));
}

__global__ void gelu_exact_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = from_f32<__nv_bfloat16>(gelu_exact_f(to_f32(x[idx])));
    }
}

__global__ void scale_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    float scale,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        x[idx] = from_f32<__nv_bfloat16>(to_f32(x[idx]) * scale);
    }
}

// AnimateDiff-Evolved `(B_cond * F, S, C)` -> `(B_cond * S, F, C)` + optional temporal PositionalEncoding `pe_f32[f, c]`
__global__ void ad_bfsc_to_bsfc_pe_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ pe_f32,
    __nv_bfloat16* __restrict__ dst,
    int b_cond,
    int f,
    int s,
    int c,
    int pe_len
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_cond * s * f * c;
    if (idx >= total) return;

    int ch = (int)(idx % c);
    int64_t rem1 = idx / c;
    int fr = (int)(rem1 % f);
    int64_t rem2 = rem1 / f;
    int sp = (int)(rem2 % s);
    int b = (int)(rem2 / s);

    float v = to_f32(src[(((int64_t)b * f + fr) * s + sp) * c + ch]);
    if (pe_f32 != nullptr && fr < pe_len) {
        v += pe_f32[(int64_t)fr * c + ch];
    }
    dst[idx] = from_f32<__nv_bfloat16>(v);
}

// AnimateDiff-Evolved `(B_cond * S, F, C)` -> `(B_cond * F, S, C)`
__global__ void ad_bsfc_to_bfsc_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_cond,
    int f,
    int s,
    int c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_cond * f * s * c;
    if (idx >= total) return;

    int ch = (int)(idx % c);
    int64_t rem1 = idx / c;
    int sp = (int)(rem1 % s);
    int64_t rem2 = rem1 / s;
    int fr = (int)(rem2 % f);
    int b = (int)(rem2 / f);

    dst[idx] = src[(((int64_t)b * s + sp) * f + fr) * c + ch];
}

// Sliding temporal context-window gather/scatter/finalize for AnimateDiff-Evolved (`ContextOptions`)
__global__ void ad_gather_window_vec8_bf16_kernel(
    const uint4* __restrict__ src_v8,
    const int32_t* __restrict__ sub_idxs,
    uint4* __restrict__ dst_v8,
    int full_f,
    int sub_f,
    int64_t sc_v8,
    int64_t total_v8
) {
    int64_t vid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= total_v8) return;
    int64_t sc_idx = vid % sc_v8;
    int64_t rem = vid / sc_v8;
    int sf = (int)(rem % sub_f);
    int b = (int)(rem / sub_f);
    int ff = sub_idxs[sf];
    dst_v8[vid] = src_v8[((int64_t)b * full_f + ff) * sc_v8 + sc_idx];
}

__global__ void ad_gather_window_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bfsc,
    const int32_t* __restrict__ sub_idxs,
    __nv_bfloat16* __restrict__ dst_sub,
    int b_cond,
    int full_f,
    int sub_f,
    int64_t s_c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (idx >= total) return;

    int64_t sc_idx = idx % s_c;
    int64_t rem = idx / s_c;
    int sf = (int)(rem % sub_f);
    int b = (int)(rem / sub_f);
    int ff = sub_idxs[sf];
    dst_sub[idx] = src_bfsc[((int64_t)b * full_f + ff) * s_c + sc_idx];
}

__global__ void ad_scatter_add_window_f32_kernel(
    const __nv_bfloat16* __restrict__ sub_bfsc,
    const int32_t* __restrict__ sub_idxs,
    const float* __restrict__ weights_f32,
    float* __restrict__ acc_val_f32,
    float* __restrict__ acc_w_f32,
    int b_cond,
    int full_f,
    int sub_f,
    int64_t s_c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (idx >= total) return;

    int64_t sc_idx = idx % s_c;
    int64_t rem = idx / s_c;
    int sf = (int)(rem % sub_f);
    int b = (int)(rem / sub_f);
    int ff = sub_idxs[sf];
    float w = weights_f32[sf];
    int64_t dst_off = ((int64_t)b * full_f + ff) * s_c + sc_idx;
    atomicAdd(&acc_val_f32[dst_off], to_f32(sub_bfsc[idx]) * w);
    if (b == 0 && sc_idx == 0) {
        atomicAdd(&acc_w_f32[ff], w);
    }
}

__global__ void ad_finalize_window_bf16_kernel(
    const float* __restrict__ acc_val_f32,
    const float* __restrict__ acc_w_f32,
    __nv_bfloat16* __restrict__ dst_bfsc,
    int b_cond,
    int full_f,
    int64_t s_c
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_cond * full_f * s_c;
    if (idx >= total) return;

    int ff = (int)((idx / s_c) % full_f);
    float w = fmaxf(acc_w_f32[ff], 1e-12f);
    dst_bfsc[idx] = from_f32<__nv_bfloat16>(acc_val_f32[idx] / w);
}

__global__ void __launch_bounds__(256) softmax_rows_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    int cols
) {
    __shared__ float smem_red[8];
    int row = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    __nv_bfloat16* r_ptr = x + (int64_t)row * cols;

    float local_max = -1e30f;
    for (int c = tid; c < cols; c += 256) {
        local_max = fmaxf(local_max, to_f32(r_ptr[c]));
    }
    float row_max = block_reduce_max_256(local_max, smem_red);

    float local_sum = 0.0f;
    for (int c = tid; c < cols; c += 256) {
        local_sum += expf(to_f32(r_ptr[c]) - row_max);
    }
    float inv_sum = 1.0f / fmaxf(block_reduce_sum_256(local_sum, smem_red), 1e-20f);

    for (int c = tid; c < cols; c += 256) {
        float p = expf(to_f32(r_ptr[c]) - row_max) * inv_sum;
        r_ptr[c] = from_f32<__nv_bfloat16>(p);
    }
}

// 3D/2D Patchify `[B, C, F, H, W]` (pad-by-edge/replicate like `comfy.ldm.common_dit.pad_to_patch_size`)
// -> `[B, F_p * H_p * W_p, C * pt * ph * pw]` (`(c, qt, qh, qw)` order, matching `Flux` rearrange & `Wan` Conv3d)
template <typename SrcT>
__global__ void patchify_3d_to_bf16_kernel(
    const SrcT* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_count,
    int c_in,
    int f_in,
    int h_in,
    int w_in,
    int f_p,
    int h_p,
    int w_p,
    int pt,
    int ph,
    int pw
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int patch_vol = pt * ph * pw;
    int feat_dim = c_in * patch_vol;
    int num_tok = f_p * h_p * w_p;
    int64_t total = (int64_t)b_count * num_tok * feat_dim;
    if (idx >= total) return;

    int feat = (int)(idx % feat_dim);
    int64_t rem1 = idx / feat_dim;
    int tok = (int)(rem1 % num_tok);
    int b = (int)(rem1 / num_tok);

    int c = feat / patch_vol;
    int pv = feat - c * patch_vol;
    int qw = pv % pw;
    int qth = pv / pw;
    int qh = qth % ph;
    int qt = qth / ph;

    int wp = tok % w_p;
    int fhp = tok / w_p;
    int hp = fhp % h_p;
    int fp = fhp / h_p;

    // `pad_to_patch_size` uses circular/edge pad; clamping to `[0, dim_in - 1]` / circular matches exact dims (divisible in 99.9%, circular when odd):
    int fi = (fp * pt + qt) % f_in;
    int hi = (hp * ph + qh) % h_in;
    int wi = (wp * pw + qw) % w_in;

    int64_t src_off = ((((int64_t)b * c_in + c) * f_in + fi) * h_in + hi) * w_in + wi;
    dst[idx] = from_f32<__nv_bfloat16>(to_f32<SrcT>(src[src_off]));
}

// 3D/2D Unpatchify `[B, tok_stride_b, feat_dim]` -> `[B, C, F_out, H_out, W_out]`
// `c_innermost == 0`: `(c, qt, qh, qw)` (Flux)
// `c_innermost == 1`: `(qt, qh, qw, c)` (Wan `einsum('bfhwpqrc->bcfphqwr')`)
template <typename DstT>
__global__ void unpatchify_3d_from_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    int64_t src_b_stride,
    DstT* __restrict__ dst,
    int b_count,
    int c_out,
    int f_out,
    int h_out,
    int w_out,
    int h_p,
    int w_p,
    int pt,
    int ph,
    int pw,
    int c_innermost
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_count * c_out * f_out * h_out * w_out;
    if (idx >= total) return;

    int wi = (int)(idx % w_out);
    int64_t r1 = idx / w_out;
    int hi = (int)(r1 % h_out);
    int64_t r2 = r1 / h_out;
    int fi = (int)(r2 % f_out);
    int64_t r3 = r2 / f_out;
    int c = (int)(r3 % c_out);
    int b = (int)(r3 / c_out);

    int fp = fi / pt;
    int qt = fi - fp * pt;
    int hp = hi / ph;
    int qh = hi - hp * ph;
    int wp = wi / pw;
    int qw = wi - wp * pw;

    int tok = (fp * h_p + hp) * w_p + wp;
    int patch_vol = pt * ph * pw;
    int feat_dim = c_out * patch_vol;
    int pv = (qt * ph + qh) * pw + qw;
    int feat = (c_innermost != 0) ? (pv * c_out + c) : (c * patch_vol + pv);

    float v = to_f32(src[(int64_t)b * src_b_stride + (int64_t)tok * feat_dim + feat]);
    dst[idx] = from_f32<DstT>(v);
}

} // namespace

extern "C" {

void dk_rms_rope_2x2_strided_bf16(
    const void* src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    const void* rms_w_bf16,
    const float* freqs_2x2,
    int freqs_b,
    int rot_pairs,
    void* dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int b_count,
    int s_count,
    int heads,
    int head_dim,
    int norm_mode,
    float eps,
    void* stream
) {
    int rows = b_count * s_count;
    if (rows <= 0 || heads <= 0 || head_dim <= 0) return;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (norm_mode == 1) {
        dim3 grid((unsigned int)rows, (unsigned int)heads);
        rms_rope_2x2_per_head_bf16_kernel<<<grid, 32, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, src_s_stride,
            (const __nv_bfloat16*)rms_w_bf16, freqs_2x2, freqs_b, rot_pairs,
            (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_s_stride,
            s_count, head_dim, eps
        );
    } else {
        rms_rope_2x2_full_or_none_bf16_kernel<<<(unsigned int)rows, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, src_s_stride,
            (const __nv_bfloat16*)rms_w_bf16, freqs_2x2, freqs_b, rot_pairs,
            (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_s_stride,
            s_count, heads, head_dim, (norm_mode == 2) ? 1 : 0, eps
        );
    }
}

void dk_layernorm_adaln_bf16(
    const void* x_bf16,
    const void* norm_w_bf16,
    const void* norm_b_bf16,
    const void* shift_bf16,
    int64_t shift_b_stride,
    int64_t shift_s_stride,
    const void* scale_bf16,
    int64_t scale_b_stride,
    int64_t scale_s_stride,
    const void* base_shift_bf16,
    const void* base_scale_bf16,
    int mod_s,
    void* out_bf16,
    int b_count,
    int s_count,
    int dim,
    float eps,
    void* stream
) {
    int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) return;
    layernorm_adaln_bf16_kernel<<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16,
        (const __nv_bfloat16*)norm_w_bf16,
        (const __nv_bfloat16*)norm_b_bf16,
        (const __nv_bfloat16*)shift_bf16, shift_b_stride, shift_s_stride,
        (const __nv_bfloat16*)scale_bf16, scale_b_stride, scale_s_stride,
        (const __nv_bfloat16*)base_shift_bf16,
        (const __nv_bfloat16*)base_scale_bf16,
        mod_s,
        (__nv_bfloat16*)out_bf16,
        s_count, dim, eps
    );
}

void dk_gated_residual_adaln_bf16(
    void* x_bf16,
    const void* branch_bf16,
    int64_t branch_b_stride,
    int64_t branch_s_stride,
    const void* gate_bf16,
    int64_t gate_b_stride,
    int64_t gate_s_stride,
    const void* base_gate_bf16,
    int mod_s,
    int b_count,
    int s_count,
    int dim,
    void* stream
) {
    int64_t total = (int64_t)b_count * s_count * dim;
    if (total <= 0) return;
    if ((dim & 7) == 0 && ((branch_b_stride | branch_s_stride | gate_b_stride | gate_s_stride) & 7) == 0 &&
        (((uintptr_t)x_bf16 | (uintptr_t)branch_bf16 | (uintptr_t)gate_bf16 | (uintptr_t)base_gate_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        gated_residual_adaln_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (uint4*)x_bf16,
            (const __nv_bfloat16*)branch_bf16, branch_b_stride, branch_s_stride,
            (const __nv_bfloat16*)gate_bf16, gate_b_stride, gate_s_stride,
            (const uint4*)base_gate_bf16,
            mod_s, s_count, dim >> 3, total_v8
        );
        return;
    }
    gated_residual_adaln_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16,
        (const __nv_bfloat16*)branch_bf16, branch_b_stride, branch_s_stride,
        (const __nv_bfloat16*)gate_bf16, gate_b_stride, gate_s_stride,
        (const __nv_bfloat16*)base_gate_bf16,
        mod_s, b_count, s_count, dim
    );
}

void dk_flux_mlp_act_strided_bf16(
    const void* src_bf16,
    int64_t src_row_stride,
    void* dst_bf16,
    int64_t dst_row_stride,
    int64_t rows,
    int mlp_hidden_dim,
    int act_type,
    void* stream
) {
    int64_t total = rows * mlp_hidden_dim;
    if (total <= 0) return;
    if ((mlp_hidden_dim & 7) == 0 && ((src_row_stride | dst_row_stride) & 7) == 0 &&
        (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        flux_mlp_act_strided_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)src_bf16, src_row_stride,
            (__nv_bfloat16*)dst_bf16, dst_row_stride,
            mlp_hidden_dim, mlp_hidden_dim >> 3, act_type, total_v8
        );
        return;
    }
    flux_mlp_act_strided_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, src_row_stride,
        (__nv_bfloat16*)dst_bf16, dst_row_stride,
        rows, mlp_hidden_dim, act_type
    );
}

void dk_copy_2d_strided_bf16(
    const void* src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    void* dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int b_count,
    int s_count,
    int cols,
    void* stream
) {
    int64_t total = (int64_t)b_count * s_count * cols;
    if (total <= 0) return;
    if ((cols & 7) == 0 && ((src_b_stride | src_s_stride | dst_b_stride | dst_s_stride) & 7) == 0 &&
        (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        copy_2d_strided_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, src_s_stride,
            (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_s_stride,
            s_count, cols >> 3, total_v8
        );
        return;
    }
    copy_2d_strided_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, src_b_stride, src_s_stride,
        (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_s_stride,
        b_count, s_count, cols
    );
}

void dk_nchw_to_nhwc_bf16(
    const void* src,
    void* dst_bf16,
    int n,
    int c,
    int hw,
    int in_dtype_code,
    void* stream
) {
    int64_t total = (int64_t)n * c * hw;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (in_dtype_code == 1) {
        nchw_to_nhwc_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src, (__nv_bfloat16*)dst_bf16, n, c, hw
        );
    } else if (in_dtype_code == 2) {
        nchw_to_nhwc_bf16_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)src, (__nv_bfloat16*)dst_bf16, n, c, hw
        );
    } else {
        nchw_to_nhwc_bf16_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)src, (__nv_bfloat16*)dst_bf16, n, c, hw
        );
    }
}

void dk_nhwc_bf16_to_nchw(
    const void* src_bf16,
    void* dst,
    int n,
    int c,
    int hw,
    int out_dtype_code,
    void* stream
) {
    int64_t total = (int64_t)n * c * hw;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (out_dtype_code == 1) {
        nhwc_bf16_to_nchw_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst, n, c, hw
        );
    } else if (out_dtype_code == 2) {
        nhwc_bf16_to_nchw_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (__half*)dst, n, c, hw
        );
    } else {
        nhwc_bf16_to_nchw_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (float*)dst, n, c, hw
        );
    }
}

void dk_groupnorm_silu_nhwc_bf16(
    const void* x_bf16,
    const float* w_f32,
    const float* b_f32,
    void* out_bf16,
    int n,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu,
    void* stream
) {
    int total_groups = n * num_groups;
    if (total_groups <= 0 || hw <= 0 || c <= 0) return;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (hw >= 8192) {
        groupnorm_silu_nhwc_bf16_kernel<512><<<(unsigned int)total_groups, 512, 0, cu_s>>>(
            (const __nv_bfloat16*)x_bf16, w_f32, b_f32, (__nv_bfloat16*)out_bf16,
            hw, c, num_groups, eps, apply_silu
        );
    } else {
        groupnorm_silu_nhwc_bf16_kernel<256><<<(unsigned int)total_groups, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)x_bf16, w_f32, b_f32, (__nv_bfloat16*)out_bf16,
            hw, c, num_groups, eps, apply_silu
        );
    }
}

// `dk_groupnorm_silu_nhwc_bf16` written over its input, value for value the same.
bool dk_groupnorm_silu_inplace_nhwc_bf16(
    void* x_bf16,
    const float* w_f32,
    const float* b_f32,
    int n,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu,
    void* stream
) {
    int total_groups = n * num_groups;
    if (x_bf16 == nullptr || total_groups <= 0 || hw <= 0 || c <= 0) return true;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (hw >= 8192) {
        groupnorm_silu_nhwc_bf16_inplace_kernel<512><<<(unsigned int)total_groups, 512, 0, cu_s>>>(
            (__nv_bfloat16*)x_bf16, w_f32, b_f32, hw, c, num_groups, eps, apply_silu
        );
    } else {
        groupnorm_silu_nhwc_bf16_inplace_kernel<256><<<(unsigned int)total_groups, 256, 0, cu_s>>>(
            (__nv_bfloat16*)x_bf16, w_f32, b_f32, hw, c, num_groups, eps, apply_silu
        );
    }
    return true;
}

// Threads a group of `dk_groupnorm_silu_nhwc_bf16` runs with when it sums an image of this
// shape, in buffers aligned to 4 bytes, on its vectorized path with every thread adding
// whole positions; 0 when it sums the image another way.
static int groupnorm_rows_threads(int hw, int c, int num_groups) {
    if (hw <= 0 || c <= 0 || num_groups <= 0) return 0;
    int c_per_g = c / num_groups;
    int threads = hw >= 8192 ? 512 : 256;
    if ((c_per_g & 1) != 0 || (c & 1) != 0 || c_per_g == 0 || hw < threads ||
        (int64_t)hw * (c_per_g >> 1) >= 2147483647LL) {
        return 0;
    }
    return threads;
}

// Adds positions `sp_begin` to `sp_begin + sp_count` of one image of `hw` positions, held in
// `rows_bf16`, to the sums `dk_groupnorm_silu_nhwc_bf16` takes of that image. `sums_f64` has
// room for `num_groups * 1024` doubles and needs no clearing: the run at position 0 starts
// it. Runs are given in order, and after the last `dk_groupnorm_silu_rows_nhwc_bf16`
// normalizes any of the image's positions to the values the whole image's normalization
// writes. Returns false, having done nothing, for a shape that normalization does not sum
// this way; a null `rows_bf16` only asks.
bool dk_groupnorm_rows_sums_nhwc_bf16(
    const void* rows_bf16,
    void* sums_f64,
    int sp_begin,
    int sp_count,
    int hw,
    int c,
    int num_groups,
    void* stream
) {
    int threads = groupnorm_rows_threads(hw, c, num_groups);
    if (threads == 0) return false;
    if (rows_bf16 == nullptr) return true;
    if (((uintptr_t)rows_bf16 & 3u) != 0u || sp_begin < 0 || sp_count < 0 || sp_begin + (int64_t)sp_count > hw) return false;
    if (sp_count == 0) return true;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (threads == 512) {
        groupnorm_rows_sums_nhwc_bf16_kernel<512><<<(unsigned int)num_groups, 512, 0, cu_s>>>(
            (const __nv_bfloat16*)rows_bf16, (double*)sums_f64, sp_begin, sp_count, c, num_groups
        );
    } else {
        groupnorm_rows_sums_nhwc_bf16_kernel<256><<<(unsigned int)num_groups, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)rows_bf16, (double*)sums_f64, sp_begin, sp_count, c, num_groups
        );
    }
    return true;
}

// Normalizes `sp_count` positions of one image of `hw` positions over themselves, from the
// sums of the whole image that `dk_groupnorm_rows_sums_nhwc_bf16` took.
bool dk_groupnorm_silu_rows_nhwc_bf16(
    void* rows_bf16,
    const void* sums_f64,
    const float* w_f32,
    const float* b_f32,
    int sp_count,
    int hw,
    int c,
    int num_groups,
    float eps,
    int apply_silu,
    void* stream
) {
    int threads = groupnorm_rows_threads(hw, c, num_groups);
    if (threads == 0 || rows_bf16 == nullptr || ((uintptr_t)rows_bf16 & 3u) != 0u || sp_count < 0 || sp_count > hw) return false;
    if (sp_count == 0) return true;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (threads == 512) {
        groupnorm_silu_rows_nhwc_bf16_kernel<512><<<(unsigned int)num_groups, 512, 0, cu_s>>>(
            (__nv_bfloat16*)rows_bf16, (const double*)sums_f64, w_f32, b_f32, sp_count, hw, c, num_groups, eps, apply_silu
        );
    } else {
        groupnorm_silu_rows_nhwc_bf16_kernel<256><<<(unsigned int)num_groups, 256, 0, cu_s>>>(
            (__nv_bfloat16*)rows_bf16, (const double*)sums_f64, w_f32, b_f32, sp_count, hw, c, num_groups, eps, apply_silu
        );
    }
    return true;
}

void dk_im2col_2d_slice_nhwc_bf16(
    const void* x_bf16,
    void* col_bf16,
    int64_t row_offset,
    int64_t row_count,
    int h_in,
    int w_in,
    int c_in,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left,
    void* stream
) {
    if (row_count <= 0 || h_out <= 0 || w_out <= 0 || c_in <= 0 || kh <= 0 || kw <= 0) return;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if ((c_in % 8) == 0 && ((uintptr_t)x_bf16 % 16) == 0 && ((uintptr_t)col_bf16 % 16) == 0) {
        int c_v8 = c_in >> 3;
        int64_t total_v8 = row_count * kh * kw * c_v8;
        im2col_2d_nhwc_bf16_vec8_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, cu_s>>>(
            (const uint4*)x_bf16, (uint4*)col_bf16,
            row_offset, row_count, h_in, w_in, c_v8, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left
        );
    } else {
        int64_t total = row_count * kh * kw * c_in;
        im2col_2d_nhwc_bf16_scalar_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, cu_s>>>(
            (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)col_bf16,
            row_offset, row_count, h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left
        );
    }
}

void dk_im2col_2d_nhwc_bf16(
    const void* x_bf16,
    void* col_bf16,
    int n,
    int h_in,
    int w_in,
    int c_in,
    int h_out,
    int w_out,
    int kh,
    int kw,
    int stride_h,
    int stride_w,
    int pad_top,
    int pad_left,
    void* stream
) {
    dk_im2col_2d_slice_nhwc_bf16(
        x_bf16, col_bf16, 0, (int64_t)n * h_out * w_out,
        h_in, w_in, c_in, h_out, w_out, kh, kw, stride_h, stride_w, pad_top, pad_left, stream
    );
}

void dk_bias_add_residual_bf16(
    void* y_bf16,
    const float* bias_f32,
    const void* resid_bf16,
    int64_t rows,
    int cols,
    float resid_scale,
    void* stream
) {
    int64_t total = rows * cols;
    if (total <= 0) return;
    if ((cols & 7) == 0 && (((uintptr_t)y_bf16 | (uintptr_t)resid_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        bias_add_residual_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (uint4*)y_bf16, bias_f32, (const uint4*)resid_bf16, total_v8, cols >> 3, resid_scale
        );
        return;
    }
    bias_add_residual_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)y_bf16, bias_f32, (const __nv_bfloat16*)resid_bf16, rows, cols, resid_scale
    );
}

void dk_add_emb_nhwc_bf16(
    void* h_bf16,
    const void* emb_bf16,
    int n,
    int n_emb,
    int hw,
    int c,
    int is_scale_shift,
    void* stream
) {
    int64_t total = (int64_t)n * hw * c;
    if (total <= 0) return;
    if ((c & 7) == 0 && (((uintptr_t)h_bf16 | (uintptr_t)emb_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        add_emb_nhwc_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (uint4*)h_bf16, (const __nv_bfloat16*)emb_bf16, n, n_emb, hw, c, c >> 3, is_scale_shift, total_v8
        );
        return;
    }
    add_emb_nhwc_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)h_bf16, (const __nv_bfloat16*)emb_bf16, n, n_emb, hw, c, is_scale_shift
    );
}

void dk_upsample2x_nearest_nhwc_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int n,
    int h_in,
    int w_in,
    int c,
    void* stream
) {
    int64_t total = (int64_t)n * (h_in * 2) * (w_in * 2) * c;
    if (total <= 0) return;
    if ((c & 7) == 0 && (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        upsample2x_nearest_nhwc_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const uint4*)src_bf16, (uint4*)dst_bf16, h_in, w_in, c >> 3, total_v8
        );
        return;
    }
    upsample2x_nearest_nhwc_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst_bf16, n, h_in, w_in, c
    );
}

void dk_avgpool2x_nhwc_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int n,
    int h_in,
    int w_in,
    int c,
    void* stream
) {
    int64_t total = (int64_t)n * (h_in >> 1) * (w_in >> 1) * c;
    if (total <= 0) return;
    if ((c & 7) == 0 && (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        avgpool2x_nhwc_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const uint4*)src_bf16, (uint4*)dst_bf16, h_in, w_in, c >> 3, total_v8
        );
        return;
    }
    avgpool2x_nhwc_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst_bf16, n, h_in, w_in, c
    );
}

void dk_concat_last_dim_bf16(
    const void* a_bf16,
    int c_a,
    const void* b_bf16,
    int c_b,
    void* out_bf16,
    int64_t rows,
    void* stream
) {
    int64_t total = rows * (c_a + c_b);
    if (total <= 0) return;
    if (((c_a | c_b) & 7) == 0 && (((uintptr_t)a_bf16 | (uintptr_t)b_bf16 | (uintptr_t)out_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        concat_last_dim_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const uint4*)a_bf16, c_a >> 3, (const uint4*)b_bf16, c_b >> 3, (uint4*)out_bf16, total_v8
        );
        return;
    }
    concat_last_dim_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)a_bf16, c_a, (const __nv_bfloat16*)b_bf16, c_b, (__nv_bfloat16*)out_bf16, rows
    );
}

void dk_geglu_bf16(
    const void* proj_bf16,
    void* out_bf16,
    int64_t rows,
    int dim,
    void* stream
) {
    int64_t total = rows * dim;
    if (total <= 0) return;
    if ((dim & 7) == 0 && (((uintptr_t)proj_bf16 | (uintptr_t)out_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        geglu_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const uint4*)proj_bf16, (uint4*)out_bf16, total_v8, dim >> 3
        );
        return;
    }
    geglu_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)proj_bf16, (__nv_bfloat16*)out_bf16, rows, dim
    );
}

void dk_gelu_exact_bf16(
    const void* x_bf16,
    void* out_bf16,
    int64_t n,
    void* stream
) {
    if (n <= 0) return;
    gelu_exact_bf16_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)out_bf16, n
    );
}

void dk_scale_bf16(
    void* x_bf16,
    float scale,
    int64_t n,
    void* stream
) {
    if (n <= 0) return;
    scale_bf16_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16, scale, n
    );
}

void dk_ad_bfsc_to_bsfc_pe_bf16(
    const void* src_bf16,
    const float* pe_f32,
    void* dst_bf16,
    int b_cond,
    int f,
    int s,
    int c,
    int pe_len,
    void* stream
) {
    int64_t total = (int64_t)b_cond * f * s * c;
    if (total <= 0) return;
    ad_bfsc_to_bsfc_pe_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, pe_f32, (__nv_bfloat16*)dst_bf16, b_cond, f, s, c, pe_len
    );
}

void dk_ad_bsfc_to_bfsc_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int b_cond,
    int f,
    int s,
    int c,
    void* stream
) {
    int64_t total = (int64_t)b_cond * f * s * c;
    if (total <= 0) return;
    ad_bsfc_to_bfsc_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst_bf16, b_cond, f, s, c
    );
}

void dk_ad_gather_window_bf16(
    const void* src_bfsc_bf16,
    const int32_t* sub_idxs_dev,
    void* dst_sub_bf16,
    int b_cond,
    int full_f,
    int sub_f,
    int64_t s_c,
    void* stream
) {
    int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (total <= 0) return;
    if ((s_c & 7) == 0 && (((uintptr_t)src_bfsc_bf16 | (uintptr_t)dst_sub_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        ad_gather_window_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
            (const uint4*)src_bfsc_bf16, sub_idxs_dev, (uint4*)dst_sub_bf16,
            full_f, sub_f, s_c >> 3, total_v8
        );
        return;
    }
    ad_gather_window_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bfsc_bf16, sub_idxs_dev, (__nv_bfloat16*)dst_sub_bf16,
        b_cond, full_f, sub_f, s_c
    );
}

void dk_ad_scatter_add_window_f32(
    const void* sub_bfsc_bf16,
    const int32_t* sub_idxs_dev,
    const float* weights_f32,
    float* acc_val_f32,
    float* acc_w_f32,
    int b_cond,
    int full_f,
    int sub_f,
    int64_t s_c,
    void* stream
) {
    int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (total <= 0) return;
    ad_scatter_add_window_f32_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32,
        b_cond, full_f, sub_f, s_c
    );
}

void dk_ad_finalize_window_bf16(
    const float* acc_val_f32,
    const float* acc_w_f32,
    void* dst_bfsc_bf16,
    int b_cond,
    int full_f,
    int64_t s_c,
    void* stream
) {
    int64_t total = (int64_t)b_cond * full_f * s_c;
    if (total <= 0) return;
    ad_finalize_window_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        acc_val_f32, acc_w_f32, (__nv_bfloat16*)dst_bfsc_bf16, b_cond, full_f, s_c
    );
}

void dk_softmax_rows_bf16(
    void* x_bf16,
    int rows,
    int cols,
    void* stream
) {
    if (rows <= 0 || cols <= 0) return;
    softmax_rows_bf16_kernel<<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16, cols
    );
}

void dk_patchify_3d_to_bf16(
    const void* src,
    void* dst_bf16,
    int b_count,
    int c_in,
    int f_in,
    int h_in,
    int w_in,
    int pt,
    int ph,
    int pw,
    int in_dtype_code,
    void* stream
) {
    int f_p = (f_in + pt - 1) / pt;
    int h_p = (h_in + ph - 1) / ph;
    int w_p = (w_in + pw - 1) / pw;
    int64_t total = (int64_t)b_count * f_p * h_p * w_p * c_in * pt * ph * pw;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (in_dtype_code == 1) {
        patchify_3d_to_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw
        );
    } else if (in_dtype_code == 2) {
        patchify_3d_to_bf16_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw
        );
    } else {
        patchify_3d_to_bf16_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw
        );
    }
}

void dk_unpatchify_3d_from_bf16(
    const void* src_bf16,
    int64_t src_b_stride,
    void* dst,
    int b_count,
    int c_out,
    int f_out,
    int h_out,
    int w_out,
    int pt,
    int ph,
    int pw,
    int c_innermost,
    int out_dtype_code,
    void* stream
) {
    int h_p = (h_out + ph - 1) / ph;
    int w_p = (w_out + pw - 1) / pw;
    int64_t total = (int64_t)b_count * c_out * f_out * h_out * w_out;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (out_dtype_code == 1) {
        unpatchify_3d_from_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, (__nv_bfloat16*)dst,
            b_count, c_out, f_out, h_out, w_out, h_p, w_p, pt, ph, pw, c_innermost
        );
    } else if (out_dtype_code == 2) {
        unpatchify_3d_from_bf16_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, (__half*)dst,
            b_count, c_out, f_out, f_out == 0 ? 0 : h_out, w_out, h_p, w_p, pt, ph, pw, c_innermost
        );
    } else {
        unpatchify_3d_from_bf16_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride, (float*)dst,
            b_count, c_out, f_out, h_out, w_out, h_p, w_p, pt, ph, pw, c_innermost
        );
    }
}

} // extern "C"

namespace {

// In-place per-lane, per-adapter, optional spatial/temporal-masked intermediate rank scaling
// for CUgraph-safe scheduled & conditioning-scoped Bypass LoRAs (`mid_bf16`: `[b_lanes, s_tokens, rank_sum]`).
__global__ void scale_bypass_lora_lanes_bf16_kernel(
    __nv_bfloat16* __restrict__ mid_bf16,
    const float* __restrict__ d_hook_scales, // [b_lanes, num_adapters]
    const int32_t* __restrict__ adapter_ids, // [rank_sum] -> k in 0..num_adapters
    const float* __restrict__ spatial_mask,  // optional: [s_tokens] or [b_lanes, s_tokens]
    int b_lanes,
    int s_tokens,
    int rank_sum,
    int num_adapters,
    int mask_has_lane_dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_lanes * s_tokens * rank_sum;
    if (idx >= total) return;

    int r = (int)(idx % rank_sum);
    int64_t ls = idx / rank_sum;
    int s = (int)(ls % s_tokens);
    int lane = (int)(ls / s_tokens);

    int k = adapter_ids[r];
    float sc = d_hook_scales[lane * num_adapters + k];
    if (spatial_mask != nullptr) {
        int64_t m_idx = mask_has_lane_dim ? ((int64_t)lane * s_tokens + s) : (int64_t)s;
        sc *= spatial_mask[m_idx];
    }
    float v = __bfloat162float(mid_bf16[idx]) * sc;
    mid_bf16[idx] = __float2bfloat16(v);
}

template <typename T>
__device__ __forceinline__ float ld_elem_as_f32(const T* p, int64_t i);

template <>
__device__ __forceinline__ float ld_elem_as_f32<float>(const float* p, int64_t i) {
    return p[i];
}
template <>
__device__ __forceinline__ float ld_elem_as_f32<__nv_bfloat16>(const __nv_bfloat16* p, int64_t i) {
    return __bfloat162float(p[i]);
}
template <>
__device__ __forceinline__ float ld_elem_as_f32<__half>(const __half* p, int64_t i) {
    return __half2float(p[i]);
}

template <typename T>
__device__ __forceinline__ void st_f32_as_elem(T* p, int64_t i, float v);

template <>
__device__ __forceinline__ void st_f32_as_elem<float>(float* p, int64_t i, float v) {
    p[i] = v;
}
template <>
__device__ __forceinline__ void st_f32_as_elem<__nv_bfloat16>(__nv_bfloat16* p, int64_t i, float v) {
    p[i] = __float2bfloat16(v);
}
template <>
__device__ __forceinline__ void st_f32_as_elem<__half>(__half* p, int64_t i, float v) {
    p[i] = __float2half(v);
}

// Canonical 5D `[outer, T, mid_c, H, W]` N-D window gather (supports contiguous, looped, wrapped, and duplicate indices).
template <typename T>
__global__ void window_gather_nd_kernel(
    const T* __restrict__ src,
    const int32_t* __restrict__ t_idxs,
    const int32_t* __restrict__ h_idxs,
    const int32_t* __restrict__ w_idxs,
    T* __restrict__ dst,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w,
    int sub_t,
    int sub_h,
    int sub_w
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t sub_hw = (int64_t)sub_h * sub_w;
    int64_t sub_mhw = (int64_t)mid_c * sub_hw;
    int64_t sub_tmhw = (int64_t)sub_t * sub_mhw;
    int64_t total = (int64_t)outer * sub_tmhw;
    if (idx >= total) return;

    int wi = (int)(idx % sub_w);
    int64_t q1 = idx / sub_w;
    int hi = (int)(q1 % sub_h);
    int64_t q2 = q1 / sub_h;
    int mc = (int)(q2 % mid_c);
    int64_t q3 = q2 / mid_c;
    int ti = (int)(q3 % sub_t);
    int o = (int)(q3 / sub_t);

    int ft = (t_idxs != nullptr) ? t_idxs[ti] : ti;
    int fh = (h_idxs != nullptr) ? h_idxs[hi] : hi;
    int fw = (w_idxs != nullptr) ? w_idxs[wi] : wi;

    int64_t src_idx = (((((int64_t)o * full_t + ft) * mid_c + mc) * full_h + fh) * full_w) + fw;
    dst[idx] = src[src_idx];
}

// Per-occurrence atomic FP32 scatter-accumulate across N-D `(T, H, W)` windows, stripping `t_skip_front`
// causal anchor rows and any trailing guide rows (`sub_t_raw >= t_skip_front + sub_t`).
// Using `atomicAdd` guarantees duplicate indices within a single looped/wrapped window NEVER drop occurrences!
template <typename T>
__global__ void window_scatter_add_nd_f32_kernel(
    const T* __restrict__ sub_src,
    const int32_t* __restrict__ t_idxs,
    const int32_t* __restrict__ h_idxs,
    const int32_t* __restrict__ w_idxs,
    const float* __restrict__ t_weights,
    const float* __restrict__ h_weights,
    const float* __restrict__ w_weights,
    float* __restrict__ acc_val_f32,
    float* __restrict__ acc_w_f32,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w,
    int sub_t,
    int sub_t_raw,
    int t_skip_front,
    int sub_h,
    int sub_w
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t sub_hw = (int64_t)sub_h * sub_w;
    int64_t sub_mhw = (int64_t)mid_c * sub_hw;
    int64_t sub_tmhw = (int64_t)sub_t * sub_mhw;
    int64_t total = (int64_t)outer * sub_tmhw;
    if (idx >= total) return;

    int wi = (int)(idx % sub_w);
    int64_t q1 = idx / sub_w;
    int hi = (int)(q1 % sub_h);
    int64_t q2 = q1 / sub_h;
    int mc = (int)(q2 % mid_c);
    int64_t q3 = q2 / mid_c;
    int ti = (int)(q3 % sub_t);
    int o = (int)(q3 / sub_t);

    int ft = (t_idxs != nullptr) ? t_idxs[ti] : ti;
    int fh = (h_idxs != nullptr) ? h_idxs[hi] : hi;
    int fw = (w_idxs != nullptr) ? w_idxs[wi] : wi;

    float wt = (t_weights != nullptr) ? t_weights[ti] : 1.0f;
    float wh = (h_weights != nullptr) ? h_weights[hi] : 1.0f;
    float ww = (w_weights != nullptr) ? w_weights[wi] : 1.0f;
    float w_prod = (wt * wh) * ww;

    int raw_ti = ti + t_skip_front;
    int64_t src_idx = (((((int64_t)o * sub_t_raw + raw_ti) * mid_c + mc) * sub_h + hi) * sub_w) + wi;
    float val = ld_elem_as_f32<T>(sub_src, src_idx);

    int64_t dst_idx = (((((int64_t)o * full_t + ft) * mid_c + mc) * full_h + fh) * full_w) + fw;
    atomicAdd(&acc_val_f32[dst_idx], val * w_prod);
    if (o == 0 && mc == 0) {
        int64_t w_idx = (((int64_t)ft * full_h + fh) * full_w) + fw;
        atomicAdd(&acc_w_f32[w_idx], w_prod);
    }
}

template <typename T>
__global__ void window_finalize_nd_kernel(
    const float* __restrict__ acc_val_f32,
    const float* __restrict__ acc_w_f32,
    T* __restrict__ dst,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)outer * full_t * mid_c * full_h * full_w;
    if (idx >= total) return;

    int fw = (int)(idx % full_w);
    int64_t q1 = idx / full_w;
    int fh = (int)(q1 % full_h);
    int64_t q2 = q1 / full_h;
    int64_t q3 = q2 / mid_c;
    int ft = (int)(q3 % full_t);

    int64_t w_idx = (((int64_t)ft * full_h + fh) * full_w) + fw;
    float denom = acc_w_f32[w_idx];
    float norm = (denom > 0.0f) ? (acc_val_f32[idx] / denom) : 0.0f;
    st_f32_as_elem<T>(dst, idx, norm);
}

} // namespace

extern "C" {

void dk_scale_bypass_lora_lanes_bf16(
    void* mid_bf16,
    const float* d_hook_scales,
    const int32_t* adapter_ids,
    const float* spatial_mask,
    int b_lanes,
    int s_tokens,
    int rank_sum,
    int num_adapters,
    int mask_has_lane_dim,
    void* stream
) {
    int64_t total = (int64_t)b_lanes * s_tokens * rank_sum;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    scale_bypass_lora_lanes_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)mid_bf16,
        d_hook_scales,
        adapter_ids,
        spatial_mask,
        b_lanes,
        s_tokens,
        rank_sum,
        num_adapters,
        mask_has_lane_dim
    );
}

// `dtype_code`: 0 = F32, 1 = BF16, 2 = F16
void dk_window_gather_nd(
    const void* src,
    const int32_t* t_idxs,
    const int32_t* h_idxs,
    const int32_t* w_idxs,
    void* dst,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w,
    int sub_t,
    int sub_h,
    int sub_w,
    int dtype_code,
    void* stream
) {
    int64_t total = (int64_t)outer * sub_t * mid_c * sub_h * sub_w;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (dtype_code == 1) {
        window_gather_nd_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src, t_idxs, h_idxs, w_idxs, (__nv_bfloat16*)dst,
            outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w
        );
    } else if (dtype_code == 2) {
        window_gather_nd_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)src, t_idxs, h_idxs, w_idxs, (__half*)dst,
            outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w
        );
    } else {
        window_gather_nd_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)src, t_idxs, h_idxs, w_idxs, (float*)dst,
            outer, full_t, mid_c, full_h, full_w, sub_t, sub_h, sub_w
        );
    }
}

void dk_window_scatter_add_nd_f32(
    const void* sub_src,
    const int32_t* t_idxs,
    const int32_t* h_idxs,
    const int32_t* w_idxs,
    const float* t_weights,
    const float* h_weights,
    const float* w_weights,
    float* acc_val_f32,
    float* acc_w_f32,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w,
    int sub_t,
    int sub_t_raw,
    int t_skip_front,
    int sub_h,
    int sub_w,
    int dtype_code,
    void* stream
) {
    int64_t total = (int64_t)outer * sub_t * mid_c * sub_h * sub_w;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (dtype_code == 1) {
        window_scatter_add_nd_f32_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights,
            acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w
        );
    } else if (dtype_code == 2) {
        window_scatter_add_nd_f32_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights,
            acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w
        );
    } else {
        window_scatter_add_nd_f32_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights,
            acc_val_f32, acc_w_f32, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t_raw, t_skip_front, sub_h, sub_w
        );
    }
}

void dk_window_finalize_nd(
    const float* acc_val_f32,
    const float* acc_w_f32,
    void* dst,
    int outer,
    int full_t,
    int mid_c,
    int full_h,
    int full_w,
    int dtype_code,
    void* stream
) {
    int64_t total = (int64_t)outer * full_t * mid_c * full_h * full_w;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (dtype_code == 1) {
        window_finalize_nd_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            acc_val_f32, acc_w_f32, (__nv_bfloat16*)dst, outer, full_t, mid_c, full_h, full_w
        );
    } else if (dtype_code == 2) {
        window_finalize_nd_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            acc_val_f32, acc_w_f32, (__half*)dst, outer, full_t, mid_c, full_h, full_w
        );
    } else {
        window_finalize_nd_kernel<float><<<blocks, 256, 0, cu_s>>>(
            acc_val_f32, acc_w_f32, (float*)dst, outer, full_t, mid_c, full_h, full_w
        );
    }
}

} // extern "C"

// ============================================================================
// Multi-GPU P2P & Mapped-Memory Collectives (`CUgraph`-Capturable) + Ulysses AllToAll
// ============================================================================

namespace {

constexpr int MGPU_RING_SLOTS = 8;
constexpr int MGPU_FLAG_STRIDE = 16; // 16 * 8 = 128-byte cache-line isolation per rank
// Word offsets in MultiGpuCommClique's mapped control block.
constexpr int MGPU_BARRIER_WORD = 256;
constexpr int MGPU_FAILURE_WORD = 408;

__device__ __forceinline__ bool mgpu_wait_for_peers(
    volatile uint64_t* flags, uint64_t target, int world_size, volatile uint64_t* control
) {
    auto* failed = reinterpret_cast<volatile uint32_t*>(control + MGPU_FAILURE_WORD);
    for (int p = 0; p < world_size; ++p) {
        uint32_t spins = 0;
        while (flags[p * MGPU_FLAG_STRIDE] < target) {
            if ((++spins & 255u) == 0) {
                for (int r = 0; r < world_size; ++r) {
                    if (failed[r] != 0) return false;
                }
            }
            __nanosleep(32);
        }
    }
    return true;
}

struct MgpuPeerPtrs8 {
    void* p[8];
};

// Single-CTA (`512` threads) `CUgraph`-capturable AllReduce-Sum (+ optional Residual) for `count <= 32768` BF16 elements!
// Copies `local_src[0..count]` into `ring_bases[rank][slot]`, executes a system-scope acquire/release barrier
// with 8-slot backpressure, and reduces `ring_bases[0..world_size][slot]` (+ `residual_bf16`) -> `out_bf16`.
__global__ void mgpu_allreduce_1cta_bf16_kernel(
    const __nv_bfloat16* __restrict__ local_src,
    const __nv_bfloat16* __restrict__ residual_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    MgpuPeerPtrs8 ring_bases,
    uint64_t* __restrict__ local_seq_dev,
    volatile uint64_t* __restrict__ ready_flags,
    volatile uint64_t* __restrict__ ack_flags,
    int rank,
    int world_size,
    int slot_stride_elems,
    int count
) {
    __shared__ uint64_t s_seq;
    __shared__ int s_slot;
    bool aborted = false;
    if (threadIdx.x == 0) {
        uint64_t seq = (*local_seq_dev) + 1ULL;
        *local_seq_dev = seq;
        // Wait if any peer is still reading this ring slot from 8 steps ago
        if (seq > (uint64_t)MGPU_RING_SLOTS) {
            uint64_t need_ack = seq - (uint64_t)MGPU_RING_SLOTS;
            aborted = !mgpu_wait_for_peers(ack_flags, need_ack, world_size, ready_flags);
        }
        s_seq = seq;
        s_slot = (int)(seq & (uint64_t)(MGPU_RING_SLOTS - 1));
    }
    if (__syncthreads_or(aborted)) return;

    const int slot = s_slot;
    const size_t slot_off = (size_t)slot * (size_t)slot_stride_elems;
    __nv_bfloat16* my_ring = reinterpret_cast<__nv_bfloat16*>(ring_bases.p[rank]) + slot_off;

    // Vectorized copy of `local_src` into `my_ring`
    const int vec_n = count >> 3; // 8x bf16 per uint4
    const uint4* src_u4 = reinterpret_cast<const uint4*>(local_src);
    uint4* dst_u4 = reinterpret_cast<uint4*>(my_ring);
    for (int vi = threadIdx.x; vi < vec_n; vi += blockDim.x) {
        dst_u4[vi] = src_u4[vi];
    }
    for (int i = (vec_n << 3) + threadIdx.x; i < count; i += blockDim.x) {
        my_ring[i] = local_src[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        const uint64_t seq = s_seq;
        ready_flags[rank * MGPU_FLAG_STRIDE] = seq;
        aborted = !mgpu_wait_for_peers(ready_flags, seq, world_size, ready_flags);
        __threadfence_system();
    }
    if (__syncthreads_or(aborted)) return;

    // Sum across all `world_size` ranks in FP32 + optional `residual_bf16`
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        float acc = residual_bf16 ? __bfloat162float(residual_bf16[i]) : 0.0f;
        for (int p = 0; p < world_size; ++p) {
            const __nv_bfloat16* pr = reinterpret_cast<const __nv_bfloat16*>(ring_bases.p[p]) + slot_off;
            acc += __bfloat162float(pr[i]);
        }
        out_bf16[i] = __float2bfloat16(acc);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        ack_flags[rank * MGPU_FLAG_STRIDE] = s_seq;
    }
}

// Standalone system-fence cross-GPU barrier (`1 CTA, 1 thread`, `CUgraph`-capturable) for multi-CTA collectives!
__global__ void mgpu_system_barrier_kernel(
    uint64_t* __restrict__ local_seq_dev,
    volatile uint64_t* __restrict__ ready_flags,
    int rank,
    int world_size
) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        uint64_t seq = (*local_seq_dev) + 1ULL;
        *local_seq_dev = seq;
        ready_flags[rank * MGPU_FLAG_STRIDE] = seq;
        if (!mgpu_wait_for_peers(ready_flags, seq, world_size, ready_flags - MGPU_BARRIER_WORD)) return;
        __threadfence_system();
    }
}

// Multi-CTA 128-bit vectorized (`uint4`, 8 BF16 elements/thread) FP32 AllReduce sum across
// `world_size` buffers (+ optional `residual_bf16`), with scalar fallback/tail for arbitrary `count`.
__global__ void mgpu_reduce_peers_bf16_kernel(
    MgpuPeerPtrs8 peer_srcs,
    const __nv_bfloat16* __restrict__ residual_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int world_size,
    int64_t count,
    int aligned_vec8
) {
    if (aligned_vec8) {
        const int64_t vec_count = count >> 3;
        const int64_t v_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (v_idx < vec_count) {
            float acc[8];
            if (residual_bf16 != nullptr) {
                uint4 rv = reinterpret_cast<const uint4*>(residual_bf16)[v_idx];
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = __bfloat162float(rb[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] = 0.0f;
            }
            for (int p = 0; p < world_size; ++p) {
                uint4 sv = reinterpret_cast<const uint4*>(peer_srcs.p[p])[v_idx];
                const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] += __bfloat162float(sb[k]);
            }
            uint4 ov;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int k = 0; k < 8; ++k) ob[k] = __float2bfloat16_rn(acc[k]);
            reinterpret_cast<uint4*>(out_bf16)[v_idx] = ov;
            return;
        }
        const int64_t tail_idx = (vec_count << 3) + (v_idx - vec_count);
        if (tail_idx < count) {
            float acc = residual_bf16 ? __bfloat162float(residual_bf16[tail_idx]) : 0.0f;
            for (int p = 0; p < world_size; ++p) {
                const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(peer_srcs.p[p]);
                acc += __bfloat162float(src[tail_idx]);
            }
            out_bf16[tail_idx] = __float2bfloat16_rn(acc);
        }
        return;
    }

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float acc = residual_bf16 ? __bfloat162float(residual_bf16[idx]) : 0.0f;
    for (int p = 0; p < world_size; ++p) {
        const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(peer_srcs.p[p]);
        acc += __bfloat162float(src[idx]);
    }
    out_bf16[idx] = __float2bfloat16_rn(acc);
}

// 1-CTA low-latency AllReduce summing FP32 partial outputs across `world_size` ranks (+ optional
// `residual_bf16`) and rounding to BF16 ONCE (`0` intermediate BF16 partial rounding loss!).
__global__ void mgpu_allreduce_1cta_f32_to_bf16_kernel(
    const float* __restrict__ local_src_f32,
    const __nv_bfloat16* __restrict__ residual_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    MgpuPeerPtrs8 ring_bases,
    uint64_t* __restrict__ local_seq_dev,
    volatile uint64_t* __restrict__ ready_flags,
    volatile uint64_t* __restrict__ ack_flags,
    int rank,
    int world_size,
    int slot_stride_f32_elems,
    int count
) {
    __shared__ uint64_t s_seq;
    __shared__ int s_slot;
    bool aborted = false;
    if (threadIdx.x == 0) {
        uint64_t seq = (*local_seq_dev) + 1ULL;
        *local_seq_dev = seq;
        s_seq = seq;
        s_slot = (int)(seq & (uint64_t)(MGPU_RING_SLOTS - 1));
        if (seq > (uint64_t)MGPU_RING_SLOTS) {
            uint64_t need_ack = seq - (uint64_t)MGPU_RING_SLOTS;
            aborted = !mgpu_wait_for_peers(ack_flags, need_ack, world_size, ready_flags);
        }
    }
    if (__syncthreads_or(aborted)) return;

    const int slot_off = s_slot * slot_stride_f32_elems;
    float* my_ring = reinterpret_cast<float*>(ring_bases.p[rank]) + slot_off;
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        my_ring[i] = local_src_f32[i];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        ready_flags[rank * MGPU_FLAG_STRIDE] = s_seq;
        aborted = !mgpu_wait_for_peers(ready_flags, s_seq, world_size, ready_flags);
        __threadfence_system();
    }
    if (__syncthreads_or(aborted)) return;

    for (int i = threadIdx.x; i < count; i += blockDim.x) {
        float acc = residual_bf16 ? __bfloat162float(residual_bf16[i]) : 0.0f;
        for (int p = 0; p < world_size; ++p) {
            const float* pr = reinterpret_cast<const float*>(ring_bases.p[p]) + slot_off;
            acc += pr[i];
        }
        out_bf16[i] = __float2bfloat16_rn(acc);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        __threadfence_system();
        ack_flags[rank * MGPU_FLAG_STRIDE] = s_seq;
    }
}

// Multi-CTA 128-bit vectorized (`float4`, 4 FP32 elements/thread) AllReduce sum across
// `world_size` FP32 partial buffers (+ optional `residual_bf16`), rounding to BF16 ONCE.
__global__ void mgpu_reduce_peers_f32_to_bf16_kernel(
    MgpuPeerPtrs8 peer_srcs_f32,
    const __nv_bfloat16* __restrict__ residual_bf16,
    __nv_bfloat16* __restrict__ out_bf16,
    int world_size,
    int64_t count,
    int aligned_vec4
) {
    if (aligned_vec4) {
        const int64_t vec_count = count >> 2;
        const int64_t v_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (v_idx < vec_count) {
            float acc[4];
            if (residual_bf16 != nullptr) {
                uint2 rv = reinterpret_cast<const uint2*>(residual_bf16)[v_idx];
                const __nv_bfloat16* rb = reinterpret_cast<const __nv_bfloat16*>(&rv);
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = __bfloat162float(rb[k]);
            } else {
                #pragma unroll
                for (int k = 0; k < 4; ++k) acc[k] = 0.0f;
            }
            for (int p = 0; p < world_size; ++p) {
                float4 sv = reinterpret_cast<const float4*>(peer_srcs_f32.p[p])[v_idx];
                acc[0] += sv.x;
                acc[1] += sv.y;
                acc[2] += sv.z;
                acc[3] += sv.w;
            }
            uint2 ov;
            __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; ++k) ob[k] = __float2bfloat16_rn(acc[k]);
            reinterpret_cast<uint2*>(out_bf16)[v_idx] = ov;
            return;
        }
        const int64_t tail_idx = (vec_count << 2) + (v_idx - vec_count);
        if (tail_idx < count) {
            float acc = residual_bf16 ? __bfloat162float(residual_bf16[tail_idx]) : 0.0f;
            for (int p = 0; p < world_size; ++p) {
                const float* src = reinterpret_cast<const float*>(peer_srcs_f32.p[p]);
                acc += src[tail_idx];
            }
            out_bf16[tail_idx] = __float2bfloat16_rn(acc);
        }
        return;
    }

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) return;
    float acc = residual_bf16 ? __bfloat162float(residual_bf16[idx]) : 0.0f;
    for (int p = 0; p < world_size; ++p) {
        const float* src = reinterpret_cast<const float*>(peer_srcs_f32.p[p]);
        acc += src[idx];
    }
    out_bf16[idx] = __float2bfloat16_rn(acc);
}

// `CUgraph`-capturable TP token broadcast: Rank 0 publishes `*cur_tok_dev` into `tok_ring[slot]`;
// Ranks `1..world_size-1` wait and update `*cur_tok_dev`, `gen_ids_dev[*step_idx_dev]`, `*step_idx_dev`, and `*cache_pos_dev`.
__global__ void mgpu_bcast_sampled_token_kernel(
    int32_t* __restrict__ cur_tok_dev,
    int32_t* __restrict__ gen_ids_dev,
    int32_t* __restrict__ step_idx_dev,
    int32_t* __restrict__ cache_pos_dev,
    volatile int32_t* __restrict__ tok_ring,
    uint64_t* __restrict__ local_tok_seq_dev,
    volatile uint64_t* __restrict__ tok_ready_flag,
    int rank,
    int max_steps
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    uint64_t seq = (*local_tok_seq_dev) + 1ULL;
    *local_tok_seq_dev = seq;
    int slot = (int)(seq & (uint64_t)(MGPU_RING_SLOTS - 1));
    if (rank == 0) {
        tok_ring[slot] = *cur_tok_dev;
        __threadfence_system();
        *tok_ready_flag = seq;
    } else {
        while (*tok_ready_flag < seq) {
            __nanosleep(32);
        }
        __threadfence_system();
        int32_t chosen = tok_ring[slot];
        *cur_tok_dev = chosen;
        int32_t step = *step_idx_dev;
        if (step >= 0 && step < max_steps) {
            gen_ids_dev[step] = chosen;
        }
        *step_idx_dev = step + 1;
        *cache_pos_dev = *cache_pos_dev + 1;
    }
}

// Ulysses Forward AllToAll P2P Scatter:
// Reads local `[B, S_local, H_total, D]` (with optional input `src_s_stride` e.g. `3 * H_total * D` directly from fused QKV)
// and writes each head partition `p in 0..P` directly into peer `p`'s receive buffer `[B, S_total, H_local, D]`
// at `s_dst = rank * S_local + s_local`! Zero intermediate transpose buffers!
__global__ void ulysses_scatter_seq_to_heads_p2p_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    MgpuPeerPtrs8 peer_recv_bufs,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int h_total = world_size * h_local;
    const int s_total = world_size * s_local;
    const int hd_local = h_local * head_dim;
    const int64_t total = (int64_t)b_count * s_local * h_total * head_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = (int)(idx % head_dim);
    int64_t t1 = idx / head_dim;
    int h = (int)(t1 % h_total);
    int64_t t2 = t1 / h_total;
    int sl = (int)(t2 % s_local);
    int b = (int)(t2 / s_local);

    int dst_peer = h / h_local;
    int hl = h % h_local;
    int s_global = rank * s_local + sl;

    const int64_t src_off = (int64_t)b * src_b_stride + (int64_t)sl * src_s_stride + (int64_t)h * head_dim + d;
    const int64_t dst_off = (((int64_t)b * s_total + s_global) * hd_local) + (int64_t)hl * head_dim + d;
    __nv_bfloat16* peer_dst = reinterpret_cast<__nv_bfloat16*>(peer_recv_bufs.p[dst_peer]);
    peer_dst[dst_off] = src_bf16[src_off];
}

// Ulysses Reverse AllToAll P2P Scatter:
// Reads local attention output `[B, S_total, H_local, D]` and scatters each sequence slice `p in 0..P`
// directly into peer `p`'s output buffer `[B, S_local, H_total, D]` at `h_dst = rank * H_local + h_local`.
__global__ void ulysses_scatter_heads_to_seq_p2p_bf16_kernel(
    const __nv_bfloat16* __restrict__ local_attn_bf16,
    MgpuPeerPtrs8 peer_out_bufs,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int s_total = world_size * s_local;
    const int hd_local = h_local * head_dim;
    const int64_t total = (int64_t)b_count * s_total * hd_local;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int d = (int)(idx % head_dim);
    int64_t t1 = idx / head_dim;
    int hl = (int)(t1 % h_local);
    int64_t t2 = t1 / h_local;
    int sg = (int)(t2 % s_total);
    int b = (int)(t2 / s_total);

    int dst_peer = sg / s_local;
    int sl = sg % s_local;
    int h_global = rank * h_local + hl;

    const int64_t dst_off = (int64_t)b * dst_b_stride + (int64_t)sl * dst_s_stride + (int64_t)h_global * head_dim + d;
    __nv_bfloat16* peer_dst = reinterpret_cast<__nv_bfloat16*>(peer_out_bufs.p[dst_peer]);
    peer_dst[dst_off] = local_attn_bf16[idx];
}

} // namespace

extern "C" {

void dk_mgpu_allreduce_1cta_bf16(
    const void* local_src,
    const void* residual_bf16,
    void* out_bf16,
    void* const* ring_bases_host,
    uint64_t* local_seq_dev,
    uint64_t* ready_flags_dev,
    uint64_t* ack_flags_dev,
    int rank,
    int world_size,
    int slot_stride_elems,
    int count,
    void* stream
) {
    if (count <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = ring_bases_host[i];
    mgpu_allreduce_1cta_bf16_kernel<<<1, 512, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)local_src,
        (const __nv_bfloat16*)residual_bf16,
        (__nv_bfloat16*)out_bf16,
        ptrs,
        local_seq_dev,
        ready_flags_dev,
        ack_flags_dev,
        rank,
        world_size,
        slot_stride_elems,
        count
    );
}

void dk_mgpu_system_barrier(
    uint64_t* local_seq_dev,
    uint64_t* ready_flags_dev,
    int rank,
    int world_size,
    void* stream
) {
    if (world_size <= 1) return;
    mgpu_system_barrier_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        local_seq_dev, ready_flags_dev, rank, world_size
    );
}

void dk_mgpu_reduce_peers_bf16(
    void* const* peer_srcs_host,
    const void* residual_bf16,
    void* out_bf16,
    int world_size,
    int64_t count,
    void* stream
) {
    if (count <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    uintptr_t mask = reinterpret_cast<uintptr_t>(out_bf16)
        | reinterpret_cast<uintptr_t>(residual_bf16);
    for (int i = 0; i < world_size; ++i) {
        ptrs.p[i] = peer_srcs_host[i];
        mask |= reinterpret_cast<uintptr_t>(peer_srcs_host[i]);
    }
    const int aligned_vec8 = ((mask & 15u) == 0u) ? 1 : 0;
    const int64_t work_items = aligned_vec8 ? ((count >> 3) + (count & 7)) : count;
    unsigned int blocks = (unsigned int)((work_items + 255) / 256);
    mgpu_reduce_peers_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        ptrs, (const __nv_bfloat16*)residual_bf16, (__nv_bfloat16*)out_bf16, world_size, count, aligned_vec8
    );
}

void dk_mgpu_allreduce_1cta_f32_to_bf16(
    const float* local_src_f32,
    const void* residual_bf16,
    void* out_bf16,
    void* const* ring_bases_host,
    uint64_t* local_seq_dev,
    uint64_t* ready_flags_dev,
    uint64_t* ack_flags_dev,
    int rank,
    int world_size,
    int slot_stride_f32_elems,
    int count,
    void* stream
) {
    if (count <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = ring_bases_host[i];
    mgpu_allreduce_1cta_f32_to_bf16_kernel<<<1, 512, 0, (cudaStream_t)stream>>>(
        local_src_f32,
        (const __nv_bfloat16*)residual_bf16,
        (__nv_bfloat16*)out_bf16,
        ptrs,
        local_seq_dev,
        ready_flags_dev,
        ack_flags_dev,
        rank,
        world_size,
        slot_stride_f32_elems,
        count
    );
}

void dk_mgpu_reduce_peers_f32_to_bf16(
    void* const* peer_srcs_f32_host,
    const void* residual_bf16,
    void* out_bf16,
    int world_size,
    int64_t count,
    void* stream
) {
    if (count <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    uintptr_t f32_mask = 0u;
    for (int i = 0; i < world_size; ++i) {
        ptrs.p[i] = peer_srcs_f32_host[i];
        f32_mask |= reinterpret_cast<uintptr_t>(peer_srcs_f32_host[i]);
    }
    uintptr_t bf16_mask = reinterpret_cast<uintptr_t>(out_bf16)
        | reinterpret_cast<uintptr_t>(residual_bf16);
    const int aligned_vec4 = (((f32_mask & 15u) == 0u) && ((bf16_mask & 7u) == 0u)) ? 1 : 0;
    const int64_t work_items = aligned_vec4 ? ((count >> 2) + (count & 3)) : count;
    unsigned int blocks = (unsigned int)((work_items + 255) / 256);
    mgpu_reduce_peers_f32_to_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        ptrs, (const __nv_bfloat16*)residual_bf16, (__nv_bfloat16*)out_bf16, world_size, count, aligned_vec4
    );
}

void dk_mgpu_bcast_sampled_token(
    int32_t* cur_tok_dev,
    int32_t* gen_ids_dev,
    int32_t* step_idx_dev,
    int32_t* cache_pos_dev,
    int32_t* tok_ring_dev,
    uint64_t* local_tok_seq_dev,
    uint64_t* tok_ready_flag_dev,
    int rank,
    int max_steps,
    void* stream
) {
    mgpu_bcast_sampled_token_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
        cur_tok_dev, gen_ids_dev, step_idx_dev, cache_pos_dev,
        tok_ring_dev, local_tok_seq_dev, tok_ready_flag_dev, rank, max_steps
    );
}

void dk_ulysses_scatter_seq_to_heads_p2p_bf16(
    const void* src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    void* const* peer_recv_bufs_host,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim,
    void* stream
) {
    int64_t total = (int64_t)b_count * s_local * (world_size * h_local) * head_dim;
    if (total <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = peer_recv_bufs_host[i];
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    ulysses_scatter_seq_to_heads_p2p_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, src_b_stride, src_s_stride, ptrs,
        rank, world_size, b_count, s_local, h_local, head_dim
    );
}

void dk_ulysses_scatter_heads_to_seq_p2p_bf16(
    const void* local_attn_bf16,
    void* const* peer_out_bufs_host,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim,
    void* stream
) {
    int64_t total = (int64_t)b_count * (world_size * s_local) * h_local * head_dim;
    if (total <= 0 || world_size <= 0 || world_size > 8) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = peer_out_bufs_host[i];
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    ulysses_scatter_heads_to_seq_p2p_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)local_attn_bf16, ptrs, dst_b_stride, dst_s_stride,
        rank, world_size, b_count, s_local, h_local, head_dim
    );
}

} // extern "C"

namespace {

__device__ __forceinline__ float sample_mask_bilinear_align_false(
    const float* __restrict__ mask_f32,
    int mf,
    int h_mask,
    int w_mask,
    int h_dst,
    int w_dst,
    int yi,
    int xi
) {
    const float* plane = mask_f32 + (int64_t)mf * h_mask * w_mask;
    if (h_mask == h_dst && w_mask == w_dst) {
        return plane[yi * w_mask + xi];
    }
    float fy = ((float)yi + 0.5f) * ((float)h_mask / (float)h_dst) - 0.5f;
    float fx = ((float)xi + 0.5f) * ((float)w_mask / (float)w_dst) - 0.5f;
    int y0 = (int)floorf(fy);
    int x0 = (int)floorf(fx);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    int y1 = y0 + 1;
    int x1 = x0 + 1;
    y0 = y0 < 0 ? 0 : (y0 >= h_mask ? h_mask - 1 : y0);
    y1 = y1 < 0 ? 0 : (y1 >= h_mask ? h_mask - 1 : y1);
    x0 = x0 < 0 ? 0 : (x0 >= w_mask ? w_mask - 1 : x0);
    x1 = x1 < 0 ? 0 : (x1 >= w_mask ? w_mask - 1 : x1);
    float v00 = plane[y0 * w_mask + x0];
    float v01 = plane[y0 * w_mask + x1];
    float v10 = plane[y1 * w_mask + x0];
    float v11 = plane[y1 * w_mask + x1];
    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    return top + wy * (bot - top);
}

__global__ void relu_vec8_bf16_kernel(
    const uint4* __restrict__ x_v8,
    uint4* __restrict__ out_v8,
    int64_t n_v8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_v8) return;
    uint4 u = x_v8[idx];
    const __nv_bfloat16* s = reinterpret_cast<const __nv_bfloat16*>(&u);
    uint4 r;
    __nv_bfloat16* d = reinterpret_cast<__nv_bfloat16*>(&r);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float v = __bfloat162float(s[k]);
        d[k] = __float2bfloat16(v > 0.0f ? v : 0.0f);
    }
    out_v8[idx] = r;
}

__global__ void relu_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    out[idx] = __float2bfloat16(v > 0.0f ? v : 0.0f);
}

__global__ void accum_modulated_control_vec8_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_tok_offset,
    const float* __restrict__ d_lane_frame_scales,
    const float* __restrict__ d_block_weights,
    int block_idx,
    float scalar_block_weight,
    const float* __restrict__ d_mask_f32,
    int src_b,
    int f,
    int h_dst,
    int w_dst,
    int c,
    int c_v8,
    int mask_f,
    int h_mask,
    int w_mask,
    int accumulate,
    int64_t total_v8
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_v8) return;
    int cv = (int)(idx % c_v8);
    int64_t rem = idx / c_v8;
    int hw = h_dst * w_dst;
    int fhw = f * hw;
    int tok = (int)(rem % fhw);
    int lane = (int)(rem / fhw);
    int fi = tok / hw;
    int sp = tok - fi * hw;

    float sc = (d_lane_frame_scales != nullptr) ? d_lane_frame_scales[lane * f + fi] : 1.0f;
    sc *= (d_block_weights != nullptr) ? d_block_weights[block_idx] : scalar_block_weight;
    if (d_mask_f32 != nullptr && mask_f > 0 && h_mask > 0 && w_mask > 0) {
        int yi = sp / w_dst;
        int xi = sp - yi * w_dst;
        sc *= sample_mask_bilinear_align_false(d_mask_f32, fi % mask_f, h_mask, w_mask, h_dst, w_dst, yi, xi);
    }

    int s_lane = (src_b <= 1) ? 0 : (lane % src_b);
    const uint4* s_ptr = reinterpret_cast<const uint4*>(src_bf16 + (int64_t)s_lane * src_b_stride + (int64_t)tok * c) + cv;
    uint4* d_ptr = reinterpret_cast<uint4*>(dst_bf16 + (int64_t)lane * dst_b_stride + (dst_tok_offset + tok) * c) + cv;

    if (accumulate != 0 && sc == 0.0f) {
        return;
    }
    uint4 su = *s_ptr;
    const __nv_bfloat16* sv = reinterpret_cast<const __nv_bfloat16*>(&su);
    uint4 out_u;
    __nv_bfloat16* ov = reinterpret_cast<__nv_bfloat16*>(&out_u);
    if (accumulate != 0) {
        uint4 du = *d_ptr;
        const __nv_bfloat16* dv = reinterpret_cast<const __nv_bfloat16*>(&du);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = __float2bfloat16(__bfloat162float(dv[k]) + sc * __bfloat162float(sv[k]));
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ov[k] = __float2bfloat16(sc * __bfloat162float(sv[k]));
        }
    }
    *d_ptr = out_u;
}

__global__ void accum_modulated_control_scalar_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_tok_offset,
    const float* __restrict__ d_lane_frame_scales,
    const float* __restrict__ d_block_weights,
    int block_idx,
    float scalar_block_weight,
    const float* __restrict__ d_mask_f32,
    int src_b,
    int f,
    int h_dst,
    int w_dst,
    int c,
    int mask_f,
    int h_mask,
    int w_mask,
    int accumulate,
    int64_t total
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int ch = (int)(idx % c);
    int64_t rem = idx / c;
    int hw = h_dst * w_dst;
    int fhw = f * hw;
    int tok = (int)(rem % fhw);
    int lane = (int)(rem / fhw);
    int fi = tok / hw;
    int sp = tok - fi * hw;

    float sc = (d_lane_frame_scales != nullptr) ? d_lane_frame_scales[lane * f + fi] : 1.0f;
    sc *= (d_block_weights != nullptr) ? d_block_weights[block_idx] : scalar_block_weight;
    if (d_mask_f32 != nullptr && mask_f > 0 && h_mask > 0 && w_mask > 0) {
        int yi = sp / w_dst;
        int xi = sp - yi * w_dst;
        sc *= sample_mask_bilinear_align_false(d_mask_f32, fi % mask_f, h_mask, w_mask, h_dst, w_dst, yi, xi);
    }

    int s_lane = (src_b <= 1) ? 0 : (lane % src_b);
    int64_t s_off = (int64_t)s_lane * src_b_stride + (int64_t)tok * c + ch;
    int64_t d_off = (int64_t)lane * dst_b_stride + (dst_tok_offset + tok) * c + ch;
    float val = sc * __bfloat162float(src_bf16[s_off]);
    if (accumulate != 0) {
        if (sc == 0.0f) return;
        val += __bfloat162float(dst_bf16[d_off]);
    }
    dst_bf16[d_off] = __float2bfloat16(val);
}

__global__ void adain_spatial_blend_bf16_kernel(
    __nv_bfloat16* __restrict__ x_bf16,
    int64_t x_b_stride,
    const __nv_bfloat16* __restrict__ ref_bf16,
    int64_t ref_b_stride,
    const float* __restrict__ d_lane_scales,
    const float* __restrict__ d_block_weights,
    int block_idx,
    float scalar_block_weight,
    const float* __restrict__ d_mask_f32,
    int ref_b,
    int h_dst,
    int w_dst,
    int s_ref,
    int c,
    int h_mask,
    int w_mask,
    float eps
) {
    int lane = (int)blockIdx.x;
    int ch = (int)blockIdx.y;
    float alpha_base = (d_lane_scales != nullptr) ? d_lane_scales[lane] : 1.0f;
    alpha_base *= (d_block_weights != nullptr) ? d_block_weights[block_idx] : scalar_block_weight;
    if (fabsf(alpha_base) < 1e-8f) return;

    int s_x = h_dst * w_dst;
    if (s_x <= 0 || s_ref <= 0) return;
    int r_lane = (ref_b <= 1) ? 0 : (lane % ref_b);
    __nv_bfloat16* x_base = x_bf16 + (int64_t)lane * x_b_stride + ch;
    const __nv_bfloat16* r_base = ref_bf16 + (int64_t)r_lane * ref_b_stride + ch;

    __shared__ float smem[4][8]; // 4 stats x 8 warps
    int tid = (int)threadIdx.x;
    int warp = tid >> 5;
    int lane_id = tid & 31;

    float sum_x = 0.0f, sq_x = 0.0f;
    for (int s = tid; s < s_x; s += 256) {
        float v = __bfloat162float(x_base[(int64_t)s * c]);
        sum_x += v;
        sq_x += v * v;
    }
    float sum_r = 0.0f, sq_r = 0.0f;
    for (int sr = tid; sr < s_ref; sr += 256) {
        float v = __bfloat162float(r_base[(int64_t)sr * c]);
        sum_r += v;
        sq_r += v * v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_x += __shfl_down_sync(0xffffffffu, sum_x, off);
        sq_x += __shfl_down_sync(0xffffffffu, sq_x, off);
        sum_r += __shfl_down_sync(0xffffffffu, sum_r, off);
        sq_r += __shfl_down_sync(0xffffffffu, sq_r, off);
    }
    if (lane_id == 0) {
        smem[0][warp] = sum_x;
        smem[1][warp] = sq_x;
        smem[2][warp] = sum_r;
        smem[3][warp] = sq_r;
    }
    __syncthreads();
    if (warp == 0) {
        float vx0 = (lane_id < 8) ? smem[0][lane_id] : 0.0f;
        float vx1 = (lane_id < 8) ? smem[1][lane_id] : 0.0f;
        float vr0 = (lane_id < 8) ? smem[2][lane_id] : 0.0f;
        float vr1 = (lane_id < 8) ? smem[3][lane_id] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            vx0 += __shfl_down_sync(0xffffffffu, vx0, off);
            vx1 += __shfl_down_sync(0xffffffffu, vx1, off);
            vr0 += __shfl_down_sync(0xffffffffu, vr0, off);
            vr1 += __shfl_down_sync(0xffffffffu, vr1, off);
        }
        if (lane_id == 0) {
            float mu_x = vx0 / (float)s_x;
            float var_x = fmaxf(0.0f, vx1 / (float)s_x - mu_x * mu_x);
            float mu_r = vr0 / (float)s_ref;
            float var_r = fmaxf(0.0f, vr1 / (float)s_ref - mu_r * mu_r);
            smem[0][0] = mu_x;
            smem[1][0] = rsqrtf(var_x + eps);
            smem[2][0] = mu_r;
            smem[3][0] = sqrtf(var_r + eps);
        }
    }
    __syncthreads();

    float mu_x = smem[0][0];
    float inv_std_x = smem[1][0];
    float mu_r = smem[2][0];
    float std_r = smem[3][0];

    for (int s = tid; s < s_x; s += 256) {
        float a = alpha_base;
        if (d_mask_f32 != nullptr && h_mask > 0 && w_mask > 0) {
            int yi = s / w_dst;
            int xi = s - yi * w_dst;
            a *= sample_mask_bilinear_align_false(d_mask_f32, 0, h_mask, w_mask, h_dst, w_dst, yi, xi);
        }
        float xv = __bfloat162float(x_base[(int64_t)s * c]);
        float styled = (xv - mu_x) * inv_std_x * std_r + mu_r;
        x_base[(int64_t)s * c] = __float2bfloat16(xv + a * (styled - xv));
    }
}

__global__ void patchify_2d_nchw_f32_kernel(
    const float* __restrict__ src_nchw,
    float* __restrict__ dst_patches,
    int b_count,
    int c_in,
    int h_in,
    int w_in,
    int p
) {
    int h_p = h_in / p;
    int w_p = w_in / p;
    int num_tok = h_p * w_p;
    int patch_vol = p * p;
    int feat_dim = c_in * patch_vol;
    int64_t total = (int64_t)b_count * num_tok * feat_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int feat = (int)(idx % feat_dim);
    int64_t rem = idx / feat_dim;
    int tok = (int)(rem % num_tok);
    int b = (int)(rem / num_tok);

    int c = feat / patch_vol;
    int pv = feat - c * patch_vol;
    int qh = pv / p;
    int qw = pv - qh * p;

    int hp = tok / w_p;
    int wp = tok - hp * w_p;
    int hi = hp * p + qh;
    int wi = wp * p + qw;

    int64_t src_off = (((int64_t)b * c_in + c) * h_in + hi) * w_in + wi;
    dst_patches[idx] = src_nchw[src_off];
}

__global__ void vision_act_f32_kernel(
    const float* __restrict__ x,
    float* __restrict__ out,
    int64_t n,
    int act_mode
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = x[idx];
    float y;
    if (act_mode == 0) {
        y = 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
    } else if (act_mode == 1) {
        y = v / (1.0f + expf(-1.702f * v));
    } else {
        float inner = 0.79788456080286535588f * (v + 0.044715f * v * v * v);
        y = 0.5f * v * (1.0f + tanhf(inner));
    }
    out[idx] = y;
}

__global__ void strided_sdpa_f32_kernel(
    const float* __restrict__ q,
    int64_t q_s_stride,
    const float* __restrict__ k,
    int64_t k_s_stride,
    const float* __restrict__ v,
    int64_t v_s_stride,
    float* __restrict__ out,
    int s_len,
    int heads,
    int head_dim,
    float sm_scale,
    int is_causal
) {
    int qi = (int)blockIdx.x;
    int hi = (int)blockIdx.y;
    int bi = (int)blockIdx.z;
    if (qi >= s_len) return;

    __shared__ float s_q[128];
    __shared__ float s_wmax[4];
    __shared__ float s_wsum[4];
    __shared__ float s_vacc[4 * 128];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const float* q_ptr = q + ((int64_t)bi * s_len + qi) * q_s_stride + (int64_t)hi * head_dim;
    if (tid < head_dim) {
        s_q[tid] = q_ptr[tid] * sm_scale;
    }
    __syncthreads();

    int k_limit = (is_causal != 0) ? (qi + 1) : s_len;
    if (k_limit <= 0) k_limit = 1;

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int ki = wid; ki < k_limit; ki += 4) {
        const float* k_ptr = k + ((int64_t)bi * s_len + ki) * k_s_stride + (int64_t)hi * head_dim;
        float dot = 0.0f;
        if (lane < head_dim) dot = fmaf(s_q[lane], k_ptr[lane], dot);
        if (lane + 32 < head_dim) dot = fmaf(s_q[lane + 32], k_ptr[lane + 32], dot);
        if (lane + 64 < head_dim) dot = fmaf(s_q[lane + 64], k_ptr[lane + 64], dot);
        if (lane + 96 < head_dim) dot = fmaf(s_q[lane + 96], k_ptr[lane + 96], dot);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, off);
        }

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i <= -1e29f) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const float* v_ptr = v + ((int64_t)bi * s_len + ki) * v_s_stride + (int64_t)hi * head_dim;
        if (lane < head_dim) acc0 = acc0 * alpha + p * v_ptr[lane];
        if (lane + 32 < head_dim) acc1 = acc1 * alpha + p * v_ptr[lane + 32];
        if (lane + 64 < head_dim) acc2 = acc2 * alpha + p * v_ptr[lane + 64];
        if (lane + 96 < head_dim) acc3 = acc3 * alpha + p * v_ptr[lane + 96];
    }

    if (lane == 0) {
        s_wmax[wid] = m_i;
        s_wsum[wid] = l_i;
    }
    if (lane < head_dim) s_vacc[wid * 128 + lane] = acc0;
    if (lane + 32 < head_dim) s_vacc[wid * 128 + lane + 32] = acc1;
    if (lane + 64 < head_dim) s_vacc[wid * 128 + lane + 64] = acc2;
    if (lane + 96 < head_dim) s_vacc[wid * 128 + lane + 96] = acc3;
    __syncthreads();

    float m_global = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
    float w0 = (s_wsum[0] > 0.0f) ? expf(s_wmax[0] - m_global) : 0.0f;
    float w1 = (s_wsum[1] > 0.0f) ? expf(s_wmax[1] - m_global) : 0.0f;
    float w2 = (s_wsum[2] > 0.0f) ? expf(s_wmax[2] - m_global) : 0.0f;
    float w3 = (s_wsum[3] > 0.0f) ? expf(s_wmax[3] - m_global) : 0.0f;
    float l_global = s_wsum[0] * w0 + s_wsum[1] * w1 + s_wsum[2] * w2 + s_wsum[3] * w3;
    float inv_l = (l_global > 0.0f) ? (1.0f / l_global) : 0.0f;

    if (tid < head_dim) {
        float val = (s_vacc[0 * 128 + tid] * w0
                   + s_vacc[1 * 128 + tid] * w1
                   + s_vacc[2 * 128 + tid] * w2
                   + s_vacc[3 * 128 + tid] * w3) * inv_l;
        float* o_ptr = out + ((int64_t)bi * s_len + qi) * (heads * head_dim) + (int64_t)hi * head_dim;
        o_ptr[tid] = val;
    }
}

} // namespace

extern "C" {

void dk_relu_bf16(
    const void* x_bf16,
    void* out_bf16,
    int64_t n,
    void* stream
) {
    if (n <= 0) return;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if ((n & 7) == 0 && (((uintptr_t)x_bf16 | (uintptr_t)out_bf16) & 15u) == 0u) {
        int64_t n_v8 = n >> 3;
        relu_vec8_bf16_kernel<<<(unsigned int)((n_v8 + 255) / 256), 256, 0, cu_s>>>(
            (const uint4*)x_bf16, (uint4*)out_bf16, n_v8
        );
    } else {
        relu_scalar_bf16_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, cu_s>>>(
            (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)out_bf16, n
        );
    }
}

void dk_accum_modulated_control_bf16(
    const void* src_bf16,
    int64_t src_b_stride,
    void* dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_tok_offset,
    const float* d_lane_frame_scales,
    const float* d_block_weights,
    int block_idx,
    float scalar_block_weight,
    const float* d_mask_f32,
    int b_lanes,
    int src_b,
    int f,
    int h_dst,
    int w_dst,
    int c,
    int mask_f,
    int h_mask,
    int w_mask,
    int accumulate,
    void* stream
) {
    int64_t total = (int64_t)b_lanes * f * h_dst * w_dst * c;
    if (total <= 0) return;
    cudaStream_t cu_s = (cudaStream_t)stream;
    if ((c & 7) == 0 && ((src_b_stride | dst_b_stride) & 7) == 0 &&
        (((uintptr_t)src_bf16 | (uintptr_t)dst_bf16) & 15u) == 0u) {
        int64_t total_v8 = total >> 3;
        accum_modulated_control_vec8_bf16_kernel<<<(unsigned int)((total_v8 + 255) / 256), 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, src_b_stride,
            (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_tok_offset,
            d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight,
            d_mask_f32, src_b, f, h_dst, w_dst, c, c >> 3,
            mask_f, h_mask, w_mask, accumulate, total_v8
        );
        return;
    }
    accum_modulated_control_scalar_bf16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, cu_s>>>(
        (const __nv_bfloat16*)src_bf16, src_b_stride,
        (__nv_bfloat16*)dst_bf16, dst_b_stride, dst_tok_offset,
        d_lane_frame_scales, d_block_weights, block_idx, scalar_block_weight,
        d_mask_f32, src_b, f, h_dst, w_dst, c,
        mask_f, h_mask, w_mask, accumulate, total
    );
}

void dk_adain_spatial_blend_bf16(
    void* x_bf16,
    int64_t x_b_stride,
    const void* ref_bf16,
    int64_t ref_b_stride,
    const float* d_lane_scales,
    const float* d_block_weights,
    int block_idx,
    float scalar_block_weight,
    const float* d_mask_f32,
    int b_lanes,
    int ref_b,
    int h_dst,
    int w_dst,
    int s_ref,
    int c,
    int h_mask,
    int w_mask,
    float eps,
    void* stream
) {
    if (b_lanes <= 0 || c <= 0 || h_dst <= 0 || w_dst <= 0 || s_ref <= 0) return;
    dim3 grid((unsigned int)b_lanes, (unsigned int)c);
    adain_spatial_blend_bf16_kernel<<<grid, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16, x_b_stride,
        (const __nv_bfloat16*)ref_bf16, ref_b_stride,
        d_lane_scales, d_block_weights, block_idx, scalar_block_weight,
        d_mask_f32, ref_b, h_dst, w_dst, s_ref, c, h_mask, w_mask, eps
    );
}

void dk_patchify_2d_nchw_f32(
    const float* src_nchw,
    float* dst_patches,
    int b_count,
    int c_in,
    int h_in,
    int w_in,
    int patch_size,
    void* stream
) {
    if (b_count <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || patch_size <= 0) return;
    int h_p = h_in / patch_size;
    int w_p = w_in / patch_size;
    int64_t total = (int64_t)b_count * h_p * w_p * c_in * patch_size * patch_size;
    if (total <= 0) return;
    patchify_2d_nchw_f32_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        src_nchw, dst_patches, b_count, c_in, h_in, w_in, patch_size
    );
}

void dk_vision_act_f32(
    const float* x,
    float* out,
    int64_t n,
    int act_mode,
    void* stream
) {
    if (n <= 0) return;
    vision_act_f32_kernel<<<(unsigned int)((n + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        x, out, n, act_mode
    );
}

void dk_strided_sdpa_f32(
    const float* q,
    int64_t q_s_stride,
    const float* k,
    int64_t k_s_stride,
    const float* v,
    int64_t v_s_stride,
    float* out,
    int b_count,
    int s_len,
    int heads,
    int head_dim,
    float sm_scale,
    int is_causal,
    void* stream
) {
    if (b_count <= 0 || s_len <= 0 || heads <= 0 || head_dim <= 0 || head_dim > 128) return;
    dim3 grid((unsigned int)s_len, (unsigned int)heads, (unsigned int)b_count);
    strided_sdpa_f32_kernel<<<grid, 128, 0, (cudaStream_t)stream>>>(
        q, q_s_stride, k, k_s_stride, v, v_s_stride, out, s_len, heads, head_dim, sm_scale, is_causal
    );
}

} // extern "C"

namespace {

struct DkVitVaeFrameTask {
    int32_t fi;
    int32_t mode;     // 0 = Final, 1 = BlendPrevToFinal, 2 = RawOverlap
    int32_t dst_idx;
    int32_t prev_idx;
    float wa;
    float wb;
    float pad0;
    float pad1;
};

__global__ void vit_vae_post_quant_f16_kernel(
    const float* __restrict__ latent,     // [24, t_lat, hw]
    const float* __restrict__ pq_params,  // l_mean[24], l_std[24], pq_w[576], pq_b[24]
    __half* __restrict__ z_pq_f16,        // [z_t_padded * hw, 24]
    int t_lat,
    int z_t_padded,
    int hw
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)z_t_padded * hw;
    if (idx >= total) return;

    int ti = (int)(idx / hw);
    int p = (int)(idx - (int64_t)ti * hw);
    int src_t = ti < (t_lat - 1) ? ti : (t_lat - 1);

    const float* l_mean = pq_params;
    const float* l_std = pq_params + 24;
    const float* pq_w = pq_params + 48;
    const float* pq_b = pq_params + 48 + 576;

    float z_in[24];
    #pragma unroll
    for (int ci = 0; ci < 24; ++ci) {
        float raw = __half2float(__float2half(latent[((int64_t)ci * t_lat + src_t) * hw + p]));
        float m = __half2float(__float2half(l_mean[ci]));
        float s = __half2float(__float2half(l_std[ci]));
        z_in[ci] = __half2float(__float2half(raw * s + m));
    }

    __half* dst = z_pq_f16 + idx * 24;
    #pragma unroll
    for (int co = 0; co < 24; ++co) {
        float acc = pq_b[co];
        const float* w_row = pq_w + co * 24;
        #pragma unroll
        for (int ci = 0; ci < 24; ++ci) {
            acc += z_in[ci] * w_row[ci];
        }
        dst[co] = __float2half(acc);
    }
}

__global__ void vit_vae_gather_tiles_f16_kernel(
    const __half* __restrict__ z_pq_f16,      // [z_t_padded * hw, 24]
    const int32_t* __restrict__ tile_coords,  // [total_tiles, 4]: (zh0, zhl, zw0, zwl)
    __half* __restrict__ chunk_in_f16,        // [total_tiles, patches_per_tile, 24]
    int total_tiles,
    int ts,
    int clip_t,
    int tile_h_lat,
    int tile_w_lat,
    int h_lat,
    int w_lat
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int patches_per_tile = clip_t * tile_h_lat * tile_w_lat;
    int64_t total = (int64_t)total_tiles * patches_per_tile;
    if (idx >= total) return;

    int tile_idx = (int)(idx / patches_per_tile);
    int rem = (int)(idx - (int64_t)tile_idx * patches_per_tile);
    int wi = rem % tile_w_lat;
    int tmp = rem / tile_w_lat;
    int hi = tmp % tile_h_lat;
    int ti = tmp / tile_h_lat;

    int zh0 = tile_coords[tile_idx * 4 + 0];
    int zw0 = tile_coords[tile_idx * 4 + 2];
    int hw = h_lat * w_lat;
    int64_t src_px = (int64_t)(ts + ti) * hw + (int64_t)(zh0 + hi) * w_lat + (zw0 + wi);

    const uint4* src_v = reinterpret_cast<const uint4*>(z_pq_f16 + src_px * 24);
    uint4* dst_v = reinterpret_cast<uint4*>(chunk_in_f16 + idx * 24);
    dst_v[0] = src_v[0];
    dst_v[1] = src_v[1];
    dst_v[2] = src_v[2];
}

__global__ void vit_vae_pack_embed_tokens_f16_kernel(
    const __half* __restrict__ embed_patches, // [b_tiles, patches_per_tile, dim]
    const __half* __restrict__ reg_tokens,    // [num_reg, dim]
    __half* __restrict__ dst_h,               // [b_tiles, s_tok, dim]
    int b_tiles,
    int patches_per_tile,
    int num_reg,
    int s_tok,
    int dim
) {
    int vec_dim = dim >> 3; // 8 halfs (16 bytes) per uint4
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_tiles * s_tok * vec_dim;
    if (idx >= total) return;

    int v = (int)(idx % vec_dim);
    int64_t row = idx / vec_dim;
    int tok = (int)(row % s_tok);
    int bt = (int)(row / s_tok);

    uint4 val;
    if (tok < patches_per_tile) {
        int64_t s_off = ((int64_t)bt * patches_per_tile + tok) * vec_dim + v;
        val = reinterpret_cast<const uint4*>(embed_patches)[s_off];
    } else if (tok < patches_per_tile + num_reg) {
        int r_tok = tok - patches_per_tile;
        val = reinterpret_cast<const uint4*>(reg_tokens)[(int64_t)r_tok * vec_dim + v];
    } else {
        val = make_uint4(0u, 0u, 0u, 0u);
    }
    reinterpret_cast<uint4*>(dst_h)[idx] = val;
}

__global__ void vit_vae_unpatch_blend_tile_f16_kernel(
    const __half* __restrict__ proj_tile,
    int pt_ratio,
    int proj_out_d,
    int zhl,
    int zwl,
    int tile_i,
    int tile_j,
    int n_y,
    int n_x,
    int x0,
    int out_y,
    int out_x,
    int out_h,
    int out_w,
    int prev_ov_h,
    int next_ov_h,
    int prev_ov_w,
    int next_ov_w,
    int max_th,
    int max_y_ov,
    int max_x_ov,
    const float* __restrict__ strip_prev,
    float* __restrict__ strip_curr,
    const float* __restrict__ left_prev,
    float* __restrict__ left_curr,
    const float* __restrict__ prev_temporal_ov,
    float* __restrict__ chunk_final_out,
    float* __restrict__ next_temporal_ov,
    const DkVitVaeFrameTask* __restrict__ tasks,
    int num_active_frames
) {
    const int th = zhl * 16;
    const int tw = zwl * 16;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)num_active_frames * th * tw;
    if (idx >= total) return;

    const int wi = (int)(idx % tw);
    const int64_t t0 = idx / tw;
    const int hi = (int)(t0 % th);
    const int kf = (int)(t0 / th);

    const DkVitVaeFrameTask task = tasks[kf];
    const int fi = task.fi;
    const int ti = fi / pt_ratio;
    const int pt = fi - ti * pt_ratio;

    const int hi_lat = hi >> 4;
    const int ph = hi & 15;
    const int wi_lat = wi >> 4;
    const int pw_i = wi & 15;
    const int p_idx = (ti * zhl + hi_lat) * zwl + wi_lat;
    const __half* p_src = proj_tile + (int64_t)p_idx * proj_out_d;

    float r = __half2float(p_src[((0 * pt_ratio + pt) * 16 + ph) * 16 + pw_i]);
    float g = __half2float(p_src[((1 * pt_ratio + pt) * 16 + ph) * 16 + pw_i]);
    float b = __half2float(p_src[((2 * pt_ratio + pt) * 16 + ph) * 16 + pw_i]);

    if (tile_i > 0 && prev_ov_h > 0) {
        int ext_h = prev_ov_h < th ? prev_ov_h : th;
        if (hi < ext_h) {
            int a_h0 = prev_ov_h - ext_h;
            float wb = (float)hi / (float)ext_h;
            float wa = 1.0f - wb;
            int64_t sa = (((int64_t)kf * max_y_ov + (a_h0 + hi)) * out_w + (x0 + wi)) * 3;
            r = strip_prev[sa + 0] * wa + r * wb;
            g = strip_prev[sa + 1] * wa + g * wb;
            b = strip_prev[sa + 2] * wa + b * wb;
        }
    }

    if (tile_j > 0 && prev_ov_w > 0) {
        int ext_w = prev_ov_w < tw ? prev_ov_w : tw;
        if (wi < ext_w) {
            int a_w0 = prev_ov_w - ext_w;
            float wb = (float)wi / (float)ext_w;
            float wa = 1.0f - wb;
            int64_t la = (((int64_t)kf * max_th + hi) * max_x_ov + (a_w0 + wi)) * 3;
            r = left_prev[la + 0] * wa + r * wb;
            g = left_prev[la + 1] * wa + g * wb;
            b = left_prev[la + 2] * wa + b * wb;
        }
    }

    const int keep_w = (tile_j < n_x - 1) ? (tw - next_ov_w) : tw;
    const int keep_h = (tile_i < n_y - 1) ? (th - next_ov_h) : th;

    if (tile_j < n_x - 1 && wi >= keep_w) {
        int64_t lc = (((int64_t)kf * max_th + hi) * max_x_ov + (wi - keep_w)) * 3;
        left_curr[lc + 0] = r;
        left_curr[lc + 1] = g;
        left_curr[lc + 2] = b;
    }

    if (tile_i < n_y - 1 && hi >= keep_h && wi < keep_w) {
        int64_t sc = (((int64_t)kf * max_y_ov + (hi - keep_h)) * out_w + (out_x + wi)) * 3;
        strip_curr[sc + 0] = r;
        strip_curr[sc + 1] = g;
        strip_curr[sc + 2] = b;
    }

    if (hi < keep_h && wi < keep_w) {
        const int64_t frame_elems = (int64_t)out_h * out_w * 3;
        const int64_t px = ((int64_t)(out_y + hi) * out_w + (out_x + wi)) * 3;
        if (task.mode == 2) {
            int64_t d = (int64_t)task.dst_idx * frame_elems + px;
            next_temporal_ov[d + 0] = r;
            next_temporal_ov[d + 1] = g;
            next_temporal_ov[d + 2] = b;
        } else {
            float fr = r;
            float fg = g;
            float fb = b;
            if (task.mode == 1) {
                int64_t p = (int64_t)task.prev_idx * frame_elems + px;
                fr = __half2float(__float2half(prev_temporal_ov[p + 0] * task.wa + fr * task.wb));
                fg = __half2float(__float2half(prev_temporal_ov[p + 1] * task.wa + fg * task.wb));
                fb = __half2float(__float2half(prev_temporal_ov[p + 2] * task.wa + fb * task.wb));
            }
            fr = fminf(fmaxf(fr * 0.229f + 0.485f, 0.0f), 1.0f);
            fg = fminf(fmaxf(fg * 0.224f + 0.456f, 0.0f), 1.0f);
            fb = fminf(fmaxf(fb * 0.225f + 0.406f, 0.0f), 1.0f);
            int64_t d = (int64_t)task.dst_idx * frame_elems + px;
            chunk_final_out[d + 0] = fr;
            chunk_final_out[d + 1] = fg;
            chunk_final_out[d + 2] = fb;
        }
    }
}

} // namespace

extern "C" {

void dk_cuda_vit_vae_post_quant_f16(
    const float* latent,
    const float* pq_params,
    void* z_pq_f16,
    int t_lat,
    int z_t_padded,
    int hw,
    void* stream
) {
    int64_t total = (int64_t)z_t_padded * hw;
    if (total <= 0) return;
    vit_vae_post_quant_f16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        latent, pq_params, (__half*)z_pq_f16, t_lat, z_t_padded, hw
    );
}

void dk_cuda_vit_vae_gather_tiles_f16(
    const void* z_pq_f16,
    const int32_t* tile_coords,
    void* chunk_in_f16,
    int total_tiles,
    int ts,
    int clip_t,
    int tile_h_lat,
    int tile_w_lat,
    int h_lat,
    int w_lat,
    void* stream
) {
    int64_t total = (int64_t)total_tiles * clip_t * tile_h_lat * tile_w_lat;
    if (total <= 0) return;
    vit_vae_gather_tiles_f16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)z_pq_f16, tile_coords, (__half*)chunk_in_f16,
        total_tiles, ts, clip_t, tile_h_lat, tile_w_lat, h_lat, w_lat
    );
}

void dk_cuda_vit_vae_pack_embed_tokens_f16(
    const void* embed_patches,
    const void* reg_tokens,
    void* dst_h,
    int b_tiles,
    int patches_per_tile,
    int num_reg,
    int s_tok,
    int dim,
    void* stream
) {
    int vec_dim = dim >> 3;
    int64_t total = (int64_t)b_tiles * s_tok * vec_dim;
    if (total <= 0) return;
    vit_vae_pack_embed_tokens_f16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)embed_patches, (const __half*)reg_tokens, (__half*)dst_h,
        b_tiles, patches_per_tile, num_reg, s_tok, dim
    );
}

void dk_cuda_vit_vae_unpatch_blend_tile_f16(
    const void* proj_tile,
    int pt_ratio,
    int proj_out_d,
    int zhl,
    int zwl,
    int tile_i,
    int tile_j,
    int n_y,
    int n_x,
    int x0,
    int out_y,
    int out_x,
    int out_h,
    int out_w,
    int prev_ov_h,
    int next_ov_h,
    int prev_ov_w,
    int next_ov_w,
    int max_th,
    int max_y_ov,
    int max_x_ov,
    const float* strip_prev,
    float* strip_curr,
    const float* left_prev,
    float* left_curr,
    const float* prev_temporal_ov,
    float* chunk_final_out,
    float* next_temporal_ov,
    const void* tasks,
    int num_active_frames,
    void* stream
) {
    int th = zhl * 16;
    int tw = zwl * 16;
    int64_t total = (int64_t)num_active_frames * th * tw;
    if (total <= 0) return;
    vit_vae_unpatch_blend_tile_f16_kernel<<<(unsigned int)((total + 255) / 256), 256, 0, (cudaStream_t)stream>>>(
        (const __half*)proj_tile, pt_ratio, proj_out_d, zhl, zwl,
        tile_i, tile_j, n_y, n_x, x0, out_y, out_x, out_h, out_w,
        prev_ov_h, next_ov_h, prev_ov_w, next_ov_w, max_th, max_y_ov, max_x_ov,
        strip_prev, strip_curr, left_prev, left_curr,
        prev_temporal_ov, chunk_final_out, next_temporal_ov,
        (const DkVitVaeFrameTask*)tasks, num_active_frames
    );
}

} // extern "C"

namespace {

// Exact online FP32 LSE Ring Attention combiner: 1 warp (32 threads) owns 1 `(b_i, s_i, h_i)`
// token-head vector so `acc_lse_f32[lse_idx]` (`[B, Hq, Sq]`) has zero cross-warp read/write races.
__global__ void lse_ring_update_bf16_kernel(
    float* __restrict__ acc_o_f32,
    float* __restrict__ acc_lse_f32,
    const __nv_bfloat16* __restrict__ step_o_bf16,
    int64_t step_o_stride_b,
    int64_t step_o_stride_s,
    const float* __restrict__ step_lse_f32,
    __nv_bfloat16* __restrict__ finalize_out_bf16,
    int64_t out_stride_b,
    int64_t out_stride_s,
    int b_count,
    int sq,
    int hq,
    int head_dim,
    int ring_step
) {
    const int64_t total_vecs = (int64_t)b_count * sq * hq;
    const int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_vecs) return;

    const int h_i = (int)(warp_id % hq);
    const int64_t t1 = warp_id / hq;
    const int s_i = (int)(t1 % sq);
    const int b_i = (int)(t1 / sq);

    const int64_t lse_idx = ((int64_t)b_i * hq + h_i) * sq + s_i;
    const int64_t acc_base = ((int64_t)b_i * sq + s_i) * ((int64_t)hq * head_dim) + (int64_t)h_i * head_dim;
    const int64_t step_base = (int64_t)b_i * step_o_stride_b + (int64_t)s_i * step_o_stride_s + (int64_t)h_i * head_dim;
    const int64_t out_base = (int64_t)b_i * out_stride_b + (int64_t)s_i * out_stride_s + (int64_t)h_i * head_dim;

    const float new_lse = step_lse_f32[lse_idx];
    if (ring_step == 0) {
        if (lane == 0) {
            acc_lse_f32[lse_idx] = new_lse;
        }
        for (int d = lane; d < head_dim; d += 32) {
            float v = __bfloat162float(step_o_bf16[step_base + d]);
            acc_o_f32[acc_base + d] = v;
            if (finalize_out_bf16 != nullptr) {
                finalize_out_bf16[out_base + d] = __float2bfloat16_rn(v);
            }
        }
        return;
    }

    const float old_lse = acc_lse_f32[lse_idx];
    if (!isfinite(new_lse)) {
        if (finalize_out_bf16 != nullptr) {
            for (int d = lane; d < head_dim; d += 32) {
                finalize_out_bf16[out_base + d] = __float2bfloat16_rn(acc_o_f32[acc_base + d]);
            }
        }
        return;
    }
    if (!isfinite(old_lse)) {
        if (lane == 0) {
            acc_lse_f32[lse_idx] = new_lse;
        }
        for (int d = lane; d < head_dim; d += 32) {
            float v = __bfloat162float(step_o_bf16[step_base + d]);
            acc_o_f32[acc_base + d] = v;
            if (finalize_out_bf16 != nullptr) {
                finalize_out_bf16[out_base + d] = __float2bfloat16_rn(v);
            }
        }
        return;
    }

    const float m = fmaxf(old_lse, new_lse);
    const float w_old = __expf(old_lse - m);
    const float w_new = __expf(new_lse - m);
    const float sum_w = fmaxf(w_old + w_new, 1e-30f);
    const float inv_w = 1.0f / sum_w;
    const float merged_lse = m + __logf(sum_w);
    if (lane == 0) {
        acc_lse_f32[lse_idx] = merged_lse;
    }
    for (int d = lane; d < head_dim; d += 32) {
        float vo = acc_o_f32[acc_base + d];
        float vn = __bfloat162float(step_o_bf16[step_base + d]);
        float merged = (w_old * vo + w_new * vn) * inv_w;
        acc_o_f32[acc_base + d] = merged;
        if (finalize_out_bf16 != nullptr) {
            finalize_out_bf16[out_base + d] = __float2bfloat16_rn(merged);
        }
    }
}

__device__ __forceinline__ float warp_max_abs_f32(float v) {
    v = fabsf(v);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, mask));
    }
    return v;
}

// Packs strided `[B, S, H, D]` BF16 vectors into `[float scales[total_vecs] | fp8 data[total_vecs * D]]`.
__global__ void p2p_pack_bf16_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    float* __restrict__ dst_scales,
    __nv_fp8_e4m3* __restrict__ dst_fp8,
    int b_count,
    int s_len,
    int h_count,
    int head_dim
) {
    const int64_t total_vecs = (int64_t)b_count * s_len * h_count;
    const int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_vecs) return;

    const int h_i = (int)(warp_id % h_count);
    const int64_t t1 = warp_id / h_count;
    const int s_i = (int)(t1 % s_len);
    const int b_i = (int)(t1 / s_len);
    const int64_t src_base = (int64_t)b_i * src_b_stride + (int64_t)s_i * src_s_stride + (int64_t)h_i * head_dim;

    float local_max = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src_bf16[src_base + d])));
    }
    const float amax = warp_max_abs_f32(local_max);
    const float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;
    if (lane == 0) {
        dst_scales[warp_id] = scale;
    }
    const int64_t dst_base = warp_id * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float q = __bfloat162float(src_bf16[src_base + d]) * inv_scale;
        q = fminf(448.0f, fmaxf(-448.0f, q));
        dst_fp8[dst_base + d] = __nv_fp8_e4m3(q);
    }
}

// Unpacks `[float scales[total_vecs] | fp8 data[total_vecs * D]]` into strided `[B, S, H, D]` BF16.
__global__ void p2p_unpack_fp8_to_bf16_kernel(
    const float* __restrict__ src_scales,
    const __nv_fp8_e4m3* __restrict__ src_fp8,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int b_count,
    int s_len,
    int h_count,
    int head_dim
) {
    const int64_t total_vecs = (int64_t)b_count * s_len * h_count;
    const int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_vecs) return;

    const int h_i = (int)(warp_id % h_count);
    const int64_t t1 = warp_id / h_count;
    const int s_i = (int)(t1 % s_len);
    const int b_i = (int)(t1 / s_len);
    const float scale = src_scales[warp_id];
    const int64_t src_base = warp_id * head_dim;
    const int64_t dst_base = (int64_t)b_i * dst_b_stride + (int64_t)s_i * dst_s_stride + (int64_t)h_i * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float v = float(src_fp8[src_base + d]) * scale;
        dst_bf16[dst_base + d] = __float2bfloat16_rn(v);
    }
}

// FP8 E4M3 P2P Ulysses forward scatter (`[B, S_local, U * H_local, D]` BF16 -> peer `p`'s packed FP8
// `[B, U * S_local, H_local, D]`, cutting cross-GPU PCIe bytes by ~1.94x).
__global__ void ulysses_scatter_seq_to_heads_p2p_fp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    MgpuPeerPtrs8 peer_recv_bufs,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int h_total = world_size * h_local;
    const int s_total = world_size * s_local;
    const int64_t total_src_vecs = (int64_t)b_count * s_local * h_total;
    const int64_t peer_total_vecs = (int64_t)b_count * s_total * h_local;
    const int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_src_vecs) return;

    const int h = (int)(warp_id % h_total);
    const int64_t t1 = warp_id / h_total;
    const int sl = (int)(t1 % s_local);
    const int b = (int)(t1 / s_local);

    const int dst_peer = h / h_local;
    const int hl = h % h_local;
    const int s_global = rank * s_local + sl;

    const int64_t src_base = (int64_t)b * src_b_stride + (int64_t)sl * src_s_stride + (int64_t)h * head_dim;
    const int64_t dst_vec = ((int64_t)b * s_total + s_global) * h_local + hl;

    float local_max = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src_bf16[src_base + d])));
    }
    const float amax = warp_max_abs_f32(local_max);
    const float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    uint8_t* peer_base = reinterpret_cast<uint8_t*>(peer_recv_bufs.p[dst_peer]);
    float* peer_scales = reinterpret_cast<float*>(peer_base);
    __nv_fp8_e4m3* peer_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(peer_base + peer_total_vecs * sizeof(float));
    if (lane == 0) {
        peer_scales[dst_vec] = scale;
    }
    const int64_t dst_fp8_base = dst_vec * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float q = __bfloat162float(src_bf16[src_base + d]) * inv_scale;
        q = fminf(448.0f, fmaxf(-448.0f, q));
        peer_fp8[dst_fp8_base + d] = __nv_fp8_e4m3(q);
    }
}

// FP8 E4M3 P2P Ulysses reverse scatter (`[B, U * S_local, H_local, D]` BF16 -> peer `p`'s packed FP8
// `[B, S_local, U * H_local, D]`).
__global__ void ulysses_scatter_heads_to_seq_p2p_fp8_kernel(
    const __nv_bfloat16* __restrict__ local_attn_bf16,
    MgpuPeerPtrs8 peer_out_bufs,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim
) {
    const int s_total = world_size * s_local;
    const int h_total = world_size * h_local;
    const int64_t total_src_vecs = (int64_t)b_count * s_total * h_local;
    const int64_t peer_total_vecs = (int64_t)b_count * s_local * h_total;
    const int64_t warp_id = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp_id >= total_src_vecs) return;

    const int hl = (int)(warp_id % h_local);
    const int64_t t1 = warp_id / h_local;
    const int sg = (int)(t1 % s_total);
    const int b = (int)(t1 / s_total);

    const int dst_peer = sg / s_local;
    const int sl = sg % s_local;
    const int h_global = rank * h_local + hl;

    const int64_t src_base = warp_id * head_dim;
    const int64_t dst_vec = ((int64_t)b * s_local + sl) * h_total + h_global;

    float local_max = 0.0f;
    for (int d = lane; d < head_dim; d += 32) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(local_attn_bf16[src_base + d])));
    }
    const float amax = warp_max_abs_f32(local_max);
    const float scale = (amax > 1e-12f) ? (amax / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    uint8_t* peer_base = reinterpret_cast<uint8_t*>(peer_out_bufs.p[dst_peer]);
    float* peer_scales = reinterpret_cast<float*>(peer_base);
    __nv_fp8_e4m3* peer_fp8 = reinterpret_cast<__nv_fp8_e4m3*>(peer_base + peer_total_vecs * sizeof(float));
    if (lane == 0) {
        peer_scales[dst_vec] = scale;
    }
    const int64_t dst_fp8_base = dst_vec * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
        float q = __bfloat162float(local_attn_bf16[src_base + d]) * inv_scale;
        q = fminf(448.0f, fmaxf(-448.0f, q));
        peer_fp8[dst_fp8_base + d] = __nv_fp8_e4m3(q);
    }
}

} // namespace

extern "C" {

void dk_lse_ring_update_bf16(
    float* acc_o_f32,
    float* acc_lse_f32,
    const void* step_o_bf16,
    int64_t step_o_stride_b,
    int64_t step_o_stride_s,
    const float* step_lse_f32,
    void* finalize_out_bf16,
    int64_t out_stride_b,
    int64_t out_stride_s,
    int b_count,
    int sq,
    int hq,
    int head_dim,
    int ring_step,
    void* stream
) {
    int64_t total_vecs = (int64_t)b_count * sq * hq;
    if (total_vecs <= 0 || head_dim <= 0) return;
    unsigned int blocks = (unsigned int)((total_vecs + 3) / 4);
    lse_ring_update_bf16_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        acc_o_f32,
        acc_lse_f32,
        (const __nv_bfloat16*)step_o_bf16,
        step_o_stride_b,
        step_o_stride_s,
        step_lse_f32,
        (__nv_bfloat16*)finalize_out_bf16,
        out_stride_b,
        out_stride_s,
        b_count,
        sq,
        hq,
        head_dim,
        ring_step
    );
}

void dk_p2p_pack_bf16_to_fp8(
    const void* src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    void* dst_packed_fp8,
    int b_count,
    int s_len,
    int h_count,
    int head_dim,
    void* stream
) {
    int64_t total_vecs = (int64_t)b_count * s_len * h_count;
    if (total_vecs <= 0 || head_dim <= 0) return;
    uint8_t* base = reinterpret_cast<uint8_t*>(dst_packed_fp8);
    float* scales = reinterpret_cast<float*>(base);
    __nv_fp8_e4m3* fp8_ptr = reinterpret_cast<__nv_fp8_e4m3*>(base + total_vecs * sizeof(float));
    unsigned int blocks = (unsigned int)((total_vecs + 3) / 4);
    p2p_pack_bf16_to_fp8_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16,
        src_b_stride,
        src_s_stride,
        scales,
        fp8_ptr,
        b_count,
        s_len,
        h_count,
        head_dim
    );
}

void dk_p2p_unpack_fp8_to_bf16(
    const void* src_packed_fp8,
    void* dst_bf16,
    int64_t dst_b_stride,
    int64_t dst_s_stride,
    int b_count,
    int s_len,
    int h_count,
    int head_dim,
    void* stream
) {
    int64_t total_vecs = (int64_t)b_count * s_len * h_count;
    if (total_vecs <= 0 || head_dim <= 0) return;
    const uint8_t* base = reinterpret_cast<const uint8_t*>(src_packed_fp8);
    const float* scales = reinterpret_cast<const float*>(base);
    const __nv_fp8_e4m3* fp8_ptr = reinterpret_cast<const __nv_fp8_e4m3*>(base + total_vecs * sizeof(float));
    unsigned int blocks = (unsigned int)((total_vecs + 3) / 4);
    p2p_unpack_fp8_to_bf16_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        scales,
        fp8_ptr,
        (__nv_bfloat16*)dst_bf16,
        dst_b_stride,
        dst_s_stride,
        b_count,
        s_len,
        h_count,
        head_dim
    );
}

void dk_ulysses_scatter_seq_to_heads_p2p_fp8(
    const void* src_bf16,
    int64_t src_b_stride,
    int64_t src_s_stride,
    void* const* peer_recv_bufs_host,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim,
    void* stream
) {
    int64_t total_vecs = (int64_t)b_count * s_local * (world_size * h_local);
    if (total_vecs <= 0 || world_size <= 0 || world_size > 8 || head_dim <= 0) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = peer_recv_bufs_host[i];
    unsigned int blocks = (unsigned int)((total_vecs + 3) / 4);
    ulysses_scatter_seq_to_heads_p2p_fp8_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16,
        src_b_stride,
        src_s_stride,
        ptrs,
        rank,
        world_size,
        b_count,
        s_local,
        h_local,
        head_dim
    );
}

void dk_ulysses_scatter_heads_to_seq_p2p_fp8(
    const void* local_attn_bf16,
    void* const* peer_out_bufs_host,
    int rank,
    int world_size,
    int b_count,
    int s_local,
    int h_local,
    int head_dim,
    void* stream
) {
    int64_t total_vecs = (int64_t)b_count * (world_size * s_local) * h_local;
    if (total_vecs <= 0 || world_size <= 0 || world_size > 8 || head_dim <= 0) return;
    MgpuPeerPtrs8 ptrs{};
    for (int i = 0; i < world_size; ++i) ptrs.p[i] = peer_out_bufs_host[i];
    unsigned int blocks = (unsigned int)((total_vecs + 3) / 4);
    ulysses_scatter_heads_to_seq_p2p_fp8_kernel<<<blocks, 128, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)local_attn_bf16,
        ptrs,
        rank,
        world_size,
        b_count,
        s_local,
        h_local,
        head_dim
    );
}

} // extern "C"
