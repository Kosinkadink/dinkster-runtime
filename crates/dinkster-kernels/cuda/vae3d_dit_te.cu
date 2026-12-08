#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float to_f32_elem(T v);

template <>
__device__ __forceinline__ float to_f32_elem<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ float to_f32_elem<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_f32_elem<__half>(__half v) {
    return __half2float(v);
}

template <typename T>
__device__ __forceinline__ T from_f32_elem(float v);

template <>
__device__ __forceinline__ float from_f32_elem<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32_elem<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half from_f32_elem<__half>(float v) {
    return __float2half(v);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, offset);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, offset));
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum_256(float v, float* s_warp) {
    v = warp_reduce_sum(v);
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    if (lane == 0) {
        s_warp[wid] = v;
    }
    __syncthreads();
    float total = (threadIdx.x < 8) ? s_warp[threadIdx.x] : 0.0f;
    if (wid == 0) {
        total = warp_reduce_sum(total);
        if (lane == 0) {
            s_warp[0] = total;
        }
    }
    __syncthreads();
    float res = s_warp[0];
    __syncthreads();
    return res;
}

// ============================================================================
// 1. Extended 3D/2D Patchify (`c_innermost` option for NextDiT / OmniGen2) & Negate
// ============================================================================

template <typename SrcT>
__global__ void patchify_3d_ex_to_bf16_kernel(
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
    int pw,
    int c_innermost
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

    int c, pv;
    if (c_innermost != 0) {
        c = feat % c_in;
        pv = feat / c_in;
    } else {
        c = feat / patch_vol;
        pv = feat - c * patch_vol;
    }
    int qw = pv % pw;
    int qth = pv / pw;
    int qh = qth % ph;
    int qt = qth / ph;

    int wp = tok % w_p;
    int fhp = tok / w_p;
    int hp = fhp % h_p;
    int fp = fhp / h_p;

    int fi = (fp * pt + qt) % f_in;
    int hi = (hp * ph + qh) % h_in;
    int wi = (wp * pw + qw) % w_in;

    int64_t src_off = ((((int64_t)b * c_in + c) * f_in + fi) * h_in + hi) * w_in + wi;
    dst[idx] = __float2bfloat16(to_f32_elem<SrcT>(src[src_off]));
}

template <typename T>
__global__ void negate_inplace_kernel(T* __restrict__ dst, int64_t n) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    dst[idx] = from_f32_elem<T>(-to_f32_elem<T>(dst[idx]));
}

__global__ void scaled_add_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    float scale,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(dst[idx]) + scale * __bfloat162float(src[idx]);
    dst[idx] = __float2bfloat16(v);
}

// ============================================================================
// 2. Fused NextDiT / OmniGen2 RMSNorm + (1 + scale) & RMSNorm + tanh(gate) Residual
// ============================================================================

__global__ void rms_modulate_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ scale_bf16,
    int64_t scale_b_stride,
    __nv_bfloat16* __restrict__ out,
    int s_count,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    int row = (int)blockIdx.x;
    int b = row / s_count;
    const __nv_bfloat16* x_row = x + (int64_t)row * dim;
    __nv_bfloat16* o_row = out + (int64_t)row * dim;
    const __nv_bfloat16* sc_row = scale_bf16 ? (scale_bf16 + (int64_t)b * scale_b_stride) : nullptr;

    if (dim <= 8192 && (dim & 7) == 0 && (((uintptr_t)x_row | (uintptr_t)o_row | (uintptr_t)rms_w | (uintptr_t)sc_row) & 15u) == 0) {
        __shared__ uint4 smem_x[1024];
        int dim_v8 = dim >> 3;
        const uint4* xv = reinterpret_cast<const uint4*>(x_row);
        const uint4* wv = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;
        const uint4* sv = sc_row ? reinterpret_cast<const uint4*>(sc_row) : nullptr;
        uint4* ov = reinterpret_cast<uint4*>(o_row);

        float sq_sum = 0.0f;
        for (int i = threadIdx.x; i < dim_v8; i += 256) {
            uint4 ux = xv[i];
            smem_x[i] = ux;
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(px[k]);
                sq_sum += v * v;
            }
        }
        sq_sum = block_reduce_sum_256(sq_sum, s_warp);
        float inv_rms = rsqrtf(sq_sum / (float)dim + eps);

        for (int i = threadIdx.x; i < dim_v8; i += 256) {
            uint4 ux = smem_x[i];
            uint4 uw = wv ? wv[i] : make_uint4(0, 0, 0, 0);
            uint4 us = sv ? sv[i] : make_uint4(0, 0, 0, 0);
            const __nv_bfloat16* px = reinterpret_cast<const __nv_bfloat16*>(&ux);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* ps = reinterpret_cast<const __nv_bfloat16*>(&us);
            uint4 uo;
            __nv_bfloat16* po = reinterpret_cast<__nv_bfloat16*>(&uo);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float w = wv ? __bfloat162float(pw[k]) : 1.0f;
                float normed = __bfloat162float(px[k]) * inv_rms * w;
                float mod = sv ? (1.0f + __bfloat162float(ps[k])) : 1.0f;
                po[k] = __float2bfloat16(normed * mod);
            }
            ov[i] = uo;
        }
        return;
    }

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        float v = __bfloat162float(x_row[d]);
        sq_sum += v * v;
    }
    sq_sum = block_reduce_sum_256(sq_sum, s_warp);
    float inv_rms = rsqrtf(sq_sum / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += 256) {
        float w = rms_w ? __bfloat162float(rms_w[d]) : 1.0f;
        float normed = __bfloat162float(x_row[d]) * inv_rms * w;
        float mod = sc_row ? (1.0f + __bfloat162float(sc_row[d])) : 1.0f;
        o_row[d] = __float2bfloat16(normed * mod);
    }
}

__global__ void rms_tanh_gated_residual_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ rms_w,
    const __nv_bfloat16* __restrict__ gate_bf16,
    int64_t gate_b_stride,
    int s_count,
    int dim,
    float eps
) {
    __shared__ float s_warp[8];
    int row = (int)blockIdx.x;
    int b = row / s_count;
    __nv_bfloat16* x_row = x + (int64_t)row * dim;
    const __nv_bfloat16* br_row = branch + (int64_t)row * dim;
    const __nv_bfloat16* g_row = gate_bf16 ? (gate_bf16 + (int64_t)b * gate_b_stride) : nullptr;

    if ((dim & 7) == 0 && (((uintptr_t)x_row | (uintptr_t)br_row | (uintptr_t)rms_w | (uintptr_t)g_row) & 15u) == 0) {
        int dim_v8 = dim >> 3;
        uint4* xv = reinterpret_cast<uint4*>(x_row);
        const uint4* bv = reinterpret_cast<const uint4*>(br_row);
        const uint4* wv = rms_w ? reinterpret_cast<const uint4*>(rms_w) : nullptr;
        const uint4* gv = g_row ? reinterpret_cast<const uint4*>(g_row) : nullptr;

        float sq_sum = 0.0f;
        for (int i = threadIdx.x; i < dim_v8; i += 256) {
            uint4 ub = bv[i];
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(pb[k]);
                sq_sum += v * v;
            }
        }
        sq_sum = block_reduce_sum_256(sq_sum, s_warp);
        float inv_rms = rsqrtf(sq_sum / (float)dim + eps);

        for (int i = threadIdx.x; i < dim_v8; i += 256) {
            uint4 ux = xv[i];
            uint4 ub = bv[i];
            uint4 uw = wv ? wv[i] : make_uint4(0, 0, 0, 0);
            uint4 ug = gv ? gv[i] : make_uint4(0, 0, 0, 0);
            __nv_bfloat16* px = reinterpret_cast<__nv_bfloat16*>(&ux);
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&ub);
            const __nv_bfloat16* pw = reinterpret_cast<const __nv_bfloat16*>(&uw);
            const __nv_bfloat16* pg = reinterpret_cast<const __nv_bfloat16*>(&ug);
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float w = wv ? __bfloat162float(pw[k]) : 1.0f;
                float normed = __bfloat162float(pb[k]) * inv_rms * w;
                float g = gv ? tanhf(__bfloat162float(pg[k])) : 1.0f;
                px[k] = __float2bfloat16(__bfloat162float(px[k]) + g * normed);
            }
            xv[i] = ux;
        }
        return;
    }

    float sq_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += 256) {
        float v = __bfloat162float(br_row[d]);
        sq_sum += v * v;
    }
    sq_sum = block_reduce_sum_256(sq_sum, s_warp);
    float inv_rms = rsqrtf(sq_sum / (float)dim + eps);

    for (int d = threadIdx.x; d < dim; d += 256) {
        float w = rms_w ? __bfloat162float(rms_w[d]) : 1.0f;
        float normed = __bfloat162float(br_row[d]) * inv_rms * w;
        float g = g_row ? tanhf(__bfloat162float(g_row[d])) : 1.0f;
        float res = __bfloat162float(x_row[d]) + g * normed;
        x_row[d] = __float2bfloat16(res);
    }
}

// ============================================================================
// 3. Causal 3D `WanVAE` (2.1 & 2.2) Kernels in `NTHWC` `BF16` Layout
// ============================================================================

// Matches `F.normalize(x, dim=1, eps=1e-12) * sqrt(C) * gamma` (+ optional `SiLU`).
__global__ void wan_rms_norm_nthwc_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ gamma_f32,
    __nv_bfloat16* __restrict__ out,
    int c,
    int apply_silu
) {
    __shared__ float s_warp[8];
    int64_t row = (int64_t)blockIdx.x;
    const __nv_bfloat16* x_row = x + row * c;
    __nv_bfloat16* o_row = out + row * c;

    float sq_sum = 0.0f;
    for (int i = threadIdx.x; i < c; i += 256) {
        float v = __bfloat162float(x_row[i]);
        sq_sum += v * v;
    }
    sq_sum = block_reduce_sum_256(sq_sum, s_warp);
    float l2_norm = fmaxf(sqrtf(sq_sum), 1e-12f);
    float scale = sqrtf((float)c) / l2_norm;

    for (int i = threadIdx.x; i < c; i += 256) {
        float v = __bfloat162float(x_row[i]) * scale * gamma_f32[i];
        if (apply_silu != 0) {
            v = v / (1.0f + expf(-v));
        }
        o_row[i] = __float2bfloat16(v);
    }
}

// Zero-copy causal 3D `im2col` slice in `NTHWC` `BF16`:
// Logical temporal sequence per batch item `b` is `[zeros(t_pad_zeros), cache(t_cache), x(t_x)]`
// with total virtual input frames `T_virt = t_pad_zeros + t_cache + t_x`.
// Output `col_bf16` has `row_count` rows of width `K_col = kt * kh * kw * c_in` (`c_in` innermost!),
// matching packed weight `[c_out, kt * kh * kw * c_in]`.
__global__ void wan_causal_im2col_3d_slice_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_bf16,
    int t_x,
    const __nv_bfloat16* __restrict__ cache_bf16,
    int t_cache,
    __nv_bfloat16* __restrict__ col_bf16,
    int64_t row_offset,
    int64_t row_count,
    int t_pad_zeros,
    int h_in,
    int w_in,
    int c_in,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int st,
    int sh,
    int sw,
    int pad_h_top,
    int pad_w_left
) {
    int k_col = kt * kh * kw * c_in;
    int64_t total = row_count * (int64_t)k_col;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int col = (int)(idx % k_col);
    int64_t out_row = row_offset + (idx / k_col);

    int ci = col % c_in;
    int k_rem1 = col / c_in;
    int kwi = k_rem1 % kw;
    int k_rem2 = k_rem1 / kw;
    int khi = k_rem2 % kh;
    int kti = k_rem2 / kh;

    int ow = (int)(out_row % w_out);
    int64_t r1 = out_row / w_out;
    int oh = (int)(r1 % h_out);
    int64_t r2 = r1 / h_out;
    int ot = (int)(r2 % t_out);
    int b = (int)(r2 / t_out);

    int ih = oh * sh - pad_h_top + khi;
    int iw = ow * sw - pad_w_left + kwi;
    int it_virt = ot * st + kti;

    __nv_bfloat16 val = __float2bfloat16(0.0f);
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in && it_virt >= t_pad_zeros) {
        int it_after_pad = it_virt - t_pad_zeros;
        int64_t hw_c = (int64_t)h_in * w_in * c_in;
        int64_t spatial_c = ((int64_t)ih * w_in + iw) * c_in + ci;
        if (it_after_pad < t_cache && cache_bf16 != nullptr) {
            val = cache_bf16[((int64_t)b * t_cache + it_after_pad) * hw_c + spatial_c];
        } else {
            int it_x = it_after_pad - t_cache;
            if (it_x >= 0 && it_x < t_x) {
                val = x_bf16[((int64_t)b * t_x + it_x) * hw_c + spatial_c];
            }
        }
    }
    col_bf16[idx] = val;
}

// Interleaves `[B, T, HW, 2*C]` -> `[B, 2*T, HW, C]` matching `x.reshape(b, 2, c, t, h, w); stack((x[:,0], x[:,1]), 3)`.
__global__ void wan_time_upsample2x_interleave_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_count,
    int t_in,
    int hw,
    int c
) {
    int64_t total = (int64_t)b_count * (2 * t_in) * hw * c;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int ci = (int)(idx % c);
    int64_t r1 = idx / c;
    int hwi = (int)(r1 % hw);
    int64_t r2 = r1 / hw;
    int t_out = (int)(r2 % (2 * t_in));
    int b = (int)(r2 / (2 * t_in));

    int sub = t_out & 1;
    int ti = t_out >> 1;
    int64_t src_off = ((((int64_t)b * t_in + ti) * hw + hwi) * (2 * c)) + (sub * c + ci);
    dst[idx] = src[src_off];
}

// Exact `Wan 2.2` `AvgDown3D` in `NTHWC` `BF16` (+ optional residual add into `dst`).
__global__ void wan_avg_down_3d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_count,
    int t_in,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int factor_t,
    int factor_s,
    int add_to_dst
) {
    int pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    int t_padded = t_in + pad_t;
    int t_out = t_padded / factor_t;
    int h_out = h_in / factor_s;
    int w_out = w_in / factor_s;
    int factor = factor_t * factor_s * factor_s;
    int group_size = (c_in * factor) / c_out;

    int64_t total = (int64_t)b_count * t_out * h_out * w_out * c_out;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int co = (int)(idx % c_out);
    int64_t r1 = idx / c_out;
    int ow = (int)(r1 % w_out);
    int64_t r2 = r1 / w_out;
    int oh = (int)(r2 % h_out);
    int64_t r3 = r2 / h_out;
    int ot = (int)(r3 % t_out);
    int b = (int)(r3 / t_out);

    // Matches `x.permute(0, 1, 3, 5, 7, 2, 4, 6)` -> flat channel index `flat_c = co * group_size + g`
    // maps to `(ci, ft, fsh, fsw)` with `fsw` innermost, then `fsh`, then `ft`, then `ci`!
    int fs2 = factor_s * factor_s;
    float sum = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        int flat_c = co * group_size + g;
        int ci = flat_c / factor;
        int rem_f = flat_c - ci * factor;
        int ft = rem_f / fs2;
        int rem_s = rem_f - ft * fs2;
        int fsh = rem_s / factor_s;
        int fsw = rem_s - fsh * factor_s;

        int it_pad = ot * factor_t + ft;
        if (it_pad >= pad_t) {
            int it = it_pad - pad_t;
            int ih = oh * factor_s + fsh;
            int iw = ow * factor_s + fsw;
            int64_t src_off = (((((int64_t)b * t_in + it) * h_in + ih) * w_in + iw) * c_in) + ci;
            sum += __bfloat162float(src[src_off]);
        }
    }
    float mean = sum / (float)group_size;
    if (add_to_dst != 0) {
        mean += __bfloat162float(dst[idx]);
    }
    dst[idx] = __float2bfloat16(mean);
}

// Exact `Wan 2.2` `DupUp3D` in `NTHWC` `BF16` (+ `first_chunk` `t_skip = factor_t - 1` + optional residual add into `dst`).
__global__ void wan_dup_up_3d_bf16_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_count,
    int t_in,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int factor_t,
    int factor_s,
    int first_chunk,
    int add_to_dst
) {
    int t_skip = (first_chunk != 0) ? (factor_t - 1) : 0;
    int t_out = t_in * factor_t - t_skip;
    int h_out = h_in * factor_s;
    int w_out = w_in * factor_s;
    int factor = factor_t * factor_s * factor_s;
    int repeats = (c_out * factor) / c_in;

    int64_t total = (int64_t)b_count * t_out * h_out * w_out * c_out;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int co = (int)(idx % c_out);
    int64_t r1 = idx / c_out;
    int ow = (int)(r1 % w_out);
    int64_t r2 = r1 / w_out;
    int oh = (int)(r2 % h_out);
    int64_t r3 = r2 / h_out;
    int ot_sliced = (int)(r3 % t_out);
    int b = (int)(r3 / t_out);

    int ot_full = ot_sliced + t_skip;
    int it = ot_full / factor_t;
    int ft = ot_full - it * factor_t;
    int ih = oh / factor_s;
    int fsh = oh - ih * factor_s;
    int iw = ow / factor_s;
    int fsw = ow - iw * factor_s;

    // Matches `x.repeat_interleave(repeats, dim=1).view(B, c_out, factor_t, factor_s, factor_s, T, H, W)`
    int flat_c = ((co * factor_t + ft) * factor_s + fsh) * factor_s + fsw;
    int ci = flat_c / repeats;

    int64_t src_off = (((((int64_t)b * t_in + it) * h_in + ih) * w_in + iw) * c_in) + ci;
    float v = __bfloat162float(src[src_off]);
    if (add_to_dst != 0) {
        v += __bfloat162float(dst[idx]);
    }
    dst[idx] = __float2bfloat16(v);
}

// Converts external `[B, C, T, H, W]` (`F32` / `BF16` / `F16`) -> internal `[B, T, H/p, W/p, C*p*p]` `BF16`
// with exact `vae2_2.py:patchify` `(c r q)` order (`r` = `w % p`, `q` = `h % p`).
template <typename SrcT>
__global__ void wan_ncthw_to_nthwc_patchify_bf16_kernel(
    const SrcT* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int b_count,
    int c_in,
    int t_len,
    int h_in,
    int w_in,
    int patch_size
) {
    int h_p = h_in / patch_size;
    int w_p = w_in / patch_size;
    int p2 = patch_size * patch_size;
    int c_out = c_in * p2;
    int64_t total = (int64_t)b_count * t_len * h_p * w_p * c_out;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int co = (int)(idx % c_out);
    int64_t r1 = idx / c_out;
    int wp = (int)(r1 % w_p);
    int64_t r2 = r1 / w_p;
    int hp = (int)(r2 % h_p);
    int64_t r3 = r2 / h_p;
    int ti = (int)(r3 % t_len);
    int b = (int)(r3 / t_len);

    // `co = (ci * patch_size + r_w) * patch_size + q_h` (`b c f (h q) (w r) -> b (c r q) f h w`)
    int q_h = co % patch_size;
    int cr = co / patch_size;
    int r_w = cr % patch_size;
    int ci = cr / patch_size;

    int hi = hp * patch_size + q_h;
    int wi = wp * patch_size + r_w;
    int64_t src_off = ((((int64_t)b * c_in + ci) * t_len + ti) * h_in + hi) * w_in + wi;
    dst[idx] = __float2bfloat16(to_f32_elem<SrcT>(src[src_off]));
}

// Converts internal `[B, T, H_p, W_p, C*p*p]` `BF16` -> external `[B, C, T, H_p*p, W_p*p]` (`F32` / `BF16` / `F16`)
// with exact `vae2_2.py:unpatchify` `b (c r q) f h w -> b c f (h q) (w r)`.
template <typename DstT>
__global__ void wan_nthwc_unpatchify_to_ncthw_kernel(
    const __nv_bfloat16* __restrict__ src,
    DstT* __restrict__ dst,
    int b_count,
    int c_out,
    int t_len,
    int h_p,
    int w_p,
    int patch_size
) {
    int h_out = h_p * patch_size;
    int w_out = w_p * patch_size;
    int c_in = c_out * patch_size * patch_size;
    int64_t total = (int64_t)b_count * c_out * t_len * h_out * w_out;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int wi = (int)(idx % w_out);
    int64_t r1 = idx / w_out;
    int hi = (int)(r1 % h_out);
    int64_t r2 = r1 / h_out;
    int ti = (int)(r2 % t_len);
    int64_t r3 = r2 / t_len;
    int co = (int)(r3 % c_out);
    int b = (int)(r3 / c_out);

    int hp = hi / patch_size;
    int q_h = hi - hp * patch_size;
    int wp = wi / patch_size;
    int r_w = wi - wp * patch_size;
    int ci = (co * patch_size + r_w) * patch_size + q_h;

    int64_t src_off = (((((int64_t)b * t_len + ti) * h_p + hp) * w_p + wp) * c_in) + ci;
    dst[idx] = from_f32_elem<DstT>(__bfloat162float(src[src_off]));
}

// ============================================================================
// 4. Native Text Encoder Kernels (`CLIP-L/G` & `T5-XXL`/`UMT5-XXL`)
// ============================================================================

__global__ void quick_gelu_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out,
    int64_t n
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float v = __bfloat162float(x[idx]);
    float y = v / (1.0f + expf(-1.702f * v));
    out[idx] = __float2bfloat16(y);
}

// Fused `T5DenseGatedActDense`: `wi0_wi1` has `[rows, 2 * ff_dim]` (`[wi_0; wi_1]`).
// Computes `out[r, c] = act(wi_0[r, c]) * wi_1[r, c]` (`act_mode`: 0 = gelu_tanh, 1 = gelu_exact, 2 = relu).
__global__ void geglu_split_bf16_kernel(
    const __nv_bfloat16* __restrict__ wi0_wi1,
    __nv_bfloat16* __restrict__ out,
    int64_t rows,
    int ff_dim,
    int act_mode
) {
    int64_t total = rows * (int64_t)ff_dim;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int c = (int)(idx % ff_dim);
    int64_t r = idx / ff_dim;
    const __nv_bfloat16* row_ptr = wi0_wi1 + r * (2 * ff_dim);
    float a = __bfloat162float(row_ptr[c]);
    float b = __bfloat162float(row_ptr[ff_dim + c]);
    float act_a;
    if (act_mode == 0) {
        // PyTorch `gelu(approximate="tanh")`
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        float inner = kSqrt2OverPi * (a + 0.044715f * a * a * a);
        act_a = 0.5f * a * (1.0f + tanhf(inner));
    } else if (act_mode == 1) {
        constexpr float kInvSqrt2 = 0.7071067811865475f;
        act_a = 0.5f * a * (1.0f + erff(a * kInvSqrt2));
    } else {
        act_a = fmaxf(a, 0.0f);
    }
    out[idx] = __float2bfloat16(act_a * b);
}

// Exact FP32-accumulated Multi-Head Masked + Biased SDPA for `CLIP` (`is_causal = 1`, `sm_scale = 1/sqrt(D)`)
// and `T5-XXL`/`UMT5-XXL` (`bias_f32` `[H, S, S]`, `valid_lens` `[B]`, `sm_scale = 1.0`).
// Supports `q, k, v` either in contiguous `[B, S, H*D]` (`qkv_packed = 0`) OR interleaved `[B, S, 3*H*D]` (`q_s_stride`!).
// Grid: `(S, H, B)`, Block: `128` threads (`4` warps, supports any `head_dim <= 128` and any `S <= 2048`).
__global__ void masked_biased_sdpa_bf16_kernel(
    const __nv_bfloat16* __restrict__ q,
    int64_t q_s_stride,
    const __nv_bfloat16* __restrict__ k,
    int64_t k_s_stride,
    const __nv_bfloat16* __restrict__ v,
    int64_t v_s_stride,
    const float* __restrict__ bias_f32, // optional [bias_heads, S, S]
    int bias_heads,
    const int32_t* __restrict__ valid_lens, // optional [B] (key positions >= valid_lens[b] masked out!)
    __nv_bfloat16* __restrict__ out,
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

    extern __shared__ float s_mem[]; // [head_dim] for q_vec + [4] warp scratch + [head_dim * 4] warp v_acc
    float* s_q = s_mem;              // [128]
    float* s_wmax = s_q + 128;       // [4]
    float* s_wsum = s_wmax + 4;      // [4]
    float* s_vacc = s_wsum + 4;      // [4 * 128]

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;

    const __nv_bfloat16* q_ptr = q + ((int64_t)bi * s_len + qi) * q_s_stride + (int64_t)hi * head_dim;
    if (tid < head_dim) {
        s_q[tid] = __bfloat162float(q_ptr[tid]) * sm_scale;
    }
    __syncthreads();

    int k_limit = s_len;
    if (valid_lens != nullptr) {
        int vl = valid_lens[bi];
        if (vl < k_limit) k_limit = vl;
    }
    if (is_causal != 0 && (qi + 1) < k_limit) {
        k_limit = qi + 1;
    }
    // Even if `valid_lens[bi] == 0`, keep at least key 0 unmasked to avoid NaN `0/0`
    if (k_limit <= 0) k_limit = 1;

    const float* bias_row = nullptr;
    if (bias_f32 != nullptr && bias_heads > 0) {
        int bh = (bias_heads == 1) ? 0 : hi;
        bias_row = bias_f32 + (((int64_t)bh * s_len + qi) * s_len);
    }

    // Online softmax across `ki in 0..k_limit`: each thread handles one `ki` per step of 128?
    // Even faster & cleaner: each of the 4 warps processes `ki = wid, wid + 4, wid + 8, ...`
    // using all 32 lanes to dot `head_dim` (`d = lane, lane+32, ...`) and accumulate `v_acc` in registers!
    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f; // up to head_dim = 128 (4 x 32 lanes)

    for (int ki = wid; ki < k_limit; ki += 4) {
        const __nv_bfloat16* k_ptr = k + ((int64_t)bi * s_len + ki) * k_s_stride + (int64_t)hi * head_dim;
        float dot = 0.0f;
        if (lane < head_dim) dot += s_q[lane] * __bfloat162float(k_ptr[lane]);
        if (lane + 32 < head_dim) dot += s_q[lane + 32] * __bfloat162float(k_ptr[lane + 32]);
        if (lane + 64 < head_dim) dot += s_q[lane + 64] * __bfloat162float(k_ptr[lane + 64]);
        if (lane + 96 < head_dim) dot += s_q[lane + 96] * __bfloat162float(k_ptr[lane + 96]);
        dot = warp_reduce_sum(dot);
        if (bias_row != nullptr) {
            dot += bias_row[ki];
        }

        float m_new = fmaxf(m_i, dot);
        float alpha = (m_i == -FLT_MAX) ? 0.0f : expf(m_i - m_new);
        float p = expf(dot - m_new);
        l_i = l_i * alpha + p;
        m_i = m_new;

        const __nv_bfloat16* v_ptr = v + ((int64_t)bi * s_len + ki) * v_s_stride + (int64_t)hi * head_dim;
        if (lane < head_dim) acc0 = acc0 * alpha + p * __bfloat162float(v_ptr[lane]);
        if (lane + 32 < head_dim) acc1 = acc1 * alpha + p * __bfloat162float(v_ptr[lane + 32]);
        if (lane + 64 < head_dim) acc2 = acc2 * alpha + p * __bfloat162float(v_ptr[lane + 64]);
        if (lane + 96 < head_dim) acc3 = acc3 * alpha + p * __bfloat162float(v_ptr[lane + 96]);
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
        __nv_bfloat16* o_ptr = out + ((int64_t)bi * s_len + qi) * (heads * head_dim) + (int64_t)hi * head_dim;
        o_ptr[tid] = __float2bfloat16(val);
    }
}

__global__ void t5_rel_pos_bias_f32_kernel(
    const float* __restrict__ rel_table, // [num_buckets, heads]
    float* __restrict__ out_bias,        // [heads, s_len, s_len]
    int s_len,
    int heads,
    int num_buckets,
    int max_distance
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t ss = (int64_t)s_len * s_len;
    int64_t total = (int64_t)heads * ss;
    if (idx >= total) return;
    int h = (int)(idx / ss);
    int rem = (int)(idx % ss);
    int qi = rem / s_len;
    int ki = rem % s_len;
    int rel = ki - qi;
    int half_buckets = num_buckets / 2;
    int bucket = (rel > 0) ? half_buckets : 0;
    int abs_rel = (rel < 0) ? -rel : rel;
    int max_exact = half_buckets / 2;
    if (abs_rel < max_exact) {
        bucket += abs_rel;
    } else {
        float ratio = (float)abs_rel / (float)max_exact;
        float denom = logf((float)max_distance / (float)max_exact);
        int val = max_exact + (int)(logf(ratio) / denom * (float)(half_buckets - max_exact));
        if (val > half_buckets - 1) val = half_buckets - 1;
        bucket += val;
    }
    out_bias[idx] = rel_table[bucket * heads + h];
}

__global__ void zero_masked_tail_bf16_kernel(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ valid_lens,
    int b_count,
    int s_len,
    int dim
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)b_count * s_len * dim;
    if (idx >= total) return;
    int row = (int)(idx / dim);
    int bi = row / s_len;
    int si = row % s_len;
    if (si >= valid_lens[bi]) {
        x[idx] = __float2bfloat16(0.0f);
    }
}

} // namespace

extern "C" {

void dk_patchify_3d_ex_to_bf16(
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
    int c_innermost,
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
        patchify_3d_ex_to_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw, c_innermost
        );
    } else if (in_dtype_code == 2) {
        patchify_3d_ex_to_bf16_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw, c_innermost
        );
    } else {
        patchify_3d_ex_to_bf16_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)src, (__nv_bfloat16*)dst_bf16,
            b_count, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw, c_innermost
        );
    }
}

void dk_negate_inplace_any(void* dst, int64_t n, int dtype_code, void* stream) {
    if (n <= 0) return;
    unsigned int blocks = (unsigned int)((n + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (dtype_code == 1) {
        negate_inplace_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>((__nv_bfloat16*)dst, n);
    } else if (dtype_code == 2) {
        negate_inplace_kernel<__half><<<blocks, 256, 0, cu_s>>>((__half*)dst, n);
    } else {
        negate_inplace_kernel<float><<<blocks, 256, 0, cu_s>>>((float*)dst, n);
    }
}

void dk_scaled_add_bf16(void* dst, const void* src, float scale, int64_t n, void* stream) {
    if (n <= 0 || scale == 0.0f) return;
    unsigned int blocks = (unsigned int)((n + 255) / 256);
    scaled_add_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)dst, (const __nv_bfloat16*)src, scale, n
    );
}

void dk_rms_modulate_bf16(
    const void* x_bf16,
    const void* rms_w_bf16,
    const void* scale_bf16,
    int64_t scale_b_stride,
    void* out_bf16,
    int b_count,
    int s_count,
    int dim,
    float eps,
    void* stream
) {
    int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) return;
    rms_modulate_bf16_kernel<<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16,
        (const __nv_bfloat16*)rms_w_bf16,
        (const __nv_bfloat16*)scale_bf16,
        scale_b_stride,
        (__nv_bfloat16*)out_bf16,
        s_count,
        dim,
        eps
    );
}

void dk_rms_tanh_gated_residual_bf16(
    void* x_bf16,
    const void* branch_bf16,
    const void* rms_w_bf16,
    const void* gate_bf16,
    int64_t gate_b_stride,
    int b_count,
    int s_count,
    int dim,
    float eps,
    void* stream
) {
    int rows = b_count * s_count;
    if (rows <= 0 || dim <= 0) return;
    rms_tanh_gated_residual_bf16_kernel<<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16,
        (const __nv_bfloat16*)branch_bf16,
        (const __nv_bfloat16*)rms_w_bf16,
        (const __nv_bfloat16*)gate_bf16,
        gate_b_stride,
        s_count,
        dim,
        eps
    );
}

void dk_wan_rms_norm_nthwc_bf16(
    const void* x_bf16,
    const float* gamma_f32,
    void* out_bf16,
    int64_t rows,
    int c,
    int apply_silu,
    void* stream
) {
    if (rows <= 0 || c <= 0) return;
    wan_rms_norm_nthwc_bf16_kernel<<<(unsigned int)rows, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16,
        gamma_f32,
        (__nv_bfloat16*)out_bf16,
        c,
        apply_silu
    );
}

void dk_wan_causal_im2col_3d_slice_bf16(
    const void* x_bf16,
    int t_x,
    const void* cache_bf16,
    int t_cache,
    void* col_bf16,
    int64_t row_offset,
    int64_t row_count,
    int t_pad_zeros,
    int h_in,
    int w_in,
    int c_in,
    int t_out,
    int h_out,
    int w_out,
    int kt,
    int kh,
    int kw,
    int st,
    int sh,
    int sw,
    int pad_h_top,
    int pad_w_left,
    void* stream
) {
    int k_col = kt * kh * kw * c_in;
    int64_t total = row_count * (int64_t)k_col;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    wan_causal_im2col_3d_slice_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16,
        t_x,
        (const __nv_bfloat16*)cache_bf16,
        t_cache,
        (__nv_bfloat16*)col_bf16,
        row_offset,
        row_count,
        t_pad_zeros,
        h_in,
        w_in,
        c_in,
        t_out,
        h_out,
        w_out,
        kt,
        kh,
        kw,
        st,
        sh,
        sw,
        pad_h_top,
        pad_w_left
    );
}

void dk_wan_time_upsample2x_interleave_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int b_count,
    int t_in,
    int hw,
    int c,
    void* stream
) {
    int64_t total = (int64_t)b_count * (2 * t_in) * hw * c;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    wan_time_upsample2x_interleave_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst_bf16, b_count, t_in, hw, c
    );
}

void dk_wan_avg_down_3d_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int b_count,
    int t_in,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int factor_t,
    int factor_s,
    int add_to_dst,
    void* stream
) {
    int pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    int t_out = (t_in + pad_t) / factor_t;
    int h_out = h_in / factor_s;
    int w_out = w_in / factor_s;
    int64_t total = (int64_t)b_count * t_out * h_out * w_out * c_out;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    wan_avg_down_3d_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16,
        (__nv_bfloat16*)dst_bf16,
        b_count,
        t_in,
        h_in,
        w_in,
        c_in,
        c_out,
        factor_t,
        factor_s,
        add_to_dst
    );
}

void dk_wan_dup_up_3d_bf16(
    const void* src_bf16,
    void* dst_bf16,
    int b_count,
    int t_in,
    int h_in,
    int w_in,
    int c_in,
    int c_out,
    int factor_t,
    int factor_s,
    int first_chunk,
    int add_to_dst,
    void* stream
) {
    int t_skip = (first_chunk != 0) ? (factor_t - 1) : 0;
    int t_out = t_in * factor_t - t_skip;
    int h_out = h_in * factor_s;
    int w_out = w_in * factor_s;
    int64_t total = (int64_t)b_count * t_out * h_out * w_out * c_out;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    wan_dup_up_3d_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)src_bf16,
        (__nv_bfloat16*)dst_bf16,
        b_count,
        t_in,
        h_in,
        w_in,
        c_in,
        c_out,
        factor_t,
        factor_s,
        first_chunk,
        add_to_dst
    );
}

void dk_wan_ncthw_to_nthwc_patchify_bf16(
    const void* src,
    void* dst_bf16,
    int b_count,
    int c_in,
    int t_len,
    int h_in,
    int w_in,
    int patch_size,
    int in_dtype_code,
    void* stream
) {
    int h_p = h_in / patch_size;
    int w_p = w_in / patch_size;
    int c_out = c_in * patch_size * patch_size;
    int64_t total = (int64_t)b_count * t_len * h_p * w_p * c_out;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (in_dtype_code == 1) {
        wan_ncthw_to_nthwc_patchify_bf16_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src, (__nv_bfloat16*)dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size
        );
    } else if (in_dtype_code == 2) {
        wan_ncthw_to_nthwc_patchify_bf16_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __half*)src, (__nv_bfloat16*)dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size
        );
    } else {
        wan_ncthw_to_nthwc_patchify_bf16_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const float*)src, (__nv_bfloat16*)dst_bf16, b_count, c_in, t_len, h_in, w_in, patch_size
        );
    }
}

void dk_wan_nthwc_unpatchify_to_ncthw(
    const void* src_bf16,
    void* dst,
    int b_count,
    int c_out,
    int t_len,
    int h_p,
    int w_p,
    int patch_size,
    int out_dtype_code,
    void* stream
) {
    int64_t total = (int64_t)b_count * c_out * t_len * (h_p * patch_size) * (w_p * patch_size);
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    cudaStream_t cu_s = (cudaStream_t)stream;
    if (out_dtype_code == 1) {
        wan_nthwc_unpatchify_to_ncthw_kernel<__nv_bfloat16><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (__nv_bfloat16*)dst, b_count, c_out, t_len, h_p, w_p, patch_size
        );
    } else if (out_dtype_code == 2) {
        wan_nthwc_unpatchify_to_ncthw_kernel<__half><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (__half*)dst, b_count, c_out, t_len, h_p, w_p, patch_size
        );
    } else {
        wan_nthwc_unpatchify_to_ncthw_kernel<float><<<blocks, 256, 0, cu_s>>>(
            (const __nv_bfloat16*)src_bf16, (float*)dst, b_count, c_out, t_len, h_p, w_p, patch_size
        );
    }
}

void dk_quick_gelu_bf16(const void* x_bf16, void* out_bf16, int64_t n, void* stream) {
    if (n <= 0) return;
    unsigned int blocks = (unsigned int)((n + 255) / 256);
    quick_gelu_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)x_bf16, (__nv_bfloat16*)out_bf16, n
    );
}

void dk_geglu_split_bf16(
    const void* wi0_wi1_bf16,
    void* out_bf16,
    int64_t rows,
    int ff_dim,
    int act_mode,
    void* stream
) {
    int64_t total = rows * (int64_t)ff_dim;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    geglu_split_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)wi0_wi1_bf16, (__nv_bfloat16*)out_bf16, rows, ff_dim, act_mode
    );
}

void dk_masked_biased_sdpa_bf16(
    const void* q_bf16,
    int64_t q_s_stride,
    const void* k_bf16,
    int64_t k_s_stride,
    const void* v_bf16,
    int64_t v_s_stride,
    const float* bias_f32,
    int bias_heads,
    const int32_t* valid_lens_dev,
    void* out_bf16,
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
    size_t smem_bytes = (128 + 4 + 4 + 4 * 128) * sizeof(float);
    masked_biased_sdpa_bf16_kernel<<<grid, 128, smem_bytes, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)q_bf16,
        q_s_stride,
        (const __nv_bfloat16*)k_bf16,
        k_s_stride,
        (const __nv_bfloat16*)v_bf16,
        v_s_stride,
        bias_f32,
        bias_heads,
        valid_lens_dev,
        (__nv_bfloat16*)out_bf16,
        s_len,
        heads,
        head_dim,
        sm_scale,
        is_causal
    );
}

void dk_t5_rel_pos_bias_f32(
    const float* rel_table_f32,
    float* out_bias_f32,
    int s_len,
    int heads,
    int num_buckets,
    int max_distance,
    void* stream
) {
    int64_t total = (int64_t)heads * s_len * s_len;
    if (total <= 0) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    t5_rel_pos_bias_f32_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        rel_table_f32, out_bias_f32, s_len, heads, num_buckets, max_distance
    );
}

void dk_zero_masked_tail_bf16(
    void* x_bf16,
    const int32_t* valid_lens_dev,
    int b_count,
    int s_len,
    int dim,
    void* stream
) {
    int64_t total = (int64_t)b_count * s_len * dim;
    if (total <= 0 || valid_lens_dev == nullptr) return;
    unsigned int blocks = (unsigned int)((total + 255) / 256);
    zero_masked_tail_bf16_kernel<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (__nv_bfloat16*)x_bf16, valid_lens_dev, b_count, s_len, dim
    );
}

} // extern "C"
