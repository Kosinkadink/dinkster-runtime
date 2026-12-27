// Low-Bit Quantization & Sparse-Attention CUDA Kernels (`quant4.cu`):
// - Blackwell `sm_120a` hardware `NVFP4 x NVFP4` (`SM120_16x8x64_TN_VS` `e2m1.e2m1.f32.ue4m3`) Tensor Core GEMM
// - Fused `M = 1` `NVFP4`, `W4A8 ConvRot`, and `FP8 E4M3` GEMV kernels (`CUgraph`-capturable)
// - L2-tiled `NVFP4 -> BF16/FP16` and `W4A8 -> INT8` unpackers + `W4A8` `m16n8k32.s32.s8.s8.s32` MMA GEMM
// - `SVDQuant` rank-R residual kernels (`M = 1` & `M > 1` smooth / pre-quant scale)
// - Micro-scaled `FP8 QK^T` (`m16n8k32.e4m3`) + dual-level `PV-Skip` (`BF16 m16n8k16 PV`) Flash/Sage Attention
// - GPU-accelerated offline `F32 -> NVFP4` and `F32 -> W4A8 ConvRot` quantizers for `dinkster-cli quantize`

#include <cstdint>
#include <cmath>
#include <cstring>
#include <type_traits>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#if CUDA_VERSION >= 12080
#include <cuda_fp4.h>
#endif

namespace {

__device__ __forceinline__ float warp_reduce_sum_q4(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, mask);
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_max_q4(float v) {
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, mask));
    }
    return v;
}

__device__ __forceinline__ float silu_q4(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float gelu_tanh_q4(float x) {
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(k0 * (x + k1 * x * x * x)));
}

__device__ __forceinline__ int8_t float_to_i8_rn_sat(float v) {
    int32_t q;
    asm volatile("cvt.rni.sat.s8.f32 %0, %1;" : "=r"(q) : "f"(v));
    return static_cast<int8_t>(q);
}

template <typename T>
__device__ __forceinline__ float to_f32_q4(T v);

template <>
__device__ __forceinline__ float to_f32_q4<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float to_f32_q4<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32_q4<float>(float v) {
    return v;
}

template <typename T>
__device__ __forceinline__ T from_f32_q4(float v);

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32_q4<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <>
__device__ __forceinline__ __half from_f32_q4<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ float from_f32_q4<float>(float v) {
    return v;
}

__device__ __forceinline__ float ue4m3_byte_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    *reinterpret_cast<uint8_t*>(&f) = b;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_byte(float v) {
    if (!(v > 0.0f)) return 0;
    if (v > 448.0f) v = 448.0f;
    __nv_fp8_e4m3 f(v);
    return *reinterpret_cast<uint8_t*>(&f);
}

__constant__ float c_e2m1_lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

__device__ __forceinline__ uint8_t f32_to_e2m1_nibble(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = fabsf(v);
    uint8_t code;
    if (a <= 0.25f) {
        code = 0u; // round-to-even at 0.25 -> 0.0 (even)
    } else if (a < 0.75f) {
        code = 1u; // 0.5
    } else if (a <= 1.25f) {
        code = 2u; // round-to-even at 1.25 -> 1.0 (even mantissa 0)
    } else if (a < 1.75f) {
        code = 3u; // 1.5
    } else if (a <= 2.5f) {
        code = 4u; // round-to-even at 2.5 -> 2.0 (even mantissa 0)
    } else if (a < 3.5f) {
        code = 5u; // 3.0
    } else if (a <= 5.0f) {
        code = 6u; // round-to-even at 5.0 -> 4.0 (even mantissa 0)
    } else {
        code = 7u; // 6.0
    }
    return sign | code;
}

__device__ __forceinline__ uint8_t pack_e2m1_lo_first(float v0, float v1) {
#if CUDA_VERSION >= 12080
    __nv_fp4x2_storage_t pk = __nv_cvt_float2_to_fp4x2(make_float2(v0, v1), __NV_E2M1, cudaRoundNearest);
    return static_cast<uint8_t>(pk);
#else
    return f32_to_e2m1_nibble(v0) | (f32_to_e2m1_nibble(v1) << 4);
#endif
}

// ============================================================================
// 1. NVFP4 Activation Quantizer (1 CTA per padded row, 256 threads)
// ============================================================================
template <typename T>
__global__ void __launch_bounds__(256) nvfp4_quant_act_kernel(
    const T* __restrict__ x,
    int act_mode, // 0=None, 1=GeluTanh, 2=SwiGlu, 3=RmsNorm
    const T* __restrict__ rms_w,
    float rms_eps,
    const T* __restrict__ pre_quant_scale,
    const T* __restrict__ smooth_scale,
    T* __restrict__ x_act_out, // optional [M, K] pre-smooth activated output for SVDQuant
    uint8_t* __restrict__ q_fp4_out,
    uint8_t* __restrict__ sfa_ue4m3_out,
    float* __restrict__ act_scale2_out,
    int64_t m_real,
    int64_t k
) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t k_half = k >> 1;
    const int64_t k_blks = k >> 4;

    if (row >= m_real) {
        // Zero padding rows [m_real .. m_pad)
        uint8_t* q_row = q_fp4_out + row * k_half;
        uint8_t* sf_row = sfa_ue4m3_out + row * k_blks;
        for (int64_t i = tid; i < k_half; i += 256) q_row[i] = 0;
        for (int64_t i = tid; i < k_blks; i += 256) sf_row[i] = 0;
        if (tid == 0) act_scale2_out[row] = 0.0f;
        return;
    }

    const int64_t in_stride = (act_mode == 2) ? (2 * k) : k;
    const T* x_row = x + row * in_stride;

    float rstd = 1.0f;
    if (act_mode == 3) {
        float sq = 0.0f;
        for (int64_t c = tid; c < k; c += 256) {
            float v = to_f32_q4(x_row[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float total = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) total = warp_reduce_sum_q4(total);
        if (tid == 0) s_red[0] = rsqrtf(total / static_cast<float>(k) + rms_eps);
        __syncthreads();
        rstd = s_red[0];
    }

    auto eval_col = [&](int64_t c, float& raw_act) -> float {
        float v;
        if (act_mode == 3) {
            float xn = to_f32_q4(from_f32_q4<T>(to_f32_q4(x_row[c]) * rstd));
            float wv = rms_w ? to_f32_q4(rms_w[c]) : 1.0f;
            v = to_f32_q4(from_f32_q4<T>(xn * wv));
        } else if (act_mode == 2) {
            float g = to_f32_q4(x_row[c]);
            float u = to_f32_q4(x_row[k + c]);
            float sg = to_f32_q4(from_f32_q4<T>(silu_q4(g)));
            v = to_f32_q4(from_f32_q4<T>(sg * u));
        } else if (act_mode == 1) {
            v = to_f32_q4(from_f32_q4<T>(gelu_tanh_q4(to_f32_q4(x_row[c]))));
        } else {
            v = to_f32_q4(x_row[c]);
        }
        if (pre_quant_scale) {
            v *= to_f32_q4(pre_quant_scale[c]);
        }
        raw_act = v;
        if (smooth_scale) {
            float sm = to_f32_q4(smooth_scale[c]);
            v = (fabsf(sm) > 1e-12f) ? (v / sm) : 0.0f;
        }
        return v;
    };

    // Pass 1: compute row absmax (and write optional x_act_out)
    float local_max = 0.0f;
    T* act_dst = x_act_out ? (x_act_out + row * k) : nullptr;
    for (int64_t c = tid; c < k; c += 256) {
        float raw_act;
        float v = eval_col(c, raw_act);
        if (act_dst) act_dst[c] = from_f32_q4<T>(raw_act);
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_reduce_max_q4(local_max);
    if (lane == 0) s_red[warp] = local_max;
    __syncthreads();
    float row_max = (tid < 8) ? s_red[lane] : 0.0f;
    if (warp == 0) row_max = warp_reduce_max_q4(row_max);
    if (tid == 0) {
        float s2 = row_max / (448.0f * 6.0f);
        if (!(s2 > 0.0f)) s2 = 1e-12f;
        s_red[0] = s2;
        act_scale2_out[row] = s2;
    }
    __syncthreads();
    const float row_s2 = s_red[0];
    const float inv_row_s2 = 1.0f / row_s2;

    // Pass 2: 1 thread per 16-element block (`k_blks = k / 16`)
    uint8_t* q_row = q_fp4_out + row * k_half;
    uint8_t* sf_row = sfa_ue4m3_out + row * k_blks;
    for (int64_t blk = tid; blk < k_blks; blk += 256) {
        float vals[16];
        float bmax = 0.0f;
        const int64_t c0 = blk << 4;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float raw_unused;
            float v = eval_col(c0 + i, raw_unused);
            vals[i] = v;
            bmax = fmaxf(bmax, fabsf(v));
        }
        float raw_bs = (bmax * (1.0f / 6.0f)) * inv_row_s2;
        uint8_t bs_u8 = f32_to_ue4m3_byte(raw_bs);
        sf_row[blk] = bs_u8;
        float q_bs = ue4m3_byte_to_f32(bs_u8) * row_s2;
        float inv_total = (q_bs > 0.0f) ? (1.0f / q_bs) : 0.0f;

        uint8_t packed[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float a0 = fminf(fmaxf(vals[2 * j] * inv_total, -6.0f), 6.0f);
            float a1 = fminf(fmaxf(vals[2 * j + 1] * inv_total, -6.0f), 6.0f);
            packed[j] = pack_e2m1_lo_first(a0, a1);
        }
        *reinterpret_cast<uint64_t*>(q_row + (blk << 3)) = *reinterpret_cast<const uint64_t*>(packed);
    }
}

// ============================================================================
// 2. Blackwell sm_120a Hardware NVFP4 x NVFP4 Tensor Core GEMM (BM=64, BN=64, BK=128)
// ============================================================================
#if defined(DK_HAVE_SM120A_FP4)
template <typename OutT>
__global__ void __launch_bounds__(128, 4) nvfp4_gemm_sm120_kernel(
    const uint8_t* __restrict__ A,        // [M_pad, K/2] lo_first
    const uint8_t* __restrict__ B,        // [N, K/2] lo_first
    const uint8_t* __restrict__ SFA,      // [M_pad, K/16] UE4M3
    const uint8_t* __restrict__ SFB,      // [N, K/16] UE4M3
    const float* __restrict__ act_scale2, // [M_pad]
    const float* __restrict__ w_scale2,   // [N]
    const float* __restrict__ bias_f32,   // optional [N]
    const OutT* __restrict__ residual,    // optional [M, N]
    const float* __restrict__ gate_or_scale,
    const int32_t* __restrict__ seg_ids,
    OutT* __restrict__ C,                 // [M, N]
    int64_t M_real,
    int64_t M_pad,
    int64_t N,
    int64_t K,
    int epilogue_mode
) {
#if defined(__CUDA_ARCH__) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH_FAMILY_SPECIFIC__ == 1200)))
    __shared__ __align__(16) uint8_t smem_A[2][64][80];
    __shared__ __align__(16) uint8_t smem_B[2][64][80];
    __shared__ __align__(16) uint8_t smem_SFA[2][64][16];
    __shared__ __align__(16) uint8_t smem_SFB[2][64][16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;

    const int64_t m_cta = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t k_half = K >> 1;
    const int64_t k_blks = K >> 4;
    const int num_steps = static_cast<int>((K + 127) >> 7);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            acc[mi][ni][0] = 0.0f;
            acc[mi][ni][1] = 0.0f;
            acc[mi][ni][2] = 0.0f;
            acc[mi][ni][3] = 0.0f;
        }
    }

    auto load_stage = [&](int step, int stage) {
        const int64_t k_byte_off = static_cast<int64_t>(step) * 64;
        const int64_t sf_off = static_cast<int64_t>(step) * 8;
        // Load A & B: 256 x 16-byte chunks = 2 loads per thread
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 2;
            int c16 = (idx & 3) * 16;
            uint4 zv = make_uint4(0, 0, 0, 0);
            if (m_cta + r < M_pad && k_byte_off + c16 < k_half) {
                zv = *reinterpret_cast<const uint4*>(A + (m_cta + r) * k_half + k_byte_off + c16);
            }
            *reinterpret_cast<uint4*>(&smem_A[stage][r][c16]) = zv;

            uint4 bw = make_uint4(0, 0, 0, 0);
            if (n_cta + r < N && k_byte_off + c16 < k_half) {
                bw = *reinterpret_cast<const uint4*>(B + (n_cta + r) * k_half + k_byte_off + c16);
            }
            *reinterpret_cast<uint4*>(&smem_B[stage][r][c16]) = bw;
        }
        // Load SFA (threads 0..63) & SFB (threads 64..127)
        if (tid < 64) {
            int r = tid;
            uint64_t sv = 0ULL;
            if (m_cta + r < M_pad && sf_off < k_blks) {
                if (sf_off + 8 <= k_blks) {
                    sv = *reinterpret_cast<const uint64_t*>(SFA + (m_cta + r) * k_blks + sf_off);
                } else {
                    sv = static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(SFA + (m_cta + r) * k_blks + sf_off));
                }
            }
            *reinterpret_cast<uint64_t*>(&smem_SFA[stage][r][0]) = sv;
        } else {
            int r = tid - 64;
            uint64_t sv = 0ULL;
            if (n_cta + r < N && sf_off < k_blks) {
                if (sf_off + 8 <= k_blks) {
                    sv = *reinterpret_cast<const uint64_t*>(SFB + (n_cta + r) * k_blks + sf_off);
                } else {
                    sv = static_cast<uint64_t>(*reinterpret_cast<const uint32_t*>(SFB + (n_cta + r) * k_blks + sf_off));
                }
            }
            *reinterpret_cast<uint64_t*>(&smem_SFB[stage][r][0]) = sv;
        }
    };

    const int t0 = lane & 3;
    const int t1 = lane >> 2;
    const int sfa_m_off = ((lane & 1) << 3) + (lane >> 2);
    const int sfb_n_off = lane >> 2;

    load_stage(0, 0);
    __syncthreads();

    for (int step = 0; step < num_steps; ++step) {
        int cur = step & 1;
        if (step + 1 < num_steps) {
            load_stage(step + 1, cur ^ 1);
        }

        const int sub_end = (static_cast<int64_t>(step) * 128 + 64 < K) ? 2 : 1;
        for (int sub = 0; sub < sub_end; ++sub) {
            const int kb_off = sub * 32;
            const int sfb_off = sub * 4;

            uint32_t a_frag[2][4];
            uint32_t sfa_frag[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = warp_m + mi * 16;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smem_A[cur][ar + t1][kb_off]);
                const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&smem_A[cur][ar + 8 + t1][kb_off]);
                a_frag[mi][0] = r0[t0];
                a_frag[mi][1] = r1[t0];
                a_frag[mi][2] = r0[4 + t0];
                a_frag[mi][3] = r1[4 + t0];
                sfa_frag[mi] = *reinterpret_cast<const uint32_t*>(&smem_SFA[cur][ar + sfa_m_off][sfb_off]);
            }

            uint32_t b_frag[4][2];
            uint32_t sfb_frag[4];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = warp_n + ni * 8;
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(&smem_B[cur][br + t1][kb_off]);
                b_frag[ni][0] = rb[t0];
                b_frag[ni][1] = rb[4 + t0];
                sfb_frag[ni] = *reinterpret_cast<const uint32_t*>(&smem_SFB[cur][br + sfb_n_off][sfb_off]);
            }

            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                        "{%0, %1, %2, %3}, "
                        "{%4, %5, %6, %7}, "
                        "{%8, %9}, "
                        "{%0, %1, %2, %3}, "
                        "{%10}, {%11, %12}, "
                        "{%13}, {%14, %15};\n"
                        : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1]),
                          "r"(sfa_frag[mi]), "h"((uint16_t)0), "h"((uint16_t)0),
                          "r"(sfb_frag[ni]), "h"((uint16_t)0), "h"((uint16_t)0)
                    );
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;

    auto write_elem = [&](int64_t gm, int64_t gn, float d_raw, float as2) {
        float val = d_raw * (as2 * w_scale2[gn]);
        if (bias_f32) val += bias_f32[gn];
        const int64_t idx = gm * N + gn;
        if (epilogue_mode == 0) {
            C[idx] = from_f32_q4<OutT>(val);
        } else if (epilogue_mode == 1) {
            int32_t seg = seg_ids ? seg_ids[gm] : 0;
            float g = gate_or_scale[static_cast<int64_t>(seg) * N + gn];
            float qv = to_f32_q4(from_f32_q4<OutT>(val));
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + to_f32_q4(from_f32_q4<OutT>(qv * g)));
        } else if (epilogue_mode == 2) {
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + val * gate_or_scale[gn]);
        } else if (epilogue_mode == 3) {
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + to_f32_q4(from_f32_q4<OutT>(val)));
        } else if (epilogue_mode == 4) {
            const __nv_bfloat16* g_bf = reinterpret_cast<const __nv_bfloat16*>(gate_or_scale);
            float g = __bfloat162float(g_bf[gn]);
            float res = to_f32_q4(residual[idx]);
            float qv = to_f32_q4(from_f32_q4<OutT>(val));
            C[idx] = from_f32_q4<OutT>(res + qv * g);
        } else if (epilogue_mode == 5) {
            C[idx] = from_f32_q4<OutT>(to_f32_q4(residual[idx]) + val);
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t gm0 = m_cta + warp_m + mi * 16 + r0;
        int64_t gm1 = m_cta + warp_m + mi * 16 + r1;
        float as2_0 = (gm0 < M_real) ? act_scale2[gm0] : 0.0f;
        float as2_1 = (gm1 < M_real) ? act_scale2[gm1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
            int64_t gn1 = gn0 + 1;
            if (gm0 < M_real) {
                if (gn0 < N) write_elem(gm0, gn0, acc[mi][ni][0], as2_0);
                if (gn1 < N) write_elem(gm0, gn1, acc[mi][ni][1], as2_0);
            }
            if (gm1 < M_real) {
                if (gn0 < N) write_elem(gm1, gn0, acc[mi][ni][2], as2_1);
                if (gn1 < N) write_elem(gm1, gn1, acc[mi][ni][3], as2_1);
            }
        }
    }
#endif
}
#endif

// ============================================================================
// 3. L2-Tiled NVFP4 -> BF16/FP16 Dequantizer (for AWQ full_precision_mm & pre-SM120)
// ============================================================================
template <typename OutT>
__global__ void __launch_bounds__(256) nvfp4_dequant_tile_kernel(
    const uint8_t* __restrict__ w_fp4,    // [N, K/2] lo_first
    const uint8_t* __restrict__ sfb,      // [N, K/16] UE4M3
    const float* __restrict__ w_scale2,   // [N]
    OutT* __restrict__ out_tile,          // [row_count, K]
    int64_t row_offset,
    int64_t row_count,
    int64_t k
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = c_e2m1_lut[threadIdx.x];
    __syncthreads();

    const int64_t total_blocks = row_count * (k >> 4);
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const int64_t k_blks = k >> 4;
    const int64_t r_local = idx / k_blks;
    const int64_t blk = idx % k_blks;
    const int64_t r_global = row_offset + r_local;

    const float sc = ue4m3_byte_to_f32(sfb[r_global * k_blks + blk]) * w_scale2[r_global];
    const uint64_t raw8 = *reinterpret_cast<const uint64_t*>(w_fp4 + r_global * (k >> 1) + (blk << 3));
    const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);

    OutT* dst = out_tile + r_local * k + (blk << 4);
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        uint8_t b = bytes[j];
        dst[2 * j]     = from_f32_q4<OutT>(s_lut[b & 0xF] * sc);
        dst[2 * j + 1] = from_f32_q4<OutT>(s_lut[b >> 4] * sc);
    }
}

// Fast BM=16, BN=128, BK=64 W4A16 Tensor Core MMA for M <= 16 (prefix-cached VLM suffix & micro-batches)
template <typename T>
__global__ void __launch_bounds__(128, 3) nvfp4_w4a16_m16_mma_gemm_kernel(
    const T* __restrict__ A,             // [M, K] (M <= 16)
    const uint8_t* __restrict__ B_fp4,   // [N, K/2] lo_first
    const uint8_t* __restrict__ SFB,     // [N, K/16] UE4M3
    const float* __restrict__ w_scale2,  // [N]
    const float* __restrict__ bias_f32,  // [N] or nullptr
    T* __restrict__ C,                   // [M, N]
    int64_t M,
    int64_t N,
    int64_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) T smem_A[16][72];
    __shared__ __align__(16) T smem_B[128][72];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..3 -> 4 warps across BN=128 (32 N-rows per warp!)
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int t1 = lane >> 2;
    if (tid < 16) s_lut[tid] = c_e2m1_lut[tid];

    const int warp_n = warp_id * 32;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.x) * 128;
    const int64_t k_half = K >> 1;
    const int64_t k_blks = K >> 4;
    const int num_steps = static_cast<int>((K + 63) >> 6);

    float acc[4][4];
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        acc[ni][0] = acc[ni][1] = acc[ni][2] = acc[ni][3] = 0.0f;
    }
    __syncthreads();

    for (int step = 0; step < num_steps; ++step) {
        const int64_t k_off = static_cast<int64_t>(step) * 64;
        // Load A [16, 64]: 128 x 8-elem uint4 = 1 uint4 per thread!
        {
            int r = tid >> 3;       // 0..15
            int c8 = (tid & 7) * 8; // 0..56
            uint4 av = make_uint4(0, 0, 0, 0);
            if (r < M && k_off + c8 < K) {
                if (k_off + c8 + 8 <= K) {
                    av = *reinterpret_cast<const uint4*>(A + r * K + k_off + c8);
                } else {
                    T tmp[8] = {};
                    for (int e = 0; e < 8 && k_off + c8 + e < K; ++e) tmp[e] = A[r * K + k_off + c8 + e];
                    av = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            *reinterpret_cast<uint4*>(&smem_A[r][c8]) = av;
        }
        // Unpack B_fp4 [128, 64]: 512 x 16-weight groups = 4 groups per thread!
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128; // 0..511
            int r = idx >> 2;           // 0..127
            int g_sub = idx & 3;        // 0..3
            int64_t gn = n_cta + r;
            int64_t gk_blk = (k_off >> 4) + g_sub;
            T dst16[16];
            if (gn < N && gk_blk < k_blks) {
                float sc = ue4m3_byte_to_f32(SFB[gn * k_blks + gk_blk]) * w_scale2[gn];
                uint64_t raw8 = *reinterpret_cast<const uint64_t*>(B_fp4 + gn * k_half + (gk_blk << 3));
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t b = bytes[j];
                    dst16[2 * j]     = from_f32_q4<T>(s_lut[b & 0xF] * sc);
                    dst16[2 * j + 1] = from_f32_q4<T>(s_lut[b >> 4] * sc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) dst16[j] = from_f32_q4<T>(0.0f);
            }
            *reinterpret_cast<uint4*>(&smem_B[r][g_sub * 16])     = *reinterpret_cast<const uint4*>(&dst16[0]);
            *reinterpret_cast<uint4*>(&smem_B[r][g_sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&dst16[8]);
        }
        __syncthreads();

        const int sub_end = static_cast<int>(min(int64_t(4), (K - k_off) >> 4));
        for (int sub = 0; sub < sub_end; ++sub) {
            const int kb_off = sub * 16;
            const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smem_A[t1][kb_off]);
            const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&smem_A[8 + t1][kb_off]);
            uint32_t a0 = r0[t0], a1 = r1[t0], a2 = r0[4 + t0], a3 = r1[4 + t0];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(&smem_B[warp_n + ni * 8 + t1][kb_off]);
                uint32_t b0 = rb[t0], b1 = rb[4 + t0];
                if constexpr (sizeof(T) == 2 && std::is_same_v<T, __nv_bfloat16>) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                } else {
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(acc[ni][0]), "+f"(acc[ni][1]), "+f"(acc[ni][2]), "+f"(acc[ni][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
                    );
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    #pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
        int64_t gn1 = gn0 + 1;
        float b0 = (bias_f32 && gn0 < N) ? bias_f32[gn0] : 0.0f;
        float b1 = (bias_f32 && gn1 < N) ? bias_f32[gn1] : 0.0f;
        if (r0 < M) {
            if (gn0 < N) C[r0 * N + gn0] = from_f32_q4<T>(acc[ni][0] + b0);
            if (gn1 < N) C[r0 * N + gn1] = from_f32_q4<T>(acc[ni][1] + b1);
        }
        if (r1 < M) {
            if (gn0 < N) C[r1 * N + gn0] = from_f32_q4<T>(acc[ni][2] + b0);
            if (gn1 < N) C[r1 * N + gn1] = from_f32_q4<T>(acc[ni][3] + b1);
        }
    }
#endif
}

// Fused W4A16 Tensor-Core MMA GEMM (`1 <= M <= 128`, `NVFP4-AWQ` `full_precision_mm = true` with ZERO global BF16 tile materialization)
template <typename T>
__global__ void __launch_bounds__(128, 3) nvfp4_w4a16_mma_gemm_kernel(
    const T* __restrict__ A,             // [M, K]
    const uint8_t* __restrict__ B_fp4,   // [N, K/2] lo_first
    const uint8_t* __restrict__ SFB,     // [N, K/16] UE4M3
    const float* __restrict__ w_scale2,  // [N]
    const float* __restrict__ bias_f32,  // [N] or nullptr
    T* __restrict__ C,                   // [M, N]
    int64_t M,
    int64_t N,
    int64_t K
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) T smem_A[64][72];
    __shared__ __align__(16) T smem_B[64][72];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int t1 = lane >> 2;
    if (tid < 16) s_lut[tid] = c_e2m1_lut[tid];
    __syncthreads();

    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int64_t m_cta = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t k_half = K >> 1;
    const int64_t k_blks = K >> 4;
    const int num_steps = static_cast<int>((K + 63) >> 6);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int step = 0; step < num_steps; ++step) {
        const int64_t k_off = static_cast<int64_t>(step) * 64;
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 3;
            int c8 = (idx & 7) * 8;
            uint4 av = make_uint4(0, 0, 0, 0);
            if (m_cta + r < M && k_off + c8 < K) {
                if (k_off + c8 + 8 <= K) {
                    av = *reinterpret_cast<const uint4*>(A + (m_cta + r) * K + k_off + c8);
                } else {
                    T tmp[8] = {};
                    for (int e = 0; e < 8 && k_off + c8 + e < K; ++e) {
                        tmp[e] = A[(m_cta + r) * K + k_off + c8 + e];
                    }
                    av = *reinterpret_cast<const uint4*>(tmp);
                }
            }
            *reinterpret_cast<uint4*>(&smem_A[r][c8]) = av;
        }

        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 2;
            int g_sub = idx & 3;
            int64_t gn = n_cta + r;
            int64_t gk_blk = (k_off >> 4) + g_sub;
            T dst16[16];
            if (gn < N && gk_blk < k_blks) {
                float sc = ue4m3_byte_to_f32(SFB[gn * k_blks + gk_blk]) * w_scale2[gn];
                uint64_t raw8 = *reinterpret_cast<const uint64_t*>(B_fp4 + gn * k_half + (gk_blk << 3));
                const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&raw8);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    uint8_t b = bytes[j];
                    dst16[2 * j]     = from_f32_q4<T>(s_lut[b & 0xF] * sc);
                    dst16[2 * j + 1] = from_f32_q4<T>(s_lut[b >> 4] * sc);
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) dst16[j] = from_f32_q4<T>(0.0f);
            }
            *reinterpret_cast<uint4*>(&smem_B[r][g_sub * 16])     = *reinterpret_cast<const uint4*>(&dst16[0]);
            *reinterpret_cast<uint4*>(&smem_B[r][g_sub * 16 + 8]) = *reinterpret_cast<const uint4*>(&dst16[8]);
        }
        __syncthreads();

        const int sub_end = static_cast<int>(min(int64_t(4), (K - k_off) >> 4));
        for (int sub = 0; sub < sub_end; ++sub) {
            const int kb_off = sub * 16;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = warp_m + mi * 16;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smem_A[ar + t1][kb_off]);
                const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&smem_A[ar + 8 + t1][kb_off]);
                a_frag[mi][0] = r0[t0];
                a_frag[mi][1] = r1[t0];
                a_frag[mi][2] = r0[4 + t0];
                a_frag[mi][3] = r1[4 + t0];
            }
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = warp_n + ni * 8;
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(&smem_B[br + t1][kb_off]);
                b_frag[ni][0] = rb[t0];
                b_frag[ni][1] = rb[4 + t0];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    if constexpr (sizeof(T) == 2 && std::is_same_v<T, __nv_bfloat16>) {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                        );
                    } else {
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+f"(acc[mi][ni][0]), "+f"(acc[mi][ni][1]), "+f"(acc[mi][ni][2]), "+f"(acc[mi][ni][3])
                            : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                              "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t gm0 = m_cta + warp_m + mi * 16 + r0;
        int64_t gm1 = m_cta + warp_m + mi * 16 + r1;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
            int64_t gn1 = gn0 + 1;
            float b0 = (bias_f32 && gn0 < N) ? bias_f32[gn0] : 0.0f;
            float b1 = (bias_f32 && gn1 < N) ? bias_f32[gn1] : 0.0f;
            if (gm0 < M) {
                if (gn0 < N) C[gm0 * N + gn0] = from_f32_q4<T>(acc[mi][ni][0] + b0);
                if (gn1 < N) C[gm0 * N + gn1] = from_f32_q4<T>(acc[mi][ni][1] + b1);
            }
            if (gm1 < M) {
                if (gn0 < N) C[gm1 * N + gn0] = from_f32_q4<T>(acc[mi][ni][2] + b0);
                if (gn1 < N) C[gm1 * N + gn1] = from_f32_q4<T>(acc[mi][ni][3] + b1);
            }
        }
    }
#endif
}

template <typename T>
__global__ void __launch_bounds__(256) apply_prequant_or_smooth_kernel(
    const T* __restrict__ x_in,
    const T* __restrict__ pre_quant_scale,
    const T* __restrict__ smooth_scale,
    T* __restrict__ x_out,
    int64_t rows,
    int64_t k
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = rows * k;
    if (idx >= total) return;
    int64_t c = idx % k;
    float v = to_f32_q4(x_in[idx]);
    if (pre_quant_scale) v *= to_f32_q4(pre_quant_scale[c]);
    if (smooth_scale) {
        float sm = to_f32_q4(smooth_scale[c]);
        v = (fabsf(sm) > 1e-12f) ? (v / sm) : 0.0f;
    }
    x_out[idx] = from_f32_q4<T>(v);
}

// ============================================================================
// 4. Fused M = 1 NVFP4 GEMV (Autoregressive LLM Decode, CUgraph-Capturable)
// ============================================================================
template <int ACT_MODE>
__global__ void __launch_bounds__(256) nvfp4_gemv_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const __nv_bfloat16* __restrict__ pre_quant_scale,
    const __nv_bfloat16* __restrict__ smooth_scale,
    __nv_bfloat16* __restrict__ x_act_out,
    const uint8_t* __restrict__ w_fp4,  // [N, K/2] lo_first
    const uint8_t* __restrict__ sfb,    // [N, K/16] UE4M3
    const float* __restrict__ w_scale2, // [N]
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    extern __shared__ __nv_bfloat16 s_x_bf16[];
    __shared__ float s_red[8];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 16) s_lut[tid] = c_e2m1_lut[tid];

    float rstd = 1.0f;
    if constexpr (ACT_MODE == 2) { // RmsNorm
        float sq = 0.0f;
        for (int c = tid; c < K; c += 256) {
            float v = __bfloat162float(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        __syncthreads();
        rstd = s_red[0];
    }

    const bool write_act = (x_act_out != nullptr) && (blockIdx.x == 0);
    for (int c = tid; c < K; c += 256) {
        float v;
        if constexpr (ACT_MODE == 2) {
            float xn = __bfloat162float(__float2bfloat16(__bfloat162float(x[c]) * rstd));
            float wv = rms_w ? __bfloat162float(rms_w[c]) : 1.0f;
            v = __bfloat162float(__float2bfloat16(xn * wv));
        } else if constexpr (ACT_MODE == 1) { // SwiGlu
            float g = __bfloat162float(x[c]);
            float u = __bfloat162float(x[K + c]);
            float sg = __bfloat162float(__float2bfloat16(silu_q4(g)));
            v = __bfloat162float(__float2bfloat16(sg * u));
        } else if constexpr (ACT_MODE == 3) { // GeluTanh
            v = __bfloat162float(__float2bfloat16(gelu_tanh_q4(__bfloat162float(x[c]))));
        } else {
            v = __bfloat162float(x[c]);
        }
        if (pre_quant_scale) v *= __bfloat162float(pre_quant_scale[c]);
        if (write_act) x_act_out[c] = __float2bfloat16(v);
        if (smooth_scale) {
            float sm = __bfloat162float(smooth_scale[c]);
            v = (fabsf(sm) > 1e-12f) ? (v / sm) : 0.0f;
        }
        s_x_bf16[c] = __float2bfloat16(v);
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const int k_half = K >> 1;
    const int k_blks = K >> 4;
    const uint8_t* w_row = w_fp4 + static_cast<int64_t>(n) * k_half;
    const uint8_t* sf_row = sfb + static_cast<int64_t>(n) * k_blks;

    float acc = 0.0f;
    // Fast path: 32 FP4 elements (16 bytes = uint4, 2 E4M3 scales = uint16_t) per lane step when K % 32 == 0
    if ((K & 31) == 0 && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0)) {
        const int n_vec = K >> 5;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        const uint16_t* sf_vec = reinterpret_cast<const uint16_t*>(sf_row);
        for (int vi = lane; vi < n_vec; vi += 32) {
            const uint4 w16 = w_vec[vi];
            const uint16_t sf2 = sf_vec[vi];
            const float s0 = ue4m3_byte_to_f32(static_cast<uint8_t>(sf2 & 0xFF));
            const float s1 = ue4m3_byte_to_f32(static_cast<uint8_t>(sf2 >> 8));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w16);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(s_x_bf16 + (vi << 5));

            float sub0 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = wb[j];
                float2 xf = __bfloat1622float2(xp[j]);
                sub0 = fmaf(s_lut[b & 0xF], xf.x, sub0);
                sub0 = fmaf(s_lut[b >> 4], xf.y, sub0);
            }
            float sub1 = 0.0f;
            #pragma unroll
            for (int j = 8; j < 16; ++j) {
                uint8_t b = wb[j];
                float2 xf = __bfloat1622float2(xp[j]);
                sub1 = fmaf(s_lut[b & 0xF], xf.x, sub1);
                sub1 = fmaf(s_lut[b >> 4], xf.y, sub1);
            }
            acc = fmaf(sub0, s0, acc);
            acc = fmaf(sub1, s1, acc);
        }
    } else {
        for (int blk = lane; blk < k_blks; blk += 32) {
            float s = ue4m3_byte_to_f32(sf_row[blk]);
            const uint8_t* wb = w_row + (blk << 3);
            const __nv_bfloat16* xp = s_x_bf16 + (blk << 4);
            float sub = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint8_t b = wb[j];
                sub = fmaf(s_lut[b & 0xF], __bfloat162float(xp[2 * j]), sub);
                sub = fmaf(s_lut[b >> 4], __bfloat162float(xp[2 * j + 1]), sub);
            }
            acc = fmaf(sub, s, acc);
        }
    }

    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) {
        acc *= w_scale2[n];
        if (bias) acc += __bfloat162float(bias[n]);
        if (residual) {
            acc = __bfloat162float(residual[n]) + __bfloat162float(__float2bfloat16(acc));
        }
        out[n] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 5. FP8 E4M3 Activation Quantizer + Fused M = 1 FP8 GEMV
// ============================================================================
__global__ void reset_u32_and_set_one_kernel(uint32_t* max_bits, float* one_out) {
    if (threadIdx.x == 0) {
        *max_bits = 0u;
        if (one_out) *one_out = 1.0f;
    }
}

template <typename T>
__global__ void __launch_bounds__(256) fp8_absmax_reduce_kernel(
    const T* __restrict__ x,
    int act_mode,
    const T* __restrict__ rms_w,
    float rms_eps,
    T* __restrict__ act_cache_out, // [M, K] activated values so pass 2 just divides!
    uint32_t* __restrict__ d_max_bits,
    int64_t m,
    int64_t k
) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int64_t in_stride = (act_mode == 2) ? (2 * k) : k;
    const T* x_row = x + row * in_stride;
    T* dst_row = act_cache_out + row * k;

    float rstd = 1.0f;
    if (act_mode == 3) {
        float sq = 0.0f;
        for (int64_t c = tid; c < k; c += 256) {
            float v = to_f32_q4(x_row[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(k) + rms_eps);
        __syncthreads();
        rstd = s_red[0];
    }

    float lmax = 0.0f;
    for (int64_t c = tid; c < k; c += 256) {
        float v;
        if (act_mode == 3) {
            float xn = to_f32_q4(from_f32_q4<T>(to_f32_q4(x_row[c]) * rstd));
            float wv = rms_w ? to_f32_q4(rms_w[c]) : 1.0f;
            v = to_f32_q4(from_f32_q4<T>(xn * wv));
        } else if (act_mode == 2) {
            float g = to_f32_q4(x_row[c]);
            float u = to_f32_q4(x_row[k + c]);
            float sg = to_f32_q4(from_f32_q4<T>(silu_q4(g)));
            v = to_f32_q4(from_f32_q4<T>(sg * u));
        } else if (act_mode == 1) {
            v = to_f32_q4(from_f32_q4<T>(gelu_tanh_q4(to_f32_q4(x_row[c]))));
        } else {
            v = to_f32_q4(x_row[c]);
        }
        if (act_cache_out) dst_row[c] = from_f32_q4<T>(v);
        lmax = fmaxf(lmax, fabsf(v));
    }
    lmax = warp_reduce_max_q4(lmax);
    if (lane == 0) s_red[warp] = lmax;
    __syncthreads();
    float rmax = (tid < 8) ? s_red[lane] : 0.0f;
    if (warp == 0) rmax = warp_reduce_max_q4(rmax);
    if (tid == 0 && rmax > 0.0f) {
        atomicMax(d_max_bits, __float_as_uint(rmax));
    }
}

__global__ void finalize_fp8_scale_kernel(const uint32_t* d_max_bits, float* d_scale_out) {
    if (threadIdx.x == 0) {
        float amax = __uint_as_float(*d_max_bits);
        float sc = amax * (1.0f / 448.0f);
        if (!(sc > 0.0f)) sc = 1e-12f;
        *d_scale_out = sc;
    }
}

template <typename T>
__global__ void __launch_bounds__(256) fp8_quant_with_scale_kernel(
    const T* __restrict__ x_act,
    const float* __restrict__ d_scale,
    uint8_t* __restrict__ q_fp8_out,
    int64_t total
) {
    const float sc = *d_scale;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        float v = fminf(fmaxf(to_f32_q4(x_act[idx]) * inv_sc, -448.0f), 448.0f);
        __nv_fp8_e4m3 f(v);
        q_fp8_out[idx] = *reinterpret_cast<uint8_t*>(&f);
    }
}

template <typename T>
__global__ void __launch_bounds__(256) fp8_quant_static_scale_kernel(
    const T* __restrict__ x,
    int act_mode,
    const T* __restrict__ rms_w,
    float rms_eps,
    const float* __restrict__ d_static_scale,
    uint8_t* __restrict__ q_fp8_out,
    int64_t m,
    int64_t k
) {
    __shared__ float s_red[8];
    const int64_t row = blockIdx.x;
    if (row >= m) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const float sc = *d_static_scale;
    const float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    const int64_t in_stride = (act_mode == 2) ? (2 * k) : k;
    const T* x_row = x + row * in_stride;
    uint8_t* dst_row = q_fp8_out + row * k;

    float rstd = 1.0f;
    if (act_mode == 3) {
        float sq = 0.0f;
        for (int64_t c = tid; c < k; c += 256) {
            float v = to_f32_q4(x_row[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(k) + rms_eps);
        __syncthreads();
        rstd = s_red[0];
    }

    for (int64_t c = tid; c < k; c += 256) {
        float v;
        if (act_mode == 3) {
            float xn = to_f32_q4(from_f32_q4<T>(to_f32_q4(x_row[c]) * rstd));
            float wv = rms_w ? to_f32_q4(rms_w[c]) : 1.0f;
            v = to_f32_q4(from_f32_q4<T>(xn * wv));
        } else if (act_mode == 2) {
            float g = to_f32_q4(x_row[c]);
            float u = to_f32_q4(x_row[k + c]);
            float sg = to_f32_q4(from_f32_q4<T>(silu_q4(g)));
            v = to_f32_q4(from_f32_q4<T>(sg * u));
        } else if (act_mode == 1) {
            v = to_f32_q4(from_f32_q4<T>(gelu_tanh_q4(to_f32_q4(x_row[c]))));
        } else {
            v = to_f32_q4(x_row[c]);
        }
        v = fminf(fmaxf(v * inv_sc, -448.0f), 448.0f);
        __nv_fp8_e4m3 f(v);
        dst_row[c] = *reinterpret_cast<uint8_t*>(&f);
    }
}

template <int ACT_MODE>
__global__ void __launch_bounds__(256) fp8_gemv_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const uint8_t* __restrict__ w_fp8,  // [N, K] E4M3
    const float* __restrict__ w_scales, // [1] or [N]
    int w_scale_is_scalar,
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    extern __shared__ __nv_bfloat16 s_x_fp8[];
    __shared__ float s_red[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += 256) {
            float v = __bfloat162float(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        __syncthreads();
        const float rstd = s_red[0];
        for (int c = tid; c < K; c += 256) {
            float v = __bfloat162float(x[c]) * rstd;
            float wv = rms_w ? __bfloat162float(rms_w[c]) : 1.0f;
            s_x_fp8[c] = __float2bfloat16(__bfloat162float(__float2bfloat16(v)) * wv);
        }
    } else if constexpr (ACT_MODE == 1) {
        for (int c = tid; c < K; c += 256) {
            float g = __bfloat162float(x[c]);
            float u = __bfloat162float(x[K + c]);
            float sg = __bfloat162float(__float2bfloat16(silu_q4(g)));
            s_x_fp8[c] = __float2bfloat16(sg * u);
        }
    } else if constexpr (ACT_MODE == 3) {
        for (int c = tid; c < K; c += 256) {
            s_x_fp8[c] = __float2bfloat16(gelu_tanh_q4(__bfloat162float(x[c])));
        }
    } else {
        for (int c = tid; c < K; c += 256) {
            s_x_fp8[c] = x[c];
        }
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const uint8_t* w_row = w_fp8 + static_cast<int64_t>(n) * K;
    float acc = 0.0f;
    if ((K & 15) == 0 && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0)) {
        const int n_vec = K >> 4;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        for (int vi = lane; vi < n_vec; vi += 32) {
            uint4 w16 = w_vec[vi];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w16);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(s_x_fp8 + (vi << 4));
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                acc = fmaf(ue4m3_byte_to_f32(wb[2 * j]), xf.x, acc);
                acc = fmaf(ue4m3_byte_to_f32(wb[2 * j + 1]), xf.y, acc);
            }
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            acc = fmaf(ue4m3_byte_to_f32(w_row[c]), __bfloat162float(s_x_fp8[c]), acc);
        }
    }

    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) {
        float ws = w_scale_is_scalar ? w_scales[0] : w_scales[n];
        acc *= ws;
        if (bias) acc += __bfloat162float(bias[n]);
        if (residual) {
            acc = __bfloat162float(residual[n]) + __bfloat162float(__float2bfloat16(acc));
        }
        out[n] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 6. W4A8 ConvRot (AsymW4A8Int8Layout): M=1 GEMV + M<=64 INT8-MMA GEMM + L2 Unpack
// ============================================================================
__global__ void __launch_bounds__(256) w4a8_gemv_i8act_bf16_kernel(
    const int8_t* __restrict__ q_act_i8,    // [K] ConvRot INT8 activation
    const float* __restrict__ d_row_scale,  // [1] activation scale
    const uint8_t* __restrict__ w_q4,       // [N, K/2] even col = low nibble
    const uint8_t* __restrict__ s_rel_e4m3, // [N, K/16] E4M3 group scales
    const float* __restrict__ s_channel,    // [N] per-row FP32 scales
    const float* __restrict__ codebook16,   // [16] Lloyd-Max FP32 LUT
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K,
    int group_size
) {
    extern __shared__ int8_t s_qi8[];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < 16) {
        s_lut[tid] = codebook16[tid];
    }
    const int k16 = K >> 4;
    const uint4* src_v = reinterpret_cast<const uint4*>(q_act_i8);
    uint4* dst_v = reinterpret_cast<uint4*>(s_qi8);
    for (int i = tid; i < k16; i += 256) {
        dst_v[i] = src_v[i];
    }
    for (int i = (k16 << 4) + tid; i < K; i += 256) {
        s_qi8[i] = q_act_i8[i];
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const int k_half = K >> 1;
    const int n_groups = K / group_size;
    const uint8_t* w_row = w_q4 + static_cast<int64_t>(n) * k_half;
    const uint8_t* sr_row = s_rel_e4m3 + static_cast<int64_t>(n) * n_groups;

    int32_t acc_i32 = 0;
    if (group_size == 16 && (K & 15) == 0) {
        for (int g = lane; g < n_groups; g += 32) {
            float sr = ue4m3_byte_to_f32(sr_row[g]);
            uint64_t raw8 = *reinterpret_cast<const uint64_t*>(w_row + (g << 3));
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&raw8);
            const int32_t* act4 = reinterpret_cast<const int32_t*>(s_qi8 + (g << 4));

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint8_t b0 = wb[2 * p];
                uint8_t b1 = wb[2 * p + 1];
                int8_t w0 = float_to_i8_rn_sat(s_lut[b0 & 0xF] * sr);
                int8_t w1 = float_to_i8_rn_sat(s_lut[b0 >> 4] * sr);
                int8_t w2 = float_to_i8_rn_sat(s_lut[b1 & 0xF] * sr);
                int8_t w3 = float_to_i8_rn_sat(s_lut[b1 >> 4] * sr);
                int32_t w_pack = static_cast<uint8_t>(w0)
                    | (static_cast<int32_t>(static_cast<uint8_t>(w1)) << 8)
                    | (static_cast<int32_t>(static_cast<uint8_t>(w2)) << 16)
                    | (static_cast<int32_t>(static_cast<uint8_t>(w3)) << 24);
                acc_i32 = __dp4a(w_pack, act4[p], acc_i32);
            }
        }
    } else {
        for (int c2 = lane; c2 < k_half; c2 += 32) {
            int c = c2 << 1;
            float sr0 = ue4m3_byte_to_f32(sr_row[c / group_size]);
            float sr1 = ue4m3_byte_to_f32(sr_row[(c + 1) / group_size]);
            uint8_t b = w_row[c2];
            int32_t w0 = float_to_i8_rn_sat(s_lut[b & 0xF] * sr0);
            int32_t w1 = float_to_i8_rn_sat(s_lut[b >> 4] * sr1);
            acc_i32 += w0 * static_cast<int32_t>(s_qi8[c]) + w1 * static_cast<int32_t>(s_qi8[c + 1]);
        }
    }

    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1) {
        acc_i32 += __shfl_xor_sync(0xffffffff, acc_i32, mask);
    }

    if (lane == 0) {
        float val = static_cast<float>(acc_i32) * (*d_row_scale) * s_channel[n];
        if (bias) val += __bfloat162float(bias[n]);
        if (residual) {
            val = __bfloat162float(residual[n]) + __bfloat162float(__float2bfloat16(val));
        }
        out[n] = __float2bfloat16(val);
    }
}

// Unpacks `[row_count, K]` of 4-bit W4A8 weights into dense INT8 `[row_count, K]` inside L2 scratch!
__global__ void __launch_bounds__(256) w4a8_unpack_i8_tile_kernel(
    const uint8_t* __restrict__ w_q4,       // [N, K/2]
    const uint8_t* __restrict__ s_rel_e4m3, // [N, K/group_size]
    const float* __restrict__ codebook16,   // [16]
    int8_t* __restrict__ out_i8_tile,       // [row_count, K]
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    int group_size
) {
    __shared__ float s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = codebook16[threadIdx.x];
    __syncthreads();

    const int64_t k_chunks16 = k >> 4;
    const int64_t total = row_count * k_chunks16;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t r_local = idx / k_chunks16;
    const int64_t c16 = idx % k_chunks16;
    const int64_t r_global = row_offset + r_local;
    const int64_t n_groups = k / group_size;

    const uint64_t raw8 = *reinterpret_cast<const uint64_t*>(w_q4 + r_global * (k >> 1) + (c16 << 3));
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&raw8);
    int32_t out4[4];

    if (group_size == 16) {
        float sr = ue4m3_byte_to_f32(s_rel_e4m3[r_global * n_groups + c16]);
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t b0 = wb[2 * p];
            uint8_t b1 = wb[2 * p + 1];
            uint8_t w0 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 & 0xF] * sr));
            uint8_t w1 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 >> 4] * sr));
            uint8_t w2 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 & 0xF] * sr));
            uint8_t w3 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 >> 4] * sr));
            out4[p] = static_cast<int32_t>(w0 | (uint32_t(w1) << 8) | (uint32_t(w2) << 16) | (uint32_t(w3) << 24));
        }
    } else {
        const int64_t col_base = c16 << 4;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint8_t b0 = wb[2 * p];
            uint8_t b1 = wb[2 * p + 1];
            int64_t c = col_base + 4 * p;
            uint8_t w0 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 & 0xF] * ue4m3_byte_to_f32(s_rel_e4m3[r_global * n_groups + c / group_size])));
            uint8_t w1 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 >> 4] * ue4m3_byte_to_f32(s_rel_e4m3[r_global * n_groups + (c + 1) / group_size])));
            uint8_t w2 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 & 0xF] * ue4m3_byte_to_f32(s_rel_e4m3[r_global * n_groups + (c + 2) / group_size])));
            uint8_t w3 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 >> 4] * ue4m3_byte_to_f32(s_rel_e4m3[r_global * n_groups + (c + 3) / group_size])));
            out4[p] = static_cast<int32_t>(w0 | (uint32_t(w1) << 8) | (uint32_t(w2) << 16) | (uint32_t(w3) << 24));
        }
    }
    *reinterpret_cast<int4*>(out_i8_tile + r_local * k + (c16 << 4)) =
        *reinterpret_cast<const int4*>(out4);
}

// Decode 16 adjacent columns from the two independently packed planes in each Comfy row.
template <int Bits>
__device__ __forceinline__ int4 grouped_int8_fragment(const uint8_t* row, int64_t k,
                                                      int64_t block, const float* lut, float scale) {
    constexpr int low = Bits == 3 ? 2 : 4;
    constexpr int high = Bits - low;
    using Low = std::conditional_t<low == 4, uint64_t, uint32_t>;
    using High = std::conditional_t<high == 2, uint32_t, uint16_t>;
    const Low a = reinterpret_cast<const Low*>(row)[block];
    const High b = reinterpret_cast<const High*>(row + k * low / 8)[block];
    int4 result;
    auto* bytes = reinterpret_cast<int8_t*>(&result);
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        int code = ((a >> (low * j)) & ((1 << low) - 1)) |
                   (((b >> (high * j)) & ((1 << high) - 1)) << low);
        float level = Bits == 3 ? lut[code] : float(code - (1 << (Bits - 1)));
        bytes[j] = float_to_i8_rn_sat(fmaxf(-127.f, level * scale));
    }
    return result;
}

#ifdef COMFY_HAVE_CUTLASS
template <int Bits>
__global__ void grouped_int8_unpack(const uint8_t* weight, const uint8_t* scales, const float* lut,
                                    int4* tile, int columns, int k, int group_size) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= columns * (k / 16)) return;
    int row = i / (k / 16);
    tile[i] = grouped_int8_fragment<Bits>(weight + row * (k * Bits / 8), k, i % (k / 16),
        lut, ue4m3_byte_to_f32(scales[i * 16 / group_size]));
}

// Match the direct MMA: both the projection and its gated product round to BF16.
__global__ void grouped_segmented_gate(const __nv_bfloat16* product, const float* gate,
    const int32_t* segments, __nv_bfloat16* out, int m, int n, int first, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m * count) return;
    int row = i / count;
    int col = first + i % count;
    float g = gate[int64_t(segments[row]) * n + col];
    auto scaled = __float2bfloat16_rn(__bfloat162float(product[i]) * g);
    int dst = row * n + col;
    out[dst] = __float2bfloat16_rn(__bfloat162float(out[dst]) + __bfloat162float(scaled));
}
#endif

// Decode only the current MMA tile. A full INT8 projection can exceed the managed scratch.
template <typename OutT, int Bits = 4>
__global__ void __launch_bounds__(128) w4a8_mma_gemm_kernel(
    const int8_t* __restrict__ A_i8,        // [M, K]
    const float* __restrict__ row_scales,   // [M]
    const uint8_t* __restrict__ B_q4,       // [N, K/2]
    const uint8_t* __restrict__ s_rel_e4m3, // [N, K/16]
    const float* __restrict__ s_channel,    // [N]
    const float* __restrict__ codebook16,   // [16]
    const float* __restrict__ bias_f32,     // optional [N]
    const OutT* __restrict__ residual,      // optional [M, N]
    const float* __restrict__ gate_or_scale,
    const int32_t* __restrict__ seg_ids,
    OutT* __restrict__ C,                   // [M, N]
    int64_t M,
    int64_t N,
    int64_t K,
    int epilogue_mode,
    int group_size = 16
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t smem_A[64][80];
    __shared__ __align__(16) int8_t smem_B[64][80];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if constexpr (Bits <= 4) {
        if (tid < (1 << Bits)) s_lut[tid] = codebook16[tid];
    }

    const int warp_m = (warp_id >> 1) * 32;
    const int warp_n = (warp_id & 1) * 32;
    const int64_t m_cta = static_cast<int64_t>(blockIdx.y) * 64;
    const int64_t n_cta = static_cast<int64_t>(blockIdx.x) * 64;
    const int64_t k_half = K >> 1;
    const int64_t k_blks = K >> 4;
    const int num_steps = static_cast<int>((K + 63) >> 6); // BK = 64

    int32_t acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0;

    __syncthreads();

    const int t0 = lane & 3;
    const int t1 = lane >> 2;

    for (int step = 0; step < num_steps; ++step) {
        const int64_t k_off = static_cast<int64_t>(step) * 64;
        // Load A_i8 [64, 64]: 256 x 16B = 2 uint4 loads per thread
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 2;
            int c16 = (idx & 3) * 16;
            uint4 av = make_uint4(0, 0, 0, 0);
            if (m_cta + r < M && k_off + c16 < K) {
                av = *reinterpret_cast<const uint4*>(A_i8 + (m_cta + r) * K + k_off + c16);
            }
            *reinterpret_cast<uint4*>(&smem_A[r][c16]) = av;
        }
        // Unpack B_q4 [64, 32 bytes = 64 weights] -> smem_B [64, 64]: 256 x 16-weight groups = 2 groups per thread!
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int idx = tid + iter * 128;
            int r = idx >> 2;
            int g_sub = idx & 3; // 0..3 (each is 16 weights = 8 packed bytes)
            int32_t out4[4] = {0, 0, 0, 0};
            int64_t gn = n_cta + r;
            int64_t gk_blk = (k_off >> 4) + g_sub;
            if constexpr (Bits != 4) {
                int4 fragment = make_int4(0, 0, 0, 0);
                if (gn < N && gk_blk < k_blks) {
                    int64_t group = (gn * K + gk_blk * 16) / group_size;
                    fragment = grouped_int8_fragment<Bits>(B_q4 + gn * (K * Bits / 8), K,
                        gk_blk, s_lut, ue4m3_byte_to_f32(s_rel_e4m3[group]));
                }
                *reinterpret_cast<int4*>(&smem_B[r][g_sub * 16]) = fragment;
                continue;
            }
            if (gn < N && gk_blk < k_blks) {
                float sr = ue4m3_byte_to_f32(s_rel_e4m3[gn * k_blks + gk_blk]);
                uint64_t raw8 = *reinterpret_cast<const uint64_t*>(B_q4 + gn * k_half + (gk_blk << 3));
                const uint8_t* wb = reinterpret_cast<const uint8_t*>(&raw8);
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint8_t b0 = wb[2 * p];
                    uint8_t b1 = wb[2 * p + 1];
                    uint8_t w0 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 & 0xF] * sr));
                    uint8_t w1 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b0 >> 4] * sr));
                    uint8_t w2 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 & 0xF] * sr));
                    uint8_t w3 = static_cast<uint8_t>(float_to_i8_rn_sat(s_lut[b1 >> 4] * sr));
                    out4[p] = static_cast<int32_t>(w0 | (uint32_t(w1) << 8) | (uint32_t(w2) << 16) | (uint32_t(w3) << 24));
                }
            }
            *reinterpret_cast<int4*>(&smem_B[r][g_sub * 16]) = *reinterpret_cast<const int4*>(out4);
        }
        __syncthreads();

        const int sub_end = (k_off + 32 < K) ? 2 : 1;
        for (int sub = 0; sub < sub_end; ++sub) {
            const int kb_off = sub * 32;
            uint32_t a_frag[2][4];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int ar = warp_m + mi * 16;
                const uint32_t* r0 = reinterpret_cast<const uint32_t*>(&smem_A[ar + t1][kb_off]);
                const uint32_t* r1 = reinterpret_cast<const uint32_t*>(&smem_A[ar + 8 + t1][kb_off]);
                a_frag[mi][0] = r0[t0];
                a_frag[mi][1] = r1[t0];
                a_frag[mi][2] = r0[4 + t0];
                a_frag[mi][3] = r1[4 + t0];
            }
            uint32_t b_frag[4][2];
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int br = warp_n + ni * 8;
                const uint32_t* rb = reinterpret_cast<const uint32_t*>(&smem_B[br + t1][kb_off]);
                b_frag[ni][0] = rb[t0];
                b_frag[ni][1] = rb[4 + t0];
            }
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(acc[mi][ni][0]), "+r"(acc[mi][ni][1]), "+r"(acc[mi][ni][2]), "+r"(acc[mi][ni][3])
                        : "r"(a_frag[mi][0]), "r"(a_frag[mi][1]), "r"(a_frag[mi][2]), "r"(a_frag[mi][3]),
                          "r"(b_frag[ni][0]), "r"(b_frag[ni][1])
                    );
                }
            }
        }
        __syncthreads();
    }

    const int r0 = lane >> 2;
    const int r1 = r0 + 8;
    const int c0 = (lane & 3) * 2;

    auto write_elem = [&](int64_t gm, int64_t gn, int32_t d_i32, float rs) {
        float val = static_cast<float>(d_i32) * (rs * s_channel[gn]);
        if (bias_f32) val += bias_f32[gn];
        const int64_t idx = gm * N + gn;
        if (epilogue_mode == 0) {
            C[idx] = from_f32_q4<OutT>(val);
        } else if (epilogue_mode == 1) {
            int32_t seg = seg_ids ? seg_ids[gm] : 0;
            float g = gate_or_scale[static_cast<int64_t>(seg) * N + gn];
            float qv = to_f32_q4(from_f32_q4<OutT>(val));
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + to_f32_q4(from_f32_q4<OutT>(qv * g)));
        } else if (epilogue_mode == 2) {
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + val * gate_or_scale[gn]);
        } else if (epilogue_mode == 3) {
            float res = to_f32_q4(residual[idx]);
            C[idx] = from_f32_q4<OutT>(res + to_f32_q4(from_f32_q4<OutT>(val)));
        } else if (epilogue_mode == 4) {
            const __nv_bfloat16* g_bf = reinterpret_cast<const __nv_bfloat16*>(gate_or_scale);
            float g = __bfloat162float(g_bf[gn]);
            float res = to_f32_q4(residual[idx]);
            float qv = to_f32_q4(from_f32_q4<OutT>(val));
            C[idx] = from_f32_q4<OutT>(res + qv * g);
        } else if (epilogue_mode == 5) {
            C[idx] = from_f32_q4<OutT>(to_f32_q4(residual[idx]) + val);
        }
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int64_t gm0 = m_cta + warp_m + mi * 16 + r0;
        int64_t gm1 = m_cta + warp_m + mi * 16 + r1;
        float rs0 = (gm0 < M) ? row_scales[gm0] : 0.0f;
        float rs1 = (gm1 < M) ? row_scales[gm1] : 0.0f;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int64_t gn0 = n_cta + warp_n + ni * 8 + c0;
            int64_t gn1 = gn0 + 1;
            if (gm0 < M) {
                if (gn0 < N) write_elem(gm0, gn0, acc[mi][ni][0], rs0);
                if (gn1 < N) write_elem(gm0, gn1, acc[mi][ni][1], rs0);
            }
            if (gm1 < M) {
                if (gn0 < N) write_elem(gm1, gn0, acc[mi][ni][2], rs1);
                if (gn1 < N) write_elem(gm1, gn1, acc[mi][ni][3], rs1);
            }
        }
    }
#endif
}

// ============================================================================
// 7. SVDQuant Rank-R Residual M = 1 Kernels (CUgraph-Capturable)
// ============================================================================
__global__ void __launch_bounds__(256) svd_down_m1_bf16_kernel(
    const __nv_bfloat16* __restrict__ x_act, // [K]
    const __nv_bfloat16* __restrict__ down,  // [R, K]
    float* __restrict__ mid_f32,             // [R]
    int R,
    int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = static_cast<int>(blockIdx.x) * 8 + warp;
    if (r >= R) return;
    const __nv_bfloat16* d_row = down + static_cast<int64_t>(r) * K;
    float acc = 0.0f;
    for (int c = lane; c < K; c += 32) {
        acc = fmaf(__bfloat162float(x_act[c]), __bfloat162float(d_row[c]), acc);
    }
    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) mid_f32[r] = acc;
}

__global__ void __launch_bounds__(256) svd_up_add_m1_bf16_kernel(
    const float* __restrict__ mid_f32,    // [R]
    const __nv_bfloat16* __restrict__ up, // [N, R]
    __nv_bfloat16* __restrict__ y_inout,  // [N]
    int N,
    int R
) {
    __shared__ float s_mid[128];
    const int tid = threadIdx.x;
    for (int r = tid; r < R && r < 128; r += 256) {
        s_mid[r] = mid_f32[r];
    }
    __syncthreads();
    const int n = static_cast<int>(blockIdx.x) * 256 + tid;
    if (n >= N) return;
    const __nv_bfloat16* u_row = up + static_cast<int64_t>(n) * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) {
        acc = fmaf(s_mid[r], __bfloat162float(u_row[r]), acc);
    }
    y_inout[n] = __float2bfloat16(__bfloat162float(y_inout[n]) + acc);
}

// ============================================================================
// 8. Micro-Scaled FP8 QK^T + Dual-Level PV-Skip Flash/Sage Attention (BF16)
// ============================================================================
__device__ __forceinline__ void q4_cp_async16_zfill(void* smem_ptr, const void* gmem_ptr, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ne.b32 p, %2, 0;\n"
        "  @p cp.async.cg.shared.global [%0], [%1], 16;\n"
        "  @!p st.shared.v4.u32 [%0], {0, 0, 0, 0};\n"
        "}\n"
        :
        : "r"(smem_u32), "l"(gmem_ptr), "r"(static_cast<int>(valid))
        : "memory"
    );
#endif
}

__device__ __forceinline__ void q4_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void q4_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void q4_ldmatrix_x2_b16(uint32_t (&b)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(smem_u32)
    );
#endif
}

__device__ __forceinline__ void q4_ldmatrix_x2_trans_b16(uint32_t (&b)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t smem_u32 = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b[0]), "=r"(b[1])
        : "r"(smem_u32)
    );
#endif
}

// Pre-quantizes K [B, Skv, Hkv, HEAD_DIM] BF16 ONCE into head-major [B, Hkv, Skv, HEAD_DIM] FP8 E4M3 + [B, Hkv, Skv] f32 scale!
template <int HEAD_DIM>
__global__ void __launch_bounds__(256) prequant_k_headmajor_fp8_kernel(
    const __nv_bfloat16* __restrict__ K,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    uint8_t* __restrict__ K_fp8_out,
    float* __restrict__ K_scale_out,
    int b,
    int skv,
    int hkv
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int ELEMS_PER_LANE = HEAD_DIM / 32; // 4 for D=128, 2 for D=64
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    const int64_t total_rows = static_cast<int64_t>(b) * skv * hkv;
    if (row_idx >= total_rows) return;

    const int h_idx = static_cast<int>(row_idx % hkv);
    const int64_t bs_idx = row_idx / hkv;
    const int s_idx = static_cast<int>(bs_idx % skv);
    const int b_idx = static_cast<int>(bs_idx / skv);

    const __nv_bfloat16* src = K
        + static_cast<int64_t>(b_idx) * k_stride_b
        + static_cast<int64_t>(s_idx) * k_stride_s
        + static_cast<int64_t>(h_idx) * k_stride_h;

    float vals[ELEMS_PER_LANE];
    float kmax = 0.0f;
    const int col0 = lane * ELEMS_PER_LANE;
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        float v = __bfloat162float(src[col0 + e]);
        vals[e] = v;
        kmax = fmaxf(kmax, fabsf(v));
    }
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
        kmax = fmaxf(kmax, __shfl_xor_sync(0xffffffff, kmax, mask));
    }
    const float k_sc = fmaxf(kmax * (1.0f / 448.0f), 1e-8f);
    const float inv_k = 1.0f / k_sc;

    const int64_t dst_row = (static_cast<int64_t>(b_idx) * hkv + h_idx) * skv + s_idx;
    if (lane == 0) {
        K_scale_out[dst_row] = k_sc;
    }
    uint8_t fp8_bytes[ELEMS_PER_LANE];
    #pragma unroll
    for (int e = 0; e < ELEMS_PER_LANE; ++e) {
        __nv_fp8_e4m3 fk(fminf(fmaxf(vals[e] * inv_k, -448.0f), 448.0f));
        fp8_bytes[e] = *reinterpret_cast<uint8_t*>(&fk);
    }
    if constexpr (ELEMS_PER_LANE == 4) {
        *reinterpret_cast<uint32_t*>(K_fp8_out + dst_row * HEAD_DIM + col0) =
            *reinterpret_cast<const uint32_t*>(fp8_bytes);
    } else {
        *reinterpret_cast<uint16_t*>(K_fp8_out + dst_row * HEAD_DIM + col0) =
            *reinterpret_cast<const uint16_t*>(fp8_bytes);
    }
#endif
}

// 2-pass 100% coalesced V [B, Skv, Hkv, HEAD_DIM] BF16 -> VT_fp8 [B, Hkv, HEAD_DIM, Skv_pad64] E4M3 + per-channel [B, Hkv, HEAD_DIM] scale!
template <int HEAD_DIM>
__global__ void __launch_bounds__(256) vmax_reduce_2d_kernel(
    const __nv_bfloat16* __restrict__ V,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    uint32_t* __restrict__ V_amax_u32, // [B * Hkv * HEAD_DIM] zeroed
    int skv,
    int hkv
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ float s_vmax[8][33];
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;    // 0..31 (32 contiguous D channels)
    const int d_col = static_cast<int>(blockIdx.y) * 32 + lane;
    const int bh_idx = static_cast<int>(blockIdx.z);
    const int b_idx = bh_idx / hkv;
    const int h_idx = bh_idx % hkv;
    const int s_cta = static_cast<int>(blockIdx.x) * 128;

    const __nv_bfloat16* v_head = V
        + static_cast<int64_t>(b_idx) * v_stride_b
        + static_cast<int64_t>(h_idx) * v_stride_h;

    float vmax = 0.0f;
    if (d_col < HEAD_DIM) {
        #pragma unroll
        for (int it = 0; it < 16; ++it) {
            const int gs = s_cta + it * 8 + warp_id;
            if (gs < skv) {
                float val = fabsf(__bfloat162float(v_head[static_cast<int64_t>(gs) * v_stride_s + d_col]));
                vmax = fmaxf(vmax, val);
            }
        }
    }
    s_vmax[warp_id][lane] = vmax;
    __syncthreads();
    if (warp_id == 0 && d_col < HEAD_DIM) {
        float cmax = s_vmax[0][lane];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            cmax = fmaxf(cmax, s_vmax[w][lane]);
        }
        if (cmax > 0.0f) {
            atomicMax(&V_amax_u32[bh_idx * HEAD_DIM + d_col], __float_as_uint(cmax));
        }
    }
#endif
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(256) transpose_quant_vt_fp8_kernel(
    const __nv_bfloat16* __restrict__ V,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    const uint32_t* __restrict__ V_amax_u32,
    uint8_t* __restrict__ VT_fp8_out, // [B, Hkv, HEAD_DIM, skv_pad64]
    float* __restrict__ V_scale_out,  // [B, Hkv, HEAD_DIM]
    int skv,
    int skv_pad64,
    int hkv
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    __shared__ uint8_t tile_fp8[32][33];
    const int warp_id = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;    // 0..31
    const int s_base = static_cast<int>(blockIdx.x) * 32;
    const int d_base = static_cast<int>(blockIdx.y) * 32;
    const int bh_idx = static_cast<int>(blockIdx.z);
    const int b_idx = bh_idx / hkv;
    const int h_idx = bh_idx % hkv;

    const int d_col = d_base + lane;
    float v_sc = 1e-8f;
    if (d_col < HEAD_DIM) {
        float amax = __uint_as_float(V_amax_u32[bh_idx * HEAD_DIM + d_col]);
        v_sc = fmaxf(amax * (1.0f / 448.0f), 1e-8f);
        if (blockIdx.x == 0 && warp_id == 0) {
            V_scale_out[bh_idx * HEAD_DIM + d_col] = v_sc;
        }
    }
    const float inv_v = 1.0f / v_sc;
    const __nv_bfloat16* v_head = V
        + static_cast<int64_t>(b_idx) * v_stride_b
        + static_cast<int64_t>(h_idx) * v_stride_h;

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = step * 8 + warp_id; // 0..31 (S offset)
        const int gs = s_base + r;
        float val = (gs < skv && d_col < HEAD_DIM)
            ? __bfloat162float(v_head[static_cast<int64_t>(gs) * v_stride_s + d_col])
            : 0.0f;
        __nv_fp8_e4m3 fv(fminf(fmaxf(val * inv_v, -448.0f), 448.0f));
        tile_fp8[lane][r] = *reinterpret_cast<uint8_t*>(&fv);
    }
    __syncthreads();

    uint8_t* vt_head = VT_fp8_out + static_cast<int64_t>(bh_idx) * HEAD_DIM * skv_pad64;
    const int s_out = s_base + lane;
    if (s_out < skv_pad64) {
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int d_sub = step * 8 + warp_id;
            if (d_base + d_sub < HEAD_DIM) {
                vt_head[static_cast<int64_t>(d_base + d_sub) * skv_pad64 + s_out] = tile_fp8[d_sub][lane];
            }
        }
    }
#endif
}

__device__ __forceinline__ uint16_t quant_p2_to_fp8x2_and_acc(float p0, float p1, float& p_sum) {
    __nv_fp8_e4m3 f0(fminf(fmaxf(p0 * 448.0f, 0.0f), 448.0f));
    __nv_fp8_e4m3 f1(fminf(fmaxf(p1 * 448.0f, 0.0f), 448.0f));
    p_sum += static_cast<float>(f0) + static_cast<float>(f1);
    uint8_t b0 = *reinterpret_cast<uint8_t*>(&f0);
    uint8_t b1 = *reinterpret_cast<uint8_t*>(&f1);
    return static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
}

__device__ __forceinline__ uint32_t pack_p16_to_fp8x4_lane(uint16_t u16_ni0, uint16_t u16_ni1, int lane) {
    const uint32_t pair = static_cast<uint32_t>(u16_ni0) | (static_cast<uint32_t>(u16_ni1) << 16);
    const int t0 = lane & 3;
    const int base_lane = lane & ~3;
    const int s0 = base_lane + ((t0 & 1) << 1);
    const uint32_t lo_w = __shfl_sync(0xffffffff, pair, s0);
    const uint32_t hi_w = __shfl_sync(0xffffffff, pair, s0 + 1);
    const uint32_t perm_sel = (t0 & 2) ? 0x7632u : 0x5410u;
    return __byte_perm(lo_w, hi_w, perm_sel);
}

template <int HEAD_DIM>
__global__ void __launch_bounds__(128, 3) fp8_pvskip_attn_bf16_kernel(
    const __nv_bfloat16* __restrict__ Q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const uint8_t* __restrict__ K_fp8,
    const float* __restrict__ K_scale,
    const uint8_t* __restrict__ VT_fp8,
    const float* __restrict__ V_scale,
    __nv_bfloat16* __restrict__ Out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    int sq,
    int skv,
    int skv_pad64,
    int hq,
    int hkv,
    int is_causal,
    float log2_pv_skip_eps,
    int enable_pv_skip,
    unsigned long long* skipped_tiles_cnt,
    unsigned long long* total_tiles_cnt
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    constexpr int D_BLOCKS_FP8 = HEAD_DIM / 32;
    constexpr int D_TILES_N8 = HEAD_DIM / 8;
    constexpr int K_FP8_LD = HEAD_DIM + 16;   // 144 or 80 bytes (16B aligned, 0 bank conflicts!)
    constexpr int VT_FP8_LD = 64 + 16;        // 80 bytes        (16B aligned, 0 bank conflicts!)
    constexpr int K_VECS16 = HEAD_DIM / 16;   // 8 for D=128, 4 for D=64

    __shared__ __align__(16) uint8_t k_smem[2][64 * K_FP8_LD];
    __shared__ float k_scale_smem[2][64];
    __shared__ __align__(16) uint8_t vt_smem[HEAD_DIM * VT_FP8_LD];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5; // 0..3 (4 warps = 64 Q-rows per CTA, 3 CTAs = 12 warps/SM!)
    const int lane = tid & 31;
    const int t0 = lane & 3;
    const int t1 = lane >> 2;

    const int b_idx = blockIdx.z;
    const int hq_idx = blockIdx.y;
    const int hkv_idx = hq_idx / (hq / hkv);
    const int q_cta_base = static_cast<int>(blockIdx.x) * 64;
    if (q_cta_base >= sq) return;
    const int q_warp_base = q_cta_base + warp_id * 16;

    const __nv_bfloat16* q_b_ptr = Q + static_cast<int64_t>(b_idx) * q_stride_b + static_cast<int64_t>(hq_idx) * q_stride_h;
    const int64_t bh_kv = static_cast<int64_t>(b_idx) * hkv + hkv_idx;
    const uint8_t* k_head_fp8 = K_fp8 + bh_kv * static_cast<int64_t>(skv) * HEAD_DIM;
    const float* k_head_scale = K_scale + bh_kv * static_cast<int64_t>(skv);
    const uint8_t* vt_head_fp8 = VT_fp8 + bh_kv * static_cast<int64_t>(HEAD_DIM) * skv_pad64;
    const float* v_head_scale = V_scale + bh_kv * HEAD_DIM;
    __nv_bfloat16* o_b_ptr = Out + static_cast<int64_t>(b_idx) * o_stride_b + static_cast<int64_t>(hq_idx) * o_stride_h;

    // Step 1: Load Q [16, HEAD_DIM] into registers ONCE per Q-CTA and quantize to FP8 E4M3!
    uint32_t q_frag[D_BLOCKS_FP8][4];
    const int qr0 = q_warp_base + t1;
    const int qr1 = q_warp_base + t1 + 8;
    float q_sc0 = 1e-8f, q_sc1 = 1e-8f;
    {
        float q_raw0[D_BLOCKS_FP8][8];
        float q_raw1[D_BLOCKS_FP8][8];
        float qmax0 = 0.0f, qmax1 = 0.0f;

        #pragma unroll
        for (int db = 0; db < D_BLOCKS_FP8; ++db) {
            const int d_base = db * 32;
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int col0 = d_base + half * 16 + t0 * 4;
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    float v0 = (qr0 < sq) ? __bfloat162float(q_b_ptr[static_cast<int64_t>(qr0) * q_stride_s + col0 + e]) : 0.0f;
                    float v1 = (qr1 < sq) ? __bfloat162float(q_b_ptr[static_cast<int64_t>(qr1) * q_stride_s + col0 + e]) : 0.0f;
                    q_raw0[db][half * 4 + e] = v0;
                    q_raw1[db][half * 4 + e] = v1;
                    qmax0 = fmaxf(qmax0, fabsf(v0));
                    qmax1 = fmaxf(qmax1, fabsf(v1));
                }
            }
        }
        #pragma unroll
        for (int mask = 2; mask >= 1; mask >>= 1) {
            qmax0 = fmaxf(qmax0, __shfl_xor_sync(0xffffffff, qmax0, mask));
            qmax1 = fmaxf(qmax1, __shfl_xor_sync(0xffffffff, qmax1, mask));
        }
        q_sc0 = fmaxf(qmax0 * (1.0f / 448.0f), 1e-8f);
        q_sc1 = fmaxf(qmax1 * (1.0f / 448.0f), 1e-8f);
        const float inv_q0 = 1.0f / q_sc0;
        const float inv_q1 = 1.0f / q_sc1;

        #pragma unroll
        for (int db = 0; db < D_BLOCKS_FP8; ++db) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                uint8_t b0[4], b1[4];
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    __nv_fp8_e4m3 f0(fminf(fmaxf(q_raw0[db][half * 4 + e] * inv_q0, -448.0f), 448.0f));
                    __nv_fp8_e4m3 f1(fminf(fmaxf(q_raw1[db][half * 4 + e] * inv_q1, -448.0f), 448.0f));
                    b0[e] = *reinterpret_cast<uint8_t*>(&f0);
                    b1[e] = *reinterpret_cast<uint8_t*>(&f1);
                }
                q_frag[db][half * 2 + 0] = *reinterpret_cast<const uint32_t*>(b0);
                q_frag[db][half * 2 + 1] = *reinterpret_cast<const uint32_t*>(b1);
            }
        }
    }

    const float sm_scale_log2 = (1.0f / sqrtf(static_cast<float>(HEAD_DIM))) * 1.4426950408889634f;
    const float q_log2_0 = q_sc0 * sm_scale_log2;
    const float q_log2_1 = q_sc1 * sm_scale_log2;

    float o_acc[D_TILES_N8][4];
    #pragma unroll
    for (int dt = 0; dt < D_TILES_N8; ++dt) {
        o_acc[dt][0] = o_acc[dt][1] = o_acc[dt][2] = o_acc[dt][3] = 0.0f;
    }
    float m_prev0 = -1e30f, m_prev1 = -1e30f;
    float l_prev0 = 0.0f, l_prev1 = 0.0f;

    const int causal_shift = (skv > sq) ? (skv - sq) : 0;
    const int kv_limit = is_causal ? min(skv, q_cta_base + 63 + causal_shift + 1) : skv;
    const int num_kv_tiles = (kv_limit + 63) >> 6;
    if (num_kv_tiles <= 0) return;

    if (total_tiles_cnt && tid == 0) {
        atomicAdd(total_tiles_cnt, static_cast<unsigned long long>(num_kv_tiles) * 4ULL);
    }

    // Async prefetch K[0] into k_smem[0]
    #pragma unroll
    for (int k_idx = tid; k_idx < 64 * K_VECS16; k_idx += 128) {
        const int kr = k_idx / K_VECS16;
        const int kc16 = (k_idx % K_VECS16) * 16;
        q4_cp_async16_zfill(
            &k_smem[0][kr * K_FP8_LD + kc16],
            k_head_fp8 + static_cast<int64_t>(kr) * HEAD_DIM + kc16,
            kr < skv
        );
    }
    if (tid < 64) {
        k_scale_smem[0][tid] = (tid < skv) ? k_head_scale[tid] : 1.0f;
    }
    q4_cp_async_commit();
    q4_cp_async_wait<0>();
    __syncthreads();

    const int k_ldm_r = lane & 7;
    const int k_ldm_c16 = ((lane >> 3) & 1) * 16;

    for (int kv_tile = 0; kv_tile < num_kv_tiles; ++kv_tile) {
        const int kv_base = kv_tile * 64;
        const int stage = kv_tile & 1;
        const int next_stage = stage ^ 1;
        const bool has_next_k = (kv_tile + 1 < num_kv_tiles);

        // 1. Overlap async prefetch of K[kv_tile + 1] into k_smem[next_stage] with QK^T Tensor Core MMAs!
        if (has_next_k) {
            const int next_kv_base = kv_base + 64;
            #pragma unroll
            for (int k_idx = tid; k_idx < 64 * K_VECS16; k_idx += 128) {
                const int kr = k_idx / K_VECS16;
                const int kc16 = (k_idx % K_VECS16) * 16;
                const int g_kr = next_kv_base + kr;
                q4_cp_async16_zfill(
                    &k_smem[next_stage][kr * K_FP8_LD + kc16],
                    k_head_fp8 + static_cast<int64_t>(g_kr) * HEAD_DIM + kc16,
                    g_kr < skv
                );
            }
            if (tid < 64) {
                const int g_kr = next_kv_base + tid;
                k_scale_smem[next_stage][tid] = (g_kr < skv) ? k_head_scale[g_kr] : 1.0f;
            }
            q4_cp_async_commit();
        }

        // 2. Compute S [16, 64] via hardware ldmatrix + FP8 m16n8k32 Tensor Core MMAs!
        float s_frag[8][4];
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            s_frag[ni][0] = s_frag[ni][1] = s_frag[ni][2] = s_frag[ni][3] = 0.0f;
        }
        #pragma unroll
        for (int db = 0; db < D_BLOCKS_FP8; ++db) {
            const int kb_off = db * 32;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                uint32_t kb[2];
                q4_ldmatrix_x2_b16(
                    kb,
                    &k_smem[stage][(ni * 8 + k_ldm_r) * K_FP8_LD + kb_off + k_ldm_c16]
                );
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(s_frag[ni][0]), "+f"(s_frag[ni][1]), "+f"(s_frag[ni][2]), "+f"(s_frag[ni][3])
                    : "r"(q_frag[db][0]), "r"(q_frag[db][1]), "r"(q_frag[db][2]), "r"(q_frag[db][3]),
                      "r"(kb[0]), "r"(kb[1])
                );
            }
        }

        // 3. Scale scores, apply causal / tail mask, and find tile_max0, tile_max1
        float tmax0 = -1e30f, tmax1 = -1e30f;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int kc0 = ni * 8 + t0 * 2;
            int kc1 = kc0 + 1;
            int g_kc0 = kv_base + kc0;
            int g_kc1 = kv_base + kc1;
            float ks0 = k_scale_smem[stage][kc0];
            float ks1 = k_scale_smem[stage][kc1];

            bool v00 = (g_kc0 < skv) && (!is_causal || g_kc0 <= qr0 + causal_shift);
            bool v01 = (g_kc1 < skv) && (!is_causal || g_kc1 <= qr0 + causal_shift);
            bool v10 = (g_kc0 < skv) && (!is_causal || g_kc0 <= qr1 + causal_shift);
            bool v11 = (g_kc1 < skv) && (!is_causal || g_kc1 <= qr1 + causal_shift);

            s_frag[ni][0] = v00 ? (s_frag[ni][0] * q_log2_0 * ks0) : -1e30f;
            s_frag[ni][1] = v01 ? (s_frag[ni][1] * q_log2_0 * ks1) : -1e30f;
            s_frag[ni][2] = v10 ? (s_frag[ni][2] * q_log2_1 * ks0) : -1e30f;
            s_frag[ni][3] = v11 ? (s_frag[ni][3] * q_log2_1 * ks1) : -1e30f;

            tmax0 = fmaxf(tmax0, fmaxf(s_frag[ni][0], s_frag[ni][1]));
            tmax1 = fmaxf(tmax1, fmaxf(s_frag[ni][2], s_frag[ni][3]));
        }
        #pragma unroll
        for (int mask = 2; mask >= 1; mask >>= 1) {
            tmax0 = fmaxf(tmax0, __shfl_xor_sync(0xffffffff, tmax0, mask));
            tmax1 = fmaxf(tmax1, __shfl_xor_sync(0xffffffff, tmax1, mask));
        }

        bool my_skip = false;
        if (enable_pv_skip && kv_tile > 0) {
            bool sk0 = (qr0 >= sq) || ((m_prev0 > -1e20f) && ((tmax0 - m_prev0) < log2_pv_skip_eps));
            bool sk1 = (qr1 >= sq) || ((m_prev1 > -1e20f) && ((tmax1 - m_prev1) < log2_pv_skip_eps));
            my_skip = sk0 && sk1;
        }
        // Dual-level PV-Skip: if ALL 128 threads (4 warps = 64 Q-rows) in the CTA agree, skip VT load + PV MMA!
        if (__syncthreads_and(my_skip)) {
            if (skipped_tiles_cnt && tid == 0) {
                atomicAdd(skipped_tiles_cnt, 4ULL);
            }
            if (has_next_k) {
                q4_cp_async_wait<0>();
                __syncthreads();
            }
            continue;
        }

        // 4. Async prefetch 8 KB VT_fp8 [HEAD_DIM, 64] OVERLAPPED with online softmax + FP8 P quantization!
        #pragma unroll
        for (int v_idx = tid; v_idx < HEAD_DIM * 4; v_idx += 128) {
            const int vd = v_idx >> 2;
            const int vc16 = (v_idx & 3) * 16;
            q4_cp_async16_zfill(
                &vt_smem[vd * VT_FP8_LD + vc16],
                vt_head_fp8 + static_cast<int64_t>(vd) * skv_pad64 + kv_base + vc16,
                true
            );
        }
        q4_cp_async_commit();

        const bool warp_skip = __all_sync(0xffffffff, my_skip);
        uint32_t p_frag[2][4]; // Only 8 registers (64 FP8 probabilities in 2 k32 steps)!
        if (!warp_skip) {
            float m_new0 = fmaxf(m_prev0, tmax0);
            float m_new1 = fmaxf(m_prev1, tmax1);
            float alpha0 = (m_prev0 > -1e20f) ? exp2f(m_prev0 - m_new0) : 0.0f;
            float alpha1 = (m_prev1 > -1e20f) ? exp2f(m_prev1 - m_new1) : 0.0f;

            if (kv_tile > 0) {
                #pragma unroll
                for (int dt = 0; dt < D_TILES_N8; ++dt) {
                    o_acc[dt][0] *= alpha0;
                    o_acc[dt][1] *= alpha0;
                    o_acc[dt][2] *= alpha1;
                    o_acc[dt][3] *= alpha1;
                }
            }

            float p_sum0 = 0.0f, p_sum1 = 0.0f;
            const bool v_row0 = (m_new0 > -1e20f);
            const bool v_row1 = (m_new1 > -1e20f);
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int ni0 = ks * 4 + half * 2;
                    const int ni1 = ni0 + 1;
                    float p0_a = v_row0 ? exp2f(s_frag[ni0][0] - m_new0) : 0.0f;
                    float p0_b = v_row0 ? exp2f(s_frag[ni0][1] - m_new0) : 0.0f;
                    float p0_c = v_row0 ? exp2f(s_frag[ni1][0] - m_new0) : 0.0f;
                    float p0_d = v_row0 ? exp2f(s_frag[ni1][1] - m_new0) : 0.0f;

                    float p1_a = v_row1 ? exp2f(s_frag[ni0][2] - m_new1) : 0.0f;
                    float p1_b = v_row1 ? exp2f(s_frag[ni0][3] - m_new1) : 0.0f;
                    float p1_c = v_row1 ? exp2f(s_frag[ni1][2] - m_new1) : 0.0f;
                    float p1_d = v_row1 ? exp2f(s_frag[ni1][3] - m_new1) : 0.0f;

                    uint16_t u0_0 = quant_p2_to_fp8x2_and_acc(p0_a, p0_b, p_sum0);
                    uint16_t u0_1 = quant_p2_to_fp8x2_and_acc(p0_c, p0_d, p_sum0);
                    uint16_t u1_0 = quant_p2_to_fp8x2_and_acc(p1_a, p1_b, p_sum1);
                    uint16_t u1_1 = quant_p2_to_fp8x2_and_acc(p1_c, p1_d, p_sum1);

                    p_frag[ks][half * 2 + 0] = pack_p16_to_fp8x4_lane(u0_0, u0_1, lane);
                    p_frag[ks][half * 2 + 1] = pack_p16_to_fp8x4_lane(u1_0, u1_1, lane);
                }
            }
            #pragma unroll
            for (int mask = 2; mask >= 1; mask >>= 1) {
                p_sum0 += __shfl_xor_sync(0xffffffff, p_sum0, mask);
                p_sum1 += __shfl_xor_sync(0xffffffff, p_sum1, mask);
            }
            l_prev0 = l_prev0 * alpha0 + p_sum0;
            l_prev1 = l_prev1 * alpha1 + p_sum1;
            m_prev0 = m_new0;
            m_prev1 = m_new1;
        }

        // Wait for BOTH VT_fp8[kv_tile] AND prefetched K_fp8[kv_tile + 1] in one single barrier!
        q4_cp_async_wait<0>();
        __syncthreads();

        // 5. Accumulate O += P_fp8 [16, 64] @ VT_fp8 [HEAD_DIM, 64]^T via 2x faster FP8 m16n8k32 Tensor Core MMAs!
        if (!warp_skip) {
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int kb_off = ks * 32;
                for (int dt = 0; dt < D_TILES_N8; ++dt) {
                    uint32_t vb[2];
                    q4_ldmatrix_x2_b16(
                        vb,
                        &vt_smem[(dt * 8 + k_ldm_r) * VT_FP8_LD + kb_off + k_ldm_c16]
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(o_acc[dt][0]), "+f"(o_acc[dt][1]), "+f"(o_acc[dt][2]), "+f"(o_acc[dt][3])
                        : "r"(p_frag[ks][0]), "r"(p_frag[ks][1]), "r"(p_frag[ks][2]), "r"(p_frag[ks][3]),
                          "r"(vb[0]), "r"(vb[1])
                    );
                }
            }
        } else if (skipped_tiles_cnt && lane == 0) {
            atomicAdd(skipped_tiles_cnt, 1ULL);
        }
    }

    // Write normalized output O * (v_scale[d] / l_prev)
    const float inv_l0 = (l_prev0 > 0.0f) ? (1.0f / l_prev0) : 0.0f;
    const float inv_l1 = (l_prev1 > 0.0f) ? (1.0f / l_prev1) : 0.0f;
    const int c0 = t0 * 2;
    #pragma unroll
    for (int dt = 0; dt < D_TILES_N8; ++dt) {
        const int d0 = dt * 8 + c0;
        const float vs0 = v_head_scale[d0];
        const float vs1 = v_head_scale[d0 + 1];
        if (qr0 < sq) {
            o_b_ptr[static_cast<int64_t>(qr0) * o_stride_s + d0]     = __float2bfloat16(o_acc[dt][0] * inv_l0 * vs0);
            o_b_ptr[static_cast<int64_t>(qr0) * o_stride_s + d0 + 1] = __float2bfloat16(o_acc[dt][1] * inv_l0 * vs1);
        }
        if (qr1 < sq) {
            o_b_ptr[static_cast<int64_t>(qr1) * o_stride_s + d0]     = __float2bfloat16(o_acc[dt][2] * inv_l1 * vs0);
            o_b_ptr[static_cast<int64_t>(qr1) * o_stride_s + d0 + 1] = __float2bfloat16(o_acc[dt][3] * inv_l1 * vs1);
        }
    }
#endif
}

// ============================================================================
// 9. GPU Offline Quantizer Kernels (`dinkster-cli quantize`)
// ============================================================================
__global__ void __launch_bounds__(256) quantize_f32_to_nvfp4_hi_first_kernel(
    const float* __restrict__ w_f32,      // [N, K]
    float per_tensor_scale,               // weight_scale_2
    uint8_t* __restrict__ q_hi_first_out, // [N, K/2] hi_first (ComfyUI storage contract)
    uint8_t* __restrict__ scale_unsw_out, // [N, K/16] UE4M3 row-major
    int64_t n,
    int64_t k
) {
    const int64_t k_blks = k >> 4;
    const int64_t total = n * k_blks;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    const int64_t r = idx / k_blks;
    const int64_t blk = idx % k_blks;
    const float* src = w_f32 + r * k + (blk << 4);

    float bmax = 0.0f;
    float vals[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = src[i];
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    float inv_ts = (per_tensor_scale > 0.0f) ? (1.0f / per_tensor_scale) : 0.0f;
    uint8_t bs_u8 = f32_to_ue4m3_byte((bmax * (1.0f / 6.0f)) * inv_ts);
    scale_unsw_out[idx] = bs_u8;
    float total_sc = ue4m3_byte_to_f32(bs_u8) * per_tensor_scale;
    float inv_sc = (total_sc > 0.0f) ? (1.0f / total_sc) : 0.0f;

    uint8_t packed[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float a0 = fminf(fmaxf(vals[2 * j] * inv_sc, -6.0f), 6.0f);
        float a1 = fminf(fmaxf(vals[2 * j + 1] * inv_sc, -6.0f), 6.0f);
        uint8_t lo = pack_e2m1_lo_first(a0, a1);
        // Convert lo_first -> hi_first for ComfyUI `.safetensors` storage!
        packed[j] = static_cast<uint8_t>((lo << 4) | (lo >> 4));
    }
    *reinterpret_cast<uint64_t*>(q_hi_first_out + r * (k >> 1) + (blk << 3)) =
        *reinterpret_cast<const uint64_t*>(packed);
}

// Fast Hadamard-256 rotation + ALS Lloyd-Max W4A8 ConvRot quantizer (1 CTA = 256 threads per output row)
__global__ void __launch_bounds__(256) quantize_f32_to_w4a8_convrot256_kernel(
    const float* __restrict__ w_f32,      // [N, K] (K % 256 == 0)
    const float* __restrict__ codebook16, // [16] sorted Lloyd-Max LUT
    uint8_t* __restrict__ q_w4_out,       // [N, K/2] even col = low nibble
    uint8_t* __restrict__ s_rel_e4m3_out, // [N, K/16] E4M3
    float* __restrict__ s_channel_out,    // [N] FP32
    float* __restrict__ w_rot_scratch,    // [N, K] temporary rotated FP32 buffer
    int64_t n,
    int64_t k
) {
    __shared__ float smem_rot[256];
    __shared__ float s_lut[16];
    __shared__ float s_red[8];

    const int64_t row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid < 16) s_lut[tid] = codebook16[tid];
    __syncthreads();

    const float* src_row = w_f32 + row * k;
    float* rot_row = w_rot_scratch + row * k;

    // Step 1: Rotate each 256-element group via normalized Circulant Hadamard-256 (`C_4^{\otimes 4} / 16`, matching `h4_row_dot` in `int8_linear.cu`)
    for (int64_t g256 = 0; g256 < k; g256 += 256) {
        smem_rot[tid] = src_row[g256 + tid];
        __syncthreads();
        #pragma unroll
        for (int stride = 1; stride <= 64; stride *= 4) {
            int q = (tid / stride) & 3;
            int base = tid - q * stride;
            float a0 = smem_rot[base];
            float a1 = smem_rot[base + stride];
            float a2 = smem_rot[base + 2 * stride];
            float a3 = smem_rot[base + 3 * stride];
            float out_v = (q == 0) ? (a0 + a1 + a2 - a3)
                        : (q == 1) ? (a0 + a1 - a2 + a3)
                        : (q == 2) ? (a0 - a1 + a2 + a3)
                                   : (-a0 + a1 + a2 + a3);
            __syncthreads();
            smem_rot[tid] = out_v;
            __syncthreads();
        }
        rot_row[g256 + tid] = smem_rot[tid] * 0.0625f;
        __syncthreads();
    }

    // Step 2: 2-pass ALS per 16-element group + compute row max for s_channel
    const int64_t k_blks = k >> 4;
    float local_shifted_max = 0.0f;
    for (int64_t blk = tid; blk < k_blks; blk += 256) {
        float gw[16];
        float gmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            gw[i] = rot_row[(blk << 4) + i];
            gmax = fmaxf(gmax, fabsf(gw[i]));
        }
        float gs = fmaxf(gmax, 1e-8f);
        uint8_t codes[16];
        #pragma unroll
        for (int als = 0; als < 2; ++als) {
            float inv_gs = 1.0f / gs;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float nv = gw[i] * inv_gs;
                int best_c = 0;
                float best_d = fabsf(nv - s_lut[0]);
                #pragma unroll
                for (int c = 1; c < 16; ++c) {
                    float d = fabsf(nv - s_lut[c]);
                    if (d < best_d) { best_d = d; best_c = c; }
                }
                codes[i] = static_cast<uint8_t>(best_c);
                float lv = s_lut[best_c];
                num += gw[i] * lv;
                den += lv * lv;
            }
            gs = fmaxf(num / fmaxf(den, 1e-8f), 1e-8f);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            local_shifted_max = fmaxf(local_shifted_max, fabsf(s_lut[codes[i]] * gs));
        }
    }
    local_shifted_max = warp_reduce_max_q4(local_shifted_max);
    if (lane == 0) s_red[warp] = local_shifted_max;
    __syncthreads();
    float rmax = (tid < 8) ? s_red[lane] : 0.0f;
    if (warp == 0) rmax = warp_reduce_max_q4(rmax);
    if (tid == 0) {
        float sc = fmaxf(rmax / 127.0f, 1e-8f);
        s_red[0] = sc;
        s_channel_out[row] = sc;
    }
    __syncthreads();
    const float s_chan = s_red[0];
    const float inv_s_chan = 1.0f / s_chan;

    // Step 3: Emit quantized E4M3 s_rel and grid-aware INT8-matched 4-bit codes!
    uint8_t* q_row = q_w4_out + row * (k >> 1);
    uint8_t* sr_row = s_rel_e4m3_out + row * k_blks;
    for (int64_t blk = tid; blk < k_blks; blk += 256) {
        float gw[16];
        float gmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            gw[i] = rot_row[(blk << 4) + i];
            gmax = fmaxf(gmax, fabsf(gw[i]));
        }
        float gs = fmaxf(gmax, 1e-8f);
        #pragma unroll
        for (int als = 0; als < 2; ++als) {
            float inv_gs = 1.0f / gs;
            float num = 0.0f, den = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float nv = gw[i] * inv_gs;
                int best_c = 0;
                float best_d = fabsf(nv - s_lut[0]);
                #pragma unroll
                for (int c = 1; c < 16; ++c) {
                    float d = fabsf(nv - s_lut[c]);
                    if (d < best_d) { best_d = d; best_c = c; }
                }
                float lv = s_lut[best_c];
                num += gw[i] * lv;
                den += lv * lv;
            }
            gs = fmaxf(num / fmaxf(den, 1e-8f), 1e-8f);
        }
        // Rounding both the scale and the decoded levels can move the optimum.
        // Score the nearest E4M3 scale first so ties retain the original codes.
        const int nearest = f32_to_ue4m3_byte(gs * inv_s_chan);
        int best_scale = nearest;
        float best_error = INFINITY;
        uint64_t best_codes = 0;
        #pragma unroll 1
        for (int trial = 0; trial < 3; ++trial) {
            const int scale = nearest + (trial == 0 ? 0 : trial == 1 ? -1 : 1);
            if (scale < 0 || scale > 0x7e) continue;
            const float sr = ue4m3_byte_to_f32(static_cast<uint8_t>(scale));
            // Comfy clamps at -127 while native signed conversion allows -128.
            if (trial && s_lut[0] * sr <= -127.5f) continue;
            float grid_lv[16];
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                grid_lv[c] = static_cast<float>(float_to_i8_rn_sat(s_lut[c] * sr));
            }
            float error = 0.0f;
            uint64_t codes = 0;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float target = gw[i] * inv_s_chan;
                int code = 0;
                float distance = fabsf(target - grid_lv[0]);
                #pragma unroll
                for (int c = 1; c < 16; ++c) {
                    const float d = fabsf(target - grid_lv[c]);
                    if (d < distance) { distance = d; code = c; }
                }
                error += distance * distance;
                codes |= static_cast<uint64_t>(code) << (4 * i);
            }
            if (error < best_error) {
                best_error = error;
                best_scale = scale;
                best_codes = codes;
            }
        }
        sr_row[blk] = static_cast<uint8_t>(best_scale);
        *reinterpret_cast<uint64_t*>(q_row + (blk << 3)) = best_codes;
    }
}

__global__ void __launch_bounds__(256) llm_embed_gather_fp8_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out_bf16,
    int vocab_size,
    int dim
) {
    const int t = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y) * 256 + static_cast<int>(threadIdx.x);
    if (col >= dim) return;
    int32_t tok = token_ids[t];
    if (tok < 0) tok = 0;
    if (tok >= vocab_size) tok = vocab_size - 1;
    const float ws = w_scale_is_scalar ? w_scales[0] : w_scales[tok];
    float v = ue4m3_byte_to_f32(w_fp8[static_cast<int64_t>(tok) * dim + col]) * ws;
    out_bf16[static_cast<int64_t>(t) * dim + col] = __float2bfloat16(v);
}

template <typename OutT>
__global__ void __launch_bounds__(256) fp8_dequant_tile_kernel(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    int w_scale_is_scalar,
    OutT* __restrict__ out_tile,
    int64_t row_offset,
    int64_t row_count,
    int64_t k
) {
    const int64_t total = row_count * k;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t r_local = idx / k;
    const int64_t c = idx % k;
    const int64_t r_global = row_offset + r_local;
    const float ws = w_scale_is_scalar ? w_scales[0] : w_scales[r_global];
    float v = ue4m3_byte_to_f32(w_fp8[r_global * k + c]) * ws;
    out_tile[idx] = from_f32_q4<OutT>(v);
}

} // namespace

extern "C" {

void dk_fp8_dequant_tile(
    const uint8_t* w_fp8,
    const float* w_scales,
    int w_scale_is_scalar,
    void* out_tile,
    int dtype_code,
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    void* stream
) {
    int64_t total = row_count * k;
    if (total <= 0) return;
    unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        fp8_dequant_tile_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
            w_fp8, w_scales, w_scale_is_scalar, reinterpret_cast<__nv_bfloat16*>(out_tile), row_offset, row_count, k
        );
    } else if (dtype_code == 1) {
        fp8_dequant_tile_kernel<__half><<<grid, 256, 0, cu_s>>>(
            w_fp8, w_scales, w_scale_is_scalar, reinterpret_cast<__half*>(out_tile), row_offset, row_count, k
        );
    }
}

void dk_llm_embed_gather_fp8_bf16(
    const uint8_t* w_fp8,
    const float* w_scales,
    int w_scale_is_scalar,
    const int32_t* token_ids_dev,
    void* out_bf16,
    int num_tokens,
    int vocab_size,
    int dim,
    void* stream
) {
    if (num_tokens <= 0 || dim <= 0) return;
    dim3 grid(static_cast<unsigned int>(num_tokens), static_cast<unsigned int>((dim + 255) / 256));
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    llm_embed_gather_fp8_bf16_kernel<<<grid, 256, 0, cu_s>>>(
        w_fp8, w_scales, w_scale_is_scalar, token_ids_dev,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), vocab_size, dim
    );
}

void dk_nvfp4_quant_act(
    const void* x,
    int dtype_code, // 2=BF16, 1=FP16
    int act_mode,   // 0=None, 1=GeluTanh, 2=SwiGlu, 3=RmsNorm
    const void* rms_w,
    float rms_eps,
    const void* pre_quant_scale,
    const void* smooth_scale,
    void* x_act_out,
    uint8_t* q_fp4_out,
    uint8_t* sfa_ue4m3_out,
    float* act_scale2_out,
    int64_t m_real,
    int64_t m_pad,
    int64_t k,
    void* stream
) {
    if (m_pad <= 0 || k <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        nvfp4_quant_act_kernel<__nv_bfloat16><<<static_cast<unsigned int>(m_pad), 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x),
            act_mode,
            reinterpret_cast<const __nv_bfloat16*>(rms_w),
            rms_eps,
            reinterpret_cast<const __nv_bfloat16*>(pre_quant_scale),
            reinterpret_cast<const __nv_bfloat16*>(smooth_scale),
            reinterpret_cast<__nv_bfloat16*>(x_act_out),
            q_fp4_out,
            sfa_ue4m3_out,
            act_scale2_out,
            m_real,
            k
        );
    } else if (dtype_code == 1) {
        nvfp4_quant_act_kernel<__half><<<static_cast<unsigned int>(m_pad), 256, 0, cu_s>>>(
            reinterpret_cast<const __half*>(x),
            act_mode,
            reinterpret_cast<const __half*>(rms_w),
            rms_eps,
            reinterpret_cast<const __half*>(pre_quant_scale),
            reinterpret_cast<const __half*>(smooth_scale),
            reinterpret_cast<__half*>(x_act_out),
            q_fp4_out,
            sfa_ue4m3_out,
            act_scale2_out,
            m_real,
            k
        );
    }
}

bool dk_nvfp4_gemm(
    const uint8_t* a_fp4,
    const uint8_t* b_fp4,
    const uint8_t* sfa_ue4m3,
    const uint8_t* sfb_ue4m3,
    const float* act_scale2,
    const float* w_scale2,
    const float* bias_f32,
    const void* residual,
    const float* gate_or_scale,
    const int32_t* seg_ids,
    void* out,
    int dtype_code, // 2=BF16, 1=FP16
    int64_t m_real,
    int64_t m_pad,
    int64_t n,
    int64_t k,
    int epilogue_mode,
    void* stream
) {
#if defined(DK_HAVE_SM120A_FP4)
    if (m_real <= 0 || n <= 0 || k <= 0) return true;
    if ((k & 63) != 0) return false;

    static int dev_sm_major[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    int dslot = dev & 15;
    if (dev_sm_major[dslot] == 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        dev_sm_major[dslot] = maj > 0 ? maj : -1;
    }
    if (dev_sm_major[dslot] < 12) return false;

    dim3 grid(static_cast<unsigned int>((n + 63) / 64), static_cast<unsigned int>((m_pad + 63) / 64));
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        nvfp4_gemm_sm120_kernel<__nv_bfloat16><<<grid, 128, 0, cu_s>>>(
            a_fp4, b_fp4, sfa_ue4m3, sfb_ue4m3, act_scale2, w_scale2, bias_f32,
            reinterpret_cast<const __nv_bfloat16*>(residual), gate_or_scale, seg_ids,
            reinterpret_cast<__nv_bfloat16*>(out), m_real, m_pad, n, k, epilogue_mode
        );
        return true;
    } else if (dtype_code == 1) {
        nvfp4_gemm_sm120_kernel<__half><<<grid, 128, 0, cu_s>>>(
            a_fp4, b_fp4, sfa_ue4m3, sfb_ue4m3, act_scale2, w_scale2, bias_f32,
            reinterpret_cast<const __half*>(residual), gate_or_scale, seg_ids,
            reinterpret_cast<__half*>(out), m_real, m_pad, n, k, epilogue_mode
        );
        return true;
    }
    return false;
#else
    (void)a_fp4; (void)b_fp4; (void)sfa_ue4m3; (void)sfb_ue4m3;
    (void)act_scale2; (void)w_scale2; (void)bias_f32; (void)residual;
    (void)gate_or_scale; (void)seg_ids; (void)out; (void)dtype_code;
    (void)m_real; (void)m_pad; (void)n; (void)k; (void)epilogue_mode; (void)stream;
    return false;
#endif
}

void dk_nvfp4_dequant_tile(
    const uint8_t* w_fp4,
    const uint8_t* sfb_ue4m3,
    const float* w_scale2,
    void* out_tile,
    int dtype_code,
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    void* stream
) {
    int64_t total_blocks = row_count * (k >> 4);
    if (total_blocks <= 0) return;
    unsigned int grid = static_cast<unsigned int>((total_blocks + 255) / 256);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        nvfp4_dequant_tile_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
            w_fp4, sfb_ue4m3, w_scale2, reinterpret_cast<__nv_bfloat16*>(out_tile), row_offset, row_count, k
        );
    } else if (dtype_code == 1) {
        nvfp4_dequant_tile_kernel<__half><<<grid, 256, 0, cu_s>>>(
            w_fp4, sfb_ue4m3, w_scale2, reinterpret_cast<__half*>(out_tile), row_offset, row_count, k
        );
    }
}

void dk_apply_prequant_or_smooth(
    const void* x_in,
    const void* pre_quant_scale,
    const void* smooth_scale,
    void* x_out,
    int dtype_code,
    int64_t rows,
    int64_t k,
    void* stream
) {
    int64_t total = rows * k;
    if (total <= 0) return;
    unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        apply_prequant_or_smooth_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_in),
            reinterpret_cast<const __nv_bfloat16*>(pre_quant_scale),
            reinterpret_cast<const __nv_bfloat16*>(smooth_scale),
            reinterpret_cast<__nv_bfloat16*>(x_out),
            rows,
            k
        );
    } else if (dtype_code == 1) {
        apply_prequant_or_smooth_kernel<__half><<<grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __half*>(x_in),
            reinterpret_cast<const __half*>(pre_quant_scale),
            reinterpret_cast<const __half*>(smooth_scale),
            reinterpret_cast<__half*>(x_out),
            rows,
            k
        );
    }
}

void dk_nvfp4_gemv_fused_bf16(
    const void* x_bf16,
    const void* rms_w_bf16,
    float rms_eps,
    const void* pre_quant_scale_bf16,
    const void* smooth_scale_bf16,
    void* x_act_out_bf16,
    const uint8_t* w_fp4,
    const uint8_t* sfb_ue4m3,
    const float* w_scale2,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int n,
    int k,
    int act_mode, // 0=None, 1=SwiGlu, 2=RmsNorm, 3=GeluTanh (matches dk_bf16_gemv_fused!)
    void* stream
) {
    if (n <= 0 || k <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k * sizeof(__nv_bfloat16) + 15) & ~size_t(15);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);

    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel) {
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, 256, smem_bytes, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            reinterpret_cast<const __nv_bfloat16*>(pre_quant_scale_bf16),
            reinterpret_cast<const __nv_bfloat16*>(smooth_scale_bf16),
            reinterpret_cast<__nv_bfloat16*>(x_act_out_bf16),
            w_fp4,
            sfb_ue4m3,
            w_scale2,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n,
            k
        );
    };

    if (act_mode == 1) launch(nvfp4_gemv_fused_bf16_kernel<1>);
    else if (act_mode == 2) launch(nvfp4_gemv_fused_bf16_kernel<2>);
    else if (act_mode == 3) launch(nvfp4_gemv_fused_bf16_kernel<3>);
    else launch(nvfp4_gemv_fused_bf16_kernel<0>);
}

void dk_fp8_quant_act(
    const void* x,
    int dtype_code, // 2=BF16, 1=FP16
    int act_mode,   // 0=None, 1=GeluTanh, 2=SwiGlu, 3=RmsNorm
    const void* rms_w,
    float rms_eps,
    const float* d_static_input_scale, // optional device scalar
    void* act_cache_scratch,           // [M, K] BF16/FP16 scratch (used when dynamic)
    uint8_t* q_fp8_out,                // [M, K]
    float* d_scale_out,                // [2] floats: [0]=scale_a, [1]=max_bits scratch
    int64_t m,
    int64_t k,
    void* stream
) {
    if (m <= 0 || k <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (d_static_input_scale != nullptr) {
        if (dtype_code == 2) {
            fp8_quant_static_scale_kernel<__nv_bfloat16><<<static_cast<unsigned int>(m), 256, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x), act_mode,
                reinterpret_cast<const __nv_bfloat16*>(rms_w), rms_eps,
                d_static_input_scale, q_fp8_out, m, k
            );
        } else {
            fp8_quant_static_scale_kernel<__half><<<static_cast<unsigned int>(m), 256, 0, cu_s>>>(
                reinterpret_cast<const __half*>(x), act_mode,
                reinterpret_cast<const __half*>(rms_w), rms_eps,
                d_static_input_scale, q_fp8_out, m, k
            );
        }
        return;
    }

    uint32_t* d_max_bits = reinterpret_cast<uint32_t*>(d_scale_out + 1);
    reset_u32_and_set_one_kernel<<<1, 1, 0, cu_s>>>(d_max_bits, nullptr);
    const int64_t total = m * k;
    if (dtype_code == 2) {
        fp8_absmax_reduce_kernel<__nv_bfloat16><<<static_cast<unsigned int>(m), 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x), act_mode,
            reinterpret_cast<const __nv_bfloat16*>(rms_w), rms_eps,
            reinterpret_cast<__nv_bfloat16*>(act_cache_scratch), d_max_bits, m, k
        );
        finalize_fp8_scale_kernel<<<1, 1, 0, cu_s>>>(d_max_bits, d_scale_out);
        fp8_quant_with_scale_kernel<__nv_bfloat16><<<static_cast<unsigned int>((total + 255) / 256), 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(act_cache_scratch), d_scale_out, q_fp8_out, total
        );
    } else {
        fp8_absmax_reduce_kernel<__half><<<static_cast<unsigned int>(m), 256, 0, cu_s>>>(
            reinterpret_cast<const __half*>(x), act_mode,
            reinterpret_cast<const __half*>(rms_w), rms_eps,
            reinterpret_cast<__half*>(act_cache_scratch), d_max_bits, m, k
        );
        finalize_fp8_scale_kernel<<<1, 1, 0, cu_s>>>(d_max_bits, d_scale_out);
        fp8_quant_with_scale_kernel<__half><<<static_cast<unsigned int>((total + 255) / 256), 256, 0, cu_s>>>(
            reinterpret_cast<const __half*>(act_cache_scratch), d_scale_out, q_fp8_out, total
        );
    }
}

void dk_fp8_gemv_fused_bf16(
    const void* x_bf16,
    const void* rms_w_bf16,
    float rms_eps,
    const uint8_t* w_fp8,
    const float* w_scales,
    int w_scale_is_scalar,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int n,
    int k,
    int act_mode, // 0=None, 1=SwiGlu, 2=RmsNorm, 3=GeluTanh
    void* stream
) {
    if (n <= 0 || k <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k * sizeof(__nv_bfloat16) + 15) & ~size_t(15);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);

    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel) {
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, 256, smem_bytes, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            w_fp8,
            w_scales,
            w_scale_is_scalar,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n,
            k
        );
    };

    if (act_mode == 1) launch(fp8_gemv_fused_bf16_kernel<1>);
    else if (act_mode == 2) launch(fp8_gemv_fused_bf16_kernel<2>);
    else if (act_mode == 3) launch(fp8_gemv_fused_bf16_kernel<3>);
    else launch(fp8_gemv_fused_bf16_kernel<0>);
}

void dk_w4a8_gemv_i8act_bf16(
    const int8_t* q_act_i8,
    const float* d_row_scale,
    const uint8_t* w_q4,
    const uint8_t* s_rel_e4m3,
    const float* s_channel,
    const float* codebook16,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int n,
    int k,
    int group_size,
    void* stream
) {
    if (n <= 0 || k <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k + 15) & ~size_t(15);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    w4a8_gemv_i8act_bf16_kernel<<<blocks, 256, smem_bytes, cu_s>>>(
        q_act_i8, d_row_scale, w_q4, s_rel_e4m3, s_channel, codebook16,
        reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<__nv_bfloat16*>(out_bf16),
        n, k, group_size
    );
}

void dk_w4a8_unpack_i8_tile(
    const uint8_t* w_q4,
    const uint8_t* s_rel_e4m3,
    const float* codebook16,
    int8_t* out_i8_tile,
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    int group_size,
    void* stream
) {
    int64_t total = row_count * (k >> 4);
    if (total <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    w4a8_unpack_i8_tile_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, cu_s>>>(
        w_q4, s_rel_e4m3, codebook16, out_i8_tile, row_offset, row_count, k, group_size
    );
}

bool dk_w4a8_mma_gemm(
    const int8_t* a_i8,
    const float* row_scales,
    const uint8_t* b_q4,
    const uint8_t* s_rel_e4m3,
    const float* s_channel,
    const float* codebook16,
    const float* bias_f32,
    const void* residual,
    const float* gate_or_scale,
    const int32_t* seg_ids,
    void* out,
    int dtype_code,
    int64_t m,
    int64_t n,
    int64_t k,
    int group_size,
    int epilogue_mode,
    void* stream
) {
    if (group_size != 16 || (k & 31) != 0) return false;
    if (m <= 0 || n <= 0 || k <= 0) return true;
    dim3 grid(static_cast<unsigned int>((n + 63) / 64), static_cast<unsigned int>((m + 63) / 64));
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        w4a8_mma_gemm_kernel<__nv_bfloat16><<<grid, 128, 0, cu_s>>>(
            a_i8, row_scales, b_q4, s_rel_e4m3, s_channel, codebook16, bias_f32,
            reinterpret_cast<const __nv_bfloat16*>(residual), gate_or_scale, seg_ids,
            reinterpret_cast<__nv_bfloat16*>(out), m, n, k, epilogue_mode
        );
        return true;
    } else if (dtype_code == 1) {
        w4a8_mma_gemm_kernel<__half><<<grid, 128, 0, cu_s>>>(
            a_i8, row_scales, b_q4, s_rel_e4m3, s_channel, codebook16, bias_f32,
            reinterpret_cast<const __half*>(residual), gate_or_scale, seg_ids,
            reinterpret_cast<__half*>(out), m, n, k, epilogue_mode
        );
        return true;
    }
    return false;
}

#ifdef COMFY_HAVE_CUTLASS
bool dk_grouped_bf16_tile(const int8_t*, const int8_t*, const float*, const float*, const float*,
                          void*, int, int, int, int, int, cudaStream_t);
void dk_cutlass_workspace_probe_begin();
size_t dk_cutlass_workspace_probe_end();
#endif

// 1: direct, 2: tiled, 0: failed. Never replay a partially submitted projection.
int dk_grouped_int8_mma(const int8_t* a, const float* rows, const uint8_t* weight,
    const uint8_t* scales, const float* channels, const float* lut, const float* bias,
    const void* residual, const float* gate, const int32_t* segments, void* out,
    int dtype, int64_t m, int64_t n, int64_t k, int group_size, int bits, int epilogue,
    int8_t* scratch, size_t available, void* stream) {
    if (group_size < 16 || group_size % 16 || k % group_size || k % (bits == 6 ? 32 : 64)
        || (bits == 3 && !lut)) return false;
    if (m <= 0 || n <= 0 || k <= 0) return true;
#ifdef COMFY_HAVE_CUTLASS
    const bool add = (epilogue == 3 || epilogue == 5) && residual == out;
    const bool gated = epilogue == 1 && residual == out && gate && segments;
    // A plain projection never reads residual, even when the caller passes its output there.
    if (scratch && dtype == 2 && (gated || ((!epilogue || add) && !gate && !segments)) &&
        (bits == 3 || bits == 5 || bits == 6) && m >= 512 && n >= 512 && n % 128 == 0 &&
        k >= 256 && k <= 28672 && k % 64 == 0 && m <= INT32_MAX / n &&
        m <= INT32_MAX / k && n <= INT32_MAX / k &&
        !((uintptr_t(a) | uintptr_t(scratch) | uintptr_t(out) | uintptr_t(bias) |
           uintptr_t(channels) | uintptr_t(weight)) & 15)) {
        // Keep the live residual intact until the compact BF16 product has been gated.
        const int64_t column_bytes = k + (gated ? 2 * m : 0);
        const int tile = std::min<int64_t>(n, (24 << 20) / column_bytes / 128 * 128);
        const size_t required = tile * column_bytes;
        auto overlaps = [&](const void* ptr, size_t bytes) {
            return ptr && uintptr_t(ptr) < uintptr_t(scratch) + required &&
                   uintptr_t(scratch) < uintptr_t(ptr) + bytes;
        };
        if (tile && available >= required && !overlaps(a, m*k) && !overlaps(rows, m*4) &&
            !overlaps(segments, m*4) && !overlaps(gate, n*4) &&
            !overlaps(weight, n*k*bits/8) && !overlaps(scales, n*k/group_size) &&
            !overlaps(channels, n*4) && !overlaps(lut, 32) && !overlaps(bias, n*4) && !overlaps(out, m*n*2)) {
            auto cuda_stream = static_cast<cudaStream_t>(stream);
            auto output = static_cast<__nv_bfloat16*>(out);
            auto product = reinterpret_cast<__nv_bfloat16*>(scratch + tile * k);
            auto gemm = [&](int first, int count) {
                return dk_grouped_bf16_tile(a, scratch, rows, channels + first, bias ? bias + first : nullptr,
                    gated ? product : output + first, m, count, k, gated ? count : n, gated ? 0 : epilogue, cuda_stream);
            };
            // Both shapes must run without any implicit allocation before we write the first tile.
            dk_cutlass_workspace_probe_begin();
            bool ready = gemm(0, tile) && (n % tile == 0 || gemm(n - n % tile, n % tile));
            if (dk_cutlass_workspace_probe_end() == 0 && ready) {
                for (int first = 0; first < n; first += tile) {
                    int count = std::min<int64_t>(tile, n - first);
                    auto unpack = [&](auto width) {
                        grouped_int8_unpack<decltype(width)::value><<<(count * (k/16) + 255) / 256, 256, 0, cuda_stream>>>(
                            weight + first*k*bits/8, scales + first*k/group_size, lut,
                            reinterpret_cast<int4*>(scratch), count, k, group_size);
                    };
                    if (bits == 6) unpack(std::integral_constant<int, 6>{});
                    else if (bits == 5) unpack(std::integral_constant<int, 5>{});
                    else unpack(std::integral_constant<int, 3>{});
                    if (cudaPeekAtLastError() != cudaSuccess || !gemm(first, count) ||
                        cudaPeekAtLastError() != cudaSuccess) return 0;
                    if (gated) {
                        grouped_segmented_gate<<<(m * count + 255) / 256, 256, 0, cuda_stream>>>(
                            product, gate, segments, output, m, n, first, count);
                        if (cudaPeekAtLastError() != cudaSuccess) return 0;
                    }
                }
                return 2;
            }
        }
    }
#endif
    dim3 grid((n + 63) / 64, (m + 63) / 64);
    auto launch = [&](auto value, auto width) {
        using T = decltype(value);
        w4a8_mma_gemm_kernel<T, decltype(width)::value><<<grid, 128, 0, static_cast<cudaStream_t>(stream)>>>(
            a, rows, weight, scales, channels, lut, bias, static_cast<const T*>(residual),
            gate, segments, static_cast<T*>(out), m, n, k, epilogue, group_size);
    };
    auto run = [&](auto width) {
        if (dtype == 2) launch(__nv_bfloat16{}, width);
        else if (dtype == 1) launch(__half{}, width);
        else if (dtype == 0) launch(float{}, width);
        else return false;
        return cudaPeekAtLastError() == cudaSuccess;
    };
    switch (bits) {
        case 6: return run(std::integral_constant<int, 6>{});
        case 3: return run(std::integral_constant<int, 3>{});
        case 5: return run(std::integral_constant<int, 5>{});
        default: return false;
    }
}

void dk_svd_residual_m1_bf16(
    const void* x_act_bf16,
    const void* down_bf16,
    const void* up_bf16,
    float* mid_f32_scratch,
    void* y_inout_bf16,
    int n,
    int k,
    int r,
    void* stream
) {
    if (n <= 0 || k <= 0 || r <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    svd_down_m1_bf16_kernel<<<static_cast<unsigned int>((r + 7) / 8), 256, 0, cu_s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_act_bf16),
        reinterpret_cast<const __nv_bfloat16*>(down_bf16),
        mid_f32_scratch,
        r,
        k
    );
    svd_up_add_m1_bf16_kernel<<<static_cast<unsigned int>((n + 255) / 256), 256, 0, cu_s>>>(
        mid_f32_scratch,
        reinterpret_cast<const __nv_bfloat16*>(up_bf16),
        reinterpret_cast<__nv_bfloat16*>(y_inout_bf16),
        n,
        r
    );
}

bool dk_fp8_pvskip_attn_bf16(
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
    void* k_fp8_scratch,
    size_t k_fp8_scratch_bytes,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int is_causal,
    float pv_skip_eps,
    uint64_t* skipped_tiles_out,
    uint64_t* total_tiles_out,
    void* stream
) {
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0) return true;
    if ((hq % hkv) != 0 || (head_dim != 64 && head_dim != 128) || k_fp8_scratch == nullptr) return false;

    const int skv_pad64 = ((skv + 63) / 64) * 64;
    const size_t bh_kv = static_cast<size_t>(b) * static_cast<size_t>(hkv);
    const size_t total_k_rows = bh_kv * static_cast<size_t>(skv);
    const size_t align256 = [](size_t x) { return (x + 255u) & ~size_t(255u); }(0);
    (void)align256;
    const size_t k_fp8_bytes = (total_k_rows * static_cast<size_t>(head_dim) + 255u) & ~size_t(255u);
    const size_t k_scale_bytes = (total_k_rows * sizeof(float) + 255u) & ~size_t(255u);
    const size_t vt_fp8_bytes = (bh_kv * static_cast<size_t>(head_dim) * static_cast<size_t>(skv_pad64) + 255u) & ~size_t(255u);
    const size_t v_scale_bytes = (bh_kv * static_cast<size_t>(head_dim) * sizeof(float) + 255u) & ~size_t(255u);
    const size_t v_amax_bytes = (bh_kv * static_cast<size_t>(head_dim) * sizeof(uint32_t) + 255u) & ~size_t(255u);
    const size_t total_need = k_fp8_bytes + k_scale_bytes + vt_fp8_bytes + v_scale_bytes + v_amax_bytes;
    if (k_fp8_scratch_bytes < total_need) {
        if (b > 1) {
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
            uint8_t* ob = reinterpret_cast<uint8_t*>(out);
            for (int bi = 0; bi < b; ++bi) {
                if (!dk_fp8_pvskip_attn_bf16(
                        qb + int64_t(bi) * q_stride_b * 2, q_stride_b, q_stride_s, q_stride_h,
                        kb + int64_t(bi) * k_stride_b * 2, k_stride_b, k_stride_s, k_stride_h,
                        vb + int64_t(bi) * v_stride_b * 2, v_stride_b, v_stride_s, v_stride_h,
                        ob + int64_t(bi) * o_stride_b * 2, o_stride_b, o_stride_s, o_stride_h,
                        k_fp8_scratch, k_fp8_scratch_bytes,
                        1, sq, skv, hq, hkv, head_dim, is_causal, pv_skip_eps,
                        skipped_tiles_out, total_tiles_out, stream)) {
                    return false;
                }
            }
            return true;
        }
        if (hkv > 1) {
            const int ratio = hq / hkv;
            int ch_hkv = hkv / 2;
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
            const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
            const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
            uint8_t* ob = reinterpret_cast<uint8_t*>(out);
            for (int hk0 = 0; hk0 < hkv; hk0 += ch_hkv) {
                int cur_hkv = (hkv - hk0 < ch_hkv) ? (hkv - hk0) : ch_hkv;
                int cur_hq = cur_hkv * ratio;
                int hq0 = hk0 * ratio;
                if (!dk_fp8_pvskip_attn_bf16(
                        qb + int64_t(hq0) * q_stride_h * 2, q_stride_b, q_stride_s, q_stride_h,
                        kb + int64_t(hk0) * k_stride_h * 2, k_stride_b, k_stride_s, k_stride_h,
                        vb + int64_t(hk0) * v_stride_h * 2, v_stride_b, v_stride_s, v_stride_h,
                        ob + int64_t(hq0) * o_stride_h * 2, o_stride_b, o_stride_s, o_stride_h,
                        k_fp8_scratch, k_fp8_scratch_bytes,
                        b, sq, skv, cur_hq, cur_hkv, head_dim, is_causal, pv_skip_eps,
                        skipped_tiles_out, total_tiles_out, stream)) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    static int dev_sm[16] = {0};
    int dev = 0;
    cudaGetDevice(&dev);
    int dslot = dev & 15;
    if (dev_sm[dslot] == 0) {
        int maj = 0, minr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minr, cudaDevAttrComputeCapabilityMinor, dev);
        dev_sm[dslot] = maj * 100 + minr * 10;
    }
    if (dev_sm[dslot] < 890) return false;

    uint8_t* k_fp8_ptr = reinterpret_cast<uint8_t*>(k_fp8_scratch);
    float* k_scale_ptr = reinterpret_cast<float*>(k_fp8_ptr + k_fp8_bytes);
    uint8_t* vt_fp8_ptr = reinterpret_cast<uint8_t*>(k_fp8_ptr + k_fp8_bytes + k_scale_bytes);
    float* v_scale_ptr = reinterpret_cast<float*>(vt_fp8_ptr + vt_fp8_bytes);
    uint32_t* v_amax_ptr = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(v_scale_ptr) + v_scale_bytes);

    const int enable_skip = (pv_skip_eps > 0.0f) ? 1 : 0;
    const float log2_eps = enable_skip ? log2f(pv_skip_eps) : -1e30f;
    const unsigned int k_blocks = static_cast<unsigned int>((total_k_rows + 7u) / 8u);
    dim3 vmax_grid(
        static_cast<unsigned int>((skv + 127) / 128),
        static_cast<unsigned int>((head_dim + 31) / 32),
        static_cast<unsigned int>(bh_kv)
    );
    dim3 vt_grid(
        static_cast<unsigned int>(skv_pad64 / 32),
        static_cast<unsigned int>((head_dim + 31) / 32),
        static_cast<unsigned int>(bh_kv)
    );
    dim3 grid(static_cast<unsigned int>((sq + 63) / 64), static_cast<unsigned int>(hq), static_cast<unsigned int>(b));
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);

    cudaMemsetAsync(v_amax_ptr, 0, bh_kv * static_cast<size_t>(head_dim) * sizeof(uint32_t), cu_s);

    if (head_dim == 64) {
        prequant_k_headmajor_fp8_kernel<64><<<k_blocks, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(k), k_stride_b, k_stride_s, k_stride_h,
            k_fp8_ptr, k_scale_ptr, b, skv, hkv
        );
        vmax_reduce_2d_kernel<64><<<vmax_grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            v_amax_ptr, skv, hkv
        );
        transpose_quant_vt_fp8_kernel<64><<<vt_grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            v_amax_ptr, vt_fp8_ptr, v_scale_ptr, skv, skv_pad64, hkv
        );
        fp8_pvskip_attn_bf16_kernel<64><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(q), q_stride_b, q_stride_s, q_stride_h,
            k_fp8_ptr, k_scale_ptr, vt_fp8_ptr, v_scale_ptr,
            reinterpret_cast<__nv_bfloat16*>(out), o_stride_b, o_stride_s, o_stride_h,
            sq, skv, skv_pad64, hq, hkv, is_causal, log2_eps, enable_skip,
            reinterpret_cast<unsigned long long*>(skipped_tiles_out),
            reinterpret_cast<unsigned long long*>(total_tiles_out)
        );
    } else {
        prequant_k_headmajor_fp8_kernel<128><<<k_blocks, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(k), k_stride_b, k_stride_s, k_stride_h,
            k_fp8_ptr, k_scale_ptr, b, skv, hkv
        );
        vmax_reduce_2d_kernel<128><<<vmax_grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            v_amax_ptr, skv, hkv
        );
        transpose_quant_vt_fp8_kernel<128><<<vt_grid, 256, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(v), v_stride_b, v_stride_s, v_stride_h,
            v_amax_ptr, vt_fp8_ptr, v_scale_ptr, skv, skv_pad64, hkv
        );
        fp8_pvskip_attn_bf16_kernel<128><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(q), q_stride_b, q_stride_s, q_stride_h,
            k_fp8_ptr, k_scale_ptr, vt_fp8_ptr, v_scale_ptr,
            reinterpret_cast<__nv_bfloat16*>(out), o_stride_b, o_stride_s, o_stride_h,
            sq, skv, skv_pad64, hq, hkv, is_causal, log2_eps, enable_skip,
            reinterpret_cast<unsigned long long*>(skipped_tiles_out),
            reinterpret_cast<unsigned long long*>(total_tiles_out)
        );
    }
    return true;
}

void dk_quantize_f32_to_nvfp4_hi_first(
    const float* w_f32,
    float per_tensor_scale,
    uint8_t* q_hi_first_out,
    uint8_t* scale_unsw_out,
    int64_t n,
    int64_t k,
    void* stream
) {
    int64_t total = n * (k >> 4);
    if (total <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    quantize_f32_to_nvfp4_hi_first_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, cu_s>>>(
        w_f32, per_tensor_scale, q_hi_first_out, scale_unsw_out, n, k
    );
}

bool dk_nvfp4_w4a16_mma_gemm(
    const void* a,
    const uint8_t* b_fp4,
    const uint8_t* sfb,
    const float* w_scale2,
    const float* bias_f32,
    void* out,
    int dtype_code,
    int64_t m,
    int64_t n,
    int64_t k,
    void* stream
) {
    if ((k & 15) != 0) return false;
    if (m <= 0 || n <= 0 || k <= 0) return true;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (m <= 16) {
        dim3 grid_m16(static_cast<unsigned int>((n + 127) / 128), 1);
        if (dtype_code == 2) {
            nvfp4_w4a16_m16_mma_gemm_kernel<__nv_bfloat16><<<grid_m16, 128, 0, cu_s>>>(
                reinterpret_cast<const __nv_bfloat16*>(a), b_fp4, sfb, w_scale2, bias_f32,
                reinterpret_cast<__nv_bfloat16*>(out), m, n, k
            );
            return true;
        } else if (dtype_code == 1) {
            nvfp4_w4a16_m16_mma_gemm_kernel<__half><<<grid_m16, 128, 0, cu_s>>>(
                reinterpret_cast<const __half*>(a), b_fp4, sfb, w_scale2, bias_f32,
                reinterpret_cast<__half*>(out), m, n, k
            );
            return true;
        }
        return false;
    }
    dim3 grid(static_cast<unsigned int>((n + 63) / 64), static_cast<unsigned int>((m + 63) / 64));
    if (dtype_code == 2) {
        nvfp4_w4a16_mma_gemm_kernel<__nv_bfloat16><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(a), b_fp4, sfb, w_scale2, bias_f32,
            reinterpret_cast<__nv_bfloat16*>(out), m, n, k
        );
        return true;
    } else if (dtype_code == 1) {
        nvfp4_w4a16_mma_gemm_kernel<__half><<<grid, 128, 0, cu_s>>>(
            reinterpret_cast<const __half*>(a), b_fp4, sfb, w_scale2, bias_f32,
            reinterpret_cast<__half*>(out), m, n, k
        );
        return true;
    }
    return false;
}

} // extern "C"

namespace {

struct PddWeights8 {
    float w[8];
};

__global__ void pdd_head_combine_f32_kernel(
    const float* __restrict__ raw_pdd,
    float* __restrict__ out_f32,
    int64_t rows,
    int pdd_steps,
    int patch_dim,
    PddWeights8 pw
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t total = rows * patch_dim;
    if (idx >= total) return;
    int64_t r = idx / patch_dim;
    int d = static_cast<int>(idx - r * patch_dim);
    const float* row_base = raw_pdd + r * static_cast<int64_t>(pdd_steps) * patch_dim + d;
    float acc = 0.0f;
    for (int k = 0; k < pdd_steps && k < 8; ++k) {
        acc += pw.w[k] * row_base[k * patch_dim];
    }
    out_f32[idx] = acc;
}

} // namespace

extern "C" void dk_pdd_head_combine_f32(
    const float* raw_pdd,
    float* out_f32,
    int64_t rows,
    int pdd_steps,
    int patch_dim,
    const float* host_weights8,
    void* stream
) {
    int64_t total = rows * patch_dim;
    if (total <= 0) return;
    PddWeights8 pw{};
    for (int i = 0; i < 8; ++i) {
        pw.w[i] = host_weights8 ? host_weights8[i] : (i == 0 ? 1.0f : 0.0f);
    }
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    pdd_head_combine_f32_kernel<<<static_cast<unsigned int>((total + 255) / 256), 256, 0, cu_s>>>(
        raw_pdd, out_f32, rows, pdd_steps, patch_dim, pw
    );
}

extern "C" {
void dk_quantize_f32_to_w4a8_convrot256(
    const float* w_f32,
    const float* codebook16,
    uint8_t* q_w4_out,
    uint8_t* s_rel_e4m3_out,
    float* s_channel_out,
    float* w_rot_scratch,
    int64_t n,
    int64_t k,
    void* stream
) {
    if (n <= 0 || k <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    quantize_f32_to_w4a8_convrot256_kernel<<<static_cast<unsigned int>(n), 256, 0, cu_s>>>(
        w_f32, codebook16, q_w4_out, s_rel_e4m3_out, s_channel_out, w_rot_scratch, n, k
    );
}

} // extern "C"

// ============================================================================
// MXFP8 (block-32 E8M0) & GGUF (Q8_0, Q4_0, Q4_1, Q5_0, Q5_1, Q4_K, Q5_K, Q6_K)
// L2-Tiled Dequantizers and Fused M=1 GEMV Kernels
// ============================================================================
namespace {

__device__ __forceinline__ float e8m0_byte_to_f32(uint8_t e) {
    return (e == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float half_le_bytes_to_f32(uint8_t b0, uint8_t b1) {
    uint16_t bits = static_cast<uint16_t>(b0) | (static_cast<uint16_t>(b1) << 8);
    __half h = *reinterpret_cast<const __half*>(&bits);
    return __half2float(h);
}

template <typename OutT>
__global__ void __launch_bounds__(256) mxfp8_dequant_tile_vec16_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_e8m0, // [N_total, K / 32] unswizzled row-major
    OutT* __restrict__ out_tile,
    int64_t row_offset,
    int64_t row_count,
    int64_t k
) {
    const int64_t vecs_per_row = k >> 4;
    const int64_t total_vecs = row_count * vecs_per_row;
    const int64_t vidx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (vidx >= total_vecs) return;

    const int64_t r_local = vidx / vecs_per_row;
    const int64_t vi = vidx - r_local * vecs_per_row;
    const int64_t r_global = row_offset + r_local;
    const int64_t k_blks = k >> 5;
    const float sc = e8m0_byte_to_f32(scale_e8m0[r_global * k_blks + (vi >> 1)]);

    const uint4 w16 = reinterpret_cast<const uint4*>(w_e4m3 + r_global * k)[vi];
    const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w16);
    OutT out16[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        out16[i] = from_f32_q4<OutT>(ue4m3_byte_to_f32(wb[i]) * sc);
    }
    uint4* dst_vec = reinterpret_cast<uint4*>(out_tile + (vidx << 4));
    dst_vec[0] = reinterpret_cast<const uint4*>(out16)[0];
    dst_vec[1] = reinterpret_cast<const uint4*>(out16)[1];
}

template <typename OutT>
__global__ void __launch_bounds__(256) mxfp8_dequant_tile_scalar_kernel(
    const uint8_t* __restrict__ w_e4m3,
    const uint8_t* __restrict__ scale_e8m0,
    OutT* __restrict__ out_tile,
    int64_t row_offset,
    int64_t row_count,
    int64_t k
) {
    const int64_t total = row_count * k;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int64_t r_local = idx / k;
    const int64_t c = idx - r_local * k;
    const int64_t r_global = row_offset + r_local;
    const float sc = e8m0_byte_to_f32(scale_e8m0[r_global * (k >> 5) + (c >> 5)]);
    out_tile[idx] = from_f32_q4<OutT>(ue4m3_byte_to_f32(w_e4m3[r_global * k + c]) * sc);
}

template <int ACT_MODE>
__global__ void __launch_bounds__(256) mxfp8_gemv_fused_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const uint8_t* __restrict__ w_e4m3,     // [N, K]
    const uint8_t* __restrict__ scale_e8m0, // [N, K / 32]
    const __nv_bfloat16* __restrict__ bias,
    const __nv_bfloat16* __restrict__ residual,
    __nv_bfloat16* __restrict__ out,
    int N,
    int K
) {
    extern __shared__ __nv_bfloat16 s_x_mxfp8[];
    __shared__ float s_red[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += 256) {
            float v = __bfloat162float(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        __syncthreads();
        const float rstd = s_red[0];
        for (int c = tid; c < K; c += 256) {
            float v = __bfloat162float(x[c]) * rstd;
            float wv = rms_w ? __bfloat162float(rms_w[c]) : 1.0f;
            s_x_mxfp8[c] = __float2bfloat16(__bfloat162float(__float2bfloat16(v)) * wv);
        }
    } else if constexpr (ACT_MODE == 1) {
        for (int c = tid; c < K; c += 256) {
            float g = __bfloat162float(x[c]);
            float u = __bfloat162float(x[K + c]);
            float sg = __bfloat162float(__float2bfloat16(silu_q4(g)));
            s_x_mxfp8[c] = __float2bfloat16(sg * u);
        }
    } else if constexpr (ACT_MODE == 3) {
        for (int c = tid; c < K; c += 256) {
            s_x_mxfp8[c] = __float2bfloat16(gelu_tanh_q4(__bfloat162float(x[c])));
        }
    } else {
        for (int c = tid; c < K; c += 256) {
            s_x_mxfp8[c] = x[c];
        }
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const uint8_t* w_row = w_e4m3 + static_cast<int64_t>(n) * K;
    const uint8_t* sc_row = scale_e8m0 + static_cast<int64_t>(n) * (K >> 5);
    float acc = 0.0f;
    if ((K & 15) == 0 && ((reinterpret_cast<uintptr_t>(w_row) & 15) == 0)) {
        const int n_vec = K >> 4;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        for (int vi = lane; vi < n_vec; vi += 32) {
            uint4 w16 = w_vec[vi];
            const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w16);
            const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(s_x_mxfp8 + (vi << 4));
            float sub = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                sub = fmaf(ue4m3_byte_to_f32(wb[2 * j]), xf.x, sub);
                sub = fmaf(ue4m3_byte_to_f32(wb[2 * j + 1]), xf.y, sub);
            }
            acc = fmaf(sub, e8m0_byte_to_f32(sc_row[vi >> 1]), acc);
        }
    } else {
        for (int c = lane; c < K; c += 32) {
            float sc = e8m0_byte_to_f32(sc_row[c >> 5]);
            acc = fmaf(ue4m3_byte_to_f32(w_row[c]) * sc, __bfloat162float(s_x_mxfp8[c]), acc);
        }
    }
    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) {
        if (bias) acc += __bfloat162float(bias[n]);
        if (residual) acc += __bfloat162float(residual[n]);
        out[n] = __float2bfloat16(acc);
    }
}

__device__ __forceinline__ int iq4nl_val_dev(uint32_t idx) {
    // kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
    constexpr int8_t kTab[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };
    return static_cast<int>(kTab[idx & 15u]);
}

// Codebooks of the GGUF types IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, from
// ggml's `ggml-common.h` (llama.cpp c4b6890, MIT License, Copyright (c) 2023-2026 The ggml
// authors). Byte `j` of an entry, counting from the low byte, is element `j` of its group.

// IQ2_XXS: eight magnitudes, a byte each, for an 8-bit index.
static __device__ const uint64_t iq2xxs_grid_dev[256] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b2b08ull, 0x08080808082b2b2bull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x0808080819190808ull, 0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b082b2bull,
    0x080808082b2b082bull, 0x0808081908080819ull, 0x0808081908081908ull, 0x0808081908190808ull,
    0x0808081908191919ull, 0x0808081919080808ull, 0x080808192b081908ull, 0x080808192b192b08ull,
    0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b082b082bull, 0x0808082b2b08082bull,
    0x0808190808080819ull, 0x0808190808081908ull, 0x0808190808190808ull, 0x08081908082b0819ull,
    0x08081908082b1908ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819082b08ull,
    0x08081908192b0808ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull,
    0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull, 0x0808191908082b08ull,
    0x08081919082b0808ull, 0x080819191908192bull, 0x08081919192b2b19ull, 0x080819192b080808ull,
    0x080819192b190819ull, 0x0808192b08082b19ull, 0x0808192b08190808ull, 0x0808192b19080808ull,
    0x0808192b2b081908ull, 0x0808192b2b2b1908ull, 0x08082b0808080808ull, 0x08082b0808081919ull,
    0x08082b0808082b08ull, 0x08082b0808191908ull, 0x08082b08082b2b08ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b082b082b08ull,
    0x08082b1908081908ull, 0x08082b1919080808ull, 0x08082b2b0808082bull, 0x08082b2b08191908ull,
    0x0819080808080819ull, 0x0819080808081908ull, 0x0819080808190808ull, 0x08190808082b0819ull,
    0x0819080819080808ull, 0x08190808192b0808ull, 0x081908082b081908ull, 0x081908082b190808ull,
    0x081908082b191919ull, 0x0819081908080808ull, 0x0819081908082b08ull, 0x08190819082b0808ull,
    0x0819081919190808ull, 0x0819081919192b2bull, 0x081908192b080808ull, 0x0819082b082b1908ull,
    0x0819082b19081919ull, 0x0819190808080808ull, 0x0819190808082b08ull, 0x08191908082b0808ull,
    0x08191908082b1919ull, 0x0819190819082b19ull, 0x081919082b080808ull, 0x0819191908192b08ull,
    0x08191919192b082bull, 0x0819192b08080808ull, 0x0819192b0819192bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull, 0x08192b0819080808ull, 0x08192b082b080819ull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b192b2b0808ull, 0x08192b2b19190819ull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808082b2bull, 0x082b080819081908ull,
    0x082b0808192b0819ull, 0x082b08082b080808ull, 0x082b08082b08082bull, 0x082b0819082b2b19ull,
    0x082b081919082b08ull, 0x082b082b08080808ull, 0x082b082b0808082bull, 0x082b190808080819ull,
    0x082b190808081908ull, 0x082b190808190808ull, 0x082b190819080808ull, 0x082b19081919192bull,
    0x082b191908080808ull, 0x082b191919080819ull, 0x082b1919192b1908ull, 0x082b192b2b190808ull,
    0x082b2b0808082b08ull, 0x082b2b08082b0808ull, 0x082b2b082b191908ull, 0x082b2b2b19081908ull,
    0x1908080808080819ull, 0x1908080808081908ull, 0x1908080808190808ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x1908080819080808ull, 0x1908080819082b08ull,
    0x190808081919192bull, 0x19080808192b0808ull, 0x190808082b080819ull, 0x190808082b081908ull,
    0x190808082b190808ull, 0x1908081908080808ull, 0x19080819082b0808ull, 0x19080819192b0819ull,
    0x190808192b080808ull, 0x190808192b081919ull, 0x1908082b08080819ull, 0x1908082b08190808ull,
    0x1908082b19082b08ull, 0x1908082b1919192bull, 0x1908082b192b2b08ull, 0x1908190808080808ull,
    0x1908190808082b08ull, 0x19081908082b0808ull, 0x190819082b080808ull, 0x190819082b192b19ull,
    0x190819190819082bull, 0x19081919082b1908ull, 0x1908192b08080808ull, 0x19082b0808080819ull,
    0x19082b0808081908ull, 0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull,
    0x19082b1908080808ull, 0x19082b1919192b08ull, 0x19082b19192b0819ull, 0x19082b192b08082bull,
    0x19082b2b19081919ull, 0x19082b2b2b190808ull, 0x1919080808080808ull, 0x1919080808082b08ull,
    0x1919080808190819ull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x191908082b080808ull,
    0x191908082b082b08ull, 0x1919081908081908ull, 0x191908191908082bull, 0x191908192b2b1908ull,
    0x1919082b2b190819ull, 0x191919082b190808ull, 0x191919082b19082bull, 0x1919191908082b2bull,
    0x1919192b08080819ull, 0x1919192b19191908ull, 0x19192b0808080808ull, 0x19192b0808190819ull,
    0x19192b0808192b19ull, 0x19192b08192b1908ull, 0x19192b1919080808ull, 0x19192b2b08082b08ull,
    0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull, 0x192b0808192b2b08ull,
    0x192b081908080808ull, 0x192b081919191919ull, 0x192b082b08192b08ull, 0x192b082b192b0808ull,
    0x192b190808080808ull, 0x192b190808081919ull, 0x192b191908190808ull, 0x192b19190819082bull,
    0x192b19192b081908ull, 0x192b2b081908082bull, 0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808082b2bull, 0x2b08080819080819ull, 0x2b0808082b08082bull, 0x2b08081908081908ull,
    0x2b08081908192b08ull, 0x2b08081919080808ull, 0x2b08082b08190819ull, 0x2b08190808080819ull,
    0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b08191908080808ull, 0x2b0819191908192bull, 0x2b0819192b191908ull,
    0x2b08192b08082b19ull, 0x2b08192b19080808ull, 0x2b08192b192b0808ull, 0x2b082b080808082bull,
    0x2b082b1908081908ull, 0x2b082b2b08190819ull, 0x2b19080808081908ull, 0x2b19080808190808ull,
    0x2b190808082b1908ull, 0x2b19080819080808ull, 0x2b1908082b2b0819ull, 0x2b1908190819192bull,
    0x2b1908192b080808ull, 0x2b19082b19081919ull, 0x2b19190808080808ull, 0x2b191908082b082bull,
    0x2b19190819081908ull, 0x2b19191919190819ull, 0x2b192b082b080819ull, 0x2b192b19082b0808ull,
    0x2b2b08080808082bull, 0x2b2b080819190808ull, 0x2b2b08082b081919ull, 0x2b2b081908082b19ull,
    0x2b2b082b08080808ull, 0x2b2b190808192b08ull, 0x2b2b2b0819190808ull, 0x2b2b2b1908081908ull,
};

// IQ2_XS: eight magnitudes, a byte each, for a 9-bit index.
static __device__ const uint64_t iq2xs_grid_dev[512] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x080808082b080808ull,
    0x080808082b08082bull, 0x080808082b081919ull, 0x080808082b082b08ull, 0x080808082b190819ull,
    0x080808082b191908ull, 0x080808082b192b19ull, 0x080808082b2b0808ull, 0x0808081908080819ull,
    0x0808081908081908ull, 0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull,
    0x080808190819082bull, 0x0808081908191919ull, 0x0808081908192b08ull, 0x0808081908192b2bull,
    0x08080819082b0819ull, 0x08080819082b1908ull, 0x0808081919080808ull, 0x080808191908082bull,
    0x0808081919081919ull, 0x0808081919082b08ull, 0x0808081919190819ull, 0x0808081919191908ull,
    0x08080819192b0808ull, 0x08080819192b2b08ull, 0x080808192b080819ull, 0x080808192b081908ull,
    0x080808192b190808ull, 0x0808082b08080808ull, 0x0808082b0808082bull, 0x0808082b08081919ull,
    0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull, 0x0808082b082b0808ull,
    0x0808082b19080819ull, 0x0808082b19081908ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b082b2bull, 0x0808190808080819ull, 0x0808190808081908ull,
    0x080819080808192bull, 0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull,
    0x0808190808191919ull, 0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull,
    0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull, 0x0808190819082b08ull,
    0x0808190819190819ull, 0x0808190819191908ull, 0x080819081919192bull, 0x08081908192b0808ull,
    0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b190808ull, 0x0808191908080808ull,
    0x080819190808082bull, 0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x08081919082b0808ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x0808191919190808ull, 0x08081919192b0819ull, 0x080819192b080808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b08190808ull, 0x0808192b082b192bull, 0x0808192b19080808ull,
    0x0808192b1908082bull, 0x0808192b2b081908ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808082b2bull, 0x08082b0808190819ull,
    0x08082b0808191908ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull, 0x08082b0819192b08ull, 0x08082b082b080808ull,
    0x08082b082b2b0808ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull, 0x08082b1908081908ull,
    0x08082b1908190808ull, 0x08082b1919080808ull, 0x08082b192b080819ull, 0x08082b192b082b19ull,
    0x08082b2b08080808ull, 0x08082b2b082b0808ull, 0x08082b2b082b2b08ull, 0x08082b2b2b19192bull,
    0x08082b2b2b2b0808ull, 0x0819080808080819ull, 0x0819080808081908ull, 0x081908080808192bull,
    0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull, 0x0819080808191919ull,
    0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull, 0x0819080819080808ull,
    0x081908081908082bull, 0x0819080819081919ull, 0x0819080819082b08ull, 0x0819080819190819ull,
    0x0819080819191908ull, 0x08190808192b0808ull, 0x08190808192b2b2bull, 0x081908082b080819ull,
    0x081908082b081908ull, 0x081908082b190808ull, 0x0819081908080808ull, 0x081908190808082bull,
    0x0819081908081919ull, 0x0819081908082b08ull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x08190819082b0808ull, 0x0819081919080819ull, 0x0819081919081908ull, 0x0819081919190808ull,
    0x081908192b080808ull, 0x081908192b191908ull, 0x081908192b19192bull, 0x0819082b08080819ull,
    0x0819082b08081908ull, 0x0819082b0808192bull, 0x0819082b08190808ull, 0x0819082b19080808ull,
    0x0819082b192b0808ull, 0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull,
    0x0819190808082b08ull, 0x0819190808190819ull, 0x0819190808191908ull, 0x08191908082b0808ull,
    0x0819190819080819ull, 0x0819190819081908ull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x0819191908080819ull, 0x0819191908081908ull,
    0x0819191908190808ull, 0x0819191919080808ull, 0x0819192b08080808ull, 0x0819192b08191908ull,
    0x0819192b19082b19ull, 0x08192b0808080819ull, 0x08192b0808081908ull, 0x08192b0808190808ull,
    0x08192b080819082bull, 0x08192b0819080808ull, 0x08192b0819191908ull, 0x08192b082b08192bull,
    0x08192b1908080808ull, 0x08192b1908081919ull, 0x08192b19192b192bull, 0x08192b2b19190819ull,
    0x08192b2b2b2b2b19ull, 0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull,
    0x082b080808082b08ull, 0x082b080808082b2bull, 0x082b080808190819ull, 0x082b080808191908ull,
    0x082b0808082b0808ull, 0x082b080819080819ull, 0x082b080819081908ull, 0x082b080819190808ull,
    0x082b08082b080808ull, 0x082b08082b2b0808ull, 0x082b081908080819ull, 0x082b081908081908ull,
    0x082b081908190808ull, 0x082b081919080808ull, 0x082b081919082b08ull, 0x082b0819192b1919ull,
    0x082b082b08080808ull, 0x082b082b082b082bull, 0x082b082b2b080808ull, 0x082b082b2b2b2b08ull,
    0x082b190808080819ull, 0x082b190808081908ull, 0x082b190808190808ull, 0x082b1908082b2b19ull,
    0x082b190819080808ull, 0x082b191908080808ull, 0x082b191919080819ull, 0x082b19191919082bull,
    0x082b19192b192b19ull, 0x082b192b08080819ull, 0x082b192b08192b2bull, 0x082b192b2b2b192bull,
    0x082b2b0808080808ull, 0x082b2b0808082b08ull, 0x082b2b0808082b2bull, 0x082b2b08082b0808ull,
    0x082b2b0819191919ull, 0x082b2b082b082b08ull, 0x082b2b082b2b082bull, 0x082b2b19192b2b08ull,
    0x082b2b192b190808ull, 0x082b2b2b08082b08ull, 0x082b2b2b082b0808ull, 0x082b2b2b2b08082bull,
    0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull, 0x1908080808081908ull,
    0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull, 0x190808080819082bull,
    0x1908080808191919ull, 0x1908080808192b08ull, 0x19080808082b0819ull, 0x19080808082b1908ull,
    0x1908080819080808ull, 0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull,
    0x1908080819082b2bull, 0x1908080819190819ull, 0x1908080819191908ull, 0x19080808192b0808ull,
    0x19080808192b1919ull, 0x190808082b080819ull, 0x190808082b081908ull, 0x190808082b190808ull,
    0x1908081908080808ull, 0x190808190808082bull, 0x1908081908081919ull, 0x1908081908082b08ull,
    0x1908081908190819ull, 0x1908081908191908ull, 0x19080819082b0808ull, 0x1908081919080819ull,
    0x1908081919081908ull, 0x1908081919190808ull, 0x190808192b080808ull, 0x190808192b081919ull,
    0x190808192b2b082bull, 0x1908082b08080819ull, 0x1908082b08081908ull, 0x1908082b08190808ull,
    0x1908082b0819082bull, 0x1908082b082b2b19ull, 0x1908082b19080808ull, 0x1908190808080808ull,
    0x190819080808082bull, 0x1908190808081919ull, 0x1908190808082b08ull, 0x1908190808190819ull,
    0x1908190808191908ull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x1908190819080819ull,
    0x1908190819081908ull, 0x1908190819190808ull, 0x190819082b080808ull, 0x190819082b191908ull,
    0x1908191908080819ull, 0x1908191908081908ull, 0x1908191908190808ull, 0x19081919082b1908ull,
    0x1908191919080808ull, 0x190819192b192b2bull, 0x1908192b08080808ull, 0x1908192b08082b2bull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x19082b0808080819ull, 0x19082b0808081908ull,
    0x19082b0808190808ull, 0x19082b0819080808ull, 0x19082b0819081919ull, 0x19082b0819191908ull,
    0x19082b08192b082bull, 0x19082b1908080808ull, 0x19082b1908190819ull, 0x19082b1919081908ull,
    0x19082b1919190808ull, 0x19082b19192b2b19ull, 0x19082b2b08081908ull, 0x1919080808080808ull,
    0x191908080808082bull, 0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull,
    0x1919080808191908ull, 0x19190808082b0808ull, 0x19190808082b2b08ull, 0x1919080819080819ull,
    0x1919080819081908ull, 0x1919080819190808ull, 0x191908082b080808ull, 0x1919081908080819ull,
    0x1919081908081908ull, 0x1919081908190808ull, 0x1919081908191919ull, 0x1919081919080808ull,
    0x191908191908082bull, 0x1919082b08080808ull, 0x1919082b19081908ull, 0x1919082b2b2b2b2bull,
    0x1919190808080819ull, 0x1919190808081908ull, 0x1919190808190808ull, 0x19191908082b0819ull,
    0x1919190819080808ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b2b0819ull,
    0x1919191908080808ull, 0x1919191908082b08ull, 0x191919192b080808ull, 0x191919192b082b08ull,
    0x1919192b082b0819ull, 0x1919192b192b2b08ull, 0x1919192b2b2b0819ull, 0x19192b0808080808ull,
    0x19192b0808191908ull, 0x19192b0819080819ull, 0x19192b0819190808ull, 0x19192b082b192b19ull,
    0x19192b1908192b2bull, 0x19192b1919080808ull, 0x19192b191908082bull, 0x19192b2b2b081919ull,
    0x192b080808080819ull, 0x192b080808081908ull, 0x192b080808190808ull, 0x192b080819080808ull,
    0x192b080819191908ull, 0x192b0808192b082bull, 0x192b08082b08192bull, 0x192b08082b2b2b19ull,
    0x192b081908080808ull, 0x192b082b082b1908ull, 0x192b082b19082b2bull, 0x192b082b2b19082bull,
    0x192b190808080808ull, 0x192b19080819192bull, 0x192b191908190808ull, 0x192b191919080808ull,
    0x192b191919081919ull, 0x192b19192b2b1908ull, 0x192b2b0808080819ull, 0x192b2b08192b2b2bull,
    0x192b2b19082b1919ull, 0x192b2b2b0808192bull, 0x192b2b2b19191908ull, 0x192b2b2b192b082bull,
    0x2b08080808080808ull, 0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull,
    0x2b08080808190819ull, 0x2b08080808191908ull, 0x2b080808082b0808ull, 0x2b080808082b2b2bull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808082b080808ull,
    0x2b0808082b08082bull, 0x2b0808082b2b2b08ull, 0x2b0808082b2b2b2bull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b0808190808192bull, 0x2b08081908190808ull, 0x2b08081919080808ull,
    0x2b08081919190819ull, 0x2b08081919192b19ull, 0x2b08082b08080808ull, 0x2b08082b082b0808ull,
    0x2b08082b2b080808ull, 0x2b08082b2b08082bull, 0x2b08082b2b2b0808ull, 0x2b08082b2b2b2b08ull,
    0x2b08190808080819ull, 0x2b08190808081908ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190819080808ull, 0x2b081908192b0808ull, 0x2b0819082b082b19ull,
    0x2b08191908080808ull, 0x2b08191919081908ull, 0x2b0819192b2b1919ull, 0x2b08192b08192b08ull,
    0x2b08192b192b2b2bull, 0x2b082b0808080808ull, 0x2b082b0808082b08ull, 0x2b082b08082b1919ull,
    0x2b082b0819192b2bull, 0x2b082b082b080808ull, 0x2b082b082b08082bull, 0x2b082b082b2b2b08ull,
    0x2b082b190808192bull, 0x2b082b2b082b082bull, 0x2b082b2b2b080808ull, 0x2b082b2b2b082b08ull,
    0x2b082b2b2b19192bull, 0x2b082b2b2b2b2b08ull, 0x2b19080808080819ull, 0x2b19080808081908ull,
    0x2b19080808190808ull, 0x2b19080819080808ull, 0x2b1908081919192bull, 0x2b1908082b081908ull,
    0x2b19081908080808ull, 0x2b190819082b082bull, 0x2b190819192b1908ull, 0x2b19082b1919192bull,
    0x2b19082b2b082b19ull, 0x2b19190808080808ull, 0x2b19190808081919ull, 0x2b19190819081908ull,
    0x2b19190819190808ull, 0x2b19190819192b08ull, 0x2b191919082b2b19ull, 0x2b1919192b190808ull,
    0x2b1919192b19082bull, 0x2b19192b19080819ull, 0x2b192b0819190819ull, 0x2b192b082b2b192bull,
    0x2b192b1919082b19ull, 0x2b192b2b08191919ull, 0x2b192b2b192b0808ull, 0x2b2b080808080808ull,
    0x2b2b08080808082bull, 0x2b2b080808082b08ull, 0x2b2b080808082b2bull, 0x2b2b0808082b0808ull,
    0x2b2b0808082b2b2bull, 0x2b2b08082b2b0808ull, 0x2b2b081919190819ull, 0x2b2b081919192b19ull,
    0x2b2b08192b2b192bull, 0x2b2b082b08080808ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b08ull,
    0x2b2b082b082b2b2bull, 0x2b2b082b2b080808ull, 0x2b2b082b2b2b0808ull, 0x2b2b190819080808ull,
    0x2b2b19082b191919ull, 0x2b2b192b192b1919ull, 0x2b2b192b2b192b08ull, 0x2b2b2b0808082b2bull,
    0x2b2b2b08082b0808ull, 0x2b2b2b08082b082bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b0808ull,
    0x2b2b2b082b2b2b08ull, 0x2b2b2b1908081908ull, 0x2b2b2b192b081908ull, 0x2b2b2b192b08192bull,
    0x2b2b2b2b082b2b08ull, 0x2b2b2b2b082b2b2bull, 0x2b2b2b2b2b190819ull, 0x2b2b2b2b2b2b2b2bull,
};

// IQ2_S: eight magnitudes, a byte each, for a 10-bit index.
static __device__ const uint64_t iq2s_grid_dev[1024] = {
    0x0808080808080808ull, 0x080808080808082bull, 0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull, 0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull, 0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull, 0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull, 0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull, 0x08080808192b1908ull, 0x08080808192b192bull,
    0x08080808192b2b19ull, 0x080808082b080808ull, 0x080808082b08082bull, 0x080808082b081919ull,
    0x080808082b082b08ull, 0x080808082b190819ull, 0x080808082b191908ull, 0x080808082b2b0808ull,
    0x080808082b2b1919ull, 0x080808082b2b2b2bull, 0x0808081908080819ull, 0x0808081908081908ull,
    0x080808190808192bull, 0x0808081908082b19ull, 0x0808081908190808ull, 0x080808190819082bull,
    0x0808081908191919ull, 0x0808081908192b08ull, 0x08080819082b0819ull, 0x08080819082b1908ull,
    0x0808081919080808ull, 0x080808191908082bull, 0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull, 0x080808191919192bull, 0x0808081919192b19ull,
    0x08080819192b0808ull, 0x08080819192b1919ull, 0x08080819192b2b08ull, 0x080808192b080819ull,
    0x080808192b081908ull, 0x080808192b190808ull, 0x080808192b19082bull, 0x080808192b191919ull,
    0x080808192b2b0819ull, 0x080808192b2b1908ull, 0x0808082b08080808ull, 0x0808082b0808082bull,
    0x0808082b08081919ull, 0x0808082b08082b08ull, 0x0808082b08190819ull, 0x0808082b08191908ull,
    0x0808082b082b0808ull, 0x0808082b082b2b2bull, 0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b1908192bull, 0x0808082b19082b19ull, 0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b081919ull, 0x0808082b2b082b2bull, 0x0808082b2b191908ull,
    0x0808082b2b2b082bull, 0x0808190808080819ull, 0x0808190808081908ull, 0x080819080808192bull,
    0x0808190808082b19ull, 0x0808190808190808ull, 0x080819080819082bull, 0x0808190808191919ull,
    0x0808190808192b08ull, 0x08081908082b0819ull, 0x08081908082b1908ull, 0x08081908082b192bull,
    0x08081908082b2b19ull, 0x0808190819080808ull, 0x080819081908082bull, 0x0808190819081919ull,
    0x0808190819082b08ull, 0x0808190819082b2bull, 0x0808190819190819ull, 0x0808190819191908ull,
    0x080819081919192bull, 0x0808190819192b19ull, 0x08081908192b0808ull, 0x08081908192b082bull,
    0x08081908192b1919ull, 0x080819082b080819ull, 0x080819082b081908ull, 0x080819082b08192bull,
    0x080819082b082b19ull, 0x080819082b190808ull, 0x080819082b191919ull, 0x080819082b192b08ull,
    0x080819082b2b0819ull, 0x080819082b2b1908ull, 0x0808191908080808ull, 0x080819190808082bull,
    0x0808191908081919ull, 0x0808191908082b08ull, 0x0808191908082b2bull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x080819190819192bull, 0x0808191908192b19ull, 0x08081919082b0808ull,
    0x08081919082b1919ull, 0x08081919082b2b08ull, 0x0808191919080819ull, 0x0808191919081908ull,
    0x080819191908192bull, 0x0808191919082b19ull, 0x0808191919190808ull, 0x080819191919082bull,
    0x0808191919191919ull, 0x0808191919192b08ull, 0x08081919192b0819ull, 0x08081919192b1908ull,
    0x080819192b080808ull, 0x080819192b08082bull, 0x080819192b081919ull, 0x080819192b082b08ull,
    0x080819192b190819ull, 0x080819192b191908ull, 0x080819192b2b0808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b0808192bull, 0x0808192b08082b19ull, 0x0808192b08190808ull,
    0x0808192b08191919ull, 0x0808192b19080808ull, 0x0808192b19081919ull, 0x0808192b19082b08ull,
    0x0808192b19190819ull, 0x0808192b19191908ull, 0x0808192b192b0808ull, 0x0808192b2b080819ull,
    0x0808192b2b081908ull, 0x0808192b2b190808ull, 0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull, 0x08082b0808190819ull, 0x08082b0808191908ull,
    0x08082b080819192bull, 0x08082b0808192b19ull, 0x08082b08082b0808ull, 0x08082b08082b1919ull,
    0x08082b08082b2b2bull, 0x08082b0819080819ull, 0x08082b0819081908ull, 0x08082b081908192bull,
    0x08082b0819082b19ull, 0x08082b0819190808ull, 0x08082b081919082bull, 0x08082b0819191919ull,
    0x08082b0819192b08ull, 0x08082b08192b0819ull, 0x08082b08192b1908ull, 0x08082b082b080808ull,
    0x08082b082b081919ull, 0x08082b082b191908ull, 0x08082b082b2b2b2bull, 0x08082b1908080819ull,
    0x08082b1908081908ull, 0x08082b1908190808ull, 0x08082b190819082bull, 0x08082b1908191919ull,
    0x08082b1908192b08ull, 0x08082b19082b0819ull, 0x08082b1919080808ull, 0x08082b1919081919ull,
    0x08082b1919082b08ull, 0x08082b1919190819ull, 0x08082b1919191908ull, 0x08082b19192b0808ull,
    0x08082b192b080819ull, 0x08082b192b190808ull, 0x08082b2b08080808ull, 0x08082b2b08190819ull,
    0x08082b2b08191908ull, 0x08082b2b082b082bull, 0x08082b2b082b2b08ull, 0x08082b2b082b2b2bull,
    0x08082b2b19190808ull, 0x08082b2b2b192b19ull, 0x0819080808080819ull, 0x0819080808081908ull,
    0x081908080808192bull, 0x0819080808082b19ull, 0x0819080808190808ull, 0x081908080819082bull,
    0x0819080808191919ull, 0x0819080808192b08ull, 0x08190808082b0819ull, 0x08190808082b1908ull,
    0x08190808082b192bull, 0x0819080819080808ull, 0x081908081908082bull, 0x0819080819081919ull,
    0x0819080819082b08ull, 0x0819080819190819ull, 0x0819080819191908ull, 0x081908081919192bull,
    0x0819080819192b19ull, 0x08190808192b0808ull, 0x08190808192b082bull, 0x08190808192b1919ull,
    0x08190808192b2b08ull, 0x081908082b080819ull, 0x081908082b081908ull, 0x081908082b08192bull,
    0x081908082b190808ull, 0x081908082b191919ull, 0x081908082b192b08ull, 0x081908082b2b0819ull,
    0x081908082b2b1908ull, 0x0819081908080808ull, 0x081908190808082bull, 0x0819081908081919ull,
    0x0819081908082b08ull, 0x0819081908082b2bull, 0x0819081908190819ull, 0x0819081908191908ull,
    0x081908190819192bull, 0x0819081908192b19ull, 0x08190819082b0808ull, 0x08190819082b082bull,
    0x08190819082b1919ull, 0x08190819082b2b08ull, 0x0819081919080819ull, 0x0819081919081908ull,
    0x081908191908192bull, 0x0819081919082b19ull, 0x0819081919190808ull, 0x081908191919082bull,
    0x0819081919191919ull, 0x0819081919192b08ull, 0x08190819192b0819ull, 0x08190819192b1908ull,
    0x081908192b080808ull, 0x081908192b08082bull, 0x081908192b081919ull, 0x081908192b082b08ull,
    0x081908192b190819ull, 0x081908192b191908ull, 0x0819082b08080819ull, 0x0819082b08081908ull,
    0x0819082b08082b19ull, 0x0819082b08190808ull, 0x0819082b08191919ull, 0x0819082b082b0819ull,
    0x0819082b082b1908ull, 0x0819082b19080808ull, 0x0819082b19081919ull, 0x0819082b19190819ull,
    0x0819082b19191908ull, 0x0819082b2b080819ull, 0x0819082b2b081908ull, 0x0819082b2b190808ull,
    0x0819190808080808ull, 0x081919080808082bull, 0x0819190808081919ull, 0x0819190808082b08ull,
    0x0819190808190819ull, 0x0819190808191908ull, 0x081919080819192bull, 0x0819190808192b19ull,
    0x08191908082b0808ull, 0x08191908082b1919ull, 0x08191908082b2b08ull, 0x0819190819080819ull,
    0x0819190819081908ull, 0x081919081908192bull, 0x0819190819082b19ull, 0x0819190819190808ull,
    0x081919081919082bull, 0x0819190819191919ull, 0x0819190819192b08ull, 0x08191908192b0819ull,
    0x08191908192b1908ull, 0x081919082b080808ull, 0x081919082b08082bull, 0x081919082b081919ull,
    0x081919082b082b08ull, 0x081919082b190819ull, 0x081919082b191908ull, 0x081919082b2b0808ull,
    0x0819191908080819ull, 0x0819191908081908ull, 0x081919190808192bull, 0x0819191908082b19ull,
    0x0819191908190808ull, 0x081919190819082bull, 0x0819191908191919ull, 0x0819191908192b08ull,
    0x08191919082b0819ull, 0x08191919082b1908ull, 0x0819191919080808ull, 0x081919191908082bull,
    0x0819191919081919ull, 0x0819191919082b08ull, 0x0819191919190819ull, 0x0819191919191908ull,
    0x08191919192b0808ull, 0x081919192b080819ull, 0x081919192b081908ull, 0x081919192b190808ull,
    0x0819192b08080808ull, 0x0819192b08081919ull, 0x0819192b08082b08ull, 0x0819192b08190819ull,
    0x0819192b08191908ull, 0x0819192b082b0808ull, 0x0819192b19080819ull, 0x0819192b19081908ull,
    0x0819192b19190808ull, 0x0819192b2b080808ull, 0x0819192b2b2b2b2bull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b080808192bull, 0x08192b0808082b19ull, 0x08192b0808190808ull,
    0x08192b0808191919ull, 0x08192b0808192b08ull, 0x08192b08082b0819ull, 0x08192b0819080808ull,
    0x08192b081908082bull, 0x08192b0819081919ull, 0x08192b0819082b08ull, 0x08192b0819190819ull,
    0x08192b0819191908ull, 0x08192b08192b0808ull, 0x08192b082b080819ull, 0x08192b082b081908ull,
    0x08192b1908080808ull, 0x08192b190808082bull, 0x08192b1908081919ull, 0x08192b1908082b08ull,
    0x08192b1908190819ull, 0x08192b1908191908ull, 0x08192b19082b0808ull, 0x08192b1919080819ull,
    0x08192b1919081908ull, 0x08192b1919190808ull, 0x08192b19192b2b19ull, 0x08192b192b2b082bull,
    0x08192b2b08081908ull, 0x08192b2b08190808ull, 0x08192b2b19080808ull, 0x08192b2b1919192bull,
    0x082b080808080808ull, 0x082b08080808082bull, 0x082b080808081919ull, 0x082b080808082b08ull,
    0x082b080808190819ull, 0x082b080808191908ull, 0x082b08080819192bull, 0x082b080808192b19ull,
    0x082b0808082b0808ull, 0x082b0808082b1919ull, 0x082b0808082b2b2bull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull, 0x082b08081919082bull, 0x082b080819191919ull,
    0x082b0808192b1908ull, 0x082b08082b080808ull, 0x082b08082b082b2bull, 0x082b08082b191908ull,
    0x082b08082b2b2b2bull, 0x082b081908080819ull, 0x082b081908081908ull, 0x082b081908190808ull,
    0x082b08190819082bull, 0x082b081908191919ull, 0x082b0819082b0819ull, 0x082b081919080808ull,
    0x082b08191908082bull, 0x082b081919081919ull, 0x082b081919190819ull, 0x082b081919191908ull,
    0x082b0819192b0808ull, 0x082b08192b080819ull, 0x082b08192b081908ull, 0x082b08192b190808ull,
    0x082b082b08080808ull, 0x082b082b08082b2bull, 0x082b082b082b082bull, 0x082b082b082b2b08ull,
    0x082b082b082b2b2bull, 0x082b082b19081908ull, 0x082b082b19190808ull, 0x082b082b2b082b08ull,
    0x082b082b2b082b2bull, 0x082b082b2b2b2b08ull, 0x082b190808080819ull, 0x082b190808081908ull,
    0x082b19080808192bull, 0x082b190808082b19ull, 0x082b190808190808ull, 0x082b190808191919ull,
    0x082b190808192b08ull, 0x082b1908082b0819ull, 0x082b1908082b1908ull, 0x082b190819080808ull,
    0x082b19081908082bull, 0x082b190819081919ull, 0x082b190819082b08ull, 0x082b190819190819ull,
    0x082b190819191908ull, 0x082b1908192b0808ull, 0x082b19082b080819ull, 0x082b19082b081908ull,
    0x082b19082b190808ull, 0x082b191908080808ull, 0x082b191908081919ull, 0x082b191908082b08ull,
    0x082b191908190819ull, 0x082b191908191908ull, 0x082b1919082b0808ull, 0x082b191919080819ull,
    0x082b191919081908ull, 0x082b191919190808ull, 0x082b1919192b192bull, 0x082b19192b080808ull,
    0x082b192b08080819ull, 0x082b192b08081908ull, 0x082b192b08190808ull, 0x082b192b19080808ull,
    0x082b192b19192b19ull, 0x082b2b0808080808ull, 0x082b2b0808081919ull, 0x082b2b0808190819ull,
    0x082b2b0808191908ull, 0x082b2b0819080819ull, 0x082b2b0819081908ull, 0x082b2b0819190808ull,
    0x082b2b082b082b2bull, 0x082b2b082b2b2b2bull, 0x082b2b1908080819ull, 0x082b2b1908081908ull,
    0x082b2b1908190808ull, 0x082b2b192b191919ull, 0x082b2b2b08082b2bull, 0x082b2b2b082b082bull,
    0x082b2b2b192b1908ull, 0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull, 0x1908080808080819ull,
    0x1908080808081908ull, 0x190808080808192bull, 0x1908080808082b19ull, 0x1908080808190808ull,
    0x190808080819082bull, 0x1908080808191919ull, 0x1908080808192b08ull, 0x1908080808192b2bull,
    0x19080808082b0819ull, 0x19080808082b1908ull, 0x19080808082b192bull, 0x1908080819080808ull,
    0x190808081908082bull, 0x1908080819081919ull, 0x1908080819082b08ull, 0x1908080819082b2bull,
    0x1908080819190819ull, 0x1908080819191908ull, 0x190808081919192bull, 0x1908080819192b19ull,
    0x19080808192b0808ull, 0x19080808192b082bull, 0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull, 0x190808082b191919ull, 0x190808082b192b08ull,
    0x190808082b2b0819ull, 0x190808082b2b1908ull, 0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull, 0x1908081908190819ull, 0x1908081908191908ull,
    0x190808190819192bull, 0x1908081908192b19ull, 0x19080819082b0808ull, 0x19080819082b082bull,
    0x19080819082b1919ull, 0x1908081919080819ull, 0x1908081919081908ull, 0x190808191908192bull,
    0x1908081919082b19ull, 0x1908081919190808ull, 0x190808191919082bull, 0x1908081919191919ull,
    0x1908081919192b08ull, 0x19080819192b0819ull, 0x19080819192b1908ull, 0x190808192b080808ull,
    0x190808192b08082bull, 0x190808192b081919ull, 0x190808192b082b08ull, 0x190808192b190819ull,
    0x190808192b191908ull, 0x190808192b2b0808ull, 0x1908082b08080819ull, 0x1908082b08081908ull,
    0x1908082b08190808ull, 0x1908082b0819082bull, 0x1908082b08191919ull, 0x1908082b08192b08ull,
    0x1908082b082b1908ull, 0x1908082b19080808ull, 0x1908082b19081919ull, 0x1908082b19082b08ull,
    0x1908082b19190819ull, 0x1908082b19191908ull, 0x1908082b192b0808ull, 0x1908082b2b080819ull,
    0x1908082b2b081908ull, 0x1908190808080808ull, 0x190819080808082bull, 0x1908190808081919ull,
    0x1908190808082b08ull, 0x1908190808082b2bull, 0x1908190808190819ull, 0x1908190808191908ull,
    0x190819080819192bull, 0x1908190808192b19ull, 0x19081908082b0808ull, 0x19081908082b082bull,
    0x19081908082b1919ull, 0x19081908082b2b08ull, 0x1908190819080819ull, 0x1908190819081908ull,
    0x190819081908192bull, 0x1908190819082b19ull, 0x1908190819190808ull, 0x190819081919082bull,
    0x1908190819191919ull, 0x1908190819192b08ull, 0x19081908192b0819ull, 0x19081908192b1908ull,
    0x190819082b080808ull, 0x190819082b08082bull, 0x190819082b081919ull, 0x190819082b082b08ull,
    0x190819082b190819ull, 0x190819082b191908ull, 0x190819082b2b0808ull, 0x1908191908080819ull,
    0x1908191908081908ull, 0x190819190808192bull, 0x1908191908082b19ull, 0x1908191908190808ull,
    0x190819190819082bull, 0x1908191908191919ull, 0x1908191908192b08ull, 0x19081919082b0819ull,
    0x19081919082b1908ull, 0x1908191919080808ull, 0x190819191908082bull, 0x1908191919081919ull,
    0x1908191919082b08ull, 0x1908191919190819ull, 0x1908191919191908ull, 0x19081919192b0808ull,
    0x19081919192b2b2bull, 0x190819192b080819ull, 0x190819192b081908ull, 0x190819192b190808ull,
    0x1908192b08080808ull, 0x1908192b0808082bull, 0x1908192b08081919ull, 0x1908192b08082b08ull,
    0x1908192b08190819ull, 0x1908192b08191908ull, 0x1908192b082b0808ull, 0x1908192b19080819ull,
    0x1908192b19081908ull, 0x1908192b19190808ull, 0x1908192b2b080808ull, 0x1908192b2b2b1919ull,
    0x19082b0808080819ull, 0x19082b0808081908ull, 0x19082b0808082b19ull, 0x19082b0808190808ull,
    0x19082b080819082bull, 0x19082b0808191919ull, 0x19082b0808192b08ull, 0x19082b08082b0819ull,
    0x19082b08082b1908ull, 0x19082b0819080808ull, 0x19082b081908082bull, 0x19082b0819081919ull,
    0x19082b0819082b08ull, 0x19082b0819190819ull, 0x19082b0819191908ull, 0x19082b08192b0808ull,
    0x19082b082b081908ull, 0x19082b082b190808ull, 0x19082b1908080808ull, 0x19082b190808082bull,
    0x19082b1908081919ull, 0x19082b1908082b08ull, 0x19082b1908190819ull, 0x19082b1908191908ull,
    0x19082b19082b0808ull, 0x19082b1919080819ull, 0x19082b1919081908ull, 0x19082b1919190808ull,
    0x19082b192b080808ull, 0x19082b192b19192bull, 0x19082b2b08080819ull, 0x19082b2b08081908ull,
    0x19082b2b08190808ull, 0x19082b2b19080808ull, 0x1919080808080808ull, 0x191908080808082bull,
    0x1919080808081919ull, 0x1919080808082b08ull, 0x1919080808190819ull, 0x1919080808191908ull,
    0x191908080819192bull, 0x1919080808192b19ull, 0x19190808082b0808ull, 0x19190808082b082bull,
    0x19190808082b1919ull, 0x19190808082b2b08ull, 0x1919080819080819ull, 0x1919080819081908ull,
    0x191908081908192bull, 0x1919080819082b19ull, 0x1919080819190808ull, 0x191908081919082bull,
    0x1919080819191919ull, 0x1919080819192b08ull, 0x19190808192b0819ull, 0x19190808192b1908ull,
    0x191908082b080808ull, 0x191908082b08082bull, 0x191908082b081919ull, 0x191908082b082b08ull,
    0x191908082b190819ull, 0x191908082b191908ull, 0x1919081908080819ull, 0x1919081908081908ull,
    0x191908190808192bull, 0x1919081908082b19ull, 0x1919081908190808ull, 0x191908190819082bull,
    0x1919081908191919ull, 0x1919081908192b08ull, 0x19190819082b0819ull, 0x19190819082b1908ull,
    0x1919081919080808ull, 0x191908191908082bull, 0x1919081919081919ull, 0x1919081919082b08ull,
    0x1919081919190819ull, 0x1919081919191908ull, 0x19190819192b0808ull, 0x191908192b080819ull,
    0x191908192b081908ull, 0x191908192b190808ull, 0x1919082b08080808ull, 0x1919082b08081919ull,
    0x1919082b08082b08ull, 0x1919082b08190819ull, 0x1919082b08191908ull, 0x1919082b082b0808ull,
    0x1919082b19080819ull, 0x1919082b19081908ull, 0x1919082b19190808ull, 0x1919082b192b2b19ull,
    0x1919082b2b080808ull, 0x1919190808080819ull, 0x1919190808081908ull, 0x191919080808192bull,
    0x1919190808082b19ull, 0x1919190808190808ull, 0x191919080819082bull, 0x1919190808191919ull,
    0x1919190808192b08ull, 0x19191908082b0819ull, 0x19191908082b1908ull, 0x1919190819080808ull,
    0x191919081908082bull, 0x1919190819081919ull, 0x1919190819082b08ull, 0x1919190819190819ull,
    0x1919190819191908ull, 0x19191908192b0808ull, 0x191919082b080819ull, 0x191919082b081908ull,
    0x191919082b190808ull, 0x1919191908080808ull, 0x191919190808082bull, 0x1919191908081919ull,
    0x1919191908082b08ull, 0x1919191908190819ull, 0x1919191908191908ull, 0x19191919082b0808ull,
    0x1919191919080819ull, 0x1919191919081908ull, 0x1919191919190808ull, 0x191919192b080808ull,
    0x1919192b08080819ull, 0x1919192b08081908ull, 0x1919192b08190808ull, 0x1919192b082b192bull,
    0x1919192b19080808ull, 0x19192b0808080808ull, 0x19192b080808082bull, 0x19192b0808081919ull,
    0x19192b0808082b08ull, 0x19192b0808190819ull, 0x19192b0808191908ull, 0x19192b08082b0808ull,
    0x19192b0819080819ull, 0x19192b0819081908ull, 0x19192b0819190808ull, 0x19192b0819192b2bull,
    0x19192b082b080808ull, 0x19192b1908080819ull, 0x19192b1908081908ull, 0x19192b1908190808ull,
    0x19192b1919080808ull, 0x19192b2b08080808ull, 0x19192b2b08192b19ull, 0x19192b2b2b081919ull,
    0x19192b2b2b2b2b08ull, 0x192b080808080819ull, 0x192b080808081908ull, 0x192b08080808192bull,
    0x192b080808190808ull, 0x192b08080819082bull, 0x192b080808191919ull, 0x192b080808192b08ull,
    0x192b0808082b0819ull, 0x192b0808082b1908ull, 0x192b080819080808ull, 0x192b080819081919ull,
    0x192b080819082b08ull, 0x192b080819190819ull, 0x192b080819191908ull, 0x192b0808192b0808ull,
    0x192b08082b081908ull, 0x192b08082b190808ull, 0x192b081908080808ull, 0x192b08190808082bull,
    0x192b081908081919ull, 0x192b081908082b08ull, 0x192b081908190819ull, 0x192b081908191908ull,
    0x192b0819082b0808ull, 0x192b081919080819ull, 0x192b081919081908ull, 0x192b081919190808ull,
    0x192b08192b080808ull, 0x192b08192b192b19ull, 0x192b082b08081908ull, 0x192b082b08190808ull,
    0x192b082b19080808ull, 0x192b082b1919192bull, 0x192b082b2b2b0819ull, 0x192b190808080808ull,
    0x192b190808081919ull, 0x192b190808082b08ull, 0x192b190808190819ull, 0x192b190808191908ull,
    0x192b1908082b0808ull, 0x192b190819080819ull, 0x192b190819081908ull, 0x192b190819190808ull,
    0x192b19082b080808ull, 0x192b191908080819ull, 0x192b191908081908ull, 0x192b191908190808ull,
    0x192b191919080808ull, 0x192b191919082b2bull, 0x192b1919192b2b08ull, 0x192b19192b19082bull,
    0x192b192b08080808ull, 0x192b192b2b191908ull, 0x192b2b0808080819ull, 0x192b2b0808081908ull,
    0x192b2b0808190808ull, 0x192b2b08192b1919ull, 0x192b2b082b192b08ull, 0x192b2b1908080808ull,
    0x192b2b19082b2b2bull, 0x192b2b2b1908082bull, 0x192b2b2b2b2b0819ull, 0x2b08080808080808ull,
    0x2b0808080808082bull, 0x2b08080808081919ull, 0x2b08080808082b08ull, 0x2b08080808190819ull,
    0x2b08080808191908ull, 0x2b08080808192b19ull, 0x2b080808082b0808ull, 0x2b080808082b1919ull,
    0x2b08080819080819ull, 0x2b08080819081908ull, 0x2b08080819190808ull, 0x2b0808081919082bull,
    0x2b08080819191919ull, 0x2b08080819192b08ull, 0x2b080808192b0819ull, 0x2b0808082b080808ull,
    0x2b0808082b081919ull, 0x2b0808082b190819ull, 0x2b0808082b191908ull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b08081908082b19ull, 0x2b08081908190808ull, 0x2b0808190819082bull,
    0x2b08081908191919ull, 0x2b08081908192b08ull, 0x2b080819082b0819ull, 0x2b080819082b1908ull,
    0x2b08081919080808ull, 0x2b0808191908082bull, 0x2b08081919081919ull, 0x2b08081919082b08ull,
    0x2b08081919190819ull, 0x2b08081919191908ull, 0x2b0808192b080819ull, 0x2b0808192b081908ull,
    0x2b0808192b190808ull, 0x2b0808192b2b2b19ull, 0x2b08082b08080808ull, 0x2b08082b08081919ull,
    0x2b08082b08082b2bull, 0x2b08082b08190819ull, 0x2b08082b08191908ull, 0x2b08082b19080819ull,
    0x2b08082b19081908ull, 0x2b08082b19190808ull, 0x2b08190808080819ull, 0x2b08190808081908ull,
    0x2b0819080808192bull, 0x2b08190808082b19ull, 0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190808192b08ull, 0x2b081908082b0819ull, 0x2b08190819080808ull,
    0x2b0819081908082bull, 0x2b08190819081919ull, 0x2b08190819082b08ull, 0x2b08190819190819ull,
    0x2b08190819191908ull, 0x2b081908192b0808ull, 0x2b0819082b080819ull, 0x2b0819082b081908ull,
    0x2b0819082b190808ull, 0x2b08191908080808ull, 0x2b0819190808082bull, 0x2b08191908081919ull,
    0x2b08191908082b08ull, 0x2b08191908190819ull, 0x2b08191908191908ull, 0x2b081919082b0808ull,
    0x2b08191919080819ull, 0x2b08191919081908ull, 0x2b08191919190808ull, 0x2b0819192b080808ull,
    0x2b0819192b082b2bull, 0x2b08192b08080819ull, 0x2b08192b08081908ull, 0x2b08192b08190808ull,
    0x2b08192b082b2b19ull, 0x2b08192b19080808ull, 0x2b082b0808080808ull, 0x2b082b0808081919ull,
    0x2b082b0808190819ull, 0x2b082b0808191908ull, 0x2b082b0819080819ull, 0x2b082b0819081908ull,
    0x2b082b0819190808ull, 0x2b082b082b2b082bull, 0x2b082b1908080819ull, 0x2b082b1908081908ull,
    0x2b082b1919080808ull, 0x2b082b19192b1919ull, 0x2b082b2b082b082bull, 0x2b082b2b19192b08ull,
    0x2b082b2b19192b2bull, 0x2b082b2b2b08082bull, 0x2b082b2b2b2b082bull, 0x2b19080808080819ull,
    0x2b19080808081908ull, 0x2b19080808082b19ull, 0x2b19080808190808ull, 0x2b1908080819082bull,
    0x2b19080808191919ull, 0x2b19080808192b08ull, 0x2b190808082b1908ull, 0x2b19080819080808ull,
    0x2b1908081908082bull, 0x2b19080819081919ull, 0x2b19080819082b08ull, 0x2b19080819190819ull,
    0x2b19080819191908ull, 0x2b190808192b0808ull, 0x2b1908082b080819ull, 0x2b1908082b081908ull,
    0x2b1908082b190808ull, 0x2b19081908080808ull, 0x2b19081908081919ull, 0x2b19081908190819ull,
    0x2b19081908191908ull, 0x2b19081919080819ull, 0x2b19081919081908ull, 0x2b19081919190808ull,
    0x2b19081919192b2bull, 0x2b19082b08080819ull, 0x2b19082b08081908ull, 0x2b19082b08190808ull,
    0x2b19082b19080808ull, 0x2b19082b2b2b192bull, 0x2b19190808080808ull, 0x2b1919080808082bull,
    0x2b19190808081919ull, 0x2b19190808082b08ull, 0x2b19190808190819ull, 0x2b19190808191908ull,
    0x2b191908082b0808ull, 0x2b19190819080819ull, 0x2b19190819081908ull, 0x2b19190819190808ull,
    0x2b1919082b080808ull, 0x2b1919082b19192bull, 0x2b19191908080819ull, 0x2b19191908081908ull,
    0x2b19191908190808ull, 0x2b19191919080808ull, 0x2b1919192b192b08ull, 0x2b1919192b2b0819ull,
    0x2b19192b08080808ull, 0x2b19192b1908192bull, 0x2b19192b192b1908ull, 0x2b192b0808080819ull,
    0x2b192b0808081908ull, 0x2b192b0808190808ull, 0x2b192b08082b192bull, 0x2b192b0819080808ull,
    0x2b192b082b2b2b19ull, 0x2b192b1908080808ull, 0x2b192b1919082b19ull, 0x2b192b191919082bull,
    0x2b192b2b2b190808ull, 0x2b2b080808080808ull, 0x2b2b080808081919ull, 0x2b2b080808082b2bull,
    0x2b2b080808191908ull, 0x2b2b0808082b082bull, 0x2b2b0808082b2b2bull, 0x2b2b080819080819ull,
    0x2b2b080819081908ull, 0x2b2b080819190808ull, 0x2b2b08082b2b082bull, 0x2b2b08082b2b2b2bull,
    0x2b2b081919080808ull, 0x2b2b0819192b1919ull, 0x2b2b082b0808082bull, 0x2b2b082b08082b2bull,
    0x2b2b082b082b082bull, 0x2b2b082b082b2b08ull, 0x2b2b082b082b2b2bull, 0x2b2b082b2b08082bull,
    0x2b2b082b2b082b08ull, 0x2b2b082b2b082b2bull, 0x2b2b082b2b2b2b08ull, 0x2b2b190808080819ull,
    0x2b2b190808081908ull, 0x2b2b190808190808ull, 0x2b2b190819080808ull, 0x2b2b19082b082b19ull,
    0x2b2b19082b2b1908ull, 0x2b2b191908080808ull, 0x2b2b191908192b19ull, 0x2b2b192b19190819ull,
    0x2b2b2b0808082b2bull, 0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b082bull, 0x2b2b2b1919191908ull,
    0x2b2b2b192b08192bull, 0x2b2b2b2b08082b08ull, 0x2b2b2b2b08082b2bull, 0x2b2b2b2b082b0808ull,
    0x2b2b2b2b082b082bull, 0x2b2b2b2b082b2b08ull, 0x2b2b2b2b2b082b08ull, 0x2b2b2b2b2b2b2b2bull,
};

// IQ3_XXS: four magnitudes, a byte each, for an 8-bit index.
static __device__ const uint32_t iq3xxs_grid_dev[256] = {
    0x04040404u, 0x04040414u, 0x04040424u, 0x04040c0cu, 0x04040c1cu, 0x04040c3eu, 0x04041404u, 0x04041414u,
    0x04041c0cu, 0x04042414u, 0x04043e1cu, 0x04043e2cu, 0x040c040cu, 0x040c041cu, 0x040c0c04u, 0x040c0c14u,
    0x040c140cu, 0x040c142cu, 0x040c1c04u, 0x040c1c14u, 0x040c240cu, 0x040c2c24u, 0x040c3e04u, 0x04140404u,
    0x04140414u, 0x04140424u, 0x04140c0cu, 0x04141404u, 0x04141414u, 0x04141c0cu, 0x04141c1cu, 0x04141c3eu,
    0x04142c0cu, 0x04142c3eu, 0x04143e2cu, 0x041c040cu, 0x041c043eu, 0x041c0c04u, 0x041c0c14u, 0x041c142cu,
    0x041c3e04u, 0x04240c1cu, 0x04241c3eu, 0x04242424u, 0x04242c3eu, 0x04243e1cu, 0x04243e2cu, 0x042c040cu,
    0x042c043eu, 0x042c1c14u, 0x042c2c14u, 0x04341c2cu, 0x04343424u, 0x043e0c04u, 0x043e0c24u, 0x043e0c34u,
    0x043e241cu, 0x043e340cu, 0x0c04040cu, 0x0c04041cu, 0x0c040c04u, 0x0c040c14u, 0x0c04140cu, 0x0c04141cu,
    0x0c041c04u, 0x0c041c14u, 0x0c041c24u, 0x0c04243eu, 0x0c042c04u, 0x0c0c0404u, 0x0c0c0414u, 0x0c0c0c0cu,
    0x0c0c1404u, 0x0c0c1414u, 0x0c14040cu, 0x0c14041cu, 0x0c140c04u, 0x0c140c14u, 0x0c14140cu, 0x0c141c04u,
    0x0c143e14u, 0x0c1c0404u, 0x0c1c0414u, 0x0c1c1404u, 0x0c1c1c0cu, 0x0c1c2434u, 0x0c1c3434u, 0x0c24040cu,
    0x0c24042cu, 0x0c242c04u, 0x0c2c1404u, 0x0c2c1424u, 0x0c2c2434u, 0x0c2c3e0cu, 0x0c34042cu, 0x0c3e1414u,
    0x0c3e2404u, 0x14040404u, 0x14040414u, 0x14040c0cu, 0x14040c1cu, 0x14041404u, 0x14041414u, 0x14041434u,
    0x14041c0cu, 0x14042414u, 0x140c040cu, 0x140c041cu, 0x140c042cu, 0x140c0c04u, 0x140c0c14u, 0x140c140cu,
    0x140c1c04u, 0x140c341cu, 0x140c343eu, 0x140c3e04u, 0x14140404u, 0x14140414u, 0x14140c0cu, 0x14140c3eu,
    0x14141404u, 0x14141414u, 0x14141c3eu, 0x14142404u, 0x14142c2cu, 0x141c040cu, 0x141c0c04u, 0x141c0c24u,
    0x141c3e04u, 0x141c3e24u, 0x14241c2cu, 0x14242c1cu, 0x142c041cu, 0x142c143eu, 0x142c240cu, 0x142c3e24u,
    0x143e040cu, 0x143e041cu, 0x143e0c34u, 0x143e242cu, 0x1c04040cu, 0x1c040c04u, 0x1c040c14u, 0x1c04140cu,
    0x1c04141cu, 0x1c042c04u, 0x1c04342cu, 0x1c043e14u, 0x1c0c0404u, 0x1c0c0414u, 0x1c0c1404u, 0x1c0c1c0cu,
    0x1c0c2424u, 0x1c0c2434u, 0x1c14040cu, 0x1c14041cu, 0x1c140c04u, 0x1c14142cu, 0x1c142c14u, 0x1c143e14u,
    0x1c1c0c0cu, 0x1c1c1c1cu, 0x1c241c04u, 0x1c24243eu, 0x1c243e14u, 0x1c2c0404u, 0x1c2c0434u, 0x1c2c1414u,
    0x1c2c2c2cu, 0x1c340c24u, 0x1c341c34u, 0x1c34341cu, 0x1c3e1c1cu, 0x1c3e3404u, 0x24040424u, 0x24040c3eu,
    0x24041c2cu, 0x24041c3eu, 0x24042c1cu, 0x24042c3eu, 0x240c3e24u, 0x24141404u, 0x24141c3eu, 0x24142404u,
    0x24143404u, 0x24143434u, 0x241c043eu, 0x241c242cu, 0x24240424u, 0x24242c0cu, 0x24243424u, 0x242c142cu,
    0x242c241cu, 0x242c3e04u, 0x243e042cu, 0x243e0c04u, 0x243e0c14u, 0x243e1c04u, 0x2c040c14u, 0x2c04240cu,
    0x2c043e04u, 0x2c0c0404u, 0x2c0c0434u, 0x2c0c1434u, 0x2c0c2c2cu, 0x2c140c24u, 0x2c141c14u, 0x2c143e14u,
    0x2c1c0414u, 0x2c1c2c1cu, 0x2c240c04u, 0x2c24141cu, 0x2c24143eu, 0x2c243e14u, 0x2c2c0414u, 0x2c2c1c0cu,
    0x2c342c04u, 0x2c3e1424u, 0x2c3e2414u, 0x34041424u, 0x34042424u, 0x34042434u, 0x34043424u, 0x340c140cu,
    0x340c340cu, 0x34140c3eu, 0x34143424u, 0x341c1c04u, 0x341c1c34u, 0x34242424u, 0x342c042cu, 0x342c2c14u,
    0x34341c1cu, 0x343e041cu, 0x343e140cu, 0x3e04041cu, 0x3e04042cu, 0x3e04043eu, 0x3e040c04u, 0x3e041c14u,
    0x3e042c14u, 0x3e0c1434u, 0x3e0c2404u, 0x3e140c14u, 0x3e14242cu, 0x3e142c14u, 0x3e1c0404u, 0x3e1c0c2cu,
    0x3e1c1c1cu, 0x3e1c3404u, 0x3e24140cu, 0x3e24240cu, 0x3e2c0404u, 0x3e2c0414u, 0x3e2c1424u, 0x3e341c04u,
};

// IQ3_S: four magnitudes, a byte each, for a 9-bit index.
static __device__ const uint32_t iq3s_grid_dev[512] = {
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u,
};

// IQ1_S and IQ1_M: eight values of -1, 0 or 1, a signed byte each, for an 11-bit index.
static __device__ const uint64_t iq1s_grid_dev[2048] = {
    0xffffffffffffffffull, 0xffffffffffffff01ull, 0xffffffffffff0000ull, 0xffffffffffff01ffull,
    0xffffffffffff0101ull, 0xffffffffff00ff00ull, 0xffffffffff000000ull, 0xffffffffff01ffffull,
    0xffffffffff01ff01ull, 0xffffffffff0101ffull, 0xffffffffff010101ull, 0xffffffff00ff0000ull,
    0xffffffff0000ff00ull, 0xffffffff000000ffull, 0xffffffff00000001ull, 0xffffffff00010000ull,
    0xffffffff01ffffffull, 0xffffffff01ffff01ull, 0xffffffff01ff01ffull, 0xffffffff01ff0101ull,
    0xffffffff01000000ull, 0xffffffff0101ffffull, 0xffffffff0101ff01ull, 0xffffffff010101ffull,
    0xffffffff01010101ull, 0xffffff00ffff00ffull, 0xffffff00ffff0000ull, 0xffffff00ff00ff00ull,
    0xffffff00ff0000ffull, 0xffffff00ff000001ull, 0xffffff00ff000100ull, 0xffffff00ff000101ull,
    0xffffff00ff010000ull, 0xffffff0000ffff00ull, 0xffffff0000ff0001ull, 0xffffff0000ff0100ull,
    0xffffff000000ff01ull, 0xffffff0000000000ull, 0xffffff0000000101ull, 0xffffff000001ff00ull,
    0xffffff00000100ffull, 0xffffff0000010001ull, 0xffffff00000101ffull, 0xffffff0001ff0000ull,
    0xffffff000100ff00ull, 0xffffff00010000ffull, 0xffffff0001000001ull, 0xffffff0001010000ull,
    0xffffff01ffffffffull, 0xffffff01ffffff01ull, 0xffffff01ffff01ffull, 0xffffff01ffff0101ull,
    0xffffff01ff000000ull, 0xffffff01ff01ffffull, 0xffffff01ff01ff01ull, 0xffffff01ff0101ffull,
    0xffffff01ff010101ull, 0xffffff0100ff0000ull, 0xffffff010000ff00ull, 0xffffff0100000100ull,
    0xffffff01000100ffull, 0xffffff0100010100ull, 0xffffff0101ffffffull, 0xffffff0101ffff01ull,
    0xffffff0101ff01ffull, 0xffffff0101ff0101ull, 0xffffff010100ff00ull, 0xffffff0101000000ull,
    0xffffff0101000100ull, 0xffffff010101ffffull, 0xffffff010101ff01ull, 0xffffff01010101ffull,
    0xffffff0101010101ull, 0xffff00ffff00ff00ull, 0xffff00ffff0000ffull, 0xffff00ffff000001ull,
    0xffff00ffff010000ull, 0xffff00ff00ffff00ull, 0xffff00ff00ff0100ull, 0xffff00ff00000000ull,
    0xffff00ff00000101ull, 0xffff00ff000100ffull, 0xffff00ff00010000ull, 0xffff00ff0100ff00ull,
    0xffff00ff01000100ull, 0xffff00ff01010000ull, 0xffff0000ffffff00ull, 0xffff0000ffff00ffull,
    0xffff0000ffff0000ull, 0xffff0000ffff0001ull, 0xffff0000ff000000ull, 0xffff0000ff0001ffull,
    0xffff0000ff000101ull, 0xffff0000ff010100ull, 0xffff000000ffffffull, 0xffff000000ff0000ull,
    0xffff000000ff0101ull, 0xffff00000000ffffull, 0xffff00000000ff00ull, 0xffff0000000000ffull,
    0xffff000000000000ull, 0xffff000000000001ull, 0xffff000000000100ull, 0xffff00000001ffffull,
    0xffff00000001ff01ull, 0xffff000000010000ull, 0xffff0000000101ffull, 0xffff000000010101ull,
    0xffff000001ffff00ull, 0xffff00000100ff00ull, 0xffff000001000000ull, 0xffff0000010001ffull,
    0xffff000001000101ull, 0xffff00000101ff00ull, 0xffff0000010100ffull, 0xffff000001010000ull,
    0xffff000001010001ull, 0xffff000001010100ull, 0xffff0001ff0000ffull, 0xffff0001ff000100ull,
    0xffff000100ffff00ull, 0xffff000100ff00ffull, 0xffff00010000ffffull, 0xffff00010000ff01ull,
    0xffff000100000000ull, 0xffff0001000001ffull, 0xffff00010001ffffull, 0xffff00010001ff00ull,
    0xffff000100010001ull, 0xffff000100010100ull, 0xffff000101ff0000ull, 0xffff00010100ff00ull,
    0xffff0001010000ffull, 0xffff000101000100ull, 0xffff01ffffffffffull, 0xffff01ffffffff01ull,
    0xffff01ffffff01ffull, 0xffff01ffffff0101ull, 0xffff01ffff000000ull, 0xffff01ffff01ffffull,
    0xffff01ffff01ff01ull, 0xffff01ffff0101ffull, 0xffff01ffff010101ull, 0xffff01ff00ff0000ull,
    0xffff01ff0000ff00ull, 0xffff01ff00000001ull, 0xffff01ff00010000ull, 0xffff01ff01ffffffull,
    0xffff01ff01ffff01ull, 0xffff01ff01ff01ffull, 0xffff01ff01ff0101ull, 0xffff01ff01000000ull,
    0xffff01ff0101ffffull, 0xffff01ff0101ff01ull, 0xffff01ff010101ffull, 0xffff01ff01010101ull,
    0xffff0100ffff0000ull, 0xffff0100ff00ff00ull, 0xffff0100ff0000ffull, 0xffff0100ff000100ull,
    0xffff0100ff0100ffull, 0xffff0100ff010000ull, 0xffff010000ffff00ull, 0xffff01000000ffffull,
    0xffff01000000ff00ull, 0xffff010000000000ull, 0xffff01000001ff00ull, 0xffff0100000100ffull,
    0xffff010000010100ull, 0xffff01000100ff00ull, 0xffff0100010000ffull, 0xffff010001000001ull,
    0xffff010001000100ull, 0xffff010001010000ull, 0xffff0101ffffffffull, 0xffff0101ffffff01ull,
    0xffff0101ffff01ffull, 0xffff0101ffff0101ull, 0xffff0101ff000000ull, 0xffff0101ff01ffffull,
    0xffff0101ff01ff01ull, 0xffff0101ff0101ffull, 0xffff0101ff010101ull, 0xffff010100ff0000ull,
    0xffff01010000ff00ull, 0xffff010100000100ull, 0xffff01010001ff00ull, 0xffff010100010000ull,
    0xffff010101ffffffull, 0xffff010101ffff01ull, 0xffff010101ff0000ull, 0xffff010101ff01ffull,
    0xffff010101ff0101ull, 0xffff010101000000ull, 0xffff01010101ffffull, 0xffff01010101ff01ull,
    0xffff0101010101ffull, 0xffff010101010101ull, 0xff00ffffff00ffffull, 0xff00ffffff00ff00ull,
    0xff00ffffff0000ffull, 0xff00ffffff000100ull, 0xff00ffffff0100ffull, 0xff00ffffff010000ull,
    0xff00ffff00ffff00ull, 0xff00ffff00ff00ffull, 0xff00ffff0000ffffull, 0xff00ffff00000000ull,
    0xff00ffff000001ffull, 0xff00ffff0001ff00ull, 0xff00ffff000100ffull, 0xff00ffff00010000ull,
    0xff00ffff00010100ull, 0xff00ffff0100ff00ull, 0xff00ffff010000ffull, 0xff00ffff01000001ull,
    0xff00ffff0101ff00ull, 0xff00ffff01010000ull, 0xff00ff00ffffff00ull, 0xff00ff00ffff00ffull,
    0xff00ff00ffff0001ull, 0xff00ff00ffff0100ull, 0xff00ff00ff00ffffull, 0xff00ff00ff00ff01ull,
    0xff00ff00ff000000ull, 0xff00ff00ff0001ffull, 0xff00ff00ff01ff00ull, 0xff00ff00ff0100ffull,
    0xff00ff00ff010100ull, 0xff00ff0000ff0000ull, 0xff00ff0000ff0101ull, 0xff00ff000000ffffull,
    0xff00ff000000ff00ull, 0xff00ff000000ff01ull, 0xff00ff00000000ffull, 0xff00ff0000000000ull,
    0xff00ff0000000001ull, 0xff00ff0000000100ull, 0xff00ff000001ffffull, 0xff00ff0000010000ull,
    0xff00ff0001ff00ffull, 0xff00ff000100ff01ull, 0xff00ff0001000000ull, 0xff00ff000101ff00ull,
    0xff00ff00010100ffull, 0xff00ff01ff00ff00ull, 0xff00ff01ff0000ffull, 0xff00ff01ff000001ull,
    0xff00ff01ff010000ull, 0xff00ff0100ffffffull, 0xff00ff0100ff0001ull, 0xff00ff0100ff0100ull,
    0xff00ff010000ff01ull, 0xff00ff0100000000ull, 0xff00ff01000001ffull, 0xff00ff0100000101ull,
    0xff00ff01000100ffull, 0xff00ff0100010001ull, 0xff00ff0101ff0000ull, 0xff00ff010100ff00ull,
    0xff00ff01010000ffull, 0xff00ff0101000001ull, 0xff00ff0101010000ull, 0xff0000ffffffff00ull,
    0xff0000ffffff0001ull, 0xff0000ffffff0100ull, 0xff0000ffff0000ffull, 0xff0000ffff000000ull,
    0xff0000ffff0001ffull, 0xff0000ffff000100ull, 0xff0000ffff01ff00ull, 0xff0000ffff010001ull,
    0xff0000ff00ffff00ull, 0xff0000ff00ff0000ull, 0xff0000ff00ff0001ull, 0xff0000ff00ff01ffull,
    0xff0000ff00ff0101ull, 0xff0000ff0000ff00ull, 0xff0000ff000000ffull, 0xff0000ff00000000ull,
    0xff0000ff00000001ull, 0xff0000ff00000100ull, 0xff0000ff0001ff01ull, 0xff0000ff00010000ull,
    0xff0000ff000101ffull, 0xff0000ff01ff00ffull, 0xff0000ff01ff0100ull, 0xff0000ff0100ffffull,
    0xff0000ff010000ffull, 0xff0000ff01000000ull, 0xff0000ff010001ffull, 0xff0000ff01000100ull,
    0xff0000ff01000101ull, 0xff0000ff0101ff00ull, 0xff0000ff010100ffull, 0xff0000ff01010000ull,
    0xff0000ff01010100ull, 0xff000000ffffff01ull, 0xff000000ffff0000ull, 0xff000000ffff0101ull,
    0xff000000ff00ff00ull, 0xff000000ff0000ffull, 0xff000000ff000000ull, 0xff000000ff000001ull,
    0xff000000ff000100ull, 0xff000000ff01ffffull, 0xff000000ff01ff01ull, 0xff000000ff010000ull,
    0xff000000ff0101ffull, 0xff000000ff010101ull, 0xff00000000ffff00ull, 0xff00000000ff00ffull,
    0xff00000000ff0000ull, 0xff00000000ff0001ull, 0xff0000000000ff00ull, 0xff0000000000ff01ull,
    0xff000000000000ffull, 0xff00000000000000ull, 0xff00000000000001ull, 0xff00000000000100ull,
    0xff00000000000101ull, 0xff0000000001ff00ull, 0xff000000000100ffull, 0xff00000000010000ull,
    0xff00000000010001ull, 0xff00000000010100ull, 0xff00000001ffffffull, 0xff00000001ffff01ull,
    0xff00000001ff00ffull, 0xff00000001ff0000ull, 0xff00000001ff01ffull, 0xff00000001ff0101ull,
    0xff0000000100ffffull, 0xff0000000100ff00ull, 0xff000000010000ffull, 0xff00000001000000ull,
    0xff00000001000001ull, 0xff00000001000100ull, 0xff00000001000101ull, 0xff0000000101ffffull,
    0xff0000000101ff01ull, 0xff00000001010000ull, 0xff000001ffffff00ull, 0xff000001ffff00ffull,
    0xff000001ffff0000ull, 0xff000001ffff0001ull, 0xff000001ff000000ull, 0xff000001ff000001ull,
    0xff000001ff0001ffull, 0xff000001ff000101ull, 0xff000001ff01ff00ull, 0xff000001ff010001ull,
    0xff00000100ffffffull, 0xff00000100ffff01ull, 0xff00000100ff00ffull, 0xff00000100ff0000ull,
    0xff00000100ff01ffull, 0xff00000100ff0101ull, 0xff0000010000ff00ull, 0xff00000100000000ull,
    0xff00000100000001ull, 0xff000001000001ffull, 0xff00000100000100ull, 0xff0000010001ff00ull,
    0xff000001000100ffull, 0xff00000100010000ull, 0xff000001000101ffull, 0xff00000100010100ull,
    0xff00000100010101ull, 0xff00000101ff0001ull, 0xff00000101ff0101ull, 0xff0000010100ff01ull,
    0xff00000101000000ull, 0xff000001010100ffull, 0xff00000101010100ull, 0xff0001ffff00ff00ull,
    0xff0001ffff000001ull, 0xff0001ffff010000ull, 0xff0001ff00ffff00ull, 0xff0001ff00ff00ffull,
    0xff0001ff00ff0001ull, 0xff0001ff00ff0100ull, 0xff0001ff0000ffffull, 0xff0001ff00000000ull,
    0xff0001ff000001ffull, 0xff0001ff00000101ull, 0xff0001ff0001ffffull, 0xff0001ff0001ff00ull,
    0xff0001ff000100ffull, 0xff0001ff00010001ull, 0xff0001ff00010100ull, 0xff0001ff01ff0000ull,
    0xff0001ff0100ff00ull, 0xff0001ff010000ffull, 0xff0001ff01010000ull, 0xff000100ff00ffffull,
    0xff000100ff00ff01ull, 0xff000100ff000000ull, 0xff000100ff000101ull, 0xff000100ff01ff00ull,
    0xff000100ff010000ull, 0xff00010000ffff01ull, 0xff00010000ff00ffull, 0xff00010000ff0000ull,
    0xff00010000ff01ffull, 0xff0001000000ff00ull, 0xff000100000000ffull, 0xff00010000000000ull,
    0xff00010000000001ull, 0xff00010000000100ull, 0xff00010000000101ull, 0xff0001000001ffffull,
    0xff00010000010000ull, 0xff00010000010101ull, 0xff00010001ff0100ull, 0xff0001000100ff00ull,
    0xff0001000100ff01ull, 0xff00010001000000ull, 0xff000100010001ffull, 0xff0001000101ff00ull,
    0xff00010001010001ull, 0xff00010001010100ull, 0xff000101ffff0100ull, 0xff000101ff000001ull,
    0xff000101ff0100ffull, 0xff000101ff010001ull, 0xff00010100ff00ffull, 0xff00010100ff0001ull,
    0xff00010100ff0100ull, 0xff0001010000ffffull, 0xff0001010000ff01ull, 0xff00010100000000ull,
    0xff000101000001ffull, 0xff0001010001ff00ull, 0xff00010100010001ull, 0xff00010100010100ull,
    0xff00010101ff0000ull, 0xff0001010100ff00ull, 0xff00010101000001ull, 0xff00010101000101ull,
    0xff01ffffffffffffull, 0xff01ffffffffff01ull, 0xff01ffffffff01ffull, 0xff01ffffffff0101ull,
    0xff01ffffff000000ull, 0xff01ffffff01ffffull, 0xff01ffffff01ff01ull, 0xff01ffffff010000ull,
    0xff01ffffff0101ffull, 0xff01ffffff010101ull, 0xff01ffff00ff0000ull, 0xff01ffff0000ff00ull,
    0xff01ffff00000100ull, 0xff01ffff0001ff00ull, 0xff01ffff00010000ull, 0xff01ffff01ffffffull,
    0xff01ffff01ffff01ull, 0xff01ffff01ff01ffull, 0xff01ffff01ff0101ull, 0xff01ffff01000000ull,
    0xff01ffff0101ffffull, 0xff01ffff0101ff01ull, 0xff01ffff01010000ull, 0xff01ffff010101ffull,
    0xff01ffff01010101ull, 0xff01ff00ffff0000ull, 0xff01ff00ff00ff00ull, 0xff01ff00ff0000ffull,
    0xff01ff00ff000100ull, 0xff01ff00ff010000ull, 0xff01ff0000ffff01ull, 0xff01ff0000ff00ffull,
    0xff01ff0000ff0100ull, 0xff01ff0000000000ull, 0xff01ff00000001ffull, 0xff01ff0000000101ull,
    0xff01ff000001ff00ull, 0xff01ff00000100ffull, 0xff01ff0000010000ull, 0xff01ff0000010001ull,
    0xff01ff0001ff0000ull, 0xff01ff000100ffffull, 0xff01ff0001000001ull, 0xff01ff0001000100ull,
    0xff01ff0001010000ull, 0xff01ff01ffffff00ull, 0xff01ff01ffff01ffull, 0xff01ff01ffff0101ull,
    0xff01ff01ff00ff00ull, 0xff01ff01ff000000ull, 0xff01ff01ff01ffffull, 0xff01ff01ff01ff01ull,
    0xff01ff01ff0101ffull, 0xff01ff01ff010101ull, 0xff01ff0100ff0000ull, 0xff01ff010000ff00ull,
    0xff01ff0100000001ull, 0xff01ff0100000100ull, 0xff01ff0100010000ull, 0xff01ff0101ffff00ull,
    0xff01ff0101ff01ffull, 0xff01ff0101ff0101ull, 0xff01ff010100ff00ull, 0xff01ff0101000000ull,
    0xff01ff010101ffffull, 0xff01ff010101ff01ull, 0xff01ff01010101ffull, 0xff01ff0101010101ull,
    0xff0100ffffff0000ull, 0xff0100ffff0000ffull, 0xff0100ffff000001ull, 0xff0100ffff000100ull,
    0xff0100ffff010000ull, 0xff0100ff00ff00ffull, 0xff0100ff00ff0000ull, 0xff0100ff00ff0001ull,
    0xff0100ff00ff0100ull, 0xff0100ff0000ff01ull, 0xff0100ff00000000ull, 0xff0100ff000001ffull,
    0xff0100ff00000101ull, 0xff0100ff00010001ull, 0xff0100ff01ff0000ull, 0xff0100ff0100ff00ull,
    0xff0100ff010000ffull, 0xff0100ff01000100ull, 0xff0100ff0101ff00ull, 0xff0100ff01010000ull,
    0xff010000ffff0100ull, 0xff010000ff000000ull, 0xff010000ff01ff00ull, 0xff010000ff010100ull,
    0xff01000000ffffffull, 0xff01000000ff0000ull, 0xff01000000ff01ffull, 0xff0100000000ff00ull,
    0xff010000000000ffull, 0xff01000000000000ull, 0xff01000000000100ull, 0xff0100000001ff01ull,
    0xff01000000010000ull, 0xff010000000101ffull, 0xff01000001ff0100ull, 0xff0100000100ffffull,
    0xff010000010000ffull, 0xff01000001000000ull, 0xff010000010001ffull, 0xff01000001000101ull,
    0xff0100000101ff00ull, 0xff010000010100ffull, 0xff01000001010001ull, 0xff01000001010100ull,
    0xff010001ffff0000ull, 0xff010001ff00ffffull, 0xff010001ff00ff01ull, 0xff010001ff000100ull,
    0xff010001ff010000ull, 0xff01000100ffff00ull, 0xff01000100ff0100ull, 0xff01000100000000ull,
    0xff0100010001ffffull, 0xff0100010001ff00ull, 0xff01000100010100ull, 0xff01000101ff00ffull,
    0xff01000101ff0001ull, 0xff0100010100ffffull, 0xff01000101000101ull, 0xff0101ffffffffffull,
    0xff0101ffffffff01ull, 0xff0101ffffff01ffull, 0xff0101ffffff0101ull, 0xff0101ffff000000ull,
    0xff0101ffff01ffffull, 0xff0101ffff01ff01ull, 0xff0101ffff0101ffull, 0xff0101ffff010101ull,
    0xff0101ff00ff0000ull, 0xff0101ff0000ff00ull, 0xff0101ff000000ffull, 0xff0101ff00010000ull,
    0xff0101ff01ffffffull, 0xff0101ff01ffff01ull, 0xff0101ff01ff01ffull, 0xff0101ff01ff0101ull,
    0xff0101ff0101ffffull, 0xff0101ff0101ff01ull, 0xff0101ff010101ffull, 0xff0101ff01010101ull,
    0xff010100ffff0100ull, 0xff010100ff00ff00ull, 0xff010100ff0000ffull, 0xff010100ff000100ull,
    0xff010100ff010000ull, 0xff01010000ff0001ull, 0xff01010000ff0100ull, 0xff0101000000ff01ull,
    0xff01010000000000ull, 0xff0101000001ff00ull, 0xff010100000100ffull, 0xff01010000010001ull,
    0xff01010000010100ull, 0xff01010001ff0000ull, 0xff0101000100ffffull, 0xff01010001000001ull,
    0xff01010001000100ull, 0xff010100010100ffull, 0xff01010001010000ull, 0xff010101ffffffffull,
    0xff010101ffffff01ull, 0xff010101ffff01ffull, 0xff010101ffff0101ull, 0xff010101ff01ffffull,
    0xff010101ff01ff01ull, 0xff010101ff0101ffull, 0xff010101ff010101ull, 0xff01010100ff0000ull,
    0xff0101010000ff00ull, 0xff01010100000001ull, 0xff01010100000100ull, 0xff01010100010000ull,
    0xff01010101ffffffull, 0xff01010101ffff01ull, 0xff01010101ff01ffull, 0xff01010101ff0101ull,
    0xff01010101000000ull, 0xff0101010101ffffull, 0xff0101010101ff01ull, 0xff010101010101ffull,
    0xff01010101010101ull, 0x00ffffffffff0000ull, 0x00ffffffff00ff00ull, 0x00ffffffff000001ull,
    0x00ffffffff010000ull, 0x00ffffff00ff0100ull, 0x00ffffff0000ff01ull, 0x00ffffff00000000ull,
    0x00ffffff000001ffull, 0x00ffffff00000101ull, 0x00ffffff0001ff00ull, 0x00ffffff000100ffull,
    0x00ffffff00010001ull, 0x00ffffff010000ffull, 0x00ffffff01000100ull, 0x00ffffff0101ff00ull,
    0x00ffffff01010001ull, 0x00ffff00ffffffffull, 0x00ffff00ffffff00ull, 0x00ffff00ffff00ffull,
    0x00ffff00ffff0001ull, 0x00ffff00ffff0100ull, 0x00ffff00ff00ff01ull, 0x00ffff00ff000000ull,
    0x00ffff00ff000001ull, 0x00ffff00ff0001ffull, 0x00ffff00ff000101ull, 0x00ffff00ff01ff00ull,
    0x00ffff00ff010001ull, 0x00ffff00ff010100ull, 0x00ffff0000ff0000ull, 0x00ffff0000ff01ffull,
    0x00ffff0000ff0101ull, 0x00ffff000000ff00ull, 0x00ffff00000000ffull, 0x00ffff0000000000ull,
    0x00ffff0000000001ull, 0x00ffff0000000100ull, 0x00ffff0000000101ull, 0x00ffff0000010000ull,
    0x00ffff00000101ffull, 0x00ffff0000010101ull, 0x00ffff0001ffff00ull, 0x00ffff0001ff00ffull,
    0x00ffff0001ff0001ull, 0x00ffff000100ffffull, 0x00ffff000100ff01ull, 0x00ffff0001000000ull,
    0x00ffff000101ffffull, 0x00ffff000101ff00ull, 0x00ffff000101ff01ull, 0x00ffff01ffff0000ull,
    0x00ffff01ff00ff00ull, 0x00ffff01ff0000ffull, 0x00ffff01ff000001ull, 0x00ffff01ff010000ull,
    0x00ffff0100ffff00ull, 0x00ffff010000ff01ull, 0x00ffff0100000000ull, 0x00ffff0100000101ull,
    0x00ffff01000100ffull, 0x00ffff0100010100ull, 0x00ffff0101ff0100ull, 0x00ffff01010000ffull,
    0x00ffff0101010000ull, 0x00ff00ffffffff00ull, 0x00ff00ffff000000ull, 0x00ff00ffff000100ull,
    0x00ff00ffff010100ull, 0x00ff00ff00ff0000ull, 0x00ff00ff00ff01ffull, 0x00ff00ff00ff0101ull,
    0x00ff00ff0000ff00ull, 0x00ff00ff000000ffull, 0x00ff00ff00000000ull, 0x00ff00ff00000001ull,
    0x00ff00ff0001ff00ull, 0x00ff00ff0001ff01ull, 0x00ff00ff00010000ull, 0x00ff00ff000101ffull,
    0x00ff00ff00010101ull, 0x00ff00ff01ffff00ull, 0x00ff00ff01ff0001ull, 0x00ff00ff01ff0100ull,
    0x00ff00ff0100ffffull, 0x00ff00ff0100ff01ull, 0x00ff00ff01000000ull, 0x00ff00ff0101ffffull,
    0x00ff00ff0101ff00ull, 0x00ff00ff01010100ull, 0x00ff0000ffffff00ull, 0x00ff0000ffffff01ull,
    0x00ff0000ffff0000ull, 0x00ff0000ffff0101ull, 0x00ff0000ff00ff00ull, 0x00ff0000ff0000ffull,
    0x00ff0000ff000000ull, 0x00ff0000ff000001ull, 0x00ff0000ff000100ull, 0x00ff0000ff01ffffull,
    0x00ff0000ff010000ull, 0x00ff0000ff010101ull, 0x00ff000000ffff00ull, 0x00ff000000ff00ffull,
    0x00ff000000ff0000ull, 0x00ff000000ff0001ull, 0x00ff000000ff0100ull, 0x00ff00000000ffffull,
    0x00ff00000000ff00ull, 0x00ff0000000000ffull, 0x00ff000000000000ull, 0x00ff000000000001ull,
    0x00ff0000000001ffull, 0x00ff000000000100ull, 0x00ff00000001ff00ull, 0x00ff0000000100ffull,
    0x00ff000000010000ull, 0x00ff000000010001ull, 0x00ff000000010100ull, 0x00ff000001ffff01ull,
    0x00ff000001ff00ffull, 0x00ff000001ff0000ull, 0x00ff000001ff01ffull, 0x00ff00000100ff00ull,
    0x00ff0000010000ffull, 0x00ff000001000000ull, 0x00ff000001000001ull, 0x00ff000001000100ull,
    0x00ff000001000101ull, 0x00ff000001010000ull, 0x00ff0000010101ffull, 0x00ff000001010101ull,
    0x00ff0001ffffff00ull, 0x00ff0001ffff0000ull, 0x00ff0001ffff0100ull, 0x00ff0001ff0000ffull,
    0x00ff0001ff000000ull, 0x00ff0001ff0001ffull, 0x00ff0001ff000101ull, 0x00ff0001ff01ff00ull,
    0x00ff0001ff0100ffull, 0x00ff0001ff010100ull, 0x00ff000100ffffffull, 0x00ff000100ffff01ull,
    0x00ff000100ff0000ull, 0x00ff000100ff01ffull, 0x00ff00010000ffffull, 0x00ff00010000ff00ull,
    0x00ff00010000ff01ull, 0x00ff000100000000ull, 0x00ff000100000001ull, 0x00ff000100000100ull,
    0x00ff00010001ff01ull, 0x00ff000100010000ull, 0x00ff0001000101ffull, 0x00ff000101ffff00ull,
    0x00ff000101ff0000ull, 0x00ff000101ff0101ull, 0x00ff0001010000ffull, 0x00ff000101000000ull,
    0x00ff00010101ff00ull, 0x00ff0001010100ffull, 0x00ff000101010001ull, 0x00ff01ffffff0000ull,
    0x00ff01ffff00ff00ull, 0x00ff01ffff000000ull, 0x00ff01ffff000101ull, 0x00ff01ffff010000ull,
    0x00ff01ff00ffff01ull, 0x00ff01ff00ff0100ull, 0x00ff01ff0000ffffull, 0x00ff01ff00000000ull,
    0x00ff01ff000001ffull, 0x00ff01ff0001ff00ull, 0x00ff01ff000100ffull, 0x00ff01ff00010001ull,
    0x00ff01ff00010100ull, 0x00ff01ff01ff0000ull, 0x00ff01ff0100ff00ull, 0x00ff01ff010000ffull,
    0x00ff01ff01000001ull, 0x00ff01ff01000100ull, 0x00ff01ff01010000ull, 0x00ff0100ffffff00ull,
    0x00ff0100ffff0000ull, 0x00ff0100ffff0001ull, 0x00ff0100ffff0101ull, 0x00ff0100ff00ffffull,
    0x00ff0100ff0000ffull, 0x00ff0100ff000000ull, 0x00ff0100ff0001ffull, 0x00ff0100ff01ff00ull,
    0x00ff0100ff0100ffull, 0x00ff0100ff010001ull, 0x00ff010000ffffffull, 0x00ff010000ff0000ull,
    0x00ff010000ff0101ull, 0x00ff01000000ff00ull, 0x00ff01000000ff01ull, 0x00ff0100000000ffull,
    0x00ff010000000000ull, 0x00ff010000000001ull, 0x00ff010000000100ull, 0x00ff01000001ffffull,
    0x00ff01000001ff01ull, 0x00ff010000010000ull, 0x00ff010000010001ull, 0x00ff010000010101ull,
    0x00ff010001ff0001ull, 0x00ff010001ff0100ull, 0x00ff01000100ff01ull, 0x00ff010001000000ull,
    0x00ff010001000001ull, 0x00ff0100010001ffull, 0x00ff01000101ff00ull, 0x00ff0100010100ffull,
    0x00ff010001010001ull, 0x00ff010001010100ull, 0x00ff0101ff000001ull, 0x00ff010100ff00ffull,
    0x00ff010100ff0001ull, 0x00ff010100ff0100ull, 0x00ff010100000000ull, 0x00ff0101000001ffull,
    0x00ff010100000101ull, 0x00ff0101000100ffull, 0x00ff010100010100ull, 0x00ff0101010000ffull,
    0x00ff010101010000ull, 0x0000ffffffffff00ull, 0x0000ffffffff00ffull, 0x0000ffffffff0000ull,
    0x0000ffffffff0001ull, 0x0000ffffffff0100ull, 0x0000ffffff00ff01ull, 0x0000ffffff000000ull,
    0x0000ffffff000101ull, 0x0000ffffff01ff00ull, 0x0000ffffff0100ffull, 0x0000ffffff010100ull,
    0x0000ffff00ffffffull, 0x0000ffff00ff0000ull, 0x0000ffff00ff01ffull, 0x0000ffff0000ff00ull,
    0x0000ffff000000ffull, 0x0000ffff00000000ull, 0x0000ffff00000001ull, 0x0000ffff00000100ull,
    0x0000ffff00010000ull, 0x0000ffff000101ffull, 0x0000ffff01ff0001ull, 0x0000ffff01ff0100ull,
    0x0000ffff01000000ull, 0x0000ffff010001ffull, 0x0000ffff0101ffffull, 0x0000ffff0101ff00ull,
    0x0000ffff01010001ull, 0x0000ffff01010100ull, 0x0000ff00ffff0000ull, 0x0000ff00ffff01ffull,
    0x0000ff00ffff0100ull, 0x0000ff00ffff0101ull, 0x0000ff00ff00ff00ull, 0x0000ff00ff0000ffull,
    0x0000ff00ff000000ull, 0x0000ff00ff000001ull, 0x0000ff00ff0001ffull, 0x0000ff00ff000100ull,
    0x0000ff00ff01ffffull, 0x0000ff00ff010000ull, 0x0000ff00ff010001ull, 0x0000ff00ff0101ffull,
    0x0000ff00ff010101ull, 0x0000ff0000ffff00ull, 0x0000ff0000ff00ffull, 0x0000ff0000ff0000ull,
    0x0000ff0000ff0001ull, 0x0000ff0000ff0100ull, 0x0000ff000000ffffull, 0x0000ff000000ff00ull,
    0x0000ff000000ff01ull, 0x0000ff00000000ffull, 0x0000ff0000000000ull, 0x0000ff0000000001ull,
    0x0000ff00000001ffull, 0x0000ff0000000100ull, 0x0000ff0000000101ull, 0x0000ff000001ff00ull,
    0x0000ff00000100ffull, 0x0000ff0000010000ull, 0x0000ff0000010001ull, 0x0000ff0000010100ull,
    0x0000ff0001ffff01ull, 0x0000ff0001ff0000ull, 0x0000ff000100ff00ull, 0x0000ff00010000ffull,
    0x0000ff0001000000ull, 0x0000ff0001000001ull, 0x0000ff0001000100ull, 0x0000ff000101ffffull,
    0x0000ff0001010000ull, 0x0000ff0001010101ull, 0x0000ff01ffffff00ull, 0x0000ff01ffff0001ull,
    0x0000ff01ff00ff01ull, 0x0000ff01ff000000ull, 0x0000ff01ff000101ull, 0x0000ff01ff01ff00ull,
    0x0000ff01ff0100ffull, 0x0000ff0100ffff01ull, 0x0000ff0100ff0000ull, 0x0000ff0100ff0101ull,
    0x0000ff010000ff00ull, 0x0000ff01000000ffull, 0x0000ff0100000000ull, 0x0000ff0100000001ull,
    0x0000ff0100000100ull, 0x0000ff010001ff01ull, 0x0000ff0100010000ull, 0x0000ff0101ff0000ull,
    0x0000ff010100ffffull, 0x0000ff010100ff01ull, 0x0000ff0101000000ull, 0x0000ff0101000100ull,
    0x0000ff0101000101ull, 0x0000ff01010100ffull, 0x000000ffffff00ffull, 0x000000ffffff0000ull,
    0x000000ffff00ff00ull, 0x000000ffff0000ffull, 0x000000ffff000000ull, 0x000000ffff000001ull,
    0x000000ffff0001ffull, 0x000000ffff000100ull, 0x000000ffff01ff00ull, 0x000000ffff010000ull,
    0x000000ffff0101ffull, 0x000000ffff010101ull, 0x000000ff00ffff00ull, 0x000000ff00ff00ffull,
    0x000000ff00ff0000ull, 0x000000ff00ff0001ull, 0x000000ff00ff0100ull, 0x000000ff00ff0101ull,
    0x000000ff0000ffffull, 0x000000ff0000ff00ull, 0x000000ff000000ffull, 0x000000ff00000000ull,
    0x000000ff00000001ull, 0x000000ff000001ffull, 0x000000ff00000100ull, 0x000000ff00000101ull,
    0x000000ff0001ff00ull, 0x000000ff0001ff01ull, 0x000000ff000100ffull, 0x000000ff00010000ull,
    0x000000ff00010001ull, 0x000000ff00010100ull, 0x000000ff01ffffffull, 0x000000ff01ff01ffull,
    0x000000ff01ff0101ull, 0x000000ff0100ff00ull, 0x000000ff010000ffull, 0x000000ff01000000ull,
    0x000000ff01000001ull, 0x000000ff01000100ull, 0x000000ff0101ff00ull, 0x000000ff010100ffull,
    0x000000ff01010000ull, 0x000000ff01010101ull, 0x00000000ffffff00ull, 0x00000000ffffff01ull,
    0x00000000ffff00ffull, 0x00000000ffff0000ull, 0x00000000ffff0001ull, 0x00000000ffff0100ull,
    0x00000000ff00ffffull, 0x00000000ff00ff00ull, 0x00000000ff00ff01ull, 0x00000000ff0000ffull,
    0x00000000ff000000ull, 0x00000000ff000001ull, 0x00000000ff000100ull, 0x00000000ff000101ull,
    0x00000000ff01ff00ull, 0x00000000ff0100ffull, 0x00000000ff010000ull, 0x00000000ff010001ull,
    0x00000000ff010100ull, 0x0000000000ffffffull, 0x0000000000ffff00ull, 0x0000000000ffff01ull,
    0x0000000000ff00ffull, 0x0000000000ff0000ull, 0x0000000000ff0001ull, 0x0000000000ff01ffull,
    0x0000000000ff0100ull, 0x000000000000ffffull, 0x000000000000ff00ull, 0x000000000000ff01ull,
    0x00000000000000ffull, 0x0000000000000000ull, 0x0000000000000001ull, 0x00000000000001ffull,
    0x0000000000000100ull, 0x0000000000000101ull, 0x000000000001ffffull, 0x000000000001ff00ull,
    0x00000000000100ffull, 0x0000000000010000ull, 0x0000000000010001ull, 0x00000000000101ffull,
    0x0000000000010100ull, 0x0000000000010101ull, 0x0000000001ffff00ull, 0x0000000001ff00ffull,
    0x0000000001ff0000ull, 0x0000000001ff0100ull, 0x0000000001ff0101ull, 0x000000000100ffffull,
    0x000000000100ff00ull, 0x00000000010000ffull, 0x0000000001000000ull, 0x0000000001000001ull,
    0x00000000010001ffull, 0x0000000001000100ull, 0x000000000101ff00ull, 0x00000000010100ffull,
    0x0000000001010000ull, 0x0000000001010001ull, 0x0000000001010100ull, 0x00000001ffffffffull,
    0x00000001ffffff00ull, 0x00000001ffffff01ull, 0x00000001ffff00ffull, 0x00000001ffff0001ull,
    0x00000001ffff01ffull, 0x00000001ffff0100ull, 0x00000001ff00ff00ull, 0x00000001ff0000ffull,
    0x00000001ff000000ull, 0x00000001ff0001ffull, 0x00000001ff000100ull, 0x00000001ff01ffffull,
    0x00000001ff01ff00ull, 0x00000001ff01ff01ull, 0x00000001ff0100ffull, 0x00000001ff010000ull,
    0x00000001ff010001ull, 0x00000001ff0101ffull, 0x00000001ff010100ull, 0x0000000100ffff00ull,
    0x0000000100ff0000ull, 0x0000000100ff0001ull, 0x0000000100ff01ffull, 0x0000000100ff0100ull,
    0x0000000100ff0101ull, 0x000000010000ffffull, 0x000000010000ff00ull, 0x000000010000ff01ull,
    0x00000001000000ffull, 0x0000000100000000ull, 0x0000000100000001ull, 0x00000001000001ffull,
    0x0000000100000100ull, 0x0000000100000101ull, 0x000000010001ff00ull, 0x00000001000100ffull,
    0x0000000100010000ull, 0x0000000100010100ull, 0x0000000101ffff01ull, 0x0000000101ff0000ull,
    0x0000000101ff0001ull, 0x0000000101ff01ffull, 0x0000000101ff0100ull, 0x0000000101ff0101ull,
    0x000000010100ff00ull, 0x0000000101000000ull, 0x0000000101000101ull, 0x000000010101ff01ull,
    0x0000000101010000ull, 0x0000000101010001ull, 0x00000001010101ffull, 0x0000000101010100ull,
    0x000001ffffff00ffull, 0x000001ffffff0000ull, 0x000001ffffff0001ull, 0x000001ffffff0100ull,
    0x000001ffff00ffffull, 0x000001ffff000000ull, 0x000001ffff0001ffull, 0x000001ffff01ff00ull,
    0x000001ffff010101ull, 0x000001ff00ff0000ull, 0x000001ff00ff01ffull, 0x000001ff00ff0101ull,
    0x000001ff0000ff00ull, 0x000001ff000000ffull, 0x000001ff00000000ull, 0x000001ff00000001ull,
    0x000001ff000001ffull, 0x000001ff00000100ull, 0x000001ff0001ffffull, 0x000001ff0001ff01ull,
    0x000001ff000100ffull, 0x000001ff00010000ull, 0x000001ff01ffff01ull, 0x000001ff01ff0100ull,
    0x000001ff0100ffffull, 0x000001ff0100ff01ull, 0x000001ff01000000ull, 0x000001ff010001ffull,
    0x000001ff0101ff00ull, 0x000001ff01010100ull, 0x00000100ffffff00ull, 0x00000100ffffff01ull,
    0x00000100ffff0000ull, 0x00000100ffff0101ull, 0x00000100ff00ff00ull, 0x00000100ff0000ffull,
    0x00000100ff000000ull, 0x00000100ff000001ull, 0x00000100ff000100ull, 0x00000100ff010000ull,
    0x0000010000ffff00ull, 0x0000010000ff00ffull, 0x0000010000ff0000ull, 0x0000010000ff0001ull,
    0x0000010000ff0100ull, 0x000001000000ffffull, 0x000001000000ff00ull, 0x000001000000ff01ull,
    0x00000100000000ffull, 0x0000010000000000ull, 0x0000010000000001ull, 0x00000100000001ffull,
    0x0000010000000100ull, 0x0000010000000101ull, 0x000001000001ff00ull, 0x00000100000100ffull,
    0x0000010000010000ull, 0x0000010000010001ull, 0x0000010000010100ull, 0x0000010001ffff00ull,
    0x0000010001ff0000ull, 0x0000010001ff0100ull, 0x000001000100ff00ull, 0x00000100010000ffull,
    0x0000010001000000ull, 0x0000010001000001ull, 0x00000100010001ffull, 0x0000010001000100ull,
    0x0000010001010000ull, 0x00000101ffff00ffull, 0x00000101ffff01ffull, 0x00000101ff000000ull,
    0x00000101ff000101ull, 0x00000101ff01ffffull, 0x00000101ff010000ull, 0x00000101ff010001ull,
    0x00000101ff010100ull, 0x0000010100ff0000ull, 0x0000010100ff01ffull, 0x0000010100ff0100ull,
    0x000001010000ff00ull, 0x0000010100000000ull, 0x0000010100000001ull, 0x00000101000001ffull,
    0x0000010100000100ull, 0x000001010001ff01ull, 0x0000010100010000ull, 0x00000101000101ffull,
    0x0000010100010101ull, 0x0000010101ffff00ull, 0x0000010101ff0101ull, 0x000001010100ff01ull,
    0x0000010101000000ull, 0x0000010101000001ull, 0x00000101010001ffull, 0x0000010101000101ull,
    0x000001010101ff00ull, 0x0001ffffffff0000ull, 0x0001ffffff0000ffull, 0x0001ffffff000001ull,
    0x0001ffffff000100ull, 0x0001ffffff010000ull, 0x0001ffff00ff00ffull, 0x0001ffff0000ffffull,
    0x0001ffff00000000ull, 0x0001ffff00000001ull, 0x0001ffff000001ffull, 0x0001ffff00000101ull,
    0x0001ffff0001ff00ull, 0x0001ffff000100ffull, 0x0001ffff00010001ull, 0x0001ffff00010100ull,
    0x0001ffff01ffff00ull, 0x0001ffff01000001ull, 0x0001ffff01010000ull, 0x0001ff00ffffff00ull,
    0x0001ff00ffff00ffull, 0x0001ff00ffff0001ull, 0x0001ff00ffff0100ull, 0x0001ff00ff00ff01ull,
    0x0001ff00ff000000ull, 0x0001ff00ff01ff00ull, 0x0001ff00ff01ff01ull, 0x0001ff00ff010001ull,
    0x0001ff00ff010100ull, 0x0001ff0000ff0000ull, 0x0001ff0000ff0100ull, 0x0001ff000000ff00ull,
    0x0001ff0000000000ull, 0x0001ff0000000001ull, 0x0001ff0000000100ull, 0x0001ff0000010000ull,
    0x0001ff0000010001ull, 0x0001ff0000010101ull, 0x0001ff0001ff00ffull, 0x0001ff0001ff0101ull,
    0x0001ff000100ff01ull, 0x0001ff0001000000ull, 0x0001ff000101ff00ull, 0x0001ff0001010001ull,
    0x0001ff0001010100ull, 0x0001ff01ff00ff00ull, 0x0001ff01ff000001ull, 0x0001ff01ff000100ull,
    0x0001ff0100ffffffull, 0x0001ff0100ffff00ull, 0x0001ff0100ff0001ull, 0x0001ff0100000000ull,
    0x0001ff0100000001ull, 0x0001ff01000001ffull, 0x0001ff010001ffffull, 0x0001ff0101ff0000ull,
    0x0001ff010100ff00ull, 0x0001ff0101000001ull, 0x0001ff0101010000ull, 0x000100ffff00ff00ull,
    0x000100ffff00ff01ull, 0x000100ffff000000ull, 0x000100ffff000001ull, 0x000100ffff000101ull,
    0x000100ffff01ff00ull, 0x000100ffff010001ull, 0x000100ffff010100ull, 0x000100ff00ffffffull,
    0x000100ff00ffff01ull, 0x000100ff00ff0000ull, 0x000100ff00ff01ffull, 0x000100ff00ff0101ull,
    0x000100ff0000ff00ull, 0x000100ff000000ffull, 0x000100ff00000000ull, 0x000100ff00000001ull,
    0x000100ff00000100ull, 0x000100ff00000101ull, 0x000100ff0001ffffull, 0x000100ff0001ff01ull,
    0x000100ff00010000ull, 0x000100ff01ff00ffull, 0x000100ff01ff0000ull, 0x000100ff01ff0100ull,
    0x000100ff0100ffffull, 0x000100ff0100ff01ull, 0x000100ff010000ffull, 0x000100ff01000000ull,
    0x000100ff01000001ull, 0x000100ff010001ffull, 0x000100ff01000101ull, 0x000100ff0101ff00ull,
    0x000100ff010100ffull, 0x000100ff01010100ull, 0x00010000ffff0000ull, 0x00010000ffff01ffull,
    0x00010000ffff0101ull, 0x00010000ff00ff00ull, 0x00010000ff000000ull, 0x00010000ff000001ull,
    0x00010000ff000100ull, 0x0001000000ff00ffull, 0x0001000000ff0000ull, 0x0001000000ff0001ull,
    0x0001000000ff0100ull, 0x000100000000ffffull, 0x000100000000ff00ull, 0x00010000000000ffull,
    0x0001000000000000ull, 0x0001000000000001ull, 0x0001000000000100ull, 0x000100000001ff00ull,
    0x00010000000100ffull, 0x0001000000010000ull, 0x0001000000010001ull, 0x0001000000010100ull,
    0x0001000001ff0001ull, 0x0001000001ff0100ull, 0x0001000001ff0101ull, 0x000100000100ff00ull,
    0x0001000001000000ull, 0x0001000001000001ull, 0x0001000001000100ull, 0x0001000001000101ull,
    0x000100000101ff01ull, 0x0001000001010000ull, 0x0001000001010001ull, 0x00010000010101ffull,
    0x00010001ffffff01ull, 0x00010001ffff0100ull, 0x00010001ff000000ull, 0x00010001ff01ffffull,
    0x00010001ff010001ull, 0x00010001ff0101ffull, 0x00010001ff010100ull, 0x0001000100ffffffull,
    0x0001000100ff0000ull, 0x0001000100ff01ffull, 0x0001000100ff0101ull, 0x000100010000ff00ull,
    0x00010001000000ffull, 0x0001000100000000ull, 0x0001000100000001ull, 0x00010001000001ffull,
    0x0001000100000101ull, 0x000100010001ffffull, 0x0001000100010000ull, 0x00010001000101ffull,
    0x0001000101ffffffull, 0x0001000101ffff01ull, 0x0001000101ff0000ull, 0x0001000101ff0101ull,
    0x00010001010000ffull, 0x0001000101000001ull, 0x00010001010001ffull, 0x0001000101000100ull,
    0x000100010101ffffull, 0x00010001010100ffull, 0x0001000101010001ull, 0x0001000101010101ull,
    0x000101ffff000001ull, 0x000101ffff000100ull, 0x000101ffff010000ull, 0x000101ff00ffff00ull,
    0x000101ff0000ff01ull, 0x000101ff00000000ull, 0x000101ff00000101ull, 0x000101ff0001ff00ull,
    0x000101ff00010100ull, 0x000101ff01ff0000ull, 0x000101ff0100ff00ull, 0x000101ff010001ffull,
    0x000101ff01010001ull, 0x00010100ffffff00ull, 0x00010100ffff00ffull, 0x00010100ff00ffffull,
    0x00010100ff000000ull, 0x00010100ff01ff00ull, 0x00010100ff0100ffull, 0x00010100ff010001ull,
    0x00010100ff010100ull, 0x0001010000ffffffull, 0x0001010000ffff00ull, 0x0001010000ff0000ull,
    0x0001010000ff0001ull, 0x0001010000ff01ffull, 0x000101000000ff00ull, 0x00010100000000ffull,
    0x0001010000000000ull, 0x0001010000000001ull, 0x0001010000000100ull, 0x000101000001ffffull,
    0x0001010000010000ull, 0x0001010000010101ull, 0x0001010001ffff01ull, 0x0001010001ff00ffull,
    0x0001010001ff0101ull, 0x0001010001000000ull, 0x000101000101ff00ull, 0x00010100010100ffull,
    0x0001010001010000ull, 0x0001010001010100ull, 0x00010101ff00ff00ull, 0x00010101ff000001ull,
    0x00010101ff0001ffull, 0x0001010100ffff00ull, 0x0001010100ff00ffull, 0x0001010100ff0100ull,
    0x000101010000ffffull, 0x0001010100000000ull, 0x00010101000001ffull, 0x0001010100000101ull,
    0x00010101000100ffull, 0x0001010100010000ull, 0x0001010100010100ull, 0x0001010101ff0001ull,
    0x00010101010000ffull, 0x00010101010001ffull, 0x0001010101000101ull, 0x0001010101010001ull,
    0x01ffffffffffffffull, 0x01ffffffffffff01ull, 0x01ffffffffff01ffull, 0x01ffffffffff0101ull,
    0x01ffffffff01ffffull, 0x01ffffffff01ff01ull, 0x01ffffffff0101ffull, 0x01ffffffff010101ull,
    0x01ffffff00ff0000ull, 0x01ffffff0000ffffull, 0x01ffffff0000ff00ull, 0x01ffffff000000ffull,
    0x01ffffff00000001ull, 0x01ffffff00000100ull, 0x01ffffff00010000ull, 0x01ffffff01ffffffull,
    0x01ffffff01ffff01ull, 0x01ffffff01ff01ffull, 0x01ffffff01ff0101ull, 0x01ffffff01000000ull,
    0x01ffffff0101ffffull, 0x01ffffff0101ff01ull, 0x01ffffff010101ffull, 0x01ffffff01010101ull,
    0x01ffff00ffff0000ull, 0x01ffff00ff00ff00ull, 0x01ffff00ff0000ffull, 0x01ffff00ff000001ull,
    0x01ffff00ff000100ull, 0x01ffff00ff010000ull, 0x01ffff0000ffff00ull, 0x01ffff0000ff00ffull,
    0x01ffff0000ff0100ull, 0x01ffff000000ffffull, 0x01ffff000000ff01ull, 0x01ffff0000000000ull,
    0x01ffff0000000001ull, 0x01ffff00000001ffull, 0x01ffff0000000100ull, 0x01ffff00000100ffull,
    0x01ffff0000010001ull, 0x01ffff0000010100ull, 0x01ffff0001ff0000ull, 0x01ffff0001ff0100ull,
    0x01ffff00010000ffull, 0x01ffff0001000001ull, 0x01ffff0001000100ull, 0x01ffff0001010000ull,
    0x01ffff01ffffffffull, 0x01ffff01ffffff01ull, 0x01ffff01ffff01ffull, 0x01ffff01ffff0101ull,
    0x01ffff01ff000000ull, 0x01ffff01ff01ffffull, 0x01ffff01ff01ff01ull, 0x01ffff01ff0101ffull,
    0x01ffff01ff010101ull, 0x01ffff010000ff00ull, 0x01ffff01000000ffull, 0x01ffff0100000100ull,
    0x01ffff0100010000ull, 0x01ffff0101ffffffull, 0x01ffff0101ffff01ull, 0x01ffff0101ff01ffull,
    0x01ffff0101ff0101ull, 0x01ffff0101000000ull, 0x01ffff010101ffffull, 0x01ffff010101ff01ull,
    0x01ffff01010101ffull, 0x01ffff0101010101ull, 0x01ff00ffff0000ffull, 0x01ff00ffff000100ull,
    0x01ff00ff00ffff00ull, 0x01ff00ff00ff00ffull, 0x01ff00ff0000ff00ull, 0x01ff00ff00000000ull,
    0x01ff00ff00000101ull, 0x01ff00ff0001ff00ull, 0x01ff00ff000100ffull, 0x01ff00ff00010100ull,
    0x01ff00ff010000ffull, 0x01ff00ff01000100ull, 0x01ff0000ffffff00ull, 0x01ff0000ffff0100ull,
    0x01ff0000ff00ff01ull, 0x01ff0000ff000000ull, 0x01ff0000ff000101ull, 0x01ff0000ff010001ull,
    0x01ff0000ff010100ull, 0x01ff000000ffffffull, 0x01ff000000ffff00ull, 0x01ff000000ff0000ull,
    0x01ff000000ff01ffull, 0x01ff00000000ff00ull, 0x01ff0000000000ffull, 0x01ff000000000000ull,
    0x01ff000000000001ull, 0x01ff000000000100ull, 0x01ff000000000101ull, 0x01ff000000010000ull,
    0x01ff000000010001ull, 0x01ff0000000101ffull, 0x01ff000000010101ull, 0x01ff000001ffff00ull,
    0x01ff000001ff00ffull, 0x01ff000001ff0001ull, 0x01ff000001ff0100ull, 0x01ff00000100ffffull,
    0x01ff00000100ff01ull, 0x01ff000001000000ull, 0x01ff0000010001ffull, 0x01ff000001010001ull,
    0x01ff0001ff00ff00ull, 0x01ff0001ff000001ull, 0x01ff0001ff000100ull, 0x01ff0001ff010000ull,
    0x01ff000100ffff00ull, 0x01ff000100ff00ffull, 0x01ff000100ff0100ull, 0x01ff000100ff0101ull,
    0x01ff00010000ffffull, 0x01ff000100000000ull, 0x01ff000100000100ull, 0x01ff000100000101ull,
    0x01ff00010001ff00ull, 0x01ff000100010001ull, 0x01ff000100010101ull, 0x01ff000101ff0000ull,
    0x01ff00010100ff00ull, 0x01ff000101000101ull, 0x01ff0001010100ffull, 0x01ff01ffffffffffull,
    0x01ff01ffffffff01ull, 0x01ff01ffffff01ffull, 0x01ff01ffffff0101ull, 0x01ff01ffff000000ull,
    0x01ff01ffff01ffffull, 0x01ff01ffff01ff01ull, 0x01ff01ffff0101ffull, 0x01ff01ffff010101ull,
    0x01ff01ff00ffff00ull, 0x01ff01ff00ff0000ull, 0x01ff01ff0000ff00ull, 0x01ff01ff000000ffull,
    0x01ff01ff00000100ull, 0x01ff01ff00010000ull, 0x01ff01ff00010100ull, 0x01ff01ff01ffffffull,
    0x01ff01ff01ffff01ull, 0x01ff01ff01ff01ffull, 0x01ff01ff01ff0101ull, 0x01ff01ff01000000ull,
    0x01ff01ff0101ffffull, 0x01ff01ff0101ff01ull, 0x01ff01ff010101ffull, 0x01ff01ff01010101ull,
    0x01ff0100ffff0000ull, 0x01ff0100ffff0001ull, 0x01ff0100ff00ff00ull, 0x01ff0100ff0000ffull,
    0x01ff0100ff000001ull, 0x01ff0100ff010000ull, 0x01ff010000ffff00ull, 0x01ff010000ff00ffull,
    0x01ff010000ff0001ull, 0x01ff010000ff0100ull, 0x01ff01000000ffffull, 0x01ff01000000ff01ull,
    0x01ff010000000000ull, 0x01ff010000000101ull, 0x01ff01000001ff00ull, 0x01ff0100000100ffull,
    0x01ff010001ff0000ull, 0x01ff010001000001ull, 0x01ff010001000100ull, 0x01ff010001010000ull,
    0x01ff0101ffffffffull, 0x01ff0101ffffff01ull, 0x01ff0101ffff01ffull, 0x01ff0101ffff0101ull,
    0x01ff0101ff000000ull, 0x01ff0101ff01ffffull, 0x01ff0101ff01ff01ull, 0x01ff0101ff0101ffull,
    0x01ff0101ff010101ull, 0x01ff010100ff0000ull, 0x01ff01010000ff00ull, 0x01ff0101000000ffull,
    0x01ff010100000001ull, 0x01ff010101ffffffull, 0x01ff010101ffff01ull, 0x01ff010101ff01ffull,
    0x01ff010101ff0101ull, 0x01ff010101000000ull, 0x01ff01010101ffffull, 0x01ff01010101ff01ull,
    0x01ff0101010101ffull, 0x01ff010101010101ull, 0x0100ffffffff0000ull, 0x0100ffffff00ff00ull,
    0x0100ffffff000001ull, 0x0100ffffff0001ffull, 0x0100ffffff000100ull, 0x0100ffffff010000ull,
    0x0100ffff00ffff00ull, 0x0100ffff00ff0001ull, 0x0100ffff00ff0100ull, 0x0100ffff00000000ull,
    0x0100ffff000001ffull, 0x0100ffff00000101ull, 0x0100ffff00010100ull, 0x0100ffff00010101ull,
    0x0100ffff01ff0000ull, 0x0100ffff0100ff00ull, 0x0100ffff010000ffull, 0x0100ffff01000001ull,
    0x0100ffff01000100ull, 0x0100ffff01010000ull, 0x0100ff00ffffff00ull, 0x0100ff00ffff00ffull,
    0x0100ff00ffff0001ull, 0x0100ff00ffff0100ull, 0x0100ff00ff00ffffull, 0x0100ff00ff000000ull,
    0x0100ff00ff0001ffull, 0x0100ff00ff000101ull, 0x0100ff00ff01ff00ull, 0x0100ff00ff0100ffull,
    0x0100ff00ff010001ull, 0x0100ff00ff010100ull, 0x0100ff0000ffffffull, 0x0100ff0000ff0000ull,
    0x0100ff000000ffffull, 0x0100ff000000ff00ull, 0x0100ff00000000ffull, 0x0100ff0000000000ull,
    0x0100ff0000000001ull, 0x0100ff0000000100ull, 0x0100ff000001ff01ull, 0x0100ff0000010000ull,
    0x0100ff0001ff00ffull, 0x0100ff0001ff0001ull, 0x0100ff000100ff01ull, 0x0100ff0001000000ull,
    0x0100ff00010001ffull, 0x0100ff000101ff00ull, 0x0100ff00010100ffull, 0x0100ff0001010001ull,
    0x0100ff0001010100ull, 0x0100ff01ffff0000ull, 0x0100ff01ff00ff00ull, 0x0100ff01ff0000ffull,
    0x0100ff01ff000100ull, 0x0100ff01ff010000ull, 0x0100ff0100ff00ffull, 0x0100ff0100ff0001ull,
    0x0100ff0100ff0100ull, 0x0100ff010000ffffull, 0x0100ff010000ff01ull, 0x0100ff0100000000ull,
    0x0100ff01000001ffull, 0x0100ff0100010001ull, 0x0100ff0100010100ull, 0x0100ff0101ff0000ull,
    0x0100ff01010000ffull, 0x0100ff0101000001ull, 0x0100ff0101010100ull, 0x010000ffffffff00ull,
    0x010000ffffff00ffull, 0x010000ffffff0001ull, 0x010000ffff00ffffull, 0x010000ffff000000ull,
    0x010000ffff0001ffull, 0x010000ffff010001ull, 0x010000ff00ffffffull, 0x010000ff00ff0101ull,
    0x010000ff0000ff00ull, 0x010000ff000000ffull, 0x010000ff00000000ull, 0x010000ff00000001ull,
    0x010000ff000001ffull, 0x010000ff00000100ull, 0x010000ff0001ffffull, 0x010000ff0001ff00ull,
    0x010000ff0001ff01ull, 0x010000ff00010000ull, 0x010000ff01ff00ffull, 0x010000ff01ff0001ull,
    0x010000ff0100ff01ull, 0x010000ff010000ffull, 0x010000ff01000000ull, 0x010000ff010001ffull,
    0x010000ff0101ff00ull, 0x010000ff01010100ull, 0x01000000ffffffffull, 0x01000000ffff0000ull,
    0x01000000ffff01ffull, 0x01000000ffff0101ull, 0x01000000ff00ffffull, 0x01000000ff00ff00ull,
    0x01000000ff0000ffull, 0x01000000ff000000ull, 0x01000000ff000001ull, 0x01000000ff000100ull,
    0x01000000ff01ff00ull, 0x01000000ff010000ull, 0x01000000ff010100ull, 0x01000000ff010101ull,
    0x0100000000ffff00ull, 0x0100000000ff00ffull, 0x0100000000ff0000ull, 0x0100000000ff0001ull,
    0x0100000000ff0100ull, 0x010000000000ffffull, 0x010000000000ff00ull, 0x010000000000ff01ull,
    0x01000000000000ffull, 0x0100000000000000ull, 0x0100000000000001ull, 0x01000000000001ffull,
    0x0100000000000100ull, 0x0100000000000101ull, 0x010000000001ff00ull, 0x01000000000100ffull,
    0x0100000000010000ull, 0x0100000000010001ull, 0x0100000000010100ull, 0x0100000001ffff00ull,
    0x0100000001ff0000ull, 0x0100000001ff01ffull, 0x010000000100ff00ull, 0x010000000100ff01ull,
    0x01000000010000ffull, 0x0100000001000000ull, 0x0100000001000001ull, 0x0100000001000100ull,
    0x0100000001000101ull, 0x010000000101ffffull, 0x010000000101ff01ull, 0x0100000001010000ull,
    0x01000000010101ffull, 0x0100000001010101ull, 0x01000001ffffff00ull, 0x01000001ffff00ffull,
    0x01000001ff00ffffull, 0x01000001ff000000ull, 0x01000001ff000100ull, 0x01000001ff01ffffull,
    0x01000001ff010001ull, 0x01000001ff010100ull, 0x0100000100ff0000ull, 0x0100000100ff01ffull,
    0x0100000100ff0100ull, 0x010000010000ff00ull, 0x010000010000ff01ull, 0x0100000100000000ull,
    0x0100000100000001ull, 0x0100000100000100ull, 0x0100000100010000ull, 0x01000001000101ffull,
    0x0100000101ffff01ull, 0x0100000101ff00ffull, 0x0100000101ff0100ull, 0x0100000101ff0101ull,
    0x010000010100ff01ull, 0x01000001010000ffull, 0x0100000101000000ull, 0x01000001010100ffull,
    0x0100000101010001ull, 0x0100000101010100ull, 0x010001ffffff0000ull, 0x010001ffff000001ull,
    0x010001ffff000100ull, 0x010001ffff010000ull, 0x010001ff00ffff00ull, 0x010001ff00ff0001ull,
    0x010001ff0000ffffull, 0x010001ff0000ff01ull, 0x010001ff00000000ull, 0x010001ff00000001ull,
    0x010001ff00000101ull, 0x010001ff000100ffull, 0x010001ff00010000ull, 0x010001ff01ff0000ull,
    0x010001ff0100ff00ull, 0x010001ff01000001ull, 0x010001ff01000100ull, 0x010001ff01010000ull,
    0x01000100ffff00ffull, 0x01000100ffff0001ull, 0x01000100ffff0100ull, 0x01000100ff00ffffull,
    0x01000100ff00ff01ull, 0x01000100ff000000ull, 0x01000100ff0001ffull, 0x01000100ff000101ull,
    0x01000100ff01ffffull, 0x01000100ff01ff00ull, 0x01000100ff0100ffull, 0x01000100ff010001ull,
    0x0100010000ffffffull, 0x0100010000ffff01ull, 0x0100010000ff0000ull, 0x0100010000ff01ffull,
    0x0100010000ff0101ull, 0x010001000000ff00ull, 0x01000100000000ffull, 0x0100010000000000ull,
    0x0100010000000001ull, 0x0100010000000100ull, 0x010001000001ff01ull, 0x0100010000010000ull,
    0x0100010000010001ull, 0x0100010000010101ull, 0x0100010001ffff00ull, 0x0100010001ff00ffull,
    0x010001000100ffffull, 0x010001000100ff01ull, 0x0100010001000000ull, 0x0100010001000101ull,
    0x010001000101ff00ull, 0x0100010001010001ull, 0x01000101ffff0000ull, 0x01000101ff000000ull,
    0x01000101ff010000ull, 0x0100010100ff00ffull, 0x0100010100ff0001ull, 0x0100010100ff0100ull,
    0x010001010000ffffull, 0x0100010100000000ull, 0x01000101000001ffull, 0x010001010001ff00ull,
    0x0100010101ff0000ull, 0x010001010100ff00ull, 0x01000101010000ffull, 0x0100010101000000ull,
    0x0100010101000001ull, 0x0101ffffffffffffull, 0x0101ffffffffff01ull, 0x0101ffffffff01ffull,
    0x0101ffffffff0101ull, 0x0101ffffff000000ull, 0x0101ffffff01ffffull, 0x0101ffffff01ff01ull,
    0x0101ffffff0101ffull, 0x0101ffffff010101ull, 0x0101ffff00ff0000ull, 0x0101ffff0000ff00ull,
    0x0101ffff000000ffull, 0x0101ffff00000001ull, 0x0101ffff00000100ull, 0x0101ffff01ffffffull,
    0x0101ffff01ffff01ull, 0x0101ffff01ff01ffull, 0x0101ffff01ff0101ull, 0x0101ffff01000000ull,
    0x0101ffff0101ffffull, 0x0101ffff0101ff01ull, 0x0101ffff010101ffull, 0x0101ffff01010101ull,
    0x0101ff00ffff0000ull, 0x0101ff00ffff0100ull, 0x0101ff00ff00ff00ull, 0x0101ff00ff0000ffull,
    0x0101ff00ff000001ull, 0x0101ff00ff000100ull, 0x0101ff00ff000101ull, 0x0101ff0000ff0001ull,
    0x0101ff0000ff0100ull, 0x0101ff000000ff00ull, 0x0101ff0000000000ull, 0x0101ff00000001ffull,
    0x0101ff0000000101ull, 0x0101ff000001ff00ull, 0x0101ff00000100ffull, 0x0101ff0001ff0000ull,
    0x0101ff000100ffffull, 0x0101ff000100ff01ull, 0x0101ff0001000001ull, 0x0101ff0001000100ull,
    0x0101ff01ffffff01ull, 0x0101ff01ffff01ffull, 0x0101ff01ffff0101ull, 0x0101ff01ff00ffffull,
    0x0101ff01ff000100ull, 0x0101ff01ff01ff01ull, 0x0101ff01ff0101ffull, 0x0101ff01ff010101ull,
    0x0101ff0100ff0000ull, 0x0101ff010000ff00ull, 0x0101ff0100000001ull, 0x0101ff0100000100ull,
    0x0101ff0100010000ull, 0x0101ff0101ffffffull, 0x0101ff0101ffff01ull, 0x0101ff0101ff01ffull,
    0x0101ff0101ff0101ull, 0x0101ff0101000000ull, 0x0101ff010101ffffull, 0x0101ff010101ff01ull,
    0x0101ff01010101ffull, 0x0101ff0101010101ull, 0x010100ffff000100ull, 0x010100ffff010000ull,
    0x010100ff00ffff00ull, 0x010100ff00ff00ffull, 0x010100ff0000ffffull, 0x010100ff000000ffull,
    0x010100ff00000000ull, 0x010100ff000001ffull, 0x010100ff00000101ull, 0x010100ff0001ff00ull,
    0x010100ff00010000ull, 0x010100ff00010001ull, 0x010100ff000101ffull, 0x010100ff00010100ull,
    0x010100ff01ff0000ull, 0x01010000ffff0001ull, 0x01010000ffff0100ull, 0x01010000ff00ffffull,
    0x01010000ff00ff01ull, 0x01010000ff000000ull, 0x01010000ff0001ffull, 0x01010000ff010001ull,
    0x01010000ff010100ull, 0x0101000000ffff01ull, 0x0101000000ff0000ull, 0x010100000000ff00ull,
    0x01010000000000ffull, 0x0101000000000000ull, 0x0101000000000001ull, 0x0101000000000100ull,
    0x0101000000010000ull, 0x0101000000010101ull, 0x0101000001ffff00ull, 0x0101000001ff00ffull,
    0x0101000001ff0000ull, 0x0101000001ff0001ull, 0x0101000001ff0100ull, 0x010100000100ff01ull,
    0x0101000001000000ull, 0x01010000010001ffull, 0x01010001ffff0000ull, 0x01010001ff00ff00ull,
    0x01010001ff000001ull, 0x01010001ff000101ull, 0x01010001ff01ff00ull, 0x01010001ff010000ull,
    0x0101000100ff00ffull, 0x0101000100ff0001ull, 0x0101000100ff0101ull, 0x010100010000ff01ull,
    0x0101000100000000ull, 0x0101000100000001ull, 0x01010001000001ffull, 0x010100010001ffffull,
    0x010100010001ff01ull, 0x0101000101ff0001ull, 0x010100010100ffffull, 0x0101000101000000ull,
    0x0101000101000001ull, 0x0101000101000100ull, 0x010100010101ff00ull, 0x01010001010100ffull,
    0x0101000101010001ull, 0x010101ffffffffffull, 0x010101ffffffff01ull, 0x010101ffffff01ffull,
    0x010101ffffff0101ull, 0x010101ffff01ffffull, 0x010101ffff01ff01ull, 0x010101ffff0101ffull,
    0x010101ffff010101ull, 0x010101ff0000ff00ull, 0x010101ff000000ffull, 0x010101ff00000001ull,
    0x010101ff00000100ull, 0x010101ff01ffffffull, 0x010101ff01ffff01ull, 0x010101ff01ff01ffull,
    0x010101ff01ff0101ull, 0x010101ff01000000ull, 0x010101ff0101ffffull, 0x010101ff0101ff01ull,
    0x010101ff010101ffull, 0x010101ff01010101ull, 0x01010100ffff0000ull, 0x01010100ff0000ffull,
    0x01010100ff000100ull, 0x01010100ff01ff00ull, 0x01010100ff010000ull, 0x0101010000ffff00ull,
    0x010101000000ffffull, 0x0101010000000000ull, 0x0101010000000101ull, 0x010101000001ff00ull,
    0x0101010000010001ull, 0x0101010000010100ull, 0x010101000100ffffull, 0x0101010001000001ull,
    0x01010101ffffffffull, 0x01010101ffffff01ull, 0x01010101ffff01ffull, 0x01010101ffff0101ull,
    0x01010101ff01ffffull, 0x01010101ff01ff01ull, 0x01010101ff0101ffull, 0x01010101ff010101ull,
    0x010101010000ff00ull, 0x01010101000000ffull, 0x0101010100000001ull, 0x0101010101ffffffull,
    0x0101010101ffff01ull, 0x0101010101ff01ffull, 0x0101010101ff0101ull, 0x0101010101000000ull,
    0x010101010101ffffull, 0x010101010101ff01ull, 0x01010101010101ffull, 0x0101010101010101ull,
};

// Whether `ggml_type` is one of the types `gguf_iq_value_dev` decodes.
__host__ __device__ __forceinline__ bool gguf_is_iq_grid_type_hd(uint32_t ggml_type) {
    return ggml_type == 16u || ggml_type == 17u || ggml_type == 18u || ggml_type == 19u
        || ggml_type == 21u || ggml_type == 22u || ggml_type == 29u;
}

// Element `e` of a 256-element block of IQ2_XXS (16), IQ2_XS (17), IQ3_XXS (18), IQ1_S (19),
// IQ3_S (21), IQ2_S (22) or IQ1_M (29), as `dequant_one_block_f32` of the GGUF reader gives
// it. A block is 32 groups of eight elements; a group has a scale, a codebook entry of eight
// values (two entries of four in the IQ3 types) and, in the IQ2 and IQ3 types, eight signs.
__device__ __forceinline__ float gguf_iq_value_dev(uint32_t ggml_type, const uint8_t* blk, int e) {
    const int g = e >> 3;
    const int j = e & 7;
    const int ib = g >> 2;
    const int l = g & 3;
    const auto u16_at = [blk](int at) -> uint32_t {
        return static_cast<uint32_t>(blk[at]) | (static_cast<uint32_t>(blk[at + 1]) << 8);
    };
    const auto u32_at = [blk](int at) -> uint32_t {
        return static_cast<uint32_t>(blk[at]) | (static_cast<uint32_t>(blk[at + 1]) << 8)
            | (static_cast<uint32_t>(blk[at + 2]) << 16) | (static_cast<uint32_t>(blk[at + 3]) << 24);
    };
    // The sign bits of a group for a 7-bit sign index: the index with its parity above it.
    const auto signs_of = [](uint32_t index) -> uint32_t {
        return index | ((static_cast<uint32_t>(__popc(index)) & 1u) << 7);
    };
    if (ggml_type == 19u || ggml_type == 29u) {
        float scale;
        uint32_t index;
        bool down;
        if (ggml_type == 19u) {
            const uint32_t qh = u16_at(34 + 2 * ib);
            scale = half_le_bytes_to_f32(blk[0], blk[1]) * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
            index = static_cast<uint32_t>(blk[2 + g]) | (((qh >> (3 * l)) & 7u) << 8);
            down = (qh & 0x8000u) != 0u;
        } else {
            const uint32_t s0 = u16_at(48), s1 = u16_at(50), s2 = u16_at(52), s3 = u16_at(54);
            const uint32_t d_bits = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
            const float d = half_le_bytes_to_f32(static_cast<uint8_t>(d_bits & 0xFFu), static_cast<uint8_t>(d_bits >> 8));
            const uint32_t nibble = static_cast<uint32_t>(blk[32 + 2 * ib + (l >> 1)]) >> (4 * (l & 1));
            const uint32_t s = (u16_at(48 + 2 * (ib >> 1)) >> (6 * (ib & 1) + 3 * (l >> 1))) & 7u;
            scale = d * static_cast<float>(2u * s + 1u);
            index = static_cast<uint32_t>(blk[g]) | ((nibble & 7u) << 8);
            down = (nibble & 8u) != 0u;
        }
        const int value = static_cast<int8_t>(static_cast<uint8_t>(iq1s_grid_dev[index] >> (8 * j)));
        return scale * (static_cast<float>(value) + (down ? -0.125f : 0.125f));
    }
    const float d = half_le_bytes_to_f32(blk[0], blk[1]);
    float scale = 0.0f;
    uint32_t magnitude = 0u;
    uint32_t signs = 0u;
    switch (ggml_type) {
        case 16u: {
            const uint32_t aux = u32_at(2 + 8 * ib + 4);
            scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
            magnitude = static_cast<uint32_t>(iq2xxs_grid_dev[blk[2 + 8 * ib + l]] >> (8 * j));
            signs = signs_of((aux >> (7 * l)) & 127u);
            break;
        }
        case 17u: {
            const uint32_t q = u16_at(2 + 2 * g);
            const uint32_t s = blk[66 + ib];
            scale = d * (0.5f + static_cast<float>(l < 2 ? (s & 0x0Fu) : (s >> 4))) * 0.25f;
            magnitude = static_cast<uint32_t>(iq2xs_grid_dev[q & 511u] >> (8 * j));
            signs = signs_of(q >> 9);
            break;
        }
        case 22u: {
            const uint32_t high = (static_cast<uint32_t>(blk[66 + ib]) << (8 - 2 * l)) & 0x300u;
            const uint32_t s = blk[74 + ib];
            scale = d * (0.5f + static_cast<float>(l < 2 ? (s & 0x0Fu) : (s >> 4))) * 0.25f;
            magnitude = static_cast<uint32_t>(iq2s_grid_dev[static_cast<uint32_t>(blk[2 + g]) | high] >> (8 * j));
            signs = blk[34 + g];
            break;
        }
        case 18u: {
            const uint32_t aux = u32_at(66 + 4 * ib);
            scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
            magnitude = iq3xxs_grid_dev[blk[2 + 2 * g + (j >> 2)]] >> (8 * (j & 3));
            signs = signs_of((aux >> (7 * l)) & 127u);
            break;
        }
        case 21u: {
            const uint32_t ninth = (static_cast<uint32_t>(blk[66 + ib]) << ((j < 4 ? 8 : 7) - 2 * l)) & 256u;
            const uint32_t s = (static_cast<uint32_t>(blk[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 0x0Fu;
            scale = d * static_cast<float>(1u + 2u * s);
            magnitude = iq3s_grid_dev[static_cast<uint32_t>(blk[2 + 2 * g + (j >> 2)]) | ninth] >> (8 * (j & 3));
            signs = blk[74 + g];
            break;
        }
    }
    const float value = scale * static_cast<float>(magnitude & 0xFFu);
    return ((signs >> j) & 1u) ? -value : value;
}

__host__ __device__ __forceinline__ bool gguf_block_info_hd(uint32_t ggml_type, int& blk_elems, int& blk_bytes) {
    switch (ggml_type) {
        case 2u:  blk_elems = 32;  blk_bytes = 18;  return true; // Q4_0
        case 3u:  blk_elems = 32;  blk_bytes = 20;  return true; // Q4_1
        case 6u:  blk_elems = 32;  blk_bytes = 22;  return true; // Q5_0
        case 7u:  blk_elems = 32;  blk_bytes = 24;  return true; // Q5_1
        case 8u:  blk_elems = 32;  blk_bytes = 34;  return true; // Q8_0
        case 10u: blk_elems = 256; blk_bytes = 84;  return true; // Q2_K
        case 11u: blk_elems = 256; blk_bytes = 110; return true; // Q3_K
        case 12u: blk_elems = 256; blk_bytes = 144; return true; // Q4_K
        case 13u: blk_elems = 256; blk_bytes = 176; return true; // Q5_K
        case 14u: blk_elems = 256; blk_bytes = 210; return true; // Q6_K
        case 16u: blk_elems = 256; blk_bytes = 66;  return true; // IQ2_XXS
        case 17u: blk_elems = 256; blk_bytes = 74;  return true; // IQ2_XS
        case 18u: blk_elems = 256; blk_bytes = 98;  return true; // IQ3_XXS
        case 19u: blk_elems = 256; blk_bytes = 50;  return true; // IQ1_S
        case 20u: blk_elems = 32;  blk_bytes = 18;  return true; // IQ4_NL
        case 21u: blk_elems = 256; blk_bytes = 110; return true; // IQ3_S
        case 22u: blk_elems = 256; blk_bytes = 82;  return true; // IQ2_S
        case 23u: blk_elems = 256; blk_bytes = 136; return true; // IQ4_XS
        case 29u: blk_elems = 256; blk_bytes = 56;  return true; // IQ1_M
        default:  blk_elems = 0;   blk_bytes = 0;   return false;
    }
}

__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d_sc, uint8_t& m_sc) {
    if (j < 4) {
        d_sc = q[j] & 63u;
        m_sc = q[j + 4] & 63u;
    } else {
        d_sc = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m_sc = static_cast<uint8_t>((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

template <typename OutT>
__global__ void __launch_bounds__(256) gguf_dequant_tile_kernel(
    const uint8_t* __restrict__ raw_blocks,
    uint32_t ggml_type,
    int blk_elems,
    int blk_bytes,
    OutT* __restrict__ out_tile,
    int64_t start_block,
    int64_t total_tile_blocks,
    // With `row_ids`, output row `t` is the matrix row `row_ids[t]` clamped to
    // `[0, row_limit)` instead of row `t` after `start_block`.
    const int32_t* __restrict__ row_ids,
    int blks_per_row,
    int row_limit
) {
    const int64_t warp_idx = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) >> 5;
    if (warp_idx >= total_tile_blocks) return;
    const int lane = threadIdx.x & 31;

    const uint8_t* blk;
    if (row_ids != nullptr) {
        const int64_t t = warp_idx / blks_per_row;
        int32_t row = row_ids[t];
        if (row < 0) row = 0;
        if (row >= row_limit) row = row_limit - 1;
        blk = raw_blocks + (static_cast<int64_t>(row) * blks_per_row + (warp_idx - t * blks_per_row)) * blk_bytes;
    } else {
        blk = raw_blocks + (start_block + warp_idx) * blk_bytes;
    }
    OutT* dst = out_tile + warp_idx * blk_elems;

    switch (ggml_type) {
        case 8u: { // Q8_0 (32 elems, 34 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const float v = static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d;
            dst[lane] = from_f32_q4<OutT>(v);
            break;
        }
        case 2u: { // Q4_0 (32 elems, 18 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint8_t b = blk[2 + (lane & 15)];
            const int q = ((lane < 16) ? (b & 0x0Fu) : (b >> 4)) - 8;
            dst[lane] = from_f32_q4<OutT>(static_cast<float>(q) * d);
            break;
        }
        case 3u: { // Q4_1 (32 elems, 20 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const float m = half_le_bytes_to_f32(blk[2], blk[3]);
            const uint8_t b = blk[4 + (lane & 15)];
            const int q = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
            dst[lane] = from_f32_q4<OutT>(static_cast<float>(q) * d + m);
            break;
        }
        case 6u: { // Q5_0 (32 elems, 22 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint32_t qh = static_cast<uint32_t>(blk[2])
                | (static_cast<uint32_t>(blk[3]) << 8)
                | (static_cast<uint32_t>(blk[4]) << 16)
                | (static_cast<uint32_t>(blk[5]) << 24);
            const uint8_t b = blk[6 + (lane & 15)];
            const int lo4 = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
            const int hi1 = static_cast<int>(((qh >> lane) & 1u) << 4);
            dst[lane] = from_f32_q4<OutT>(static_cast<float>((lo4 | hi1) - 16) * d);
            break;
        }
        case 7u: { // Q5_1 (32 elems, 24 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const float m = half_le_bytes_to_f32(blk[2], blk[3]);
            const uint32_t qh = static_cast<uint32_t>(blk[4])
                | (static_cast<uint32_t>(blk[5]) << 8)
                | (static_cast<uint32_t>(blk[6]) << 16)
                | (static_cast<uint32_t>(blk[7]) << 24);
            const uint8_t b = blk[8 + (lane & 15)];
            const int lo4 = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
            const int hi1 = static_cast<int>(((qh >> lane) & 1u) << 4);
            dst[lane] = from_f32_q4<OutT>(static_cast<float>(lo4 | hi1) * d + m);
            break;
        }
        case 12u: { // Q4_K (256 elems, 144 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const float dmin = half_le_bytes_to_f32(blk[2], blk[3]);
            const uint8_t* scales = blk + 4;
            const uint8_t* qs = blk + 16;
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
                const float d1 = d * static_cast<float>(sc1);
                const float min1 = dmin * static_cast<float>(m1);
                const float d2 = d * static_cast<float>(sc2);
                const float min2 = dmin * static_cast<float>(m2);
                const uint8_t qv = qs[chunk * 32 + lane];
                dst[chunk * 64 + lane] = from_f32_q4<OutT>(d1 * static_cast<float>(qv & 0x0Fu) - min1);
                dst[chunk * 64 + 32 + lane] = from_f32_q4<OutT>(d2 * static_cast<float>(qv >> 4) - min2);
            }
            break;
        }
        case 13u: { // Q5_K (256 elems, 176 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const float dmin = half_le_bytes_to_f32(blk[2], blk[3]);
            const uint8_t* scales = blk + 4;
            const uint8_t* qh = blk + 16;
            const uint8_t* qs = blk + 48;
            const uint8_t qhl = qh[lane];
            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
                get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
                const float d1 = d * static_cast<float>(sc1);
                const float min1 = dmin * static_cast<float>(m1);
                const float d2 = d * static_cast<float>(sc2);
                const float min2 = dmin * static_cast<float>(m2);
                const uint8_t qv = qs[chunk * 32 + lane];
                const float h1 = (qhl & (1u << (chunk * 2))) ? 16.0f : 0.0f;
                const float h2 = (qhl & (2u << (chunk * 2))) ? 16.0f : 0.0f;
                dst[chunk * 64 + lane] = from_f32_q4<OutT>(d1 * (static_cast<float>(qv & 0x0Fu) + h1) - min1);
                dst[chunk * 64 + 32 + lane] = from_f32_q4<OutT>(d2 * (static_cast<float>(qv >> 4) + h2) - min2);
            }
            break;
        }
        case 14u: { // Q6_K (256 elems, 210 bytes)
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const uint8_t* scales = blk + 192;
            const float d = half_le_bytes_to_f32(blk[208], blk[209]);
            const int is = lane >> 4;
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint8_t* ql_b = ql + nh * 64;
                const uint8_t* qh_b = qh + nh * 32;
                const uint8_t* sc_b = scales + nh * 8;
                OutT* o_b = dst + nh * 128;
                const uint8_t ql0 = ql_b[lane];
                const uint8_t ql1 = ql_b[lane + 32];
                const uint8_t qhv = qh_b[lane];
                const int q1 = static_cast<int>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                const int q3 = static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
                const int q4 = static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
                o_b[lane]      = from_f32_q4<OutT>(d * static_cast<float>(static_cast<int8_t>(sc_b[is]))     * static_cast<float>(q1));
                o_b[lane + 32] = from_f32_q4<OutT>(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 2])) * static_cast<float>(q2));
                o_b[lane + 64] = from_f32_q4<OutT>(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 4])) * static_cast<float>(q3));
                o_b[lane + 96] = from_f32_q4<OutT>(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 6])) * static_cast<float>(q4));
            }
            break;
        }
        case 10u: { // Q2_K (256 elems, 84 bytes)
            const uint8_t* scales = blk;
            const uint8_t* qs = blk + 16;
            const float d = half_le_bytes_to_f32(blk[80], blk[81]);
            const float dmin = half_le_bytes_to_f32(blk[82], blk[83]);
            const int is_sub = lane >> 4;
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint8_t qv = qs[nh * 32 + lane];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const uint8_t sc = scales[nh * 8 + s * 2 + is_sub];
                    const float dl = d * static_cast<float>(sc & 0x0Fu);
                    const float ml = dmin * static_cast<float>(sc >> 4);
                    dst[nh * 128 + s * 32 + lane] =
                        from_f32_q4<OutT>(dl * static_cast<float>((qv >> (s * 2)) & 3u) - ml);
                }
            }
            break;
        }
        case 11u: { // Q3_K (256 elems, 110 bytes)
            const uint8_t* hmask = blk;
            const uint8_t* qs = blk + 32;
            const uint8_t* scales = blk + 96;
            const float d = half_le_bytes_to_f32(blk[108], blk[109]);
            const uint8_t hm = hmask[lane];
            const int is_sub = lane >> 4;
            #pragma unroll
            for (int nh = 0; nh < 2; ++nh) {
                const uint8_t qv = qs[nh * 32 + lane];
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    const int is = nh * 8 + s * 2 + is_sub;
                    const int lsc = (scales[is & 7] >> ((is >> 3) * 4)) & 0x0F;
                    const int hsc = (scales[8 + (is & 3)] >> ((is >> 2) * 2)) & 0x03;
                    const int sc_signed = (lsc | (hsc << 4)) - 32;
                    const int low2 = static_cast<int>((qv >> (s * 2)) & 3u);
                    const int hi_sub = ((hm >> (nh * 4 + s)) & 1u) ? 0 : 4;
                    dst[nh * 128 + s * 32 + lane] = from_f32_q4<OutT>(
                        d * static_cast<float>(sc_signed) * static_cast<float>(low2 - hi_sub)
                    );
                }
            }
            break;
        }
        case 20u: { // IQ4_NL (32 elems, 18 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint8_t b = blk[2 + (lane & 15)];
            const uint32_t nib = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
            dst[lane] = from_f32_q4<OutT>(d * static_cast<float>(iq4nl_val_dev(nib)));
            break;
        }
        case 23u: { // IQ4_XS (256 elems, 136 bytes)
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint16_t scales_h = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            const uint32_t sub_half = static_cast<uint32_t>(lane >> 4);
            const int j = lane & 15;
            #pragma unroll
            for (int ib = 0; ib < 8; ++ib) {
                const int sl = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
                const int sh = (scales_h >> (2 * ib)) & 0x03;
                const float dl = d * static_cast<float>((sl | (sh << 4)) - 32);
                const uint8_t qb = qs[ib * 16 + j];
                const uint32_t nib = (sub_half == 0u) ? (qb & 0x0Fu) : (qb >> 4);
                dst[ib * 32 + lane] = from_f32_q4<OutT>(dl * static_cast<float>(iq4nl_val_dev(nib)));
            }
            break;
        }
        default: {
            if (gguf_is_iq_grid_type_hd(ggml_type)) {
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    dst[m * 32 + lane] = from_f32_q4<OutT>(gguf_iq_value_dev(ggml_type, blk, m * 32 + lane));
                }
            }
            break;
        }
    }
}

// `X` is the type of `x` and `A` the type the row is computed and written in: both BF16, or
// `x` FP32 or FP16 with `A` FP32, where nothing between the input and the output is rounded.
template <int ACT_MODE, typename X, typename A>
__global__ void __launch_bounds__(256) gguf_gemv_fused_kernel(
    const X* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const uint8_t* __restrict__ raw_blocks,
    uint32_t ggml_type,
    int blk_elems,
    int blk_bytes,
    const __nv_bfloat16* __restrict__ bias,
    const A* __restrict__ residual,
    A* __restrict__ out,
    int N,
    int K
) {
    extern __shared__ __align__(16) unsigned char s_x_gguf_raw[];
    A* s_x_gguf = reinterpret_cast<A*>(s_x_gguf_raw);
    __shared__ float s_red[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += 256) {
            float v = to_f32_q4(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < 8) ? s_red[lane] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        __syncthreads();
        const float rstd = s_red[0];
        for (int c = tid; c < K; c += 256) {
            float v = to_f32_q4(x[c]) * rstd;
            float wv = rms_w ? to_f32_q4(rms_w[c]) : 1.0f;
            s_x_gguf[c] = from_f32_q4<A>(to_f32_q4(from_f32_q4<A>(v)) * wv);
        }
    } else if constexpr (ACT_MODE == 1) {
        for (int c = tid; c < K; c += 256) {
            float g = to_f32_q4(x[c]);
            float u = to_f32_q4(x[K + c]);
            float sg = to_f32_q4(from_f32_q4<A>(silu_q4(g)));
            s_x_gguf[c] = from_f32_q4<A>(sg * u);
        }
    } else if constexpr (ACT_MODE == 3) {
        for (int c = tid; c < K; c += 256) {
            s_x_gguf[c] = from_f32_q4<A>(gelu_tanh_q4(to_f32_q4(x[c])));
        }
    } else {
        for (int c = tid; c < K; c += 256) {
            s_x_gguf[c] = from_f32_q4<A>(to_f32_q4(x[c]));
        }
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n >= N) return;

    const int n_blks_per_row = K / blk_elems;
    const uint8_t* row_ptr = raw_blocks + static_cast<int64_t>(n) * n_blks_per_row * blk_bytes;
    float acc = 0.0f;

    for (int bi = 0; bi < n_blks_per_row; ++bi) {
        const uint8_t* blk = row_ptr + static_cast<int64_t>(bi) * blk_bytes;
        const A* xb = s_x_gguf + bi * blk_elems;
        switch (ggml_type) {
            case 8u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                acc = fmaf(static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d, to_f32_q4(xb[lane]), acc);
                break;
            }
            case 2u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const uint8_t b = blk[2 + (lane & 15)];
                const int q = ((lane < 16) ? (b & 0x0Fu) : (b >> 4)) - 8;
                acc = fmaf(static_cast<float>(q) * d, to_f32_q4(xb[lane]), acc);
                break;
            }
            case 3u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const float m = half_le_bytes_to_f32(blk[2], blk[3]);
                const uint8_t b = blk[4 + (lane & 15)];
                const int q = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
                acc = fmaf(static_cast<float>(q) * d + m, to_f32_q4(xb[lane]), acc);
                break;
            }
            case 6u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const uint32_t qh = static_cast<uint32_t>(blk[2])
                    | (static_cast<uint32_t>(blk[3]) << 8)
                    | (static_cast<uint32_t>(blk[4]) << 16)
                    | (static_cast<uint32_t>(blk[5]) << 24);
                const uint8_t b = blk[6 + (lane & 15)];
                const int lo4 = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
                const int hi1 = static_cast<int>(((qh >> lane) & 1u) << 4);
                acc = fmaf(static_cast<float>((lo4 | hi1) - 16) * d, to_f32_q4(xb[lane]), acc);
                break;
            }
            case 7u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const float m = half_le_bytes_to_f32(blk[2], blk[3]);
                const uint32_t qh = static_cast<uint32_t>(blk[4])
                    | (static_cast<uint32_t>(blk[5]) << 8)
                    | (static_cast<uint32_t>(blk[6]) << 16)
                    | (static_cast<uint32_t>(blk[7]) << 24);
                const uint8_t b = blk[8 + (lane & 15)];
                const int lo4 = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
                const int hi1 = static_cast<int>(((qh >> lane) & 1u) << 4);
                acc = fmaf(static_cast<float>(lo4 | hi1) * d + m, to_f32_q4(xb[lane]), acc);
                break;
            }
            case 12u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const float dmin = half_le_bytes_to_f32(blk[2], blk[3]);
                const uint8_t* scales = blk + 4;
                const uint8_t* qs = blk + 16;
                #pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
                    get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float min1 = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float min2 = dmin * static_cast<float>(m2);
                    const uint8_t qv = qs[chunk * 32 + lane];
                    acc = fmaf(d1 * static_cast<float>(qv & 0x0Fu) - min1, to_f32_q4(xb[chunk * 64 + lane]), acc);
                    acc = fmaf(d2 * static_cast<float>(qv >> 4) - min2, to_f32_q4(xb[chunk * 64 + 32 + lane]), acc);
                }
                break;
            }
            case 13u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const float dmin = half_le_bytes_to_f32(blk[2], blk[3]);
                const uint8_t* scales = blk + 4;
                const uint8_t* qh = blk + 16;
                const uint8_t* qs = blk + 48;
                const uint8_t qhl = qh[lane];
                #pragma unroll
                for (int chunk = 0; chunk < 4; ++chunk) {
                    uint8_t sc1, m1, sc2, m2;
                    get_scale_min_k4_dev(chunk * 2, scales, sc1, m1);
                    get_scale_min_k4_dev(chunk * 2 + 1, scales, sc2, m2);
                    const float d1 = d * static_cast<float>(sc1);
                    const float min1 = dmin * static_cast<float>(m1);
                    const float d2 = d * static_cast<float>(sc2);
                    const float min2 = dmin * static_cast<float>(m2);
                    const uint8_t qv = qs[chunk * 32 + lane];
                    const float h1 = (qhl & (1u << (chunk * 2))) ? 16.0f : 0.0f;
                    const float h2 = (qhl & (2u << (chunk * 2))) ? 16.0f : 0.0f;
                    acc = fmaf(d1 * (static_cast<float>(qv & 0x0Fu) + h1) - min1, to_f32_q4(xb[chunk * 64 + lane]), acc);
                    acc = fmaf(d2 * (static_cast<float>(qv >> 4) + h2) - min2, to_f32_q4(xb[chunk * 64 + 32 + lane]), acc);
                }
                break;
            }
            case 14u: {
                const uint8_t* ql = blk;
                const uint8_t* qh = blk + 128;
                const uint8_t* scales = blk + 192;
                const float d = half_le_bytes_to_f32(blk[208], blk[209]);
                const int is = lane >> 4;
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t* ql_b = ql + nh * 64;
                    const uint8_t* qh_b = qh + nh * 32;
                    const uint8_t* sc_b = scales + nh * 8;
                    const A* x_b = xb + nh * 128;
                    const uint8_t ql0 = ql_b[lane];
                    const uint8_t ql1 = ql_b[lane + 32];
                    const uint8_t qhv = qh_b[lane];
                    const int q1 = static_cast<int>((ql0 & 0x0Fu) | ((qhv & 3u) << 4)) - 32;
                    const int q2 = static_cast<int>((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32;
                    const int q3 = static_cast<int>((ql0 >> 4) | (((qhv >> 4) & 3u) << 4)) - 32;
                    const int q4 = static_cast<int>((ql1 >> 4) | (((qhv >> 6) & 3u) << 4)) - 32;
                    acc = fmaf(d * static_cast<float>(static_cast<int8_t>(sc_b[is]))     * static_cast<float>(q1), to_f32_q4(x_b[lane]), acc);
                    acc = fmaf(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 2])) * static_cast<float>(q2), to_f32_q4(x_b[lane + 32]), acc);
                    acc = fmaf(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 4])) * static_cast<float>(q3), to_f32_q4(x_b[lane + 64]), acc);
                    acc = fmaf(d * static_cast<float>(static_cast<int8_t>(sc_b[is + 6])) * static_cast<float>(q4), to_f32_q4(x_b[lane + 96]), acc);
                }
                break;
            }
            case 10u: {
                const uint8_t* scales = blk;
                const uint8_t* qs = blk + 16;
                const float d = half_le_bytes_to_f32(blk[80], blk[81]);
                const float dmin = half_le_bytes_to_f32(blk[82], blk[83]);
                const int is_sub = lane >> 4;
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t qv = qs[nh * 32 + lane];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const uint8_t sc = scales[nh * 8 + s * 2 + is_sub];
                        const float dl = d * static_cast<float>(sc & 0x0Fu);
                        const float ml = dmin * static_cast<float>(sc >> 4);
                        acc = fmaf(dl * static_cast<float>((qv >> (s * 2)) & 3u) - ml, to_f32_q4(xb[nh * 128 + s * 32 + lane]), acc);
                    }
                }
                break;
            }
            case 11u: {
                const uint8_t* hmask = blk;
                const uint8_t* qs = blk + 32;
                const uint8_t* scales = blk + 96;
                const float d = half_le_bytes_to_f32(blk[108], blk[109]);
                const uint8_t hm = hmask[lane];
                const int is_sub = lane >> 4;
                #pragma unroll
                for (int nh = 0; nh < 2; ++nh) {
                    const uint8_t qv = qs[nh * 32 + lane];
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        const int is = nh * 8 + s * 2 + is_sub;
                        const int lsc = (scales[is & 7] >> ((is >> 3) * 4)) & 0x0F;
                        const int hsc = (scales[8 + (is & 3)] >> ((is >> 2) * 2)) & 0x03;
                        const int sc_signed = (lsc | (hsc << 4)) - 32;
                        const int low2 = static_cast<int>((qv >> (s * 2)) & 3u);
                        const int hi_sub = ((hm >> (nh * 4 + s)) & 1u) ? 0 : 4;
                        acc = fmaf(d * static_cast<float>(sc_signed) * static_cast<float>(low2 - hi_sub), to_f32_q4(xb[nh * 128 + s * 32 + lane]), acc);
                    }
                }
                break;
            }
            case 20u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const uint8_t b = blk[2 + (lane & 15)];
                const uint32_t nib = (lane < 16) ? (b & 0x0Fu) : (b >> 4);
                acc = fmaf(d * static_cast<float>(iq4nl_val_dev(nib)), to_f32_q4(xb[lane]), acc);
                break;
            }
            case 23u: {
                const float d = half_le_bytes_to_f32(blk[0], blk[1]);
                const uint16_t scales_h = static_cast<uint16_t>(blk[2]) | (static_cast<uint16_t>(blk[3]) << 8);
                const uint8_t* scales_l = blk + 4;
                const uint8_t* qs = blk + 8;
                const uint32_t sub_half = static_cast<uint32_t>(lane >> 4);
                const int j = lane & 15;
                #pragma unroll
                for (int ib = 0; ib < 8; ++ib) {
                    const int sl = (scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F;
                    const int sh = (scales_h >> (2 * ib)) & 0x03;
                    const float dl = d * static_cast<float>((sl | (sh << 4)) - 32);
                    const uint8_t qb = qs[ib * 16 + j];
                    const uint32_t nib = (sub_half == 0u) ? (qb & 0x0Fu) : (qb >> 4);
                    acc = fmaf(dl * static_cast<float>(iq4nl_val_dev(nib)), to_f32_q4(xb[ib * 32 + lane]), acc);
                }
                break;
            }
            default: {
                if (gguf_is_iq_grid_type_hd(ggml_type)) {
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        acc = fmaf(gguf_iq_value_dev(ggml_type, blk, m * 32 + lane), to_f32_q4(xb[m * 32 + lane]), acc);
                    }
                }
                break;
            }
        }
    }
    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) {
        if (bias) acc += to_f32_q4(bias[n]);
        if (residual) acc += to_f32_q4(residual[n]);
        out[n] = from_f32_q4<A>(acc);
    }
}

// A little-endian 32-bit value at any byte address, read as aligned words.
__device__ __forceinline__ uint32_t load_u32_unaligned_q4(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const unsigned int sh = static_cast<unsigned int>(a & 3u) * 8u;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a - (a & 3u));
    if (sh == 0u) return w[0];
    return (w[0] >> sh) | (w[1] << (32u - sh));
}

// The scale and the minimum of sub-block `j` of a Q4_K or Q5_K block, from its twelve packed
// bytes as three words.
__device__ __forceinline__ void scale_min_k4_words(int j, uint32_t s0, uint32_t s1, uint32_t s2, float& sc, float& mn) {
    const unsigned int sh = static_cast<unsigned int>(j & 3) * 8u;
    const uint32_t b0 = (s0 >> sh) & 0xFFu;
    const uint32_t b1 = (s1 >> sh) & 0xFFu;
    const uint32_t b2 = (s2 >> sh) & 0xFFu;
    if (j < 4) {
        sc = static_cast<float>(b0 & 63u);
        mn = static_cast<float>(b1 & 63u);
    } else {
        sc = static_cast<float>((b2 & 0x0Fu) | ((b0 >> 6) << 4));
        mn = static_cast<float>((b2 >> 4) | ((b1 >> 6) << 4));
    }
}

// Sixteen bytes at any byte address, as four little-endian words.
__device__ __forceinline__ uint4 load_16_bytes_q4(const uint8_t* p) {
    if ((reinterpret_cast<uintptr_t>(p) & 15u) == 0u) {
        return *reinterpret_cast<const uint4*>(p);
    }
    return make_uint4(
        load_u32_unaligned_q4(p), load_u32_unaligned_q4(p + 4),
        load_u32_unaligned_q4(p + 8), load_u32_unaligned_q4(p + 12));
}

// Sixteen bytes at any byte address as four little-endian words, where the four bytes after
// them may be read too.
__device__ __forceinline__ uint4 load_16_of_20_bytes_q4(const uint8_t* p) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uint32_t sh = static_cast<uint32_t>(a & 3u) * 8u;
    const uint32_t* w = reinterpret_cast<const uint32_t*>(a - (a & 3u));
    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    return make_uint4(
        __funnelshift_r(w0, w1, sh), __funnelshift_r(w1, w2, sh),
        __funnelshift_r(w2, w3, sh), __funnelshift_r(w3, w4, sh));
}

__device__ __forceinline__ uint32_t word_of_q4(const uint4& v, int i) {
    return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w;
}

// Four IQ4 codes, a byte each, as the four signed bytes they stand for: the values
// `-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113`.
__device__ __forceinline__ int iq4nl_values_q4(uint32_t codes) {
    constexpr uint64_t LOW = 0xF6EADDCFBFAD9881ull;
    constexpr uint64_t HIGH = 0x7159453526190D01ull;
    uint32_t r = 0u;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t c = (codes >> (8 * i)) & 15u;
        const uint64_t t = (c & 8u) ? HIGH : LOW;
        r |= (static_cast<uint32_t>(t >> ((c & 7u) * 8u)) & 0xFFu) << (8 * i);
    }
    return static_cast<int>(r);
}

// Whether `gguf_gemv_k_kernel` has rows of `ggml_type`.
__host__ __device__ __forceinline__ bool gguf_k_kernel_has_type(uint32_t ggml_type) {
    return ggml_type == 2u || ggml_type == 8u || (ggml_type >= 10u && ggml_type <= 14u)
        || (ggml_type >= 16u && ggml_type <= 23u) || ggml_type == 29u;
}

// Bytes added one by one: no carry leaves a byte.
__device__ __forceinline__ uint64_t add_bytes_q4(uint64_t a, uint64_t b) {
    constexpr uint64_t LOW7 = 0x7F7F7F7F7F7F7F7Full;
    return ((a & LOW7) + (b & LOW7)) ^ ((a ^ b) & ~LOW7);
}

// Eight bytes with byte `j` negated where bit `j` of `signs` is set.
__device__ __forceinline__ uint64_t negate_bytes_q4(uint64_t bytes, uint32_t signs) {
    const uint64_t bit = (static_cast<uint64_t>(signs & 0xFFu) * 0x0101010101010101ull) & 0x8040201008040201ull;
    const uint64_t set = (((bit + 0x7F7F7F7F7F7F7F7Full) | bit) & 0x8080808080808080ull) >> 7;
    return add_bytes_q4(bytes ^ (set * 0xFFull), set);
}

// Sub-block `ib` of a 256-element block of a codebook type, the ones `gguf_iq_value_dev`
// decodes: its four groups of eight elements as signed bytes, four to a word, and what one of
// those bytes is worth in each half of the sub-block. An element is its byte times that, the
// value `gguf_iq_value_dev` gives. The IQ1 types hold an element as eight times its codebook
// value, plus or minus one for the eighth every element of a group is moved by.
template <int TYPE>
__device__ __forceinline__ void gguf_iq_sub_block_bytes_q4(
    const uint8_t* blk, int ib, uint32_t v[8], float worth[2]
) {
    const auto u16_at = [blk](int at) -> uint32_t {
        return static_cast<uint32_t>(blk[at]) | (static_cast<uint32_t>(blk[at + 1]) << 8);
    };
    const auto signs_of = [](uint32_t index) -> uint32_t {
        return index | ((static_cast<uint32_t>(__popc(index)) & 1u) << 7);
    };
    #pragma unroll
    for (int l = 0; l < 4; ++l) {
        const int g = ib * 4 + l;
        uint64_t bytes;
        float scale;
        if constexpr (TYPE == 19 || TYPE == 29) {
            uint32_t index;
            bool down;
            if constexpr (TYPE == 19) {
                const uint32_t qh = u16_at(34 + 2 * ib);
                scale = half_le_bytes_to_f32(blk[0], blk[1]) * static_cast<float>(2u * ((qh >> 12) & 7u) + 1u);
                index = static_cast<uint32_t>(blk[2 + g]) | (((qh >> (3 * l)) & 7u) << 8);
                down = (qh & 0x8000u) != 0u;
            } else {
                const uint32_t s0 = u16_at(48), s1 = u16_at(50), s2 = u16_at(52), s3 = u16_at(54);
                const uint32_t d_bits = (s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u);
                const float d = half_le_bytes_to_f32(static_cast<uint8_t>(d_bits & 0xFFu), static_cast<uint8_t>(d_bits >> 8));
                const uint32_t nibble = static_cast<uint32_t>(blk[32 + 2 * ib + (l >> 1)]) >> (4 * (l & 1));
                const uint32_t s = (u16_at(48 + 2 * (ib >> 1)) >> (6 * (ib & 1) + 3 * (l >> 1))) & 7u;
                scale = d * static_cast<float>(2u * s + 1u);
                index = static_cast<uint32_t>(blk[g]) | ((nibble & 7u) << 8);
                down = (nibble & 8u) != 0u;
            }
            scale *= 0.125f;
            bytes = add_bytes_q4(
                (iq1s_grid_dev[index] << 3) & 0xF8F8F8F8F8F8F8F8ull,
                down ? 0xFFFFFFFFFFFFFFFFull : 0x0101010101010101ull);
        } else {
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            uint32_t signs;
            if constexpr (TYPE == 16) {
                const uint32_t aux = load_u32_unaligned_q4(blk + 2 + 8 * ib + 4);
                scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
                bytes = iq2xxs_grid_dev[blk[2 + 8 * ib + l]];
                signs = signs_of((aux >> (7 * l)) & 127u);
            } else if constexpr (TYPE == 17) {
                const uint32_t q = u16_at(2 + 2 * g);
                const uint32_t s = blk[66 + ib];
                scale = d * (0.5f + static_cast<float>(l < 2 ? (s & 0x0Fu) : (s >> 4))) * 0.25f;
                bytes = iq2xs_grid_dev[q & 511u];
                signs = signs_of(q >> 9);
            } else if constexpr (TYPE == 22) {
                const uint32_t high = (static_cast<uint32_t>(blk[66 + ib]) << (8 - 2 * l)) & 0x300u;
                const uint32_t s = blk[74 + ib];
                scale = d * (0.5f + static_cast<float>(l < 2 ? (s & 0x0Fu) : (s >> 4))) * 0.25f;
                bytes = iq2s_grid_dev[static_cast<uint32_t>(blk[2 + g]) | high];
                signs = blk[34 + g];
            } else if constexpr (TYPE == 18) {
                const uint32_t aux = load_u32_unaligned_q4(blk + 66 + 4 * ib);
                scale = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
                bytes = static_cast<uint64_t>(iq3xxs_grid_dev[blk[2 + 2 * g]])
                      | (static_cast<uint64_t>(iq3xxs_grid_dev[blk[3 + 2 * g]]) << 32);
                signs = signs_of((aux >> (7 * l)) & 127u);
            } else {
                const uint32_t qh = blk[66 + ib];
                const uint32_t s = (static_cast<uint32_t>(blk[106 + (ib >> 1)]) >> (4 * (ib & 1))) & 0x0Fu;
                scale = d * static_cast<float>(1u + 2u * s);
                bytes = static_cast<uint64_t>(iq3s_grid_dev[static_cast<uint32_t>(blk[2 + 2 * g]) | ((qh << (8 - 2 * l)) & 256u)])
                      | (static_cast<uint64_t>(iq3s_grid_dev[static_cast<uint32_t>(blk[3 + 2 * g]) | ((qh << (7 - 2 * l)) & 256u)]) << 32);
                signs = blk[74 + g];
            }
            bytes = negate_bytes_q4(bytes, signs);
        }
        v[2 * l] = static_cast<uint32_t>(bytes);
        v[2 * l + 1] = static_cast<uint32_t>(bytes >> 32);
        if ((l & 1) == 0) worth[l >> 1] = scale;
    }
}

// Input `c` of a row product after its prologue, as `gguf_gemv_fused_kernel` computes it:
// rounded to `A` wherever that kernel rounds, which for FP32 is nowhere.
template <int ACT_MODE, typename X, typename A>
__device__ __forceinline__ float gguf_k_input(
    const X* __restrict__ x, const __nv_bfloat16* __restrict__ rms_w, float rstd, int c, int K
) {
    if constexpr (ACT_MODE == 2) {
        const float v = to_f32_q4(x[c]) * rstd;
        const float wv = rms_w ? to_f32_q4(rms_w[c]) : 1.0f;
        return to_f32_q4(from_f32_q4<A>(to_f32_q4(from_f32_q4<A>(v)) * wv));
    } else if constexpr (ACT_MODE == 1) {
        const float sg = to_f32_q4(from_f32_q4<A>(silu_q4(to_f32_q4(x[c]))));
        return to_f32_q4(from_f32_q4<A>(sg * to_f32_q4(x[K + c])));
    } else if constexpr (ACT_MODE == 3) {
        return to_f32_q4(from_f32_q4<A>(gelu_tanh_q4(to_f32_q4(x[c]))));
    } else {
        return to_f32_q4(from_f32_q4<A>(to_f32_q4(x[c])));
    }
}

// The largest magnitude of an input's 15-bit integer: `127 * 128`.
constexpr float GGUF_K_INPUT_MAX = 16256.0f;

// `gguf_gemv_fused_kernel` with the products in integers, for rows of the types
// `gguf_k_kernel_has_type` names: Q4_0 (`TYPE` 2), Q8_0 (8), Q2_K (10), Q3_K (11), Q4_K (12),
// Q5_K (13), Q6_K (14), IQ4_NL (20), IQ4_XS (23) and the codebook types. Each 16 inputs become 15-bit integers of a step of their own, a
// 16256th of the largest of them, kept as two signed bytes each, `128 * hi + lo`; a weight's
// few bits times those is two `dp4a` for four elements, and the sum over 16 elements is exact.
// What is lost of an input is under a 32000th of the largest of its 16. A lane reads sixteen
// bytes of packed weights at a time, 16 to 64 elements.
// Grid: `ceil(N / 16)` blocks of 16 warps, a row each. Shared memory: `2 K` bytes of inputs
// and 8 bytes for each 16 of them.
template <int TYPE, int ACT_MODE, typename X, typename A>
__global__ void __launch_bounds__(512) gguf_gemv_k_kernel(
    const X* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_w,
    float rms_eps,
    const uint8_t* __restrict__ raw_blocks,
    const __nv_bfloat16* __restrict__ bias,
    const A* __restrict__ residual,
    A* __restrict__ out,
    int N,
    int K
) {
    constexpr int WARPS = 16;
    constexpr int THREADS = WARPS * 32;
    extern __shared__ __align__(16) unsigned char s_x_k_raw[];
    // Four inputs to a word: their high bytes, then their low bytes.
    uint32_t* s_hi = reinterpret_cast<uint32_t*>(s_x_k_raw);
    uint32_t* s_lo = s_hi + (K >> 2);
    // For each 16 inputs their step, then their sum for the types whose elements have a
    // minimum taken off (Q2_K, Q4_K, Q5_K) and the sum of their integers for the others.
    float2* s_grp = reinterpret_cast<float2*>(s_lo + (K >> 2));
    __shared__ float s_red[WARPS];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float rstd = 1.0f;
    if constexpr (ACT_MODE == 2) {
        float sq = 0.0f;
        for (int c = tid; c < K; c += THREADS) {
            float v = to_f32_q4(x[c]);
            sq += v * v;
        }
        sq = warp_reduce_sum_q4(sq);
        if (lane == 0) s_red[warp] = sq;
        __syncthreads();
        float tot = (tid < WARPS) ? s_red[tid] : 0.0f;
        if (warp == 0) tot = warp_reduce_sum_q4(tot);
        if (tid == 0) s_red[0] = rsqrtf(tot / static_cast<float>(K) + rms_eps);
        __syncthreads();
        rstd = s_red[0];
    }
    // A thread takes four inputs and four neighbouring lanes the 16 of a step. `K` is a
    // multiple of 256, so a warp is in this loop whole or not at all.
    for (int qd = tid; qd < (K >> 2); qd += THREADS) {
        const int c = qd * 4;
        const float v0 = gguf_k_input<ACT_MODE, X, A>(x, rms_w, rstd, c, K);
        const float v1 = gguf_k_input<ACT_MODE, X, A>(x, rms_w, rstd, c + 1, K);
        const float v2 = gguf_k_input<ACT_MODE, X, A>(x, rms_w, rstd, c + 2, K);
        const float v3 = gguf_k_input<ACT_MODE, X, A>(x, rms_w, rstd, c + 3, K);
        float mx = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
        float sum = (v0 + v1) + (v2 + v3);
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 1);
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, 2);
        const float inv = mx > 0.0f ? GGUF_K_INPUT_MAX / mx : 0.0f;
        const int i0 = __float2int_rn(v0 * inv);
        const int i1 = __float2int_rn(v1 * inv);
        const int i2 = __float2int_rn(v2 * inv);
        const int i3 = __float2int_rn(v3 * inv);
        const int h0 = (i0 + 64) >> 7, h1 = (i1 + 64) >> 7, h2 = (i2 + 64) >> 7, h3 = (i3 + 64) >> 7;
        s_hi[qd] = static_cast<uint32_t>(h0 & 255) | (static_cast<uint32_t>(h1 & 255) << 8)
                 | (static_cast<uint32_t>(h2 & 255) << 16) | (static_cast<uint32_t>(h3) << 24);
        s_lo[qd] = static_cast<uint32_t>((i0 - h0 * 128) & 255)
                 | (static_cast<uint32_t>((i1 - h1 * 128) & 255) << 8)
                 | (static_cast<uint32_t>((i2 - h2 * 128) & 255) << 16)
                 | (static_cast<uint32_t>(i3 - h3 * 128) << 24);
        int isum = (i0 + i1) + (i2 + i3);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        if ((tid & 3) == 0) {
            // An input that is not finite makes its 16 not a number, as it would the sum.
            const bool finite = (__float_as_uint(sum) & 0x7F800000u) != 0x7F800000u;
            const float step = finite ? mx * (1.0f / GGUF_K_INPUT_MAX) : __uint_as_float(0x7FC00000u);
            s_grp[qd >> 2] = make_float2(step, (TYPE == 10 || TYPE == 12 || TYPE == 13) ? sum : static_cast<float>(isum));
        }
    }
    __syncthreads();

    const int n = static_cast<int>(blockIdx.x) * WARPS + warp;
    if (n >= N) return;
    const int n_blk = K >> 8;
    float acc = 0.0f;

    if constexpr (TYPE == 12) {
        // Block: d, dmin (FP16) and 12 bytes of scales, then 128 bytes of nibbles. Piece `h` of
        // a block is 16 of those bytes: elements `16 hh .. 16 hh + 16` of sub-block `2c` in the
        // low nibbles and of sub-block `2c + 1` in the high ones, for `c = h / 2`, `hh = h % 2`.
        // Every element of a sub-block has its minimum taken off: that part of a row's sum is
        // the minimum times the sum of the inputs.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 144;
        #pragma unroll 2
        for (int p = lane; p < n_blk * 8; p += 32) {
            const int bi = p >> 3;
            const int c = (p >> 1) & 3;
            const uint8_t* blk = row + bi * 144;
            const uint4 hdr = load_16_bytes_q4(blk);
            const uint4 q = load_16_bytes_q4(blk + 16 + (p & 7) * 16);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.x >> 16)));
            float sc1, m1, sc2, m2;
            scale_min_k4_words(2 * c, hdr.y, hdr.z, hdr.w, sc1, m1);
            scale_min_k4_words(2 * c + 1, hdr.y, hdr.z, hdr.w, sc2, m2);
            const int ga = bi * 16 + c * 4 + (p & 1);
            const int gb = ga + 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + gb * 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + gb * 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(q, w);
                const int qa = static_cast<int>(v & 0x0F0F0F0Fu);
                const int qb = static_cast<int>((v >> 4) & 0x0F0F0F0Fu);
                ah = __dp4a(qa, static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(qa, static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(qb, static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(qb, static_cast<int>(word_of_q4(lb, w)), bl);
            }
            const float2 xa = s_grp[ga];
            const float2 xb = s_grp[gb];
            acc += d * (sc1 * xa.x * static_cast<float>(ah * 128 + al)
                      + sc2 * xb.x * static_cast<float>(bh * 128 + bl))
                 - dmin * (m1 * xa.y + m2 * xb.y);
        }
    } else if constexpr (TYPE == 13) {
        // Block: d, dmin (FP16) and 12 bytes of scales as in Q4_K, 32 bytes of fifth bits,
        // then 128 bytes of nibbles laid out as in Q4_K. Byte `l` of the fifth bits holds, at
        // bits `2c` and `2c + 1`, the top bit of element `l` of sub-blocks `2c` and `2c + 1`.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 176;
        #pragma unroll 2
        for (int p = lane; p < n_blk * 8; p += 32) {
            const int bi = p >> 3;
            const int c = (p >> 1) & 3;
            const uint8_t* blk = row + bi * 176;
            const uint4 hdr = load_16_bytes_q4(blk);
            const uint4 fifth = load_16_bytes_q4(blk + 16 + (p & 1) * 16);
            const uint4 q = load_16_bytes_q4(blk + 48 + (p & 7) * 16);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.x & 0xFFFFu)));
            const float dmin = __half2float(__ushort_as_half(static_cast<unsigned short>(hdr.x >> 16)));
            float sc1, m1, sc2, m2;
            scale_min_k4_words(2 * c, hdr.y, hdr.z, hdr.w, sc1, m1);
            scale_min_k4_words(2 * c + 1, hdr.y, hdr.z, hdr.w, sc2, m2);
            const int ga = bi * 16 + c * 4 + (p & 1);
            const int gb = ga + 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + gb * 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + gb * 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(q, w);
                const uint32_t f = word_of_q4(fifth, w) >> (2 * c);
                const int qa = static_cast<int>((v & 0x0F0F0F0Fu) | ((f & 0x01010101u) << 4));
                const int qb = static_cast<int>(((v >> 4) & 0x0F0F0F0Fu) | ((f & 0x02020202u) << 3));
                ah = __dp4a(qa, static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(qa, static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(qb, static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(qb, static_cast<int>(word_of_q4(lb, w)), bl);
            }
            const float2 xa = s_grp[ga];
            const float2 xb = s_grp[gb];
            acc += d * (sc1 * xa.x * static_cast<float>(ah * 128 + al)
                      + sc2 * xb.x * static_cast<float>(bh * 128 + bl))
                 - dmin * (m1 * xa.y + m2 * xb.y);
        }
    } else if constexpr (TYPE == 8) {
        // Block: d (FP16), then 32 signed bytes, an element each.
        const int per_row = K >> 5;
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * per_row * 34;
        #pragma unroll 2
        for (int p = lane; p < per_row; p += 32) {
            const uint8_t* blk = row + p * 34;
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint4 qa = load_16_bytes_q4(blk + 2);
            const uint4 qb = load_16_bytes_q4(blk + 18);
            const int ga = p * 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + ga * 4 + 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + ga * 4 + 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const int a = static_cast<int>(word_of_q4(qa, w));
                const int b = static_cast<int>(word_of_q4(qb, w));
                ah = __dp4a(a, static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(a, static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(b, static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(b, static_cast<int>(word_of_q4(lb, w)), bl);
            }
            acc += d * (s_grp[ga].x * static_cast<float>(ah * 128 + al)
                      + s_grp[ga + 1].x * static_cast<float>(bh * 128 + bl));
        }
    } else if constexpr (TYPE == 2 || TYPE == 20) {
        // Block: d (FP16), then 16 bytes whose low nibbles are elements `0..16` and whose high
        // nibbles are elements `16..32`. A Q4_0 element is `d * (nibble - 8)`: 8 times the sum
        // of the inputs' integers comes off. An IQ4_NL element is `d` times the value its
        // nibble stands for.
        const int per_row = K >> 5;
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * per_row * 18;
        #pragma unroll 2
        for (int p = lane; p < per_row; p += 32) {
            const uint8_t* blk = row + p * 18;
            const float d = half_le_bytes_to_f32(blk[0], blk[1]);
            const uint4 q = load_16_bytes_q4(blk + 2);
            const int ga = p * 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + ga * 4 + 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + ga * 4 + 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(q, w);
                int a = static_cast<int>(v & 0x0F0F0F0Fu);
                int b = static_cast<int>((v >> 4) & 0x0F0F0F0Fu);
                if constexpr (TYPE == 20) {
                    a = iq4nl_values_q4(static_cast<uint32_t>(a));
                    b = iq4nl_values_q4(static_cast<uint32_t>(b));
                }
                ah = __dp4a(a, static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(a, static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(b, static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(b, static_cast<int>(word_of_q4(lb, w)), bl);
            }
            const float2 xa = s_grp[ga];
            const float2 xb = s_grp[ga + 1];
            const float off = TYPE == 2 ? 8.0f : 0.0f;
            acc += d * (xa.x * (static_cast<float>(ah * 128 + al) - off * xa.y)
                      + xb.x * (static_cast<float>(bh * 128 + bl) - off * xb.y));
        }
    } else if constexpr (TYPE == 23) {
        // Block: d (FP16), 16 bits holding the top two bits of eight 6-bit scales, four bytes
        // holding their low four, then 128 bytes of nibbles. Sub-block `ib` of 32 elements is
        // 16 of those bytes, low nibbles first, and each element is
        // `d * (scale - 32)` times the value its nibble stands for.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 136;
        #pragma unroll 2
        for (int p = lane; p < n_blk * 8; p += 32) {
            const int bi = p >> 3;
            const int ib = p & 7;
            const uint8_t* blk = row + bi * 136;
            const uint32_t h0 = load_u32_unaligned_q4(blk);
            const uint32_t h1 = load_u32_unaligned_q4(blk + 4);
            const float d = __half2float(__ushort_as_half(static_cast<unsigned short>(h0 & 0xFFFFu)));
            const int ls = static_cast<int>(((h1 >> (4 * ib)) & 15u) | ((((h0 >> 16) >> (2 * ib)) & 3u) << 4));
            const uint4 q = load_16_bytes_q4(blk + 8 + ib * 16);
            const int ga = bi * 16 + ib * 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + ga * 4 + 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + ga * 4 + 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(q, w);
                const int a = iq4nl_values_q4(v & 0x0F0F0F0Fu);
                const int b = iq4nl_values_q4((v >> 4) & 0x0F0F0F0Fu);
                ah = __dp4a(a, static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(a, static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(b, static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(b, static_cast<int>(word_of_q4(lb, w)), bl);
            }
            acc += d * static_cast<float>(ls - 32)
                 * (s_grp[ga].x * static_cast<float>(ah * 128 + al)
                  + s_grp[ga + 1].x * static_cast<float>(bh * 128 + bl));
        }
    } else if constexpr (TYPE == 10) {
        // Block: 16 bytes holding, for each 16 elements, a scale in the low nibble and a
        // minimum in the high one, 64 bytes of 2-bit elements, then d and dmin (FP16). Byte
        // `l` of a half's 32 holds elements `l`, `32 + l`, `64 + l` and `96 + l` of its 128.
        // Piece `h` of a block is 16 values of `l` of one half: `h = 2 nh + is`.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 84;
        for (int p = lane; p < n_blk * 4; p += 32) {
            const int bi = p >> 2;
            const int nh = (p >> 1) & 1;
            const int is = p & 1;
            const uint8_t* blk = row + bi * 84;
            const uint4 qs = load_16_bytes_q4(blk + 16 + nh * 32 + is * 16);
            const uint8_t* sc = blk + nh * 8 + is;
            const float d = half_le_bytes_to_f32(blk[80], blk[81]);
            const float dmin = half_le_bytes_to_f32(blk[82], blk[83]);
            const int g0 = bi * 16 + nh * 8 + is;
            uint4 xh[4], xl[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xh[j] = *reinterpret_cast<const uint4*>(s_hi + (g0 + 2 * j) * 4);
                xl[j] = *reinterpret_cast<const uint4*>(s_lo + (g0 + 2 * j) * 4);
            }
            int dh[4] = {0, 0, 0, 0};
            int dl[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(qs, w);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q = static_cast<int>((v >> (2 * j)) & 0x03030303u);
                    dh[j] = __dp4a(q, static_cast<int>(word_of_q4(xh[j], w)), dh[j]);
                    dl[j] = __dp4a(q, static_cast<int>(word_of_q4(xl[j], w)), dl[j]);
                }
            }
            float part = 0.0f;
            float mins = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xg = s_grp[g0 + 2 * j];
                const uint32_t s = sc[2 * j];
                part += static_cast<float>(s & 0x0Fu) * xg.x * static_cast<float>(dh[j] * 128 + dl[j]);
                mins += static_cast<float>(s >> 4) * xg.y;
            }
            acc += d * part - dmin * mins;
        }
    } else if constexpr (TYPE == 11) {
        // Block: 32 bytes of third bits, 64 bytes of 2-bit elements laid out as in Q2_K, 12
        // bytes of 6-bit scales, one for each 16 elements, then d (FP16). Byte `l` of the
        // third bits holds, at bit `4 nh + j`, that of element `32 j + l` of half `nh`. An
        // element is `d * (scale - 32)` times its three bits less 4.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 110;
        for (int p = lane; p < n_blk * 4; p += 32) {
            const int bi = p >> 2;
            const int nh = (p >> 1) & 1;
            const int is = p & 1;
            const uint8_t* blk = row + bi * 110;
            const uint4 third = load_16_bytes_q4(blk + is * 16);
            const uint4 qs = load_16_bytes_q4(blk + 32 + nh * 32 + is * 16);
            const uint8_t* sc = blk + 96;
            const float d = half_le_bytes_to_f32(blk[108], blk[109]);
            const int g0 = bi * 16 + nh * 8 + is;
            uint4 xh[4], xl[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xh[j] = *reinterpret_cast<const uint4*>(s_hi + (g0 + 2 * j) * 4);
                xl[j] = *reinterpret_cast<const uint4*>(s_lo + (g0 + 2 * j) * 4);
            }
            int dh[4] = {0, 0, 0, 0};
            int dl[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t v = word_of_q4(qs, w);
                const uint32_t t = word_of_q4(third, w) >> (4 * nh);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    // Two bits, with the bits of minus four above them where the third is clear.
                    const uint32_t clear = ((t >> j) & 0x01010101u) ^ 0x01010101u;
                    const int q = static_cast<int>(((v >> (2 * j)) & 0x03030303u) | (clear * 0xFCu));
                    dh[j] = __dp4a(q, static_cast<int>(word_of_q4(xh[j], w)), dh[j]);
                    dl[j] = __dp4a(q, static_cast<int>(word_of_q4(xl[j], w)), dl[j]);
                }
            }
            float part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int sub = nh * 8 + 2 * j + is;
                const int low = (sc[sub & 7] >> ((sub >> 3) * 4)) & 0x0F;
                const int high = (sc[8 + (sub & 3)] >> ((sub >> 2) * 2)) & 0x03;
                part += static_cast<float>((low | (high << 4)) - 32) * s_grp[g0 + 2 * j].x
                      * static_cast<float>(dh[j] * 128 + dl[j]);
            }
            acc = fmaf(d, part, acc);
        }
    } else if constexpr (TYPE == 16 || TYPE == 17 || TYPE == 18 || TYPE == 19 || TYPE == 21 || TYPE == 22 || TYPE == 29) {
        // A codebook type: a lane takes a sub-block of 32 elements as bytes.
        constexpr int BLOCK_BYTES = TYPE == 16 ? 66 : TYPE == 17 ? 74 : TYPE == 18 ? 98 : TYPE == 19 ? 50
            : TYPE == 21 ? 110 : TYPE == 22 ? 82 : 56;
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * BLOCK_BYTES;
        #pragma unroll 2
        for (int p = lane; p < n_blk * 8; p += 32) {
            const int bi = p >> 3;
            const int ib = p & 7;
            uint32_t v[8];
            float worth[2];
            gguf_iq_sub_block_bytes_q4<TYPE>(row + bi * BLOCK_BYTES, ib, v, worth);
            const int ga = bi * 16 + ib * 2;
            const uint4 ha = *reinterpret_cast<const uint4*>(s_hi + ga * 4);
            const uint4 la = *reinterpret_cast<const uint4*>(s_lo + ga * 4);
            const uint4 hb = *reinterpret_cast<const uint4*>(s_hi + ga * 4 + 4);
            const uint4 lb = *reinterpret_cast<const uint4*>(s_lo + ga * 4 + 4);
            int ah = 0, al = 0, bh = 0, bl = 0;
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                ah = __dp4a(static_cast<int>(v[w]), static_cast<int>(word_of_q4(ha, w)), ah);
                al = __dp4a(static_cast<int>(v[w]), static_cast<int>(word_of_q4(la, w)), al);
                bh = __dp4a(static_cast<int>(v[4 + w]), static_cast<int>(word_of_q4(hb, w)), bh);
                bl = __dp4a(static_cast<int>(v[4 + w]), static_cast<int>(word_of_q4(lb, w)), bl);
            }
            acc += worth[0] * s_grp[ga].x * static_cast<float>(ah * 128 + al)
                 + worth[1] * s_grp[ga + 1].x * static_cast<float>(bh * 128 + bl);
        }
    } else {
        // Block: 128 bytes of low nibbles, 64 bytes of high bit pairs, 16 signed scales, d
        // (FP16). Of a half's 128 elements, byte `l` of its first 32 low bytes holds elements
        // `l` (low nibble) and `64 + l` (high), byte `l` of its second 32 holds `32 + l` and
        // `96 + l`, and byte `l` of its 32 high bytes their top bits, two each. A scale covers
        // 16 elements. Piece `h` of a block is 16 values of `l` of one half: `h = 2 nh + is`.
        // A weight is its six bits less 32: 32 times the sum of the inputs' integers comes off.
        const uint8_t* row = raw_blocks + static_cast<int64_t>(n) * n_blk * 210;
        for (int p = lane; p < n_blk * 4; p += 32) {
            const int bi = p >> 2;
            const int nh = (p >> 1) & 1;
            const int is = p & 1;
            const uint8_t* blk = row + bi * 210;
            const uint4 la = load_16_of_20_bytes_q4(blk + nh * 64 + is * 16);
            const uint4 lb = load_16_of_20_bytes_q4(blk + nh * 64 + 32 + is * 16);
            const uint4 qh = load_16_of_20_bytes_q4(blk + 128 + nh * 32 + is * 16);
            const uint8_t* sc = blk + 192 + nh * 8 + is;
            const float d = half_le_bytes_to_f32(blk[208], blk[209]);
            const int g0 = bi * 16 + nh * 8 + is;
            uint4 xh[4], xl[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                xh[j] = *reinterpret_cast<const uint4*>(s_hi + (g0 + 2 * j) * 4);
                xl[j] = *reinterpret_cast<const uint4*>(s_lo + (g0 + 2 * j) * 4);
            }
            int dh[4] = {0, 0, 0, 0};
            int dl[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const uint32_t a = word_of_q4(la, w);
                const uint32_t b = word_of_q4(lb, w);
                const uint32_t h = word_of_q4(qh, w);
                const int q[4] = {
                    static_cast<int>((a & 0x0F0F0F0Fu) | ((h & 0x03030303u) << 4)),
                    static_cast<int>((b & 0x0F0F0F0Fu) | ((h & 0x0C0C0C0Cu) << 2)),
                    static_cast<int>(((a >> 4) & 0x0F0F0F0Fu) | (h & 0x30303030u)),
                    static_cast<int>(((b >> 4) & 0x0F0F0F0Fu) | ((h >> 2) & 0x30303030u)),
                };
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    dh[j] = __dp4a(q[j], static_cast<int>(word_of_q4(xh[j], w)), dh[j]);
                    dl[j] = __dp4a(q[j], static_cast<int>(word_of_q4(xl[j], w)), dl[j]);
                }
            }
            float part = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 xg = s_grp[g0 + 2 * j];
                const float scale = static_cast<float>(static_cast<int8_t>(sc[2 * j]));
                part += scale * xg.x * (static_cast<float>(dh[j] * 128 + dl[j]) - 32.0f * xg.y);
            }
            acc = fmaf(d, part, acc);
        }
    }

    acc = warp_reduce_sum_q4(acc);
    if (lane == 0) {
        if (bias) acc += to_f32_q4(bias[n]);
        if (residual) acc += to_f32_q4(residual[n]);
        out[n] = from_f32_q4<A>(acc);
    }
}

// The types `gguf_gemv_k_kernel` has rows of, each handed to `DO`.
#define DK_GGUF_K_TYPES(DO) \
    DO(2) DO(8) DO(10) DO(11) DO(12) DO(13) DO(14) DO(16) DO(17) DO(18) DO(19) DO(20) DO(21) DO(22) DO(23) DO(29)

// Launches `gguf_gemv_k_kernel` for a matrix of a type it has rows of whose input fits a
// block's shared memory. Returns false, having launched nothing, for any other.
//
// A block may use more than 48 KiB of shared memory only once its kernel has been told so,
// which a stream that records a graph must not do. The first launch on a device outside a
// capture tells every kernel of these input and output types, so that a decode step run once
// before a capture, of whichever matrices, covers the others.
template <typename X, typename A>
static bool launch_gguf_gemv_k(
    const X* x,
    const void* rms_w_bf16,
    float rms_eps,
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    const void* bias_bf16,
    const A* residual,
    A* out,
    int n,
    int k,
    int act_mode,
    cudaStream_t cu_s
) {
    if (!gguf_k_kernel_has_type(ggml_type) || (k & 255) != 0) {
        return false;
    }
    const size_t smem_bytes = (size_t)k * 2 + (size_t)k / 2;
    int dev = 0;
    cudaGetDevice(&dev);
    static size_t smem_limit[16] = {0};
    size_t& limit = smem_limit[dev & 15];
    if (limit == 0) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
            int optin = 0;
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
            const int bytes = optin < 48 * 1024 ? 48 * 1024 : optin > 96 * 1024 ? 96 * 1024 : optin;
            bool told = true;
            auto tell = [&](auto kernel) {
                told = told && cudaFuncSetAttribute(
                    kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            };
#define DK_GGUF_K_TELL(T) \
            tell(gguf_gemv_k_kernel<T, 0, X, A>); \
            tell(gguf_gemv_k_kernel<T, 1, X, A>); \
            tell(gguf_gemv_k_kernel<T, 2, X, A>); \
            tell(gguf_gemv_k_kernel<T, 3, X, A>);
            DK_GGUF_K_TYPES(DK_GGUF_K_TELL)
#undef DK_GGUF_K_TELL
            limit = told ? (size_t)bytes : 48 * 1024;
        }
    }
    if (smem_bytes > (limit == 0 ? 48 * 1024 : limit)) {
        return false;
    }
    const unsigned int blocks = static_cast<unsigned int>((n + 15) / 16);
    auto launch = [&](auto kernel) {
        kernel<<<blocks, 512, smem_bytes, cu_s>>>(
            x,
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            raw_blocks,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            residual,
            out,
            n,
            k
        );
    };
    switch (ggml_type) {
#define DK_GGUF_K_LAUNCH(T) \
        case T##u: \
            switch (act_mode) { \
                case 1:  launch(gguf_gemv_k_kernel<T, 1, X, A>); break; \
                case 2:  launch(gguf_gemv_k_kernel<T, 2, X, A>); break; \
                case 3:  launch(gguf_gemv_k_kernel<T, 3, X, A>); break; \
                default: launch(gguf_gemv_k_kernel<T, 0, X, A>); break; \
            } \
            break;
        DK_GGUF_K_TYPES(DK_GGUF_K_LAUNCH)
#undef DK_GGUF_K_LAUNCH
        default: return false;
    }
    return true;
}

} // namespace

extern "C" {

void dk_mxfp8_dequant_tile(
    const uint8_t* w_e4m3,
    const uint8_t* scale_e8m0,
    void* out_tile,
    int dtype_code,
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    void* stream
) {
    int64_t total = row_count * k;
    if (total <= 0) return;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    const bool aligned16 = ((k & 31) == 0)
        && ((reinterpret_cast<uintptr_t>(w_e4m3) & 15u) == 0u)
        && ((reinterpret_cast<uintptr_t>(out_tile) & 15u) == 0u);
    if (aligned16) {
        int64_t total_vecs = row_count * (k >> 4);
        unsigned int grid = static_cast<unsigned int>((total_vecs + 255) / 256);
        if (dtype_code == 2) {
            mxfp8_dequant_tile_vec16_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
                w_e4m3, scale_e8m0, reinterpret_cast<__nv_bfloat16*>(out_tile), row_offset, row_count, k
            );
        } else if (dtype_code == 1) {
            mxfp8_dequant_tile_vec16_kernel<__half><<<grid, 256, 0, cu_s>>>(
                w_e4m3, scale_e8m0, reinterpret_cast<__half*>(out_tile), row_offset, row_count, k
            );
        }
    } else {
        unsigned int grid = static_cast<unsigned int>((total + 255) / 256);
        if (dtype_code == 2) {
            mxfp8_dequant_tile_scalar_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
                w_e4m3, scale_e8m0, reinterpret_cast<__nv_bfloat16*>(out_tile), row_offset, row_count, k
            );
        } else if (dtype_code == 1) {
            mxfp8_dequant_tile_scalar_kernel<__half><<<grid, 256, 0, cu_s>>>(
                w_e4m3, scale_e8m0, reinterpret_cast<__half*>(out_tile), row_offset, row_count, k
            );
        }
    }
}

void dk_mxfp8_gemv_fused_bf16(
    const void* x_bf16,
    const void* rms_w_bf16,
    float rms_eps,
    const uint8_t* w_e4m3,
    const uint8_t* scale_e8m0,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int n,
    int k,
    int act_mode,
    void* stream
) {
    if (n <= 0 || k <= 0) return;
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k * sizeof(__nv_bfloat16) + 15u) & ~size_t(15u);
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel) {
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, 256, smem_bytes, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            w_e4m3,
            scale_e8m0,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n,
            k
        );
    };
    switch (act_mode) {
        case 1:  launch(mxfp8_gemv_fused_bf16_kernel<1>); break;
        case 2:  launch(mxfp8_gemv_fused_bf16_kernel<2>); break;
        case 3:  launch(mxfp8_gemv_fused_bf16_kernel<3>); break;
        default: launch(mxfp8_gemv_fused_bf16_kernel<0>); break;
    }
}

bool dk_gguf_dequant_tile(
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    void* out_tile,
    int dtype_code,
    int64_t row_offset,
    int64_t row_count,
    int64_t k,
    void* stream
) {
    int blk_elems = 0, blk_bytes = 0;
    if (!gguf_block_info_hd(ggml_type, blk_elems, blk_bytes) || (k % blk_elems) != 0) {
        return false;
    }
    if (row_count <= 0 || k <= 0) return true;
    const int64_t blks_per_row = k / blk_elems;
    const int64_t start_block = row_offset * blks_per_row;
    const int64_t total_tile_blocks = row_count * blks_per_row;
    const unsigned int grid = static_cast<unsigned int>((total_tile_blocks + 7) / 8); // 8 warps per CTA
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (dtype_code == 2) {
        gguf_dequant_tile_kernel<__nv_bfloat16><<<grid, 256, 0, cu_s>>>(
            raw_blocks, ggml_type, blk_elems, blk_bytes,
            reinterpret_cast<__nv_bfloat16*>(out_tile), start_block, total_tile_blocks,
            nullptr, 0, 0
        );
        return true;
    } else if (dtype_code == 1) {
        gguf_dequant_tile_kernel<__half><<<grid, 256, 0, cu_s>>>(
            raw_blocks, ggml_type, blk_elems, blk_bytes,
            reinterpret_cast<__half*>(out_tile), start_block, total_tile_blocks,
            nullptr, 0, 0
        );
        return true;
    }
    return false;
}

// out_bf16[t, :] = row token_ids_dev[t] of a [vocab_size, dim] table of ggml_type blocks.
bool dk_llm_embed_gather_gguf_bf16(
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    const int32_t* token_ids_dev,
    void* out_bf16,
    int num_tokens,
    int vocab_size,
    int dim,
    void* stream
) {
    int blk_elems = 0, blk_bytes = 0;
    if (dim <= 0 || vocab_size <= 0 || !gguf_block_info_hd(ggml_type, blk_elems, blk_bytes) || (dim % blk_elems) != 0) {
        return false;
    }
    if (num_tokens <= 0) return true;
    const int blks_per_row = dim / blk_elems;
    const int64_t total_blocks = static_cast<int64_t>(num_tokens) * blks_per_row;
    const unsigned int grid = static_cast<unsigned int>((total_blocks + 7) / 8);
    gguf_dequant_tile_kernel<__nv_bfloat16><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        raw_blocks, ggml_type, blk_elems, blk_bytes,
        reinterpret_cast<__nv_bfloat16*>(out_bf16), 0, total_blocks,
        token_ids_dev, blks_per_row, vocab_size
    );
    return true;
}

bool dk_gguf_gemv_fused_bf16(
    const void* x_bf16,
    const void* rms_w_bf16,
    float rms_eps,
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    const void* bias_bf16,
    const void* residual_bf16,
    void* out_bf16,
    int n,
    int k,
    int act_mode,
    void* stream
) {
    int blk_elems = 0, blk_bytes = 0;
    if (!gguf_block_info_hd(ggml_type, blk_elems, blk_bytes) || (k % blk_elems) != 0) {
        return false;
    }
    if (n <= 0 || k <= 0) return true;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    if (launch_gguf_gemv_k(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16,
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n, k, act_mode, cu_s)) {
        return true;
    }
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k * sizeof(__nv_bfloat16) + 15u) & ~size_t(15u);
    if (smem_bytes > 96 * 1024) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    const int dslot = dev & 15;
    auto launch = [&](auto kernel) {
        static size_t max_smem[16] = {0};
        if (smem_bytes > 48 * 1024 && smem_bytes > max_smem[dslot]) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(cu_s, &cap) == cudaSuccess && cap == cudaStreamCaptureStatusNone) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem_bytes);
                max_smem[dslot] = smem_bytes;
            }
        }
        kernel<<<blocks, 256, smem_bytes, cu_s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            raw_blocks,
            ggml_type,
            blk_elems,
            blk_bytes,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16),
            n,
            k
        );
    };
    switch (act_mode) {
        case 1:  launch(gguf_gemv_fused_kernel<1, __nv_bfloat16, __nv_bfloat16>); break;
        case 2:  launch(gguf_gemv_fused_kernel<2, __nv_bfloat16, __nv_bfloat16>); break;
        case 3:  launch(gguf_gemv_fused_kernel<3, __nv_bfloat16, __nv_bfloat16>); break;
        default: launch(gguf_gemv_fused_kernel<0, __nv_bfloat16, __nv_bfloat16>); break;
    }
    return true;
}

// `dk_gguf_gemv_fused_bf16` over FP32 activations: `x` is FP32, or FP16 when `x_is_f16`, and the
// residual and the output are FP32. A product over a type `gguf_gemv_k_kernel` has rows of
// reads its input as 15-bit integers; nothing else between the input and the output is rounded.
bool dk_gguf_gemv_fused_f32(
    const void* x,
    int x_is_f16,
    const void* rms_w_bf16,
    float rms_eps,
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    const void* bias_bf16,
    const float* residual_f32,
    float* out_f32,
    int n,
    int k,
    int act_mode,
    void* stream
) {
    int blk_elems = 0, blk_bytes = 0;
    if (!gguf_block_info_hd(ggml_type, blk_elems, blk_bytes) || (k % blk_elems) != 0) {
        return false;
    }
    if (n <= 0 || k <= 0) return true;
    cudaStream_t cu_s = reinterpret_cast<cudaStream_t>(stream);
    const bool ran_k = x_is_f16
        ? launch_gguf_gemv_k(reinterpret_cast<const __half*>(x), rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16,
                             residual_f32, out_f32, n, k, act_mode, cu_s)
        : launch_gguf_gemv_k(reinterpret_cast<const float*>(x), rms_w_bf16, rms_eps, raw_blocks, ggml_type, bias_bf16,
                             residual_f32, out_f32, n, k, act_mode, cu_s);
    if (ran_k) return true;
    const unsigned int blocks = static_cast<unsigned int>((n + 7) / 8);
    const size_t smem_bytes = ((size_t)k * sizeof(float) + 15u) & ~size_t(15u);
    if (smem_bytes > 96 * 1024) return false;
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
        kernel<<<blocks, 256, smem_bytes, cu_s>>>(
            x_typed,
            reinterpret_cast<const __nv_bfloat16*>(rms_w_bf16),
            rms_eps,
            raw_blocks,
            ggml_type,
            blk_elems,
            blk_bytes,
            reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
            residual_f32,
            out_f32,
            n,
            k
        );
    };
    if (x_is_f16) {
        const __half* xh = reinterpret_cast<const __half*>(x);
        switch (act_mode) {
            case 1:  launch(gguf_gemv_fused_kernel<1, __half, float>, xh); break;
            case 2:  launch(gguf_gemv_fused_kernel<2, __half, float>, xh); break;
            case 3:  launch(gguf_gemv_fused_kernel<3, __half, float>, xh); break;
            default: launch(gguf_gemv_fused_kernel<0, __half, float>, xh); break;
        }
    } else {
        const float* xf = reinterpret_cast<const float*>(x);
        switch (act_mode) {
            case 1:  launch(gguf_gemv_fused_kernel<1, float, float>, xf); break;
            case 2:  launch(gguf_gemv_fused_kernel<2, float, float>, xf); break;
            case 3:  launch(gguf_gemv_fused_kernel<3, float, float>, xf); break;
            default: launch(gguf_gemv_fused_kernel<0, float, float>, xf); break;
        }
    }
    return true;
}

// `dk_llm_embed_gather_gguf_bf16` with the rows decoded to FP32.
bool dk_llm_embed_gather_gguf_f32(
    const uint8_t* raw_blocks,
    uint32_t ggml_type,
    const int32_t* token_ids_dev,
    float* out_f32,
    int num_tokens,
    int vocab_size,
    int dim,
    void* stream
) {
    int blk_elems = 0, blk_bytes = 0;
    if (dim <= 0 || vocab_size <= 0 || !gguf_block_info_hd(ggml_type, blk_elems, blk_bytes) || (dim % blk_elems) != 0) {
        return false;
    }
    if (num_tokens <= 0) return true;
    const int blks_per_row = dim / blk_elems;
    const int64_t total_blocks = static_cast<int64_t>(num_tokens) * blks_per_row;
    const unsigned int grid = static_cast<unsigned int>((total_blocks + 7) / 8);
    gguf_dequant_tile_kernel<float><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        raw_blocks, ggml_type, blk_elems, blk_bytes,
        out_f32, 0, total_blocks,
        token_ids_dev, blks_per_row, vocab_size
    );
    return true;
}

__global__ void __launch_bounds__(256) mxfp8_quantize_act_swizzled_kernel(
    const void* __restrict__ x_in,
    int dtype_code, // 0=f32, 1=f16, 2=bf16
    int act_mode,   // 0=None, 1=GeluTanh
    uint8_t* __restrict__ q_fp8_out,
    uint8_t* __restrict__ scale_swiz_out,
    int64_t m_rows,
    int64_t k_cols,
    int64_t kb_count,
    int64_t c_tiles
) {
    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // Each warp processes one (row m, 4-block tile ct) = up to 128 elements (4 elements per lane)
    const int64_t tile_idx = static_cast<int64_t>(blockIdx.x) * 8 + warp_id;
    const int64_t total_tiles = m_rows * c_tiles;
    if (tile_idx >= total_tiles) return;

    const int64_t m = tile_idx / c_tiles;
    const int64_t ct = tile_idx - m * c_tiles;
    const int c_in = lane >> 3; // 0..3 (which of the 4 32-elem blocks in this 128-elem tile)
    const int64_t kb = (ct << 2) + c_in;
    const int64_t col0 = (ct << 7) + (lane << 2);
    const bool valid_blk = (kb < kb_count);

    float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (valid_blk) {
        const int64_t elem0 = m * k_cols + col0;
        if (dtype_code == 2) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __nv_bfloat16*>(x_in) + elem0
            );
            const __nv_bfloat162 b01 = *reinterpret_cast<const __nv_bfloat162*>(&raw.x);
            const __nv_bfloat162 b23 = *reinterpret_cast<const __nv_bfloat162*>(&raw.y);
            const float2 f01 = __bfloat1622float2(b01);
            const float2 f23 = __bfloat1622float2(b23);
            vals[0] = f01.x;
            vals[1] = f01.y;
            vals[2] = f23.x;
            vals[3] = f23.y;
        } else if (dtype_code == 1) {
            const uint2 raw = *reinterpret_cast<const uint2*>(
                reinterpret_cast<const __half*>(x_in) + elem0
            );
            const __half2 h01 = *reinterpret_cast<const __half2*>(&raw.x);
            const __half2 h23 = *reinterpret_cast<const __half2*>(&raw.y);
            const float2 f01 = __half22float2(h01);
            const float2 f23 = __half22float2(h23);
            vals[0] = f01.x;
            vals[1] = f01.y;
            vals[2] = f23.x;
            vals[3] = f23.y;
        } else {
            const float4 f = *reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(x_in) + elem0
            );
            vals[0] = f.x;
            vals[1] = f.y;
            vals[2] = f.z;
            vals[3] = f.w;
        }
        if (act_mode == 1) {
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                vals[e] = gelu_tanh_q4(vals[e]);
            }
        }
    }

    float amax = fmaxf(fmaxf(fabsf(vals[0]), fabsf(vals[1])), fmaxf(fabsf(vals[2]), fabsf(vals[3])));
    // Reduce across the 8 lanes belonging to the same 32-element MXFP8 block (`c_in`)
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t e8m0 = 0;
    float inv_scale = 0.0f;
    if (valid_blk && amax > 0.0f) {
        const float min_e8m0 = __uint_as_float(0x00400000u); // 2^-127 subnormal f32
        const float scale_needed = fmaxf(amax * (1.0f / 448.0f), min_e8m0);
        const uint32_t u = __float_as_uint(scale_needed);
        int exp_b = (u <= 0x00400000u) ? 0 : static_cast<int>((u + 0x007fffffu) >> 23);
        if (exp_b > 254) exp_b = 254;
        e8m0 = static_cast<uint8_t>(exp_b);
        const float sc = (exp_b == 0) ? min_e8m0 : __uint_as_float(static_cast<uint32_t>(exp_b) << 23);
        inv_scale = 1.0f / sc;
    }

    if (valid_blk) {
        uint8_t fp8_b[4];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float q_sc = fminf(fmaxf(vals[e] * inv_scale, -448.0f), 448.0f);
            fp8_b[e] = (amax > 0.0f)
                ? static_cast<uint8_t>(__nv_cvt_float_to_fp8(q_sc, __NV_SATFINITE, __NV_E4M3))
                : 0u;
        }
        *reinterpret_cast<uint32_t*>(q_fp8_out + m * k_cols + col0) =
            *reinterpret_cast<const uint32_t*>(fp8_b);
    }

    // Pack all 4 `c_in = 0..3` E8M0 scales into one 32-bit aligned store (auto zero-padding tail `c_in >= kb_count - 4*ct`)
    const uint32_t s0 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e8m0), 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e8m0), 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e8m0), 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, static_cast<uint32_t>(e8m0), 24);
    if (lane == 0) {
        const uint32_t packed4 = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        const int64_t rt = m >> 7;
        const int64_t rem = m & 127;
        const int64_t r32 = rem >> 5;
        const int64_t r_in = rem & 31;
        const int64_t swiz_idx = ((rt * c_tiles + ct) << 9) + (r_in << 4) + (r32 << 2);
        *reinterpret_cast<uint32_t*>(scale_swiz_out + swiz_idx) = packed4;
    }
}

void dk_mxfp8_quantize_act_swizzled(
    const void* x_in,
    int dtype_code,
    int act_mode,
    uint8_t* q_fp8_out,
    uint8_t* scale_swiz_out,
    int64_t m_rows,
    int64_t k_cols,
    void* stream
) {
    if (m_rows <= 0 || k_cols <= 0 || (k_cols & 31) != 0) return;
    const int64_t kb_count = k_cols >> 5;
    const int64_t c_tiles = (kb_count + 3) >> 2;
    const int64_t total_tiles = m_rows * c_tiles;
    const unsigned int grid = static_cast<unsigned int>((total_tiles + 7) / 8);
    mxfp8_quantize_act_swizzled_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        x_in, dtype_code, act_mode, q_fp8_out, scale_swiz_out, m_rows, k_cols, kb_count, c_tiles
    );
}

} // extern "C"
