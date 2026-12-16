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

// On-the-fly W4A8 -> smem INT8 + SM80 `m16n8k32.s32.s8.s8.s32` Tensor Core GEMM (optimal for M = 2..64)
template <typename OutT>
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
    int epilogue_mode
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ __align__(16) int8_t smem_A[64][80];
    __shared__ __align__(16) int8_t smem_B[64][80];
    __shared__ float s_lut[16];

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    if (tid < 16) s_lut[tid] = codebook16[tid];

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
        uint8_t sr_u8 = f32_to_ue4m3_byte(gs * inv_s_chan);
        sr_row[blk] = sr_u8;
        float sr_f = ue4m3_byte_to_f32(sr_u8);

        float grid_lv[16];
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            grid_lv[c] = static_cast<float>(float_to_i8_rn_sat(s_lut[c] * sr_f));
        }

        uint8_t packed[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float t0 = gw[2 * j] * inv_s_chan;
            float t1 = gw[2 * j + 1] * inv_s_chan;
            int c0 = 0, c1 = 0;
            float d0 = fabsf(t0 - grid_lv[0]), d1 = fabsf(t1 - grid_lv[0]);
            #pragma unroll
            for (int c = 1; c < 16; ++c) {
                float e0 = fabsf(t0 - grid_lv[c]);
                if (e0 < d0) { d0 = e0; c0 = c; }
                float e1 = fabsf(t1 - grid_lv[c]);
                if (e1 < d1) { d1 = e1; c1 = c; }
            }
            packed[j] = static_cast<uint8_t>((c0 & 0xF) | ((c1 & 0xF) << 4));
        }
        *reinterpret_cast<uint64_t*>(q_row + (blk << 3)) = *reinterpret_cast<const uint64_t*>(packed);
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
        case 20u: blk_elems = 32;  blk_bytes = 18;  return true; // IQ4_NL
        case 23u: blk_elems = 256; blk_bytes = 136; return true; // IQ4_XS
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
    return ggml_type == 2u || ggml_type == 8u || ggml_type == 12u || ggml_type == 13u
        || ggml_type == 14u || ggml_type == 20u || ggml_type == 23u;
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
// `gguf_k_kernel_has_type` names: Q4_0 (`TYPE` 2), Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14),
// IQ4_NL (20) and IQ4_XS (23). Each 16 inputs become 15-bit integers of a step of their own, a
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
    // minimum taken off (Q4_K, Q5_K) and the sum of their integers for the others.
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
            s_grp[qd >> 2] = make_float2(step, (TYPE == 12 || TYPE == 13) ? sum : static_cast<float>(isum));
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
#define DK_GGUF_K_TYPES(DO) DO(2) DO(8) DO(12) DO(13) DO(14) DO(20) DO(23)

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
