// Tanh-approximated GELU for AMD GPUs: `dk_gelu_tanh_bf16` / `dk_gelu_tanh_f16`, which the
// hipified CUDA build runs one element per thread through the library tanhf. Here each thread
// handles eight elements with 16-byte loads and stores, and the activation uses the identity
// 0.5 * (1 + tanh(u)) = 1 / (1 + exp(-2u)), so
//   gelu(x) = x / (1 + 2^(-2 * log2(e) * sqrt(2 / pi) * (x + 0.044715 x^3)))
// on the hardware exp2 and reciprocal. That form loses nothing to cancellation for large
// negative x, and stays within a few FP32 ulps of the tanhf form before rounding to 16 bits.

#include "dk_cuda_compat.h"

namespace {

__device__ __forceinline__ float gelu_tanh_fast(float x) {
    // -2 * log2(e) * sqrt(2 / pi)
    constexpr float kA = -2.302208198144325f;
    const float u = x * fmaf(0.044715f * x, x, 1.0f);
    return x * __builtin_amdgcn_rcpf(1.0f + __builtin_amdgcn_exp2f(kA * u));
}

template <typename T>
__device__ __forceinline__ uint16_t gelu_bits(uint16_t b);
template <>
__device__ __forceinline__ uint16_t gelu_bits<__hip_bfloat16>(uint16_t b) {
    return __bfloat16_as_ushort(__float2bfloat16(gelu_tanh_fast(__bfloat162float(__ushort_as_bfloat16(b)))));
}
template <>
__device__ __forceinline__ uint16_t gelu_bits<__half>(uint16_t b) {
    return __half_as_ushort(__float2half(gelu_tanh_fast(__half2float(__ushort_as_half(b)))));
}

// Thread i handles elements [8 i, 8 i + 8) with one 16-byte load and store when kVec, element by
// element otherwise.
template <typename T, bool kVec>
__global__ void __launch_bounds__(256) gelu_tanh_kernel(const uint16_t* __restrict__ x, uint16_t* __restrict__ y,
                                                        int64_t n) {
    const int64_t i0 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i0 >= n) return;
    if (kVec && i0 + 8 <= n) {
        uint4 v = *reinterpret_cast<const uint4*>(x + i0);
        uint32_t* w = reinterpret_cast<uint32_t*>(&v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = gelu_bits<T>((uint16_t)(w[i] & 0xffffu));
            const uint32_t hi = gelu_bits<T>((uint16_t)(w[i] >> 16));
            w[i] = lo | (hi << 16);
        }
        *reinterpret_cast<uint4*>(y + i0) = v;
    } else {
        const int64_t end = i0 + 8 < n ? i0 + 8 : n;
        for (int64_t i = i0; i < end; ++i) y[i] = gelu_bits<T>(x[i]);
    }
}

template <typename T>
void launch_gelu_tanh(const void* x, void* y, int64_t n, void* stream) {
    if (n <= 0) return;
    const unsigned grid = (unsigned)((n + 8 * 256 - 1) / (8 * 256));
    hipStream_t s = (hipStream_t)stream;
    if ((((uintptr_t)x | (uintptr_t)y) & 15u) == 0) {
        gelu_tanh_kernel<T, true><<<grid, 256, 0, s>>>((const uint16_t*)x, (uint16_t*)y, n);
    } else {
        gelu_tanh_kernel<T, false><<<grid, 256, 0, s>>>((const uint16_t*)x, (uint16_t*)y, n);
    }
}

}  // namespace

extern "C" void dk_rocm_k_gelu_tanh_vec_bf16(const void* x, void* y, int64_t n, void* stream) {
    launch_gelu_tanh<__hip_bfloat16>(x, y, n, stream);
}

extern "C" void dk_rocm_k_gelu_tanh_vec_f16(const void* x, void* y, int64_t n, void* stream) {
    launch_gelu_tanh<__half>(x, y, n, stream);
}
