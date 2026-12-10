// FP8 (OCP E4M3, as stored by safetensors float8_e4m3fn) weight rows to BF16 or FP16 for AMD
// GPUs: `dk_fp8_dequant_tile`, which the hipified CUDA build implements one byte per thread with
// a 64-bit divide per element and so runs at about half the memory bandwidth. Here each thread
// converts eight bytes of one row with one 8-byte load and one 16-byte store when k is a multiple
// of 8 and the pointers allow it, and element by element otherwise. The result is the same:
// the decoded value times the row (or tensor) scale in FP32, rounded to nearest even.

#include "dk_cuda_compat.h"

namespace {

// Exact OCP E4M3 decode: bias 7, subnormals m * 2^-9, S.1111.111 is NaN and there is no infinity.
__device__ __forceinline__ float e4m3_to_f32(uint32_t b) {
    const uint32_t mag = b & 0x7fu;
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    if (mag == 0x7fu) return __int_as_float(0x7fc00000) * sign;
    if (mag < 8u) return sign * (float)mag * 0.001953125f;
    return __uint_as_float(((b & 0x80u) << 24) | ((mag + (120u << 3)) << 20));
}

template <typename T>
__device__ __forceinline__ uint16_t to_bits(float v);
template <>
__device__ __forceinline__ uint16_t to_bits<__hip_bfloat16>(float v) {
    return __bfloat16_as_ushort(__float2bfloat16(v));
}
template <>
__device__ __forceinline__ uint16_t to_bits<__half>(float v) {
    return __half_as_ushort(__float2half(v));
}

// blockIdx.y (striding by gridDim.y) picks the row, x the eight-column group.
template <typename T, bool kVec>
__global__ void __launch_bounds__(256) fp8_dequant_rows_kernel(const uint8_t* __restrict__ w,
                                                               const float* __restrict__ scales, int scale_is_scalar,
                                                               uint16_t* __restrict__ out, int64_t row_offset,
                                                               int64_t row_count, int64_t k) {
    const int64_t c = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (c >= k) return;
    for (int64_t r = blockIdx.y; r < row_count; r += gridDim.y) {
        const int64_t rg = row_offset + r;
        const float s = scale_is_scalar ? scales[0] : scales[rg];
        const uint8_t* src = w + rg * k + c;
        uint16_t* dst = out + r * k + c;
        if (kVec) {
            const uint2 in = *reinterpret_cast<const uint2*>(src);
            uint32_t h[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t word = i < 2 ? in.x : in.y;
                const int sh = (i & 1) * 16;
                const uint16_t lo = to_bits<T>(e4m3_to_f32((word >> sh) & 0xffu) * s);
                const uint16_t hi = to_bits<T>(e4m3_to_f32((word >> (sh + 8)) & 0xffu) * s);
                h[i] = (uint32_t)lo | ((uint32_t)hi << 16);
            }
            *reinterpret_cast<uint4*>(dst) = make_uint4(h[0], h[1], h[2], h[3]);
        } else {
            const int n = (int)min<int64_t>(8, k - c);
            for (int i = 0; i < n; ++i) dst[i] = to_bits<T>(e4m3_to_f32(src[i]) * s);
        }
    }
}

template <typename T>
void launch_fp8_dequant(const uint8_t* w, const float* scales, int scale_is_scalar, void* out, int64_t row_offset,
                        int64_t row_count, int64_t k, hipStream_t s) {
    const int64_t groups = (k + 7) / 8;
    dim3 grid((unsigned)((groups + 255) / 256), (unsigned)(row_count < 65535 ? row_count : 65535));
    const bool vec = k % 8 == 0 && ((uintptr_t)(w + row_offset * k) & 7u) == 0 && ((uintptr_t)out & 15u) == 0;
    if (vec) {
        fp8_dequant_rows_kernel<T, true><<<grid, 256, 0, s>>>(w, scales, scale_is_scalar, (uint16_t*)out, row_offset,
                                                              row_count, k);
    } else {
        fp8_dequant_rows_kernel<T, false><<<grid, 256, 0, s>>>(w, scales, scale_is_scalar, (uint16_t*)out, row_offset,
                                                               row_count, k);
    }
}

}  // namespace

// dtype_code 2 writes BF16 and 1 writes FP16; other codes write nothing, as in the CUDA build.
extern "C" void dk_rocm_k_fp8_dequant_tile(const uint8_t* w_fp8, const float* w_scales, int w_scale_is_scalar,
                                         void* out_tile, int dtype_code, int64_t row_offset, int64_t row_count,
                                         int64_t k, void* stream) {
    if (row_count <= 0 || k <= 0) return;
    hipStream_t s = (hipStream_t)stream;
    if (dtype_code == 2) {
        launch_fp8_dequant<__hip_bfloat16>(w_fp8, w_scales, w_scale_is_scalar, out_tile, row_offset, row_count, k, s);
    } else if (dtype_code == 1) {
        launch_fp8_dequant<__half>(w_fp8, w_scales, w_scale_is_scalar, out_tile, row_offset, row_count, k, s);
    }
}
