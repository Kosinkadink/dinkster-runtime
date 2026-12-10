// CUDA source compatibility for compiling the reference kernels in `crates/dinkster-kernels/cuda/`
// with HIP. Every translation unit is compiled with `-include dk_cuda_compat.h`, and the
// `cuda_*.h` / `mma.h` headers in this directory forward here.
//
// Warps: the CUDA kernels are written for 32-lane warps (lane = tid & 31, warp = tid >> 5). Warp
// collectives here operate on 32-lane logical warps, which is exact on wave32 (RDNA) and splits a
// wave64 (CDNA) wavefront into two independent logical warps.
//
// Feature level: device code sees `__CUDA_ARCH__ == 800`, and device queries report compute
// capability 8.0 (see dk_hip_shim.cpp), so the kernels take their sm_80 paths. The sm_80 PTX they
// use is translated at build time into the `dk_ptx_*` functions in dk_ptx.h.
#pragma once

#define HIP_DISABLE_WARP_SYNC_BUILTINS 1
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <hip/hip_bf16.h>
#include <math.h>
#include <stdint.h>
#include <string.h>

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__CUDA_ARCH__)
#define __CUDA_ARCH__ 800
#endif

#define DK_LOGICAL_WARP 32

// Toolkit level: the kernels take their CUDA 12.8+ branches (for example the FP4 conversion
// intrinsic below), matching the CUDA 13 builds.
#ifndef CUDA_VERSION
#define CUDA_VERSION 12080
#endif

// Runtime API.
#define cudaStream_t hipStream_t
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaDeviceProp hipDeviceProp_t
#define cudaGetDevice hipGetDevice
#define cudaGetDeviceProperties hipGetDeviceProperties
#define cudaDeviceGetAttribute hipDeviceGetAttribute
#define cudaDevAttrComputeCapabilityMajor hipDeviceAttributeComputeCapabilityMajor
#define cudaDevAttrComputeCapabilityMinor hipDeviceAttributeComputeCapabilityMinor
#define cudaStreamCaptureStatus hipStreamCaptureStatus
#define cudaStreamCaptureStatusNone hipStreamCaptureStatusNone
#define cudaStreamIsCapturing hipStreamIsCapturing
#define cudaFuncSetAttribute dk_cuda_func_set_attribute
#define cudaFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define cudaMemsetAsync hipMemsetAsync
#define cudaGetLastError hipGetLastError
#define cudaGetErrorString hipGetErrorString
#define cudaMemcpyToSymbol hipMemcpyToSymbol
#define cudaGetSymbolAddress hipGetSymbolAddress
#define cudaDevAttrMultiProcessorCount hipDeviceAttributeMultiprocessorCount

// Library data-type codes, with CUDA's values.
typedef enum { CUDA_R_32F = 0, CUDA_R_16F = 2, CUDA_R_16BF = 14 } cudaDataType_t;

// CUDA accepts a kernel's address directly; HIP takes it as `const void*`.
template <typename F>
inline hipError_t dk_cuda_func_set_attribute(F* func, hipFuncAttribute attr, int value) {
    return hipFuncSetAttribute(reinterpret_cast<const void*>(func), attr, value);
}

// Types and conversions.
typedef __hip_bfloat16 __nv_bfloat16;
typedef __hip_bfloat162 __nv_bfloat162;
typedef __hip_bfloat16 nv_bfloat16;
typedef __hip_bfloat162 nv_bfloat162;

// Rounds a * b + c toward negative infinity. The product is exact in double precision, so the
// result is exact whenever the double sum is (operand exponents within 29 of each other).
__device__ __forceinline__ float __fmaf_rd(float a, float b, float c) {
    const double d = (double)a * (double)b + (double)c;
    float f = (float)d;
    if ((double)f > d) f = nextafterf(f, -INFINITY);
    return f;
}

__host__ __device__ __forceinline__ __hip_bfloat16 __float2bfloat16_rn(float v) { return __float2bfloat16(v); }
__host__ __device__ __forceinline__ __hip_bfloat162 __floats2bfloat162_rn(float a, float b) {
    __hip_bfloat162 r;
    r.x = __float2bfloat16(a);
    r.y = __float2bfloat16(b);
    return r;
}
__host__ inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }

// FP8 E4M3 in the OCP E4M3FN encoding (bias 7, no infinities, 0x7F / 0xFF are NaN), which is what
// CUDA `__nv_fp8_e4m3` and NVIDIA / OCP checkpoints store. Conversions are done in software so the
// bytes are interpreted identically on every target, including gfx94x whose hardware FP8 is FNUZ.
typedef unsigned char __nv_fp8_storage_t;
enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 };
enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 };

__host__ __device__ __forceinline__ float dk_e4m3_to_f32(unsigned char b) {
    const unsigned e = (b >> 3) & 15u;
    const unsigned m = b & 7u;
    float v;
    if (e == 15u && m == 7u) {
        v = __builtin_nanf("");
    } else if (e == 0u) {
        v = ldexpf((float)m, -9);
    } else {
        v = ldexpf((float)(8u + m), (int)e - 10);
    }
    return (b & 0x80u) ? -v : v;
}

// Round to nearest even, saturating to +-448 (CUDA `__NV_SATFINITE`); NaN maps to 0x7F.
__host__ __device__ __forceinline__ unsigned char dk_f32_to_e4m3_satfinite(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    const unsigned char sign = (unsigned char)((bits >> 24) & 0x80u);
    bits &= 0x7fffffffu;
    if (bits > 0x7f800000u) return 0x7f;
    float a;
    memcpy(&a, &bits, 4);
    if (a >= 0.015625f) {
        uint32_t r = bits >> 20;
        const uint32_t rem = bits & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (r & 1u))) r += 1u;
        const int e = (int)(r >> 3) - 127 + 7;
        unsigned code = (e > 15) ? 0x7fu : (((unsigned)e << 3) | (r & 7u));
        if (code > 0x7eu) code = 0x7eu;
        return (unsigned char)(sign | code);
    }
    // Subnormal range: multiples of 2^-9; a result of 8 is the smallest normal, 0x08.
    return (unsigned char)(sign | (unsigned)rintf(a * 512.0f));
}

__host__ __device__ __forceinline__ __nv_fp8_storage_t __nv_cvt_float_to_fp8(float x, __nv_saturation_t sat,
                                                                              __nv_fp8_interpretation_t kind) {
    (void)sat;
    (void)kind;
    return dk_f32_to_e4m3_satfinite(x);
}

// FP4 E2M1 (CUDA 12.8 `cuda_fp4.h`): round to nearest even, saturating to +-6, with the sign
// taken from the sign bit so -0.0 and negative values that round to zero encode as 0x8.
typedef unsigned char __nv_fp4x2_storage_t;
enum __nv_fp4_interpretation_t { __NV_E2M1 = 0 };
enum cudaRoundMode { cudaRoundNearest = 0, cudaRoundZero = 1, cudaRoundPosInf = 2, cudaRoundMinInf = 3 };

__host__ __device__ __forceinline__ unsigned char dk_f32_to_e2m1(float v) {
    const unsigned char sign = signbit(v) ? 8u : 0u;
    const float a = fabsf(v);
    unsigned char code;
    if (a <= 0.25f) {
        code = 0u;
    } else if (a < 0.75f) {
        code = 1u;
    } else if (a <= 1.25f) {
        code = 2u;
    } else if (a < 1.75f) {
        code = 3u;
    } else if (a <= 2.5f) {
        code = 4u;
    } else if (a < 3.5f) {
        code = 5u;
    } else if (a <= 5.0f) {
        code = 6u;
    } else {
        code = 7u;
    }
    return (unsigned char)(sign | code);
}

// `x` goes to the low nibble and `y` to the high nibble.
__host__ __device__ __forceinline__ __nv_fp4x2_storage_t __nv_cvt_float2_to_fp4x2(float2 v, __nv_fp4_interpretation_t kind,
                                                                                   cudaRoundMode mode) {
    (void)kind;
    (void)mode;
    return (__nv_fp4x2_storage_t)(dk_f32_to_e2m1(v.x) | (dk_f32_to_e2m1(v.y) << 4));
}

struct __nv_fp8_e4m3 {
    unsigned char __x;
    __nv_fp8_e4m3() = default;
    __host__ __device__ explicit __nv_fp8_e4m3(float f) : __x(dk_f32_to_e4m3_satfinite(f)) {}
    __host__ __device__ explicit operator float() const { return dk_e4m3_to_f32(__x); }
};

// FP8 E5M2 (bias 15, with infinities), stored as in CUDA `__nv_fp8_e5m2`.
__host__ __device__ __forceinline__ float dk_e5m2_to_f32(unsigned char b) {
    const unsigned e = (b >> 2) & 31u;
    const unsigned m = b & 3u;
    float v;
    if (e == 31u) {
        v = m ? __builtin_nanf("") : __builtin_inff();
    } else if (e == 0u) {
        v = ldexpf((float)m, -16);
    } else {
        v = ldexpf((float)(4u + m), (int)e - 17);
    }
    return (b & 0x80u) ? -v : v;
}

// E5M2 is the upper byte of an FP16 value; round to nearest even, saturating to +-57344.
__host__ __device__ __forceinline__ unsigned char dk_f32_to_e5m2_satfinite(float f) {
    if (!(f == f)) return 0x7f;
    const float a = fminf(fabsf(f), 57344.0f);
    _Float16 h = (_Float16)(signbit(f) ? -a : a);
    uint16_t bits;
    memcpy(&bits, &h, 2);
    const uint16_t rem = bits & 0xffu;
    uint16_t top = bits >> 8;
    if (rem > 0x80u || (rem == 0x80u && (top & 1u))) top += 1u;
    if ((top & 0x7fu) > 0x7bu) top = (uint16_t)((top & 0x80u) | 0x7bu);
    return (unsigned char)top;
}

struct __nv_fp8_e5m2 {
    unsigned char __x;
    __nv_fp8_e5m2() = default;
    __host__ __device__ explicit __nv_fp8_e5m2(float f) : __x(dk_f32_to_e5m2_satfinite(f)) {}
    __host__ __device__ explicit operator float() const { return dk_e5m2_to_f32(__x); }
};

// Integer intrinsics.
__device__ __forceinline__ int __dp4a(int a, int b, int c) {
    int r = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        r += (int)(int8_t)(a >> (8 * i)) * (int)(int8_t)(b >> (8 * i));
    }
    return r;
}

// Warp collectives on 32-lane logical warps.
template <typename T>
__device__ __forceinline__ T __shfl_sync(unsigned mask, T v, int src, int width = DK_LOGICAL_WARP) {
    (void)mask;
    return __shfl(v, src, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_xor_sync(unsigned mask, T v, int lane_mask, int width = DK_LOGICAL_WARP) {
    (void)mask;
    return __shfl_xor(v, lane_mask, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_down_sync(unsigned mask, T v, unsigned delta, int width = DK_LOGICAL_WARP) {
    (void)mask;
    return __shfl_down(v, delta, width);
}
template <typename T>
__device__ __forceinline__ T __shfl_up_sync(unsigned mask, T v, unsigned delta, int width = DK_LOGICAL_WARP) {
    (void)mask;
    return __shfl_up(v, delta, width);
}
__device__ __forceinline__ unsigned dk_logical_ballot(int pred) {
    const unsigned long long b = __ballot(pred);
    const unsigned shift = (unsigned)(__lane_id() & ~(DK_LOGICAL_WARP - 1)) & 63u;
    return (unsigned)((b >> shift) & 0xffffffffull);
}
__device__ __forceinline__ unsigned __ballot_sync(unsigned mask, int pred) { return dk_logical_ballot(pred) & mask; }
__device__ __forceinline__ int __all_sync(unsigned mask, int pred) { return (dk_logical_ballot(pred) & mask) == mask; }
__device__ __forceinline__ int __any_sync(unsigned mask, int pred) { return (dk_logical_ballot(pred) & mask) != 0; }
__device__ __forceinline__ unsigned __activemask() { return dk_logical_ballot(1); }
__device__ __forceinline__ void __syncwarp(unsigned mask = 0xffffffffu) {
    (void)mask;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
__device__ __forceinline__ void __nanosleep(unsigned ns) {
    (void)ns;
    __builtin_amdgcn_s_sleep(2);
}

#include "dk_ptx.h"
