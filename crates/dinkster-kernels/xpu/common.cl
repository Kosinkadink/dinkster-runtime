// Helpers prepended to every XPU kernel program.
//
// Element codes follow the CUDA sources' dtype_code convention: 0 = f32, 1 = f16, 2 = bf16.
// BF16 and FP16 values are stored as raw ushort bits; conversions round to nearest even,
// matching __float2bfloat16_rn and __float2half_rn.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define DK_F32 0
#define DK_F16 1
#define DK_BF16 2

inline float bf16_to_f32(ushort h) { return as_float(((uint)h) << 16); }

inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (ushort)((u >> 16) | 0x40u);
    }
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float f16_to_f32(ushort h) { return vload_half(0, (const __private half*)&h); }

inline ushort f32_to_f16(float f) {
    ushort h;
    vstore_half_rte(f, 0, (__private half*)&h);
    return h;
}

// OCP FP8 E4M3FN: bias 7, no infinities, 0x7f / 0xff are NaN.
inline float fp8e4m3_to_f32(uchar x) {
    uint s = (uint)(x & 0x80) << 24;
    uint e = (x >> 3) & 0xf;
    uint m = x & 0x7;
    if ((x & 0x7f) == 0x7f) {
        return as_float(s | 0x7fc00000u);
    }
    if (e == 0) {
        float v = (float)m * 0.001953125f;
        return s ? -v : v;
    }
    return as_float(s | ((e + 120u) << 23) | (m << 20));
}

inline float ld(const __global void* p, long i, int code) {
    if (code == DK_F32) return ((const __global float*)p)[i];
    ushort h = ((const __global ushort*)p)[i];
    return code == DK_BF16 ? bf16_to_f32(h) : f16_to_f32(h);
}

inline void st(__global void* p, long i, int code, float v) {
    if (code == DK_F32) {
        ((__global float*)p)[i] = v;
    } else {
        ((__global ushort*)p)[i] = code == DK_BF16 ? f32_to_bf16(v) : f32_to_f16(v);
    }
}

// Rounds through the storage type, for intermediates the CUDA kernels keep in BF16 / FP16.
inline float round_to(float v, int code) {
    if (code == DK_BF16) return bf16_to_f32(f32_to_bf16(v));
    if (code == DK_F16) return f16_to_f32(f32_to_f16(v));
    return v;
}

inline float ldb(const __global ushort* p, long i) { return bf16_to_f32(p[i]); }
inline void stb(__global ushort* p, long i, float v) { p[i] = f32_to_bf16(v); }

inline float silu_f(float x) { return x / (1.0f + exp(-x)); }

inline float gelu_tanh_f(float x) {
    const float k0 = 0.7978845608028654f;
    const float k1 = 0.044715f;
    return 0.5f * x * (1.0f + tanh(k0 * (x + k1 * x * x * x)));
}

inline float gelu_erf_f(float x) { return 0.5f * x * (1.0f + erf(x * 0.7071067811865476f)); }

// Work-group sums and maxima; every work-item of the group must call them.
inline float wg_sum(float v) { return work_group_reduce_add(v); }
inline float wg_max(float v) { return work_group_reduce_max(v); }
