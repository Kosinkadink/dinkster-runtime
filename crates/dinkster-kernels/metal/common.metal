// Shared MSL helpers for the Metal kernel library: storage-type conversions used by every kernel.
//
// BF16 travels as `ushort` and is converted with integer shifts, which works on every Apple GPU
// family (M1 / M2 lack `bfloat` arithmetic); math runs in FP32.

#include <metal_stdlib>
using namespace metal;

inline float bf16_to_f(ushort b) { return as_type<float>(uint(b) << 16); }

// Round to nearest even, keeping NaN a quiet NaN.
inline ushort f_to_bf16(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16) | 0x40u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

inline float f16_to_f(ushort h) { return float(as_type<half>(h)); }
inline ushort f_to_f16(float v) { return as_type<ushort>(half(v)); }

// OCP FP8 E4M3FN: bias 7, no infinities, 0x7f / 0xff are NaN.
inline float fp8e4m3_to_f(uchar v) {
    const uint e = (v >> 3) & 0xfu;
    const uint m = v & 0x7u;
    float r;
    if (e == 0xfu && m == 0x7u) {
        r = NAN;
    } else if (e == 0u) {
        r = float(m) * 0.001953125f;
    } else {
        r = (1.0f + float(m) * 0.125f) * exp2(float(int(e) - 7));
    }
    return (v & 0x80u) ? -r : r;
}

// Round to nearest even, saturating to +-448; NaN encodes as 0x7f.
inline uchar f_to_fp8e4m3(float v) {
    const uint bits = as_type<uint>(v);
    const uchar sign = (bits >> 31) ? uchar(0x80) : uchar(0);
    if ((bits & 0x7fffffffu) > 0x7f800000u) {
        return sign | uchar(0x7f);
    }
    const float a = min(fabs(v), 448.0f);
    if (a < 0.015625f) {
        // Subnormal step 2^-9; rounding up to 8 lands on the smallest normal, 0x08.
        return sign | uchar(rint(a * 512.0f));
    }
    uint u = as_type<uint>(a);
    u += 0x7ffffu + ((u >> 20) & 1u);
    const uint e = (u >> 23) - 127u + 7u;
    return sign | uchar((e << 3) | ((u >> 20) & 7u));
}

// MX block scale: 2^(e - 127), with 0xff mapped to 0 as the CUDA kernels do.
inline float e8m0_to_f(uchar e) { return e == 255 ? 0.0f : as_type<float>(uint(e) << 23); }

inline float silu_f(float x) { return x / (1.0f + precise::exp(-x)); }

inline float gelu_tanh_f(float x) {
    return 0.5f * x * (1.0f + precise::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

// Storage dtype codes shared with the CUDA kernels: 0 = FP32, 1 = FP16, 2 = BF16.
inline float load_any(device const uchar* base, ulong i, uint dtype) {
    if (dtype == 0u) {
        return ((device const float*)base)[i];
    }
    const ushort h = ((device const ushort*)base)[i];
    return dtype == 1u ? f16_to_f(h) : bf16_to_f(h);
}

inline void store_any(device uchar* base, ulong i, uint dtype, float v) {
    if (dtype == 0u) {
        ((device float*)base)[i] = v;
    } else {
        ((device ushort*)base)[i] = dtype == 1u ? f_to_f16(v) : f_to_bf16(v);
    }
}
