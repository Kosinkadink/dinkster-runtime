// Shared prelude of every Vulkan compute kernel: raw device pointers as buffer references,
// BF16/FP16/FP32 conversions with the same rounding as the CUDA kernels, and grid-stride
// indexing over the 2-D workgroup grid `vulkan::grid` builds.
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require

layout(buffer_reference, std430, buffer_reference_align = 1) buffer PU8 { uint8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 1) buffer PI8 { int8_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) buffer PU16 { uint16_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer PF32 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer PI32 { int v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer PU32 { uint v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer PI64 { int64_t v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer PU64 { uint64_t v[]; };

// Optional pointers. A kernel may skip a load through an absent pointer only when the load's
// index varies per invocation: some drivers (Mesa lavapipe) execute loads from a uniform
// address even under an untaken branch, and also in the iteration that exits a loop, so a
// uniform load indexed by a loop variable must stay in bounds one iteration past the end
// (clamp the index). Absent pointers read at a uniform address are therefore never null: the
// host passes the device's zeroed null page and a presence flag.
#define IF_SET(p) if ((p) != 0ul)

// Element type codes shared with the host API: 0 = FP32, 1 = FP16, anything else = BF16.
#define DT_F32 0
#define DT_F16 1
#define DT_BF16 2

float bf2f(uint b) { return uintBitsToFloat(b << 16); }

// Round to nearest even; NaN stays a quiet NaN (matches `__float2bfloat16_rn`).
uint f2bf(float f) {
    uint u = floatBitsToUint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (u >> 16) | 0x40u;
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return u >> 16;
}

float h2f(uint h) { return unpackHalf2x16(h).x; }

// Round to nearest even with overflow to infinity (matches `__float2half_rn`).
uint f2h(float f) {
    uint x = floatBitsToUint(f);
    uint sign = (x >> 16) & 0x8000u;
    uint a = x & 0x7fffffffu;
    if (a >= 0x7f800000u) {
        return sign | (a > 0x7f800000u ? 0x7e00u : 0x7c00u);
    }
    if (a >= 0x477ff000u) {
        return sign | 0x7c00u;
    }
    if (a < 0x38800000u) {
        // Subnormal or zero: shift the implicit-one mantissa into place, round to nearest even.
        if (a < 0x33000000u) {
            return sign;
        }
        uint e = a >> 23;
        uint m = (a & 0x7fffffu) | 0x800000u;
        uint shift = 126u - e;
        uint r = m >> shift;
        uint rem = m & ((1u << shift) - 1u);
        uint half_ = 1u << (shift - 1u);
        if (rem > half_ || (rem == half_ && (r & 1u) != 0u)) {
            r += 1u;
        }
        return sign | r;
    }
    uint r = a - 0x38000000u;
    uint lo = r & 0x1fffu;
    r >>= 13;
    if (lo > 0x1000u || (lo == 0x1000u && (r & 1u) != 0u)) {
        r += 1u;
    }
    return sign | r;
}

// Element access by 64-bit index: GLSL array indices are 32-bit, so the index becomes
// address arithmetic on the raw pointer.
// OCP FP8 E4M3FN (bias 7, no infinities, 0x7f/0xff are NaN).
float e4m3_to_f(uint b) {
    uint s = b & 0x80u;
    uint e = (b >> 3) & 0xfu;
    uint m = b & 7u;
    float v;
    if (e == 15u && m == 7u) {
        v = uintBitsToFloat(0x7fc00000u);
    } else if (e == 0u) {
        v = float(m) * 0.001953125;
    } else {
        v = (1.0 + float(m) * 0.125) * exp2(float(int(e) - 7));
    }
    return s != 0u ? -v : v;
}

float ld(int dt, uint64_t p, uint64_t i) {
    if (dt == DT_F32) {
        return PF32(p + i * 4ul).v[0];
    }
    uint b = uint(PU16(p + i * 2ul).v[0]);
    return dt == DT_F16 ? h2f(b) : bf2f(b);
}

void st(int dt, uint64_t p, uint64_t i, float x) {
    if (dt == DT_F32) {
        PF32(p + i * 4ul).v[0] = x;
    } else {
        PU16(p + i * 2ul).v[0] = uint16_t(dt == DT_F16 ? f2h(x) : f2bf(x));
    }
}

float ldbf(uint64_t p, uint64_t i) { return bf2f(uint(PU16(p + i * 2ul).v[0])); }
void stbf(uint64_t p, uint64_t i, float x) { PU16(p + i * 2ul).v[0] = uint16_t(f2bf(x)); }
float ldf(uint64_t p, uint64_t i) { return PF32(p + i * 4ul).v[0]; }
void stf(uint64_t p, uint64_t i, float x) { PF32(p + i * 4ul).v[0] = x; }
int ldi(uint64_t p, uint64_t i) { return PI32(p + i * 4ul).v[0]; }
uint ldu8(uint64_t p, uint64_t i) { return uint(PU8(p + i).v[0]); }
int ldi8(uint64_t p, uint64_t i) { return int(PI8(p + i).v[0]); }

uint dk_group() { return gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x; }
uint dk_groups() { return gl_NumWorkGroups.x * gl_NumWorkGroups.y; }
// Macros, because `gl_WorkGroupSize` is only readable after the kernel declares its size.
#define DK_GID (uint64_t(dk_group()) * gl_WorkGroupSize.x + gl_LocalInvocationID.x)
#define DK_GSTRIDE (uint64_t(dk_groups()) * gl_WorkGroupSize.x)

float sigmoidf(float x) { return 1.0 / (1.0 + exp(-x)); }
float siluf(float x) { return x / (1.0 + exp(-x)); }
// tanh that stays finite for large arguments on every driver.
float tanhf(float x) { return tanh(clamp(x, -15.0, 15.0)); }
float gelu_tanh(float x) {
    float u = 0.7978845608028654 * (x + 0.044715 * x * x * x);
    return 0.5 * x * (1.0 + tanhf(u));
}
// erf with an absolute error below 1.5e-7 (Abramowitz and Stegun 7.1.26).
float erff(float x) {
    float a = abs(x);
    float t = 1.0 / (1.0 + 0.3275911 * a);
    float y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return x < 0.0 ? -y : y;
}
float gelu_erf(float x) { return 0.5 * x * (1.0 + erff(x * 0.7071067811865476)); }
