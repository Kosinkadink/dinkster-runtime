// Metal shaders backing the HAL entry points: byte copies, fills, pitched 2D copies and the
// dense GEMMs that `hal.cu` runs through cuBLASLt on CUDA.
//
// BF16 values travel as `ushort` and are widened to FP32 in threadgroup memory, so every GEMM
// multiplies FP32 fragments with FP32 accumulation. That is exact for BF16 inputs and never
// overflows FP16 range on Apple7 / Apple8 (M1 / M2), which lack `bfloat` simdgroup MMA.

#include <metal_stdlib>
using namespace metal;

// ---------------------------------------------------------------------------------------------
// Copies and fills. All of them are grid-stride loops over `n` units of the kernel's width.
// ---------------------------------------------------------------------------------------------

struct CopyParams {
    ulong n;
};

#define DK_COPY_KERNEL(NAME, T)                                                              \
    kernel void NAME(device const T* src [[buffer(0)]],                                     \
                     device T* dst [[buffer(1)]],                                           \
                     constant CopyParams& p [[buffer(2)]],                                  \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.n; i += gsz) {                                            \
            dst[i] = src[i];                                                                \
        }                                                                                   \
    }

DK_COPY_KERNEL(dk_copy_u1, uchar)
DK_COPY_KERNEL(dk_copy_u2, ushort)
DK_COPY_KERNEL(dk_copy_u4, uint)
DK_COPY_KERNEL(dk_copy_u16, uint4)

struct FillParams {
    ulong n;
    uint value;
};

kernel void dk_fill_u1(device uchar* dst [[buffer(0)]],
                       constant FillParams& p [[buffer(1)]],
                       uint gid [[thread_position_in_grid]],
                       uint gsz [[threads_per_grid]]) {
    const uchar v = uchar(p.value & 0xffu);
    for (ulong i = gid; i < p.n; i += gsz) {
        dst[i] = v;
    }
}

kernel void dk_fill_u16(device uint4* dst [[buffer(0)]],
                        constant FillParams& p [[buffer(1)]],
                        uint gid [[thread_position_in_grid]],
                        uint gsz [[threads_per_grid]]) {
    const uint b = p.value & 0xffu;
    const uint w = b | (b << 8) | (b << 16) | (b << 24);
    const uint4 v = uint4(w);
    for (ulong i = gid; i < p.n; i += gsz) {
        dst[i] = v;
    }
}

struct Copy2dParams {
    ulong dpitch;
    ulong spitch;
    ulong width;
    ulong height;
};

#define DK_COPY2D_KERNEL(NAME, T)                                                            \
    kernel void NAME(device const T* src [[buffer(0)]],                                     \
                     device T* dst [[buffer(1)]],                                           \
                     constant Copy2dParams& p [[buffer(2)]],                                \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        const ulong total = p.width * p.height;                                             \
        for (ulong i = gid; i < total; i += gsz) {                                          \
            const ulong r = i / p.width;                                                    \
            const ulong c = i - r * p.width;                                                \
            dst[r * p.dpitch + c] = src[r * p.spitch + c];                                  \
        }                                                                                   \
    }

DK_COPY2D_KERNEL(dk_copy2d_u1, uchar)
DK_COPY2D_KERNEL(dk_copy2d_u2, ushort)
DK_COPY2D_KERNEL(dk_copy2d_u4, uint)
DK_COPY2D_KERNEL(dk_copy2d_u16, uint4)

// ---------------------------------------------------------------------------------------------
// Element conversions.
// ---------------------------------------------------------------------------------------------

inline float to_f(float x) { return x; }
inline float to_f(half x) { return float(x); }
inline float to_f(ushort bf) { return as_type<float>(uint(bf) << 16); }

// OCP FP8 E4M3FN (bias 7, no infinities, 0x7f / 0xff are NaN).
inline float to_f(uchar v) {
    const uint e = (v >> 3) & 0xfu;
    const uint m = v & 0x7u;
    float r;
    if (e == 0xfu && m == 0x7u) {
        r = NAN;
    } else if (e == 0u) {
        r = float(m) * 0.001953125f; // m * 2^-9
    } else {
        r = (1.0f + float(m) * 0.125f) * exp2(float(int(e) - 7));
    }
    return (v & 0x80u) ? -r : r;
}

template <typename T> T from_f(float v);
template <> float from_f<float>(float v) { return v; }
template <> half from_f<half>(float v) { return half(v); }
template <> ushort from_f<ushort>(float v) {
    uint u = as_type<uint>(v);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return ushort((u >> 16) | 0x40u);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

// E8M0 block scale of row `row`, 32-wide K block `kb`, in the cuBLASLt VEC32_UE8M0 layout:
// 128-row x 4-block tiles of 512 bytes, row tiles outermost, each tile ordered
// [row % 32][row / 32 % 4][kb % 4].
inline float mx_scale(device const uchar* s, uint row, uint kb, uint col_tiles) {
    const uint rt = row >> 7;
    const uint r128 = row & 127u;
    const uint off_in = (r128 & 31u) * 16u + (r128 >> 5) * 4u + (kb & 3u);
    const ulong off = (ulong(rt) * col_tiles + (kb >> 2)) * 512ul + off_in;
    const uchar e = s[off];
    return (e == 255) ? NAN : exp2(float(int(e) - 127));
}

// ---------------------------------------------------------------------------------------------
// Dense GEMM: row-major C[M, N] = alpha * scale * (A[M, K] @ B[N, K]^T) + beta * C (+ bias[N]).
// 64 x 64 output tile per threadgroup, four simdgroups of 32 x 32, K step 32.
// ---------------------------------------------------------------------------------------------

struct GemmParams {
    uint M;
    uint N;
    uint K;
    float alpha;
    float beta;
    uint has_bias;
    // 0: no scales; 1: per-tensor FP32 scales at sa[0] and sb[0]; 2: MXFP8 E8M0 block scales.
    uint scale_mode;
    // 4-block column tiles per 128-row tile in the MXFP8 scale layout: ceil(ceil(K / 32) / 4).
    uint scale_col_tiles;
};

constant constexpr uint GEMM_BM = 64;
constant constexpr uint GEMM_BN = 64;
constant constexpr uint GEMM_BK = 32;
constant constexpr uint GEMM_LDS = GEMM_BK + 4;
constant constexpr uint GEMM_LDC = GEMM_BN + 4;
constant constexpr uint GEMM_THREADS = 128;

template <typename TA, typename TO>
kernel void dk_gemm(device const TA* A [[buffer(0)]],
                    device const TA* B [[buffer(1)]],
                    device const TO* bias [[buffer(2)]],
                    device TO* C [[buffer(3)]],
                    device const uchar* sa [[buffer(4)]],
                    device const uchar* sb [[buffer(5)]],
                    constant GemmParams& p [[buffer(6)]],
                    uint2 tgp [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float smem[2 * GEMM_BM * GEMM_LDS];
    threadgroup float* As = smem;
    threadgroup float* Bs = smem + GEMM_BM * GEMM_LDS;

    const uint m0 = tgp.y * GEMM_BM;
    const uint n0 = tgp.x * GEMM_BN;
    const uint sm = (sg >> 1) * 32;
    const uint sn = (sg & 1) * 32;
    const bool mx = (p.scale_mode == 2);

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        for (uint idx = tid; idx < GEMM_BM * GEMM_BK; idx += GEMM_THREADS) {
            const uint r = idx / GEMM_BK;
            const uint c = idx - r * GEMM_BK;
            const uint gk = k0 + c;
            const uint gm = m0 + r;
            const uint gn = n0 + r;
            float av = 0.0f;
            float bv = 0.0f;
            if (gk < p.K) {
                if (gm < p.M) {
                    av = to_f(A[ulong(gm) * p.K + gk]);
                    if (mx) {
                        av *= mx_scale(sa, gm, gk >> 5, p.scale_col_tiles);
                    }
                }
                if (gn < p.N) {
                    bv = to_f(B[ulong(gn) * p.K + gk]);
                    if (mx) {
                        bv *= mx_scale(sb, gn, gk >> 5, p.scale_col_tiles);
                    }
                }
            }
            As[r * GEMM_LDS + c] = av;
            Bs[r * GEMM_LDS + c] = bv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GEMM_BK; kk += 8) {
            simdgroup_float8x8 a[4];
            simdgroup_float8x8 b[4];
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(a[i], As + (sm + i * 8) * GEMM_LDS + kk, GEMM_LDS);
            }
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(b[j], Bs + (sn + j * 8) * GEMM_LDS + kk, GEMM_LDS, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* Cs = smem;
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            simdgroup_store(acc[i][j], Cs + (sm + i * 8) * GEMM_LDC + sn + j * 8, GEMM_LDC);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float scale = p.alpha;
    if (p.scale_mode == 1) {
        scale *= ((device const float*)sa)[0] * ((device const float*)sb)[0];
    }
    for (uint idx = tid; idx < GEMM_BM * GEMM_BN; idx += GEMM_THREADS) {
        const uint r = idx / GEMM_BN;
        const uint c = idx - r * GEMM_BN;
        const uint gm = m0 + r;
        const uint gn = n0 + c;
        if (gm < p.M && gn < p.N) {
            const ulong o = ulong(gm) * p.N + gn;
            float v = scale * Cs[r * GEMM_LDC + c];
            if (p.beta != 0.0f) {
                v += p.beta * to_f(C[o]);
            }
            if (p.has_bias != 0) {
                v += to_f(bias[gn]);
            }
            C[o] = from_f<TO>(v);
        }
    }
}

#define DK_GEMM_INSTANCE(NAME, TA, TO)                                                       \
    template [[host_name(#NAME)]] kernel void dk_gemm<TA, TO>(                              \
        device const TA* A [[buffer(0)]],                                                   \
        device const TA* B [[buffer(1)]],                                                   \
        device const TO* bias [[buffer(2)]],                                                \
        device TO* C [[buffer(3)]],                                                         \
        device const uchar* sa [[buffer(4)]],                                               \
        device const uchar* sb [[buffer(5)]],                                               \
        constant GemmParams& p [[buffer(6)]],                                               \
        uint2 tgp [[threadgroup_position_in_grid]],                                         \
        uint tid [[thread_index_in_threadgroup]],                                           \
        uint sg [[simdgroup_index_in_threadgroup]]);

DK_GEMM_INSTANCE(dk_gemm_f32, float, float)
DK_GEMM_INSTANCE(dk_gemm_f16, half, half)
DK_GEMM_INSTANCE(dk_gemm_bf16, ushort, ushort)
DK_GEMM_INSTANCE(dk_gemm_bf16_f32, ushort, float)
DK_GEMM_INSTANCE(dk_gemm_fp8_bf16, uchar, ushort)

// Exact INT8 GEMM with INT32 accumulation: C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T.
// 64 x 64 tile, 256 threads, 4 x 4 outputs per thread.
kernel void dk_gemm_s8_s32(device const char* A [[buffer(0)]],
                           device const char* B [[buffer(1)]],
                           device int* C [[buffer(2)]],
                           constant GemmParams& p [[buffer(3)]],
                           uint2 tgp [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
    threadgroup char As[64 * 36];
    threadgroup char Bs[64 * 36];
    const uint m0 = tgp.y * 64;
    const uint n0 = tgp.x * 64;
    const uint ty = tid / 16;
    const uint tx = tid - ty * 16;
    int acc[4][4] = {{0}};
    for (uint k0 = 0; k0 < p.K; k0 += 32) {
        for (uint idx = tid; idx < 64 * 32; idx += 256) {
            const uint r = idx / 32;
            const uint c = idx - r * 32;
            const uint gk = k0 + c;
            As[r * 36 + c] = (gk < p.K && m0 + r < p.M) ? A[ulong(m0 + r) * p.K + gk] : char(0);
            Bs[r * 36 + c] = (gk < p.K && n0 + r < p.N) ? B[ulong(n0 + r) * p.K + gk] : char(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0; k < 32; ++k) {
            int a[4];
            int b[4];
            for (uint i = 0; i < 4; ++i) {
                a[i] = int(As[(ty * 4 + i) * 36 + k]);
                b[i] = int(Bs[(tx * 4 + i) * 36 + k]);
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    acc[i][j] += a[i] * b[j];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i) {
        const uint gm = m0 + ty * 4 + i;
        for (uint j = 0; j < 4; ++j) {
            const uint gn = n0 + tx * 4 + j;
            if (gm < p.M && gn < p.N) {
                C[ulong(gm) * p.N + gn] = acc[i][j];
            }
        }
    }
}
