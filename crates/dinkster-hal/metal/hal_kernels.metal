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
    return (e == 255) ? 0.0f : (e == 0 ? as_type<float>(0x00400000u) : as_type<float>(uint(e) << 23));
}

// ---------------------------------------------------------------------------------------------
// Dense GEMM: row-major C[M, N] = alpha * scale * (A[M, K] @ B[N, K]^T) + beta * C (+ bias[N]).
//
// 64 x 64 output tile per 128-thread group, four simdgroups of 32 x 32 (4 x 4 fragments of
// 8 x 8), K step 16. Tiles are staged in threadgroup memory in type TS: the input type itself for
// FP32 and FP16, native `bfloat` for BF16 on Apple9+ (DK_NATIVE_BF16), half for per-tensor FP8,
// and FP32 for MXFP8, whose block-scaled values the loader computes. M1/M2 lack bfloat simdgroup
// MMA, so there BF16 stages as half after a per-row power-of-two scale that the epilogue divides
// back out: exact, and no value exceeds the half range. Fragments accumulate in FP32. Half and bfloat fragments run
// about 9x faster than FP32 ones on an M4 Max.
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
constant constexpr uint GEMM_BK = 16;
constant constexpr uint GEMM_THREADS = 128;

// Staging conversions from the device input type to the threadgroup type.
inline float stage(float v, float) { return v; }
inline half stage(half v, half) { return v; }
inline float stage(ushort v, float) { return to_f(v); }
inline float stage(uchar v, float) { return to_f(v); }
// E4M3 shifted into the FP16 bit layout is exact up to a 2^8 exponent bias difference, subnormals
// included; only the NaN codes 0x7f / 0xff need their own case.
inline half stage(uchar v, half) {
    const half h = as_type<half>(ushort((uint(v & 0x80u) << 8) | (uint(v & 0x7fu) << 7))) * half(256.0h);
    return (v & 0x7fu) == 0x7fu ? half(NAN) : h;
}
// Only named by the unscaled branch of a row-scaled instance, which never runs it.
inline half stage(ushort v, half) { return half(to_f(v)); }
#if DK_NATIVE_BF16
inline bfloat stage(ushort v, bfloat) { return as_type<bfloat>(v); }
#endif

// Copies rows [r0, r0 + 64) x columns [k0, k0 + 16) of the [rows, K] matrix X into the
// threadgroup tile T (leading dimension LD), zero-filling outside the matrix. Each thread copies
// 8 consecutive K elements of one row. When ROWSCALE is active (M1/M2 BF16 -> half staging), each
// 16-thread half-simdgroup computes a tile-local power-of-two scale over its 8 x 16 block in
// registers so values convert to half without overflow or cross-tile outlier underflow, and
// writes the exact inverse power-of-two scale to `inv_blk[0..7]` with zero extra global reads.
template <typename TIn, typename TS, uint LD, bool ROWSCALE>
inline void gemm_load_tile(threadgroup TS* T, device const TIn* X, uint rows, uint r0, uint k0,
                           constant GemmParams& p, device const uchar* scales,
                           threadgroup float* inv_blk, uint tid) {
    const uint r = tid >> 1;
    const uint c0 = (tid & 1u) * 8u;
    const uint gr = r0 + r;
    const uint gk = k0 + c0;
    threadgroup TS* dst = T + r * LD + c0;
    if (ROWSCALE) {
        float vals[8];
        uint mx = 0u;
        if (gr < rows && gk + 8u <= p.K) {
            device const ushort* src = (device const ushort*)X + ulong(gr) * p.K + gk;
            for (uint i = 0; i < 8u; ++i) {
                const ushort bits = src[i];
                mx = max(mx, uint(bits & 0x7fffu));
                vals[i] = to_f(bits);
            }
        } else {
            for (uint i = 0; i < 8u; ++i) {
                if (gr < rows && gk + i < p.K) {
                    const ushort bits = ((device const ushort*)X)[ulong(gr) * p.K + gk + i];
                    mx = max(mx, uint(bits & 0x7fffu));
                    vals[i] = to_f(bits);
                } else {
                    vals[i] = 0.0f;
                }
            }
        }
        mx = max(mx, simd_shuffle_xor(mx, 1));
        mx = max(mx, simd_shuffle_xor(mx, 2));
        mx = max(mx, simd_shuffle_xor(mx, 4));
        mx = max(mx, simd_shuffle_xor(mx, 8));
        const int e = int(mx >> 7);
        int shift = 0;
        if (mx != 0u && e < 255) {
            shift = clamp(13 - (max(e, 1) - 127), -126, 126);
        }
        const float sc = as_type<float>(uint(127 + shift) << 23);
        if ((tid & 15u) == 0u) {
            inv_blk[tid >> 4] = as_type<float>(uint(127 - shift) << 23);
        }
        for (uint i = 0; i < 8u; ++i) {
            dst[i] = TS(vals[i] * sc);
        }
        return;
    }
    if (gr < rows && gk + 8u <= p.K && p.scale_mode != 2u) {
        device const TIn* src = X + ulong(gr) * p.K + gk;
        for (uint i = 0; i < 8u; ++i) {
            dst[i] = stage(src[i], TS(0));
        }
        return;
    }
    for (uint i = 0; i < 8u; ++i) {
        float v = 0.0f;
        if (gr < rows && gk + i < p.K) {
            v = to_f(X[ulong(gr) * p.K + gk + i]);
            if (p.scale_mode == 2u && v != 0.0f) {
                v *= mx_scale(scales, gr, (gk + i) >> 5, p.scale_col_tiles);
            }
        }
        dst[i] = TS(v);
    }
}

template <typename TIn, typename TS, typename TO, bool ROWSCALE>
kernel void dk_gemm(device const TIn* A [[buffer(0)]],
                    device const TIn* B [[buffer(1)]],
                    device const TO* bias [[buffer(2)]],
                    device TO* C [[buffer(3)]],
                    device const uchar* sa [[buffer(4)]],
                    device const uchar* sb [[buffer(5)]],
                    constant GemmParams& p [[buffer(6)]],
                    uint2 tgp [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LD = GEMM_BK + 16u / sizeof(TS);
    threadgroup TS As[GEMM_BM * LD];
    threadgroup TS Bs[GEMM_BN * LD];
    threadgroup float invA[ROWSCALE ? 8 : 1];
    threadgroup float invB[ROWSCALE ? 8 : 1];

    const uint m0 = tgp.y * GEMM_BM;
    const uint n0 = tgp.x * GEMM_BN;
    const uint sm = (sg >> 1) * 32u;
    const uint sn = (sg & 1u) * 32u;
    // This lane's two elements of every 8 x 8 fragment: row fm, columns fn and fn + 1.
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
        }
    }

    for (uint k0 = 0; k0 < p.K; k0 += GEMM_BK) {
        gemm_load_tile<TIn, TS, LD, ROWSCALE>(As, A, p.M, m0, k0, p, sa, invA, tid);
        gemm_load_tile<TIn, TS, LD, ROWSCALE>(Bs, B, p.N, n0, k0, p, sb, invB, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ROWSCALE) {
            simdgroup_float8x8 tacc[4][4];
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    tacc[i][j] = simdgroup_float8x8(0.0f);
                }
            }
            for (uint kk = 0; kk < GEMM_BK; kk += 8) {
                simdgroup_matrix<TS, 8, 8> a[4];
                simdgroup_matrix<TS, 8, 8> b[4];
                for (uint i = 0; i < 4; ++i) {
                    simdgroup_load(a[i], As + (sm + i * 8u) * LD + kk, LD);
                }
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(b[j], Bs + (sn + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 4; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(tacc[i][j], a[i], b[j], tacc[i][j]);
                    }
                }
            }
            for (uint i = 0; i < 4; ++i) {
                const float ia = invA[(sm >> 3) + i];
                for (uint j = 0; j < 4; ++j) {
                    const float inv_ij = ia * invB[(sn >> 3) + j];
                    acc[i][j].thread_elements()[0] =
                        fma(tacc[i][j].thread_elements()[0], inv_ij, acc[i][j].thread_elements()[0]);
                    acc[i][j].thread_elements()[1] =
                        fma(tacc[i][j].thread_elements()[1], inv_ij, acc[i][j].thread_elements()[1]);
                }
            }
        } else {
            for (uint kk = 0; kk < GEMM_BK; kk += 8) {
                simdgroup_matrix<TS, 8, 8> a[4];
                simdgroup_matrix<TS, 8, 8> b[4];
                for (uint i = 0; i < 4; ++i) {
                    simdgroup_load(a[i], As + (sm + i * 8u) * LD + kk, LD);
                }
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_load(b[j], Bs + (sn + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
                }
                for (uint i = 0; i < 4; ++i) {
                    for (uint j = 0; j < 4; ++j) {
                        simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float scale = p.alpha;
    if (p.scale_mode == 1) {
        scale *= ((device const float*)sa)[0] * ((device const float*)sb)[0];
    }
    for (uint i = 0; i < 4; ++i) {
        const uint lm = sm + i * 8u + fm;
        const uint gm = m0 + lm;
        if (gm >= p.M) {
            continue;
        }
        for (uint j = 0; j < 4; ++j) {
            for (uint e = 0; e < 2; ++e) {
                const uint ln = sn + j * 8u + fn + e;
                const uint gn = n0 + ln;
                if (gn >= p.N) {
                    continue;
                }
                const ulong o = ulong(gm) * p.N + gn;
                float v = scale * acc[i][j].thread_elements()[e];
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
}

#define DK_GEMM_INSTANCE(NAME, TIN, TS, TO, ROWSCALE)                                        \
    template [[host_name(#NAME)]] kernel void dk_gemm<TIN, TS, TO, ROWSCALE>(               \
        device const TIN* A [[buffer(0)]],                                                  \
        device const TIN* B [[buffer(1)]],                                                  \
        device const TO* bias [[buffer(2)]],                                                \
        device TO* C [[buffer(3)]],                                                         \
        device const uchar* sa [[buffer(4)]],                                               \
        device const uchar* sb [[buffer(5)]],                                               \
        constant GemmParams& p [[buffer(6)]],                                               \
        uint2 tgp [[threadgroup_position_in_grid]],                                         \
        uint tid [[thread_index_in_threadgroup]],                                           \
        uint sg [[simdgroup_index_in_threadgroup]],                                         \
        uint lane [[thread_index_in_simdgroup]]);

DK_GEMM_INSTANCE(dk_gemm_f32, float, float, float, false)
DK_GEMM_INSTANCE(dk_gemm_f16, half, half, half, false)
#if DK_NATIVE_BF16
DK_GEMM_INSTANCE(dk_gemm_bf16, ushort, bfloat, ushort, false)
DK_GEMM_INSTANCE(dk_gemm_bf16_f32, ushort, bfloat, float, false)
#else
DK_GEMM_INSTANCE(dk_gemm_bf16, ushort, half, ushort, true)
DK_GEMM_INSTANCE(dk_gemm_bf16_f32, ushort, half, float, true)
#endif
// Per-tensor FP8 stages exactly as half (|E4M3| <= 448); MXFP8 applies its E8M0 block scales
// while staging, which can leave the half range, so it stages as FP32.
DK_GEMM_INSTANCE(dk_gemm_fp8_bf16, uchar, half, ushort, false)
DK_GEMM_INSTANCE(dk_gemm_mxfp8_bf16, uchar, float, ushort, false)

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
