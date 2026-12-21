// Exact attention forward for AMD GPUs: `dk_fa2_fwd`, which CUDA builds take from CUTLASS
// FlashAttention-2, and the per-thread attention workspace registry.
//
// out = softmax(q k^T / sqrt(head_dim)) v with an online (FlashAttention-2) softmax in FP32:
// - strided Q / K / V / O in elements with a contiguous head dimension,
// - grouped-query attention (`hq % hkv == 0`, query head h reads key / value head h / (hq / hkv)),
// - causal masking aligned to the bottom-right corner as in FlashAttention-2: query i sees keys
//   j <= i + skv - sq, and a query row that sees no key is written as zeros,
// - head_dim a multiple of 8 up to 256, BF16 or FP16 in and out.
//
// On gfx12 (RDNA4) with 16-byte aligned operands and head_dim a multiple of 8, the forward runs on
// the matrix cores (dk_attn_wmma_kernel). Everywhere else four threads share a query row and
// split its head dimension, so that kernel uses no warp-size assumption beyond groups of four
// lanes and runs unchanged on wave32 and wave64.

#include "dk_cuda_compat.h"

#include <atomic>

namespace {

constexpr int kRows = 64;     // query rows per block
constexpr int kKeys = 32;     // keys per shared-memory tile
constexpr int kSplit = 4;     // threads per query row
constexpr int kThreads = kRows * kSplit;

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<__hip_bfloat16>(__hip_bfloat16 v) {
    return __bfloat162float(v);
}
template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}
template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ __hip_bfloat16 from_f32<__hip_bfloat16>(float v) {
    return __float2bfloat16(v);
}
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <typename T, int DMAX>
__global__ void __launch_bounds__(kThreads) dk_attn_fwd_kernel(
    const T* __restrict__ q, int64_t q_sb, int64_t q_ss, int64_t q_sh,
    const T* __restrict__ k, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    const T* __restrict__ v, int64_t v_sb, int64_t v_ss, int64_t v_sh,
    T* __restrict__ out, int64_t o_sb, int64_t o_ss, int64_t o_sh,
    int sq, int skv, int hq, int hkv, int head_dim, float scale_log2, int is_causal, int vec8) {
    constexpr int SMAX = DMAX / kSplit;
    __shared__ __attribute__((aligned(16))) T k_tile[kKeys][DMAX];
    __shared__ __attribute__((aligned(16))) T v_tile[kKeys][DMAX];

    const int bi = blockIdx.z;
    const int h = blockIdx.y;
    const int hk = h / (hq / hkv);
    const int q0 = blockIdx.x * kRows;
    const int tid = threadIdx.x;
    const int row = tid / kSplit;
    const int part = tid % kSplit;
    const int qi = q0 + row;
    const int slice = (head_dim + kSplit - 1) / kSplit;
    const int d0 = part * slice;
    const bool row_live = qi < sq;
    const int shift = skv - sq;

    float qf[SMAX];
    float o[SMAX];
#pragma unroll
    for (int i = 0; i < SMAX; ++i) {
        qf[i] = 0.0f;
        o[i] = 0.0f;
        if (row_live && i < slice && (d0 + i) < head_dim) {
            qf[i] = to_f32(q[bi * q_sb + (int64_t)qi * q_ss + h * q_sh + d0 + i]) * scale_log2;
        }
    }
    float m = -INFINITY;
    float l = 0.0f;

    int kv_end = skv;
    if (is_causal) kv_end = min(skv, q0 + kRows + shift);
    const T* kb = k + bi * k_sb + hk * k_sh;
    const T* vb = v + bi * v_sb + hk * v_sh;
    for (int t0 = 0; t0 < kv_end; t0 += kKeys) {
        // Cooperative tile load; rows past the end are zero-filled.
        if (vec8) {
            const int vecs = head_dim / 8;
            for (int idx = tid; idx < kKeys * vecs; idx += kThreads) {
                const int j = idx / vecs;
                const int c = (idx % vecs) * 8;
                uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
                uint4 vv4 = make_uint4(0u, 0u, 0u, 0u);
                if (t0 + j < skv) {
                    kv4 = *reinterpret_cast<const uint4*>(kb + (int64_t)(t0 + j) * k_ss + c);
                    vv4 = *reinterpret_cast<const uint4*>(vb + (int64_t)(t0 + j) * v_ss + c);
                }
                *reinterpret_cast<uint4*>(&k_tile[j][c]) = kv4;
                *reinterpret_cast<uint4*>(&v_tile[j][c]) = vv4;
            }
        } else {
            const T z = from_f32<T>(0.0f);
            for (int idx = tid; idx < kKeys * head_dim; idx += kThreads) {
                const int j = idx / head_dim;
                const int c = idx - j * head_dim;
                if (t0 + j < skv) {
                    k_tile[j][c] = kb[(int64_t)(t0 + j) * k_ss + c];
                    v_tile[j][c] = vb[(int64_t)(t0 + j) * v_ss + c];
                } else {
                    k_tile[j][c] = z;
                    v_tile[j][c] = z;
                }
            }
        }
        __syncthreads();

        float s[kKeys];
        float tile_max = -INFINITY;
#pragma unroll
        for (int j = 0; j < kKeys; ++j) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < SMAX; ++i) {
                if (i < slice && (d0 + i) < head_dim) acc = fmaf(qf[i], to_f32(k_tile[j][d0 + i]), acc);
            }
            acc += __shfl_xor(acc, 1, kSplit);
            acc += __shfl_xor(acc, 2, kSplit);
            const int kj = t0 + j;
            const bool ok = kj < skv && (!is_causal || kj <= qi + shift);
            s[j] = ok ? acc : -INFINITY;
            tile_max = fmaxf(tile_max, s[j]);
        }
        const float m_new = fmaxf(m, tile_max);
        if (m_new != -INFINITY) {
            const float alpha = exp2f(m - m_new);
            l *= alpha;
#pragma unroll
            for (int i = 0; i < SMAX; ++i) o[i] *= alpha;
#pragma unroll
            for (int j = 0; j < kKeys; ++j) {
                const float p = exp2f(s[j] - m_new);
                l += p;
#pragma unroll
                for (int i = 0; i < SMAX; ++i) {
                    if (i < slice && (d0 + i) < head_dim) o[i] = fmaf(p, to_f32(v_tile[j][d0 + i]), o[i]);
                }
            }
            m = m_new;
        }
        __syncthreads();
    }

    if (!row_live) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    T* ob = out + bi * o_sb + (int64_t)qi * o_ss + h * o_sh + d0;
#pragma unroll
    for (int i = 0; i < SMAX; ++i) {
        if (i < slice && (d0 + i) < head_dim) ob[i] = from_f32<T>(o[i] * inv);
    }
}

template <typename T, int DMAX>
void launch_attn(const void* q, int64_t q_sb, int64_t q_ss, int64_t q_sh, const void* k, int64_t k_sb, int64_t k_ss,
                 int64_t k_sh, const void* v, int64_t v_sb, int64_t v_ss, int64_t v_sh, void* out, int64_t o_sb,
                 int64_t o_ss, int64_t o_sh, int b, int sq, int skv, int hq, int hkv, int head_dim, int is_causal,
                 int vec8, hipStream_t stream) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)head_dim);
    dim3 grid((unsigned)((sq + kRows - 1) / kRows), (unsigned)hq, (unsigned)b);
    dk_attn_fwd_kernel<T, DMAX><<<grid, kThreads, 0, stream>>>(
        (const T*)q, q_sb, q_ss, q_sh, (const T*)k, k_sb, k_ss, k_sh, (const T*)v, v_sb, v_ss, v_sh, (T*)out, o_sb,
        o_ss, o_sh, sq, skv, hq, hkv, head_dim, scale_log2, is_causal, vec8);
}

// RDNA4 (gfx12) matrix-core forward, wave32. Scores are computed transposed, S^T = K Q^T, so a
// lane's v_wmma accumulator holds one query (column lane % 16) and eight keys (rows
// e + 8 * (lane / 16)): the online softmax is per-lane scalar math plus one exchange with the
// other half-wave, and the accumulator converted to the input dtype is already the B operand of
// O^T = V^T P^T, so P never goes through LDS. V is staged transposed for the A operand.
// The second product runs in FP16 for both input types, so P keeps 11 mantissa bits instead of
// BF16's 8, which matters (a BF16 P lowers Z-Image's single-step SQNR against an FP32 reference
// by about 1.3 dB). BF16 V converts to FP16 exactly while |V| <= 65504; a key tile holding a
// larger value is staged as V * 2^-e and multiplied by P * 2^e, with the smallest e that fits
// (at most 15, so |V| up to about 2^31 stays finite); only values about 2^29 times smaller than
// the tile's largest then lose bits. Scores, the softmax state and O accumulate in FP32.
#if defined(__GFX12__)
#define DK_FA_WMMA 1
#endif

typedef float v8f __attribute__((ext_vector_type(8)));
typedef __bf16 v8bf __attribute__((ext_vector_type(8)));
typedef _Float16 v8h __attribute__((ext_vector_type(8)));

template <typename E>
struct FaMma;
template <>
struct FaMma<__bf16> {
    using Frag = v8bf;
    static __device__ __forceinline__ v8f mma(Frag a, Frag b, v8f c) {
#if defined(DK_FA_WMMA)
        return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
        (void)a, (void)b;
        return c;
#endif
    }
};
template <>
struct FaMma<_Float16> {
    using Frag = v8h;
    static __device__ __forceinline__ v8f mma(Frag a, Frag b, v8f c) {
#if defined(DK_FA_WMMA)
        return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
        (void)a, (void)b;
        return c;
#endif
    }
};

constexpr int kWmmaWaves = 16;              // 16 queries per wave
constexpr int kWmmaRows = kWmmaWaves * 16;  // queries per block
constexpr int kWmmaKeys = 64;               // keys per LDS tile
constexpr int kWmmaPad = 8;                 // LDS row padding in elements


// E is the element type (__bf16 or _Float16), DP the head dim padded to a multiple of 16 and HO
// the output channels one block writes (DP, or DP / 2 at DP 256 with the grid's y split between
// the halves, each recomputing the same scores, to stay within the register file).
template <typename E, int DP, int HO>
__global__ void __launch_bounds__(kWmmaWaves * 32) dk_attn_wmma_kernel(
    const E* __restrict__ q, int64_t q_sb, int64_t q_ss, int64_t q_sh,
    const E* __restrict__ k, int64_t k_sb, int64_t k_ss, int64_t k_sh,
    const E* __restrict__ v, int64_t v_sb, int64_t v_ss, int64_t v_sh,
    E* __restrict__ out, int64_t o_sb, int64_t o_ss, int64_t o_sh,
    int sq, int skv, int hq, int hkv, int head_dim, float scale_log2, int is_causal) {
#if defined(DK_FA_WMMA)
    using Mma = FaMma<E>;
    using Frag = typename Mma::Frag;
    constexpr int kSplitHo = DP / HO;
    constexpr int DT = DP / 16;   // contraction steps of S^T = K Q^T
    constexpr int KT = kWmmaKeys / 16;
    constexpr int OT = HO / 16;   // output channel tiles
    constexpr int kStrideK = DP + kWmmaPad;
    constexpr int kStrideV = kWmmaKeys + kWmmaPad;
    __shared__ __align__(16) E ks[kWmmaKeys * kStrideK];
    __shared__ __align__(16) _Float16 vt[HO * kStrideV];  // V^T * 2^-e
    __shared__ uint32_t vmax_bits;                       // a wide tile's max |V| as FP32 bits

    const int bi = blockIdx.z;
    const int h = blockIdx.y / kSplitHo;
    const int c0 = (blockIdx.y % kSplitHo) * HO;
    const int hk = h / (hq / hkv);
    const int tid = threadIdx.x;
    const int lane = tid % 32;
    const int half = lane / 16;
    const int q0 = blockIdx.x * kWmmaRows;
    const int qi = q0 + (tid / 32) * 16 + lane % 16;
    const bool live = qi < sq;
    const int shift = skv - sq;
    if (tid == 0) vmax_bits = 0;

    // B operand of S^T: this lane's query row, eight channels at 16 * c + 8 * half.
    Frag qf[DT];
    const E* qrow = q + bi * q_sb + (int64_t)qi * q_ss + h * q_sh;
#pragma unroll
    for (int c = 0; c < DT; ++c) {
        const int d = 16 * c + 8 * half;
        uint4 raw = make_uint4(0u, 0u, 0u, 0u);
        if (live && d < head_dim) raw = *reinterpret_cast<const uint4*>(qrow + d);
        qf[c] = __builtin_bit_cast(Frag, raw);
    }

    v8f o[OT];
#pragma unroll
    for (int t = 0; t < OT; ++t) o[t] = v8f{0, 0, 0, 0, 0, 0, 0, 0};
    float m = -INFINITY;
    float l = 0.0f;

    int kv_end = skv;
    if (is_causal) kv_end = min(skv, q0 + kWmmaRows + shift);
    const E* kb = k + bi * k_sb + hk * k_sh;
    const E* vb = v + bi * v_sb + hk * v_sh;
    constexpr int kThreads = kWmmaWaves * 32;
    constexpr int kLoadsK = (kWmmaKeys * (DP / 8) + kThreads - 1) / kThreads;
    constexpr int kLoadsV = (kWmmaKeys * (HO / 8) + kThreads - 1) / kThreads;
    // This thread's share of a K and a V tile, loaded into registers; keys past the end and
    // channels past head_dim are zero.
    struct Tile {
        uint4 k[kLoadsK];
        uint4 v[kLoadsV];
    };
    auto load_tile = [&](int t0) {
        Tile t;
#pragma unroll
        for (int i = 0; i < kLoadsK; ++i) {
            const int idx = tid + i * kThreads;
            const int j = idx / (DP / 8);
            const int d = (idx % (DP / 8)) * 8;
            const bool ok = idx < kWmmaKeys * (DP / 8) && t0 + j < skv && d < head_dim;
            t.k[i] = ok ? *reinterpret_cast<const uint4*>(kb + (int64_t)(t0 + j) * k_ss + d)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int i = 0; i < kLoadsV; ++i) {
            const int idx = tid + i * kThreads;
            const int j = idx % kWmmaKeys;
            const int d = (idx / kWmmaKeys) * 8;
            const bool ok = idx < kWmmaKeys * (HO / 8) && t0 + j < skv && c0 + d < head_dim;
            t.v[i] = ok ? *reinterpret_cast<const uint4*>(vb + (int64_t)(t0 + j) * v_ss + c0 + d)
                        : make_uint4(0u, 0u, 0u, 0u);
        }
        return t;
    };
    // Stores V^T * scale as FP16 and returns this thread's largest |V|.
    auto store_v = [&](const uint4 (&r)[kLoadsV], float scale) {
        float vmax = 0.0f;
#pragma unroll
        for (int i = 0; i < kLoadsV; ++i) {
            const int idx = tid + i * kThreads;
            const int j = idx % kWmmaKeys;
            const int d = (idx / kWmmaKeys) * 8;
            const Frag vv = __builtin_bit_cast(Frag, r[i]);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float x = static_cast<float>(vv[e]);
                vmax = fmaxf(vmax, fabsf(x));
                if (idx < kWmmaKeys * (HO / 8)) vt[(d + e) * kStrideV + j] = static_cast<_Float16>(x * scale);
            }
        }
        return vmax;
    };
    Tile cur = load_tile(0);
    for (int t0 = 0; t0 < kv_end; t0 += kWmmaKeys) {
        // K rows as they are; V transposed into channel rows.
#pragma unroll
        for (int i = 0; i < kLoadsK; ++i) {
            const int idx = tid + i * kThreads;
            if (idx < kWmmaKeys * (DP / 8))
                *reinterpret_cast<uint4*>(&ks[(idx / (DP / 8)) * kStrideK + (idx % (DP / 8)) * 8]) = cur.k[i];
        }
        float p_scale = 1.0f;
        if constexpr (std::is_same_v<E, __bf16>) {
            const float vmax = store_v(cur.v, 1.0f);
            if (__syncthreads_or(vmax > 65504.0f)) {
                atomicMax(&vmax_bits, __float_as_uint(vmax));
                __syncthreads();
                int e = 0;
                frexpf(__uint_as_float(vmax_bits) / 65504.0f, &e);
                e = min(max(e, 1), 15);
                p_scale = ldexpf(1.0f, e);
                store_v(cur.v, 1.0f / p_scale);
                __syncthreads();
                if (tid == 0) vmax_bits = 0;
            }
        } else {
            store_v(cur.v, 1.0f);
            __syncthreads();
        }
        // The next tile's loads are in flight while this tile is computed.
        if (t0 + kWmmaKeys < kv_end) cur = load_tile(t0 + kWmmaKeys);

        // Masking is needed only on the last tile and on causal tiles some query of the block
        // cannot fully see.
        const bool masked = t0 + kWmmaKeys > skv || (is_causal && t0 + kWmmaKeys - 1 > q0 + shift);
        v8f s[KT];
        float tile_max = -INFINITY;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
            v8f acc = v8f{0, 0, 0, 0, 0, 0, 0, 0};
            const E* krow = &ks[(kt * 16 + lane % 16) * kStrideK + 8 * half];
#pragma unroll
            for (int c = 0; c < DT; ++c)
                acc = Mma::mma(*reinterpret_cast<const Frag*>(krow + 16 * c), qf[c], acc);
            if (masked) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int kj = t0 + kt * 16 + e + 8 * half;
                    if (kj >= skv || (is_causal && kj > qi + shift)) acc[e] = -INFINITY;
                }
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) tile_max = fmaxf(tile_max, acc[e]);
            s[kt] = acc;
        }
        // Scores stay unscaled; the softmax state is in scaled log2 units.
        tile_max = fmaxf(tile_max, __shfl_xor(tile_max, 16, 32)) * scale_log2;
        const float m_new = fmaxf(m, tile_max);
        // A query with no visible key so far keeps a zero state: subtracting 0 instead of -inf
        // turns every exp2 into exp2(-inf) = 0.
        const float m_use = m_new == -INFINITY ? 0.0f : m_new;
        const float alpha = __builtin_amdgcn_exp2f(m - m_use);
        m = m_new;
        float psum = 0.0f;
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                s[kt][e] = __builtin_amdgcn_exp2f(fmaf(s[kt][e], scale_log2, -m_use));
                psum += s[kt][e];
            }
        }
        l = l * alpha + psum;
        if (__any(alpha != 1.0f)) {
#pragma unroll
            for (int t = 0; t < OT; ++t) o[t] *= alpha;
        }
        v8h pf[KT];
#pragma unroll
        for (int kt = 0; kt < KT; ++kt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) pf[kt][e] = static_cast<_Float16>(s[kt][e] * p_scale);
        }
#pragma unroll
        for (int t = 0; t < OT; ++t) {
            const _Float16* vrow = &vt[(t * 16 + lane % 16) * kStrideV + 8 * half];
#pragma unroll
            for (int kt = 0; kt < KT; ++kt)
                o[t] = FaMma<_Float16>::mma(*reinterpret_cast<const v8h*>(vrow + 16 * kt), pf[kt], o[t]);
        }
        __syncthreads();
    }

    l += __shfl_xor(l, 16, 32);
    if (!live) return;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    E* orow = out + bi * o_sb + (int64_t)qi * o_ss + h * o_sh;
#pragma unroll
    for (int t = 0; t < OT; ++t) {
        const int d = c0 + t * 16 + 8 * half;
        if (d >= head_dim) continue;
        Frag r;
#pragma unroll
        for (int e = 0; e < 8; ++e) r[e] = static_cast<E>(o[t][e] * inv);
        *reinterpret_cast<uint4*>(orow + d) = __builtin_bit_cast(uint4, r);
    }
#else
    (void)q, (void)q_sb, (void)q_ss, (void)q_sh, (void)k, (void)k_sb, (void)k_ss, (void)k_sh, (void)v, (void)v_sb,
        (void)v_ss, (void)v_sh, (void)out, (void)o_sb, (void)o_ss, (void)o_sh, (void)sq, (void)skv, (void)hq,
        (void)hkv, (void)head_dim, (void)scale_log2, (void)is_causal;
#endif
}

template <typename E, int DP>
void launch_attn_wmma(const void* q, int64_t q_sb, int64_t q_ss, int64_t q_sh, const void* k, int64_t k_sb,
                      int64_t k_ss, int64_t k_sh, const void* v, int64_t v_sb, int64_t v_ss, int64_t v_sh, void* out,
                      int64_t o_sb, int64_t o_ss, int64_t o_sh, int b, int sq, int skv, int hq, int hkv,
                      int head_dim, int is_causal, hipStream_t stream) {
    constexpr int HO = DP > 128 ? DP / 2 : DP;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float)head_dim);
    dim3 grid((unsigned)((sq + kWmmaRows - 1) / kWmmaRows), (unsigned)(hq * (DP / HO)), (unsigned)b);
    dk_attn_wmma_kernel<E, DP, HO><<<grid, kWmmaWaves * 32, 0, stream>>>(
        (const E*)q, q_sb, q_ss, q_sh, (const E*)k, k_sb, k_ss, k_sh, (const E*)v, v_sb, v_ss, v_sh, (E*)out, o_sb,
        o_ss, o_sh, sq, skv, hq, hkv, head_dim, scale_log2, is_causal);
}

// Whether the current device is gfx12 (RDNA4), cached per device ordinal.
bool device_is_gfx12() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        v = hipGetDeviceProperties(&prop, dev) == hipSuccess && strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2 : 1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

template <typename E>
void launch_attn_wmma_any(const void* q, int64_t q_sb, int64_t q_ss, int64_t q_sh, const void* k, int64_t k_sb,
                          int64_t k_ss, int64_t k_sh, const void* v, int64_t v_sb, int64_t v_ss, int64_t v_sh,
                          void* out, int64_t o_sb, int64_t o_ss, int64_t o_sh, int b, int sq, int skv, int hq,
                          int hkv, int head_dim, int is_causal, hipStream_t s) {
#define DK_ATTN_WMMA(DP)                                                                                     \
    launch_attn_wmma<E, DP>(q, q_sb, q_ss, q_sh, k, k_sb, k_ss, k_sh, v, v_sb, v_ss, v_sh, out, o_sb, o_ss, o_sh, \
                            b, sq, skv, hq, hkv, head_dim, is_causal, s)
    if (head_dim <= 32) DK_ATTN_WMMA(32);
    else if (head_dim <= 48) DK_ATTN_WMMA(48);
    else if (head_dim <= 64) DK_ATTN_WMMA(64);
    else if (head_dim <= 80) DK_ATTN_WMMA(80);
    else if (head_dim <= 96) DK_ATTN_WMMA(96);
    else if (head_dim <= 128) DK_ATTN_WMMA(128);
    else DK_ATTN_WMMA(256);
#undef DK_ATTN_WMMA
}

thread_local void* g_attn_ws_ptr = nullptr;
thread_local size_t g_attn_ws_cap = 0;

}  // namespace

extern "C" {

bool dk_fa2_fwd(const void* q, int64_t q_stride_b, int64_t q_stride_s, int64_t q_stride_h, const void* k,
                int64_t k_stride_b, int64_t k_stride_s, int64_t k_stride_h, const void* v, int64_t v_stride_b,
                int64_t v_stride_s, int64_t v_stride_h, void* out, int64_t o_stride_b, int64_t o_stride_s,
                int64_t o_stride_h, int b, int sq, int skv, int hq, int hkv, int head_dim, int is_bf16,
                int is_causal, void* stream) {
    if (head_dim <= 0 || head_dim > 256 || b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 ||
        hkv <= 0 || (hq % hkv) != 0) {
        return false;
    }
    // Use 16-byte vector tile loads when K / V pointers, strides, and head_dim are 16-byte aligned;
    // otherwise fall back to cooperative elementwise tile loads inside the kernel.
    const uintptr_t align = (uintptr_t)k | (uintptr_t)v;
    const int64_t strides = k_stride_b | k_stride_s | k_stride_h | v_stride_b | v_stride_s | v_stride_h;
    const int vec8 = ((head_dim % 8) == 0 && (align & 15u) == 0 && (strides & 7) == 0) ? 1 : 0;
    hipStream_t s = (hipStream_t)stream;
    // The matrix-core path reads every operand 16 bytes at a time.
    const uintptr_t align_qo = (uintptr_t)q | (uintptr_t)out;
    const int64_t strides_qo = q_stride_b | q_stride_s | q_stride_h | o_stride_b | o_stride_s | o_stride_h;
    if (vec8 && (align_qo & 15u) == 0 && (strides_qo & 7) == 0 && device_is_gfx12()) {
        if (is_bf16) {
            launch_attn_wmma_any<__bf16>(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h,
                                         v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s,
                                         o_stride_h, b, sq, skv, hq, hkv, head_dim, is_causal, s);
        } else {
            launch_attn_wmma_any<_Float16>(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s,
                                           k_stride_h, v, v_stride_b, v_stride_s, v_stride_h, out, o_stride_b,
                                           o_stride_s, o_stride_h, b, sq, skv, hq, hkv, head_dim, is_causal, s);
        }
        return hipGetLastError() == hipSuccess;
    }
#define DK_ATTN(T, DMAX)                                                                                      \
    launch_attn<T, DMAX>(q, q_stride_b, q_stride_s, q_stride_h, k, k_stride_b, k_stride_s, k_stride_h, v,    \
                         v_stride_b, v_stride_s, v_stride_h, out, o_stride_b, o_stride_s, o_stride_h, b, sq, skv, \
                         hq, hkv, head_dim, is_causal, vec8, s)
    if (is_bf16) {
        if (head_dim <= 64) DK_ATTN(__hip_bfloat16, 64);
        else if (head_dim <= 128) DK_ATTN(__hip_bfloat16, 128);
        else DK_ATTN(__hip_bfloat16, 256);
    } else {
        if (head_dim <= 64) DK_ATTN(__half, 64);
        else if (head_dim <= 128) DK_ATTN(__half, 128);
        else DK_ATTN(__half, 256);
    }
#undef DK_ATTN
    return hipGetLastError() == hipSuccess;
}

void dk_set_attention_workspace(void* ptr, size_t cap_bytes) {
    g_attn_ws_ptr = ptr;
    g_attn_ws_cap = cap_bytes;
}

void dk_get_attention_workspace(void** out_ptr, size_t* out_cap_bytes) {
    if (out_ptr) *out_ptr = g_attn_ws_ptr;
    if (out_cap_bytes) *out_cap_bytes = g_attn_ws_cap;
}

}  // extern "C"
