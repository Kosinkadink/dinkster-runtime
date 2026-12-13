// SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Fused INT8 GEMM with a dequant epilogue on RDNA4 (gfx12) matrix cores, the AMD implementation
// of `launch_cutlass_int8_dequant` and its residual variant:
//
//   t[m, n] = out(acc[m, n] * x_scale[m] * w_scale[n] + bias[n])
//   D[m, n] = t                                   (launch_cutlass_int8_dequant)
//   D[m, n] = out(t * rscale[n] + resid[m, n])    (launch_cutlass_int8_dequant_residual)
//   D[m, n] = out(acc[m, n] * x_scale[m] * w_scale[n] + bias[n] + resid[m, n])
//                                                 (the same with rscale null: one rounding)
//
// with acc = sum_k A[m, k] * B[n, k] in exact int32, A the row-major activation codes, B the
// weight in its natural [N, K] layout, bias / rscale / resid in the output dtype, and out()
// rounding to the output dtype. The rounding points match the CUTLASS epilogue of the CUDA build.
//
// The tile kernel, operand layouts and tile selection are adapted from Comfy-Org/comfy-kitchen
// `comfy_kitchen/backends/hip` (`mma.h`, `gemm_wmma.h`, `ops/gemm_int8.hip`), Apache-2.0.
//
// gfx12 v_wmma_i32_16x16x16_iu8 (wave32) splits each 16-byte K-step across the two half-waves:
// a lane holds 8 bytes at byte offset 8 * (lane / 16) of row lane % 16, and accumulator element
// e is row e + 8 * (lane / 16), column lane % 16.
//
// Other targets compile empty kernels and the launchers decline there, so the caller keeps its
// hipBLASLt int32 GEMM and separate dequant. gfx11 WMMA lays its operands out differently (both
// half-waves hold the whole K-step and accumulator rows interleave) and stays on that fallback
// until it can be verified on RDNA3 hardware.

#include "dk_cuda_compat.h"

#include <atomic>
#include <cstring>

#if defined(__GFX12__)
#define DK_HAS_WMMA 1
#endif

namespace {

typedef int v2i __attribute__((ext_vector_type(2)));
typedef int v8i __attribute__((ext_vector_type(8)));

constexpr int kWave = 32;
// LDS row padding in bytes: spreads the 16 rows of a fragment read across distinct banks.
constexpr int kLdsPad = 8;

constexpr int kF32 = 0;
constexpr int kF16 = 1;
constexpr int kBF16 = 2;

__device__ __forceinline__ int frag_row(int lane) { return lane % 16; }
__device__ __forceinline__ int acc_col(int lane) { return lane % 16; }
__device__ __forceinline__ int acc_row(int lane, int e) { return e + 8 * (lane / 16); }

struct MmaInt8 {
    using Acc = v8i;
    using Frag = v2i;
    [[maybe_unused]] static constexpr int kStepBytes = 16;

    static __device__ __forceinline__ Acc zero() { return Acc{0, 0, 0, 0, 0, 0, 0, 0}; }

    static __device__ __forceinline__ Frag load(const uint8_t* lds, int row, int kbyte, int stride,
                                                int lane) {
#if defined(DK_HAS_WMMA)
        return *reinterpret_cast<const v2i*>(lds + row * stride + kbyte + 8 * (lane / 16));
#else
        (void)lds, (void)row, (void)kbyte, (void)stride, (void)lane;
        return Frag{};
#endif
    }

    static __device__ __forceinline__ Acc mma(Frag a, Frag b, Acc c) {
#if defined(DK_HAS_WMMA)
        return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#else
        (void)a, (void)b;
        return c;
#endif
    }
};

// OutT is float, _Float16 or __bf16; each converts from float with round-to-nearest-even.
template <typename OutT>
struct DequantEpi {
    const float* x_scale;  // [M]
    const float* w_scale;  // [N]
    const OutT* bias;      // [N] or null
    const OutT* rscale;    // [N], residual variant only; null adds resid before rounding
    const OutT* resid;     // [M, N] row stride ldc, residual variant only, else null
    int ldc;

    __device__ __forceinline__ OutT operator()(int row, int col, int acc) const {
#pragma clang fp contract(off)
        float v = static_cast<float>(acc) * x_scale[row];
        v = v * w_scale[col];
        if (bias) v = v + static_cast<float>(bias[col]);
        if (resid && !rscale) {
            return static_cast<OutT>(v + static_cast<float>(resid[static_cast<int64_t>(row) * ldc + col]));
        }
        OutT t = static_cast<OutT>(v);
        if (resid) {
            const float r = static_cast<float>(t) * static_cast<float>(rscale[col]);
            t = static_cast<OutT>(r + static_cast<float>(resid[static_cast<int64_t>(row) * ldc + col]));
        }
        return t;
    }
};

// Stages one ROWS x BKB byte tile: load() issues the global reads into registers, store() writes
// them to LDS, so the caller can place the current tile's math between the two. Rows past
// rows_total and bytes past kbytes are zero-filled; kbytes is a multiple of 16.
template <int ROWS, int BKB, int THREADS>
struct TileStager {
    static constexpr int kChunksPerRow = BKB / 16;
    static constexpr int kChunks = ROWS * kChunksPerRow;
    static constexpr int kPerThread = kChunks / THREADS;
    static constexpr int kStride = BKB + kLdsPad;
    static_assert(BKB % 16 == 0, "BKB must be a whole number of 16-byte chunks");
    static_assert(kChunks % THREADS == 0, "THREADS must divide the tile's 16-byte chunks");

    uint4 regs[kPerThread];

    __device__ __forceinline__ void load(const uint8_t* __restrict__ src, int row0, int rows_total,
                                         int kbyte0, int kbytes) {
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid * kPerThread + i;
            const int grow = row0 + c / kChunksPerRow;
            const int gk = kbyte0 + (c % kChunksPerRow) * 16;
            regs[i] = (grow < rows_total && gk < kbytes)
                          ? *reinterpret_cast<const uint4*>(src + static_cast<int64_t>(grow) * kbytes + gk)
                          : make_uint4(0, 0, 0, 0);
        }
    }

    __device__ __forceinline__ void store(uint8_t* __restrict__ lds) const {
        const int tid = threadIdx.x;
#pragma unroll
        for (int i = 0; i < kPerThread; ++i) {
            const int c = tid * kPerThread + i;
            uint8_t* dst = lds + (c / kChunksPerRow) * kStride + (c % kChunksPerRow) * 16;
            // 8-byte stores: kLdsPad breaks 16-byte LDS alignment.
            *reinterpret_cast<uint2*>(dst) = make_uint2(regs[i].x, regs[i].y);
            *reinterpret_cast<uint2*>(dst + 8) = make_uint2(regs[i].z, regs[i].w);
        }
    }
};

// C[M, N] = epi(A[M, K] @ B[N, K]^T), one BM x BN tile per block, warps on a WARPS_M x WARPS_N
// grid each owning TM x TN 16x16 accumulators. The next K tile's global reads are issued before
// the current tile's math, and each K-step's LDS fragment reads before the previous step's MMAs.
template <typename OutT, int BM, int BN, int BKB, int WARPS_M, int WARPS_N, int TM, int TN>
__global__ __launch_bounds__(WARPS_M* WARPS_N* kWave) void int8_wmma_gemm_kernel(
    const uint8_t* __restrict__ A, const uint8_t* __restrict__ B, OutT* __restrict__ C, int M,
    int N, int K, DequantEpi<OutT> epi) {
#if defined(DK_HAS_WMMA)
    constexpr int kThreads = WARPS_M * WARPS_N * kWave;
    constexpr int kStride = BKB + kLdsPad;
    constexpr int kSteps = BKB / MmaInt8::kStepBytes;
    static_assert(BM == WARPS_M * TM * 16, "the M warp grid must tile BM exactly");
    static_assert(BN == WARPS_N * TN * 16, "the N warp grid must tile BN exactly");

    __shared__ __align__(16) uint8_t As[BM * kStride];
    __shared__ __align__(16) uint8_t Bs[BN * kStride];

    const int lane = threadIdx.x % kWave;
    const int warp = threadIdx.x / kWave;
    const int wm = warp / WARPS_N;
    const int wn = warp % WARPS_N;

    // Grouped block order: consecutive blocks walk M within groups of four block-rows, so the
    // blocks resident together share B columns in L2.
    constexpr int kGroupM = 4;
    const int blocks_n = gridDim.x;
    const int blocks_m = gridDim.y;
    const int bid = blockIdx.y * blocks_n + blockIdx.x;
    const int per_group = kGroupM * blocks_n;
    const int group = bid / per_group;
    const int idx_in_group = bid - group * per_group;
    const int group_rows = min(kGroupM, blocks_m - group * kGroupM);
    const int m0 = (group * kGroupM + idx_in_group % group_rows) * BM;
    const int n0 = (idx_in_group / group_rows) * BN;

    MmaInt8::Acc acc[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j) acc[i][j] = MmaInt8::zero();

    const int row = frag_row(lane);
    TileStager<BM, BKB, kThreads> sa;
    TileStager<BN, BKB, kThreads> sb;
    sa.load(A, m0, M, 0, K);
    sb.load(B, n0, N, 0, K);
    sa.store(As);
    sb.store(Bs);
    __syncthreads();

    for (int kb0 = 0; kb0 < K; kb0 += BKB) {
        const int knext = kb0 + BKB;
        const bool has_next = knext < K;
        if (has_next) {
            sa.load(A, m0, M, knext, K);
            sb.load(B, n0, N, knext, K);
        }

        MmaInt8::Frag af[2][TM];
        MmaInt8::Frag bf[2][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i) af[0][i] = MmaInt8::load(As, wm * (TM * 16) + i * 16 + row, 0, kStride, lane);
#pragma unroll
        for (int j = 0; j < TN; ++j) bf[0][j] = MmaInt8::load(Bs, wn * (TN * 16) + j * 16 + row, 0, kStride, lane);

#pragma unroll
        for (int kk = 0; kk < kSteps; ++kk) {
            const int cur = kk & 1;
            const int nxt = cur ^ 1;
            if (kk + 1 < kSteps) {
                const int kbyte = (kk + 1) * MmaInt8::kStepBytes;
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    af[nxt][i] = MmaInt8::load(As, wm * (TM * 16) + i * 16 + row, kbyte, kStride, lane);
#pragma unroll
                for (int j = 0; j < TN; ++j)
                    bf[nxt][j] = MmaInt8::load(Bs, wn * (TN * 16) + j * 16 + row, kbyte, kStride, lane);
            }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[i][j] = MmaInt8::mma(af[cur][i], bf[cur][j], acc[i][j]);
        }

        if (has_next) {
            __syncthreads();  // every warp has finished reading the current tile
            sa.store(As);
            sb.store(Bs);
            __syncthreads();
        }
    }

    const int col_lane = acc_col(lane);
#pragma unroll
    for (int i = 0; i < TM; ++i) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int r = m0 + wm * (TM * 16) + i * 16 + acc_row(lane, e);
            if (r >= M) continue;
            OutT* crow = C + static_cast<int64_t>(r) * epi.ldc;
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                const int col = n0 + wn * (TN * 16) + j * 16 + col_lane;
                if (col >= N) continue;
                crow[col] = epi(r, col, acc[i][j][e]);
            }
        }
    }
#else
    (void)A, (void)B, (void)C, (void)M, (void)N, (void)K, (void)epi;
#endif
}

// Small-M path (M <= 4). The activation rows of one K chunk are staged in LDS once per block; each
// output column is reduced by 8 lanes reading consecutive 16-byte slices of its weight row, so
// every weight byte is loaded once and serves all M rows.
template <typename OutT>
__global__ __launch_bounds__(256) void int8_gemv_kernel(const uint8_t* __restrict__ A,
                                                        const uint8_t* __restrict__ B,
                                                        OutT* __restrict__ C, int M, int N, int K,
                                                        DequantEpi<OutT> epi) {
#if defined(DK_HAS_WMMA)
    constexpr int kRows = 4;
    constexpr int kChunk = 8192;
    __shared__ __align__(16) uint8_t As[kRows * kChunk];
    const int lane = threadIdx.x % kWave;
    const int col = blockIdx.x * 32 + (threadIdx.x / kWave) * 4 + lane / 8;
    const int k16 = (lane % 8) * 16;
    int acc[kRows] = {};
    for (int k0 = 0; k0 < K; k0 += kChunk) {
        const int kc = min(kChunk, K - k0);
        __syncthreads();
        for (int i = threadIdx.x * 16; i < M * kc; i += 256 * 16) {
            const int m = i / kc, k = i % kc;
            *reinterpret_cast<uint4*>(As + m * kChunk + k) =
                *reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m) * K + k0 + k);
        }
        __syncthreads();
        if (col < N) {
            for (int k = k16; k < kc; k += 128) {
                const uint4 bv = *reinterpret_cast<const uint4*>(B + static_cast<int64_t>(col) * K + k0 + k);
#pragma unroll
                for (int m = 0; m < kRows; ++m) {
                    if (m < M) {
                        const uint4 av = *reinterpret_cast<const uint4*>(As + m * kChunk + k);
                        int s = acc[m];
                        s = __builtin_amdgcn_sudot4(true, static_cast<int>(av.x), true, static_cast<int>(bv.x), s, false);
                        s = __builtin_amdgcn_sudot4(true, static_cast<int>(av.y), true, static_cast<int>(bv.y), s, false);
                        s = __builtin_amdgcn_sudot4(true, static_cast<int>(av.z), true, static_cast<int>(bv.z), s, false);
                        acc[m] = __builtin_amdgcn_sudot4(true, static_cast<int>(av.w), true, static_cast<int>(bv.w), s, false);
                    }
                }
            }
        }
    }
    if (col >= N) return;
#pragma unroll
    for (int m = 0; m < kRows; ++m) {
        if (m < M) {
            int s = acc[m];
            s += __shfl_xor(s, 1, kWave);
            s += __shfl_xor(s, 2, kWave);
            s += __shfl_xor(s, 4, kWave);
            if (lane % 8 == 0) C[static_cast<int64_t>(m) * epi.ldc + col] = epi(m, col, s);
        }
    }
#else
    (void)A, (void)B, (void)C, (void)M, (void)N, (void)K, (void)epi;
#endif
}

// Whether the current device is gfx12 (RDNA4), cached per device ordinal to keep the property
// query off the launch path.
bool device_is_gfx12() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return false;
    int v = cache[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        hipDeviceProp_t prop{};
        v = hipGetDeviceProperties(&prop, dev) == hipSuccess && std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2 : 1;
        cache[dev].store(v, std::memory_order_relaxed);
    }
    return v == 2;
}

// Workgroup processors: hipDeviceAttributeMultiprocessorCount reports WGPs on RDNA (32 on a
// 64-CU gfx1201), and a workgroup runs on one WGP.
int device_wgp_count() {
    constexpr int kMaxDevices = 16;
    static std::atomic<int> cache[kMaxDevices] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= kMaxDevices) return 16;
    int n = cache[dev].load(std::memory_order_relaxed);
    if (n == 0) {
        if (hipDeviceGetAttribute(&n, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess || n <= 0) n = 16;
        cache[dev].store(n, std::memory_order_relaxed);
    }
    return n;
}

template <typename OutT, int BM, int BN, int BKB, int WARPS_M, int WARPS_N, int TM, int TN>
void launch_tile(const uint8_t* A, const uint8_t* B, OutT* C, int M, int N, int K, DequantEpi<OutT> epi,
                 hipStream_t stream) {
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);
    int8_wmma_gemm_kernel<OutT, BM, BN, BKB, WARPS_M, WARPS_N, TM, TN>
        <<<grid, WARPS_M * WARPS_N * kWave, 0, stream>>>(A, B, C, M, N, K, epi);
}

int tiles(int M, int N, int BM, int BN) { return ((M + BM - 1) / BM) * ((N + BN - 1) / BN); }

// Tile choice: the largest tile no taller than M that still gives every WGP at least two
// blocks, since a small GEMM is bound by streaming the weight and needs the whole device reading
// it. 128x128 tiles have the best arithmetic intensity; with K >= 4096 and few blocks per WGP,
// 16 waves per block hide latency that there are no other blocks to interleave with. At M <= 4
// the LDS GEMV reads each weight byte once for all rows. Measured on RDNA4 (RX 9070 XT,
// 32 WGPs); the choice governs speed only, never the result.
template <typename OutT>
void launch_tiles(const uint8_t* A, const uint8_t* B, OutT* C, int M, int N, int K,
                  DequantEpi<OutT> epi, hipStream_t stream) {
    if (M <= 4) {
        int8_gemv_kernel<OutT><<<dim3((N + 31) / 32), 256, 0, stream>>>(A, B, C, M, N, K, epi);
        return;
    }
    const int wgps = device_wgp_count();
    auto fits = [&](int bm, int bn) { return bm <= M && tiles(M, N, bm, bn) >= 2 * wgps; };
    if (fits(128, 128)) {
        if (K >= 4096 && tiles(M, N, 128, 128) <= 4 * wgps) {
            launch_tile<OutT, 128, 128, 128, 4, 4, 2, 2>(A, B, C, M, N, K, epi, stream);
        } else {
            launch_tile<OutT, 128, 128, 128, 4, 2, 2, 4>(A, B, C, M, N, K, epi, stream);
        }
    } else if (fits(64, 128)) {
        launch_tile<OutT, 64, 128, 128, 4, 4, 1, 2>(A, B, C, M, N, K, epi, stream);
    } else if (fits(64, 64)) {
        launch_tile<OutT, 64, 64, 128, 2, 4, 2, 1>(A, B, C, M, N, K, epi, stream);
    } else if (fits(32, 64)) {
        launch_tile<OutT, 32, 64, 128, 2, 4, 1, 1>(A, B, C, M, N, K, epi, stream);
    } else {
        launch_tile<OutT, 32, 32, 128, 2, 2, 1, 1>(A, B, C, M, N, K, epi, stream);
    }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15) == 0; }

// Declines (returns false) where the caller must fall back: not a gfx12 GPU, K not a
// multiple of 16 or operands not 16-byte aligned (the tiles read 16 bytes at a time), a
// dimension past int range, or an unknown output dtype.
bool launch(const void* a, const void* b, const void* xs, const void* ws, const void* bias,
            const void* rscale, const void* resid, void* d, int64_t M, int64_t N, int64_t K,
            int out_dtype_code, hipStream_t stream) {
    if (!device_is_gfx12()) return false;
    if (K % 16 != 0 || !aligned16(a) || !aligned16(b)) return false;
    if (M > INT32_MAX || N > INT32_MAX || K > INT32_MAX) return false;
    const auto* A = static_cast<const uint8_t*>(a);
    const auto* B = static_cast<const uint8_t*>(b);
    const int m = static_cast<int>(M), n = static_cast<int>(N), k = static_cast<int>(K);
    const auto* x = static_cast<const float*>(xs);
    const auto* w = static_cast<const float*>(ws);
    switch (out_dtype_code) {
        case kF32:
            launch_tiles<float>(A, B, static_cast<float*>(d), m, n, k,
                                {x, w, static_cast<const float*>(bias), static_cast<const float*>(rscale),
                                 static_cast<const float*>(resid), n},
                                stream);
            break;
        case kF16:
            launch_tiles<_Float16>(A, B, static_cast<_Float16*>(d), m, n, k,
                                   {x, w, static_cast<const _Float16*>(bias), static_cast<const _Float16*>(rscale),
                                    static_cast<const _Float16*>(resid), n},
                                   stream);
            break;
        case kBF16:
            launch_tiles<__bf16>(A, B, static_cast<__bf16*>(d), m, n, k,
                                 {x, w, static_cast<const __bf16*>(bias), static_cast<const __bf16*>(rscale),
                                  static_cast<const __bf16*>(resid), n},
                                 stream);
            break;
        default:
            return false;
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace

extern "C" bool launch_cutlass_int8_dequant(const void* a, const void* b, const void* xs, const void* ws,
                                            const void* bias, void* d, int64_t M, int64_t N, int64_t K,
                                            int out_dtype_code, hipStream_t stream) {
    if (M == 0 || N == 0 || K == 0) return true;
    return launch(a, b, xs, ws, bias, nullptr, nullptr, d, M, N, K, out_dtype_code, stream);
}

extern "C" bool launch_cutlass_int8_dequant_residual(const void* a, const void* b, const void* xs,
                                                     const void* ws, const void* bias, const void* rscale,
                                                     const void* resid, void* d, int64_t M, int64_t N,
                                                     int64_t K, int out_dtype_code, hipStream_t stream) {
    if (M == 0 || N == 0) return true;
    // K == 0 is declined so the caller's eager residual and bias path stays the one that runs.
    if (K == 0 || resid == nullptr) return false;
    return launch(a, b, xs, ws, bias, rscale, resid, d, M, N, K, out_dtype_code, stream);
}
