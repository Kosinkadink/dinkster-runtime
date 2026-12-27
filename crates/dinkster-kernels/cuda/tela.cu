#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
struct TelaW4A8 {
    const B *x, *smooth;
    const uint8_t *weights;
    const half *scales;
    const B *mid, *up;
    const float *bias;
    const B *residual;
    const float *gate;
    const int *segments;
    B *out;
    int8_t *codes;
    half *act_scales;
    int m, n, k, rank, group, epilogue;
};

// One warp per Walsh group. Adjacent lanes own adjacent columns at every stage.
template<int G>
__global__ void quantize(TelaW4A8 p) {
    int g = blockIdx.x * 4 + threadIdx.x / 32;
    if (g >= p.m * (p.k / G)) return;
    int lane = threadIdx.x % 32, start = g * G + lane;
    constexpr int count = G / 32;
    float v[count];
    #pragma unroll
    for (int i = 0; i < count; ++i) {
        int pos = start + i * 32;
        v[i] = float(p.x[pos]) * __frcp_rn(float(p.smooth[pos % p.k]));
        #pragma unroll
        for (int bit = 1; bit < 32; bit *= 2) {
            float other = __shfl_xor_sync(0xffffffff, v[i], bit);
            v[i] = (lane & bit) ? other - v[i] : v[i] + other;
        }
    }
    #pragma unroll
    for (int bit = 1; bit < count; bit *= 2) {
        #pragma unroll
        for (int i = 0; i < count; ++i) if (!(i & bit)) {
            float a = v[i], b = v[i + bit];
            v[i] = a + b;
            v[i + bit] = a - b;
        }
    }
    float peak = 0;
    #pragma unroll
    for (float x : v) peak = fmaxf(peak, fabsf(x));
    #pragma unroll
    for (int d = 16; d; d /= 2) peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, d));
    float norm = rsqrtf(float(G));
    half scale = __float2half_rn(fminf(65504.f, fmaxf(1e-7f, peak * (norm / 127.f))));
    if (!lane) p.act_scales[g] = scale;
    float inv = norm * __frcp_rn(float(scale));
    #pragma unroll
    for (int i = 0; i < count; ++i)
        p.codes[start + i * 32] = __float2int_rn(fminf(127.f, fmaxf(-127.f, v[i] * inv)));
}

// Four consecutive signed nibbles, shifted into the high bits of signed bytes.
__device__ unsigned unpack(const uint8_t *src) {
    unsigned w = *reinterpret_cast<const uint16_t*>(src);
    return __byte_perm((w << 4) & 0xf0f0, w & 0xf0f0, 0x5140);
}

__device__ __forceinline__ void dot32(int *acc, const int *a, unsigned lo, unsigned hi) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(acc[0]), "+r"(acc[1]), "+r"(acc[2]), "+r"(acc[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi));
#endif
}

__device__ __forceinline__ half add_group(int acc, half weight, half activation, half sum) {
    // Keep the integer dot in half range. Restore the remaining factor of 64
    // only after accumulating all groups in FP16.
    half dot = __float2half_rn(float(acc) / 1024.f);
    return __hfma(__hmul(dot, weight), activation, sum);
}

__device__ __forceinline__ void finish(TelaW4A8 p, int row, int col, half sum[4][4]);

__global__ void multiply(TelaW4A8 p) {
#if __CUDA_ARCH__ >= 800
    int lane = threadIdx.x % 32, row = blockIdx.y * 16, col = blockIdx.x * 128 + (threadIdx.x / 32) * 32;
    if (col >= p.n) return;
    int arow = row + lane / 4, bcol = col + lane / 4, t = lane % 4;
    int groups = p.k / p.group;
    half sum[4][4] = {};
    for (int g = 0; g < groups; ++g) {
        int acc[4][4] = {};
        for (int j = g * p.group; j < (g + 1) * p.group; j += 32) {
            int a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = arow + (i % 2) * 8;
                a[i] = r < p.m ? *reinterpret_cast<const int*>(p.codes + r * p.k + j + t * 4 + (i / 2) * 16) : 0;
            }
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                int c = bcol + b * 8;
                unsigned lo = 0, hi = 0;
                if (c < p.n) {
                    auto src = p.weights + size_t(c) * (p.k / 2) + j / 2 + t * 2;
                    lo = unpack(src); hi = unpack(src + 8);
                }
                dot32(acc[b], a, lo, hi);
            }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = arow + (i / 2) * 8, c = col + b * 8 + t * 2 + i % 2;
                if (r >= p.m || c >= p.n) continue;
                sum[b][i] = add_group(acc[b][i], p.scales[c * groups + g],
                                      p.act_scales[r * groups + g], sum[b][i]);
            }
        }
    }
    finish(p, row, col, sum);
#endif
}

__device__ __forceinline__ void finish(TelaW4A8 p, int row, int col, half sum[4][4]) {
#if __CUDA_ARCH__ >= 800
    int lane = threadIdx.x % 32, t = lane % 4;
    int arow = row + lane / 4, bcol = col + lane / 4;
    // Accumulate the BF16 correction into the same FP32 registers before rounding.
    float result[4][4];
    #pragma unroll
    for (int b = 0; b < 4; ++b)
        for (int i = 0; i < 4; ++i) result[b][i] = float(sum[b][i]) * 64.f;
    int z = 0;
    for (; z + 16 <= p.rank && p.rank % 2 == 0; z += 16) {
        auto pair = [&](const B *src, int r, int rows, int half_idx) {
            if (r >= rows) return 0u;
            return *reinterpret_cast<const unsigned*>(src + size_t(r) * p.rank + z + t * 2 + half_idx * 8);
        };
        unsigned a0 = pair(p.mid, arow, p.m, 0), a1 = pair(p.mid, arow + 8, p.m, 0);
        unsigned a2 = pair(p.mid, arow, p.m, 1), a3 = pair(p.mid, arow + 8, p.m, 1);
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            unsigned b0 = pair(p.up, bcol + b * 8, p.n, 0), b1 = pair(p.up, bcol + b * 8, p.n, 1);
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(result[b][0]), "+f"(result[b][1]), "+f"(result[b][2]), "+f"(result[b][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
    }
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int r = arow + (i / 2) * 8, c = col + b * 8 + t * 2 + i % 2;
            if (r >= p.m || c >= p.n) continue;
            float y = result[b][i];
            for (int j = z; j < p.rank; ++j)
                y = fmaf(float(p.mid[r * p.rank + j]), float(p.up[c * p.rank + j]), y);
            if (p.bias) y += p.bias[c];
            size_t index = size_t(r) * p.n + c;
            if (p.epilogue) {
                if (p.epilogue == 1) y = float(B(float(B(y)) * p.gate[(p.segments ? p.segments[r] : 0) * p.n + c]));
                if (p.epilogue == 2) y *= p.gate[c];
                if (p.epilogue == 3) y = float(B(y));
                if (p.epilogue == 4) y = float(B(y)) * float(reinterpret_cast<const B*>(p.gate)[c]);
                y += float(p.residual[index]);
            }
            p.out[index] = B(y);
        }
    }
#endif
}

// Each warp owns 32x32 outputs. Wider blocks reuse the same 64 rows of
// activation codes across four warps without increasing per-thread work.
template<int N>
__global__ void multiply_tiled(TelaW4A8 p) {
#if __CUDA_ARCH__ >= 800
    constexpr int warps_per_row = N / 32;
    __shared__ __align__(16) uint8_t tile[4][64 * 64 + N * 32];
    int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    // Adjacent blocks reuse the same columns of the packed matrix in L2.
    int row = blockIdx.x * 64, col = blockIdx.y * N;
    int wr = warp / warps_per_row * 32, wc = warp % warps_per_row * 32;
    // Swizzle 16-byte chunks so the eight rows of a fragment use different banks.
    auto codes = [&](int slot, int r, int part) {
        return tile[slot] + r * 64 + (part ^ (r / 2 % 4)) * 16;
    };
    auto weights = [&](int slot, int c, int part) {
        return tile[slot] + 64 * 64 + c * 32 + (part ^ (c / 4 % 2)) * 16;
    };
    auto stage = [&](int j, int slot) {
        #pragma unroll
        for (int i = 0; i < 128 / N; ++i) {
            int r = tid / 4 + i * (N / 2), part = tid % 4;
            auto dst = __cvta_generic_to_shared(codes(slot, r, part));
            auto src = p.codes + size_t(min(row + r, p.m - 1)) * p.k + j + part * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(unsigned(dst)), "l"(src) : "memory");
        }
        int c = tid / 2, part = tid % 2;
        auto dst = __cvta_generic_to_shared(weights(slot, c, part));
        auto src = p.weights + size_t(col + c) * (p.k / 2) + j / 2 + part * 16;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(unsigned(dst)), "l"(src) : "memory");
    };
    #pragma unroll
    for (int i = 0; i < 3; ++i) {
        stage(i * 64, i);
        asm volatile("cp.async.commit_group;" ::: "memory");
    }
    half sum[2][4][4] = {};
    int groups = p.k / 256;
    for (int g = 0; g < groups; ++g) {
        int acc[2][4][4] = {};
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            // Wait for this stage and all readers of the slot about to be reused.
            // Empty commits at the end keep the wait distance constant.
            asm volatile("cp.async.wait_group 2;" ::: "memory");
            __syncthreads();
            int next = g * 256 + (s + 3) * 64;
            if (next < p.k) stage(next, (s + 3) % 4);
            asm volatile("cp.async.commit_group;" ::: "memory");
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int a[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int r = wr + h * 16 + lane % 16;
                    int part = j * 2 + lane / 16;
                    auto ptr = codes(s, r, part);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                        : "=r"(a[h][0]), "=r"(a[h][1]), "=r"(a[h][2]), "=r"(a[h][3])
                        : "r"(unsigned(__cvta_generic_to_shared(ptr))));
                }
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    int c = wc + b * 8 + lane / 4;
                    auto src = weights(s, c, j) + lane % 4 * 2;
                    unsigned lo = unpack(src), hi = unpack(src + 8);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) dot32(acc[h][b], a[h], lo, hi);
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int r = min(row + wr + h * 16 + lane / 4 + (i / 2) * 8, p.m - 1);
                    int c = col + wc + b * 8 + lane % 4 * 2 + i % 2;
                    sum[h][b][i] = add_group(acc[h][b][i], p.scales[c * groups + g],
                                             p.act_scales[r * groups + g], sum[h][b][i]);
                }
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < 2; ++h) finish(p, row + wr + h * 16, col + wc, sum[h]);
#endif
}
}

extern "C" int dk_tela_w4a8(const TelaW4A8 *p, cudaStream_t stream) {
    int device, major;
    if (cudaGetDevice(&device) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess || major < 8)
        return cudaErrorNotSupported;
    int blocks = (p->m * (p->k / p->group) + 3) / 4;
    switch (p->group) {
        case 64: quantize<64><<<blocks, 128, 0, stream>>>(*p); break;
        case 128: quantize<128><<<blocks, 128, 0, stream>>>(*p); break;
        case 256: quantize<256><<<blocks, 128, 0, stream>>>(*p); break;
        default: return cudaErrorInvalidValue;
    }
    if (p->group == 256 && p->n % 64 == 0 && p->n / 64 <= 65535 && p->m >= 32 &&
        (uintptr_t(p->weights) | uintptr_t(p->codes)) % 16 == 0) {
        int rows = (p->m + 63) / 64;
        if (p->n % 128 == 0)
            multiply_tiled<128><<<dim3(rows, p->n / 128), 256, 0, stream>>>(*p);
        else
            multiply_tiled<64><<<dim3(rows, p->n / 64), 128, 0, stream>>>(*p);
    } else
        multiply<<<dim3((p->n + 127) / 128, (p->m + 15) / 16), 128, 0, stream>>>(*p);
    return cudaGetLastError();
}
