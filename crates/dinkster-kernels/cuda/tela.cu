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
                asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+r"(acc[b][0]), "+r"(acc[b][1]), "+r"(acc[b][2]), "+r"(acc[b][3])
                    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi));
            }
        }
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = arow + (i / 2) * 8, c = col + b * 8 + t * 2 + i % 2;
                if (r >= p.m || c >= p.n) continue;
                // Keep the integer dot in half range. Tela restores the remaining
                // factor of 64 after accumulating all groups in FP16.
                half dot = __float2half_rn(float(acc[b][i]) / 1024.f);
                sum[b][i] = __hfma(__hmul(dot, p.scales[c * groups + g]), p.act_scales[r * groups + g], sum[b][i]);
            }
        }
    }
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
    multiply<<<dim3((p->n + 127) / 128, (p->m + 15) / 16), 128, 0, stream>>>(*p);
    return cudaGetLastError();
}
