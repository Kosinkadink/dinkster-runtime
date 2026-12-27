// SPDX-License-Identifier: Apache-2.0
// Standalone packing and launch for thu-ml/SageAttention v2.2.0, sm89 FP8 PV.
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda/pipeline>
#include <cuda_pipeline_primitives.h>
#include <cub/block/block_reduce.cuh>
#include <cstdint>

namespace sage_int8_fp8 {
// Keep the upstream helpers separate from CK's modified INT8 softmax.
#include "qattn/qk_int_sv_f8_cuda_sm89.cuh"

using B = nv_bfloat16;

// Centering K removes a constant from each softmax row. V uses one scale
// per channel, leaving headroom for the FP16 partial sums in the PV MMA.
__global__ void stats(const B *k, const B *v, float *mean, float *scale,
                      int n, int ks, int vs) {
    int c = blockIdx.x * 32 + threadIdx.x, y = threadIdx.y;
    float sum = 0, peak = 1e-10f;
    for (int i = y; i < n; i += 32) {
        sum += float(k[i * ks + c]);
        peak = fmaxf(peak, fabsf(float(v[i * vs + c])));
    }
    __shared__ float2 tmp[32][32];
    tmp[y][threadIdx.x] = {sum, peak};
    __syncthreads();
    if (!y) {
        for (int i = 1; i < 32; i++) {
            auto x = tmp[i][threadIdx.x];
            sum += x.x;
            peak = fmaxf(peak, x.y);
        }
        mean[c] = sum / n;
        scale[c] = peak / 2.25f;
    }
}

template<int Rows>
__global__ void pack(const B *src, int stride, int n, int8_t *dst,
                     float *scale, const float *mean) {
    int head = blockIdx.y, col = threadIdx.x % 128;
    int base = blockIdx.x * Rows + threadIdx.x / 128;
    float val[Rows / 2], peak = 1e-10f;
    float offset = mean ? mean[head * 128 + col] : 0;
    #pragma unroll
    for (int i = 0; i < Rows / 2; i++) {
        int r = base + 2 * i;
        val[i] = r < n ? float(src[r * stride + head * 128 + col]) - offset : 0;
        peak = fmaxf(peak, fabsf(val[i]));
    }
    using Reduce = cub::BlockReduce<float, 256>;
    __shared__ typename Reduce::TempStorage temp;
    __shared__ float factor;
    float mx = Reduce(temp).Reduce(peak, cuda::maximum<>());
    if (!threadIdx.x) {
        scale[head * gridDim.x + blockIdx.x] = mx / 127;
        factor = 127 / mx;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < Rows / 2; i++) {
        int r = base + 2 * i;
        dst[(head * gridDim.x * Rows + r) * 128 + col] = __float2int_rn(val[i] * factor);
    }
}

__global__ void values(const B *v, int stride, int n, int pad, int8_t *dst, const float *scale) {
    int i = threadIdx.y, row = blockIdx.x * 32 + i, c = blockIdx.y * 32 + threadIdx.x;
    __shared__ int tile[32][33];
    float x = row < n ? float(v[row * stride + c]) : 0;
    // Transpose and permute token bits for the E4M3 MMA operand layout.
    int j = (i & 17) + ((i & 8) >> 2) + ((i & 6) << 1);
    tile[j][threadIdx.x] = __nv_cvt_float_to_fp8(x / scale[c], __NV_SATFINITE, __NV_E4M3);
    __syncthreads();
    dst[(blockIdx.y * 32 + i) * pad + blockIdx.x * 32 + threadIdx.x] = tile[threadIdx.x][i];
}

// Return zero only before enqueueing work. A launch error must not silently
// replay a different precision policy after a partially written output.
extern "C" int dk_sage_int8_fp8(const B *q, int qs, const B *k, int ks, const B *v, int vs,
                                 B *out, int os, int n, int heads, int8_t *scratch,
                                 size_t capacity, cudaStream_t stream) {
    int dev, major, minor;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return -1;
    if (major * 10 + minor < 89 || !scratch || uintptr_t(scratch) % 16 ||
        uintptr_t(out) % 16 || os % 8) return 0;

    int p = (n + 127) / 128 * 128, r = (n + 63) / 64 * 64;
    size_t per_head = size_t(128) * (p + 2 * r) + sizeof(float) * (256 + p / 32 + r / 64);
    int chunk = int(std::min<size_t>(heads, capacity / per_head));
    if (!chunk) return 0;
    for (int first = 0; first < heads; first += chunk) {
        int h = min(chunk, heads - first), w = h * 128, off = first * 128;
        auto key = scratch + w * p, val = key + w * r;
        auto mean = reinterpret_cast<float *>(val + w * r);
        auto scale = mean + w, qa = scale + w, ka = qa + h * (p / 32);
        stats<<<w / 32, dim3(32, 32), 0, stream>>>(k + off, v + off, mean, scale, n, ks, vs);
        pack<32><<<dim3(p / 32, h), 256, 0, stream>>>(q + off, qs, n, scratch, qa, nullptr);
        pack<64><<<dim3(r / 64, h), 256, 0, stream>>>(k + off, ks, n, key, ka, mean);
        values<<<dim3(r / 32, w / 32), dim3(32, 32), 0, stream>>>(v + off, vs, n, r, val, scale);
        constexpr auto g = QuantGranularity::kPerWarp;
        qk_int_sv_f8_attn_kernel<128, 64, 32, 64, 128, DataType::kInt8, g, g, float, true,
                                 B, ComputeUnit::kCudaCore, MaskMode::kNone, false, true, false, true>
            <<<dim3(p / 128, h), dim3(32, 4), 32768, stream>>>(
                scratch, key, val, out + off, nullptr, qa, ka, scale, nullptr, n, n, 1,
                p * w, 128, p * 128, r * w, 128, r * 128, r * w, r * 128, r,
                0, os, 128, 1.f / sqrtf(128.f));
        if (cudaPeekAtLastError() != cudaSuccess) return -1;
    }
    return 1;
}
} // namespace sage_int8_fp8
