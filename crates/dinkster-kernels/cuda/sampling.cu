#include <cuda_bf16.h>
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_scan.cuh>
#include <stdint.h>

namespace {
// Matches TokenSampling in vtable.rs. Only the generated part of the sequence
// participates in penalties, and each token is counted at most once.
struct TokenSampling {
    const void* logits;
    void* scratch;
    size_t scratch_bytes;
    int* current;
    int* generated;
    int* step;
    int* position;
    uint64_t* rng;
    int vocab, max_steps, fp32, top_k;
    float temperature, top_p, min_p, repetition, presence;
};

__global__ void mark_seen(TokenSampling s, int* seen) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < *s.step; i += blockDim.x * gridDim.x)
        atomicExch(seen + s.generated[i], 1);
}

__global__ void prepare(TokenSampling s, float* keys, int* ids, const int* seen) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s.vocab) return;
    float x = s.fp32 ? static_cast<const float*>(s.logits)[i]
                     : __bfloat162float(static_cast<const __nv_bfloat16*>(s.logits)[i]);
    if (seen && seen[i]) x = (x < 0 ? x * s.repetition : x / s.repetition) - s.presence;
    keys[i] = x;
    ids[i] = i;
}

__global__ void probabilities(const float* sorted, float* weights, int k, float temp, float min_p) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= k) return;
    float p = expf((sorted[i] - sorted[0]) / temp);
    weights[i] = p >= min_p ? p : 0.0f;
}

__global__ void draw(TokenSampling s, const int* ids, const float* cdf, int k) {
    int lo = 0, hi = k - 1;
    if (k > 1) {
        float threshold = s.top_p * cdf[hi];
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cdf[mid] < threshold) lo = mid + 1; else hi = mid;
        }
        uint64_t x = *s.rng;
        if (!x) x = 0x9e3779b97f4a7c15ULL;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        *s.rng = x;
        float u = float((x * 0x2545F4914F6CDD1DULL) >> 40) * (1.0f / 16777216.0f) * cdf[hi];
        lo = 0;
        while (lo < hi) {
            int mid = (lo + hi) / 2;
            if (cdf[mid] <= u) lo = mid + 1; else hi = mid;
        }
    }
    *s.current = ids[lo];
    int step = (*s.step)++;
    if (step < s.max_steps) s.generated[step] = ids[lo];
    ++*s.position;
}
}

extern "C" int dk_cuda_sample_sorted(const TokenSampling* params, cudaStream_t stream) {
    const auto s = *params;
    int n = s.vocab;
    int k = s.top_k > 0 && s.top_k < n ? s.top_k : n;
    size_t stride = (size_t(n) + 63) & ~size_t(63);
    if (s.scratch_bytes <= stride * 16) return cudaErrorInvalidValue;
    float* keys = static_cast<float*>(s.scratch);
    float* sorted = keys + stride;
    int* ids = reinterpret_cast<int*>(sorted + stride);
    int* order = ids + stride;
    void* tmp = order + stride;
    size_t bytes = s.scratch_bytes - stride * 16;
    // Reuse the sort output as the seen bitmap before sorting, then reuse
    // the input keys for weights and the sorted keys for cumulative mass.
    bool penalize = s.repetition != 1.0f || s.presence != 0.0f;
    if (penalize) {
        auto rc = cudaMemsetAsync(order, 0, n * sizeof(int), stream);
        if (rc != cudaSuccess) return rc;
        mark_seen<<<32, 256, 0, stream>>>(s, order);
    }
    prepare<<<(n + 255) / 256, 256, 0, stream>>>(s, keys, ids, penalize ? order : nullptr);
    // Stable sort keeps the smaller token ID first on ties.
    auto rc = cub::DeviceRadixSort::SortPairsDescending(tmp, bytes, keys, sorted, ids, order, n, 0, 32, stream);
    if (rc != cudaSuccess) return rc;
    if (k > 1) {
        probabilities<<<(k + 255) / 256, 256, 0, stream>>>(sorted, keys, k, s.temperature, s.min_p);
        bytes = s.scratch_bytes - stride * 16;
        rc = cub::DeviceScan::InclusiveSum(tmp, bytes, keys, sorted, k, stream);
        if (rc != cudaSuccess) return rc;
    }
    draw<<<1, 1, 0, stream>>>(s, order, sorted, k);
    return cudaGetLastError();
}
