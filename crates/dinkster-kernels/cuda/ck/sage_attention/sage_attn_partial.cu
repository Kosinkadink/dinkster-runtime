// SPDX-License-Identifier: Apache-2.0
//
// INT8 attention over part of the keys of a row, for Ring attention. It returns the
// output normalized over the keys it was given and, for every query row, the natural
// log of the sum of exp of that row's scaled scores, so partial results over disjoint
// key sets combine as dk_lse_ring_update_bf16 combines them.
//
// The quantized kernel reports that sum in base 2 over keys that may have been centered
// on an anchor key. Centering leaves the output of a whole attention unchanged but
// shifts every score of the call by the query's product with the anchor, another shift
// for every key set, so the product is added back here.

#include "qk_int_sv_i8_cuda.cuh"

#include <algorithm>
#include <climits>
#include <cmath>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <exception>

extern "C" void launch_quant_qk_per_thread_int8(
    const void *q, void *q_int8, void *q_scale, const void *k, void *k_int8,
    void *k_scale, int B, int H_q, int Lq, int H_kv, int Lk, int C, int BLKQ,
    int WARPQ, int BLKK, int WARPK, int64_t q_stride_b, int64_t q_stride_h,
    int64_t q_stride_n, int64_t k_stride_b, int64_t k_stride_h,
    int64_t k_stride_n, int input_dtype_code, void *anchor_indices,
    cudaStream_t stream);

extern "C" void launch_quant_v_int8_kernel(
    const void *v, void *out, void *scale, int B, int H, int N, int D,
    int padded_N, int64_t sb, int64_t sh, int64_t sn, int input_dtype_code,
    cudaStream_t stream);

namespace {

constexpr size_t align256(size_t x) { return (x + 255) & ~static_cast<size_t>(255); }

// The tile choice of the whole-attention launcher for unmasked keys. Unlike it, every
// length sums a row's probabilities as floats before they are rounded to UINT8 for the
// product with the values, so the statistic is the mass of the scores the INT8 queries
// and keys give and not a count of rounded probabilities, which loses a long tail of
// small ones.
template <int HEAD_DIM, int CTA_K>
cudaError_t launch_partial(int8_t *q, int8_t *k, int8_t *v, nv_bfloat16 *o,
                           float *lse, float *q_scale, float *k_scale,
                           float *v_scale, int qo_len, int kv_len,
                           int num_qo_heads, int num_kv_groups,
                           uint32_t stride_bz_q, int stride_seq_q,
                           uint32_t stride_h_q, uint32_t stride_bz_k,
                           int stride_seq_k, uint32_t stride_h_k,
                           uint32_t stride_bz_v, uint32_t stride_h_v,
                           int stride_d_v, uint32_t stride_bz_o,
                           int stride_seq_o, uint32_t stride_h_o,
                           float sm_scale, int batch_size, cudaStream_t stream) {
  constexpr int CTA_Q = 128;
  constexpr int WARP_Q = HEAD_DIM >= 128 ? 16 : 32;
  constexpr int WARP_K = CTA_K;
  constexpr int smem = (CTA_Q + 2 * CTA_K) * HEAD_DIM > CTA_Q * HEAD_DIM * 2
                           ? (CTA_Q + 2 * CTA_K) * HEAD_DIM
                           : CTA_Q * HEAD_DIM * 2;
  auto kernel = qk_int_sv_i8_attn_kernel<
      CTA_Q, CTA_K, WARP_Q, WARP_K, HEAD_DIM, DataType::kInt8,
      QuantGranularity::kPerThread, QuantGranularity::kPerThread, float, false,
      nv_bfloat16, ComputeUnit::kCudaCore, MaskMode::kNone, true, true, false,
      false, false, uint32_t>;
  if (smem > 49152) {
    static int granted[16] = {0};
    int device = 0;
    cudaGetDevice(&device);
    if (smem > granted[device & 15]) {
      const cudaError_t error = cudaFuncSetAttribute(
          kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
      if (error != cudaSuccess) return error;
      granted[device & 15] = smem;
    }
  }
  const dim3 grid(div_ceil(qo_len, CTA_Q), num_qo_heads, batch_size);
  const dim3 block(32, (CTA_Q / WARP_Q) * (CTA_K / WARP_K));
  kernel<<<grid, block, smem, stream>>>(
      q, k, v, o, lse, q_scale, k_scale, v_scale, nullptr, nullptr, 0, 0, 0, 0,
      0, qo_len, kv_len, num_kv_groups, stride_bz_q, stride_seq_q, stride_h_q,
      stride_bz_k, stride_seq_k, stride_h_k, stride_bz_v, stride_h_v,
      stride_d_v, stride_bz_o, stride_seq_o, stride_h_o, sm_scale, nullptr);
  return cudaGetLastError();
}

// One warp per (batch, query head, row). `raw` holds the kernel's statistic for the
// `lq` query rows of a head, in base 2 over centered keys. `lse` and `out` hold `rows`
// rows a head: the queries and then padding, which gets a zero output and a zero
// statistic so the sums Ring keeps for those rows stay finite.
__global__ void natural_log_statistic_kernel(
    float *__restrict__ lse, const float *__restrict__ raw,
    nv_bfloat16 *__restrict__ out, int64_t o_stride_b, int64_t o_stride_s,
    const nv_bfloat16 *__restrict__ q, int64_t q_stride_b, int64_t q_stride_s,
    const nv_bfloat16 *__restrict__ k, int64_t k_stride_b, int64_t k_stride_s,
    const int *__restrict__ anchors, int lq, int rows, int hq, int hkv,
    int head_dim, int batch, float sm_scale) {
  const int64_t warp = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
  const int lane = threadIdx.x & 31;
  if (warp >= static_cast<int64_t>(batch) * hq * rows) return;
  const int row = static_cast<int>(warp % rows);
  const int head = static_cast<int>(warp / rows % hq);
  const int b = static_cast<int>(warp / rows / hq);
  if (row >= lq) {
    nv_bfloat16 *padding = out + b * o_stride_b + row * o_stride_s +
                           static_cast<int64_t>(head) * head_dim;
    for (int d = lane; d < head_dim; d += 32) padding[d] = __float2bfloat16(0.f);
    if (lane == 0) lse[warp] = 0.f;
    return;
  }
  const int key_head = head / (hq / hkv);
  const int anchor = anchors[b * hkv + key_head];
  float shift = 0.f;
  if (anchor >= 0) {
    const nv_bfloat16 *query = q + b * q_stride_b + row * q_stride_s +
                               static_cast<int64_t>(head) * head_dim;
    const nv_bfloat16 *key = k + b * k_stride_b + anchor * k_stride_s +
                             static_cast<int64_t>(key_head) * head_dim;
    for (int d = lane; d < head_dim; d += 32) {
      shift = fmaf(__bfloat162float(query[d]), __bfloat162float(key[d]), shift);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      shift += __shfl_xor_sync(0xffffffffu, shift, offset);
    }
  }
  if (lane == 0) {
    // 0.6931471805599453 is ln 2.
    const float base2 = raw[(static_cast<int64_t>(b) * hq + head) * lq + row];
    lse[warp] = fmaf(base2, 0.6931471805599453f, shift * sm_scale);
  }
}

} // namespace

// The scratch is that of the whole-attention call and then one float for each query
// row (ck_int8_partial_scratch_bytes). Strides are in elements. `q` holds `lq` rows of
// queries. `out` and `lse` hold `rows` rows a head, `lse` laid out [batch][head][row]:
// the queries and then rows of padding, which take no part in the quantization.
// Returns 1 when launched, 0 for a layout this call does not run, -1 on a CUDA error.
extern "C" int dk_ck_int8_partial_attn_bf16(
    const void *q, int64_t q_stride_b, int64_t q_stride_s, const void *k,
    int64_t k_stride_b, int64_t k_stride_s, const void *v, int64_t v_stride_b,
    int64_t v_stride_s, void *out, int64_t o_stride_b, int64_t o_stride_s,
    float *lse, uint8_t *scratch, int batch, int lq, int rows, int lk, int hq,
    int hkv, int head_dim, void *stream_ptr) {
  if (batch <= 0 || lq <= 0 || rows < lq || lk <= 0 || hkv <= 0 || hq % hkv != 0 || !lse ||
      !scratch || (head_dim != 64 && head_dim != 128 && head_dim != 256)) {
    return 0;
  }
  const auto stream = static_cast<cudaStream_t>(stream_ptr);
  const int cta_k = head_dim >= 128 && lk > 1024 ? 128 : 64;
  const int padded_lk = (lk + cta_k - 1) / cta_k * cta_k;
  const int q_scales_per_block = head_dim == 256 ? 64 : 32;
  const int warp_q = head_dim == 256 ? 16 : 32;
  const size_t b = batch, d = head_dim;

  const size_t off_ki = align256(b * hq * lq * d);
  const size_t off_vi = align256(off_ki + b * hkv * lk * d);
  const size_t off_qs = align256(off_vi + b * hkv * d * padded_lk);
  const size_t off_ks = align256(off_qs + b * hq * ((lq + 127) / 128) * q_scales_per_block * 4);
  const size_t off_vs = align256(off_ks + b * hkv * ((lk + cta_k - 1) / cta_k) * 4 * 4);
  const size_t off_anchor = align256(off_vs + b * hkv * d * 4);
  const size_t off_raw = align256(off_anchor + b * hkv * 4);

  // The kernel indexes inside a head, and from one batch or head to the next, in 32 bits.
  const int64_t q_head = static_cast<int64_t>(lq) * head_dim;
  const int64_t k_head = static_cast<int64_t>(lk) * head_dim;
  const int64_t v_head = static_cast<int64_t>(head_dim) * padded_lk;
  if (q_head > INT_MAX || k_head > INT_MAX || v_head > INT_MAX ||
      static_cast<int64_t>(rows) * o_stride_s > INT_MAX ||
      (batch - 1) * std::max({hq * q_head, hkv * k_head, hkv * v_head, o_stride_b}) > UINT32_MAX ||
      (hq - 1) * q_head > UINT32_MAX || (hkv - 1) * std::max(k_head, v_head) > UINT32_MAX) {
    return 0;
  }

  auto *q_int8 = reinterpret_cast<int8_t *>(scratch);
  auto *k_int8 = reinterpret_cast<int8_t *>(scratch + off_ki);
  auto *v_int8 = reinterpret_cast<int8_t *>(scratch + off_vi);
  auto *q_scale = reinterpret_cast<float *>(scratch + off_qs);
  auto *k_scale = reinterpret_cast<float *>(scratch + off_ks);
  auto *v_scale = reinterpret_cast<float *>(scratch + off_vs);
  auto *anchors = reinterpret_cast<int *>(scratch + off_anchor);
  auto *raw = reinterpret_cast<float *>(scratch + off_raw);
  const float sm_scale = 1.0f / sqrtf(static_cast<float>(head_dim));

  try {
    launch_quant_qk_per_thread_int8(
        q, q_int8, q_scale, k, k_int8, k_scale, batch, hq, lq, hkv, lk, head_dim,
        128, warp_q, cta_k, cta_k, q_stride_b, head_dim, q_stride_s, k_stride_b,
        head_dim, k_stride_s, 2, anchors, stream);
    launch_quant_v_int8_kernel(v, v_int8, v_scale, batch, hkv, lk, head_dim,
                               padded_lk, v_stride_b, head_dim, v_stride_s, 2,
                               stream);
  } catch (const std::exception &) {
    return -1;
  }

  cudaError_t error = cudaSuccess;
#define PARTIAL(HD, CK)                                                        \
  error = launch_partial<HD, CK>(                                              \
      q_int8, k_int8, v_int8, static_cast<nv_bfloat16 *>(out), raw, q_scale,   \
      k_scale, v_scale, lq, lk, hq, hq / hkv,                                  \
      static_cast<uint32_t>(hq * q_head), head_dim,                            \
      static_cast<uint32_t>(q_head), static_cast<uint32_t>(hkv * k_head),      \
      head_dim, static_cast<uint32_t>(k_head),                                 \
      static_cast<uint32_t>(hkv * v_head), static_cast<uint32_t>(v_head),      \
      padded_lk, static_cast<uint32_t>(o_stride_b),                            \
      static_cast<int>(o_stride_s), static_cast<uint32_t>(head_dim), sm_scale, \
      batch, stream)
#define PARTIAL_FOR(HD)                                                        \
  if (cta_k == 64) {                                                           \
    PARTIAL(HD, 64);                                                           \
  } else {                                                                     \
    PARTIAL(HD, 128);                                                          \
  }
  if (head_dim == 64) {
    PARTIAL(64, 64);
  } else if (head_dim == 128) {
    PARTIAL_FOR(128)
  } else {
    PARTIAL_FOR(256)
  }
#undef PARTIAL_FOR
#undef PARTIAL
  if (error != cudaSuccess) return -1;

  const int64_t warps = static_cast<int64_t>(batch) * hq * rows;
  natural_log_statistic_kernel<<<static_cast<unsigned>((warps + 3) / 4), 128, 0, stream>>>(
      lse, raw, static_cast<nv_bfloat16 *>(out), o_stride_b, o_stride_s,
      static_cast<const nv_bfloat16 *>(q), q_stride_b, q_stride_s,
      static_cast<const nv_bfloat16 *>(k), k_stride_b, k_stride_s, anchors, lq,
      rows, hq, hkv, head_dim, batch, sm_scale);
  return cudaGetLastError() == cudaSuccess ? 1 : -1;
}
