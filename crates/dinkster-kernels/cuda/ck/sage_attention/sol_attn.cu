/*
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Sol-Attn (arXiv 2607.24027) orchestration over one caller-allocated workspace:
//   preprocess  quantize Q/K/V, pool K/V per block, routing threshold
//   vtranspose  INT8 V^T for the exact stage's PV operand
//   route       choose the routed blocks; approximate tail from the centroids
//   exact       walk each routed list, resuming route's online softmax
// Entry paths: `launch_sol_attn` (post-rope q/k/v) or the chunked producer
// (`sol_producer_begin/chunk`, then `launch_sol_attn_core`). sm_80+, tuned
// for sm_120; tensors are (B, T, H, 128) bf16 or fp16 (the chunked producer
// takes bf16 only). On the q/k/v path k and v may be longer than q (seq_len
// queries, key_len keys): the query-side stages take one, the key-side
// stages the other.

#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "sol_layout.cuh"

// Sibling-TU launchers. C++ linkage on purpose: a drifted prototype fails to
// link instead of corrupting at runtime.
void launch_sol_preprocess(const void*, const void*, const void*, void*, void*, void*,
                           void*, void*, void*, void*, void*, void*, void*, void*, void*,
                           void*, const void*, const void*, const void*,
                           int, int, int, int, int, int, int, int,
                           int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                           int64_t, int64_t, int64_t, float, float, int, cudaStream_t);
size_t sol_preprocess_scratch_bytes(int, int, int);
void launch_sol_producer(const void*, const void*, const void*, const void*,
                         const void*, const void*, void*, void*, void*, void*,
                         void*, void*, void*, void*, void*, void*, void*, void*,
                         const void*, float, int, bool, int, int, int, int, int, int, int,
                         cudaStream_t);
void launch_sol_finish(void*, void*, void*, void*, const void*, const void*, void*,
                       const void*, int, int, int, int, int, int, float, float,
                       cudaStream_t);
void launch_sol_vtranspose(const void*, const void*, void*, void*, int, int, int, int,
                           int64_t, int64_t, int64_t, int, cudaStream_t, const void*);
void launch_sol_route(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, void*, void*, void*, void*, void*, void*,
                      void*, const void*, int,
                      int, int, int, int, int, int, int, int, int, int, int, int,
                      float, cudaStream_t, int);
void launch_sol_topk_threshold(const void*, void*, int, int, int, int, int, int, cudaStream_t);
void launch_sol_exact(const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, const void*,
                      const void*, const void*, const void*, const void*, int, void*,
                      int64_t, int64_t, int64_t,
                      int, int, int, int, int, int, float, int, cudaStream_t, const void*, const void*,
                      const void*, const void*, const void*, const void*, int);
void launch_sol_summary(const void*, const void*, const void*, const void*, void*, void*, void*, void*,
                        int, int, int, int, int, int, int, float, cudaStream_t);
void launch_sol_group_features(const void*, const void*, const void*, const void*, const void*, void*,
                               int, int, int, int, int, cudaStream_t);
void launch_sol_group_leaves(const void*, void*, int, int, int, int, cudaStream_t);
void launch_sol_reorder(const void*, const void*, const void*, const void*, const void*,
                        void*, void*, void*, void*, void*, void*, void*, void*,
                        const void*, const void*, const void*, const void*, int,
                        int, int, int, int, int, int, int, cudaStream_t);
void launch_sol_token(const void*, const void*, const void*, void*, void*, void*, void*,
                      const void*, const void*, const void*, void*, void*,
                      void*, void*, void*, void*, void*, void*, void*, void*, void*,
                      int, int, int, int, int, int, int, int, int, float, cudaStream_t);
int sol_token_splits(int, int, int);

namespace {

constexpr int HD = sol::HEAD_DIM;
constexpr int BLK = sol::BLOCK;

// Slots start on 128 B lines (the workspace is a CUDA allocation, so it does too): a tile that starts
// mid-line costs the exact kernel a fifth fetch and twice the shared-memory writes per copy.
inline size_t align_slot(size_t n) { return (n + 127u) & ~(size_t)127u; }

// Workspace carve-up, a function of the shape and the token budget; exported by sol_attn_plan.
struct Plan {
    int Tp, NTB, NPAD, NQ;   // padded key tokens, key blocks (and padded), query blocks
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, skiP, sksb, svT, scratch;
    size_t total;
    // raster k / v rows staged for sol_attn_reorder: offsets into their own buffer of `stage` bytes, which the
    // caller releases once the carriers are regrouped (the output then takes its place)
    size_t rkiP, rksb, rvRow, stage;

    Plan(int B, int T, int Tk, int H, int n_tok) {
        NTB = (Tk + BLK - 1) / BLK;
        Tp = NTB * BLK;
        NPAD = ((NTB + 63) / 64) * 64;      // route reads pooled keys in 64-block groups
        NQ = (T + BLK - 1) / BLK;
        const size_t bh = (size_t)B * H, tok = (size_t)B * T * H;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align_slot(o + bytes); return s; };
        qiP     = take(tok * HD);
        qs      = take(tok * sizeof(float));
        kiP     = take(bh * Tp * HD);
        ksb     = take(bh * Tp * 2 * sizeof(float));
        vTi     = take(bh * HD * Tp);
        vsc     = take(bh * HD * sizeof(float));
        kciP    = take(bh * NPAD * HD);
        kcs     = take(bh * NPAD * sizeof(float));
        vcT     = take(bh * HD * NPAD * sizeof(uint16_t));
        thr     = take(bh * NQ * sizeof(float));
        idx     = take(bh * NQ * NTB * sizeof(uint16_t));   // the only T^2 term
        cnt     = take(bh * NQ * sizeof(int32_t));
        cen8    = take(bh * NQ * HD);
        cens    = take(bh * NQ * sizeof(float));
        // route -> exact handover: one (o, m, l) per (b, h, query block)
        oPart   = take(bh * NQ * HD * sizeof(uint16_t));
        mPart   = take(bh * NQ * sizeof(float));
        lPart   = take(bh * NQ * sizeof(float));
        statsV  = take(bh * HD * sizeof(float));   // producer vamax accumulator
        qmean   = take(bh * NQ * HD * sizeof(float));     // f32 query-block means (coarse branch, token routing)
        // token routing (empty at n_tok 0)
        const size_t on = n_tok > 0 ? 1 : 0;
        const size_t NG = (NQ + sol::TOK_GROUP - 1) / sol::TOK_GROUP, W = (NTB + 31) / 32;
        vRow    = take(on * bh * Tp * HD);
        tokRef  = take(on * bh * NQ * sizeof(float));             // per query block (route)
        tokBits = take(bh * NQ * W * sizeof(uint32_t));        // also the summary tail's mask
        gCen8   = take(on * bh * NG * HD);                         // per group
        gCens   = take(on * bh * NG * sizeof(float));
        gRef    = take(on * bh * NG * sizeof(float));
        gBits   = take(on * bh * NG * W * sizeof(uint32_t));
        tokIdx  = take(on * bh * NG * n_tok * sizeof(uint32_t));
        tokCnt  = take(on * bh * NG * sizeof(int32_t));
        tokHist = take(on * bh * NG * sol::TOK_HIST_BINS * sizeof(uint32_t));
        const size_t groups = (size_t)((NG + BLK - 1) / BLK) * bh;   // CTAs of 64 rows
        tokTiles = take(on * groups * NTB * sizeof(uint16_t));
        tokTileCnt = take(on * groups * sizeof(int32_t));
        const size_t parts = (size_t)sol_token_splits(B, H, (int)NG) * bh * NG;
        tokPartO = take(on * parts * HD * sizeof(uint16_t));   // bf16 partial o
        tokPartM = take(on * parts * sizeof(float));
        tokPartL = take(on * parts * sizeof(float));
        // summary tail: one virtual key per key block
        skiP    = take(bh * NPAD * HD);
        sksb    = take(bh * NPAD * 2 * sizeof(float));
        svT     = take(bh * HD * NPAD);
        scratch = take(sol_preprocess_scratch_bytes(B, H, NPAD));
        total = o;
        o = 0;
        rkiP    = take(bh * Tp * HD);
        rksb    = take(bh * Tp * 2 * sizeof(float));
        rvRow   = take(bh * Tp * HD);
        stage = o;
    }
};

void validate_token_aug(int n_tok) {
    if (n_tok < 0 || n_tok > sol::NTOK_MAX || n_tok % BLK)
        throw std::runtime_error("sol_attn: token_aug must be a multiple of 64 up to "
                                 + std::to_string(sol::NTOK_MAX) + ", got " + std::to_string(n_tok));
}

void validate_shape(int batch, int seq_len, int key_len, int num_heads) {
    // a zero extent is a zero divisor in the Plan
    if (batch <= 0 || seq_len <= 0 || key_len <= 0 || num_heads <= 0)
        throw std::runtime_error("sol_attn: batch, the query and key lengths and num_heads must be positive");
    if ((max(seq_len, key_len) + BLK - 1) / BLK > 65535)
        throw std::runtime_error("sol_attn: sequence too long for 16-bit block ids");
    // gridDim.y for every stage.
    if ((int64_t)batch * num_heads > 65535)
        throw std::runtime_error("sol_attn: batch * num_heads exceeds the 65535 grid limit");
}

// Throws if a launch since the last check was rejected, so the error is reported by the op that caused it.
void check_launch(const char* op) {
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": kernel launch failed: " + cudaGetErrorString(err));
}

// route + exact over a populated workspace. The launch check covers every
// stage launched before it; without it a rejected launch leaves route's
// handover values in `out`.
void run_route_exact(const Plan& p, char* w, void* out,
                     int64_t os_b, int64_t os_t, int64_t os_h,
                     const void* blen, int tail,
                     int batch, int seq_len, int key_len, int num_heads,
                     int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                     int q_offset, float scale_log2, int elem, int n_tok, cudaStream_t stream,
                     const void* ord,    // row order of the carriers (the output goes back through it), or null
                     bool q_raster,      // under ord: the q carriers are in source row order (producer path)
                     int topk_count)     // >= 0: top-k routing with this many key blocks beyond the sinks
{
    if (tail < 0 || tail > 2)
        throw std::runtime_error("sol_attn: tail must be 0, 1 or 2, got " + std::to_string(tail));
    if (ord && (n_tok || blen || key_len != seq_len))
        throw std::runtime_error("sol_attn: a row order takes no token_aug, block_len or longer k");
    // tail 2: every unrouted key block reaches each row as one summary key, in the exact kernel's
    // ordered instantiation only
    const bool summary = tail == 2;
    if (summary && !ord) throw std::runtime_error("sol_attn: the per-row tail (tail 2) needs a row order");
    if (summary)
        launch_sol_summary(w + p.kiP, w + p.ksb, w + p.vTi, w + p.qmean, w + p.scratch,
                           w + p.skiP, w + p.sksb, w + p.svT,
                           batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, scale_log2, stream);
    // always-exact band, relative to the query block: the key blocks holding its
    // own tokens (query i is key q_offset + i) and the 64 tokens on either side;
    // under a row order only its own block
    const int diag_lo = ord ? 0 : q_offset / BLK - 1, diag_span = ord ? 0 : 2 + (q_offset % BLK != 0);
    // top-k: a scores pass of route, then each query block's k-th largest score replaces its tau threshold
    const void* thr = w + p.thr;
    if (topk_count >= 0) {
        launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                         thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart, nullptr, nullptr,
                         blen, tail, batch, key_len, num_heads, p.NTB, p.NPAD, p.NQ,
                         sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                         scale_log2, stream, 1);
        launch_sol_topk_threshold(w + p.idx, w + p.thr, batch * num_heads, p.NTB, p.NQ, topk_count,
                                  sink_start, sink_end, stream);
    }
    // with token routing (or the summary tail) route also flags the unrouted blocks
    launch_sol_route(w + p.cen8, w + p.cens, w + p.kciP, w + p.kcs, w + p.vcT, w + p.vsc,
                     thr, w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     n_tok ? w + p.tokRef : nullptr, n_tok || summary ? w + p.tokBits : nullptr,
                     blen, tail, batch, key_len, num_heads, p.NTB, p.NPAD, p.NQ,
                     sink_start, sink_end, sink_q_start, sink_q_end, diag_lo, diag_span,
                     scale_log2, stream, 0);
    if (n_tok)
        launch_sol_token(w + p.qmean, w + p.tokRef, w + p.tokBits,
                         w + p.gCen8, w + p.gCens, w + p.gRef, w + p.gBits,
                         w + p.kiP, w + p.ksb, w + p.vTi, w + p.tokTiles, w + p.tokTileCnt,
                         w + p.tokHist, w + p.tokIdx, w + p.tokCnt,
                         w + p.tokPartO, w + p.tokPartM, w + p.tokPartL,
                         w + p.oPart, w + p.mPart, w + p.lPart,
                         batch, p.Tp, num_heads, p.NQ, p.NTB, n_tok, tail,
                         sink_q_start, sink_q_end, scale_log2, stream);
    launch_sol_exact(w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb, w + p.vTi, w + p.vsc,
                     w + p.idx, w + p.cnt, w + p.oPart, w + p.mPart, w + p.lPart,
                     w + p.vRow, w + p.tokIdx, w + p.tokCnt, n_tok, out,
                     os_b, os_t, os_h,
                     batch, seq_len, p.Tp, num_heads, p.NQ, p.NTB,
                     scale_log2, elem, stream, ord, q_raster ? ord : nullptr,
                     summary ? w + p.skiP : nullptr, summary ? w + p.sksb : nullptr,
                     summary ? w + p.svT : nullptr, summary ? w + p.tokBits : nullptr, p.NPAD);
    check_launch("sol_attn");
}

// ---- Pure-CUDA Spark-Attn (arXiv:2611.24256): Spark-Reblock + Spark-Reweight ----

struct SparkReblockPlan {
    int n_nonsink;
    int total_1024;
    size_t qk_mean_off;
    size_t q_dirs_off;
    size_t feat_off;
    size_t bins_off;
    size_t perm_a_off;
    size_t perm_b_off;
    size_t temp_total;
    size_t ord_off;
    size_t total;

    SparkReblockPlan(int B, int T, int H, int sink_tok) {
        const Plan sol_p(B, T, T, H, 0);
        const size_t bh = (size_t)B * H;
        n_nonsink = T > sink_tok ? (T - sink_tok) : 0;
        total_1024 = n_nonsink > 0 ? (((n_nonsink + 1023) / 1024) * 1024) : 1024;
        size_t o = 0;
        auto take = [&](size_t bytes) { const size_t s = o; o = align_slot(o + bytes); return s; };
        qk_mean_off = take(bh * 2 * HD * sizeof(float));
        q_dirs_off  = take(bh * 16 * HD * sizeof(float));
        feat_off    = take(bh * (size_t)(n_nonsink + 1) * 16 * sizeof(uint16_t));
        bins_off    = take(bh * (size_t)total_1024 * sizeof(uint16_t));
        perm_a_off  = take(bh * (size_t)total_1024 * sizeof(int32_t));
        perm_b_off  = take(bh * (size_t)total_1024 * sizeof(int32_t));
        temp_total  = o;
        ord_off     = align_slot(sol_p.total > temp_total ? sol_p.total : temp_total);
        total       = align_slot(ord_off + bh * (size_t)T * sizeof(int32_t));
    }
};

__global__ void spark_fill_identity_ord_kernel(int32_t* __restrict__ ord, int T) {
    const int t = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (t < T) ord[(size_t)blockIdx.y * T + t] = t;
}

template <typename E>
__global__ void spark_accum_qk_mean_kernel(
    const E* __restrict__ q, const E* __restrict__ k,
    float* __restrict__ qk_mean,
    int H, int sink_tok, int T,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h)
{
    const int bh = (int)blockIdx.y;
    const int batch = bh / H, head = bh % H;
    const int d = (int)threadIdx.x;
    const int n = T - sink_tok;
    if (n <= 0) return;
    // Subsample up to 1024 tokens uniformly across `[sink_tok, T)` for sub-20us mean estimation:
    const int step = n > 1024 ? (n / 1024) : 1;
    const E* qb = q + (int64_t)batch * qs_b + (int64_t)head * qs_h + d;
    const E* kb = k + (int64_t)batch * ks_b + (int64_t)head * ks_h + d;
    float sq = 0.0f, sk = 0.0f;
    int cnt = 0;
    for (int i = (int)blockIdx.x * step; i < n; i += (int)gridDim.x * step) {
        const int t = sink_tok + i;
        sq += sol::to_f32(qb[(int64_t)t * qs_t]);
        sk += sol::to_f32(kb[(int64_t)t * ks_t]);
        ++cnt;
    }
    const int total_samples = (n + step - 1) / step;
    if (cnt > 0 && total_samples > 0) {
        const float inv_n = 1.0f / (float)total_samples;
        atomicAdd(&qk_mean[((size_t)bh * 2 + 0) * HD + d], sq * inv_n);
        atomicAdd(&qk_mean[((size_t)bh * 2 + 1) * HD + d], sk * inv_n);
    }
}

// Builds 16 data-dependent unit directions per head (`q_dirs [BH, 16, 128]`) by pooling 16 strided
// sub-populations of centered queries/keys across `[sink_tok, T)`, capturing the head's active attention subspace.
template <typename E>
__global__ void spark_build_subspace_dirs_kernel(
    const E* __restrict__ q, const E* __restrict__ k,
    const float* __restrict__ qk_mean,
    float* __restrict__ q_dirs,
    int H, int sink_tok, int T,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h)
{
    __shared__ float sRed[HD];
    const int dir_idx = (int)blockIdx.x; // 0..15
    const int bh = (int)blockIdx.y;
    const int batch = bh / H, head = bh % H;
    const int d = (int)threadIdx.x;
    const int n = T - sink_tok;
    const float qm = qk_mean[((size_t)bh * 2 + 0) * HD + d];
    const float km = qk_mean[((size_t)bh * 2 + 1) * HD + d];
    const E* qb = q + (int64_t)batch * qs_b + (int64_t)head * qs_h + d;
    const E* kb = k + (int64_t)batch * ks_b + (int64_t)head * ks_h + d;

    // Sample up to 32 strided tokens belonging to residue class `dir_idx` mod 16 (and segment `dir_idx`):
    float acc = 0.0f;
    const int seg_len = max(1, n / 16);
    const int seg_start = min(dir_idx * seg_len, max(0, n - 1));
    const int samples = min(32, n);
    const int stride = max(16, (n / max(1, samples)) & ~15);
    for (int s = 0; s < samples; ++s) {
        const int i = (seg_start + dir_idx + s * stride) % n;
        const int t = sink_tok + i;
        const float dq = sol::to_f32(qb[(int64_t)t * qs_t]) - qm;
        const float dk = sol::to_f32(kb[(int64_t)t * ks_t]) - km;
        // Alternate slight phase weight across `s` so even uniform-stride periodic signals don't alias:
        const float w = (s & 1) ? 0.75f : 1.25f;
        acc = fmaf(w, dk + 0.5f * dq, acc);
    }
    const float nrm2 = sol::block_sum128(acc * acc, sRed);
    float unit_d = acc * rsqrtf(fmaxf(nrm2, 1e-20f));
    if (nrm2 < 1e-18f) {
        const int f = dir_idx;
        const int j = d >> 4;
        unit_d = ((d & 15) == f)
            ? (((__popc((unsigned)((f & 7) & j)) & 1) ? -1.0f : 1.0f) * 0.35355339f)
            : 0.0f;
    }
    q_dirs[((size_t)bh * 16 + dir_idx) * HD + d] = unit_d;
}

template <typename E>
__global__ void spark_extract_features_kernel(
    const E* __restrict__ q, const E* __restrict__ k,
    const float* __restrict__ qk_mean,
    const float* __restrict__ q_dirs,
    __nv_bfloat16* __restrict__ feat_out,
    int32_t* __restrict__ perm_out,
    int H, int sink_tok, int n_nonsink, int total_1024,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h)
{
    __shared__ float sDirs[16][HD];
    __shared__ float sMean[2][HD];
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bh = (int)blockIdx.y;

    for (int idx = tid; idx < 2 * HD; idx += 256) {
        sMean[idx >> 7][idx & 127] = qk_mean[((size_t)bh * 2 + (idx >> 7)) * HD + (idx & 127)];
    }
    for (int idx = tid; idx < 16 * HD; idx += 256) {
        sDirs[idx >> 7][idx & 127] = q_dirs[((size_t)bh * 16 + (idx >> 7)) * HD + (idx & 127)];
    }
    __syncthreads();

    const int i = (int)blockIdx.x * 8 + warp;
    if (i == n_nonsink && lane < 16) {
        feat_out[((size_t)bh * (n_nonsink + 1) + n_nonsink) * 16 + lane] = __float2bfloat16(0.0f);
    }
    if (i >= total_1024) return;
    if (i >= n_nonsink) {
        if (lane == 0) perm_out[(size_t)bh * total_1024 + i] = i;
        return;
    }

    const int batch = bh / H, head = bh % H;
    const int t = sink_tok + i;
    const E* qrow = q + (int64_t)batch * qs_b + (int64_t)t * qs_t + (int64_t)head * qs_h;
    const E* krow = k + (int64_t)batch * ks_b + (int64_t)t * ks_t + (int64_t)head * ks_h;

    float dq[4], dk[4];
    float nq = 0.0f, nk = 0.0f;
    const int c0 = lane * 4;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        const int c = c0 + m;
        dq[m] = sol::to_f32(qrow[c]) - sMean[0][c];
        dk[m] = sol::to_f32(krow[c]) - sMean[1][c];
        nq = fmaf(dq[m], dq[m], nq);
        nk = fmaf(dk[m], dk[m], nk);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        nq += __shfl_xor_sync(0xffffffffu, nq, off);
        nk += __shfl_xor_sync(0xffffffffu, nk, off);
    }
    const float inv_nq = rsqrtf(fmaxf(nq, 1e-12f));
    const float inv_nk = rsqrtf(fmaxf(nk, 1e-12f));
    float u[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        u[m] = dk[m] * inv_nk + 0.5f * dq[m] * inv_nq;
    }

    float proj[16];
    #pragma unroll
    for (int f = 0; f < 16; ++f) {
        proj[f] = u[0] * sDirs[f][c0]
                + u[1] * sDirs[f][c0 + 1]
                + u[2] * sDirs[f][c0 + 2]
                + u[3] * sDirs[f][c0 + 3];
    }
    // Warp-reduce the 16 dot products so lane `f` (0..15) receives `feat_f`:
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        #pragma unroll
        for (int f = 0; f < 16; ++f) {
            proj[f] += __shfl_xor_sync(0xffffffffu, proj[f], off);
        }
    }
    float my_feat = (lane < 16) ? proj[lane] : 0.0f;
    float fnrm = my_feat * my_feat;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        fnrm += __shfl_xor_sync(0xffffffffu, fnrm, off);
    }
    if (lane < 16) {
        feat_out[((size_t)bh * (n_nonsink + 1) + i) * 16 + lane] =
            __float2bfloat16(my_feat * rsqrtf(fmaxf(fnrm, 1e-24f)));
    }
    if (lane == 0) {
        perm_out[(size_t)bh * total_1024 + i] = i;
    }
}

union SparkCoarseSmem {
    float rows[256][17];
    struct {
        uint32_t hist[1024];
        uint32_t off[1024];
        uint32_t warp_tot[32];
    } bins;
};

__global__ void spark_split_coarse_window_kernel(
    const __nv_bfloat16* __restrict__ feat,
    const int32_t* __restrict__ perm_in,
    int32_t* __restrict__ perm_out,
    uint16_t* __restrict__ bins_scratch,
    int n_nonsink, int W, int total_1024)
{
    __shared__ SparkCoarseSmem smem;
    __shared__ float sSum[16];
    __shared__ float sCov[256];
    __shared__ float sV[16];
    __shared__ uint32_t sSplit[4]; // [0]=left_base, [1]=need_left, [2]=atomic_seen, [3]=split_bin

    const int tid = (int)threadIdx.x;
    const int p0 = (int)blockIdx.x * W;
    const int cnt = min(n_nonsink - p0, W);
    if (cnt <= 0) return;

    const int bh = (int)blockIdx.y;
    const int32_t* src = perm_in + (size_t)bh * total_1024 + p0;
    int32_t* dst = perm_out + (size_t)bh * total_1024 + p0;
    uint16_t* my_bins = bins_scratch + (size_t)bh * total_1024 + p0;
    const int half = W >> 1;
    if (cnt <= half) {
        for (int i = tid; i < cnt; i += 256) dst[i] = src[i];
        return;
    }

    const __nv_bfloat16* fr = feat + (size_t)bh * (n_nonsink + 1) * 16;
    const int r = tid >> 4;
    const int c = tid & 15;
    float cov_rc = 0.0f;
    float sum_c = 0.0f;

    // Subsample up to 512 strided tokens (`<= 2` chunks of 256 rows = 32x oversampled for a 16-D eigenvector!):
    const int sample_step = cnt > 512 ? (cnt / 512) : 1;
    const int sample_cnt = min(512, cnt / sample_step);
    for (int base = 0; base < sample_cnt; base += 256) {
        const int chunk = min(256, sample_cnt - base);
        for (int e = tid; e < chunk * 16; e += 256) {
            const int row_i = e >> 4;
            const int d = e & 15;
            const int id = src[(base + row_i) * sample_step];
            smem.rows[row_i][d] = __bfloat162float(fr[(size_t)id * 16 + d]);
        }
        __syncthreads();
        for (int j = 0; j < chunk; ++j) {
            const float vr = smem.rows[j][r];
            const float vc = smem.rows[j][c];
            cov_rc = fmaf(vr, vc, cov_rc);
            if (r == 0) sum_c += vc;
        }
        __syncthreads();
    }

    sCov[tid] = cov_rc;
    if (r == 0) sSum[c] = sum_c;
    __syncthreads();

    if (tid < 16) {
        const float md = sSum[tid] / (float)max(sample_cnt, 1);
        float cv[16], v = 0.0f;
        #pragma unroll
        for (int e = 0; e < 16; ++e) {
            cv[e] = sCov[tid * 16 + e] - md * sSum[e];
            v += cv[e];
        }
        for (int it = 0; it < 16; ++it) {
            float nv = 0.0f;
            #pragma unroll
            for (int e = 0; e < 16; ++e) {
                nv = fmaf(cv[e], __shfl_sync(0xffffu, v, e), nv);
            }
            float nrm = nv * nv;
            #pragma unroll
            for (int o = 1; o < 16; o <<= 1) {
                nrm += __shfl_xor_sync(0xffffu, nrm, o);
            }
            v = nv * rsqrtf(fmaxf(nrm, 1e-30f));
        }
        sV[tid] = v;
    }
    __syncthreads();

    for (int b = tid; b < 1024; b += 256) {
        smem.bins.hist[b] = 0u;
    }
    __syncthreads();

    // Pass 1: score every row once, cache 10-bit bin index in `my_bins[i]` (coalesced 2B write), and build histogram:
    for (int i = tid; i < cnt; i += 256) {
        const int id = src[i];
        const uint4 raw0 = *reinterpret_cast<const uint4*>(fr + (size_t)id * 16);
        const uint4 raw1 = *reinterpret_cast<const uint4*>(fr + (size_t)id * 16 + 8);
        const __nv_bfloat16* fv0 = reinterpret_cast<const __nv_bfloat16*>(&raw0);
        const __nv_bfloat16* fv1 = reinterpret_cast<const __nv_bfloat16*>(&raw1);
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(__bfloat162float(fv0[d]), sV[d], dot);
        #pragma unroll
        for (int d = 0; d < 8; ++d) dot = fmaf(__bfloat162float(fv1[d]), sV[d + 8], dot);
        const uint16_t bin = (uint16_t)min(max(__float2int_rn((dot + 1.0f) * 511.5f), 0), 1023);
        my_bins[i] = bin;
        atomicAdd(&smem.bins.hist[bin], 1u);
    }
    __syncthreads();

    // Parallel single-warp prefix scan across 1024 bins (32 lanes x 32 bins):
    if (tid < 32) {
        const int lane = tid;
        uint32_t loc[32];
        uint32_t lsum = 0u;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint32_t h = smem.bins.hist[lane * 32 + k];
            loc[k] = h;
            lsum += h;
        }
        uint32_t scan = lsum;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const uint32_t up = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off) scan += up;
        }
        const uint32_t chunk_base = scan - lsum;
        // Broadcast which lane crosses `half` (`chunk_base < half && scan >= half`):
        const uint32_t mask = __ballot_sync(0xffffffffu, chunk_base < (uint32_t)half && scan >= (uint32_t)half);
        const int split_lane = mask ? (__ffs(mask) - 1) : 31;
        uint32_t split_bin = 1023u, left_base = 0u, need_left = 0u, split_hist = 0u;
        if (lane == split_lane) {
            uint32_t cur = chunk_base;
            for (int k = 0; k < 32; ++k) {
                const uint32_t h = loc[k];
                if (cur + h >= (uint32_t)half) {
                    split_bin = (uint32_t)(lane * 32 + k);
                    left_base = cur;
                    need_left = (uint32_t)half - cur;
                    split_hist = h;
                    break;
                }
                cur += h;
            }
            sSplit[0] = left_base;
            sSplit[1] = need_left;
            sSplit[2] = 0u;
            sSplit[3] = split_bin;
        }
        split_bin = __shfl_sync(0xffffffffu, split_bin, split_lane);
        left_base = __shfl_sync(0xffffffffu, left_base, split_lane);
        need_left = __shfl_sync(0xffffffffu, need_left, split_lane);
        split_hist = __shfl_sync(0xffffffffu, split_hist, split_lane);
        const uint32_t right_shift = (uint32_t)half + (split_hist - need_left) - (left_base + split_hist);

        uint32_t cur = chunk_base;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            const uint32_t b = (uint32_t)(lane * 32 + k);
            if (b < split_bin) {
                smem.bins.off[b] = cur;
            } else if (b == split_bin) {
                smem.bins.off[b] = 0u;
            } else {
                smem.bins.off[b] = cur + right_shift;
            }
            cur += loc[k];
        }
    }
    __syncthreads();

    // Pass 2: coalesced read of cached `my_bins[i]` + `src[i]` -> scatter to `dst[pos]` (zero scattered `fr` loads!):
    const uint32_t split_bin = sSplit[3];
    const uint32_t left_base = sSplit[0];
    const uint32_t need_left = sSplit[1];
    for (int i = tid; i < cnt; i += 256) {
        const int id = src[i];
        const uint32_t bin = (uint32_t)my_bins[i];
        uint32_t pos;
        if (bin != split_bin) {
            pos = atomicAdd(&smem.bins.off[bin], 1u);
        } else {
            const uint32_t k = atomicAdd(&sSplit[2], 1u);
            pos = (k < need_left) ? (left_base + k) : ((uint32_t)half + (k - need_left));
        }
        dst[pos] = id;
    }
}

__global__ void spark_finalize_ord_kernel(
    const int32_t* __restrict__ perm,
    int32_t* __restrict__ ord,
    int sink_tok, int T, int total_1024)
{
    const int t = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (t >= T) return;
    const int bh = (int)blockIdx.y;
    ord[(size_t)bh * T + t] = (t < sink_tok)
        ? t
        : (sink_tok + perm[(size_t)bh * total_1024 + (t - sink_tok)]);
}

}  // namespace

// Plan dims and slot offsets, in the order sol_attn_plan_names lists them.
extern "C" const char* const sol_attn_plan_names[] = {
    "Tp", "NTB", "NPAD", "NQ",
    "qiP", "qs", "kiP", "ksb", "vTi", "vsc", "kciP", "kcs", "vcT", "thr", "cen8", "cens",
    "idx", "cnt", "oPart", "mPart", "lPart", "statsV", "qmean",
    "vRow", "tokIdx", "tokCnt", "tokRef", "tokHist", "tokBits", "tokTiles", "tokTileCnt",
    "gCen8", "gCens", "gRef", "gBits", "tokPartO", "tokPartM", "tokPartL",
    "skiP", "sksb", "svT", "scratch", "rkiP", "rksb", "rvRow", "stage", "total", nullptr,
};
// Writes the values into out[0..count) and returns count; writes nothing if
// cap < count, so a caller with a fixed buffer can detect a grown Plan.
extern "C" int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok,
                             int64_t* out, int cap) {
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ,
        (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksb, (int64_t)p.vTi,
        (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT, (int64_t)p.thr,
        (int64_t)p.cen8, (int64_t)p.cens, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.oPart,
        (int64_t)p.mPart, (int64_t)p.lPart, (int64_t)p.statsV, (int64_t)p.qmean,
        (int64_t)p.vRow, (int64_t)p.tokIdx, (int64_t)p.tokCnt, (int64_t)p.tokRef, (int64_t)p.tokHist,
        (int64_t)p.tokBits, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt,
        (int64_t)p.gCen8, (int64_t)p.gCens, (int64_t)p.gRef, (int64_t)p.gBits,
        (int64_t)p.tokPartO, (int64_t)p.tokPartM, (int64_t)p.tokPartL,
        (int64_t)p.skiP, (int64_t)p.sksb, (int64_t)p.svT, (int64_t)p.scratch,
        (int64_t)p.rkiP, (int64_t)p.rksb, (int64_t)p.rvRow, (int64_t)p.stage, (int64_t)p.total,
    };
    const int count = (int)(sizeof(v) / sizeof(v[0]));
    if (cap >= count)
        for (int i = 0; i < count; ++i) out[i] = v[i];
    return count;
}

// ---- chunked producer path ----
extern "C" void sol_producer_begin(void* workspace, int batch, int seq_len,
                                   int num_heads, int n_tok, cudaStream_t stream) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const size_t bh = (size_t)batch * num_heads;
    // route reads vcT's pad columns; statsV is an atomicMax accumulator
    cudaMemsetAsync(w + p.vcT, 0, bh * HD * p.NPAD * sizeof(uint16_t), stream);
    cudaMemsetAsync(w + p.statsV, 0, bh * HD * sizeof(float), stream);
}

extern "C" void sol_producer_chunk(
    void* workspace, const void* qkv, const void* fab,
    const void* qw, const void* kw, const void* kmean, const void* vscale,
    const void* blen, float rope_eps, int rot_dim, bool split_half, int t0, int M,
    int batch, int seq_len, int num_heads, int n_tok, cudaStream_t stream,
    void* staging)   // sol_attn_reorder follows: k / V rows go to this buffer (Plan::stage bytes), else null
{
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    char* s = reinterpret_cast<char*>(staging);
    launch_sol_producer(qkv, fab, qw, kw, kmean, vscale,
                        w + p.qiP, w + p.qs,
                        s ? s + p.rkiP : w + p.kiP, s ? s + p.rksb : w + p.ksb,
                        s ? nullptr : w + p.vTi, s ? s + p.rvRow : (n_tok ? w + p.vRow : nullptr),
                        w + p.vcT, w + p.scratch,
                        w + p.cen8, w + p.cens, w + p.qmean, w + p.statsV,
                        blen, rope_eps, rot_dim, split_half, t0, M, seq_len, p.Tp, num_heads,
                        p.NPAD, p.NQ, stream);
}

// Row-order planner: grouping features of the staged keys of blocks [b0, b0 + nblocks) (group_features).
extern "C" void sol_group_features(const void* staging, const void* dir8, const void* dsc, const void* doff,
                                   void* feat, int batch, int seq_len, int num_heads,
                                   int b0, int nblocks, cudaStream_t stream)
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    if (b0 < 0 || nblocks <= 0 || (b0 + nblocks) * BLK > seq_len)
        throw std::runtime_error("sol_group_features: blocks must be whole blocks of the sequence");
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_group_features(s + p.rkiP, s + p.rksb, dir8, dsc, doff, feat, batch * num_heads, p.Tp,
                              b0, nblocks, nblocks * BLK + 1, stream);
    check_launch("sol_group_features");
}

// Row-order planner: the last levels of the grouping tree, in place on perm (group_leaves).
extern "C" void sol_group_leaves(const void* feat, void* perm, int bh, int n, int size, int total,
                                 cudaStream_t stream)
{
    if (bh <= 0 || bh > 65535)   // gridDim.y
        throw std::runtime_error("sol_group_leaves: batch * num_heads must be in [1, 65535], got "
                                 + std::to_string(bh));
    launch_sol_group_leaves(feat, perm, bh, n, size, total, stream);
    check_launch("sol_group_leaves");
}

// The staged raster carriers -> the kernels' carriers and block statistics in `order`, for
// launch_sol_attn_core with the same order; `staging` is free again once this has run.
// kmean / vscale: what the producer quantized with.
extern "C" void sol_attn_reorder(void* workspace, const void* staging, const void* order,
                                 const void* kmean, const void* vscale,
                                 int batch, int seq_len, int num_heads, cudaStream_t stream,
                                 const void* vfac,   // per-chunk V scale / vscale [chunks, B*H, HD], or null
                                 int vfac_rows)      // rows per producer chunk
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    const Plan p(batch, seq_len, seq_len, num_heads, 0);
    char* w = reinterpret_cast<char*>(workspace);
    const char* s = reinterpret_cast<const char*>(staging);
    launch_sol_reorder(w + p.qiP, w + p.qs, s + p.rkiP, s + p.rksb, s + p.rvRow,
                       w + p.kiP, w + p.ksb, w + p.vTi, w + p.vcT, w + p.scratch,
                       w + p.cen8, w + p.cens, w + p.qmean, order, kmean, vscale, vfac, vfac_rows,
                       batch, seq_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ, stream);
    check_launch("sol_attn_reorder");
}

// vscale: the [B*H, HD] f32 scale the producer quantized V with.
// kmean_next / vamax_out ([B*H, HD] f32) receive this step's statistics.
extern "C" void launch_sol_attn_core(
    void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
    const void* blen, int tail,
    int batch, int seq_len, int num_heads,
    float tau, float scale,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end,
    int n_tok, cudaStream_t stream,
    const void* order,   // [B*H, T] int32 row order of the carriers (sol_attn_reorder), or nullptr
    int topk_count)      // >= 0: top-k routing with this many key blocks beyond the sinks
{
    validate_shape(batch, seq_len, seq_len, num_heads);
    validate_token_aug(n_tok);
    const Plan p(batch, seq_len, seq_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = (size_t)batch * num_heads * HD * sizeof(float);
    cudaMemcpyAsync(w + p.vsc, vscale, stats_bytes, cudaMemcpyDeviceToDevice, stream);
    launch_sol_finish(w + p.scratch, w + p.kciP, w + p.kcs, w + p.thr,
                      w + p.cen8, w + p.cens, kmean_next, blen,
                      batch, seq_len, num_heads, p.NTB, p.NPAD, p.NQ,
                      tau, scale_log2, stream);
    run_route_exact(p, w, out,
                    (int64_t)seq_len * num_heads * HD, (int64_t)num_heads * HD, (int64_t)HD,
                    blen, tail, batch, seq_len, seq_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, 0, scale_log2,
                    sol::SOL_BF16, n_tok, stream, order, true, topk_count);
    cudaMemcpyAsync(vamax_out, w + p.statsV, stats_bytes, cudaMemcpyDeviceToDevice, stream);
}

extern "C" void launch_sol_attn_strided(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int key_len, int num_heads, int head_dim, int elem,
    float tau, float scale, const void* key_bias,
    const void* blen, int tail,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end, int q_offset,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int64_t os_b, int64_t os_t, int64_t os_h,
    int n_tok, cudaStream_t stream,
    const void* order,
    int topk_count)
{
    if (head_dim != HD)
        throw std::runtime_error("sol_attn supports head_dim 128, got " + std::to_string(head_dim));
    validate_shape(batch, seq_len, key_len, num_heads);
    validate_token_aug(n_tok);

    const Plan p(batch, seq_len, key_len, num_heads, n_tok);
    char* w = reinterpret_cast<char*>(workspace);
    const float scale_log2 = scale * 1.4426950408889634f;
    launch_sol_preprocess(q, k, v, w + p.qiP, w + p.qs, w + p.kiP, w + p.ksb,
                          w + p.kciP, w + p.kcs, w + p.vcT, w + p.thr,
                          w + p.cen8, w + p.cens, w + p.vsc, w + p.qmean, w + p.scratch,
                          key_bias, blen, order,
                          batch, seq_len, key_len, p.Tp, num_heads, p.NTB, p.NPAD, p.NQ,
                          qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
                          tau, scale_log2, elem, stream);
    launch_sol_vtranspose(v, w + p.vsc, w + p.vTi, n_tok ? w + p.vRow : nullptr, batch, key_len, p.Tp, num_heads,
                          vs_b, vs_t, vs_h, elem, stream, order);
    run_route_exact(p, w, out, os_b, os_t, os_h, blen, tail, batch, seq_len, key_len, num_heads,
                    sink_start, sink_end, sink_q_start, sink_q_end, q_offset, scale_log2, elem, n_tok, stream,
                    order, false, topk_count);
}

extern "C" void launch_sol_attn(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int key_len, int num_heads, int head_dim, int elem,
    float tau, float scale, const void* key_bias,
    const void* blen, int tail,
    int sink_start, int sink_end, int sink_q_start, int sink_q_end, int q_offset,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int n_tok, cudaStream_t stream,
    const void* order,
    int topk_count)
{
    launch_sol_attn_strided(
        q, k, v, out, workspace,
        batch, seq_len, key_len, num_heads, head_dim, elem,
        tau, scale, key_bias, blen, tail,
        sink_start, sink_end, sink_q_start, sink_q_end, q_offset,
        qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
        (int64_t)seq_len * num_heads * HD, (int64_t)num_heads * HD, (int64_t)HD,
        n_tok, stream, order, topk_count);
}

extern "C" size_t spark_attn_workspace_bytes(int batch, int seq_len, int num_heads) {
    validate_shape(batch, seq_len, seq_len, num_heads);
    const SparkReblockPlan sp(batch, seq_len, num_heads, 0);
    return (sp.total + 255u) & ~(size_t)255u;
}

extern "C" void launch_spark_attn_strided(
    const void* q, const void* k, const void* v, void* out, void* workspace,
    int batch, int seq_len, int num_heads, int head_dim, int elem,
    float tau, float scale,
    int sink_blocks,
    int topk_count,
    int enable_reblock,
    int enable_reweight,
    int64_t qs_b, int64_t qs_t, int64_t qs_h,
    int64_t ks_b, int64_t ks_t, int64_t ks_h,
    int64_t vs_b, int64_t vs_t, int64_t vs_h,
    int64_t os_b, int64_t os_t, int64_t os_h,
    cudaStream_t stream)
{
    if (head_dim != HD)
        throw std::runtime_error("spark_attn supports head_dim 128, got " + std::to_string(head_dim));
    validate_shape(batch, seq_len, seq_len, num_heads);

    const int bh = batch * num_heads;
    const int ntb = (seq_len + BLK - 1) / BLK;
    const int clamped_sink = sink_blocks < 0 ? 0 : (sink_blocks > ntb ? ntb : sink_blocks);
    const int sink_tok = clamped_sink * BLK < seq_len ? clamped_sink * BLK : seq_len;
    const SparkReblockPlan sp(batch, seq_len, num_heads, sink_tok);

    if (!enable_reblock && !enable_reweight) {
        launch_sol_attn_strided(
            q, k, v, out, workspace,
            batch, seq_len, seq_len, num_heads, head_dim, elem,
            tau, scale, nullptr, nullptr, 1,
            0, clamped_sink, 0, clamped_sink, 0,
            qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
            os_b, os_t, os_h,
            0, stream, nullptr, topk_count);
        return;
    }

    char* w = reinterpret_cast<char*>(workspace);
    int32_t* ord = reinterpret_cast<int32_t*>(w + sp.ord_off);

    if (!enable_reblock || sp.n_nonsink <= BLK) {
        spark_fill_identity_ord_kernel<<<dim3((seq_len + 255) / 256, bh), 256, 0, stream>>>(ord, seq_len);
    } else {
        float* qk_mean = reinterpret_cast<float*>(w + sp.qk_mean_off);
        float* q_dirs = reinterpret_cast<float*>(w + sp.q_dirs_off);
        __nv_bfloat16* feat = reinterpret_cast<__nv_bfloat16*>(w + sp.feat_off);
        uint16_t* bins_scratch = reinterpret_cast<uint16_t*>(w + sp.bins_off);
        int32_t* perm_a = reinterpret_cast<int32_t*>(w + sp.perm_a_off);
        int32_t* perm_b = reinterpret_cast<int32_t*>(w + sp.perm_b_off);

        cudaMemsetAsync(qk_mean, 0, (size_t)bh * 2 * HD * sizeof(float), stream);
        const int mean_chunks = min(16, (sp.n_nonsink + 63) / 64);
        if (elem == sol::SOL_FP16) {
            spark_accum_qk_mean_kernel<__half><<<dim3(mean_chunks, bh), HD, 0, stream>>>(
                (const __half*)q, (const __half*)k, qk_mean,
                num_heads, sink_tok, seq_len, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
            spark_build_subspace_dirs_kernel<__half><<<dim3(16, bh), HD, 0, stream>>>(
                (const __half*)q, (const __half*)k, qk_mean, q_dirs,
                num_heads, sink_tok, seq_len, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
            spark_extract_features_kernel<__half><<<dim3((sp.total_1024 + 8) / 8, bh), 256, 0, stream>>>(
                (const __half*)q, (const __half*)k, qk_mean, q_dirs, feat, perm_a,
                num_heads, sink_tok, sp.n_nonsink, sp.total_1024, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
        } else {
            spark_accum_qk_mean_kernel<__nv_bfloat16><<<dim3(mean_chunks, bh), HD, 0, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, qk_mean,
                num_heads, sink_tok, seq_len, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
            spark_build_subspace_dirs_kernel<__nv_bfloat16><<<dim3(16, bh), HD, 0, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, qk_mean, q_dirs,
                num_heads, sink_tok, seq_len, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
            spark_extract_features_kernel<__nv_bfloat16><<<dim3((sp.total_1024 + 8) / 8, bh), 256, 0, stream>>>(
                (const __nv_bfloat16*)q, (const __nv_bfloat16*)k, qk_mean, q_dirs, feat, perm_a,
                num_heads, sink_tok, sp.n_nonsink, sp.total_1024, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h);
        }

        int w0 = 1024;
        while (w0 < sp.n_nonsink) w0 <<= 1;
        int32_t* cur_perm = perm_a;
        int32_t* alt_perm = perm_b;
        for (int win = w0; win > 1024; win >>= 1) {
            const int n_win = (sp.n_nonsink + win - 1) / win;
            spark_split_coarse_window_kernel<<<dim3(n_win, bh), 256, 0, stream>>>(
                feat, cur_perm, alt_perm, bins_scratch, sp.n_nonsink, win, sp.total_1024);
            int32_t* tmp = cur_perm;
            cur_perm = alt_perm;
            alt_perm = tmp;
        }
        launch_sol_group_leaves(feat, cur_perm, bh, sp.n_nonsink, 1024, sp.total_1024, stream);
        spark_finalize_ord_kernel<<<dim3((seq_len + 255) / 256, bh), 256, 0, stream>>>(
            cur_perm, ord, sink_tok, seq_len, sp.total_1024);
    }
    check_launch("spark_reblock");

    const int tail = enable_reweight ? 2 : 1;
    launch_sol_attn_strided(
        q, k, v, out, workspace,
        batch, seq_len, seq_len, num_heads, head_dim, elem,
        tau, scale, nullptr, nullptr, tail,
        0, clamped_sink, 0, clamped_sink, 0,
        qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h,
        os_b, os_t, os_h,
        0, stream, ord, topk_count);
}
