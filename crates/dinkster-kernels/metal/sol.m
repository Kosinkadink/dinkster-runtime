// Metal launchers for Sol-Attn and Spark-Attn block-sparse attention (`sol.metal`; CUDA:
// cuda/ck/sage_attention/sol_attn.cu). Stages run in the CUDA order over one caller-allocated
// workspace: preprocess -> vtranspose -> route -> exact (q/k/v entry), or the chunked producer ->
// finish -> route -> exact. Route and exact run in passes of `CQ` query blocks so the routed
// lists and the unrouted-block bitmaps stay O(S): a pass holds CQ * NTB list entries per
// (batch, head) with CQ * NTB <= SOL_IDX_BUDGET (or CQ = 64 when one 64-block group of rows
// already exceeds it), where the CUDA plan holds NQ * NTB.
//
// Token routing (`n_tok` > 0) has no Metal implementation: no caller passes it, and the entry
// points stop the process with a message when it is requested, as they do for shapes the CUDA
// launchers reject.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dk_kernels_launch.h"

#define SOL_HD 128
#define SOL_BLK 64
#define SOL_IDX_BUDGET 16384

// Mirrors `SolParams` in sol.metal field for field.
typedef struct {
    int64_t qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h;
    int32_t B, T, Tk, Tp, H, NTB, NPAD, NQ;
    int32_t q0, q1, CQ, W;
    int32_t sink_s, sink_e, sink_qs, sink_qe, diag_lo, diag_span;
    int32_t tail, scores_only, topk, is_f16;
    int32_t has_blen, has_ord, has_qord, has_bias;
    int32_t has_sum, has_vamax, n_nonsink, total_1024;
    int32_t win, sink_tok, chunks, rot;
    int32_t split_half, t0, M, has_vti;
    int32_t has_vrow, pad0;
    float tau, scale_log2, rope_eps, pad1;
} SolParams;

typedef struct {
    uint64_t n;
    uint32_t value;
    uint32_t pad;
} SolFillParams;

static void sol_fail(const char* msg) {
    fprintf(stderr, "dinkster-kernels: sol_attn: %s\n", msg);
    abort();
}

// ---------------------------------------------------------------------------------------------
// Workspace plan
// ---------------------------------------------------------------------------------------------

// Slot offsets in the order (and with the names) of the CUDA plan. Token-routing slots are
// empty; idx and tokBits hold one pass of CQ query blocks.
typedef struct {
    int Tp, NTB, NPAD, NQ, CQ, W;
    size_t qiP, qs, kiP, ksb, vTi, vsc, kciP, kcs, vcT, thr, cen8, cens;
    size_t idx, cnt, oPart, mPart, lPart, statsV, qmean, vRow, tokIdx, tokCnt, tokRef, tokHist, tokBits;
    size_t tokTiles, tokTileCnt, gCen8, gCens, gRef, gBits;
    size_t tokPartO, tokPartM, tokPartL, skiP, sksb, svT, scratch;
    size_t total;
    size_t rkiP, rksb, rvRow, stage;
} SolPlan;

// Slots start on 128-byte lines.
static size_t sol_align(size_t n) { return (n + 127u) & ~(size_t)127u; }

static size_t sol_take(size_t* o, size_t bytes) {
    const size_t s = *o;
    *o = sol_align(*o + bytes);
    return s;
}

static void sol_validate_shape(int batch, int seq_len, int key_len, int num_heads) {
    if (batch <= 0 || seq_len <= 0 || key_len <= 0 || num_heads <= 0) {
        sol_fail("batch, the query and key lengths and num_heads must be positive");
    }
    const int longest = seq_len > key_len ? seq_len : key_len;
    if ((longest + SOL_BLK - 1) / SOL_BLK > 65535) {
        sol_fail("sequence too long for 16-bit block ids");
    }
    if ((int64_t)batch * num_heads > 65535) {
        sol_fail("batch * num_heads exceeds 65535");
    }
}

static void sol_validate_token_aug(int n_tok) {
    if (n_tok != 0) {
        sol_fail("token routing (token_aug > 0) has no Metal implementation");
    }
}

static void sol_plan(SolPlan* p, int B, int T, int Tk, int H) {
    p->NTB = (Tk + SOL_BLK - 1) / SOL_BLK;
    p->Tp = p->NTB * SOL_BLK;
    p->NPAD = ((p->NTB + 63) / 64) * 64;
    p->NQ = (T + SOL_BLK - 1) / SOL_BLK;
    p->W = (p->NTB + 31) / 32;
    int cq = (SOL_IDX_BUDGET / p->NTB) & ~63;
    if (cq < 64) {
        cq = 64;
    }
    p->CQ = cq < p->NQ ? cq : p->NQ;
    const size_t bh = (size_t)B * H, tok = (size_t)B * T * H, HD = SOL_HD;
    const size_t Tp = (size_t)p->Tp, NPAD = (size_t)p->NPAD, NQ = (size_t)p->NQ, CQ = (size_t)p->CQ;
    size_t o = 0;
    p->qiP = sol_take(&o, tok * HD);
    p->qs = sol_take(&o, tok * 4);
    p->kiP = sol_take(&o, bh * Tp * HD);
    p->ksb = sol_take(&o, bh * Tp * 8);
    p->vTi = sol_take(&o, bh * HD * Tp);
    p->vsc = sol_take(&o, bh * HD * 4);
    p->kciP = sol_take(&o, bh * NPAD * HD);
    p->kcs = sol_take(&o, bh * NPAD * 4);
    p->vcT = sol_take(&o, bh * HD * NPAD * 2);
    p->thr = sol_take(&o, bh * NQ * 4);
    p->idx = sol_take(&o, bh * CQ * (size_t)p->NTB * 2);
    p->cnt = sol_take(&o, bh * NQ * 4);
    p->cen8 = sol_take(&o, bh * NQ * HD);
    p->cens = sol_take(&o, bh * NQ * 4);
    p->oPart = sol_take(&o, bh * NQ * HD * 2);
    p->mPart = sol_take(&o, bh * NQ * 4);
    p->lPart = sol_take(&o, bh * NQ * 4);
    p->statsV = sol_take(&o, bh * HD * 4);
    p->qmean = sol_take(&o, bh * NQ * HD * 4);
    p->vRow = sol_take(&o, 0);
    p->tokRef = sol_take(&o, 0);
    p->tokBits = sol_take(&o, bh * CQ * (size_t)p->W * 4);
    p->gCen8 = sol_take(&o, 0);
    p->gCens = sol_take(&o, 0);
    p->gRef = sol_take(&o, 0);
    p->gBits = sol_take(&o, 0);
    p->tokIdx = sol_take(&o, 0);
    p->tokCnt = sol_take(&o, 0);
    p->tokHist = sol_take(&o, 0);
    p->tokTiles = sol_take(&o, 0);
    p->tokTileCnt = sol_take(&o, 0);
    p->tokPartO = sol_take(&o, 0);
    p->tokPartM = sol_take(&o, 0);
    p->tokPartL = sol_take(&o, 0);
    p->skiP = sol_take(&o, bh * NPAD * HD);
    p->sksb = sol_take(&o, bh * NPAD * 8);
    p->svT = sol_take(&o, bh * HD * NPAD);
    // pooled K block means (sums on the producer path), kmean, kcvar, the mean query
    p->scratch = sol_take(&o, (bh * NPAD * HD + 3 * bh * HD) * 4);
    p->total = o;
    o = 0;
    p->rkiP = sol_take(&o, bh * Tp * HD);
    p->rksb = sol_take(&o, bh * Tp * 8);
    p->rvRow = sol_take(&o, bh * Tp * HD);
    p->stage = o;
}

// Plan dims and slot offsets in the order of the CUDA `sol_attn_plan_names`; returns the count
// (47) and writes nothing when cap is smaller. The last two values are the staging and total
// workspace bytes.
int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok, int64_t* out, int cap) {
    sol_validate_shape(batch, seq_len, key_len, num_heads);
    sol_validate_token_aug(n_tok);
    SolPlan p;
    sol_plan(&p, batch, seq_len, key_len, num_heads);
    const int64_t v[] = {
        p.Tp, p.NTB, p.NPAD, p.NQ, (int64_t)p.qiP, (int64_t)p.qs, (int64_t)p.kiP, (int64_t)p.ksb, (int64_t)p.vTi,
        (int64_t)p.vsc, (int64_t)p.kciP, (int64_t)p.kcs, (int64_t)p.vcT, (int64_t)p.thr, (int64_t)p.cen8,
        (int64_t)p.cens, (int64_t)p.idx, (int64_t)p.cnt, (int64_t)p.oPart, (int64_t)p.mPart, (int64_t)p.lPart,
        (int64_t)p.statsV, (int64_t)p.qmean, (int64_t)p.vRow, (int64_t)p.tokIdx, (int64_t)p.tokCnt, (int64_t)p.tokRef,
        (int64_t)p.tokHist, (int64_t)p.tokBits, (int64_t)p.tokTiles, (int64_t)p.tokTileCnt, (int64_t)p.gCen8,
        (int64_t)p.gCens, (int64_t)p.gRef, (int64_t)p.gBits, (int64_t)p.tokPartO, (int64_t)p.tokPartM,
        (int64_t)p.tokPartL, (int64_t)p.skiP, (int64_t)p.sksb, (int64_t)p.svT, (int64_t)p.scratch, (int64_t)p.rkiP,
        (int64_t)p.rksb, (int64_t)p.rvRow, (int64_t)p.stage, (int64_t)p.total,
    };
    const int count = (int)(sizeof(v) / sizeof(v[0]));
    if (out != NULL && cap >= count) {
        for (int i = 0; i < count; ++i) {
            out[i] = v[i];
        }
    }
    return count;
}

// ---------------------------------------------------------------------------------------------
// Launch helpers
// ---------------------------------------------------------------------------------------------

static void sol_base(SolParams* sp, const SolPlan* pl, int B, int T, int Tk, int H) {
    memset(sp, 0, sizeof(*sp));
    sp->B = B;
    sp->T = T;
    sp->Tk = Tk;
    sp->Tp = pl->Tp;
    sp->H = H;
    sp->NTB = pl->NTB;
    sp->NPAD = pl->NPAD;
    sp->NQ = pl->NQ;
    sp->CQ = pl->CQ;
    sp->W = pl->W;
}

static void sol_launch(const char* fn, void* stream, const void* const* ptrs, int count, const SolParams* sp,
                       int gx, int gy, int threads) {
    if (gx <= 0 || gy <= 0) {
        return;
    }
    dk_k_launch(fn, stream, ptrs, count, sp, sizeof(*sp), MTLSizeMake((NSUInteger)gx, (NSUInteger)gy, 1),
                MTLSizeMake((NSUInteger)threads, 1, 1), 0);
}

static void sol_fill(void* dst, size_t bytes, uint32_t value, void* stream) {
    SolFillParams p = {bytes / 4, value, 0};
    const void* ptrs[1] = {dst};
    dk_k_linear("dk_sol_fill_u32", stream, ptrs, 1, &p, sizeof(p), p.n);
}

static void sol_copy(const void* src, void* dst, size_t bytes, void* stream) {
    SolFillParams p = {bytes / 4, 0, 0};
    const void* ptrs[2] = {src, dst};
    dk_k_linear("dk_sol_copy_u32", stream, ptrs, 2, &p, sizeof(p), p.n);
}

// Scratch carve-up: pooled K block means, kmean, kcvar, the mean query.
static float* sol_scr_kc(char* w, const SolPlan* p) { return (float*)(w + p->scratch); }
static float* sol_scr_kmean(char* w, const SolPlan* p, size_t bh) {
    return sol_scr_kc(w, p) + bh * (size_t)p->NPAD * SOL_HD;
}
static float* sol_scr_kcvar(char* w, const SolPlan* p, size_t bh) { return sol_scr_kmean(w, p, bh) + bh * SOL_HD; }
static float* sol_scr_anchor(char* w, const SolPlan* p, size_t bh) { return sol_scr_kcvar(w, p, bh) + bh * SOL_HD; }

// ---------------------------------------------------------------------------------------------
// Route + exact over a populated workspace
// ---------------------------------------------------------------------------------------------

static void sol_run_route_exact(const SolPlan* pl, char* w, void* out, int64_t os_b, int64_t os_t, int64_t os_h,
                                const void* blen, int tail, int B, int T, int Tk, int H, int sink_start, int sink_end,
                                int sink_q_start, int sink_q_end, int q_offset, float scale_log2, int is_f16,
                                void* stream, const void* ord, bool q_raster, int topk_count) {
    if (tail < 0 || tail > 2) {
        sol_fail("tail must be 0, 1 or 2");
    }
    if (ord != NULL && (blen != NULL || Tk != T)) {
        sol_fail("a row order takes no block_len or longer k");
    }
    const bool summary = tail == 2;
    if (summary && ord == NULL) {
        sol_fail("the per-row tail (tail 2) needs a row order");
    }
    const size_t bh = (size_t)B * H;
    SolParams sp;
    sol_base(&sp, pl, B, T, Tk, H);
    sp.os_b = os_b;
    sp.os_t = os_t;
    sp.os_h = os_h;
    sp.scale_log2 = scale_log2;
    sp.is_f16 = is_f16;
    sp.tail = tail;
    sp.has_blen = blen != NULL;
    sp.has_ord = ord != NULL;
    sp.has_qord = ord != NULL && q_raster;
    sp.has_sum = summary;
    sp.sink_s = sink_start;
    sp.sink_e = sink_end;
    sp.sink_qs = sink_q_start;
    sp.sink_qe = sink_q_end;
    sp.topk = topk_count;
    // always-exact band relative to the query block: the key blocks holding its own tokens and the
    // 64 tokens on either side; under a row order only its own block
    sp.diag_lo = ord != NULL ? 0 : q_offset / SOL_BLK - 1;
    sp.diag_span = ord != NULL ? 0 : 2 + (q_offset % SOL_BLK != 0);
    if (summary) {
        const void* ap[2] = {w + pl->qmean, sol_scr_anchor(w, pl, bh)};
        sol_launch("dk_sol_prep_anchor", stream, ap, 2, &sp, (int)bh, 1, SOL_HD);
        const void* sm[7] = {w + pl->kiP, w + pl->ksb, w + pl->vTi, sol_scr_anchor(w, pl, bh),
                             w + pl->skiP, w + pl->sksb, w + pl->svT};
        sol_launch("dk_sol_prep_summary", stream, sm, 7, &sp, pl->NPAD, (int)bh, SOL_HD);
    }
    for (int q0 = 0; q0 < pl->NQ; q0 += pl->CQ) {
        sp.q0 = q0;
        sp.q1 = q0 + pl->CQ < pl->NQ ? q0 + pl->CQ : pl->NQ;
        const int nq = sp.q1 - q0;
        const void* rp[14] = {w + pl->cen8, w + pl->cens, w + pl->kciP, w + pl->kcs, w + pl->vcT, w + pl->vsc,
                              w + pl->thr,  w + pl->idx,  w + pl->cnt,  w + pl->oPart, w + pl->mPart, w + pl->lPart,
                              summary ? w + pl->tokBits : NULL, blen};
        if (topk_count >= 0) {
            sp.scores_only = 1;
            sol_launch("dk_sol_route", stream, rp, 14, &sp, (nq + SOL_BLK - 1) / SOL_BLK, (int)bh, 256);
            const void* tp[2] = {w + pl->idx, w + pl->thr};
            sol_launch("dk_sol_topk_threshold", stream, tp, 2, &sp, nq, (int)bh, 256);
            sp.scores_only = 0;
        }
        sol_launch("dk_sol_route", stream, rp, 14, &sp, (nq + SOL_BLK - 1) / SOL_BLK, (int)bh, 256);
        const void* ep[18] = {w + pl->qiP,  w + pl->qs,    w + pl->kiP,   w + pl->ksb,   w + pl->vTi,
                              w + pl->vsc,  w + pl->idx,   w + pl->cnt,   w + pl->oPart, w + pl->mPart,
                              w + pl->lPart, out,          ord,           q_raster ? ord : NULL,
                              summary ? w + pl->skiP : NULL, summary ? w + pl->sksb : NULL,
                              summary ? w + pl->svT : NULL, summary ? w + pl->tokBits : NULL};
        sol_launch("dk_sol_exact", stream, ep, 18, &sp, nq, (int)bh, 256);
    }
}

// ---------------------------------------------------------------------------------------------
// q / k / v entry points
// ---------------------------------------------------------------------------------------------

void launch_sol_attn_strided(const void* q, const void* k, const void* v, void* out, void* workspace, int batch,
                             int seq_len, int key_len, int num_heads, int head_dim, int elem, float tau, float scale,
                             const void* key_bias, const void* blen, int tail, int sink_start, int sink_end,
                             int sink_q_start, int sink_q_end, int q_offset, int64_t qs_b, int64_t qs_t, int64_t qs_h,
                             int64_t ks_b, int64_t ks_t, int64_t ks_h, int64_t vs_b, int64_t vs_t, int64_t vs_h,
                             int64_t os_b, int64_t os_t, int64_t os_h, int n_tok, void* stream, const void* order,
                             int topk_count) {
    if (head_dim != SOL_HD) {
        sol_fail("head_dim must be 128");
    }
    sol_validate_shape(batch, seq_len, key_len, num_heads);
    sol_validate_token_aug(n_tok);
    SolPlan pl;
    sol_plan(&pl, batch, seq_len, key_len, num_heads);
    char* w = (char*)workspace;
    const size_t bh = (size_t)batch * num_heads;
    const float scale_log2 = scale * 1.4426950408889634f;
    const int is_f16 = elem == 1;

    SolParams sp;
    sol_base(&sp, &pl, batch, seq_len, key_len, num_heads);
    sp.qs_b = qs_b;
    sp.qs_t = qs_t;
    sp.qs_h = qs_h;
    sp.ks_b = ks_b;
    sp.ks_t = ks_t;
    sp.ks_h = ks_h;
    sp.vs_b = vs_b;
    sp.vs_t = vs_t;
    sp.vs_h = vs_h;
    sp.is_f16 = is_f16;
    sp.has_blen = blen != NULL;
    sp.has_ord = order != NULL;
    sp.has_bias = key_bias != NULL;
    sp.has_vamax = 1;
    sp.tau = tau;
    sp.scale_log2 = scale_log2;
    float* kc = sol_scr_kc(w, &pl);
    float* kmean = sol_scr_kmean(w, &pl, bh);
    float* kcvar = sol_scr_kcvar(w, &pl, bh);

    // pass 1 accumulates V's |max| into vsc
    sol_fill(w + pl.vsc, bh * SOL_HD * 4, 0, stream);
    const void* p1[7] = {k, v, kc, w + pl.vcT, w + pl.vsc, blen, order};
    sol_launch("dk_sol_prep_reduce_kv", stream, p1, 7, &sp, pl.NPAD, (int)bh, SOL_HD);
    const void* p2[5] = {kc, kmean, w + pl.vsc, w + pl.vsc, kcvar};
    sol_launch("dk_sol_prep_pooled_stats", stream, p2, 5, &sp, (int)bh, 1, SOL_HD);
    const void* p3[4] = {kc, kmean, w + pl.kciP, w + pl.kcs};
    sol_launch("dk_sol_prep_pooled_quant", stream, p3, 4, &sp, pl.NPAD, (int)bh, SOL_HD);
    const void* p4[10] = {q, kcvar, w + pl.qiP, w + pl.qs, w + pl.thr, w + pl.cen8, w + pl.cens, w + pl.qmean,
                          blen, order};
    sol_launch("dk_sol_prep_q", stream, p4, 10, &sp, pl.NQ, (int)bh, SOL_HD);
    const void* p5[7] = {k, kmean, w + pl.kiP, w + pl.ksb, key_bias, blen, order};
    sol_launch("dk_sol_prep_k", stream, p5, 7, &sp, pl.NTB, (int)bh, SOL_HD);
    const void* p6[4] = {v, w + pl.vsc, w + pl.vTi, order};
    sol_launch("dk_sol_vtranspose", stream, p6, 4, &sp, pl.NTB, (int)bh, SOL_HD);

    sol_run_route_exact(&pl, w, out, os_b, os_t, os_h, blen, tail, batch, seq_len, key_len, num_heads, sink_start,
                        sink_end, sink_q_start, sink_q_end, q_offset, scale_log2, is_f16, stream, order, false,
                        topk_count);
}

void launch_sol_attn(const void* q, const void* k, const void* v, void* out, void* workspace, int batch, int seq_len,
                     int key_len, int num_heads, int head_dim, int elem, float tau, float scale, const void* key_bias,
                     const void* blen, int tail, int sink_start, int sink_end, int sink_q_start, int sink_q_end,
                     int q_offset, int64_t qs_b, int64_t qs_t, int64_t qs_h, int64_t ks_b, int64_t ks_t,
                     int64_t ks_h, int64_t vs_b, int64_t vs_t, int64_t vs_h, int n_tok, void* stream,
                     const void* order, int topk_count) {
    launch_sol_attn_strided(q, k, v, out, workspace, batch, seq_len, key_len, num_heads, head_dim, elem, tau, scale,
                            key_bias, blen, tail, sink_start, sink_end, sink_q_start, sink_q_end, q_offset, qs_b,
                            qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, (int64_t)seq_len * num_heads * SOL_HD,
                            (int64_t)num_heads * SOL_HD, SOL_HD, n_tok, stream, order, topk_count);
}

// ---------------------------------------------------------------------------------------------
// Chunked producer path (fused qkv rows, B = 1)
// ---------------------------------------------------------------------------------------------

void sol_producer_begin(void* workspace, int batch, int seq_len, int num_heads, int n_tok, void* stream) {
    sol_validate_shape(batch, seq_len, seq_len, num_heads);
    sol_validate_token_aug(n_tok);
    SolPlan pl;
    sol_plan(&pl, batch, seq_len, seq_len, num_heads);
    char* w = (char*)workspace;
    const size_t bh = (size_t)batch * num_heads;
    // route reads vcT's pad columns; statsV is a max accumulator
    sol_fill(w + pl.vcT, bh * SOL_HD * pl.NPAD * 2, 0, stream);
    sol_fill(w + pl.statsV, bh * SOL_HD * 4, 0, stream);
}

void sol_producer_chunk(void* workspace, const void* qkv, const void* fab, const void* qw, const void* kw,
                        const void* kmean, const void* vscale, const void* blen, float rope_eps, int rot_dim,
                        bool split_half, int t0, int M, int batch, int seq_len, int num_heads, int n_tok, void* stream,
                        void* staging) {
    sol_validate_token_aug(n_tok);
    SolPlan pl;
    sol_plan(&pl, batch, seq_len, seq_len, num_heads);
    char* w = (char*)workspace;
    char* s = (char*)staging;
    SolParams sp;
    sol_base(&sp, &pl, batch, seq_len, seq_len, num_heads);
    sp.has_blen = blen != NULL;
    sp.has_vti = s == NULL;
    sp.has_vrow = s != NULL;
    sp.rope_eps = rope_eps;
    sp.rot = rot_dim;
    sp.split_half = split_half;
    sp.t0 = t0;
    sp.M = M;
    const void* ptrs[19] = {qkv,
                            fab,
                            qw,
                            kw,
                            kmean,
                            vscale,
                            w + pl.qiP,
                            w + pl.qs,
                            s != NULL ? s + pl.rkiP : w + pl.kiP,
                            s != NULL ? s + pl.rksb : w + pl.ksb,
                            s != NULL ? NULL : w + pl.vTi,
                            s != NULL ? s + pl.rvRow : NULL,
                            w + pl.vcT,
                            sol_scr_kc(w, &pl),
                            w + pl.cen8,
                            w + pl.cens,
                            w + pl.qmean,
                            w + pl.statsV,
                            blen};
    sol_launch("dk_sol_producer", stream, ptrs, 19, &sp, (M + SOL_BLK - 1) / SOL_BLK, num_heads, SOL_HD);
}

void launch_sol_attn_core(void* workspace, void* out, const void* vscale, void* kmean_next, void* vamax_out,
                          const void* blen, int tail, int batch, int seq_len, int num_heads, float tau, float scale,
                          int sink_start, int sink_end, int sink_q_start, int sink_q_end, int n_tok, void* stream,
                          const void* order, int topk_count) {
    sol_validate_shape(batch, seq_len, seq_len, num_heads);
    sol_validate_token_aug(n_tok);
    SolPlan pl;
    sol_plan(&pl, batch, seq_len, seq_len, num_heads);
    char* w = (char*)workspace;
    const size_t bh = (size_t)batch * num_heads;
    const float scale_log2 = scale * 1.4426950408889634f;
    const size_t stats_bytes = bh * SOL_HD * 4;
    sol_copy(vscale, w + pl.vsc, stats_bytes, stream);

    SolParams sp;
    sol_base(&sp, &pl, batch, seq_len, seq_len, num_heads);
    sp.has_blen = blen != NULL;
    sp.tau = tau;
    sp.scale_log2 = scale_log2;
    float* kc = sol_scr_kc(w, &pl);
    float* kmean = sol_scr_kmean(w, &pl, bh);
    float* kcvar = sol_scr_kcvar(w, &pl, bh);
    const void* f1[3] = {kc, kmean_next, blen};
    sol_launch("dk_sol_sums_to_means", stream, f1, 3, &sp, (int)bh, 1, SOL_HD);
    const void* f2[5] = {kc, kmean, NULL, NULL, kcvar};
    sol_launch("dk_sol_prep_pooled_stats", stream, f2, 5, &sp, (int)bh, 1, SOL_HD);
    const void* f3[4] = {kc, kmean, w + pl.kciP, w + pl.kcs};
    sol_launch("dk_sol_prep_pooled_quant", stream, f3, 4, &sp, pl.NPAD, (int)bh, SOL_HD);
    const void* f4[4] = {w + pl.cen8, w + pl.cens, kcvar, w + pl.thr};
    sol_launch("dk_sol_thr_from_cen", stream, f4, 4, &sp, pl.NQ, (int)bh, SOL_HD);

    sol_run_route_exact(&pl, w, out, (int64_t)seq_len * num_heads * SOL_HD, (int64_t)num_heads * SOL_HD, SOL_HD,
                        blen, tail, batch, seq_len, seq_len, num_heads, sink_start, sink_end, sink_q_start,
                        sink_q_end, 0, scale_log2, 0, stream, order, true, topk_count);
    sol_copy(w + pl.statsV, vamax_out, stats_bytes, stream);
}

// ---------------------------------------------------------------------------------------------
// Spark-Attn: Spark-Reblock row order + Spark-Reweight summary tail over the Sol pipeline
// ---------------------------------------------------------------------------------------------

typedef struct {
    int n_nonsink, total_1024;
    size_t qk_mean, q_dirs, feat, bins, perm_a, perm_b, temp_total, ord, total;
} SparkPlan;

// The reblock temporaries share the workspace with the Sol carriers (they are dead before
// preprocess starts); the row order follows both.
static void spark_plan(SparkPlan* sp, int B, int T, int H, int sink_tok) {
    SolPlan sol;
    sol_plan(&sol, B, T, T, H);
    const size_t bh = (size_t)B * H;
    sp->n_nonsink = T > sink_tok ? T - sink_tok : 0;
    sp->total_1024 = sp->n_nonsink > 0 ? ((sp->n_nonsink + 1023) / 1024) * 1024 : 1024;
    size_t o = 0;
    sp->qk_mean = sol_take(&o, bh * 2 * SOL_HD * 4);
    sp->q_dirs = sol_take(&o, bh * 16 * SOL_HD * 4);
    sp->feat = sol_take(&o, bh * (size_t)(sp->n_nonsink + 1) * 16 * 2);
    sp->bins = sol_take(&o, bh * (size_t)sp->total_1024 * 2);
    sp->perm_a = sol_take(&o, bh * (size_t)sp->total_1024 * 4);
    sp->perm_b = sol_take(&o, bh * (size_t)sp->total_1024 * 4);
    sp->temp_total = o;
    sp->ord = sol_align(sol.total > sp->temp_total ? sol.total : sp->temp_total);
    sp->total = sol_align(sp->ord + bh * (size_t)T * 4);
}

size_t spark_attn_workspace_bytes(int batch, int seq_len, int num_heads) {
    sol_validate_shape(batch, seq_len, seq_len, num_heads);
    SparkPlan sp;
    spark_plan(&sp, batch, seq_len, num_heads, 0);
    return (sp.total + 255u) & ~(size_t)255u;
}

void launch_spark_attn_strided(const void* q, const void* k, const void* v, void* out, void* workspace, int batch,
                               int seq_len, int num_heads, int head_dim, int elem, float tau, float scale,
                               int sink_blocks, int topk_count, int enable_reblock, int enable_reweight, int64_t qs_b,
                               int64_t qs_t, int64_t qs_h, int64_t ks_b, int64_t ks_t, int64_t ks_h, int64_t vs_b,
                               int64_t vs_t, int64_t vs_h, int64_t os_b, int64_t os_t, int64_t os_h, void* stream) {
    if (head_dim != SOL_HD) {
        sol_fail("spark_attn supports head_dim 128 only");
    }
    sol_validate_shape(batch, seq_len, seq_len, num_heads);
    const int bh = batch * num_heads;
    const int ntb = (seq_len + SOL_BLK - 1) / SOL_BLK;
    const int clamped_sink = sink_blocks < 0 ? 0 : (sink_blocks > ntb ? ntb : sink_blocks);
    const int sink_tok = clamped_sink * SOL_BLK < seq_len ? clamped_sink * SOL_BLK : seq_len;
    SparkPlan sp;
    spark_plan(&sp, batch, seq_len, num_heads, sink_tok);

    if (!enable_reblock && !enable_reweight) {
        launch_sol_attn_strided(q, k, v, out, workspace, batch, seq_len, seq_len, num_heads, head_dim, elem, tau, scale,
                                NULL, NULL, 1, 0, clamped_sink, 0, clamped_sink, 0, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h,
                                vs_b, vs_t, vs_h, os_b, os_t, os_h, 0, stream, NULL, topk_count);
        return;
    }

    char* w = (char*)workspace;
    int32_t* ord = (int32_t*)(w + sp.ord);
    SolParams p;
    memset(&p, 0, sizeof(p));
    p.T = seq_len;
    p.H = num_heads;
    p.qs_b = qs_b;
    p.qs_t = qs_t;
    p.qs_h = qs_h;
    p.ks_b = ks_b;
    p.ks_t = ks_t;
    p.ks_h = ks_h;
    p.is_f16 = elem == 1;
    p.sink_tok = sink_tok;
    p.n_nonsink = sp.n_nonsink;
    p.total_1024 = sp.total_1024;

    if (!enable_reblock || sp.n_nonsink <= SOL_BLK) {
        const void* ip[1] = {ord};
        sol_launch("dk_spark_fill_identity_ord", stream, ip, 1, &p, (seq_len + 255) / 256, bh, 256);
    } else {
        void* qk_mean = w + sp.qk_mean;
        void* q_dirs = w + sp.q_dirs;
        void* feat = w + sp.feat;
        void* bins = w + sp.bins;
        void* perm_a = w + sp.perm_a;
        void* perm_b = w + sp.perm_b;
        p.chunks = (sp.n_nonsink + 63) / 64 < 16 ? (sp.n_nonsink + 63) / 64 : 16;
        const void* mp[3] = {q, k, qk_mean};
        sol_launch("dk_spark_qk_mean", stream, mp, 3, &p, bh, 1, 1024);
        const void* dp[4] = {q, k, qk_mean, q_dirs};
        sol_launch("dk_spark_subspace_dirs", stream, dp, 4, &p, 16, bh, SOL_HD);
        const void* fp[6] = {q, k, qk_mean, q_dirs, feat, perm_a};
        sol_launch("dk_spark_extract_features", stream, fp, 6, &p, (sp.total_1024 + 8) / 8, bh, 256);

        int w0 = 1024;
        while (w0 < sp.n_nonsink) {
            w0 <<= 1;
        }
        void* cur = perm_a;
        void* alt = perm_b;
        for (int win = w0; win > 1024; win >>= 1) {
            p.win = win;
            const void* cp[4] = {feat, cur, alt, bins};
            sol_launch("dk_spark_split_coarse", stream, cp, 4, &p, (sp.n_nonsink + win - 1) / win, bh, 256);
            void* tmp = cur;
            cur = alt;
            alt = tmp;
        }
        const void* lp[2] = {feat, cur};
        sol_launch("dk_sol_group_leaves", stream, lp, 2, &p, sp.total_1024 / 1024, bh, 512);
        const void* op[2] = {cur, ord};
        sol_launch("dk_spark_finalize_ord", stream, op, 2, &p, (seq_len + 255) / 256, bh, 256);
    }

    const int tail = enable_reweight ? 2 : 1;
    launch_sol_attn_strided(q, k, v, out, workspace, batch, seq_len, seq_len, num_heads, head_dim, elem, tau, scale,
                            NULL, NULL, tail, 0, clamped_sink, 0, clamped_sink, 0, qs_b, qs_t, qs_h, ks_b, ks_t, ks_h,
                            vs_b, vs_t, vs_h, os_b, os_t, os_h, 0, stream, ord, topk_count);
}
