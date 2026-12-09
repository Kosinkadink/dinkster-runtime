// Sol-Attn and Spark-Attn block-sparse attention (CUDA: cuda/ck/sage_attention/sol_attn*.cu and
// sol_layout.cuh). The workspace carriers keep the CUDA byte layouts:
//   qiP  [B,T,H,128] int8 (perm_d)              qs   [B,T,H] f32
//   kiP  [B*H,Tp,128] int8 (perm_key + perm_d)  ksb  [B*H,Tp] float2 (scale, log2 bias)
//   vTi  [B*H][block][128][64] int8 (key axis perm_d)                vsc  [B*H,128] f32
//   kciP [B*H,NPAD,128] int8 (perm_d)           kcs  [B*H,NPAD] f32
//   vcT  [B*H,128,NPAD] bf16 (pooled V sums)    thr  [B*H,NQ] f32
//   cen8 [B*H,NQ,128] int8 (perm_d)             cens [B*H,NQ] f32
// Route and exact run over passes of CQ query blocks, so the routed lists (idx) and the
// unrouted-block bitmaps hold [B*H, CQ, ...] rather than one row per query block of the whole
// sequence. Every integer product (int8 Q.K, u8 P . int8 V) runs on FP32 simdgroup matrices,
// where it is exact (|sum| < 2^24), so the scores, the routing decisions and the softmax state
// are the CUDA kernels' to the last bit of their FP32 epilogues; no `bfloat` matrices are used.

constant constexpr int SOL_HD = 128;
constant constexpr int SOL_BLK = 64;
constant constexpr float SOL_NEG = -3.0e38f;   // finite, so NEG - NEG == 0
constant constexpr int SOL_LDT = 130;          // 16-bit staged tile row stride (65 words: no bank conflicts)
constant constexpr int SOL_LDKT = 68;          // transposed int8 K tile [d][key] row stride
constant constexpr int SOL_LDV8 = 132;         // int8 V tile [key][channel] row stride
constant constexpr int SOL_LDV16 = 130;        // bf16 pooled V tile [key][channel] row stride

// Mirrors `SolParams` in sol.m field for field; each kernel reads the fields it needs.
struct SolParams {
    long qs_b, qs_t, qs_h, ks_b, ks_t, ks_h, vs_b, vs_t, vs_h, os_b, os_t, os_h;
    int B, T, Tk, Tp, H, NTB, NPAD, NQ;
    int q0, q1, CQ, W;
    int sink_s, sink_e, sink_qs, sink_qe, diag_lo, diag_span;
    int tail, scores_only, topk, is_f16;
    int has_blen, has_ord, has_qord, has_bias;
    int has_sum, has_vamax, n_nonsink, total_1024;
    int win, sink_tok, chunks, rot;
    int split_half, t0, M, has_vti;
    int has_vrow, pad0;
    float tau, scale_log2, rope_eps, pad1;
};

// Contraction-axis permutation of Q / K / pooled K channels and of V^T's key axis.
inline int sol_perm_d(int d) {
    const int kc = d >> 5, rem = d & 31, h = rem >> 4, r2 = rem & 15;
    return kc * 32 + 8 * (r2 >> 2) + 4 * h + (r2 & 3);
}

// Which channel lands at permuted position e (perm_d's inverse).
inline int sol_perm_d_inv(int e) {
    const int kc = e >> 5, x = e & 31;
    return kc * 32 + ((x >> 2) & 1) * 16 + ((x >> 3) << 2) + (x & 3);
}

// Stored row p of a 64-key block holds source key perm_key(p).
inline int sol_perm_key(int p) {
    return 16 * (p >> 4) + 4 * ((p & 7) >> 1) + 2 * ((p >> 3) & 1) + (p & 1);
}

inline int sol_perm_key_inv(int s) {
    return 16 * (s >> 4) + 8 * ((s >> 1) & 1) + 4 * ((s >> 3) & 1) + 2 * ((s >> 2) & 1) + (s & 1);
}

inline long sol_vt_at(long block, int ch) { return (block * SOL_HD + ch) * SOL_BLK; }

inline char sol_q8(float x, float inv) { return char(int(clamp(rint(x * inv), -127.0f, 127.0f))); }

// Valid tokens at the front of 64-block n: the per-block table (clamped to [1, rows]) or the tail.
inline int sol_block_len(device const int* blen, int has_blen, int n, int T) {
    const int rem = min(SOL_BLK, T - n * SOL_BLK);
    return has_blen != 0 ? min(rem, max(1, blen[n])) : rem;
}

inline float sol_cvt(ushort h, int is_f16) { return is_f16 != 0 ? f16_to_f(h) : bf16_to_f(h); }
inline ushort sol_st(float v, int is_f16) { return is_f16 != 0 ? f_to_f16(v) : f_to_bf16(v); }
inline float sol_rb(float v) { return bf16_to_f(f_to_bf16(v)); }

// 128-thread tree reductions (one thread per channel), in the CUDA kernels' order.
inline float sol_max128(float x, threadgroup float* s, int d) {
    s[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int w = 64; w > 0; w >>= 1) {
        if (d < w) {
            s[d] = max(s[d], s[d + w]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = s[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float sol_sum128(float x, threadgroup float* s, int d) {
    s[d] = x;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int w = 64; w > 0; w >>= 1) {
        if (d < w) {
            s[d] = s[d] + s[d + w];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const float r = s[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// tau sigma of the centroid's proxy score.
inline float sol_thr_of(float var, float tau, float log2s) {
    return tau * sqrt(fma(var * log2s, log2s, 1e-6f));
}

// The two values a lane holds of an 8x8 simdgroup matrix: row fm, columns fn and fn + 1, with
// fm = 4 b4 + 2 b2 + b1 and fn = 4 b3 + 2 b0 for lane bits b0..b4 (the lanes of a row differ in
// bits 0 and 3).
inline thread float2& sol_frag(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}

inline int sol_fm(int lane) { return ((lane >> 4) & 1) * 4 + ((lane >> 1) & 3); }
inline int sol_fn(int lane) { return ((lane >> 3) & 1) * 4 + (lane & 1) * 2; }

inline float2 sol_c2f(ushort two) { return float2(float(char(two & 0xff)), float(char(two >> 8))); }

// Rows 0..len-1 of a 64 x 128 16-bit tile (row t at src + t * st, or src + rows[t] * st with a
// row table), zero past len. 128 threads.
inline void sol_stage_tile(threadgroup ushort* tile, device const ushort* src, long st,
                           device const int* rows, int use_rows, int len, int tid) {
    for (int i = tid; i < SOL_BLK * SOL_HD; i += SOL_HD) {
        const int t = i >> 7, c = i & 127;
        ushort v = 0;
        if (t < len) {
            const long r = use_rows != 0 ? long(rows[t]) : long(t);
            v = src[r * st + c];
        }
        tile[t * SOL_LDT + c] = v;
    }
}

// Per-token absmax scale and perm_d'd int8 row, one thread per token. Rows [len, nrows) are
// dead (zero scale, zero bytes); rows past nrows do not exist.
inline void sol_quant_q_rows(threadgroup const ushort* tile, int len, int nrows, device char* qiP,
                             device float* qs, int H, int is_f16, int tid) {
    if (tid >= nrows) {
        return;
    }
    const int t = tid;
    threadgroup const ushort* row = tile + t * SOL_LDT;
    const bool live = t < len;
    float a = 0.0f;
    for (int d = 0; d < SOL_HD; ++d) {
        a = max(a, fabs(sol_cvt(row[d], is_f16)));
    }
    const float sc = live ? max(a / 127.0f, 1e-8f) : 0.0f;
    qs[long(t) * H] = sc;
    const float inv = live ? 1.0f / sc : 0.0f;
    device uint* dst = (device uint*)(qiP + long(t) * H * SOL_HD);
    for (int w = 0; w < SOL_HD / 4; ++w) {
        uint word = 0;
        for (int b = 0; b < 4; ++b) {
            const int d = sol_perm_d_inv(w * 4 + b);
            word |= uint(uchar(sol_q8(sol_cvt(row[d], is_f16), inv))) << (8 * b);
        }
        dst[w] = word;
    }
}

// Query-block centroid quantized like a pseudo-row; returns this thread's channel mean.
inline float sol_centroid_quant(threadgroup const ushort* tile, int len, threadgroup float* sred,
                                device char* cen8, device float* cens, int is_f16, int d) {
    float c = 0.0f;
    for (int t = 0; t < len; ++t) {
        c += sol_cvt(tile[t * SOL_LDT + d], is_f16);
    }
    c /= float(len);
    const float csc = max(sol_max128(fabs(c), sred, d) / 127.0f, 1e-8f);
    cen8[sol_perm_d(d)] = sol_q8(c, 1.0f / csc);
    if (d == 0) {
        *cens = csc;
    }
    return c;
}

// Centred per-key scale and perm_d'd int8 row; stored row p takes source row perm_key(p).
// kbias (log2 units) is indexed by source row. Dead rows: zero scale, NEG bias, zero bytes.
inline void sol_quant_k_rows(threadgroup const ushort* tile, int len, threadgroup const float* km,
                             device const float* kbias, int has_bias, device char* kiP,
                             device float2* ksb, int is_f16, int tid) {
    if (tid >= SOL_BLK) {
        return;
    }
    const int p = tid, s = sol_perm_key(p);
    const bool live = s < len;
    threadgroup const ushort* row = tile + s * SOL_LDT;
    float a = 0.0f;
    for (int d = 0; d < SOL_HD; ++d) {
        a = max(a, fabs(sol_cvt(row[d], is_f16) - km[d]));
    }
    const float sc = max(a / 127.0f, 1e-8f);
    const float bias = (has_bias != 0 && live) ? kbias[s] : 0.0f;
    ksb[p] = float2(live ? sc : 0.0f, live ? bias : SOL_NEG);
    const float inv = 1.0f / sc;
    device uint* dst = (device uint*)(kiP + long(p) * SOL_HD);
    for (int w = 0; w < SOL_HD / 4; ++w) {
        uint word = 0;
        for (int b = 0; b < 4; ++b) {
            const int d = sol_perm_d_inv(w * 4 + b);
            const char q = live ? sol_q8(sol_cvt(row[d], is_f16) - km[d], inv) : char(0);
            word |= uint(uchar(q)) << (8 * b);
        }
        dst[w] = word;
    }
}

// ---------------------------------------------------------------------------------------------
// Fill and copy
// ---------------------------------------------------------------------------------------------

struct SolFillParams {
    ulong n;
    uint value;
    uint pad;
};

kernel void dk_sol_fill_u32(device uint* dst [[buffer(0)]], constant SolFillParams& p [[buffer(1)]],
                            uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        dst[i] = p.value;
    }
}

kernel void dk_sol_copy_u32(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]],
                            constant SolFillParams& p [[buffer(2)]], uint gid [[thread_position_in_grid]],
                            uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        dst[i] = src[i];
    }
}

// ---------------------------------------------------------------------------------------------
// Preprocess: post-rope q / k / v -> carriers, pooled keys and routing thresholds
// ---------------------------------------------------------------------------------------------

// Pass 1, one group per (pooled block, b*h), thread == channel: block mean of K, block sum of V
// (bf16), V's per-channel |max| into vamax.
kernel void dk_sol_prep_reduce_kv(device const ushort* k [[buffer(0)]], device const ushort* v [[buffer(1)]],
                                  device float* kc [[buffer(2)]], device ushort* vcT [[buffer(3)]],
                                  device atomic_uint* vamax [[buffer(4)]], device const int* blen [[buffer(5)]],
                                  device const int* ord [[buffer(6)]], constant SolParams& p [[buffer(7)]],
                                  uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int n = int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H, d = int(tid);
    const long o = (long(bh) * p.NPAD + n) * SOL_HD + d;
    const long vco = (long(bh) * SOL_HD + d) * p.NPAD + n;
    if (n >= p.NTB) {
        kc[o] = 0.0f;
        vcT[vco] = 0;
        return;
    }
    const int t0 = n * SOL_BLK, len = sol_block_len(blen, p.has_blen, n, p.Tk);
    float sk = 0.0f, sv = 0.0f, av = 0.0f;
    for (int i = 0; i < len; ++i) {
        const long row = p.has_ord != 0 ? long(ord[long(bh) * p.Tk + t0 + i]) : long(t0 + i);
        const float kk = sol_cvt(k[batch * p.ks_b + row * p.ks_t + head * p.ks_h + d], p.is_f16);
        const float vv = sol_cvt(v[batch * p.vs_b + row * p.vs_t + head * p.vs_h + d], p.is_f16);
        sk += kk;
        sv += vv;
        av = max(av, fabs(vv));
    }
    kc[o] = sk / float(len);
    vcT[vco] = f_to_bf16(sv);
    atomic_fetch_max_explicit(&vamax[long(bh) * SOL_HD + d], as_type<uint>(av), memory_order_relaxed);
}

// Pass 2, one group per b*h: mean and variance of the pooled keys per channel; with has_vamax the
// per-channel V scale from pass 1's |max| (vamax may alias vsc).
kernel void dk_sol_prep_pooled_stats(device const float* kc [[buffer(0)]], device float* kmean [[buffer(1)]],
                                     device const float* vamax [[buffer(2)]], device float* vsc [[buffer(3)]],
                                     device float* kcvar [[buffer(4)]], constant SolParams& p [[buffer(5)]],
                                     uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    const int bh = int(tg), d = int(tid);
    float sm = 0.0f, ss = 0.0f;
    for (int n = 0; n < p.NTB; ++n) {
        const float x = kc[(long(bh) * p.NPAD + n) * SOL_HD + d];
        sm += x;
        ss = fma(x, x, ss);
    }
    const float m = sm / float(p.NTB);
    kmean[long(bh) * SOL_HD + d] = m;
    if (p.has_vamax != 0) {
        vsc[long(bh) * SOL_HD + d] = max(vamax[long(bh) * SOL_HD + d] / 127.0f, 1e-8f);
    }
    kcvar[long(bh) * SOL_HD + d] = max(fma(-m, m, ss / float(p.NTB)), 0.0f);
}

// Pass 3: centre and quantize the pooled keys (pad blocks get zero scale and bytes).
kernel void dk_sol_prep_pooled_quant(device const float* kc [[buffer(0)]], device const float* kmean [[buffer(1)]],
                                     device char* kciP [[buffer(2)]], device float* kcs [[buffer(3)]],
                                     constant SolParams& p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sred[SOL_HD];
    const int n = int(tg.x), bh = int(tg.y), d = int(tid);
    const long o = (long(bh) * p.NPAD + n) * SOL_HD;
    const bool live = n < p.NTB;
    const float x = live ? (kc[o + d] - kmean[long(bh) * SOL_HD + d]) : 0.0f;
    const float sc = max(sol_max128(fabs(x), sred, d) / 127.0f, 1e-12f);
    if (d == 0) {
        kcs[long(bh) * p.NPAD + n] = live ? sc : 0.0f;
    }
    kciP[o + sol_perm_d(d)] = live ? sol_q8(x, 1.0f / sc) : char(0);
}

// Pass 4, one group per (query block, b*h): quantize Q, the block centroid and the threshold.
kernel void dk_sol_prep_q(device const ushort* q [[buffer(0)]], device const float* kcvar [[buffer(1)]],
                          device char* qiP [[buffer(2)]], device float* qs [[buffer(3)]],
                          device float* thr [[buffer(4)]], device char* cen8 [[buffer(5)]],
                          device float* cens [[buffer(6)]], device float* qmean [[buffer(7)]],
                          device const int* blen [[buffer(8)]], device const int* ord [[buffer(9)]],
                          constant SolParams& p [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort sQ[SOL_BLK * SOL_LDT];
    threadgroup float sred[SOL_HD];
    const int qb = int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H, d = int(tid);
    const int t0 = qb * SOL_BLK, len = sol_block_len(blen, p.has_blen, qb, p.T);
    const int nrows = min(SOL_BLK, p.T - t0);
    device const ushort* base = q + batch * p.qs_b + head * p.qs_h;
    if (p.has_ord != 0) {
        sol_stage_tile(sQ, base, p.qs_t, ord + long(bh) * p.T + t0, 1, len, d);
    } else {
        sol_stage_tile(sQ, base + long(t0) * p.qs_t, p.qs_t, ord, 0, len, d);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long tok0 = long(batch) * p.T + t0;
    sol_quant_q_rows(sQ, len, nrows, qiP + (tok0 * p.H + head) * SOL_HD, qs + tok0 * p.H + head, p.H, p.is_f16,
                     d);
    const long qrow = long(bh) * p.NQ + qb;
    const float c = sol_centroid_quant(sQ, len, sred, cen8 + qrow * SOL_HD, cens + qrow, p.is_f16, d);
    qmean[qrow * SOL_HD + d] = c;
    const float var = sol_sum128(c * c * kcvar[long(bh) * SOL_HD + d], sred, d);
    if (d == 0) {
        thr[qrow] = sol_thr_of(var, p.tau, p.scale_log2);
    }
}

// Pass 5, one group per (key block, b*h): centre and quantize K into the permuted layout.
kernel void dk_sol_prep_k(device const ushort* k [[buffer(0)]], device const float* kmean [[buffer(1)]],
                          device char* kiP [[buffer(2)]], device float2* ksb [[buffer(3)]],
                          device const float* kbias [[buffer(4)]], device const int* blen [[buffer(5)]],
                          device const int* ord [[buffer(6)]], constant SolParams& p [[buffer(7)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ushort sK[SOL_BLK * SOL_LDT];
    threadgroup float sKm[SOL_HD];
    const int n = int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H, d = int(tid);
    const int t0 = n * SOL_BLK, len = sol_block_len(blen, p.has_blen, n, p.Tk);
    device const ushort* base = k + batch * p.ks_b + head * p.ks_h;
    if (p.has_ord != 0) {
        sol_stage_tile(sK, base, p.ks_t, ord + long(bh) * p.Tk + t0, 1, len, d);
    } else {
        sol_stage_tile(sK, base + long(t0) * p.ks_t, p.ks_t, ord, 0, len, d);
    }
    sKm[d] = kmean[long(bh) * SOL_HD + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const long dst0 = long(bh) * p.Tp + long(n) * SOL_BLK;
    sol_quant_k_rows(sK, len, sKm, kbias + long(batch) * p.Tk + t0, p.has_bias, kiP + dst0 * SOL_HD, ksb + dst0,
                     p.is_f16, d);
}

// V quantize + transpose, one group per (key block, b*h), thread == channel: the block's 64 keys
// of channel d as one 64-byte run (vt_at), key j at position perm_d(j); keys past Tk are zero.
kernel void dk_sol_vtranspose(device const ushort* v [[buffer(0)]], device const float* vsc [[buffer(1)]],
                              device char* vTi [[buffer(2)]], device const int* ord [[buffer(3)]],
                              constant SolParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]]) {
    const int n = int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H, c = int(tid);
    const int t0 = n * SOL_BLK;
    const float inv = 1.0f / vsc[long(bh) * SOL_HD + c];
    device const ushort* vb = v + batch * p.vs_b + head * p.vs_h + c;
    device uint* dst = (device uint*)(vTi + long(bh) * SOL_HD * p.Tp + sol_vt_at(n, c));
    for (int w = 0; w < SOL_BLK / 4; ++w) {
        uint word = 0;
        for (int b = 0; b < 4; ++b) {
            const int t = sol_perm_d_inv(w * 4 + b);
            char q = 0;
            if (t0 + t < p.Tk) {
                const long row = p.has_ord != 0 ? long(ord[long(bh) * p.Tk + t0 + t]) : long(t0 + t);
                q = sol_q8(sol_cvt(vb[row * p.vs_t], p.is_f16), inv);
            }
            word |= uint(uchar(q)) << (8 * b);
        }
        dst[w] = word;
    }
}

// ---------------------------------------------------------------------------------------------
// Route: routed block lists and the pooled approximate tail, 64 query centroids per group
// ---------------------------------------------------------------------------------------------

// Grid (ceil((q1 - q0) / 64), B*H), 256 threads; simdgroup sg owns centroid rows sg*8..+7.
// Writes per query block of the pass: the routed list (sinks first, then ascending blocks) into
// idx [B*H, CQ, NTB], its length into cnt, the unrouted non-sink blocks as bits [B*H, CQ, W]
// (has_sum), and the pooled tail's softmax state (o / vsc, o and l x255; empty unless tail 1).
// scores_only: write each row's pooled scores (fp16) into idx instead, for top-k.
kernel void dk_sol_route(device const char* cen8 [[buffer(0)]], device const float* cens [[buffer(1)]],
                         device const char* kciP [[buffer(2)]], device const float* kcs [[buffer(3)]],
                         device const ushort* vcT [[buffer(4)]], device const float* vsc [[buffer(5)]],
                         device const float* threshold [[buffer(6)]], device ushort* idx [[buffer(7)]],
                         device int* cnt [[buffer(8)]], device ushort* o_part [[buffer(9)]],
                         device float* m_part [[buffer(10)]], device float* l_part [[buffer(11)]],
                         device uint* bits [[buffer(12)]], device const int* blen [[buffer(13)]],
                         constant SolParams& p [[buffer(14)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                         uint sli [[thread_index_in_simdgroup]]) {
    threadgroup char sKT[SOL_HD * SOL_LDKT];
    threadgroup ushort sV[SOL_BLK * SOL_LDV16];
    threadgroup uchar sFlag[SOL_BLK * SOL_BLK];
    threadgroup float sLen[SOL_BLK];

    const int sg = int(sgi), lane = int(sli), fm = sol_fm(lane), fn = sol_fn(lane);
    const int bh = int(tg.y);
    const int rloc = sg * 8 + fm;
    const int qr = p.q0 + int(tg.x) * SOL_BLK + rloc;
    const bool live = qr < p.q1;
    const int r = min(qr, p.NQ - 1);
    const int NTB = p.NTB;
    const bool pooled_tail = p.tail == 1 && p.scores_only == 0;

    float2 qf[SOL_HD / 8];
    {
        device const char* cr = cen8 + (long(bh) * p.NQ + r) * SOL_HD + fn;
        #pragma clang loop unroll(full)
        for (int d0 = 0; d0 < SOL_HD / 8; ++d0) {
            qf[d0] = sol_c2f(*(device const ushort*)(cr + d0 * 8));
        }
    }
    const float qsc = live ? cens[long(bh) * p.NQ + r] * p.scale_log2 : 0.0f;
    const float thr = live ? threshold[long(bh) * p.NQ + r] : 0.0f;
    const bool q_in_sink = live && qr >= p.sink_qs && qr < p.sink_qe;

    // The compaction lane of a row: lane l < 8 keeps row sg*8 + l's list.
    const int crow = p.q0 + int(tg.x) * SOL_BLK + sg * 8 + lane;
    const bool clive = lane < 8 && crow < p.q1;
    device ushort* lrow = idx + (long(bh) * p.CQ + (crow - p.q0)) * NTB;
    const int S = max(0, min(p.sink_e, NTB) - p.sink_s);
    int ccnt = S;
    if (clive && p.scores_only == 0) {
        for (int i = 0; i < S; ++i) {
            lrow[i] = ushort(p.sink_s + i);
        }
    }

    simdgroup_float8x8 o[SOL_HD / 8];
    #pragma clang loop unroll(full)
    for (int i = 0; i < SOL_HD / 8; ++i) {
        o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_r = SOL_NEG, l_r = 0.0f;

    for (int gs = 0; gs < NTB; gs += SOL_BLK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            device const uint* src = (device const uint*)(kciP + (long(bh) * p.NPAD + gs) * SOL_HD);
            for (int w = int(tid); w < SOL_BLK * SOL_HD / 4; w += 256) {
                const int key = w >> 5, d4 = (w & 31) * 4;
                const uint word = src[w];
                for (int b = 0; b < 4; ++b) {
                    sKT[(d4 + b) * SOL_LDKT + key] = char(word >> (8 * b));
                }
            }
        }
        if (pooled_tail) {
            for (int i = int(tid); i < SOL_HD * SOL_BLK; i += 256) {
                const int c = i >> 6, key = i & 63;
                sV[key * SOL_LDV16 + c] = vcT[(long(bh) * SOL_HD + c) * p.NPAD + gs + key];
            }
        }
        if (tid < SOL_BLK) {
            const int b = gs + int(tid);
            sLen[tid] = b < NTB ? float(sol_block_len(blen, p.has_blen, b, p.Tk)) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[8];
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        #pragma clang loop unroll(full)
        for (int d0 = 0; d0 < SOL_HD / 8; ++d0) {
            simdgroup_float8x8 qm;
            sol_frag(qm) = qf[d0];
            threadgroup const char* kr = sKT + (d0 * 8 + fm) * SOL_LDKT + fn;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                simdgroup_float8x8 km;
                sol_frag(km) = sol_c2f(*(threadgroup const ushort*)(kr + j * 8));
                simdgroup_multiply_accumulate(s[j], qm, km, s[j]);
            }
        }

        float rowmax = m_r;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            thread float2& e = sol_frag(s[j]);
            #pragma clang loop unroll(full)
            for (int cc = 0; cc < 2; ++cc) {
                const int col = j * 8 + fn + cc;
                const int b = gs + col;
                const bool valid = live && b < NTB;
                const float ks = kcs[long(bh) * p.NPAD + b];
                const float score = valid ? e[cc] * qsc * ks : SOL_NEG;
                if (p.scores_only != 0) {
                    if (valid) {
                        ((device half*)idx)[(long(bh) * p.CQ + (qr - p.q0)) * NTB + b] = half(score);
                    }
                    continue;
                }
                const bool pre = valid && b >= p.sink_s && b < p.sink_e;
                const bool routed = valid && (score >= thr || uint(b - qr - p.diag_lo) <= uint(p.diag_span));
                const bool cand = !pre && (q_in_sink ? valid : routed);
                const bool unr = valid && !pre && !cand;
                sFlag[rloc * SOL_BLK + col] = uchar((cand ? 1 : 0) | (unr ? 2 : 0));
                const float pv = (p.tail == 1 && unr) ? score : SOL_NEG;
                e[cc] = pv;
                rowmax = max(rowmax, pv);
            }
        }
        if (p.scores_only != 0) {
            continue;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (clive) {
            uint word0 = 0, word1 = 0;
            threadgroup const uchar* fl = sFlag + (sg * 8 + lane) * SOL_BLK;
            for (int col = 0; col < SOL_BLK; ++col) {
                const uchar f = fl[col];
                if ((f & 1) != 0) {
                    lrow[ccnt++] = ushort(gs + col);
                }
                if ((f & 2) != 0) {
                    if (col < 32) {
                        word0 |= 1u << col;
                    } else {
                        word1 |= 1u << (col - 32);
                    }
                }
            }
            if (p.has_sum != 0) {
                device uint* brow = bits + (long(bh) * p.CQ + (crow - p.q0)) * p.W;
                if ((gs >> 5) < p.W) {
                    brow[gs >> 5] = word0;
                }
                if ((gs >> 5) + 1 < p.W) {
                    brow[(gs >> 5) + 1] = word1;
                }
            }
        }
        if (!pooled_tail) {
            continue;
        }
        rowmax = max(rowmax, simd_shuffle_xor(rowmax, ushort(1)));
        rowmax = max(rowmax, simd_shuffle_xor(rowmax, ushort(8)));
        const float m_new = rowmax;
        const float alpha = exp2(m_r - m_new);
        m_r = m_new;
        float l_add = 0.0f;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            thread float2& e = sol_frag(s[j]);
            #pragma clang loop unroll(full)
            for (int cc = 0; cc < 2; ++cc) {
                const float pr = e[cc] <= SOL_NEG ? 0.0f : exp2(e[cc] - m_new);
                l_add += pr * sLen[j * 8 + fn + cc];
                e[cc] = sol_rb(pr);
            }
        }
        l_add += simd_shuffle_xor(l_add, ushort(1));
        l_add += simd_shuffle_xor(l_add, ushort(8));
        l_r = fma(l_r, alpha, l_add);
        #pragma clang loop unroll(full)
        for (int i = 0; i < SOL_HD / 8; ++i) {
            sol_frag(o[i]) *= alpha;
            #pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                const uint vv = *(threadgroup const uint*)(sV + (j * 8 + fm) * SOL_LDV16 + i * 8 + fn);
                simdgroup_float8x8 vm;
                sol_frag(vm) = float2(bf16_to_f(ushort(vv & 0xffffu)), bf16_to_f(ushort(vv >> 16)));
                simdgroup_multiply_accumulate(o[i], s[j], vm, o[i]);
            }
        }
    }

    if (p.scores_only != 0) {
        return;
    }
    if (clive) {
        cnt[long(bh) * p.NQ + crow] = ccnt;
    }
    if (!live) {
        return;
    }
    const long qsl = long(bh) * p.NQ + qr;
    if (fn == 0) {
        m_part[qsl] = m_r;
        l_part[qsl] = l_r * 255.0f;
    }
    device ushort* orow = o_part + qsl * SOL_HD;
    device const float* vsrow = vsc + long(bh) * SOL_HD;
    #pragma clang loop unroll(full)
    for (int i = 0; i < SOL_HD / 8; ++i) {
        const float2 e = sol_frag(o[i]);
        const int c = i * 8 + fn;
        orow[c] = f_to_bf16(e.x * (255.0f / vsrow[c]));
        orow[c + 1] = f_to_bf16(e.y * (255.0f / vsrow[c + 1]));
    }
}

// Top-k threshold per query block of the pass from the scores pass: the k-th largest fp16 score
// outside the sinks, as the midpoint to the next lower fp16 code. Grid (q1 - q0, B*H), 256 threads.
kernel void dk_sol_topk_threshold(device const ushort* scores [[buffer(0)]], device float* thr [[buffer(1)]],
                                  constant SolParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    threadgroup atomic_uint hist[256];
    threadgroup int s_hi, s_left;
    const int qb = p.q0 + int(tg.x), bh = int(tg.y);
    device const ushort* row = scores + (long(bh) * p.CQ + int(tg.x)) * p.NTB;
    if (p.topk <= 0) {
        if (tid == 0) {
            thr[long(bh) * p.NQ + qb] = 3.0e38f;
        }
        return;
    }
    for (int level = 0; level < 2; ++level) {
        for (int i = int(tid); i < 256; i += 256) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const int hi = level == 0 ? 0 : s_hi;
        for (int b = int(tid); b < p.NTB; b += 256) {
            if (b >= p.sink_s && b < p.sink_e) {
                continue;
            }
            const uint u = row[b];
            const uint c = (u & 0x8000u) != 0 ? (~u & 0xffffu) : (u | 0x8000u);
            if (level == 0) {
                atomic_fetch_add_explicit(&hist[c >> 8], 1u, memory_order_relaxed);
            } else if (int(c >> 8) == hi) {
                atomic_fetch_add_explicit(&hist[c & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            const int want = level == 0 ? p.topk : s_left;
            int above = 0, bin = 0;
            for (int i = 255; i >= 0; --i) {
                const int h = int(atomic_load_explicit(&hist[i], memory_order_relaxed));
                if (above + h >= want) {
                    bin = i;
                    break;
                }
                above += h;
            }
            if (level == 0) {
                s_hi = bin;
                s_left = want - above;
            } else {
                const uint c = (uint(hi) << 8) | uint(bin), below = c != 0 ? c - 1 : 0;
                const uint hc = (c & 0x8000u) != 0 ? (c ^ 0x8000u) : (~c & 0xffffu);
                const uint hb = (below & 0x8000u) != 0 ? (below ^ 0x8000u) : (~below & 0xffffu);
                thr[long(bh) * p.NQ + qb] =
                    0.5f * (float(as_type<half>(ushort(hc))) + float(as_type<half>(ushort(hb))));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// Exact: every row walks its query block's routed list, resuming route's softmax state
// ---------------------------------------------------------------------------------------------

// Stage one 64-key tile: K rows (stored slot order) transposed to [channel][slot], V^T [channel]
// [position] to [slot][channel] (slot p plays source key perm_key(p), at position
// perm_d(perm_key(p))). 256 threads.
inline void sol_stage_kv(threadgroup char* sKT, threadgroup char* sV, device const char* ksrc,
                         device const char* vsrc, int tid) {
    device const uint* kw = (device const uint*)ksrc;
    device const uint* vw = (device const uint*)vsrc;
    for (int w = tid; w < SOL_BLK * SOL_HD / 4; w += 256) {
        const int key = w >> 5, d4 = (w & 31) * 4;
        const uint word = kw[w];
        for (int b = 0; b < 4; ++b) {
            sKT[(d4 + b) * SOL_LDKT + key] = char(word >> (8 * b));
        }
        const int c = w >> 4, pos4 = (w & 15) * 4;
        const uint vword = vw[w];
        for (int b = 0; b < 4; ++b) {
            const int slot = sol_perm_key_inv(sol_perm_d_inv(pos4 + b));
            sV[slot * SOL_LDV8 + c] = char(vword >> (8 * b));
        }
    }
}

// One staged tile against the simdgroup's 8 rows: int8 scores, the block max floored 2^-20 under
// the running max, u8 P against that max (l sums the bytes) and O = O alpha + P V.
inline void sol_exact_tile(threadgroup const char* sKT, threadgroup const char* sV, threadgroup const float2* sKsb,
                           thread const float2* qf, float qsc, int fm, int fn, thread float& m_r, thread float& l_r,
                           thread float& c_r, thread simdgroup_float8x8* o) {
    simdgroup_float8x8 s[8];
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    #pragma clang loop unroll(full)
    for (int d0 = 0; d0 < SOL_HD / 8; ++d0) {
        simdgroup_float8x8 qm;
        sol_frag(qm) = qf[d0];
        threadgroup const char* kr = sKT + (d0 * 8 + fm) * SOL_LDKT + fn;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            simdgroup_float8x8 km;
            sol_frag(km) = sol_c2f(*(threadgroup const ushort*)(kr + j * 8));
            simdgroup_multiply_accumulate(s[j], qm, km, s[j]);
        }
    }
    float bmax = m_r - 20.0f;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        thread float2& e = sol_frag(s[j]);
        #pragma clang loop unroll(full)
        for (int cc = 0; cc < 2; ++cc) {
            const float2 kb = sKsb[j * 8 + fn + cc];
            const float sc = fma(e[cc], qsc * kb.x, kb.y);
            e[cc] = sc;
            bmax = max(bmax, sc);
        }
    }
    bmax = max(bmax, simd_shuffle_xor(bmax, ushort(1)));
    bmax = max(bmax, simd_shuffle_xor(bmax, ushort(8)));
    const float alpha = exp2(c_r - bmax);
    c_r = bmax;
    m_r = max(m_r, bmax);
    // u8 P scale folded into the exponent (+log2 255); l carries it too
    const float moff = bmax - 7.99435344f;
    uint li = 0;
    #pragma clang loop unroll(full)
    for (int j = 0; j < 8; ++j) {
        thread float2& e = sol_frag(s[j]);
        #pragma clang loop unroll(full)
        for (int cc = 0; cc < 2; ++cc) {
            const float u = clamp(rint(exp2(e[cc] - moff)), 0.0f, 255.0f);
            li += uint(u);
            e[cc] = u;
        }
    }
    li += simd_shuffle_xor(li, ushort(1));
    li += simd_shuffle_xor(li, ushort(8));
    l_r = fma(l_r, alpha, float(li));
    #pragma clang loop unroll(full)
    for (int i = 0; i < SOL_HD / 8; ++i) {
        simdgroup_float8x8 dm = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        threadgroup const char* vr = sV + fm * SOL_LDV8 + i * 8 + fn;
        #pragma clang loop unroll(full)
        for (int j = 0; j < 8; ++j) {
            simdgroup_float8x8 vm;
            sol_frag(vm) = sol_c2f(*(threadgroup const ushort*)(vr + j * 8 * SOL_LDV8));
            simdgroup_multiply_accumulate(dm, s[j], vm, dm);
        }
        thread float2& oe = sol_frag(o[i]);
        const float2 de = sol_frag(dm);
        oe = float2(fma(oe.x, alpha, de.x), fma(oe.y, alpha, de.y));
    }
}

// Grid (q1 - q0, B*H), 256 threads: one query block of the pass per group, simdgroup sg owns rows
// sg*8..+7. has_ord: carriers in a per-head row order (q rows through qord when the q carriers stay
// in source order) and the output goes back through ord; has_sum adds the summary-key tiles.
kernel void dk_sol_exact(device const char* qi [[buffer(0)]], device const float* qs [[buffer(1)]],
                         device const char* kiP [[buffer(2)]], device const float2* ksb [[buffer(3)]],
                         device const char* vTi [[buffer(4)]], device const float* vsc [[buffer(5)]],
                         device const ushort* idx [[buffer(6)]], device const int* cnt [[buffer(7)]],
                         device const ushort* o_part [[buffer(8)]], device const float* m_part [[buffer(9)]],
                         device const float* l_part [[buffer(10)]], device ushort* out [[buffer(11)]],
                         device const int* ord [[buffer(12)]], device const int* qord [[buffer(13)]],
                         device const char* sum_k [[buffer(14)]], device const float2* sum_sb [[buffer(15)]],
                         device const char* sum_vT [[buffer(16)]], device const uint* sum_bits [[buffer(17)]],
                         constant SolParams& p [[buffer(18)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                         uint sli [[thread_index_in_simdgroup]]) {
    threadgroup char sKT[SOL_HD * SOL_LDKT];
    threadgroup char sV[SOL_BLK * SOL_LDV8];
    threadgroup float2 sKsb[SOL_BLK];

    const int sg = int(sgi), lane = int(sli), fm = sol_fm(lane), fn = sol_fn(lane);
    const int qb = p.q0 + int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H;
    const int T = p.T, H = p.H;
    const int q_row = qb * SOL_BLK + sg * 8 + fm;

    float2 qf[SOL_HD / 8];
    float qsc;
    {
        int r0 = min(q_row, T - 1);
        if (p.has_ord != 0 && p.has_qord != 0) {
            r0 = qord[long(bh) * T + r0];
        }
        device const char* qr = qi + (long(batch) * T * H + long(r0) * H + head) * SOL_HD + fn;
        #pragma clang loop unroll(full)
        for (int d0 = 0; d0 < SOL_HD / 8; ++d0) {
            qf[d0] = sol_c2f(*(device const ushort*)(qr + d0 * 8));
        }
        qsc = qs[long(batch) * T * H + long(r0) * H + head] * p.scale_log2;
    }

    const long qsl = long(bh) * p.NQ + qb;
    device const ushort* my_idx = idx + (long(bh) * p.CQ + int(tg.x)) * p.NTB;
    const int n_blocks = cnt[qsl];

    simdgroup_float8x8 o[SOL_HD / 8];
    float m_r, l_r, c_r;
    {
        device const ushort* orow = o_part + qsl * SOL_HD + fn;
        #pragma clang loop unroll(full)
        for (int i = 0; i < SOL_HD / 8; ++i) {
            sol_frag(o[i]) = float2(bf16_to_f(orow[i * 8]), bf16_to_f(orow[i * 8 + 1]));
        }
        m_r = m_part[qsl];
        c_r = m_r;
        l_r = l_part[qsl];
    }

    const long kd_base = long(bh) * p.Tp * SOL_HD;
    for (int kb = 0; kb < n_blocks; ++kb) {
        const int kbi = int(my_idx[kb]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sol_stage_kv(sKT, sV, kiP + kd_base + long(kbi) * SOL_BLK * SOL_HD,
                     vTi + kd_base + sol_vt_at(kbi, 0), int(tid));
        if (tid < SOL_BLK) {
            sKsb[tid] = ksb[long(bh) * p.Tp + long(kbi) * SOL_BLK + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sol_exact_tile(sKT, sV, sKsb, qf, qsc, fm, fn, m_r, l_r, c_r, o);
    }

    // summary tiles: 64 key blocks per tile, each one virtual key whose bias carries the block's mass
    if (p.has_ord != 0 && p.has_sum != 0) {
        device const uint* my_bits = sum_bits + (long(bh) * p.CQ + int(tg.x)) * p.W;
        const long sk_base = long(bh) * p.NPAD * SOL_HD;
        for (int base = 0; base < p.NTB; base += SOL_BLK) {
            const uint w0 = my_bits[base >> 5];
            const uint w1 = base + 32 < p.NTB ? my_bits[(base >> 5) + 1] : 0u;
            if ((w0 | w1) == 0u) {
                continue;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sol_stage_kv(sKT, sV, sum_k + sk_base + long(base) * SOL_HD, sum_vT + sk_base + sol_vt_at(base / SOL_BLK, 0),
                         int(tid));
            if (tid < SOL_BLK) {
                const uint wd = tid < 32 ? w0 : w1;
                sKsb[tid] = ((wd >> (tid & 31)) & 1u) != 0 ? sum_sb[long(bh) * p.NPAD + base + tid]
                                                            : float2(0.0f, SOL_NEG);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sol_exact_tile(sKT, sV, sKsb, qf, qsc, fm, fn, m_r, l_r, c_r, o);
        }
    }

    if (q_row >= T) {
        return;
    }
    const float inv = 1.0f / max(l_r, 1e-30f);
    const int out_r = p.has_ord != 0 ? ord[long(bh) * T + q_row] : q_row;
    device ushort* orow = out + batch * p.os_b + long(out_r) * p.os_t + head * p.os_h;
    device const float* vs = vsc + long(bh) * SOL_HD;
    #pragma clang loop unroll(full)
    for (int i = 0; i < SOL_HD / 8; ++i) {
        const float2 e = sol_frag(o[i]);
        const int c = i * 8 + fn;
        orow[c] = sol_st(e.x * inv * vs[c], p.is_f16);
        orow[c + 1] = sol_st(e.y * inv * vs[c + 1], p.is_f16);
    }
}

// ---------------------------------------------------------------------------------------------
// Per-row summary tail: each key block as one virtual key of the exact kernel
// ---------------------------------------------------------------------------------------------

// The mean query of each head from the query-block means. Grid B*H, 128 threads.
kernel void dk_sol_prep_anchor(device const float* qmean [[buffer(0)]], device float* anchor [[buffer(1)]],
                               constant SolParams& p [[buffer(2)]], uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]]) {
    const int bh = int(tg), d = int(tid);
    float sum = 0.0f;
    for (int n = 0; n < p.NQ; ++n) {
        sum = fma(qmean[(long(bh) * p.NQ + n) * SOL_HD + d], float(min(SOL_BLK, p.T - n * SOL_BLK)), sum);
    }
    anchor[long(bh) * SOL_HD + d] = sum / float(p.T);
}

// One summary key per block from the int8 carriers: with w = softmax(a . k_i) over the block's
// keys (a the mean query), AK = sum w_i k_i, AV = sum w_i v_i and log2 mass = log2 sum 2^(a . k_i) -
// a . AK. Key rows [B*H, NPAD, 128] (perm_d), (scale, log2 mass) and V^T with block n at position
// perm_d(perm_key(n & 63)) of its 64-group. Grid (NPAD, B*H), 128 threads.
kernel void dk_sol_prep_summary(device const char* kiP [[buffer(0)]], device const float2* ksb [[buffer(1)]],
                                device const char* vTi [[buffer(2)]], device const float* anchor [[buffer(3)]],
                                device char* skiP [[buffer(4)]], device float2* sksb [[buffer(5)]],
                                device char* svT [[buffer(6)]], constant SolParams& p [[buffer(7)]],
                                uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                uint sgi [[simdgroup_index_in_threadgroup]], uint sli [[thread_index_in_simdgroup]]) {
    threadgroup char sK[SOL_BLK * SOL_HD];
    threadgroup float sks[SOL_BLK];
    threadgroup float sw[SOL_BLK];
    threadgroup float sred[SOL_HD];
    const int n = int(tg.x), bh = int(tg.y), d = int(tid);
    const long krow = (long(bh) * p.NPAD + n) * SOL_HD;
    const long vcol = long(bh) * SOL_HD * p.NPAD + sol_vt_at(n >> 6, d) + sol_perm_d(sol_perm_key(n & 63));
    if (n >= p.NTB) {
        skiP[krow + d] = 0;
        svT[vcol] = 0;
        if (d == 0) {
            sksb[long(bh) * p.NPAD + n] = float2(0.0f, SOL_NEG);
        }
        return;
    }
    const float log2s = p.scale_log2;
    const int len = min(SOL_BLK, p.T - n * SOL_BLK), c = sol_perm_d(d);
    const long row0 = long(bh) * p.Tp + long(n) * SOL_BLK;
    for (int i = d; i < SOL_BLK * SOL_HD / 4; i += SOL_HD) {
        ((threadgroup uint*)sK)[i] = ((device const uint*)(kiP + row0 * SOL_HD))[i];
    }
    if (d < SOL_BLK) {
        sks[d] = ksb[row0 + d].x;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device const float* a = anchor + long(bh) * SOL_HD;
    const int warp = int(sgi), lane = int(sli);
    for (int pp = warp; pp < SOL_BLK; pp += 4) {
        float dot = 0.0f;
        for (int ch = lane; ch < SOL_HD; ch += 32) {
            dot = fma(a[ch], float(sK[pp * SOL_HD + sol_perm_d(ch)]), dot);
        }
        for (ushort off = 16; off > 0; off >>= 1) {
            dot += simd_shuffle_xor(dot, off);
        }
        if (lane == 0) {
            sw[sol_perm_key(pp)] = dot * sks[pp] * log2s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (d == 0) {
        float m = SOL_NEG, den = 0.0f;
        for (int j = 0; j < len; ++j) {
            m = max(m, sw[j]);
        }
        for (int j = 0; j < SOL_BLK; ++j) {
            const float w = j < len ? exp2(sw[j] - m) : 0.0f;
            sw[j] = w;
            den += w;
        }
        sred[0] = m;
        sred[1] = den;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float wmax = sred[0], wden = sred[1];
    float sk = 0.0f, sv = 0.0f;
    for (int pp = 0; pp < SOL_BLK; ++pp) {
        sk = fma(sw[sol_perm_key(pp)] * sks[pp], float(sK[pp * SOL_HD + c]), sk);
    }
    device const char* vrow = vTi + long(bh) * SOL_HD * p.Tp + sol_vt_at(n, d);
    for (int j = 0; j < SOL_BLK; ++j) {
        sv = fma(sw[j], float(vrow[sol_perm_d(j)]), sv);
    }
    sk /= wden;
    sv /= wden;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float adot = sol_sum128(a[d] * sk, sred, d);
    const float sc = max(sol_max128(fabs(sk), sred, d) / 127.0f, 1e-12f);
    skiP[krow + c] = sol_q8(sk, 1.0f / sc);
    if (d == 0) {
        sksb[long(bh) * p.NPAD + n] = float2(sc, fma(-adot, log2s, wmax + log2(wden)));
    }
    svT[vcol] = sol_q8(sv, 1.0f);
}

// ---------------------------------------------------------------------------------------------
// Chunked producer (fused qkv rows, B = 1) and its finish
// ---------------------------------------------------------------------------------------------

// Fused per-head RMSNorm + RoPE in place over split-half pairs (c, c + rot/2) or interleaved
// pairs (2c, 2c + 1), rounding to bf16 between norm and rotation. One simdgroup per token, lane
// owns channels 4*lane..+3. 128 threads.
inline void sol_norm_rope_rows(threadgroup ushort* tile, int len, device const float* fab_t0,
                               device const ushort* w, float eps, int rot, bool split_half, int lane, int wp) {
    const int c0 = lane * 4;
    float wreg[4];
    for (int i = 0; i < 4; ++i) {
        wreg[i] = bf16_to_f(w[c0 + i]);
    }
    for (int t = wp; t < len; t += 4) {
        threadgroup ushort* row = tile + t * SOL_LDT;
        float x[4];
        for (int i = 0; i < 4; ++i) {
            x[i] = bf16_to_f(row[c0 + i]);
        }
        float ss = fma(x[3], x[3], fma(x[2], x[2], fma(x[1], x[1], x[0] * x[0])));
        for (ushort off = 16; off > 0; off >>= 1) {
            ss += simd_shuffle_xor(ss, off);
        }
        const float rrms = 1.0f / sqrt(ss / float(SOL_HD) + eps);
        float nv[4];
        for (int i = 0; i < 4; ++i) {
            nv[i] = sol_rb(x[i] * rrms * wreg[i]);
        }
        float pv[4];
        if (split_half) {
            const int poff = rot >> 3;
            const int src = (c0 < (rot >> 1)) ? lane + poff : (c0 < rot ? lane - poff : lane);
            for (int i = 0; i < 4; ++i) {
                pv[i] = simd_shuffle(nv[i], ushort(src));
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                pv[i] = nv[i ^ 1];
            }
        }
        float outv[4];
        if (c0 < rot) {
            device const float* fr = fab_t0 + long(t) * (rot * 2) + c0 * 2;
            for (int i = 0; i < 4; ++i) {
                outv[i] = fma(fr[i * 2], nv[i], fr[i * 2 + 1] * pv[i]);
            }
        } else {
            for (int i = 0; i < 4; ++i) {
                outv[i] = nv[i];
            }
        }
        for (int i = 0; i < 4; ++i) {
            row[c0 + i] = f_to_bf16(outv[i]);
        }
    }
}

// One group per (64-token block of the chunk, head); q, k and v pass through one staged tile.
// qkv rows are [q | k | v], each H*128 wide. K is centred and V scaled with the caller's (last
// step's) statistics; block K sums go to scratch and V's |max| to vamax for the next step.
kernel void dk_sol_producer(device const ushort* qkv [[buffer(0)]], device const float* fab [[buffer(1)]],
                            device const ushort* qw [[buffer(2)]], device const ushort* kw [[buffer(3)]],
                            device const float* kmean [[buffer(4)]], device const float* vscale [[buffer(5)]],
                            device char* qiP [[buffer(6)]], device float* qs [[buffer(7)]],
                            device char* kiP [[buffer(8)]], device float2* ksb [[buffer(9)]],
                            device char* vTi [[buffer(10)]], device char* vRow [[buffer(11)]],
                            device ushort* vcT [[buffer(12)]], device float* ksumP [[buffer(13)]],
                            device char* cen8 [[buffer(14)]], device float* cens [[buffer(15)]],
                            device float* qmean [[buffer(16)]], device atomic_uint* vamax [[buffer(17)]],
                            device const int* blen [[buffer(18)]], constant SolParams& p [[buffer(19)]],
                            uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint sgi [[simdgroup_index_in_threadgroup]], uint sli [[thread_index_in_simdgroup]]) {
    threadgroup ushort sT[SOL_BLK * SOL_LDT];
    threadgroup float sred[SOL_HD];
    threadgroup float sKm[SOL_HD];
    const int blk_local = int(tg.x), h = int(tg.y), d = int(tid);
    const int H = p.H, T = p.T;
    const int tb0 = p.t0 + blk_local * SOL_BLK;
    if (tb0 >= T) {
        return;
    }
    const int nblk = tb0 / SOL_BLK;
    const int nrows = min(SOL_BLK, min(p.M - blk_local * SOL_BLK, T - tb0));
    const int len = min(sol_block_len(blen, p.has_blen, nblk, T), nrows);
    if (len <= 0) {
        return;
    }
    const long row_stride = 3L * H * SOL_HD;
    device const ushort* rows = qkv + long(blk_local * SOL_BLK) * row_stride;
    device const float* fab_t0 = fab + long(tb0) * (p.rot * 2);
    const bool split_half = p.split_half != 0;

    // Q
    sol_stage_tile(sT, rows + long(h) * SOL_HD, row_stride, blen, 0, len, d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sol_norm_rope_rows(sT, len, fab_t0, qw, p.rope_eps, p.rot, split_half, int(sli), int(sgi));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sol_quant_q_rows(sT, len, nrows, qiP + (long(tb0) * H + h) * SOL_HD, qs + long(tb0) * H + h, H, 0, d);
    const long qrow = long(h) * p.NQ + nblk;
    const float c = sol_centroid_quant(sT, len, sred, cen8 + qrow * SOL_HD, cens + qrow, 0, d);
    qmean[qrow * SOL_HD + d] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K
    sol_stage_tile(sT, rows + long(H + h) * SOL_HD, row_stride, blen, 0, len, d);
    sKm[d] = kmean[long(h) * SOL_HD + d];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sol_norm_rope_rows(sT, len, fab_t0, kw, p.rope_eps, p.rot, split_half, int(sli), int(sgi));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        float sk = 0.0f;
        for (int t = 0; t < len; ++t) {
            sk += bf16_to_f(sT[t * SOL_LDT + d]);
        }
        ksumP[(long(h) * p.NPAD + nblk) * SOL_HD + d] = sk;
    }
    const long dst0 = long(h) * p.Tp + long(nblk) * SOL_BLK;
    sol_quant_k_rows(sT, len, sKm, kmean, 0, kiP + dst0 * SOL_HD, ksb + dst0, 0, d);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // V
    sol_stage_tile(sT, rows + long(2 * H + h) * SOL_HD, row_stride, blen, 0, len, d);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const float inv = 1.0f / vscale[long(h) * SOL_HD + d];
        float sv = 0.0f, av = 0.0f;
        for (int t = 0; t < SOL_BLK; ++t) {
            const float x = t < len ? bf16_to_f(sT[t * SOL_LDT + d]) : 0.0f;
            sv += x;
            av = max(av, fabs(x));
            if (p.has_vrow != 0) {
                vRow[(long(h) * p.Tp + long(nblk) * SOL_BLK + t) * SOL_HD + d] = sol_q8(x, inv);
            }
        }
        if (p.has_vti != 0) {
            device uint* dst = (device uint*)(vTi + long(h) * SOL_HD * p.Tp + sol_vt_at(nblk, d));
            for (int w = 0; w < SOL_BLK / 4; ++w) {
                uint word = 0;
                for (int b = 0; b < 4; ++b) {
                    const int t = sol_perm_d_inv(w * 4 + b);
                    const float x = t < len ? bf16_to_f(sT[t * SOL_LDT + d]) : 0.0f;
                    word |= uint(uchar(sol_q8(x, inv))) << (8 * b);
                }
                dst[w] = word;
            }
            vcT[(long(h) * SOL_HD + d) * p.NPAD + nblk] = f_to_bf16(sv);
        }
        atomic_fetch_max_explicit(&vamax[long(h) * SOL_HD + d], as_type<uint>(av), memory_order_relaxed);
    }
}

// Producer finish: pooled block K sums -> means, and the next step's kmean. Grid B*H, 128 threads.
kernel void dk_sol_sums_to_means(device float* kc [[buffer(0)]], device float* kmean_next [[buffer(1)]],
                                 device const int* blen [[buffer(2)]], constant SolParams& p [[buffer(3)]],
                                 uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const int bh = int(tg), d = int(tid);
    float total = 0.0f;
    int tokens = 0;
    for (int n = 0; n < p.NTB; ++n) {
        const long o = (long(bh) * p.NPAD + n) * SOL_HD + d;
        const float sum = kc[o];
        total += sum;
        const int len = sol_block_len(blen, p.has_blen, n, p.T);
        tokens += len;
        kc[o] = sum / float(len);
    }
    kmean_next[long(bh) * SOL_HD + d] = total / float(tokens);
}

// Producer finish: the threshold from the quantized centroid. Grid (NQ, B*H), 128 threads.
kernel void dk_sol_thr_from_cen(device const char* cen8 [[buffer(0)]], device const float* cens [[buffer(1)]],
                                device const float* kcvar [[buffer(2)]], device float* thr [[buffer(3)]],
                                constant SolParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sred[SOL_HD];
    const int qb = int(tg.x), bh = int(tg.y), d = int(tid);
    const long qrow = long(bh) * p.NQ + qb;
    const float c = float(cen8[qrow * SOL_HD + sol_perm_d(d)]) * cens[qrow];
    const float var = sol_sum128(c * c * kcvar[long(bh) * SOL_HD + d], sred, d);
    if (d == 0) {
        thr[qrow] = sol_thr_of(var, p.tau, p.scale_log2);
    }
}

// ---------------------------------------------------------------------------------------------
// Spark-Reblock: a per-head row order that groups tokens with similar (k + q/2) directions
// ---------------------------------------------------------------------------------------------

kernel void dk_spark_fill_identity_ord(device int* ord [[buffer(0)]], constant SolParams& p [[buffer(1)]],
                                       uint2 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(tg.x) * 256 + int(tid);
    if (t < p.T) {
        ord[long(tg.y) * p.T + t] = t;
    }
}

// Mean q and k per channel over up to 1024 tokens sampled uniformly from [sink_tok, T): each of
// the (at most 16) sampling chunks sums its tokens, then the chunk sums combine in chunk order.
// Grid B*H, 1024 threads (8 chunk slots x 128 channels).
kernel void dk_spark_qk_mean(device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
                             device float* qk_mean [[buffer(2)]], constant SolParams& p [[buffer(3)]],
                             uint tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float part[16 * 2 * SOL_HD];
    threadgroup int pcnt[16];
    const int bh = int(tg), batch = bh / p.H, head = bh % p.H;
    const int d = int(tid) & 127, slot = int(tid) >> 7;
    const int n = p.T - p.sink_tok;
    const int step = n > 1024 ? n / 1024 : 1;
    if (n > 0) {
        device const ushort* qb = q + batch * p.qs_b + head * p.qs_h + d;
        device const ushort* kb = k + batch * p.ks_b + head * p.ks_h + d;
        for (int ch = slot; ch < p.chunks; ch += 8) {
            float sq = 0.0f, sk = 0.0f;
            int c = 0;
            for (int i = ch * step; i < n; i += p.chunks * step) {
                const long t = p.sink_tok + i;
                sq += sol_cvt(qb[t * p.qs_t], p.is_f16);
                sk += sol_cvt(kb[t * p.ks_t], p.is_f16);
                ++c;
            }
            part[(ch * 2 + 0) * SOL_HD + d] = sq;
            part[(ch * 2 + 1) * SOL_HD + d] = sk;
            if (d == 0) {
                pcnt[ch] = c;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (slot != 0) {
        return;
    }
    float mq = 0.0f, mk = 0.0f;
    if (n > 0) {
        const float inv_n = 1.0f / float((n + step - 1) / step);
        for (int ch = 0; ch < p.chunks; ++ch) {
            if (pcnt[ch] > 0) {
                mq = fma(part[(ch * 2 + 0) * SOL_HD + d], inv_n, mq);
                mk = fma(part[(ch * 2 + 1) * SOL_HD + d], inv_n, mk);
            }
        }
    }
    qk_mean[(long(bh) * 2 + 0) * SOL_HD + d] = mq;
    qk_mean[(long(bh) * 2 + 1) * SOL_HD + d] = mk;
}

// 16 unit directions per head pooled from strided sub-populations of centred (k + q/2), with a
// fixed sign pattern when a pool is degenerate. Grid (16, B*H), 128 threads.
kernel void dk_spark_subspace_dirs(device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
                                   device const float* qk_mean [[buffer(2)]], device float* q_dirs [[buffer(3)]],
                                   constant SolParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                   uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float sRed[SOL_HD];
    const int dir = int(tg.x), bh = int(tg.y), batch = bh / p.H, head = bh % p.H, d = int(tid);
    const int n = p.T - p.sink_tok;
    const float qm = qk_mean[(long(bh) * 2 + 0) * SOL_HD + d];
    const float km = qk_mean[(long(bh) * 2 + 1) * SOL_HD + d];
    device const ushort* qb = q + batch * p.qs_b + head * p.qs_h + d;
    device const ushort* kb = k + batch * p.ks_b + head * p.ks_h + d;
    float acc = 0.0f;
    const int seg_len = max(1, n / 16);
    const int seg_start = min(dir * seg_len, max(0, n - 1));
    const int samples = min(32, n);
    const int stride = max(16, (n / max(1, samples)) & ~15);
    for (int s = 0; s < samples; ++s) {
        const int i = (seg_start + dir + s * stride) % n;
        const long t = p.sink_tok + i;
        const float dq = sol_cvt(qb[t * p.qs_t], p.is_f16) - qm;
        const float dk = sol_cvt(kb[t * p.ks_t], p.is_f16) - km;
        const float w = (s & 1) != 0 ? 0.75f : 1.25f;
        acc = fma(w, fma(0.5f, dq, dk), acc);
    }
    const float nrm2 = sol_sum128(acc * acc, sRed, d);
    float unit_d = acc * (1.0f / sqrt(max(nrm2, 1e-20f)));
    if (nrm2 < 1e-18f) {
        const int j = d >> 4;
        unit_d = (d & 15) == dir ? ((popcount(uint((dir & 7) & j)) & 1) != 0 ? -1.0f : 1.0f) * 0.35355339f : 0.0f;
    }
    q_dirs[(long(bh) * 16 + dir) * SOL_HD + d] = unit_d;
}

// One simdgroup per non-sink token: its 16 features (projections of the unit-normalized centred
// k + q/2 on the directions), normalized, as bf16; the identity permutation. Grid
// ((total_1024 + 8) / 8, B*H), 256 threads.
kernel void dk_spark_extract_features(device const ushort* q [[buffer(0)]], device const ushort* k [[buffer(1)]],
                                      device const float* qk_mean [[buffer(2)]],
                                      device const float* q_dirs [[buffer(3)]], device ushort* feat [[buffer(4)]],
                                      device int* perm [[buffer(5)]], constant SolParams& p [[buffer(6)]],
                                      uint2 tg [[threadgroup_position_in_grid]],
                                      uint tid [[thread_index_in_threadgroup]],
                                      uint sgi [[simdgroup_index_in_threadgroup]],
                                      uint sli [[thread_index_in_simdgroup]]) {
    threadgroup float sDirs[16 * SOL_HD];
    threadgroup float sMean[2 * SOL_HD];
    const int bh = int(tg.y), lane = int(sli);
    for (int i = int(tid); i < 2 * SOL_HD; i += 256) {
        sMean[i] = qk_mean[long(bh) * 2 * SOL_HD + i];
    }
    for (int i = int(tid); i < 16 * SOL_HD; i += 256) {
        sDirs[i] = q_dirs[long(bh) * 16 * SOL_HD + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int nn = p.n_nonsink;
    const int i = int(tg.x) * 8 + int(sgi);
    if (i == nn && lane < 16) {
        feat[(long(bh) * (nn + 1) + nn) * 16 + lane] = 0;
    }
    if (i >= p.total_1024) {
        return;
    }
    if (i >= nn) {
        if (lane == 0) {
            perm[long(bh) * p.total_1024 + i] = i;
        }
        return;
    }
    const int batch = bh / p.H, head = bh % p.H;
    const long t = p.sink_tok + i;
    device const ushort* qrow = q + batch * p.qs_b + t * p.qs_t + head * p.qs_h;
    device const ushort* krow = k + batch * p.ks_b + t * p.ks_t + head * p.ks_h;
    float dq[4], dk[4];
    float nq = 0.0f, nk = 0.0f;
    const int c0 = lane * 4;
    for (int m = 0; m < 4; ++m) {
        const int c = c0 + m;
        dq[m] = sol_cvt(qrow[c], p.is_f16) - sMean[c];
        dk[m] = sol_cvt(krow[c], p.is_f16) - sMean[SOL_HD + c];
        nq = fma(dq[m], dq[m], nq);
        nk = fma(dk[m], dk[m], nk);
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        nq += simd_shuffle_xor(nq, off);
        nk += simd_shuffle_xor(nk, off);
    }
    const float inv_nq = 1.0f / sqrt(max(nq, 1e-12f));
    const float inv_nk = 1.0f / sqrt(max(nk, 1e-12f));
    float u[4];
    for (int m = 0; m < 4; ++m) {
        u[m] = fma(0.5f * dq[m], inv_nq, dk[m] * inv_nk);
    }
    float proj[16];
    for (int f = 0; f < 16; ++f) {
        threadgroup const float* dr = sDirs + f * SOL_HD + c0;
        proj[f] = fma(u[3], dr[3], fma(u[2], dr[2], fma(u[1], dr[1], u[0] * dr[0])));
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        for (int f = 0; f < 16; ++f) {
            proj[f] += simd_shuffle_xor(proj[f], off);
        }
    }
    float my_feat = 0.0f;
    for (int f = 0; f < 16; ++f) {
        my_feat = lane == f ? proj[f] : my_feat;
    }
    float fnrm = my_feat * my_feat;
    for (ushort off = 8; off > 0; off >>= 1) {
        fnrm += simd_shuffle_xor(fnrm, off);
    }
    if (lane < 16) {
        feat[(long(bh) * (nn + 1) + i) * 16 + lane] = f_to_bf16(my_feat * (1.0f / sqrt(max(fnrm, 1e-24f))));
    }
    if (lane == 0) {
        perm[long(bh) * p.total_1024 + i] = i;
    }
}

// One window of `win` positions per group: the top direction of its rows' feature covariance
// (power iteration on a strided sample of up to 512 rows), then a 1024-bin histogram split that
// sends the lower half of the projections to the window's first half. Rows move stably: within a
// bin (and within the split bin's two sides) they keep their window order. Grid (windows, B*H),
// 256 threads.
kernel void dk_spark_split_coarse(device const ushort* feat [[buffer(0)]], device const int* perm_in [[buffer(1)]],
                                  device int* perm_out [[buffer(2)]], device ushort* bins_scratch [[buffer(3)]],
                                  constant SolParams& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]], uint sli [[thread_index_in_simdgroup]]) {
    threadgroup float rows[256 * 17];   // the sampled rows, then hist [1024] and off [1024]
    threadgroup float sSum[16];
    threadgroup float sCov[256];
    threadgroup float sV[16];
    threadgroup uint sSplit[4];         // left_base, need_left, split rows seen, split_bin
    threadgroup ushort sB[256];
    threadgroup atomic_uint* hist = (threadgroup atomic_uint*)rows;
    threadgroup atomic_uint* off = hist + 1024;

    const int W = p.win;
    const int p0 = int(tg.x) * W;
    const int cnt = min(p.n_nonsink - p0, W);
    if (cnt <= 0) {
        return;
    }
    const int bh = int(tg.y);
    device const int* src = perm_in + long(bh) * p.total_1024 + p0;
    device int* dst = perm_out + long(bh) * p.total_1024 + p0;
    device ushort* my_bins = bins_scratch + long(bh) * p.total_1024 + p0;
    const int half_w = W >> 1;
    if (cnt <= half_w) {
        for (int i = int(tid); i < cnt; i += 256) {
            dst[i] = src[i];
        }
        return;
    }
    device const ushort* fr = feat + long(bh) * (p.n_nonsink + 1) * 16;
    const int r = int(tid) >> 4, c = int(tid) & 15;
    float cov_rc = 0.0f, sum_c = 0.0f;
    const int sample_step = cnt > 512 ? cnt / 512 : 1;
    const int sample_cnt = min(512, cnt / sample_step);
    for (int base = 0; base < sample_cnt; base += 256) {
        const int chunk = min(256, sample_cnt - base);
        for (int e = int(tid); e < chunk * 16; e += 256) {
            const int ri = e >> 4, dd = e & 15;
            const int id = src[(base + ri) * sample_step];
            rows[ri * 17 + dd] = bf16_to_f(fr[long(id) * 16 + dd]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int j = 0; j < chunk; ++j) {
            const float vr = rows[j * 17 + r];
            const float vc = rows[j * 17 + c];
            cov_rc = fma(vr, vc, cov_rc);
            if (r == 0) {
                sum_c += vc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    sCov[tid] = cov_rc;
    if (r == 0) {
        sSum[c] = sum_c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 32) {
        const int ln = int(sli) & 15;
        const float md = sSum[ln] / float(max(sample_cnt, 1));
        float cv[16], v = 0.0f;
        for (int e = 0; e < 16; ++e) {
            cv[e] = fma(-md, sSum[e], sCov[ln * 16 + e]);
            v += cv[e];
        }
        for (int it = 0; it < 16; ++it) {
            float nv = 0.0f;
            for (int e = 0; e < 16; ++e) {
                nv = fma(cv[e], simd_shuffle(v, ushort(e)), nv);
            }
            float nrm = nv * nv;
            for (ushort o = 1; o < 16; o <<= 1) {
                nrm += simd_shuffle_xor(nrm, o);
            }
            v = nv * (1.0f / sqrt(max(nrm, 1e-30f)));
        }
        if (tid < 16) {
            sV[tid] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int b = int(tid); b < 1024; b += 256) {
        atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = int(tid); i < cnt; i += 256) {
        const int id = src[i];
        float dot = 0.0f;
        for (int dd = 0; dd < 16; ++dd) {
            dot = fma(bf16_to_f(fr[long(id) * 16 + dd]), sV[dd], dot);
        }
        const ushort bin = ushort(clamp(int(rint((dot + 1.0f) * 511.5f)), 0, 1023));
        my_bins[i] = bin;
        atomic_fetch_add_explicit(&hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint cur = 0, split_bin = 1023, left_base = 0, need_left = 0, split_hist = 0;
        bool found = false;
        for (int b = 0; b < 1024; ++b) {
            const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            if (!found && cur + h >= uint(half_w)) {
                split_bin = uint(b);
                left_base = cur;
                need_left = uint(half_w) - cur;
                split_hist = h;
                found = true;
            }
            cur += h;
        }
        const uint right_shift = uint(half_w) + (split_hist - need_left) - (left_base + split_hist);
        cur = 0;
        for (int b = 0; b < 1024; ++b) {
            const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
            uint o = cur;
            if (uint(b) == split_bin) {
                o = 0;
            } else if (uint(b) > split_bin) {
                o = cur + right_shift;
            }
            atomic_store_explicit(&off[b], o, memory_order_relaxed);
            cur += h;
        }
        sSplit[0] = left_base;
        sSplit[1] = need_left;
        sSplit[2] = 0;
        sSplit[3] = split_bin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint split_bin = sSplit[3], left_base = sSplit[0], need_left = sSplit[1];
    for (int i0 = 0; i0 < cnt; i0 += 256) {
        const int i = i0 + int(tid);
        const ushort bin = i < cnt ? my_bins[i] : ushort(0xffff);
        sB[tid] = bin;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint rank = 0;
        for (int j = 0; j < int(tid); ++j) {
            rank += sB[j] == bin ? 1u : 0u;
        }
        uint pos = 0;
        if (i < cnt) {
            if (uint(bin) != split_bin) {
                pos = atomic_load_explicit(&off[bin], memory_order_relaxed) + rank;
            } else {
                const uint kk = sSplit[2] + rank;
                pos = kk < need_left ? left_base + kk : uint(half_w) + (kk - need_left);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (i < cnt) {
            dst[pos] = src[i];
            if (uint(bin) != split_bin) {
                atomic_fetch_add_explicit(&off[bin], 1u, memory_order_relaxed);
            }
        }
        if (tid == 0) {
            uint n_split = 0;
            for (int j = 0; j < 256; ++j) {
                n_split += uint(sB[j]) == split_bin ? 1u : 0u;
            }
            sSplit[2] += n_split;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// The last levels of the grouping tree, one 1024-slot node per group (perm updated in place):
// four levels of aligned windows (1024 .. 128 slots); each window's rows (bf16 features x127 as
// int8) give an exact integer covariance, power iteration gives its top direction, and a bitonic
// sort of (projection | slot) keys orders the window, whose halves are the next level's windows.
// Grid (total / 1024, B*H), 512 threads.
kernel void dk_sol_group_leaves(device const ushort* feat [[buffer(0)]], device int* perm [[buffer(1)]],
                                constant SolParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]], uint sli [[thread_index_in_simdgroup]]) {
    threadgroup char sF[1024 * 16];
    threadgroup uint sKey[1024];
    threadgroup int sId[1024];
    threadgroup float sV[8 * 16];
    const int n = p.n_nonsink;
    const int p0 = int(tg.x) * 1024, m = min(n - p0, 1024);
    if (m <= SOL_BLK) {
        return;
    }
    device int* outp = perm + long(tg.y) * p.total_1024 + p0;
    device const ushort* fr = feat + long(tg.y) * (n + 1) * 16;
    for (int j = int(tid); j < 1024; j += 512) {
        sKey[j] = j < m ? uint(j) : 0xffffffffu;
        if (j < m) {
            sId[j] = outp[j];
        }
    }
    if (tid < 16) {
        sF[1023 * 16 + tid] = 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = int(tid); e < m * 16; e += 512) {
        const float x = bf16_to_f(fr[long(sId[e >> 4]) * 16 + (e & 15)]);
        sF[e] = char(int(rint(clamp(x, -1.0f, 1.0f) * 127.0f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int W = 1024, sh = 10; W > SOL_BLK; W >>= 1, --sh) {
        if (tid < 128) {
            const int wn = int(tid) >> 4, dd = int(tid) & 15;
            const int a = wn * W, cntw = min(m - a, W);
            const bool act = wn < 1024 / W && cntw > SOL_BLK;
            int g[16];
            int colsum = 0;
            for (int e = 0; e < 16; ++e) {
                g[e] = 0;
            }
            if (act) {
                for (int i = a; i < a + cntw; ++i) {
                    threadgroup const char* fx = sF + (sKey[i] & 1023u) * 16;
                    const int xd = int(fx[dd]);
                    colsum += xd;
                    for (int e = 0; e < 16; ++e) {
                        g[e] += xd * int(fx[e]);
                    }
                }
            }
            const int base = int(sli) & 16;
            const float md = float(colsum) / float(max(cntw, 1));
            float cv[16], v = 0.0f;
            for (int e = 0; e < 16; ++e) {
                const float se = float(simd_shuffle(colsum, ushort(base + e)));
                cv[e] = fma(-md, se, float(g[e])) * (1.0f / (127.0f * 127.0f));
                v += cv[e];
            }
            for (int it = 0; it < 16; ++it) {
                float nv = 0.0f;
                for (int e = 0; e < 16; ++e) {
                    nv = fma(cv[e], simd_shuffle(v, ushort(base + e)), nv);
                }
                float nrm = nv * nv;
                for (ushort o = 1; o < 16; o <<= 1) {
                    nrm += simd_shuffle_xor(nrm, o);
                }
                v = nv * (1.0f / sqrt(max(nrm, 1e-30f)));
            }
            if (act) {
                sV[wn * 16 + dd] = v;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int pp = int(tid); pp < m; pp += 512) {
            const int w = pp >> sh;
            const uint slot = sKey[pp] & 1023u;
            float dot = 0.0f;
            if (min(m - w * W, W) > SOL_BLK) {
                for (int dd = 0; dd < 16; ++dd) {
                    dot = fma(float(sF[slot * 16 + dd]), sV[w * 16 + dd], dot);
                }
            }
            sKey[pp] = uint(clamp(int(rint(dot * (32000.0f / 127.0f))) + 32768, 0, 65535)) << 10 | slot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int kk = 2; kk <= W; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                const int t = int(tid);
                const int lo = ((t & ~(j - 1)) << 1) | (t & (j - 1)), hi = lo | j;
                const uint x = sKey[lo], y = sKey[hi];
                if ((x > y) == (kk == W || (lo & kk) == 0)) {
                    sKey[lo] = y;
                    sKey[hi] = x;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    for (int pp = int(tid); pp < m; pp += 512) {
        outp[pp] = sId[sKey[pp] & 1023u];
    }
}

kernel void dk_spark_finalize_ord(device const int* perm [[buffer(0)]], device int* ord [[buffer(1)]],
                                  constant SolParams& p [[buffer(2)]], uint2 tg [[threadgroup_position_in_grid]],
                                  uint tid [[thread_index_in_threadgroup]]) {
    const int t = int(tg.x) * 256 + int(tid);
    if (t >= p.T) {
        return;
    }
    const long bh = long(tg.y);
    ord[bh * p.T + t] = t < p.sink_tok ? t : p.sink_tok + perm[bh * p.total_1024 + (t - p.sink_tok)];
}
