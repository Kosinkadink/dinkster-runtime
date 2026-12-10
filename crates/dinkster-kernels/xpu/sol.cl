// Sol-Attn and Spark-Attn block-sparse attention (cuda/ck/sage_attention/sol_attn*.cu).
//
// Stages, in the CUDA order over one caller-allocated workspace (slot offsets: sol.rs `Plan`):
//   preprocess  quantize Q / K / V to INT8, pool K / V per 64-key block, routing threshold
//   vtranspose  INT8 V^T tiles for the exact stage's P.V operand
//   route       each query block's routed key blocks; approximate tail from the centroids
//   exact       walk each routed list, resuming route's online softmax
// Spark-Attn adds a per-head row order (Spark-Reblock: 16-D features, coarse median splits and
// 1024-row leaf grouping) and the per-row summary tail (Spark-Reweight: every unrouted key block
// as one virtual key whose bias carries the block's softmax mass).
//
// Carrier layouts. Row-major ones keep the natural channel order (CUDA permutes channels and
// keys to feed its MMA fragments; the values are the same):
//   qiP  [B, T, H, 128] int8, qs [B, T, H] f32, cen8 [B*H, NQ, 128] int8, vcT [B*H, 128, NPAD] bf16
// Tiles the XMX DPAS reads as its B operand are packed so one sub-group block read fetches it:
//   K tile (kiP per 64-key block, kciP / skiP per 64 pooled blocks), 8 KB: 16 sub-tiles of 512 B,
//     sub-tile (n, kc) = keys 16n..16n+15 x channels 32kc..32kc+31, dword i of lane j at
//     i * 16 + j holding channels 32kc + 4i..+3 of key 16n + j (sol_kpk).
//   V^T tile (vTi per 64-key block, svT per 64 pooled blocks), 8 KB: sub-tile (kk, nc) = key
//     positions 32kk..32kk+31 x channels 16nc..16nc+15, dword i of lane j holding positions
//     32kk + 4i..+3 of channel 16nc + j. Position x holds key (x & 32) | (x & 1) << 4 | (x >> 1 & 15):
//     the score tile's lane j holds keys j and 16 + j of each 32, so packing them as one u8 pair
//     gives the P.V A operand without any lane exchange (sol_vpk).
// Everything else follows the CUDA layouts (ksb [B*H, Tp] (scale, bias) pairs, the routed lists
// [B*H, NQ, NTB] u16, the handover state, the pooled statistics).

// The route and exact stages need 16-wide DPAS; sol.rs runs exact attention on devices without it
// (stream_supports_xmx16), so the whole program is built only where the extensions exist.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)

#define SOL_HD 128
#define SOL_BLK 64
#define SOL_NEG (-3.0e38f)
#define SOL_ATTR __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))

inline float sol_ld(const __global ushort* p, long i, int f16) { return f16 ? f16_to_f32(p[i]) : bf16_to_f32(p[i]); }
// Eight consecutive elements as f32.
inline float8 sol_ld8(const __global ushort* p, long i, int f16) {
    return f16 ? vload_half8(0, (const __global half*)(p + i)) : as_float8(convert_uint8(vload8(0, p + i)) << 16);
}
inline ushort sol_cvt(float x, int f16) { return f16 ? f32_to_f16(x) : f32_to_bf16(x); }

// Valid tokens at the front of 64-block n (CUDA block_len_of).
inline int sol_block_len(const __global int* blen, int n, int T) {
    const int rem = min(SOL_BLK, T - n * SOL_BLK);
    return blen ? min(rem, max(1, blen[n])) : rem;
}

// Round to nearest even, saturate to [-127, 127] (CUDA sol::q8).
inline char sol_q8(float x, float inv) { return (char)clamp(convert_int_sat_rte(x * inv), -127, 127); }

// Byte offset of (key, channel) within a packed K tile.
inline int sol_kpk(int key, int c) {
    return ((((key >> 4) * 4 + (c >> 5)) * 8 + ((c >> 2) & 7)) * 16 + (key & 15)) * 4 + (c & 3);
}

// Byte offset of (channel, key) within a packed V^T tile.
inline int sol_vpk(int c, int key) {
    const int x = (key & 32) | ((key & 15) << 1) | ((key >> 4) & 1);
    return ((((x >> 5) * 8 + (c >> 4)) * 8 + ((x >> 2) & 7)) * 16 + (c & 15)) * 4 + (x & 3);
}

// Key held by position x of a V^T tile.
inline int sol_vkey(int x) { return (x & 32) | ((x & 1) << 4) | ((x >> 1) & 15); }

inline float8 sol_sg_max8(float8 x) {
    return (float8)(sub_group_reduce_max(x.s0), sub_group_reduce_max(x.s1), sub_group_reduce_max(x.s2),
                    sub_group_reduce_max(x.s3), sub_group_reduce_max(x.s4), sub_group_reduce_max(x.s5),
                    sub_group_reduce_max(x.s6), sub_group_reduce_max(x.s7));
}

inline int8 sol_sg_sum8i(int8 x) {
    return (int8)(sub_group_reduce_add(x.s0), sub_group_reduce_add(x.s1), sub_group_reduce_add(x.s2),
                  sub_group_reduce_add(x.s3), sub_group_reduce_add(x.s4), sub_group_reduce_add(x.s5),
                  sub_group_reduce_add(x.s6), sub_group_reduce_add(x.s7));
}

// Q / centroid rows as the INT8 DPAS A operand: lane j holds channels 32kc + 2j, +1 of each of the
// 8 rows starting at row r0 (rows clamped to last).
inline short8 sol_load_a(const __global char* base, long row_stride, int r0, int last, int kc, int lane) {
    short t[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = min(r0 + m, last);
        t[m] = as_short(vload2(0, base + (long)r * row_stride + kc * 32 + lane * 2));
    }
    return vload8(0, t);
}

// ---------------------------------------------------------------------------------------------
// Preprocess (sol_attn_preprocess.cu)
// ---------------------------------------------------------------------------------------------

// Pass 1: block K mean, block V sum and |max| (vbmax [B*H, NTB, 128], the V^T slot before
// vtranspose fills it). One 16-lane sub-group per (pooled block, b*h), each lane 8 channels;
// rows are summed in order, as CUDA does.
SOL_ATTR __kernel void sol_reduce_kv(const __global ushort* k, const __global ushort* v, __global float* kc,
                                     __global ushort* vcT, __global float* vbmax, const __global int* blen, int T,
                                     int H, int NTB, int NPAD, long sb, long st, long sh, long vb, long vt, long vh,
                                     const __global int* ord, int f16) {
    const int n = get_group_id(0) * 8 + get_sub_group_id(), bh = get_group_id(1);
    const int c0 = get_sub_group_local_id() * 8;
    const int batch = bh / H, head = bh % H;
    const long o = ((long)bh * NPAD + n) * SOL_HD + c0;
    if (n >= NPAD) return;
    float8 sk = (float8)(0.f), sv = (float8)(0.f), av = (float8)(0.f);
    if (n < NTB) {
        const int t0 = n * SOL_BLK, len = sol_block_len(blen, n, T);
#pragma unroll 8
        for (int i = 0; i < len; ++i) {
            const long row = ord ? ord[(long)bh * T + t0 + i] : t0 + i;
            const float8 vv = sol_ld8(v, batch * vb + row * vt + head * vh + c0, f16);
            sk += sol_ld8(k, batch * sb + row * st + head * sh + c0, f16);
            sv += vv;
            av = fmax(av, fabs(vv));
        }
        sk /= (float)len;
        vstore8(av, 0, vbmax + ((long)bh * NTB + n) * SOL_HD + c0);
    }
    vstore8(sk, 0, kc + o);
    float svs[8];
    vstore8(sv, 0, svs);
    for (int i = 0; i < 8; ++i) vcT[((long)bh * SOL_HD + c0 + i) * NPAD + n] = f32_to_bf16(svs[i]);
}

// Pass 2: K mean over the pooled blocks and their variance; V's |max| -> per-channel scale.
__kernel void sol_pooled_stats(const __global float* kc, __global float* kmean, const __global float* vbmax,
                               __global float* vsc, __global float* kcvar, int NTB, int NPAD) {
    const int bh = get_group_id(0), d = get_local_id(0);
    float sm = 0.f, ss = 0.f, va = 0.f;
    for (int n = 0; n < NTB; ++n) {
        const float x = kc[((long)bh * NPAD + n) * SOL_HD + d];
        sm += x;
        ss = fma(x, x, ss);
        va = fmax(va, vbmax[((long)bh * NTB + n) * SOL_HD + d]);
    }
    const float m = sm / (float)NTB;
    kmean[(long)bh * SOL_HD + d] = m;
    vsc[(long)bh * SOL_HD + d] = fmax(va / 127.0f, 1e-8f);
    kcvar[(long)bh * SOL_HD + d] = fmax(ss / (float)NTB - m * m, 0.f);
}

// Pass 3: centre and quantize the pooled keys into packed K tiles.
__kernel void sol_pooled_quant(const __global float* kc, const __global float* kmean, __global char* kciP,
                               __global float* kcs, int NTB, int NPAD) {
    const int n = get_group_id(0), bh = get_group_id(1), d = get_local_id(0);
    const bool live = n < NTB;
    const float x = live ? kc[((long)bh * NPAD + n) * SOL_HD + d] - kmean[(long)bh * SOL_HD + d] : 0.f;
    const float sc = fmax(work_group_reduce_max(fabs(x)) / 127.0f, 1e-12f);
    if (d == 0) kcs[(long)bh * NPAD + n] = live ? sc : 0.f;
    kciP[((long)bh * NPAD + (n & ~63)) * SOL_HD + sol_kpk(n & 63, d)] = live ? sol_q8(x, 1.f / sc) : (char)0;
}

// Stages rows 0..len-1 of a 64-token block (source rows through ord when given) as f32; zeros past len.
inline void sol_stage64(__local float* tile, const __global ushort* x, long xb, long xs, long xh, int batch,
                        int head, int bh, int T, int t0, int len, const __global int* ord, int f16) {
#pragma unroll
    for (int idx = get_local_id(0); idx < SOL_BLK * SOL_HD / 8; idx += 128) {
        const int t = idx >> 4, c0 = (idx & 15) * 8;
        float8 val = (float8)(0.f);
        if (t < len) {
            const long row = ord ? ord[(long)bh * T + t0 + t] : t0 + t;
            val = sol_ld8(x, batch * xb + row * xs + head * xh + c0, f16);
        }
        vstore8(val, 0, tile + t * SOL_HD + c0);
    }
}

// Pass 4: quantize Q per token, the block centroid, its routing threshold and the f32 block mean.
SOL_ATTR __kernel void sol_prep_q(const __global ushort* q, const __global float* kcvar, __global char* qiP,
                                  __global float* qs, __global float* thr, __global char* cen8, __global float* cens,
                                  __global float* qmean, const __global int* blen, int T, int H, int NQ, float tau,
                                  float log2s, long sb, long st, long sh, const __global int* ord, int f16) {
    __local float sQ[SOL_BLK * SOL_HD];
    const int qb = get_group_id(0), bh = get_group_id(1), d = get_local_id(0);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int batch = bh / H, head = bh % H;
    const int t0 = qb * SOL_BLK, len = sol_block_len(blen, qb, T), nrows = min(SOL_BLK, T - t0);
    sol_stage64(sQ, q, sb, st, sh, batch, head, bh, T, t0, len, ord, f16);
    barrier(CLK_LOCAL_MEM_FENCE);
    const long tok0 = (long)batch * T + t0;
    for (int t = sg; t < nrows; t += 8) {
        const float8 x = vload8(0, sQ + t * SOL_HD + lane * 8);
        const float8 ax = fabs(x);
        const float a = sub_group_reduce_max(fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)),
                                                  fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7))));
        const bool live = t < len;
        const float sc = live ? fmax(a / 127.0f, 1e-8f) : 0.f;
        const float inv = live ? 1.f / sc : 0.f;
        if (lane == 0) qs[(tok0 + t) * H + head] = sc;
        char8 o8 = (char8)(sol_q8(x.s0, inv), sol_q8(x.s1, inv), sol_q8(x.s2, inv), sol_q8(x.s3, inv),
                           sol_q8(x.s4, inv), sol_q8(x.s5, inv), sol_q8(x.s6, inv), sol_q8(x.s7, inv));
        vstore8(o8, 0, qiP + ((tok0 + t) * H + head) * SOL_HD + lane * 8);
    }
    float c = 0.f;
#pragma unroll 8
    for (int t = 0; t < len; ++t) c += sQ[t * SOL_HD + d];
    c /= (float)len;
    const float csc = fmax(work_group_reduce_max(fabs(c)) / 127.0f, 1e-8f);
    const long qrow = (long)bh * NQ + qb;
    cen8[qrow * SOL_HD + d] = sol_q8(c, 1.f / csc);
    if (d == 0) cens[qrow] = csc;
    qmean[qrow * SOL_HD + d] = c;
    const float var = work_group_reduce_add(c * c * kcvar[(long)bh * SOL_HD + d]);
    if (d == 0) thr[qrow] = tau * sqrt(var * log2s * log2s + 1e-6f);
}

// Pass 5: centre K by kmean, per-key scale and (scale, bias), packed int8 tile.
SOL_ATTR __kernel void sol_prep_k(const __global ushort* k, const __global float* kmean, __global char* kiP,
                                  __global float2* ksb, const __global float* kbias, const __global int* blen, int T,
                                  int Tp, int H, long sb, long st, long sh, const __global int* ord, int f16) {
    __local float sK[SOL_BLK * SOL_HD];
    __local char sq[SOL_BLK * SOL_HD];
    const int n = get_group_id(0), bh = get_group_id(1);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int batch = bh / H, head = bh % H;
    const int t0 = n * SOL_BLK, len = sol_block_len(blen, n, T);
    sol_stage64(sK, k, sb, st, sh, batch, head, bh, T, t0, len, ord, f16);
    barrier(CLK_LOCAL_MEM_FENCE);
    const long dst0 = (long)bh * Tp + n * SOL_BLK;
    const float8 km = vload8(0, kmean + (long)bh * SOL_HD + lane * 8);
    for (int p = sg; p < SOL_BLK; p += 8) {
        const bool live = p < len;
        const float8 x = vload8(0, sK + p * SOL_HD + lane * 8) - km;
        const float8 ax = fabs(x);
        const float a = sub_group_reduce_max(fmax(fmax(fmax(ax.s0, ax.s1), fmax(ax.s2, ax.s3)),
                                                  fmax(fmax(ax.s4, ax.s5), fmax(ax.s6, ax.s7))));
        const float sc = fmax(a / 127.0f, 1e-8f);
        const float bias = (kbias && live) ? kbias[(long)batch * T + t0 + p] : 0.f;
        if (lane == 0) ksb[dst0 + p] = (float2)(live ? sc : 0.f, live ? bias : SOL_NEG);
        const float inv = 1.f / sc;
        char8 o8 = (char8)(0);
        if (live)
            o8 = (char8)(sol_q8(x.s0, inv), sol_q8(x.s1, inv), sol_q8(x.s2, inv), sol_q8(x.s3, inv),
                         sol_q8(x.s4, inv), sol_q8(x.s5, inv), sol_q8(x.s6, inv), sol_q8(x.s7, inv));
        vstore8(o8, 0, sq + p * SOL_HD + lane * 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global uint* dst = (__global uint*)(kiP + dst0 * SOL_HD);
    for (int w = get_local_id(0); w < SOL_BLK * SOL_HD / 4; w += 128) {
        const int sub = w >> 7, i = (w >> 4) & 7, j = w & 15;
        const int key = (sub >> 2) * 16 + j, c0 = (sub & 3) * 32 + i * 4;
        dst[w] = as_uint(vload4(0, sq + key * SOL_HD + c0));
    }
}

// INT8 V^T tiles: q8(v / vsc), one group per (64-key block, b*h).
SOL_ATTR __kernel void sol_vtranspose(const __global ushort* v, const __global float* vsc, __global char* vT, int T,
                                      int Tp, int H, long sb, long st, long sh, const __global int* ord, int f16) {
    __local char sv[SOL_BLK * SOL_HD];
    const int n = get_group_id(0), bh = get_group_id(1);
    const int batch = bh / H, head = bh % H;
#pragma unroll
    for (int idx = get_local_id(0); idx < SOL_BLK * SOL_HD / 8; idx += 128) {
        const int t = idx >> 4, c0 = (idx & 15) * 8, tok = n * SOL_BLK + t;
        char8 qv = (char8)(0);
        if (tok < T) {
            const long row = ord ? ord[(long)bh * T + tok] : tok;
            const float8 x = sol_ld8(v, batch * sb + row * st + head * sh + c0, f16);
            const float8 inv = 1.f / vload8(0, vsc + (long)bh * SOL_HD + c0);
            qv = (char8)(sol_q8(x.s0, inv.s0), sol_q8(x.s1, inv.s1), sol_q8(x.s2, inv.s2), sol_q8(x.s3, inv.s3),
                         sol_q8(x.s4, inv.s4), sol_q8(x.s5, inv.s5), sol_q8(x.s6, inv.s6), sol_q8(x.s7, inv.s7));
        }
        vstore8(qv, 0, sv + t * SOL_HD + c0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    __global uint* dst = (__global uint*)(vT + (long)bh * SOL_HD * Tp + (long)n * SOL_BLK * SOL_HD);
    for (int w = get_local_id(0); w < SOL_BLK * SOL_HD / 4; w += 128) {
        const int sub = w >> 7, i = (w >> 4) & 7, j = w & 15;
        const int c = (sub & 7) * 16 + j, x0 = (sub >> 3) * 32 + i * 4;
        dst[w] = as_uint((char4)(sv[sol_vkey(x0) * SOL_HD + c], sv[sol_vkey(x0 + 1) * SOL_HD + c],
                                 sv[sol_vkey(x0 + 2) * SOL_HD + c], sv[sol_vkey(x0 + 3) * SOL_HD + c]));
    }
}

// ---------------------------------------------------------------------------------------------
// Summary tail (Spark-Reweight; sol_attn_preprocess.cu prep_anchor / prep_summary)
// ---------------------------------------------------------------------------------------------

// The mean query of each head from the query block means.
__kernel void sol_anchor(const __global float* qmean, __global float* anchor, int T, int NQ) {
    const int bh = get_group_id(0), d = get_local_id(0);
    float sum = 0.f;
    for (int n = 0; n < NQ; ++n)
        sum = fma(qmean[((long)bh * NQ + n) * SOL_HD + d], (float)min(SOL_BLK, T - n * SOL_BLK), sum);
    anchor[(long)bh * SOL_HD + d] = sum / (float)T;
}

// One summary key per key block: with w = softmax(a . k_i) over the block's keys (a the mean query),
// key = sum w_i k_i, value = sum w_i v_i, log2 mass = log2 sum 2^(a . k_i) - a . key. Written as key
// n & 63 of packed tile n >> 6 (skiP, svT) with (scale, log2 mass) in sksb.
SOL_ATTR __kernel void sol_summary(const __global char* kiP, const __global float2* ksb, const __global char* vTi,
                                   const __global float* anchor, __global char* skiP, __global float2* sksb,
                                   __global char* svT, int T, int Tp, int NTB, int NPAD, float log2s) {
    __local uint4 sKp[SOL_BLK * SOL_HD / 16];  // the block's packed K tile
    __local uint4 sVp[SOL_BLK * SOL_HD / 16];  // and V^T tile
    __local float sks[SOL_BLK];
    __local float sw[SOL_BLK];
    __local float sred[2];
    const int n = get_group_id(0), bh = get_group_id(1), d = get_local_id(0);
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int slot = n & 63;
    __global char* kdst = skiP + ((long)bh * NPAD + (n & ~63)) * SOL_HD;
    __global char* vdst = svT + (long)bh * SOL_HD * NPAD + (long)(n >> 6) * SOL_BLK * SOL_HD;
    if (n >= NTB) {
        kdst[sol_kpk(slot, d)] = 0;
        vdst[sol_vpk(d, slot)] = 0;
        if (d == 0) sksb[(long)bh * NPAD + n] = (float2)(0.f, SOL_NEG);
        return;
    }
    const int len = min(SOL_BLK, T - n * SOL_BLK);
    const long row0 = (long)bh * Tp + (long)n * SOL_BLK;
    const __global uint4* ksrc = (const __global uint4*)(kiP + row0 * SOL_HD);
    const __global uint4* vsrc = (const __global uint4*)(vTi + (long)bh * SOL_HD * Tp + (long)n * SOL_BLK * SOL_HD);
    for (int j = 0; j < 4; ++j) {
        sKp[d + 128 * j] = ksrc[d + 128 * j];
        sVp[d + 128 * j] = vsrc[d + 128 * j];
    }
    const __local char* sK = (const __local char*)sKp;
    const __local char* sV = (const __local char*)sVp;
    if (d < SOL_BLK) sks[d] = ksb[row0 + d].x;
    barrier(CLK_LOCAL_MEM_FENCE);
    const __global float* a = anchor + (long)bh * SOL_HD;
    for (int p = sg; p < SOL_BLK; p += 8) {
        float dot = 0.f;
        for (int i = 0; i < 8; ++i) dot = fma(a[lane * 8 + i], (float)sK[sol_kpk(p, lane * 8 + i)], dot);
        dot = sub_group_reduce_add(dot);
        if (lane == 0) sw[p] = dot * sks[p] * log2s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d == 0) {
        float m = SOL_NEG, den = 0.f;
        for (int j = 0; j < len; ++j) m = fmax(m, sw[j]);
        for (int j = 0; j < SOL_BLK; ++j) {  // the dead rows of a ragged block carry no weight
            const float w = j < len ? exp2(sw[j] - m) : 0.f;
            sw[j] = w;
            den += w;
        }
        sred[0] = m;
        sred[1] = den;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float wmax = sred[0], wden = sred[1];
    float sk = 0.f, sv = 0.f;
    for (int p = 0; p < SOL_BLK; ++p) sk = fma(sw[p] * sks[p], (float)sK[sol_kpk(p, d)], sk);
    for (int j = 0; j < SOL_BLK; ++j) sv = fma(sw[j], (float)sV[sol_vpk(d, j)], sv);
    sk /= wden;
    sv /= wden;
    const float adot = work_group_reduce_add(a[d] * sk);
    const float sc = fmax(work_group_reduce_max(fabs(sk)) / 127.0f, 1e-12f);
    kdst[sol_kpk(slot, d)] = sol_q8(sk, 1.f / sc);
    if (d == 0) sksb[(long)bh * NPAD + n] = (float2)(sc, wmax + log2(wden) - adot * log2s);
    vdst[sol_vpk(d, slot)] = sol_q8(sv, 1.f);
}

// ---------------------------------------------------------------------------------------------
// Route (sol_attn_route.cu)
// ---------------------------------------------------------------------------------------------

// 8 query centroids per group (one sub-group) against the pooled keys, 64 blocks at a time:
// proxy QK on INT8 DPAS, the pooled tail's P.V on BF16 DPAS. Emits per (b*h, query block) the
// routed list (sinks first, then ascending block ids) and the tail's softmax state in the exact
// stage's units (o / vsc, o and l both x255). scores_only: the top-k pass, which writes each row's
// FP16 pooled scores into blk_idx instead. cand_bits (summary tail): the unrouted non-sink blocks.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void sol_route(const __global char* cen8, const __global float* cens, const __global char* kciP,
                                 const __global float* kcs, const __global ushort* vcT, const __global float* vsc,
                                 const __global float* thr_in, __global ushort* blk_idx, __global int* blk_cnt,
                                 __global ushort* o_part, __global float* m_part, __global float* l_part,
                                 __global uint* cand_bits, const __global int* blen, int tail, int T, int NTB,
                                 int NPAD, int NQ, int sink_s, int sink_e, int sink_qs, int sink_qe, int diag_lo,
                                 int diag_span, float scale_log2, int scores_only) {
    const int lane = get_sub_group_local_id();
    const int bh = get_group_id(1);
    const int q0 = get_group_id(0) * 8;
    const __global char* cbase = cen8 + (long)bh * NQ * SOL_HD;
    short8 qa[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) qa[kc] = sol_load_a(cbase, SOL_HD, q0, NQ - 1, kc, lane);
    float qsc[8], thr[8];
    bool live[8], qsink[8];
    int cnt[8];
    const int S = max(0, min(sink_e, NTB) - sink_s);
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = min(q0 + m, NQ - 1);
        live[m] = q0 + m < NQ;
        qsc[m] = live[m] ? cens[(long)bh * NQ + r] * scale_log2 : 0.f;
        thr[m] = live[m] ? thr_in[(long)bh * NQ + r] : 0.f;
        qsink[m] = live[m] && q0 + m >= sink_qs && q0 + m < sink_qe;
        cnt[m] = live[m] ? S : 0;
        if (live[m] && !scores_only) {
            __global ushort* row = blk_idx + ((long)bh * NQ + q0 + m) * NTB;
            for (int i = lane; i < S; i += 16) row[i] = (ushort)(sink_s + i);
        }
    }
    float8 o[8];
#pragma unroll
    for (int nc = 0; nc < 8; ++nc) o[nc] = (float8)(0.f);
    float m_r[8], l_r[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        m_r[m] = SOL_NEG;
        l_r[m] = 0.f;
    }
    const int W = (NTB + 31) >> 5;

    for (int gs = 0; gs < NTB; gs += SOL_BLK) {
        const __global uint* kt = (const __global uint*)(kciP + ((long)bh * NPAD + gs) * SOL_HD);
        int sacc[4][8];
        float ks[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            int8 acc = (int8)(0);
#pragma unroll
            for (int kc = 0; kc < 4; ++kc)
                acc = intel_sub_group_i8_i8_matrix_mad_k32(
                    qa[kc], as_int8(intel_sub_group_block_read8(kt + (n * 4 + kc) * 128)), acc);
            vstore8(acc, 0, sacc[n]);
            ks[n] = kcs[(long)bh * NPAD + gs + n * 16 + lane];
        }
        if (scores_only) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int b = gs + n * 16 + lane;
#pragma unroll
                for (int m = 0; m < 8; ++m)
                    if (live[m] && b < NTB)  // the same expression the routing pass compares
                        vstore_half_rte((float)sacc[n][m] * qsc[m] * ks[n], ((long)bh * NQ + q0 + m) * NTB + b,
                                        (__global half*)blk_idx);
            }
            continue;
        }
        float lenb[4];
        float pv[4][8];
        uint wb[8][2];
#pragma unroll
        for (int m = 0; m < 8; ++m) wb[m][0] = wb[m][1] = 0u;
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int b = gs + n * 16 + lane;
            lenb[n] = b < NTB ? (float)sol_block_len(blen, b, T) : 0.f;
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const bool valid = live[m] && b < NTB;
                const bool pre = valid && b >= sink_s && b < sink_e;
                const float score = valid ? (float)sacc[n][m] * qsc[m] * ks[n] : SOL_NEG;
                const bool routed = valid && (score >= thr[m] || (uint)(b - (q0 + m) - diag_lo) <= (uint)diag_span);
                const bool cand = !pre && (qsink[m] ? valid : routed);
                const int before = sub_group_scan_exclusive_add(cand ? 1 : 0);
                const int total = sub_group_reduce_add(cand ? 1 : 0);
                if (live[m] && cand) blk_idx[((long)bh * NQ + q0 + m) * NTB + cnt[m] + before] = (ushort)b;
                cnt[m] += total;
                const bool ctok = cand_bits && valid && !pre && !cand;
                if (cand_bits) wb[m][n >> 1] |= sub_group_reduce_add(ctok ? 1u << ((n & 1) * 16 + lane) : 0u);
                pv[n][m] = (tail && valid && !(pre || cand || ctok)) ? score : SOL_NEG;
            }
        }
        if (cand_bits) {
#pragma unroll
            for (int m = 0; m < 8; ++m)
                for (int wd = 0; wd < 2; ++wd) {
                    const int word = (gs >> 5) + wd;
                    if (lane == 0 && live[m] && word < W) cand_bits[((long)bh * NQ + q0 + m) * W + word] = wb[m][wd];
                }
        }
        float alpha[8];
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const float mx = fmax(fmax(pv[0][m], pv[1][m]), fmax(pv[2][m], pv[3][m]));
            const float m_new = fmax(m_r[m], sub_group_reduce_max(mx));
            alpha[m] = exp2(m_r[m] - m_new);
            m_r[m] = m_new;
            float l_add = 0.f;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const float p = pv[n][m] <= SOL_NEG ? 0.f : exp2(pv[n][m] - m_new);
                pv[n][m] = p;
                l_add += p * lenb[n];
            }
            l_r[m] = l_r[m] * alpha[m] + sub_group_reduce_add(l_add);
        }
        if (tail != 1) continue;  // only the per-block tail accumulates here
        const float8 al = vload8(0, alpha);
        short8 pa[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) pa[n] = as_short8(intel_convert_bfloat168_as_ushort8(vload8(0, pv[n])));
#pragma unroll
        for (int nc = 0; nc < 8; ++nc) {
            o[nc] *= al;
            const __global uint* vr = (const __global uint*)(vcT + ((long)bh * SOL_HD + nc * 16 + lane) * NPAD + gs);
#pragma unroll
            for (int n = 0; n < 4; ++n)
                o[nc] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[n], as_int8(vload8(0, vr + n * 8)), o[nc]);
        }
    }
    if (scores_only) return;
#pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        const int c = nc * 16 + lane;
        const float f = 255.0f / vsc[(long)bh * SOL_HD + c];
        float ot[8];
        vstore8(o[nc], 0, ot);
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (live[m]) o_part[((long)bh * NQ + q0 + m) * SOL_HD + c] = f32_to_bf16(ot[m] * f);
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            if (!live[m]) continue;
            const long qs = (long)bh * NQ + q0 + m;
            blk_cnt[qs] = cnt[m];
            m_part[qs] = m_r[m];
            l_part[qs] = l_r[m] * 255.0f;
        }
    }
}

// Top-k threshold per query block from the scores pass: the k-th largest FP16 score outside the
// sinks, as the f32 midpoint between it and the next code below. Order-preserving FP16 codes,
// selected with two 256-bin histograms.
inline uint sol_code(ushort u) { return (u & 0x8000u) ? (~(uint)u & 0xffffu) : ((uint)u | 0x8000u); }
inline float sol_code_value(uint c) {
    return f16_to_f32((ushort)((c & 0x8000u) ? (c ^ 0x8000u) : (~c & 0xffffu)));
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void sol_topk_threshold(const __global ushort* scores, __global float* thr, int NTB, int NQ, int k,
                                 int sink_s, int sink_e) {
    __local uint hist[256];
    __local int s_hi, s_left;
    const int qb = get_group_id(0), bh = get_group_id(1), tid = get_local_id(0);
    const __global ushort* row = scores + ((long)bh * NQ + qb) * NTB;
    if (k <= 0) {  // nothing beyond the forced blocks
        if (tid == 0) thr[(long)bh * NQ + qb] = 3.0e38f;
        return;
    }
    for (int level = 0; level < 2; ++level) {
        hist[tid] = 0u;
        barrier(CLK_LOCAL_MEM_FENCE);
        const int hi = level ? s_hi : 0;
        for (int b = tid; b < NTB; b += 256) {
            if (b >= sink_s && b < sink_e) continue;
            const uint c = sol_code(row[b]);
            if (level == 0) atomic_inc(hist + (c >> 8));
            else if ((int)(c >> 8) == hi) atomic_inc(hist + (c & 255u));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tid == 0) {
            const int want = level == 0 ? k : s_left;
            int above = 0, bin = 0;
            for (int i = 255; i >= 0; --i) {
                if (above + (int)hist[i] >= want) {
                    bin = i;
                    break;
                }
                above += (int)hist[i];
            }
            if (level == 0) {
                s_hi = bin;
                s_left = want - above;
            } else {
                const uint c = ((uint)hi << 8) | (uint)bin, below = c ? c - 1 : 0;
                thr[(long)bh * NQ + qb] = 0.5f * (sol_code_value(c) + sol_code_value(below));
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---------------------------------------------------------------------------------------------
// Exact (sol_attn_exact.cu)
// ---------------------------------------------------------------------------------------------

// One 64-key tile from local memory: S = Q.K^T on INT8 DPAS, scores (int dot) * qsc * ks + bias in
// log2 units, online softmax against the tile max (floored 2^-20 under the running max), u8 P
// (x255, rounded) and O += P.V on u8 x s8 DPAS. (m_r, l_r, c_r) is the row state, c_r the scale
// o and l are carried in. kb: the tile's 64 (scale, bias) pairs.
inline void sol_tile(const short8* qa, float8 qsc, const __local uint* kt, const __local uint* vt,
                     const __local float2* kb, float8* m_r, float8* l_r, float8* c_r, float8* o) {
    const int lane = get_sub_group_local_id();
    float8 p[4];
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        int8 acc = (int8)(0);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc)
            acc = intel_sub_group_i8_i8_matrix_mad_k32(qa[kc], as_int8(intel_sub_group_block_read8(kt + (n * 4 + kc) * 128)),
                                                       acc);
        const float2 sb = kb[n * 16 + lane];
        p[n] = fma(convert_float8(acc), qsc * sb.x, (float8)(sb.y));
    }
    const float8 tmax = fmax(fmax(p[0], p[1]), fmax(p[2], p[3]));
    const float8 bmax = fmax(*m_r - 20.f, sol_sg_max8(tmax));
    const float8 alpha = exp2(*c_r - bmax);
    *c_r = bmax;
    *m_r = fmax(*m_r, bmax);
    const float8 m_off = bmax - 7.99435344f;  // u8 P scale folded into the exponent (+log2 255)
    uchar8 pu[4];
    int8 li = (int8)(0);
#pragma unroll
    for (int n = 0; n < 4; ++n) {
        // p <= bmax, so P <= 2^7.994 = 255: rounding needs no saturation
        pu[n] = convert_uchar8_rte(exp2(p[n] - m_off));
        li += convert_int8(pu[n]);
    }
    *l_r = *l_r * alpha + convert_float8(sol_sg_sum8i(li));
    ushort8 pa[2];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) pa[kk] = convert_ushort8(pu[2 * kk]) | (convert_ushort8(pu[2 * kk + 1]) << 8);
#pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        int8 d = (int8)(0);
#pragma unroll
        for (int kk = 0; kk < 2; ++kk)
            d = intel_sub_group_u8_i8_matrix_mad_k32(pa[kk], as_int8(intel_sub_group_block_read8(vt + (kk * 8 + nc) * 128)),
                                                     d);
        o[nc] = fma(o[nc], alpha, convert_float8(d));
    }
}

// The exact stage's tiles in order: the routed blocks (t < n_blocks), then with the summary tail
// every 64-block group holding an unrouted block of this query block (t = n_blocks + group).
// Returns the tile after t, or -1.
inline int sol_next_tile(int t, int n_blocks, const __global uint* bits, int NTB, int groups) {
    const int t1 = t + 1;
    if (t1 < n_blocks) return t1;
    for (int g = t1 - n_blocks; g < groups; ++g) {
        const int base = g * SOL_BLK;
        const uint w0 = bits[base >> 5], w1 = base + 32 < NTB ? bits[(base >> 5) + 1] : 0u;
        if (w0 | w1) return n_blocks + g;
    }
    return -1;
}

// Work-item lid's share of tile t: 64 bytes of the K tile, 64 of the V^T tile and one float of
// the (scale, bias) pairs (summary keys outside this query block's tail get (0, NEG)).
inline void sol_fetch(int t, int n_blocks, const __global ushort* my_idx, const __global char* kiP,
                      const __global float2* ksb, const __global char* vTi, const __global char* sum_k,
                      const __global float2* sum_sb, const __global char* sum_vT, const __global uint* bits, int bh,
                      int Tp, int NTB, int NPAD, uint4* rk, uint4* rv, float* rb) {
    const int lid = get_local_id(0);
    const __global uint4* kp;
    const __global uint4* vp;
    if (t < n_blocks) {
        const long blk = my_idx[t];
        kp = (const __global uint4*)(kiP + ((long)bh * Tp + blk * SOL_BLK) * SOL_HD);
        vp = (const __global uint4*)(vTi + (long)bh * SOL_HD * Tp + blk * SOL_BLK * SOL_HD);
        *rb = ((const __global float*)ksb)[((long)bh * Tp + blk * SOL_BLK) * 2 + lid];
    } else {
        const int base = (t - n_blocks) * SOL_BLK, n = base + (lid >> 1);
        kp = (const __global uint4*)(sum_k + ((long)bh * NPAD + base) * SOL_HD);
        vp = (const __global uint4*)(sum_vT + (long)bh * SOL_HD * NPAD + (long)base * SOL_HD);
        const bool bit = n < NTB && ((bits[n >> 5] >> (n & 31)) & 1u);
        *rb = bit ? ((const __global float*)sum_sb)[((long)bh * NPAD + base) * 2 + lid] : ((lid & 1) ? SOL_NEG : 0.f);
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        rk[j] = kp[lid + 128 * j];
        rv[j] = vp[lid + 128 * j];
    }
}

// One group per (query block, b*h), 8 rows per sub-group. The group stages each tile in local
// memory once, double-buffered: tile t + 1 is fetched into registers while tile t is computed.
// ord (with the summary tail, sum_bits): the carriers are in that row order and output row r goes
// to source row ord[r].
SOL_ATTR __kernel void sol_exact(const __global char* qi, const __global float* qs, const __global char* kiP,
                                 const __global float2* ksb, const __global char* vTi, const __global float* vsc,
                                 const __global ushort* blk_idx, const __global int* blk_cnt,
                                 const __global ushort* o_part, const __global float* m_part,
                                 const __global float* l_part, __global ushort* out, long os_b, long os_t, long os_h,
                                 int T, int Tp, int H, int NTB, int NQ, float scale_log2, int f16,
                                 const __global int* ord, const __global char* sum_k, const __global float2* sum_sb,
                                 const __global char* sum_vT, const __global uint* sum_bits, int NPAD) {
    __local uint4 sK[2 * 512];
    __local uint4 sV[2 * 512];
    __local float sB[2 * 128];
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id(), lid = get_local_id(0);
    const int qb = get_group_id(0), bh = get_group_id(1);
    const int batch = bh / H, head = bh % H;
    const int row0 = qb * SOL_BLK + sg * 8;
    const __global char* qbase = qi + (long)batch * T * H * SOL_HD + (long)head * SOL_HD;
    short8 qa[4];
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) qa[kc] = sol_load_a(qbase, (long)H * SOL_HD, row0, T - 1, kc, lane);
    float qv[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) qv[m] = qs[(long)batch * T * H + head + (long)min(row0 + m, T - 1) * H] * scale_log2;
    const float8 qsc = vload8(0, qv);

    const long qbs = (long)bh * NQ + qb;
    float8 o[8];
#pragma unroll
    for (int nc = 0; nc < 8; ++nc) o[nc] = (float8)(bf16_to_f32(o_part[qbs * SOL_HD + nc * 16 + lane]));
    float8 m_r = (float8)(m_part[qbs]);
    float8 c_r = m_r;
    float8 l_r = (float8)(l_part[qbs]);

    const int n_blocks = blk_cnt[qbs];
    const __global ushort* my_idx = blk_idx + qbs * NTB;
    const bool summary = ord && sum_bits;
    const __global uint* bits = summary ? sum_bits + qbs * ((NTB + 31) >> 5) : sum_bits;
    const int groups = summary ? (NTB + SOL_BLK - 1) / SOL_BLK : 0;

    uint4 rk[4], rv[4];
    float rb;
    int t = sol_next_tile(-1, n_blocks, bits, NTB, groups);
    if (t >= 0) {
        sol_fetch(t, n_blocks, my_idx, kiP, ksb, vTi, sum_k, sum_sb, sum_vT, bits, bh, Tp, NTB, NPAD, rk, rv, &rb);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sK[lid + 128 * j] = rk[j];
            sV[lid + 128 * j] = rv[j];
        }
        sB[lid] = rb;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int buf = 0;
    while (t >= 0) {
        const int nt = sol_next_tile(t, n_blocks, bits, NTB, groups);
        if (nt >= 0)
            sol_fetch(nt, n_blocks, my_idx, kiP, ksb, vTi, sum_k, sum_sb, sum_vT, bits, bh, Tp, NTB, NPAD, rk, rv, &rb);
        sol_tile(qa, qsc, (const __local uint*)(sK + buf * 512), (const __local uint*)(sV + buf * 512),
                 (const __local float2*)(sB + buf * 128), &m_r, &l_r, &c_r, o);
        if (nt >= 0) {
            const int nb = buf ^ 1;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sK[nb * 512 + lid + 128 * j] = rk[j];
                sV[nb * 512 + lid + 128 * j] = rv[j];
            }
            sB[nb * 128 + lid] = rb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        t = nt;
        buf ^= 1;
    }

    // l is zero only when a row got no mass from either branch; zeros are right there
    const float8 inv = 1.f / fmax(l_r, 1e-30f);
    int orow[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const int r = row0 + m;
        orow[m] = r >= T ? -1 : (ord ? ord[(long)bh * T + r] : r);
    }
    __global ushort* ob = out + (long)batch * os_b + (long)head * os_h;
#pragma unroll
    for (int nc = 0; nc < 8; ++nc) {
        const int c = nc * 16 + lane;
        float ot[8];
        vstore8(o[nc] * inv * vsc[(long)bh * SOL_HD + c], 0, ot);
#pragma unroll
        for (int m = 0; m < 8; ++m)
            if (orow[m] >= 0) ob[(long)orow[m] * os_t + c] = sol_cvt(ot[m], f16);
    }
}

// ---------------------------------------------------------------------------------------------
// Spark-Reblock row order (sol_attn.cu spark_*, sol_attn_preprocess.cu group_leaves)
// ---------------------------------------------------------------------------------------------

// Per-head means of q and k over up to 1024 tokens sampled uniformly from [sink_tok, T), summed
// in up to 16 strided chunks (one sub-group each, 8 channels per lane), then over the chunks in order.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void spark_qk_mean(const __global ushort* q, const __global ushort* k, __global float* qk_mean, int H,
                            int sink_tok, int T, long qs_b, long qs_t, long qs_h, long ks_b, long ks_t, long ks_h,
                            int f16) {
    __local float part[16 * 2 * SOL_HD];
    const int bh = get_group_id(0), x = get_sub_group_id(), c0 = get_sub_group_local_id() * 8;
    const int batch = bh / H, head = bh % H;
    const int n = T - sink_tok;
    float8 sq = (float8)(0.f), sk = (float8)(0.f);
    int chunks = 0;
    if (n > 0) {
        const int step = n > 1024 ? n / 1024 : 1;
        chunks = min(16, (n + 63) / 64);
        const float inv_n = 1.0f / (float)((n + step - 1) / step);
        const long qb = batch * qs_b + head * qs_h + c0, kb = batch * ks_b + head * ks_h + c0;
        if (x < chunks)
            for (int i = x * step; i < n; i += chunks * step) {
                const long t = sink_tok + i;
                sq += sol_ld8(q, qb + t * qs_t, f16);
                sk += sol_ld8(k, kb + t * ks_t, f16);
            }
        sq *= inv_n;
        sk *= inv_n;
    }
    vstore8(sq, 0, part + x * 2 * SOL_HD + c0);
    vstore8(sk, 0, part + x * 2 * SOL_HD + SOL_HD + c0);
    barrier(CLK_LOCAL_MEM_FENCE);
    const int i = get_local_id(0);
    float a = 0.f;
    for (int xx = 0; xx < chunks; ++xx) a += part[xx * 2 * SOL_HD + i];
    qk_mean[(long)bh * 2 * SOL_HD + i] = a;
}

// 16 unit directions per head from 16 strided sub-populations of centred keys and queries.
__kernel void spark_dirs(const __global ushort* q, const __global ushort* k, const __global float* qk_mean,
                         __global float* q_dirs, int H, int sink_tok, int T, long qs_b, long qs_t, long qs_h,
                         long ks_b, long ks_t, long ks_h, int f16) {
    const int dir = get_group_id(0), bh = get_group_id(1), d = get_local_id(0);
    const int batch = bh / H, head = bh % H;
    const int n = T - sink_tok;
    const float qm = qk_mean[((long)bh * 2 + 0) * SOL_HD + d];
    const float km = qk_mean[((long)bh * 2 + 1) * SOL_HD + d];
    const long qb = batch * qs_b + head * qs_h + d, kb = batch * ks_b + head * ks_h + d;
    float acc = 0.f;
    const int seg_len = max(1, n / 16);
    const int seg_start = min(dir * seg_len, max(0, n - 1));
    const int samples = min(32, n);
    const int stride = max(16, (n / max(1, samples)) & ~15);
    for (int s = 0; s < samples; ++s) {
        const int i = (seg_start + dir + s * stride) % n;
        const long t = sink_tok + i;
        const float dq = sol_ld(q, qb + t * qs_t, f16) - qm;
        const float dk = sol_ld(k, kb + t * ks_t, f16) - km;
        const float w = (s & 1) ? 0.75f : 1.25f;  // breaks aliasing with periodic signals
        acc = fma(w, dk + 0.5f * dq, acc);
    }
    const float nrm2 = work_group_reduce_add(acc * acc);
    float unit = acc * rsqrt(fmax(nrm2, 1e-20f));
    if (nrm2 < 1e-18f) {
        const int j = d >> 4;
        unit = ((d & 15) == dir) ? (((popcount((dir & 7) & j) & 1) ? -1.0f : 1.0f) * 0.35355339f) : 0.0f;
    }
    q_dirs[((long)bh * 16 + dir) * SOL_HD + d] = unit;
}

// The 16-D feature of every non-sink token (unit-norm projection of its centred, normalized
// k + q / 2 onto the head's directions), BF16 [B*H, n + 1, 16] with a zero row n; perm = identity
// over [0, total_1024). 64 tokens per group, 8 per sub-group.
// One token's feature from its q and k channels 8 lane..+7, on one sub-group.
inline void spark_feature_row(float8 q8v, float8 k8v, const __local float* sMean, const __local float* sDirs,
                              __global ushort* fout, int lane) {
    const int c0 = lane * 8;
    float qa[8], ka[8], dq[8], dk[8];
    vstore8(q8v, 0, qa);
    vstore8(k8v, 0, ka);
    float nq = 0.f, nk = 0.f;
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        dq[m] = qa[m] - sMean[c0 + m];
        dk[m] = ka[m] - sMean[SOL_HD + c0 + m];
        nq = fma(dq[m], dq[m], nq);
        nk = fma(dk[m], dk[m], nk);
    }
    nq = sub_group_reduce_add(nq);
    nk = sub_group_reduce_add(nk);
    const float inv_nq = rsqrt(fmax(nq, 1e-12f)), inv_nk = rsqrt(fmax(nk, 1e-12f));
    float u[8];
#pragma unroll
    for (int m = 0; m < 8; ++m) u[m] = dk[m] * inv_nk + 0.5f * dq[m] * inv_nq;
    float mine = 0.f;
#pragma unroll
    for (int f = 0; f < 16; ++f) {
        float pr = 0.f;
#pragma unroll
        for (int m = 0; m < 8; ++m) pr = fma(u[m], sDirs[f * SOL_HD + c0 + m], pr);
        pr = sub_group_reduce_add(pr);
        if (lane == f) mine = pr;
    }
    const float fnrm = sub_group_reduce_add(mine * mine);
    fout[lane] = f32_to_bf16(mine * rsqrt(fmax(fnrm, 1e-24f)));
}

SOL_ATTR __kernel void spark_features(const __global ushort* q, const __global ushort* k,
                                      const __global float* qk_mean, const __global float* q_dirs,
                                      __global ushort* feat, __global int* perm, int H, int sink_tok, int n_nonsink,
                                      int total_1024, long qs_b, long qs_t, long qs_h, long ks_b, long ks_t, long ks_h,
                                      int f16) {
    __local float sDirs[16 * SOL_HD];
    __local float sMean[2 * SOL_HD];
    const int tid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int bh = get_group_id(1);
    for (int idx = tid; idx < 2 * SOL_HD; idx += 128) sMean[idx] = qk_mean[(long)bh * 2 * SOL_HD + idx];
    for (int idx = tid; idx < 16 * SOL_HD; idx += 128) sDirs[idx] = q_dirs[(long)bh * 16 * SOL_HD + idx];
    barrier(CLK_LOCAL_MEM_FENCE);
    __global ushort* fb = feat + (long)bh * (n_nonsink + 1) * 16;
    const int batch = bh / H, head = bh % H;
    const long qb = batch * qs_b + head * qs_h + lane * 8, kb = batch * ks_b + head * ks_h + lane * 8;
    const int i0 = get_group_id(0) * 64 + sg * 8;
    // the next token's q and k load while this one is computed
    float8 qn = (float8)(0.f), kn = (float8)(0.f);
    if (i0 < n_nonsink) {
        qn = sol_ld8(q, qb + (sink_tok + i0) * qs_t, f16);
        kn = sol_ld8(k, kb + (sink_tok + i0) * ks_t, f16);
    }
    for (int r = 0; r < 8; ++r) {
        const int i = i0 + r;
        const float8 qc = qn, kc = kn;
        if (i + 1 < n_nonsink && r < 7) {
            qn = sol_ld8(q, qb + (long)(sink_tok + i + 1) * qs_t, f16);
            kn = sol_ld8(k, kb + (long)(sink_tok + i + 1) * ks_t, f16);
        }
        if (i == n_nonsink) fb[(long)n_nonsink * 16 + lane] = 0;
        if (i >= total_1024) break;
        if (lane == 0) perm[(long)bh * total_1024 + i] = i;
        if (i < n_nonsink) spark_feature_row(qc, kc, sMean, sDirs, fb + (long)i * 16, lane);
    }
}

// Power iteration on a 16 x 16 matrix held one row per lane of a 16-wide sub-group (lane d has row
// d in cv and returns v[d]); v starts as the row sums.
inline float spark_power16(const float* cv, int iters) {
    float v = 0.f;
#pragma unroll
    for (int e = 0; e < 16; ++e) v += cv[e];
    for (int it = 0; it < iters; ++it) {
        float nv = 0.f;
#pragma unroll
        for (int e = 0; e < 16; ++e) nv = fma(cv[e], intel_sub_group_shuffle(v, (uint)e), nv);
        float nrm = nv * nv;
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) nrm += intel_sub_group_shuffle_xor(nrm, (uint)o);
        v = nv * rsqrt(fmax(nrm, 1e-30f));
    }
    return v;
}

// One coarse level: each window of W positions holding more than W / 2 rows is split at the median
// of its rows' projection onto the top direction of their sampled feature covariance (1024 bins;
// the rows of the median bin fill the left half first, in arrival order).
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void spark_split(const __global ushort* feat, const __global int* perm_in, __global int* perm_out,
                          __global ushort* bins, int n_nonsink, int W, int total_1024) {
    __local float rows[256 * 17];
    __local uint hist[1024];
    __local uint off[1024];
    __local float sSum[16];
    __local float sCov[256];
    __local float sV[16];
    __local uint sSplit[4];  // left_base, need_left, arrivals in the split bin, split bin
    const int tid = get_local_id(0);
    const int p0 = get_group_id(0) * W;
    const int cnt = min(n_nonsink - p0, W);
    if (cnt <= 0) return;
    const int bh = get_group_id(1);
    const __global int* src = perm_in + (long)bh * total_1024 + p0;
    __global int* dst = perm_out + (long)bh * total_1024 + p0;
    __global ushort* my_bins = bins + (long)bh * total_1024 + p0;
    const int hw = W >> 1;
    if (cnt <= hw) {
        for (int i = tid; i < cnt; i += 256) dst[i] = src[i];
        return;
    }
    const __global ushort* fr = feat + (long)bh * (n_nonsink + 1) * 16;
    const int r = tid >> 4, c = tid & 15;
    float cov = 0.f, sum_c = 0.f;
    const int sample_step = cnt > 512 ? cnt / 512 : 1;
    const int sample_cnt = min(512, cnt / sample_step);
    for (int base = 0; base < sample_cnt; base += 256) {
        const int chunk = min(256, sample_cnt - base);
        for (int e = tid; e < chunk * 16; e += 256) {
            const int id = src[(base + (e >> 4)) * sample_step];
            rows[(e >> 4) * 17 + (e & 15)] = bf16_to_f32(fr[(long)id * 16 + (e & 15)]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < chunk; ++j) {
            const float vc = rows[j * 17 + c];
            cov = fma(rows[j * 17 + r], vc, cov);
            if (r == 0) sum_c += vc;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    sCov[tid] = cov;
    if (r == 0) sSum[c] = sum_c;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid < 16) {
        const float md = sSum[tid] / (float)max(sample_cnt, 1);
        float cv[16];
        for (int e = 0; e < 16; ++e) cv[e] = sCov[tid * 16 + e] - md * sSum[e];
        sV[tid] = spark_power16(cv, 16);
    }
    for (int b = tid; b < 1024; b += 256) hist[b] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int i = tid; i < cnt; i += 256) {
        const long id = src[i];
        float dot = 0.f;
        for (int e = 0; e < 16; ++e) dot = fma(bf16_to_f32(fr[id * 16 + e]), sV[e], dot);
        const uint bin = (uint)clamp(convert_int_sat_rte((dot + 1.0f) * 511.5f), 0, 1023);
        my_bins[i] = (ushort)bin;
        atomic_inc(hist + bin);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (tid == 0) {
        uint cur = 0u, split_bin = 1023u, left_base = 0u, need_left = 0u;
        bool found = false;
        for (int b = 0; b < 1024; ++b) {
            const uint h = hist[b];
            if (!found && cur + h >= (uint)hw) {
                found = true;
                split_bin = (uint)b;
                left_base = cur;
                need_left = (uint)hw - cur;
            }
            // bins past the split keep their prefix position: the split bin fills [left_base, half)
            // first and continues at half, which is where its right part's prefix ends
            off[b] = (found && (uint)b == split_bin) ? 0u : cur;
            cur += h;
        }
        sSplit[0] = left_base;
        sSplit[1] = need_left;
        sSplit[2] = 0u;
        sSplit[3] = split_bin;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint split_bin = sSplit[3], left_base = sSplit[0], need_left = sSplit[1];
    for (int i = tid; i < cnt; i += 256) {
        const int id = src[i];
        const uint bin = my_bins[i];
        uint pos;
        if (bin != split_bin) {
            pos = atomic_inc(off + bin);
        } else {
            const uint kk = atomic_inc(sSplit + 2);
            pos = kk < need_left ? left_base + kk : (uint)hw + (kk - need_left);
        }
        dst[pos] = id;
    }
}

// The last levels of the grouping tree, in place on perm: one node of `size` (<= 1024) positions
// per group, of which the first m hold rows. Four levels of aligned windows (1024 .. 128): each
// window with more than 64 rows takes its rows' integer second moments (features x127 as int8)
// and top direction, and is sorted along it by (projection, slot); its halves are the next level.
// The moments are integer sums, so splitting them over the sub-groups changes nothing; the sort
// ranks each key within its window (keys are unique: the slot is in the low bits).
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(512, 1, 1)))
__kernel void spark_group_leaves(const __global ushort* feat, __global int* perm, int n, int size, int total) {
    __local char sF[1024 * 16];  // the node's rows by slot
    __local uint sKey[1024];     // projection | slot per position; padding positions hold ~0
    __local uint sOut[1024];
    __local int sId[1024];       // row of each slot
    __local int sG[8 * 272];     // per window: second moments [16][16], then sums [16]
    __local float sV[8 * 16];    // split direction per window
    const int tid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int p0 = get_group_id(0) * size, m = min(n - p0, size);
    if (m <= SOL_BLK || m > 1024) return;
    __global int* out = perm + (long)get_group_id(1) * total + p0;
    const __global ushort* fr = feat + (long)get_group_id(1) * (n + 1) * 16;
    for (int j = tid; j < 1024; j += 512) {
        sKey[j] = j < m ? (uint)j : 0xffffffffu;
        if (j < m) sId[j] = out[j];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int e = tid; e < m * 16; e += 512) {
        const float x = bf16_to_f32(fr[(long)sId[e >> 4] * 16 + (e & 15)]);
        sF[e] = (char)convert_int_rte(clamp(x, -1.f, 1.f) * 127.f);
    }
    for (int W = 1024, sh = 10; W > SOL_BLK; W >>= 1, --sh) {
        const int nwin = 1024 / W;
        for (int i = tid; i < nwin * 272; i += 512) sG[i] = 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        // sub-group sg sums positions 32 sg .. 32 sg + 31, all in one window
        const int q0 = sg * 32, win = q0 >> sh, wcnt = min(m - win * W, W);
        if (q0 < m && wcnt > SOL_BLK) {
            int G[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) G[e] = 0;
            int s = 0;
            for (int i = q0; i < min(q0 + 32, m); ++i) {
                const int slot = sKey[i] & 1023u;
                const int fd = sF[slot * 16 + lane];
                const char16 rw = vload16(0, sF + slot * 16);
                s += fd;
                G[0] += fd * rw.s0; G[1] += fd * rw.s1; G[2] += fd * rw.s2; G[3] += fd * rw.s3;
                G[4] += fd * rw.s4; G[5] += fd * rw.s5; G[6] += fd * rw.s6; G[7] += fd * rw.s7;
                G[8] += fd * rw.s8; G[9] += fd * rw.s9; G[10] += fd * rw.sa; G[11] += fd * rw.sb;
                G[12] += fd * rw.sc; G[13] += fd * rw.sd; G[14] += fd * rw.se; G[15] += fd * rw.sf;
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) atomic_add(sG + win * 272 + lane * 16 + e, G[e]);
            atomic_add(sG + win * 272 + 256 + lane, s);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < nwin) {
            const int cnt = min(m - sg * W, W);
            if (cnt > SOL_BLK) {
                const __local int* g = sG + sg * 272;
                const float md = (float)g[256 + lane] / (float)cnt;
                float cv[16];
#pragma unroll
                for (int e = 0; e < 16; ++e)
                    cv[e] = ((float)g[lane * 16 + e] - md * (float)g[256 + e]) * (1.f / (127.f * 127.f));
                sV[sg * 16 + lane] = spark_power16(cv, 16);
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = tid; p < m; p += 512) {
            const int w = p >> sh;
            const uint slot = sKey[p] & 1023u;
            float dot = 0.f;
            if (min(m - w * W, W) > SOL_BLK)
                for (int e = 0; e < 16; ++e) dot = fma((float)sF[slot * 16 + e], sV[w * 16 + e], dot);
            sKey[p] = (uint)clamp(convert_int_sat_rte(dot * (32000.f / 127.f)) + 32768, 0, 65535) << 10 | slot;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        {
            // positions tid and tid + 512 (padding keys are never below a row's key)
            const int pa = tid, pb = tid + 512;
            const int aa = (pa >> sh) << sh, ab = (pb >> sh) << sh;
            const uint ka = sKey[pa], kb = sKey[pb];
            int ra = 0, rb = 0;
            if (W == 1024) {
                for (int j = 0; j < 1024; j += 4) {
                    const uint4 o = vload4(0, sKey + j);
                    ra += (o.x < ka) + (o.y < ka) + (o.z < ka) + (o.w < ka);
                    rb += (o.x < kb) + (o.y < kb) + (o.z < kb) + (o.w < kb);
                }
            } else {
                for (int j = 0; j < W; j += 4) {
                    const uint4 oa = vload4(0, sKey + aa + j), ob = vload4(0, sKey + ab + j);
                    ra += (oa.x < ka) + (oa.y < ka) + (oa.z < ka) + (oa.w < ka);
                    rb += (ob.x < kb) + (ob.y < kb) + (ob.z < kb) + (ob.w < kb);
                }
            }
            if (pa < m) sOut[aa + ra] = ka;
            if (pb < m) sOut[ab + rb] = kb;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int p = tid; p < m; p += 512) sKey[p] = sOut[p];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int p = tid; p < m; p += 512) out[p] = sId[sKey[p] & 1023u];
}

// ord[t] = t for the sink rows, sink_tok + perm[t - sink_tok] after them (perm null: identity).
__kernel void spark_finalize_ord(const __global int* perm, __global int* ord, int sink_tok, int T, int total_1024) {
    const int t = get_global_id(0), bh = get_group_id(1);
    if (t >= T) return;
    ord[(long)bh * T + t] = (t < sink_tok || !perm) ? t : sink_tok + perm[(long)bh * total_1024 + (t - sink_tok)];
}

#endif
