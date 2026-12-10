// Dense attention: the BF16/FP16 flash attention used as the general SDPA path, the FP32 and
// masked/biased per-row SDPA kernels and the T5 relative position bias.
//
// Flash attention runs groups of 4 or 8 simdgroups over a 32- or 64-row query tile of one
// (batch, head); K and V stream through threadgroup memory in tiles of BK keys. Each simdgroup
// owns 8 query rows and keeps S = Q K^T, P and the output accumulator in 8x8 FP32 simdgroup
// matrices, with an online softmax in the log2 domain. Inputs stay 16-bit in threadgroup
// memory. BF16 on Apple9+ (DK_NATIVE_BF16) multiplies `bfloat` fragments into FP32 accumulators
// with Q held in registers across key tiles; FP16, and BF16 on M1/M2, which lack `bfloat`
// simdgroup MMA, convert fragments to FP32 as they load (FP16 runs 2-3% slower as `half`
// fragments). P rounds to the storage type before P V, as the CUDA kernels do. Q, K, V and O
// take batch, sequence and head strides in elements, so packed QKV rows, broadcast K/V
// (batch stride 0) and outputs written into a wider row all run in place.

struct AttnFlashParams {
    long q_stride_b;
    long q_stride_s;
    long q_stride_h;
    long k_stride_b;
    long k_stride_s;
    long k_stride_h;
    long v_stride_b;
    long v_stride_s;
    long v_stride_h;
    long o_stride_b;
    long o_stride_s;
    long o_stride_h;
    int sq;
    int skv;
    int hq;
    int hkv;
    int head_dim;
    int is_causal;
    int vec8;
    float scale_log2;
};

template <bool BF>
inline float attn_ld16(ushort h) {
    return BF ? bf16_to_f(h) : f16_to_f(h);
}

template <bool BF>
inline ushort attn_st16(float v) {
    return BF ? f_to_bf16(v) : f_to_f16(v);
}

// The two values a lane holds of an 8x8 simdgroup matrix: row `fm`, columns `fn` and `fn + 1`
// (see `attn_flash_body` for the lane -> (fm, fn) map).
inline thread float2& attn_frag(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}

// S += Q K^T and O += P V for one key tile. TM is the fragment type the multiplies take: float
// converts each 16-bit element as it loads; bfloat loads fragments directly (the storage bits
// are the same) and keeps Q's fragments in `qm` across tiles.
template <bool BF, int DP, int BK, int LD>
inline void attn_qk(thread simdgroup_float8x8* s, thread simdgroup_float8x8* qm, threadgroup const ushort* qs,
                    threadgroup const ushort* ks, uint sg, int fm, int fn, float) {
    threadgroup const ushort* q_frag = qs + (int(sg) * 8 + fm) * LD + fn;
#pragma clang loop unroll(full)
    for (int d0 = 0; d0 < DP; d0 += 8) {
        simdgroup_float8x8 q8;
        const ushort2 qv = *(threadgroup const ushort2*)(q_frag + d0);
        attn_frag(q8) = float2(attn_ld16<BF>(qv.x), attn_ld16<BF>(qv.y));
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            // K^T fragment: row d0 + fm, columns (keys) j * 8 + fn and j * 8 + fn + 1.
            threadgroup const ushort* kp = ks + (j * 8 + fn) * LD + d0 + fm;
            simdgroup_float8x8 km;
            attn_frag(km) = float2(attn_ld16<BF>(kp[0]), attn_ld16<BF>(kp[LD]));
            simdgroup_multiply_accumulate(s[j], q8, km, s[j]);
        }
    }
}

template <bool BF, int DP, int BK, int LD, typename TM>
inline void attn_qk(thread simdgroup_float8x8* s, thread simdgroup_matrix<TM, 8, 8>* qm, threadgroup const ushort*,
                    threadgroup const ushort* ks, uint, int, int, TM) {
    threadgroup const TM* kt = reinterpret_cast<threadgroup const TM*>(ks);
#pragma clang loop unroll(full)
    for (int i = 0; i < DP / 8; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            simdgroup_matrix<TM, 8, 8> km;
            simdgroup_load(km, kt + j * 8 * LD + i * 8, LD, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s[j], qm[i], km, s[j]);
        }
    }
}

template <bool BF, int DP, int BK, int LD>
inline void attn_pv(thread simdgroup_float8x8* o, thread simdgroup_float8x8* s, threadgroup const ushort* vs, int fm,
                    int fn, float) {
#pragma clang loop unroll(full)
    for (int i = 0; i < DP / 8; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            // V fragment: row (key) j * 8 + fm, columns i * 8 + fn and i * 8 + fn + 1.
            const ushort2 vv = *(threadgroup const ushort2*)(vs + (j * 8 + fm) * LD + i * 8 + fn);
            simdgroup_float8x8 vm;
            attn_frag(vm) = float2(attn_ld16<BF>(vv.x), attn_ld16<BF>(vv.y));
            simdgroup_multiply_accumulate(o[i], s[j], vm, o[i]);
        }
    }
}

template <bool BF, int DP, int BK, int LD, typename TM>
inline void attn_pv(thread simdgroup_float8x8* o, thread simdgroup_float8x8* s, threadgroup const ushort* vs, int,
                    int, TM) {
    threadgroup const TM* vt = reinterpret_cast<threadgroup const TM*>(vs);
    simdgroup_matrix<TM, 8, 8> pm[BK / 8];
#pragma clang loop unroll(full)
    for (int j = 0; j < BK / 8; ++j) {
        // P is already rounded to the storage type, so this conversion is exact.
        pm[j].thread_elements()[0] = TM(s[j].thread_elements()[0]);
        pm[j].thread_elements()[1] = TM(s[j].thread_elements()[1]);
    }
#pragma clang loop unroll(full)
    for (int i = 0; i < DP / 8; ++i) {
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            simdgroup_matrix<TM, 8, 8> vm;
            simdgroup_load(vm, vt + j * 8 * LD + i * 8, LD);
            simdgroup_multiply_accumulate(o[i], pm[j], vm, o[i]);
        }
    }
}

// NSG simdgroups cover BQ = 8 * NSG query rows. With 16-bit fragments Q moves to registers
// before the first key tile, so `qs` may alias the K / V tiles.
template <bool BF, int DP, int BK, typename TM, int NSG>
inline void attn_flash_body(device const ushort* q, device const ushort* k, device const ushort* v,
                            device ushort* out, constant AttnFlashParams& p, threadgroup ushort* qs,
                            threadgroup ushort* ks, threadgroup ushort* vs, uint2 tg, uint tid, uint sg, uint sl) {
    constexpr int LD = DP + 8;
    constexpr int BQ = NSG * 8;
    constexpr int NT = NSG * 32;
    const int d_real = p.head_dim;
    const int q0 = int(tg.x) * BQ;
    const int b = int(tg.y) / p.hq;
    const int h = int(tg.y) - b * p.hq;
    const int hk = h / (p.hq / p.hkv);
    device const ushort* qb = q + long(b) * p.q_stride_b + long(h) * p.q_stride_h;
    device const ushort* kb = k + long(b) * p.k_stride_b + long(hk) * p.k_stride_h;
    device const ushort* vb = v + long(b) * p.v_stride_b + long(hk) * p.v_stride_h;

    // Rows past Sq and columns past head_dim load as zero (+0.0 in both storage types). With
    // `vec8` set (head_dim, every stride and every base a multiple of 8 elements) tiles move in
    // 16-byte chunks, which never straddle head_dim.
    if (p.vec8 != 0) {
        for (int i = int(tid); i < BQ * DP / 8; i += NT) {
            const int r = i / (DP / 8);
            const int c = (i - r * (DP / 8)) * 8;
            const int gr = q0 + r;
            *(threadgroup uint4*)(qs + r * LD + c) =
                (gr < p.sq && c < d_real) ? *(device const uint4*)(qb + long(gr) * p.q_stride_s + c) : uint4(0);
        }
    } else {
        for (int i = int(tid); i < BQ * DP; i += NT) {
            const int r = i / DP;
            const int c = i - r * DP;
            const int gr = q0 + r;
            qs[r * LD + c] = (gr < p.sq && c < d_real) ? qb[long(gr) * p.q_stride_s + c] : ushort(0);
        }
    }

    const int lane = int(sl);
    const int fq = lane / 4;
    const int fm = (fq & 4) + ((lane / 2) % 4);
    const int fn = (fq & 2) * 2 + (lane % 2) * 2;
    const int row = q0 + int(sg) * 8 + fm;

    // Causal masking aligns the last query with the last key (key j is visible to query i when
    // j <= i + Skv - Sq), so queries before the first key see nothing and write zeros.
    const int shift = p.skv - p.sq;
    int kv_end = p.skv;
    if (p.is_causal != 0) {
        kv_end = min(kv_end, q0 + BQ + shift);
    }

    simdgroup_float8x8 o[DP / 8];
#pragma clang loop unroll(full)
    for (int i = 0; i < DP / 8; ++i) {
        o[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m_run = -1e30f;
    float l_run = 0.0f;
    // 16-bit fragment types hold Q in registers; the FP32 path reloads it per tile instead.
    simdgroup_matrix<TM, 8, 8> qm[is_same<TM, float>::value ? 1 : DP / 8];
    if (!is_same<TM, float>::value) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup const TM* qt = reinterpret_cast<threadgroup const TM*>(qs) + int(sg) * 8 * LD;
#pragma clang loop unroll(full)
        for (int i = 0; i < (is_same<TM, float>::value ? 0 : DP / 8); ++i) {
            simdgroup_load(qm[i], qt + i * 8, LD);
        }
    }

    for (int kv0 = 0; kv0 < kv_end; kv0 += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (p.vec8 != 0) {
            for (int i = int(tid); i < BK * DP / 8; i += NT) {
                const int r = i / (DP / 8);
                const int c = (i - r * (DP / 8)) * 8;
                const int gk = kv0 + r;
                const bool ok = gk < p.skv && c < d_real;
                *(threadgroup uint4*)(ks + r * LD + c) =
                    ok ? *(device const uint4*)(kb + long(gk) * p.k_stride_s + c) : uint4(0);
                *(threadgroup uint4*)(vs + r * LD + c) =
                    ok ? *(device const uint4*)(vb + long(gk) * p.v_stride_s + c) : uint4(0);
            }
        } else {
            for (int i = int(tid); i < BK * DP; i += NT) {
                const int r = i / DP;
                const int c = i - r * DP;
                const int gk = kv0 + r;
                const bool ok = gk < p.skv && c < d_real;
                ks[r * LD + c] = ok ? kb[long(gk) * p.k_stride_s + c] : ushort(0);
                vs[r * LD + c] = ok ? vb[long(gk) * p.v_stride_s + c] : ushort(0);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[BK / 8];
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        attn_qk<BF, DP, BK, LD>(s, qm, qs, ks, sg, fm, fn, TM(0));

        float mx = -1e30f;
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            thread float2& e = attn_frag(s[j]);
            const int c0 = kv0 + j * 8 + fn;
            const bool ok0 = c0 < p.skv && (p.is_causal == 0 || c0 <= row + shift);
            const bool ok1 = c0 + 1 < p.skv && (p.is_causal == 0 || c0 + 1 <= row + shift);
            e.x = ok0 ? e.x * p.scale_log2 : -1e30f;
            e.y = ok1 ? e.y * p.scale_log2 : -1e30f;
            mx = max(mx, max(e.x, e.y));
        }
        // The four lanes sharing a row differ in lane bits 0 and 3.
        mx = max(mx, simd_shuffle_xor(mx, ushort(1)));
        mx = max(mx, simd_shuffle_xor(mx, ushort(8)));
        const float m_new = max(m_run, mx);
        const float alpha = (m_run <= -1e29f) ? 0.0f : precise::exp2(m_run - m_new);

        float rsum = 0.0f;
#pragma clang loop unroll(full)
        for (int j = 0; j < BK / 8; ++j) {
            thread float2& e = attn_frag(s[j]);
            const float p0 = (e.x <= -1e29f) ? 0.0f : precise::exp2(e.x - m_new);
            const float p1 = (e.y <= -1e29f) ? 0.0f : precise::exp2(e.y - m_new);
            rsum += p0 + p1;
            e = float2(attn_ld16<BF>(attn_st16<BF>(p0)), attn_ld16<BF>(attn_st16<BF>(p1)));
        }
        rsum += simd_shuffle_xor(rsum, ushort(1));
        rsum += simd_shuffle_xor(rsum, ushort(8));
        l_run = l_run * alpha + rsum;
        m_run = m_new;

#pragma clang loop unroll(full)
        for (int i = 0; i < DP / 8; ++i) {
            attn_frag(o[i]) *= alpha;
        }
        attn_pv<BF, DP, BK, LD>(o, s, vs, fm, fn, TM(0));
    }

    if (row >= p.sq) {
        return;
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    device ushort* orow = out + long(b) * p.o_stride_b + long(row) * p.o_stride_s + long(h) * p.o_stride_h;
#pragma clang loop unroll(full)
    for (int i = 0; i < DP / 8; ++i) {
        const float2 e = attn_frag(o[i]);
        const int c = i * 8 + fn;
        if (c < d_real) {
            orow[c] = attn_st16<BF>(e.x * inv_l);
        }
        if (c + 1 < d_real) {
            orow[c + 1] = attn_st16<BF>(e.y * inv_l);
        }
    }
}

// One kernel per storage type and padded head dim DP; BK keeps the three tiles under 32 KiB.
// 128 threads cover 32 query rows. On Apple9+ BF16 runs `bfloat` fragments, and at head dim 128
// 256 threads cover 64 query rows, staging Q in the K / V tiles: each K / V tile then serves
// twice the queries, 13-20% faster there (neutral at d64, slower at d40). `dk_fa2_fwd` launches
// the matching grid.
#define ATTN_FLASH_KERNEL_32(NAME, BF, DP, BK, TM)                                                  \
    kernel void NAME(device const ushort* q [[buffer(0)]],                                         \
                     device const ushort* k [[buffer(1)]],                                         \
                     device const ushort* v [[buffer(2)]],                                         \
                     device ushort* out [[buffer(3)]],                                             \
                     constant AttnFlashParams& p [[buffer(4)]],                                    \
                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]],                                     \
                     uint sg [[simdgroup_index_in_threadgroup]],                                   \
                     uint sl [[thread_index_in_simdgroup]]) {                                      \
        alignas(16) threadgroup ushort qs[32 * (DP + 8)];                                          \
        alignas(16) threadgroup ushort ks[BK * (DP + 8)];                                          \
        alignas(16) threadgroup ushort vs[BK * (DP + 8)];                                          \
        attn_flash_body<BF, DP, BK, TM, 4>(q, k, v, out, p, qs, ks, vs, tg, tid, sg, sl);          \
    }

#define ATTN_FLASH_KERNEL_64(NAME, DP)                                                              \
    kernel void NAME(device const ushort* q [[buffer(0)]],                                         \
                     device const ushort* k [[buffer(1)]],                                         \
                     device const ushort* v [[buffer(2)]],                                         \
                     device ushort* out [[buffer(3)]],                                             \
                     constant AttnFlashParams& p [[buffer(4)]],                                    \
                     uint2 tg [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]],                                     \
                     uint sg [[simdgroup_index_in_threadgroup]],                                   \
                     uint sl [[thread_index_in_simdgroup]]) {                                      \
        alignas(16) threadgroup ushort kv[64 * (DP + 8)];                                          \
        attn_flash_body<true, DP, 32, bfloat, 8>(q, k, v, out, p, kv, kv, kv + 32 * (DP + 8), tg, tid, \
                                                 sg, sl);                                          \
    }

#if DK_NATIVE_BF16
#define ATTN_FLASH_KERNEL_BF16(NAME, DP, BK) ATTN_FLASH_KERNEL_32(NAME, true, DP, BK, bfloat)
#define ATTN_FLASH_KERNEL_BF16_D128(NAME) ATTN_FLASH_KERNEL_64(NAME, 128)
#else
#define ATTN_FLASH_KERNEL_BF16(NAME, DP, BK) ATTN_FLASH_KERNEL_32(NAME, true, DP, BK, float)
#define ATTN_FLASH_KERNEL_BF16_D128(NAME) ATTN_FLASH_KERNEL_32(NAME, true, 128, 32, float)
#endif
#define ATTN_FLASH_KERNEL(NAME, BF, DP, BK) ATTN_FLASH_KERNEL_32(NAME, BF, DP, BK, float)

ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d32, 32, 32)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d40, 40, 32)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d64, 64, 32)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d80, 80, 32)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d96, 96, 32)
ATTN_FLASH_KERNEL_BF16_D128(dk_flash_attn_bf16_d128)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d160, 160, 16)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d192, 192, 16)
ATTN_FLASH_KERNEL_BF16(dk_flash_attn_bf16_d256, 256, 8)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d32, false, 32, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d40, false, 40, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d64, false, 64, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d80, false, 80, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d96, false, 96, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d128, false, 128, 32)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d160, false, 160, 16)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d192, false, 192, 16)
ATTN_FLASH_KERNEL(dk_flash_attn_f16_d256, false, 256, 8)

struct AttnSdpaF32Params {
    int s;
    int dh;
    int is_causal;
    float scale;
};

// FP32 SDPA over contiguous [B * H, S, Dh] tensors: one simdgroup per query row, an online
// softmax over the keys, up to 8 output values per lane (Dh <= 256).
kernel void dk_sdpa_f32(device const float* q [[buffer(0)]],
                        device const float* k [[buffer(1)]],
                        device const float* v [[buffer(2)]],
                        device float* out [[buffer(3)]],
                        constant AttnSdpaF32Params& p [[buffer(4)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint sl [[thread_index_in_simdgroup]]) {
    const int q_row = int(tg.x);
    const long bh = long(tg.y);
    const int lane = int(sl);
    const int dh = p.dh;
    device const float* q_vec = q + (bh * p.s + q_row) * dh;
    device const float* k_mat = k + bh * p.s * dh;
    device const float* v_mat = v + bh * p.s * dh;
    device float* o_vec = out + (bh * p.s + q_row) * dh;

    float m_prev = -1e30f;
    float l_prev = 0.0f;
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const int limit = p.is_causal != 0 ? q_row + 1 : p.s;
    for (int kv = 0; kv < limit; ++kv) {
        device const float* k_vec = k_mat + long(kv) * dh;
        float dot = 0.0f;
        for (int d = lane; d < dh; d += 32) {
            dot = fma(q_vec[d], k_vec[d], dot);
        }
        dot = simd_sum(dot) * p.scale;
        const float m_new = max(m_prev, dot);
        const float alpha = (m_prev <= -1e29f) ? 0.0f : precise::exp(m_prev - m_new);
        const float pr = precise::exp(dot - m_new);
        l_prev = l_prev * alpha + pr;
        m_prev = m_new;
        device const float* v_vec = v_mat + long(kv) * dh;
        for (int i = 0; i * 32 + lane < dh && i < 8; ++i) {
            acc[i] = acc[i] * alpha + pr * v_vec[i * 32 + lane];
        }
    }
    const float inv_l = (l_prev > 0.0f) ? (1.0f / l_prev) : 0.0f;
    for (int i = 0; i * 32 + lane < dh && i < 8; ++i) {
        o_vec[i * 32 + lane] = acc[i] * inv_l;
    }
}

struct AttnRowSdpaParams {
    long q_s_stride;
    long k_s_stride;
    long v_s_stride;
    int s_len;
    int heads;
    int head_dim;
    int is_causal;
    int bias_heads;
    int has_bias;
    int has_valid_lens;
    float sm_scale;
};

inline float attn_ld_any(device const float* x, long i) { return x[i]; }
inline float attn_ld_any(device const ushort* x, long i) { return bf16_to_f(x[i]); }
inline void attn_st_any(device float* x, long i, float v) { x[i] = v; }
inline void attn_st_any(device ushort* x, long i, float v) { x[i] = f_to_bf16(v); }

// One 128-thread group per (query row, head, batch) of [B, S, H * D] rows with sequence strides
// (head_dim <= 128). Simdgroup w takes keys w, w + 4, ...; the four partial softmaxes merge at
// the end. Keys past valid_lens[b] (when given) and, if causal, past the query are masked, but
// key 0 always stays visible so a fully masked row does not divide by zero.
template <typename T>
inline void attn_row_sdpa(device const T* q, device const T* k, device const T* v, device const float* bias,
                          device const int* valid_lens, device T* out, constant AttnRowSdpaParams& p, uint3 tg,
                          uint tid, uint sg, uint sl, threadgroup float* s_q, threadgroup float* s_wmax,
                          threadgroup float* s_wsum, threadgroup float* s_vacc) {
    const int qi = int(tg.x);
    const int hi = int(tg.y);
    const int bi = int(tg.z);
    const int lane = int(sl);
    const int wid = int(sg);
    const int hd = p.head_dim;
    const long row_base = long(bi) * p.s_len;

    if (int(tid) < hd) {
        s_q[tid] = attn_ld_any(q, (row_base + qi) * p.q_s_stride + long(hi) * hd + tid) * p.sm_scale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int k_limit = p.s_len;
    if (p.has_valid_lens != 0) {
        k_limit = min(k_limit, valid_lens[bi]);
    }
    if (p.is_causal != 0 && qi + 1 < k_limit) {
        k_limit = qi + 1;
    }
    if (k_limit <= 0) {
        k_limit = 1;
    }
    device const float* bias_row = nullptr;
    if (p.has_bias != 0 && p.bias_heads > 0) {
        const int bh = p.bias_heads == 1 ? 0 : hi;
        bias_row = bias + (long(bh) * p.s_len + qi) * p.s_len;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int ki = wid; ki < k_limit; ki += 4) {
        const long k_off = (row_base + ki) * p.k_s_stride + long(hi) * hd;
        float dot = 0.0f;
        for (int j = 0; j < 4; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) {
                dot = fma(s_q[d], attn_ld_any(k, k_off + d), dot);
            }
        }
        dot = simd_sum(dot);
        if (bias_row != nullptr) {
            dot += bias_row[ki];
        }
        const float m_new = max(m_i, dot);
        const float alpha = (m_i == -FLT_MAX) ? 0.0f : precise::exp(m_i - m_new);
        const float pr = precise::exp(dot - m_new);
        l_i = l_i * alpha + pr;
        m_i = m_new;
        const long v_off = (row_base + ki) * p.v_s_stride + long(hi) * hd;
        for (int j = 0; j < 4; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) {
                acc[j] = acc[j] * alpha + pr * attn_ld_any(v, v_off + d);
            }
        }
    }

    if (lane == 0) {
        s_wmax[wid] = m_i;
        s_wsum[wid] = l_i;
    }
    for (int j = 0; j < 4; ++j) {
        const int d = j * 32 + lane;
        if (d < hd) {
            s_vacc[wid * 128 + d] = acc[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float m_g = max(max(s_wmax[0], s_wmax[1]), max(s_wmax[2], s_wmax[3]));
    float w[4];
    float l_g = 0.0f;
    for (int i = 0; i < 4; ++i) {
        w[i] = (s_wsum[i] > 0.0f) ? precise::exp(s_wmax[i] - m_g) : 0.0f;
        l_g += s_wsum[i] * w[i];
    }
    const float inv_l = (l_g > 0.0f) ? (1.0f / l_g) : 0.0f;
    if (int(tid) < hd) {
        const float val = (s_vacc[tid] * w[0] + s_vacc[128 + tid] * w[1] + s_vacc[256 + tid] * w[2] +
                           s_vacc[384 + tid] * w[3]) *
                          inv_l;
        attn_st_any(out, (row_base + qi) * long(p.heads) * hd + long(hi) * hd + tid, val);
    }
}

kernel void dk_strided_sdpa_f32(device const float* q [[buffer(0)]],
                                device const float* k [[buffer(1)]],
                                device const float* v [[buffer(2)]],
                                device float* out [[buffer(3)]],
                                constant AttnRowSdpaParams& p [[buffer(4)]],
                                uint3 tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_wmax[4];
    threadgroup float s_wsum[4];
    threadgroup float s_vacc[4 * 128];
    attn_row_sdpa<float>(q, k, v, nullptr, nullptr, out, p, tg, tid, sg, sl, s_q, s_wmax, s_wsum, s_vacc);
}

kernel void dk_masked_biased_sdpa_bf16(device const ushort* q [[buffer(0)]],
                                       device const ushort* k [[buffer(1)]],
                                       device const ushort* v [[buffer(2)]],
                                       device const float* bias [[buffer(3)]],
                                       device const int* valid_lens [[buffer(4)]],
                                       device ushort* out [[buffer(5)]],
                                       constant AttnRowSdpaParams& p [[buffer(6)]],
                                       uint3 tg [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float s_q[128];
    threadgroup float s_wmax[4];
    threadgroup float s_wsum[4];
    threadgroup float s_vacc[4 * 128];
    attn_row_sdpa<ushort>(q, k, v, bias, valid_lens, out, p, tg, tid, sg, sl, s_q, s_wmax, s_wsum, s_vacc);
}

struct AttnT5BiasParams {
    ulong total;
    int s_len;
    int heads;
    int num_buckets;
    int max_distance;
};

// out[h, qi, ki] = table[bucket(ki - qi), h] with T5's bidirectional log-spaced buckets.
kernel void dk_t5_rel_pos_bias_f32(device const float* table [[buffer(0)]],
                                   device float* out [[buffer(1)]],
                                   constant AttnT5BiasParams& p [[buffer(2)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint gsz [[threads_per_grid]]) {
    const long ss = long(p.s_len) * p.s_len;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const int h = int(long(idx) / ss);
        const int rem = int(long(idx) % ss);
        const int qi = rem / p.s_len;
        const int ki = rem % p.s_len;
        const int rel = ki - qi;
        const int half_buckets = p.num_buckets / 2;
        int bucket = rel > 0 ? half_buckets : 0;
        const int abs_rel = rel < 0 ? -rel : rel;
        const int max_exact = half_buckets / 2;
        if (abs_rel < max_exact) {
            bucket += abs_rel;
        } else {
            const float ratio = float(abs_rel) / float(max_exact);
            const float denom = precise::log(float(p.max_distance) / float(max_exact));
            int val = max_exact + int(precise::log(ratio) / denom * float(half_buckets - max_exact));
            if (val > half_buckets - 1) {
                val = half_buckets - 1;
            }
            bucket += val;
        }
        out[idx] = table[bucket * p.heads + h];
    }
}
