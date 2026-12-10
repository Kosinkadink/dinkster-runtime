// FP8 E4M3 attention with PV skipping (BF16 in and out): per-row FP8 K with an FP32 scale,
// per-channel FP8 V transposed to [B, Hkv, D, Skv padded to 64], per-row FP8 Q quantized in
// the attention kernel, FP8 probabilities scaled by 448, and a key tile skipped for 16 query rows
// when its scores sit far enough below the running maximum.
//
// E4M3 values are exact in half, so the MMAs take half fragments with FP32 accumulation. The
// scales, softmax and skip test repeat the CUDA kernel's FP32 operations in its order.

constant constexpr int FP8PV_BQ = 64;
constant constexpr int FP8PV_BK = 64;

// E4M3 byte as half: the exponent and mantissa bits shifted into a half land 2^-8 below the
// value (normals and subnormals alike). NaN never occurs because every encoder saturates.
inline half fp8pv_h(uchar b) {
    return as_type<half>(ushort(((uint(b) & 0x7fu) << 7) | ((uint(b) & 0x80u) << 8))) * half(256.0f);
}

inline uchar fp8pv_q(float v) { return f_to_fp8e4m3(fmin(fmax(v, -448.0f), 448.0f)); }

// Adds `x` to a little-endian u64 counter with 32-bit atomics: a carry out of the low word
// increments the high word.
inline void fp8pv_count(device uint* counter, uint x) {
    device atomic_uint* c = (device atomic_uint*)counter;
    const uint old = atomic_fetch_add_explicit(c, x, memory_order_relaxed);
    if (old > 0xffffffffu - x) {
        atomic_fetch_add_explicit(c + 1, 1u, memory_order_relaxed);
    }
}

struct Fp8PvKParams {
    long k_stride_b;
    long k_stride_s;
    long k_stride_h;
    long rows;
    int skv;
    int hkv;
    int d;
};

// One simdgroup per K row (b, s, h): scale = max(absmax / 448, 1e-8), stored head-major.
kernel void dk_fp8pv_quant_k(device const ushort* k [[buffer(0)]],
                             device uchar* k_fp8 [[buffer(1)]],
                             device float* k_scale [[buffer(2)]],
                             constant Fp8PvKParams& p [[buffer(3)]],
                             uint gid [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const long row = long(gid) * 8 + sg;
    if (row >= p.rows) {
        return;
    }
    const int h = int(row % p.hkv);
    const long bs = row / p.hkv;
    const int s = int(bs % p.skv);
    const int b = int(bs / p.skv);
    device const ushort* src = k + long(b) * p.k_stride_b + long(s) * p.k_stride_s + long(h) * p.k_stride_h;
    const int per = p.d / 32;
    const int col0 = int(lane) * per;
    float vals[4];
    float kmax = 0.0f;
    for (int e = 0; e < per; ++e) {
        vals[e] = bf16_to_f(src[col0 + e]);
        kmax = fmax(kmax, fabs(vals[e]));
    }
    kmax = simd_max(kmax);
    const float k_sc = fmax(kmax * (1.0f / 448.0f), 1e-8f);
    const float inv_k = 1.0f / k_sc;
    const long dst = (long(b) * p.hkv + h) * p.skv + s;
    if (lane == 0) {
        k_scale[dst] = k_sc;
    }
    for (int e = 0; e < per; ++e) {
        k_fp8[dst * p.d + col0 + e] = fp8pv_q(vals[e] * inv_k);
    }
}

struct Fp8PvVParams {
    long v_stride_b;
    long v_stride_s;
    long v_stride_h;
    int skv;
    int skv_pad64;
    int hkv;
    int d;
};

// One 256-thread group per (32-channel block, batch * KV head): per-channel scale
// max(absmax / 448, 1e-8), then the channels' rows of V^T in FP8, zero past Skv.
kernel void dk_fp8pv_quant_vt(device const ushort* v [[buffer(0)]],
                              device uchar* vt_fp8 [[buffer(1)]],
                              device float* v_scale [[buffer(2)]],
                              constant Fp8PvVParams& p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8][32];
    threadgroup float inv_sh[32];
    const int d_base = int(tg.x) * 32;
    const int bh = int(tg.y);
    const int b = bh / p.hkv;
    const int h = bh - b * p.hkv;
    device const ushort* vh = v + long(b) * p.v_stride_b + long(h) * p.v_stride_h;
    const int dc = d_base + int(lane);
    float vmax = 0.0f;
    if (dc < p.d) {
        for (int s = int(sg); s < p.skv; s += 8) {
            vmax = fmax(vmax, fabs(bf16_to_f(vh[long(s) * p.v_stride_s + dc])));
        }
    }
    part[sg][lane] = vmax;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float amax = part[0][lane];
        for (int w = 1; w < 8; ++w) {
            amax = fmax(amax, part[w][lane]);
        }
        const float v_sc = fmax(amax * (1.0f / 448.0f), 1e-8f);
        inv_sh[lane] = 1.0f / v_sc;
        if (dc < p.d) {
            v_scale[long(bh) * p.d + dc] = v_sc;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device uchar* vt = vt_fp8 + long(bh) * p.d * p.skv_pad64;
    const int width = min(32, p.d - d_base);
    for (int s = int(tid); s < p.skv_pad64; s += 256) {
        for (int c = 0; c < width; ++c) {
            const float val = s < p.skv ? bf16_to_f(vh[long(s) * p.v_stride_s + d_base + c]) : 0.0f;
            vt[long(d_base + c) * p.skv_pad64 + s] = fp8pv_q(val * inv_sh[c]);
        }
    }
}

struct Fp8PvAttnParams {
    long q_stride_b;
    long q_stride_s;
    long q_stride_h;
    long o_stride_b;
    long o_stride_s;
    long o_stride_h;
    int sq;
    int skv;
    int skv_pad64;
    int hq;
    int hkv;
    int is_causal;
    int enable_skip;
    int count_skipped;
    int count_total;
    float log2_eps;
    float sm_scale_log2;
};

inline thread float2& fp8pv_frag(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}

inline thread half2& fp8pv_hfrag(thread simdgroup_half8x8& m) {
    return reinterpret_cast<thread half2&>(m.thread_elements());
}

// 128-thread groups over 64 query rows of one (batch, head), as in CUDA: each simdgroup owns 16
// rows (two 8-row fragments) and skips a key tile's softmax update and P V when the tile is
// skippable for all 16 rows; when all 64 rows skip, the group also skips loading V. A lane holds
// row fm (+ 8) and columns fn, fn + 1 of each fragment, the columns of CUDA thread fn / 2.
template <int D>
inline void fp8pv_attn_body(device const ushort* q, device const uchar* k_fp8, device const float* k_scale,
                            device const uchar* vt_fp8, device const float* v_scale, device ushort* out,
                            device uint* skipped, device uint* total, constant Fp8PvAttnParams& p,
                            threadgroup uchar* qs, threadgroup uchar* ks, threadgroup uchar* vts,
                            threadgroup float* ksc, threadgroup float* qlog, threadgroup int* flags, uint3 tg,
                            uint tid, uint sg, uint lane) {
    constexpr int LD = D + 16;
    constexpr int LDV = FP8PV_BK + 16;
    constexpr int ND = D / 8;
    constexpr int PER = D / 32;
    const int b = int(tg.z);
    const int h = int(tg.y);
    const int hk = h / (p.hq / p.hkv);
    const int q_base = int(tg.x) * FP8PV_BQ;
    const long bh_kv = long(b) * p.hkv + hk;
    device const uchar* kh = k_fp8 + bh_kv * long(p.skv) * D;
    device const float* ksh = k_scale + bh_kv * long(p.skv);
    device const uchar* vth = vt_fp8 + bh_kv * long(D) * p.skv_pad64;
    device const float* vsh = v_scale + bh_kv * D;
    device const ushort* qb = q + long(b) * p.q_stride_b + long(h) * p.q_stride_h;

    // Per-row Q scale max(absmax / 448, 1e-8) over the whole head dim; rows past Sq are zero.
    for (int r = 0; r < 16; ++r) {
        const int rl = int(sg) * 16 + r;
        const int gr = q_base + rl;
        float vals[PER];
        float qmax = 0.0f;
        for (int e = 0; e < PER; ++e) {
            vals[e] = gr < p.sq ? bf16_to_f(qb[long(gr) * p.q_stride_s + int(lane) * PER + e]) : 0.0f;
            qmax = fmax(qmax, fabs(vals[e]));
        }
        qmax = simd_max(qmax);
        const float q_sc = fmax(qmax * (1.0f / 448.0f), 1e-8f);
        const float inv_q = 1.0f / q_sc;
        for (int e = 0; e < PER; ++e) {
            qs[rl * LD + int(lane) * PER + e] = fp8pv_q(vals[e] * inv_q);
        }
        if (lane == 0) {
            qlog[rl] = q_sc * p.sm_scale_log2;
        }
    }

    const int fq = int(lane) / 4;
    const int fm = (fq & 4) + ((int(lane) / 2) % 4);
    const int fn = (fq & 2) * 2 + (int(lane) % 2) * 2;
    int rows[2];
    float q_log2[2];
    float m_prev[2] = {-1e30f, -1e30f};
    float l_prev[2] = {0.0f, 0.0f};
    simdgroup_float8x8 acc[2][ND];
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
        rows[r] = q_base + int(sg) * 16 + r * 8 + fm;
#pragma clang loop unroll(full)
        for (int i = 0; i < ND; ++i) {
            acc[r][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const int shift = p.skv > p.sq ? p.skv - p.sq : 0;
    const int kv_limit = p.is_causal != 0 ? min(p.skv, q_base + FP8PV_BQ + shift) : p.skv;
    const int tiles = (kv_limit + FP8PV_BK - 1) / FP8PV_BK;
    if (p.count_total != 0 && tid == 0) {
        fp8pv_count(total, uint(tiles) * 4u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
        q_log2[r] = qlog[int(sg) * 16 + r * 8 + fm];
    }

    for (int kt = 0; kt < tiles; ++kt) {
        const int kv_base = kt * FP8PV_BK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i = int(tid); i < FP8PV_BK * D / 16; i += 128) {
            const int r = i / (D / 16);
            const int c = (i - r * (D / 16)) * 16;
            const int gk = kv_base + r;
            *(threadgroup uint4*)(ks + r * LD + c) = gk < p.skv ? *(device const uint4*)(kh + long(gk) * D + c) : uint4(0);
        }
        if (tid < 64) {
            ksc[tid] = kv_base + int(tid) < p.skv ? ksh[kv_base + int(tid)] : 1.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s[2][8];
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                s[r][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
#pragma clang loop unroll(full)
        for (int d0 = 0; d0 < D; d0 += 8) {
            simdgroup_half8x8 km[8];
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                threadgroup const uchar* kp = ks + (j * 8 + fn) * LD + d0 + fm;
                fp8pv_hfrag(km[j]) = half2(fp8pv_h(kp[0]), fp8pv_h(kp[LD]));
            }
#pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                threadgroup const uchar* qp = qs + (int(sg) * 16 + r * 8 + fm) * LD + d0 + fn;
                simdgroup_half8x8 qm;
                fp8pv_hfrag(qm) = half2(fp8pv_h(qp[0]), fp8pv_h(qp[1]));
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    simdgroup_multiply_accumulate(s[r][j], qm, km[j], s[r][j]);
                }
            }
        }

        float tmax[2] = {-1e30f, -1e30f};
#pragma clang loop unroll(full)
        for (int r = 0; r < 2; ++r) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 8; ++j) {
                thread float2& e = fp8pv_frag(s[r][j]);
                const int c0 = j * 8 + fn;
                const int g0 = kv_base + c0;
                const bool ok0 = g0 < p.skv && (p.is_causal == 0 || g0 <= rows[r] + shift);
                const bool ok1 = g0 + 1 < p.skv && (p.is_causal == 0 || g0 + 1 <= rows[r] + shift);
                const float s0 = e.x * q_log2[r];
                const float s1 = e.y * q_log2[r];
                e = float2(ok0 ? s0 * ksc[c0] : -1e30f, ok1 ? s1 * ksc[c0 + 1] : -1e30f);
                tmax[r] = fmax(tmax[r], fmax(e.x, e.y));
            }
            tmax[r] = fmax(tmax[r], simd_shuffle_xor(tmax[r], ushort(8)));
            tmax[r] = fmax(tmax[r], simd_shuffle_xor(tmax[r], ushort(1)));
        }

        bool my_skip = false;
        if (p.enable_skip != 0 && kt > 0) {
            bool sk[2];
#pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                sk[r] = rows[r] >= p.sq || (m_prev[r] > -1e20f && (tmax[r] - m_prev[r]) < p.log2_eps);
            }
            my_skip = sk[0] && sk[1];
        }
        const bool warp_skip = simd_all(my_skip);
        if (lane == 0) {
            flags[sg] = warp_skip ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (flags[0] != 0 && flags[1] != 0 && flags[2] != 0 && flags[3] != 0) {
            if (p.count_skipped != 0 && tid == 0) {
                fp8pv_count(skipped, 4u);
            }
            continue;
        }

        for (int i = int(tid); i < D * FP8PV_BK / 16; i += 128) {
            const int r = i / (FP8PV_BK / 16);
            const int c = (i - r * (FP8PV_BK / 16)) * 16;
            *(threadgroup uint4*)(vts + r * LDV + c) = *(device const uint4*)(vth + long(r) * p.skv_pad64 + kv_base + c);
        }

        simdgroup_half8x8 pm[2][8];
        if (!warp_skip) {
#pragma clang loop unroll(full)
            for (int r = 0; r < 2; ++r) {
                const float m_new = fmax(m_prev[r], tmax[r]);
                const float alpha = m_prev[r] > -1e20f ? precise::exp2(m_prev[r] - m_new) : 0.0f;
                if (kt > 0) {
#pragma clang loop unroll(full)
                    for (int i = 0; i < ND; ++i) {
                        fp8pv_frag(acc[r][i]) *= alpha;
                    }
                }
                const bool v_row = m_new > -1e20f;
                float p_sum = 0.0f;
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    const float2 e = fp8pv_frag(s[r][j]);
                    const float p0 = v_row ? precise::exp2(e.x - m_new) : 0.0f;
                    const float p1 = v_row ? precise::exp2(e.y - m_new) : 0.0f;
                    const float sc0 = p0 * 448.0f;
                    const float sc1 = p1 * 448.0f;
                    const half f0 = fp8pv_h(f_to_fp8e4m3(fmin(fmax(sc0, 0.0f), 448.0f)));
                    const half f1 = fp8pv_h(f_to_fp8e4m3(fmin(fmax(sc1, 0.0f), 448.0f)));
                    p_sum += float(f0) + float(f1);
                    fp8pv_hfrag(pm[r][j]) = half2(f0, f1);
                }
                p_sum += simd_shuffle_xor(p_sum, ushort(8));
                p_sum += simd_shuffle_xor(p_sum, ushort(1));
                l_prev[r] = fma(l_prev[r], alpha, p_sum);
                m_prev[r] = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (!warp_skip) {
#pragma clang loop unroll(full)
            for (int i = 0; i < ND; ++i) {
#pragma clang loop unroll(full)
                for (int j = 0; j < 8; ++j) {
                    // V fragment: row (key) j * 8 + fm, columns (channels) i * 8 + fn and + 1.
                    threadgroup const uchar* vp = vts + (i * 8 + fn) * LDV + j * 8 + fm;
                    simdgroup_half8x8 vm;
                    fp8pv_hfrag(vm) = half2(fp8pv_h(vp[0]), fp8pv_h(vp[LDV]));
#pragma clang loop unroll(full)
                    for (int r = 0; r < 2; ++r) {
                        simdgroup_multiply_accumulate(acc[r][i], pm[r][j], vm, acc[r][i]);
                    }
                }
            }
        } else if (p.count_skipped != 0 && lane == 0) {
            fp8pv_count(skipped, 1u);
        }
    }

#pragma clang loop unroll(full)
    for (int r = 0; r < 2; ++r) {
        if (rows[r] >= p.sq) {
            continue;
        }
        const float inv_l = l_prev[r] > 0.0f ? 1.0f / l_prev[r] : 0.0f;
        device ushort* orow = out + long(b) * p.o_stride_b + long(rows[r]) * p.o_stride_s + long(h) * p.o_stride_h;
#pragma clang loop unroll(full)
        for (int i = 0; i < ND; ++i) {
            const int c = i * 8 + fn;
            const float2 e = fp8pv_frag(acc[r][i]);
            const float o0 = e.x * inv_l;
            const float o1 = e.y * inv_l;
            orow[c] = f_to_bf16(o0 * vsh[c]);
            orow[c + 1] = f_to_bf16(o1 * vsh[c + 1]);
        }
    }
}

#define FP8PV_ATTN_KERNEL(NAME, D)                                                                  \
    kernel void NAME(device const ushort* q [[buffer(0)]],                                         \
                     device const uchar* k_fp8 [[buffer(1)]],                                      \
                     device const float* k_scale [[buffer(2)]],                                    \
                     device const uchar* vt_fp8 [[buffer(3)]],                                     \
                     device const float* v_scale [[buffer(4)]],                                    \
                     device ushort* out [[buffer(5)]],                                             \
                     device uint* skipped [[buffer(6)]],                                           \
                     device uint* total [[buffer(7)]],                                             \
                     constant Fp8PvAttnParams& p [[buffer(8)]],                                    \
                     uint3 tg [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]],                                     \
                     uint sg [[simdgroup_index_in_threadgroup]],                                   \
                     uint sl [[thread_index_in_simdgroup]]) {                                      \
        threadgroup uint4 qs[FP8PV_BQ * (D + 16) / 16];                                            \
        threadgroup uint4 ks[FP8PV_BK * (D + 16) / 16];                                            \
        threadgroup uint4 vts[D * (FP8PV_BK + 16) / 16];                                           \
        threadgroup float ksc[FP8PV_BK];                                                           \
        threadgroup float qlog[FP8PV_BQ];                                                          \
        threadgroup int flags[4];                                                                  \
        fp8pv_attn_body<D>(q, k_fp8, k_scale, vt_fp8, v_scale, out, skipped, total, p,              \
                           (threadgroup uchar*)qs, (threadgroup uchar*)ks, (threadgroup uchar*)vts, \
                           ksc, qlog, flags, tg, tid, sg, sl);                                     \
    }

FP8PV_ATTN_KERNEL(dk_fp8pv_attn_d64, 64)
FP8PV_ATTN_KERNEL(dk_fp8pv_attn_d128, 128)
