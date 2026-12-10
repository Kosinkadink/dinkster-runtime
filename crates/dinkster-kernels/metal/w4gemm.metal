// 4-bit weight GEMMs with the weight decode fused into the tile loader: C[M, N] = A[M, K] @ W[N, K]^T
// for W4A8 ConvRot (INT8 activations with FP32 row scales; codebook weights with E4M3 group
// scales and FP32 channel scales), NVFP4 x NVFP4 (E2M1 values with UE4M3 scales per 16 elements
// on both sides, FP32 per-row scales) and NVFP4 W4A16 (BF16/FP16 activations).
//
// 128-thread groups of 4 simdgroups compute a BM x BN tile, K step 32. Each step stages A and
// the decoded weights in threadgroup memory: one thread per 16-element chunk of a row, so a
// weight chunk is one 8-byte load plus one scale byte, the even column in the low nibble.
// Fragments multiply in 8x8 simdgroup matrices with FP32 accumulators. For M <= 16 the four
// simdgroups split K instead of tiling the output (see `dk_w4gemm`). Staged values:
// - W4A8: INT8 activations and the INT8 weight codes i8(codebook * group scale) as half, which
//   holds every INT8 exactly. Products are at most 2^14, so the FP32 sum of 1024 of them is an
//   exact integer; the accumulators move into INT32 every 1024 columns of K, which reproduces
//   the CUDA kernel's exact INT32 tensor-core sum.
// - NVFP4 x NVFP4: E2M1 value * UE4M3 scale as half, exact (at most 6 significant bits, between
//   2^-10 and 2688). Products are exact in FP32 and accumulate in FP32, as the CUDA block-scaled
//   MMA does, in a different order.
// - W4A16: the weight rounds to the activation dtype as in the CUDA kernel. FP16 stages as half;
//   BF16 stages as `bfloat` on Apple9+ (DK_NATIVE_BF16). M1/M2 lack `bfloat` simdgroup MMA, so
//   there BF16 activation rows and weight rows stage as half after power-of-two scales (see
//   `w4_scales_a` / `w4_scales_b`) that the epilogue divides back out; the products and their
//   FP32 sums are then the unscaled ones times a power of two.
// The epilogue (scales, bias, residual and gate modes, output rounding) follows the CUDA
// `write_elem` of each kernel.

constant constexpr uint W4_FMT_A8 = 0;
constant constexpr uint W4_FMT_FP4 = 1;
constant constexpr uint W4_FMT_A16 = 2;
// BF16 W4A16 staged as row-scaled half, for GPUs without `bfloat` simdgroup MMA.
constant constexpr uint W4_FMT_A16S = 3;
constant constexpr uint W4_BK = 32;
// K columns between INT32 flushes of the W4A8 FP32 accumulators: 1024 * 2^14 = 2^24.
constant constexpr uint W4_A8_FLUSH = 1024;

struct W4GemmParams {
    uint m;      // output rows
    uint m_load; // rows of A to read (NVFP4 reads only the rows below both m_real and m_pad)
    uint n;
    uint k;
    uint dtype; // output (and W4A16 activation) dtype: 1 FP16, 2 BF16
    int mode;   // 0 store, 1 segment gate, 2 channel scale, 3 residual add, 4 BF16 gate
    uint has_bias;
    uint has_seg;
};

// A weight value rounded the way the CUDA kernel converts it to its MMA input type.
inline half w4_stage(float v, half) { return half(v); }
#if DK_NATIVE_BF16
inline bfloat w4_stage(float v, bfloat) { return as_type<bfloat>(f_to_bf16(v)); }
#endif

// A 16-bit W4A16 activation (FP16 bits for half, BF16 bits otherwise) as the staging type.
inline half w4_act(ushort v, half) { return as_type<half>(v); }
#if DK_NATIVE_BF16
inline bfloat w4_act(ushort v, bfloat) { return as_type<bfloat>(v); }
#endif

inline uint w4_nibble(uint2 w, uint e) {
    const uint word = e < 8u ? w.x : w.y;
    return (word >> ((e & 7u) * 4u)) & 0xfu;
}

// Stores a decoded 16-element chunk with 8-byte writes (rows and chunks are 16-byte aligned).
template <typename TS>
inline void w4_put(threadgroup TS* dst, thread const TS* v) {
    for (uint i = 0; i < 16u; i += 4u) {
        *(threadgroup vec<TS, 4>*)(dst + i) = vec<TS, 4>(v[i], v[i + 1u], v[i + 2u], v[i + 3u]);
    }
}

// Stages the 16 values of the chunk starting at column `kc` of row `gm` of A at `dst`; `rs` is the
// row's power-of-two scale (W4_FMT_A16S only).
template <uint FMT, typename TS>
inline void w4_load_a(threadgroup TS* dst, device const uchar* a, device const uchar* sfa,
                      constant W4GemmParams& p, uint gm, uint kc, float rs) {
    TS v[16];
    if (gm >= p.m_load || kc >= p.k) {
        for (uint i = 0; i < 16u; ++i) {
            v[i] = TS(0.0f);
        }
    } else if (FMT == W4_FMT_A8) {
        const uint4 q = *(device const uint4*)(a + ulong(gm) * p.k + kc);
        for (uint i = 0; i < 16u; ++i) {
            v[i] = TS(float(as_type<char>(uchar(q[i >> 2] >> ((i & 3u) * 8u)))));
        }
    } else if (FMT == W4_FMT_A16 || FMT == W4_FMT_A16S) {
        device const ushort* src = (device const ushort*)a + ulong(gm) * p.k + kc;
        const uint4 q0 = *(device const uint4*)src;
        const uint4 q1 = *(device const uint4*)(src + 8);
        for (uint i = 0; i < 16u; ++i) {
            const ushort x = ushort((i < 8u ? q0 : q1)[(i & 7u) >> 1] >> ((i & 1u) * 16u));
            v[i] = FMT == W4_FMT_A16S ? TS(bf16_to_f(x) * rs) : w4_act(x, TS(0.0f));
        }
    } else {
        const uint2 w = *(device const uint2*)(a + ulong(gm) * (p.k >> 1) + (kc >> 1));
        const float sc = fp8e4m3_to_f(sfa[ulong(gm) * (p.k >> 4) + (kc >> 4)]);
        for (uint e = 0; e < 16u; ++e) {
            v[e] = TS(kLowbitE2m1[w4_nibble(w, e)] * sc);
        }
    }
    w4_put(dst, v);
}

// Stages the 16 decoded weights of the chunk starting at column `kc` of row `gn` at `dst`; `rs`
// is the row's power-of-two scale (W4_FMT_A16S only).
template <uint FMT, typename TS>
inline void w4_load_b(threadgroup TS* dst, device const uchar* b, device const uchar* sb,
                      device const float* chan, constant float* lut, constant W4GemmParams& p, uint gn,
                      uint kc, float rs) {
    TS v[16];
    if (gn >= p.n || kc >= p.k) {
        for (uint i = 0; i < 16u; ++i) {
            v[i] = TS(0.0f);
        }
        w4_put(dst, v);
        return;
    }
    const uint2 w = *(device const uint2*)(b + ulong(gn) * (p.k >> 1) + (kc >> 1));
    const float s = fp8e4m3_to_f(sb[ulong(gn) * (p.k >> 4) + (kc >> 4)]);
    if (FMT == W4_FMT_A8) {
        for (uint e = 0; e < 16u; ++e) {
            v[e] = TS(float(lowbit_i8_rn_sat(lut[w4_nibble(w, e)] * s)));
        }
    } else if (FMT == W4_FMT_FP4) {
        for (uint e = 0; e < 16u; ++e) {
            v[e] = TS(kLowbitE2m1[w4_nibble(w, e)] * s);
        }
    } else {
        const float sc = s * chan[gn];
        for (uint e = 0; e < 16u; ++e) {
            const float x = kLowbitE2m1[w4_nibble(w, e)] * sc;
            v[e] = FMT == W4_FMT_A16S ? TS(bf16_to_f(f_to_bf16(x)) * rs) : w4_stage(x, TS(0.0f));
        }
    }
    w4_put(dst, v);
}

// 2^(13 - e) for the largest finite magnitude `mx` = 1.f * 2^e, which brings it into [2^13, 2^14).
inline float w4_pow2_scale(float mx) {
    if (!(mx > 0.0f) || (as_type<uint>(mx) & 0x7fffffffu) >= 0x7f800000u) {
        return 1.0f;
    }
    const int e = int((as_type<uint>(mx) >> 23) & 0xffu) - 127;
    return exp2(float(clamp(13 - e, -126, 127)));
}

// Power-of-two scales of the BM BF16 activation rows of a tile, from each row's largest finite
// magnitude (Inf and NaN stay Inf and NaN). BF16 values keep 8 significant bits, so they convert
// to half exactly unless they are below 2^-27 of the row maximum, where the half rounding error
// is far below the FP32 sum error.
template <uint BM>
inline void w4_scales_a(threadgroup float* rs, device const ushort* x, constant W4GemmParams& p, uint m0,
                        uint tid) {
    constexpr uint TPR = 128u / BM;
    const uint r = tid / TPR;
    const uint gm = m0 + r;
    uint mx = 0;
    if (gm < p.m_load) {
        for (uint k = tid % TPR; k < p.k; k += TPR) {
            const uint b = x[ulong(gm) * p.k + k];
            if ((b & 0x7f80u) != 0x7f80u) {
                mx = max(mx, b & 0x7fffu);
            }
        }
    }
    for (ushort o = 1; o < TPR; o <<= 1) {
        mx = max(mx, simd_shuffle_xor(mx, o));
    }
    if (tid % TPR == 0u) {
        rs[r] = w4_pow2_scale(bf16_to_f(ushort(mx)));
    }
}

// Power-of-two scales of the BN weight rows of a tile, from the bound 6 * max |block scale| *
// |row scale| on their decoded values. Nonzero weights of one row span less than 2^22 (E2M1
// 0.5 to 6 times UE4M3 2^-9 to 448), so scaled they lie in [2^-9, 2^15) and every BF16 weight
// converts to half exactly.
template <uint BN>
inline void w4_scales_b(threadgroup float* rs, device const uchar* sb, device const float* chan,
                        constant W4GemmParams& p, uint n0, uint tid) {
    constexpr uint TPR = 128u / BN;
    const uint r = tid / TPR;
    const uint gn = n0 + r;
    const uint kb = p.k >> 4;
    uint mx = 0;
    if (gn < p.n) {
        for (uint c = tid % TPR; c < kb; c += TPR) {
            // E4M3 magnitudes order like their low 7 bits; 0x7f is NaN.
            const uint s = sb[ulong(gn) * kb + c] & 0x7fu;
            if (s != 0x7fu) {
                mx = max(mx, s);
            }
        }
    }
    for (ushort o = 1; o < TPR; o <<= 1) {
        mx = max(mx, simd_shuffle_xor(mx, o));
    }
    if (tid % TPR == 0u) {
        rs[r] = gn < p.n ? w4_pow2_scale(6.0f * fp8e4m3_to_f(uchar(mx)) * fabs(chan[gn])) : 1.0f;
    }
}

inline float w4_round(float v, uint dt) { return dt == 1u ? f16_to_f(f_to_f16(v)) : bf16_to_f(f_to_bf16(v)); }

// CUDA `write_elem`: `val` already holds the scaled sum plus bias.
inline void w4_store(device ushort* out, device const ushort* residual, device const float* gate,
                     device const int* seg, constant W4GemmParams& p, uint gm, uint gn, float val) {
    const uint dt = p.dtype;
    const ulong idx = ulong(gm) * p.n + gn;
    float r = val;
    if (p.mode == 1) {
        const long s = p.has_seg != 0u ? long(seg[gm]) : 0l;
        const float g = gate[s * long(p.n) + long(gn)];
        const float qv = w4_round(val, dt);
        r = load_any((device const uchar*)residual, idx, dt) + w4_round(qv * g, dt);
    } else if (p.mode == 2) {
        r = fma(val, gate[gn], load_any((device const uchar*)residual, idx, dt));
    } else if (p.mode == 3) {
        r = load_any((device const uchar*)residual, idx, dt) + w4_round(val, dt);
    } else if (p.mode == 4) {
        const float g = bf16_to_f(((device const ushort*)gate)[gn]);
        r = fma(w4_round(val, dt), g, load_any((device const uchar*)residual, idx, dt));
    }
    store_any((device uchar*)out, idx, dt, r);
}

// The stored value for output (gm, gn) from its sum `d`: scales and bias, then the epilogue.
template <uint FMT>
inline void w4_finish(float d, uint gm, uint gn, device const float* a_scale, device const float* chan,
                      device const float* bias, device const ushort* residual, device const float* gate,
                      device const int* seg, device ushort* out, constant W4GemmParams& p) {
    float val;
    if (FMT == W4_FMT_A16 || FMT == W4_FMT_A16S) {
        val = d + (p.has_bias != 0u ? bias[gn] : 0.0f);
    } else {
        const float s = a_scale[gm] * chan[gn];
        val = p.has_bias != 0u ? fma(d, s, bias[gn]) : d * s;
    }
    w4_store(out, residual, gate, seg, p, gm, gn, val);
}

// KS simdgroups split K (taking every KS-th step, each with its own staging tiles, and adding
// their sums in threadgroup memory at the end); the rest of the 4 simdgroups tile the output,
// SGR along M and 4 / (SGR * KS) along N. Splitting K lets small-M shapes, which have few
// output tiles, keep four times as many K steps in flight.
template <uint FMT, typename TS, uint BM, uint BN, uint SGR, uint KS>
kernel void dk_w4gemm(device const uchar* a [[buffer(0)]],
                      device const uchar* sa [[buffer(1)]],
                      device const float* a_scale [[buffer(2)]],
                      device const uchar* b [[buffer(3)]],
                      device const uchar* sb [[buffer(4)]],
                      device const float* chan [[buffer(5)]],
                      constant float* lut [[buffer(6)]],
                      device const float* bias [[buffer(7)]],
                      device const ushort* residual [[buffer(8)]],
                      device const float* gate [[buffer(9)]],
                      device const int* seg [[buffer(10)]],
                      device ushort* out [[buffer(11)]],
                      constant W4GemmParams& p [[buffer(12)]],
                      uint2 tgp [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint SGC = 4u / (SGR * KS);
    constexpr uint FM = BM / SGR / 8u;
    constexpr uint FN = BN / SGC / 8u;
    constexpr uint LD = W4_BK + 16u / sizeof(TS);
    constexpr bool A8 = FMT == W4_FMT_A8;
    constexpr bool SPLIT = KS > 1u;
    constexpr uint LOADERS = SPLIT ? 32u : 128u;
    constexpr uint WN = BN / SGC;
    // The staging tiles, reused after the K loop for the epilogue: the KS partial sums of the
    // whole tile when K is split, otherwise one 8-row fragment row of each simdgroup at a time.
    constexpr uint STAGE_BYTES = KS * (BM + BN) * LD * sizeof(TS);
    constexpr uint SCRATCH_BYTES = (SPLIT ? KS * BM * BN : 4u * 8u * WN) * 4u;
    threadgroup uint4 smem[((STAGE_BYTES > SCRATCH_BYTES ? STAGE_BYTES : SCRATCH_BYTES) + 15u) / 16u];
    threadgroup TS* As = (threadgroup TS*)smem;
    threadgroup TS* Bs = As + KS * BM * LD;
    threadgroup float* scr = (threadgroup float*)smem;
    constexpr bool RS = FMT == W4_FMT_A16S;
    threadgroup float rs_a[RS ? BM : 1];
    threadgroup float rs_b[RS ? BN : 1];

    const uint ks = SPLIT ? sg : 0u;
    const uint wi = SPLIT ? 0u : sg;
    const uint lt = SPLIT ? lane : tid;
    threadgroup TS* at = As + ks * BM * LD;
    threadgroup TS* bt = Bs + ks * BN * LD;
    const uint m0 = tgp.y * BM;
    const uint n0 = tgp.x * BN;
    const uint sm = (wi / SGC) * (BM / SGR);
    const uint sn = (wi % SGC) * (BN / SGC);
    // This lane's two elements of every 8 x 8 fragment: row fm, columns fn and fn + 1.
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_float8x8 acc[FM][FN];
    int2 acc_i[A8 ? FM : 1][A8 ? FN : 1];
    for (uint i = 0; i < FM; ++i) {
        for (uint j = 0; j < FN; ++j) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            if (A8) {
                acc_i[i][j] = int2(0);
            }
        }
    }

    if (RS) {
        w4_scales_a<BM>(rs_a, (device const ushort*)a, p, m0, tid);
        w4_scales_b<BN>(rs_b, sb, chan, p, n0, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint step = 0;
    for (uint k0 = ks * W4_BK; k0 < p.k; k0 += KS * W4_BK, ++step) {
        for (uint c = lt; c < BM * 2u; c += LOADERS) {
            w4_load_a<FMT, TS>(at + (c >> 1) * LD + (c & 1u) * 16u, a, sa, p, m0 + (c >> 1), k0 + (c & 1u) * 16u,
                               RS ? rs_a[c >> 1] : 1.0f);
        }
        for (uint c = lt; c < BN * 2u; c += LOADERS) {
            w4_load_b<FMT, TS>(bt + (c >> 1) * LD + (c & 1u) * 16u, b, sb, chan, lut, p, n0 + (c >> 1),
                               k0 + (c & 1u) * 16u, RS ? rs_b[c >> 1] : 1.0f);
        }
        if (SPLIT) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (uint kk = 0; kk < W4_BK; kk += 8u) {
            simdgroup_matrix<TS, 8, 8> fa[FM];
            simdgroup_matrix<TS, 8, 8> fb[FN];
            for (uint i = 0; i < FM; ++i) {
                simdgroup_load(fa[i], at + (sm + i * 8u) * LD + kk, LD);
            }
            for (uint j = 0; j < FN; ++j) {
                simdgroup_load(fb[j], bt + (sn + j * 8u) * LD + kk, LD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < FM; ++i) {
                for (uint j = 0; j < FN; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], fa[i], fb[j], acc[i][j]);
                }
            }
        }
        if (SPLIT) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Each simdgroup sums W4_BK columns per step; 32 steps are W4_A8_FLUSH columns.
        if (A8 && ((step + 1u) % (W4_A8_FLUSH / W4_BK) == 0u || k0 + KS * W4_BK >= p.k)) {
            for (uint i = 0; i < FM; ++i) {
                for (uint j = 0; j < FN; ++j) {
                    const float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
                    acc_i[i][j] += int2(v);
                    acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }
            }
        }
    }

    // Sums leave the fragments through threadgroup memory, so the epilogue runs as a short loop
    // over consecutive columns rather than once per fragment element.
    if (!SPLIT) {
        // The K loop ended on a threadgroup barrier, so the staging tiles are free.
        threadgroup float* rows = scr + sg * 8u * WN;
        for (uint i = 0; i < FM; ++i) {
            for (uint j = 0; j < FN; ++j) {
                if (A8) {
                    for (uint e = 0; e < 2u; ++e) {
                        rows[fm * WN + j * 8u + fn + e] = as_type<float>(acc_i[i][j][e]);
                    }
                } else {
                    simdgroup_store(acc[i][j], rows + j * 8u, WN);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint o = lane; o < 8u * WN; o += 32u) {
                const uint lm = sm + i * 8u + o / WN;
                const uint ln = sn + o % WN;
                const uint gm = m0 + lm;
                const uint gn = n0 + ln;
                if (gm < p.m && gn < p.n) {
                    float d = A8 ? float(as_type<int>(rows[o])) : rows[o];
                    if (RS) {
                        d = d / rs_a[lm] / rs_b[ln];
                    }
                    w4_finish<FMT>(d, gm, gn, a_scale, chan, bias, residual, gate, seg, out, p);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Split K: every simdgroup holds the whole tile; add the KS partial sums in simdgroup order
    // once every simdgroup is done with its staging tiles.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = 0; i < FM; ++i) {
        for (uint j = 0; j < FN; ++j) {
            for (uint e = 0; e < 2u; ++e) {
                const uint o = (ks * BM + i * 8u + fm) * BN + j * 8u + fn + e;
                scr[o] = A8 ? as_type<float>(acc_i[i][j][e]) : acc[i][j].thread_elements()[e];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint o = tid; o < BM * BN; o += 128u) {
        const uint gm = m0 + o / BN;
        const uint gn = n0 + o % BN;
        if (gm >= p.m || gn >= p.n) {
            continue;
        }
        float d;
        if (A8) {
            int s = 0;
            for (uint q = 0; q < KS; ++q) {
                s += as_type<int>(scr[q * BM * BN + o]);
            }
            d = float(s);
        } else {
            d = 0.0f;
            for (uint q = 0; q < KS; ++q) {
                d += scr[q * BM * BN + o];
            }
            if (RS) {
                d = d / rs_a[o / BN] / rs_b[o % BN];
            }
        }
        w4_finish<FMT>(d, gm, gn, a_scale, chan, bias, residual, gate, seg, out, p);
    }
}

#define DK_W4GEMM_INSTANCE(NAME, FMT, TS, BM, BN, SGR, KS)                                    \
    template [[host_name(#NAME)]] kernel void dk_w4gemm<FMT, TS, BM, BN, SGR, KS>(            \
        device const uchar* a [[buffer(0)]], device const uchar* sa [[buffer(1)]],            \
        device const float* a_scale [[buffer(2)]], device const uchar* b [[buffer(3)]],       \
        device const uchar* sb [[buffer(4)]], device const float* chan [[buffer(5)]],         \
        constant float* lut [[buffer(6)]], device const float* bias [[buffer(7)]],            \
        device const ushort* residual [[buffer(8)]], device const float* gate [[buffer(9)]],  \
        device const int* seg [[buffer(10)]], device ushort* out [[buffer(11)]],              \
        constant W4GemmParams& p [[buffer(12)]], uint2 tgp [[threadgroup_position_in_grid]],  \
        uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]], \
        uint lane [[thread_index_in_simdgroup]]);

// Tile shapes (BM x BN) by M, matching `w4gemm.m`: 64 x 64 and 32 x 64 with the four
// simdgroups tiling the output, 16 x 32 and 8 x 32 with them splitting K.
#define DK_W4GEMM_TILES(PREFIX, FMT, TS)                       \
    DK_W4GEMM_INSTANCE(PREFIX##_64, FMT, TS, 64, 64, 2, 1)     \
    DK_W4GEMM_INSTANCE(PREFIX##_32, FMT, TS, 32, 64, 2, 1)     \
    DK_W4GEMM_INSTANCE(PREFIX##_16, FMT, TS, 16, 32, 1, 4)     \
    DK_W4GEMM_INSTANCE(PREFIX##_8, FMT, TS, 8, 16, 1, 4)

DK_W4GEMM_TILES(dk_w4a8_gemm, W4_FMT_A8, half)
DK_W4GEMM_TILES(dk_nvfp4_gemm, W4_FMT_FP4, half)
DK_W4GEMM_TILES(dk_nvfp4_w4a16_gemm_f16, W4_FMT_A16, half)
#if DK_NATIVE_BF16
DK_W4GEMM_TILES(dk_nvfp4_w4a16_gemm_bf16, W4_FMT_A16, bfloat)
#else
DK_W4GEMM_TILES(dk_nvfp4_w4a16_gemm_bf16, W4_FMT_A16S, half)
#endif
