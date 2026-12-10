// Single-token (M = 1) GEMV over every weight format of `quant.metal` with a fused input
// activation, and the FP8 activation quantizer.
//
// The GEMV runs 256-thread groups of 8 simdgroups, one output row per simdgroup. When the
// activated input fits in threadgroup memory (K <= 16384 BF16 values) the group stages it once;
// otherwise each simdgroup recomputes it from `x` while it walks its row. Both paths produce the
// same BF16-rounded activation the CUDA kernels stage in shared memory.

// GEMV activation modes: 0 none, 1 SwiGLU (x holds [gate | up], 2K values), 2 RMSNorm, 3 GELU-tanh.
struct GemvParams {
    WeightLayout w;
    int n;
    int act_mode;
    int staged;
    int has_rms_w;
    int has_bias;
    int has_residual;
    float rms_eps;
    int vec; // BF16 / FP8 / MXFP8 only: staged, K a multiple of the 16-byte vector, weight 16-byte aligned
};

inline float gemv_act(device const ushort* x, device const ushort* rms_w, constant GemvParams& p, float rstd, int c) {
    switch (p.act_mode) {
    case 1: {
        const float sg = bf16_to_f(f_to_bf16(silu_f(bf16_to_f(x[c]))));
        return bf16_to_f(f_to_bf16(sg * bf16_to_f(x[p.w.k + c])));
    }
    case 2: {
        const float xn = bf16_to_f(f_to_bf16(bf16_to_f(x[c]) * rstd));
        const float w = p.has_rms_w != 0 ? bf16_to_f(rms_w[c]) : 1.0f;
        return bf16_to_f(f_to_bf16(xn * w));
    }
    case 3:
        return bf16_to_f(f_to_bf16(gelu_tanh_f(bf16_to_f(x[c]))));
    default:
        return bf16_to_f(x[c]);
    }
}

inline float gemv_x(device const ushort* x, device const ushort* rms_w, constant GemvParams& p, float rstd,
                    threadgroup const ushort* sx, int c) {
    return p.staged != 0 ? bf16_to_f(sx[c]) : gemv_act(x, rms_w, p, rstd, c);
}

// Dot of two BF16 pairs packed in 32-bit words.
inline float bf16x2_dot(uint a, uint b) {
    return fma(as_type<float>(a << 16), as_type<float>(b << 16),
               as_type<float>(a & 0xffff0000u) * as_type<float>(b & 0xffff0000u));
}

// The low two E4M3 bytes of `w` as FP16 bit patterns: shifted into FP16 position each is exact
// up to a 2^8 exponent bias difference, subnormals included.
inline float2 fp8x2_lo(uint w) {
    const uint h = ((w & 0x80u) << 8) | ((w & 0x7fu) << 7) | ((w & 0x8000u) << 16) | ((w & 0x7f00u) << 15);
    return float2(as_type<half2>(h)) * 256.0f;
}

// Dot of four FP8 bytes with four BF16 values packed in two words. The FP16 trick has no NaN, so
// a word holding a NaN code (0x7f / 0xff) takes the exact decoder.
inline float fp8x4_dot(uint w, uint x01, uint x23) {
    const uint nz = (w & 0x7f7f7f7fu) ^ 0x7f7f7f7fu;
    float2 w01;
    float2 w23;
    if (((nz - 0x01010101u) & ~nz & 0x80808080u) != 0u) {
        w01 = float2(fp8e4m3_to_f(uchar(w)), fp8e4m3_to_f(uchar(w >> 8)));
        w23 = float2(fp8e4m3_to_f(uchar(w >> 16)), fp8e4m3_to_f(uchar(w >> 24)));
    } else {
        w01 = fp8x2_lo(w);
        w23 = fp8x2_lo(w >> 16);
    }
    return fma(w01.x, as_type<float>(x01 << 16),
               fma(w01.y, as_type<float>(x01 & 0xffff0000u),
                   fma(w23.x, as_type<float>(x23 << 16), w23.y * as_type<float>(x23 & 0xffff0000u))));
}

// GGUF row dot for block type T with EB elements per block: the simdgroup walks the row's
// blocks and lane l takes element l of every 32-element chunk, so `gguf_value` specializes on
// a compile-time type and the block index needs no division.
template <uint T, int EB>
inline float gguf_row_dot_t(device const uchar* w, device const ushort* x, device const ushort* rms_w,
                            constant GemvParams& p, float rstd, threadgroup const ushort* sx, int row, int sl) {
    const int nb = int(p.w.k) / EB;
    device const uchar* blk = w + long(row) * nb * p.w.blk_bytes;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b, blk += p.w.blk_bytes) {
        for (int o = 0; o < EB / 32; ++o) {
            const int e = o * 32 + sl;
            acc = fma(gguf_value(blk, T, e), gemv_x(x, rms_w, p, rstd, sx, b * EB + e), acc);
        }
    }
    return acc;
}

// Q4_K row dot over the staged input. Lane l owns bytes 4 * (l % 8) .. + 3 of the 32-byte quant
// group of 64-element chunk l / 8 in every block: their low nibbles are elements
// 64 * ch + 4 * sub + i and their high nibbles the same elements + 32, so each lane decodes 8
// weights from 4 bytes and applies its two sub-block scales and mins once per block.
inline float q4k_row_dot(device const uchar* w, constant GemvParams& p, threadgroup const ushort* sx, int row, int sl) {
    const int nb = int(p.w.k) / 256;
    const int ch = sl >> 3;
    const int qoff = 16 + 32 * ch + 4 * (sl & 7);
    device const uchar* blk = w + long(row) * nb * 144;
    threadgroup const ushort* xs = sx + 64 * ch + 4 * (sl & 7);
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b, blk += 144, xs += 256) {
        float sc0;
        float m0;
        float sc1;
        float m1;
        k4_scale_min(2 * ch, blk + 4, sc0, m0);
        k4_scale_min(2 * ch + 1, blk + 4, sc1, m1);
        float dot_lo = 0.0f;
        float dot_hi = 0.0f;
        float sum_lo = 0.0f;
        float sum_hi = 0.0f;
        for (int i = 0; i < 4; ++i) {
            const uint q = blk[qoff + i];
            const float xl = bf16_to_f(xs[i]);
            const float xh = bf16_to_f(xs[32 + i]);
            dot_lo = fma(float(q & 0x0fu), xl, dot_lo);
            dot_hi = fma(float(q >> 4), xh, dot_hi);
            sum_lo += xl;
            sum_hi += xh;
        }
        acc += half_bytes_to_f(blk) * (sc0 * dot_lo + sc1 * dot_hi) -
               half_bytes_to_f(blk + 2) * (m0 * sum_lo + m1 * sum_hi);
    }
    return acc;
}

// Q6_K row dot over the staged input. A block is two 128-element halves; in half n, position j
// (0..31) of quarter qi is element 128 * n + 32 * qi + j, built from ql[64 n + j + 32 (qi & 1)]
// (low nibble for qi < 2, high for qi >= 2) and bits 2 qi of qh[128 + 32 n + j], scaled by
// sc[192 + 8 n + j / 16 + 2 qi]. Lane l takes half l / 16 and positions 2 (l % 16) and + 1.
inline float q6k_row_dot(device const uchar* w, constant GemvParams& p, threadgroup const ushort* sx, int row, int sl) {
    const int nb = int(p.w.k) / 256;
    const int n = sl >> 4;
    const int j = 2 * (sl & 15);
    device const uchar* blk = w + long(row) * nb * 210;
    threadgroup const ushort* xs = sx + 128 * n + j;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b, blk += 210, xs += 256) {
        float part = 0.0f;
        for (int qi = 0; qi < 4; ++qi) {
            float dot = 0.0f;
            float sum = 0.0f;
            for (int t = 0; t < 2; ++t) {
                const uint ql = blk[64 * n + j + t + 32 * (qi & 1)];
                const uint qh = blk[128 + 32 * n + j + t];
                const uint q = ((qi >> 1) ? (ql >> 4) : (ql & 0x0fu)) | (((qh >> (2 * qi)) & 3u) << 4);
                const float xv = bf16_to_f(xs[32 * qi + t]);
                dot = fma(float(q), xv, dot);
                sum += xv;
            }
            part = fma(float(as_type<char>(blk[192 + 8 * n + (j >> 4) + 2 * qi])), dot - 32.0f * sum, part);
        }
        acc = fma(half_bytes_to_f(blk + 208), part, acc);
    }
    return acc;
}

inline float gguf_row_dot(device const uchar* w, device const ushort* x, device const ushort* rms_w,
                          constant GemvParams& p, float rstd, threadgroup const ushort* sx, int row, int sl) {
    if (p.w.ggml_type == 12u && p.staged != 0) {
        return q4k_row_dot(w, p, sx, row, sl);
    }
    if (p.w.ggml_type == 14u && p.staged != 0) {
        return q6k_row_dot(w, p, sx, row, sl);
    }
    switch (p.w.ggml_type) {
    case 8u:
        return gguf_row_dot_t<8u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 2u:
        return gguf_row_dot_t<2u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 3u:
        return gguf_row_dot_t<3u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 6u:
        return gguf_row_dot_t<6u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 7u:
        return gguf_row_dot_t<7u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 20u:
        return gguf_row_dot_t<20u, 32>(w, x, rms_w, p, rstd, sx, row, sl);
    case 10u:
        return gguf_row_dot_t<10u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    case 11u:
        return gguf_row_dot_t<11u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    case 12u:
        return gguf_row_dot_t<12u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    case 13u:
        return gguf_row_dot_t<13u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    case 14u:
        return gguf_row_dot_t<14u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    case 23u:
        return gguf_row_dot_t<23u, 256>(w, x, rms_w, p, rstd, sx, row, sl);
    default:
        return 0.0f;
    }
}

// Sum of `v` over the 256-thread group, returned to every thread.
inline float group_sum_256(float v, threadgroup float* red, uint tid, uint sg, uint sl) {
    v = simd_sum(v);
    if (sl == 0) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (int i = 0; i < 8; ++i) {
        t += red[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

kernel void dk_gemv_fused_bf16(device const ushort* x [[buffer(0)]],
                               device const ushort* rms_w [[buffer(1)]],
                               device const uchar* weight [[buffer(2)]],
                               device const uchar* scale [[buffer(3)]],
                               device const ushort* bias [[buffer(4)]],
                               device const ushort* residual [[buffer(5)]],
                               device ushort* out [[buffer(6)]],
                               constant GemvParams& p [[buffer(7)]],
                               threadgroup ushort* sx [[threadgroup(0)]],
                               uint tg [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    float rstd = 1.0f;
    const int k = int(p.w.k);
    if (p.act_mode == 2) {
        float sq = 0.0f;
        for (int c = int(tid); c < k; c += 256) {
            const float v = bf16_to_f(x[c]);
            sq += v * v;
        }
        rstd = rsqrt(group_sum_256(sq, red, tid, sg, sl) / float(k) + p.rms_eps);
    }
    if (p.staged != 0) {
        for (int c = int(tid); c < k; c += 256) {
            sx[c] = f_to_bf16(gemv_act(x, rms_w, p, rstd, c));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const int row = int(tg) * 8 + int(sg);
    if (row >= p.n) {
        return;
    }
    float acc = 0.0f;
    if (p.w.format == DK_W_GGUF) {
        acc = gguf_row_dot(weight, x, rms_w, p, rstd, sx, row, int(sl));
    } else if (p.vec != 0) {
        // Each lane reads 16 weight bytes per step: 8 BF16 or 16 FP8 values.
        device const uint4* wr = (device const uint4*)weight;
        threadgroup const uint4* xr = (threadgroup const uint4*)sx;
        if (p.w.format == DK_W_BF16) {
            wr += long(row) * (k / 8);
            for (int v = int(sl); v < k / 8; v += 32) {
                const uint4 a = wr[v];
                const uint4 b = xr[v];
                acc += bf16x2_dot(a.x, b.x) + bf16x2_dot(a.y, b.y) + bf16x2_dot(a.z, b.z) + bf16x2_dot(a.w, b.w);
            }
        } else {
            wr += long(row) * (k / 16);
            for (int v = int(sl); v < k / 16; v += 32) {
                const uint4 a = wr[v];
                const uint4 b0 = xr[2 * v];
                const uint4 b1 = xr[2 * v + 1];
                float s = fp8x4_dot(a.x, b0.x, b0.y) + fp8x4_dot(a.y, b0.z, b0.w) + fp8x4_dot(a.z, b1.x, b1.y) +
                          fp8x4_dot(a.w, b1.z, b1.w);
                if (p.w.format == DK_W_MXFP8) {
                    s *= e8m0_to_f(scale[long(row) * (k >> 5) + (v >> 1)]);
                }
                acc += s;
            }
        }
    } else {
        for (int c = int(sl); c < k; c += 32) {
            acc = fma(weight_value(weight, scale, p.w, row, c), gemv_x(x, rms_w, p, rstd, sx, c), acc);
        }
    }
    acc = simd_sum(acc);
    if (sl == 0) {
        if (p.w.format == DK_W_FP8) {
            acc *= fp8_row_scale(scale, p.w, row);
        }
        if (p.has_bias != 0) {
            acc += bf16_to_f(bias[row]);
        }
        if (p.has_residual != 0) {
            // The BF16 and FP8 GEMVs round their own result before the residual add, as the CUDA
            // kernels do; MXFP8 and GGUF add in FP32.
            const bool rounds = p.w.format == DK_W_BF16 || p.w.format == DK_W_FP8;
            acc = bf16_to_f(residual[row]) + (rounds ? bf16_to_f(f_to_bf16(acc)) : acc);
        }
        out[row] = f_to_bf16(acc);
    }
}

// FP8 activation quantizer modes: 0 none, 1 GELU-tanh, 2 SwiGLU (rows hold 2K values), 3 RMSNorm.
struct Fp8ActParams {
    long m;
    long k;
    int act_mode;
    uint dtype; // 1 FP16, 2 BF16
    int has_rms_w;
    float rms_eps;
};

inline float fp8_act_value(device const uchar* x, device const uchar* rms_w, constant Fp8ActParams& p,
                           long row, long c, float rstd) {
    const long in_stride = p.act_mode == 2 ? 2 * p.k : p.k;
    const ulong base = ulong(row * in_stride);
    const uint dt = p.dtype;
    switch (p.act_mode) {
    case 3: {
        float xn = load_any(x, base + ulong(c), dt) * rstd;
        xn = dt == 1u ? f16_to_f(f_to_f16(xn)) : bf16_to_f(f_to_bf16(xn));
        const float w = p.has_rms_w != 0 ? load_any(rms_w, ulong(c), dt) : 1.0f;
        return dt == 1u ? f16_to_f(f_to_f16(xn * w)) : bf16_to_f(f_to_bf16(xn * w));
    }
    case 2: {
        float sg = silu_f(load_any(x, base + ulong(c), dt));
        sg = dt == 1u ? f16_to_f(f_to_f16(sg)) : bf16_to_f(f_to_bf16(sg));
        const float v = sg * load_any(x, base + ulong(p.k + c), dt);
        return dt == 1u ? f16_to_f(f_to_f16(v)) : bf16_to_f(f_to_bf16(v));
    }
    case 1: {
        const float v = gelu_tanh_f(load_any(x, base + ulong(c), dt));
        return dt == 1u ? f16_to_f(f_to_f16(v)) : bf16_to_f(f_to_bf16(v));
    }
    default:
        return load_any(x, base + ulong(c), dt);
    }
}

inline float fp8_row_rstd(device const uchar* x, constant Fp8ActParams& p, long row, threadgroup float* red,
                          uint tid, uint sg, uint sl) {
    if (p.act_mode != 3) {
        return 1.0f;
    }
    float sq = 0.0f;
    for (long c = tid; c < p.k; c += 256) {
        const float v = load_any(x, ulong(row * p.k + c), p.dtype);
        sq += v * v;
    }
    return rsqrt(group_sum_256(sq, red, tid, sg, sl) / float(p.k) + p.rms_eps);
}

// Static scale: one group per row quantizes activated values by the caller's input scale.
kernel void dk_fp8_quant_static(device const uchar* x [[buffer(0)]],
                                device const uchar* rms_w [[buffer(1)]],
                                device const float* static_scale [[buffer(2)]],
                                device uchar* q [[buffer(3)]],
                                constant Fp8ActParams& p [[buffer(4)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint tid [[thread_index_in_threadgroup]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const long row = long(tg);
    const float rstd = fp8_row_rstd(x, p, row, red, tid, sg, sl);
    const float sc = static_scale[0];
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (long c = tid; c < p.k; c += 256) {
        const float v = clamp(fp8_act_value(x, rms_w, p, row, c, rstd) * inv, -448.0f, 448.0f);
        q[row * p.k + c] = f_to_fp8e4m3(v);
    }
}

// Dynamic scale, pass 1: one group per row writes the activated values to the cache and folds
// the row's absolute maximum into `max_bits` (non-negative floats order like their bits).
kernel void dk_fp8_absmax(device const uchar* x [[buffer(0)]],
                          device const uchar* rms_w [[buffer(1)]],
                          device uchar* cache [[buffer(2)]],
                          device atomic_uint* max_bits [[buffer(3)]],
                          constant Fp8ActParams& p [[buffer(4)]],
                          uint tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]],
                          uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const long row = long(tg);
    const float rstd = fp8_row_rstd(x, p, row, red, tid, sg, sl);
    float lmax = 0.0f;
    for (long c = tid; c < p.k; c += 256) {
        const float v = fp8_act_value(x, rms_w, p, row, c, rstd);
        store_any(cache, ulong(row * p.k + c), p.dtype, v);
        lmax = max(lmax, fabs(v));
    }
    lmax = simd_max(lmax);
    if (sl == 0) {
        red[sg] = lmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float rmax = 0.0f;
        for (int i = 0; i < 8; ++i) {
            rmax = max(rmax, red[i]);
        }
        if (rmax > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(rmax), memory_order_relaxed);
        }
    }
}

// Dynamic scale, pass 0 (`init` = 1) zeroes the maximum; pass 2 turns it into scale = amax / 448.
kernel void dk_fp8_scale_step(device uint* scale_out [[buffer(0)]],
                              constant int& init [[buffer(1)]],
                              uint tid [[thread_position_in_grid]]) {
    if (tid != 0) {
        return;
    }
    if (init != 0) {
        scale_out[1] = 0u;
        return;
    }
    float sc = as_type<float>(scale_out[1]) * (1.0f / 448.0f);
    if (!(sc > 0.0f)) {
        sc = 1e-12f;
    }
    scale_out[0] = as_type<uint>(sc);
}

// Dynamic scale, pass 3: quantizes the cached activations by the finalized scale.
kernel void dk_fp8_quant_cached(device const uchar* cache [[buffer(0)]],
                                device const float* scale [[buffer(1)]],
                                device uchar* q [[buffer(2)]],
                                constant Fp8ActParams& p [[buffer(3)]],
                                uint gid [[thread_position_in_grid]],
                                uint gsz [[threads_per_grid]]) {
    const float sc = scale[0];
    const float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    const ulong total = ulong(p.m * p.k);
    for (ulong i = gid; i < total; i += gsz) {
        q[i] = f_to_fp8e4m3(clamp(load_any(cache, i, p.dtype) * inv, -448.0f, 448.0f));
    }
}
