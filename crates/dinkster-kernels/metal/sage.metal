// INT8 SageAttention: per-thread INT8 Q/K quantization (with the K anchor detector and the
// Hadamard rotations), per-channel INT8 V quantization into the permuted [B, H, D, padded_N]
// layout, and the attention kernel that multiplies INT8 Q K^T and unsigned INT8 P times INT8 V.
//
// Apple GPUs have no integer matrix unit. INT8 values are exact in half, and an 8x8x8 simdgroup
// MMA of half inputs with FP32 accumulation sums integer products exactly while every partial
// sum stays below 2^24, which holds for Q K^T up to head_dim 256 and for P V over a 128-key tile.
// The integer results therefore match the CUDA tensor-core results bit for bit before scaling;
// every FP32 step after them follows the CUDA kernel's operations, including the FMAs nvcc
// contracts.

constant constexpr float SAGE_LOG2E = 1.44269504088896340736f;
// Shift of the online-softmax maximum so exp2(score - max) spans the unsigned INT8 range.
constant constexpr float SAGE_S_U8_OFFSET = 7.9943534f;

// Bit tests instead of isnan/isfinite, which fast-math compilation folds to constants.
inline bool sage_is_nan(float v) {
    return (as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u;
}
inline bool sage_is_finite(float v) {
    return (as_type<uint>(v) & 0x7f800000u) != 0x7f800000u;
}

// cvt.rni.sat.s8.f32: round to nearest even, saturate, NaN to 0.
inline char sage_sat_i8(float v) {
    return sage_is_nan(v) ? char(0) : char(clamp(rint(v), -128.0f, 127.0f));
}

// ---------------------------------------------------------------------------------------------
// K anchor detector
// ---------------------------------------------------------------------------------------------

struct SageAnchorParams {
    long stride_b;
    long stride_h;
    long stride_n;
    int lk;
    int c;
    int h_kv;
    uint dtype;
};

// Samples nine evenly spaced keys per (batch, KV head), picks the sample that minimizes the
// residual energy and keeps it as the anchor only when it lowers the sampled energy without
// raising the sampled absmax by more than 12.5%. Writes the key index or -1. The reductions keep
// the CUDA kernel's order: per-thread channel loops, a shuffle-down tree per simdgroup, then the
// four simdgroup partials summed in order.
kernel void dk_sage_k_anchor(device const uchar* k [[buffer(0)]],
                             device int* anchors [[buffer(1)]],
                             constant SageAnchorParams& p [[buffer(2)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr int SAMPLES = 9;
    threadgroup float samples[SAMPLES * 256];
    threadgroup float w_orig_e[4];
    threadgroup float w_orig_m[4];
    threadgroup float w_cand[SAMPLES][4];
    threadgroup float w_best_e[4];
    threadgroup float w_best_m[4];
    threadgroup int selected[1];

    const int h = int(tg.x);
    const int b = int(tg.y);
    const int c = p.c;
    const long bh = long(b) * p.stride_b + long(h) * p.stride_h;
    for (int index = int(tid); index < SAMPLES * c; index += 128) {
        const int sample = index / c;
        const int channel = index - sample * c;
        const int row = sample * (p.lk - 1) / (SAMPLES - 1);
        samples[index] = load_any(k, ulong(bh + long(row) * p.stride_n + channel), p.dtype);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float orig_e = 0.0f;
    float orig_m = 0.0f;
    float cand[SAMPLES];
    for (int i = 0; i < SAMPLES; ++i) {
        cand[i] = 0.0f;
    }
    for (int ch = int(tid); ch < c; ch += 128) {
        float sum = 0.0f;
        for (int s = 0; s < SAMPLES; ++s) {
            const float value = samples[s * c + ch];
            orig_e = fma(value, value, orig_e);
            orig_m = fmax(orig_m, fabs(value));
            sum += value;
        }
        for (int i = 0; i < SAMPLES; ++i) {
            const float distance = fma(float(SAMPLES), samples[i * c + ch], -sum);
            cand[i] = fma(distance, distance, cand[i]);
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        orig_e += simd_shuffle_down(orig_e, off);
        orig_m = fmax(orig_m, simd_shuffle_down(orig_m, off));
        for (int i = 0; i < SAMPLES; ++i) {
            cand[i] += simd_shuffle_down(cand[i], off);
        }
    }
    if (lane == 0) {
        w_orig_e[sg] = orig_e;
        w_orig_m[sg] = orig_m;
        for (int i = 0; i < SAMPLES; ++i) {
            w_cand[i][sg] = cand[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        int best = 0;
        float best_distance = 3.402823466e+38f;
        for (int i = 0; i < SAMPLES; ++i) {
            float distance = 0.0f;
            for (int w = 0; w < 4; ++w) {
                distance += w_cand[i][w];
            }
            if (distance < best_distance) {
                best = i;
                best_distance = distance;
            }
        }
        selected[0] = best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pick = selected[0];
    float best_e = 0.0f;
    float best_m = 0.0f;
    for (int ch = int(tid); ch < c; ch += 128) {
        const float anchor = samples[pick * c + ch];
        for (int s = 0; s < SAMPLES; ++s) {
            const float residual = samples[s * c + ch] - anchor;
            best_e = fma(residual, residual, best_e);
            best_m = fmax(best_m, fabs(residual));
        }
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        best_e += simd_shuffle_down(best_e, off);
        best_m = fmax(best_m, simd_shuffle_down(best_m, off));
    }
    if (lane == 0) {
        w_best_e[sg] = best_e;
        w_best_m[sg] = best_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float total_orig_e = 0.0f;
        float total_orig_m = 0.0f;
        float total_best_e = 0.0f;
        float total_best_m = 0.0f;
        for (int w = 0; w < 4; ++w) {
            total_orig_e += w_orig_e[w];
            total_orig_m = fmax(total_orig_m, w_orig_m[w]);
            total_best_e += w_best_e[w];
            total_best_m = fmax(total_best_m, w_best_m[w]);
        }
        const bool improves = total_best_e < total_orig_e && total_best_m <= total_orig_m * 1.125f;
        anchors[b * p.h_kv + h] = improves ? pick * (p.lk - 1) / (SAMPLES - 1) : -1;
    }
}

// ---------------------------------------------------------------------------------------------
// Per-thread Q / K quantization
// ---------------------------------------------------------------------------------------------

struct SageQkQuantParams {
    long stride_b;
    long stride_h;
    long stride_n;
    int len;
    int c;
    int heads;
    int sc_per_h;
    int warp_rows;
    int rot;
    uint dtype;
    int is_k;
};

inline void sage_convrot4(thread float* v) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = (a0 + a2) * 0.5f;
    v[1] = (a1 + a3) * 0.5f;
    v[2] = (a0 - a2) * 0.5f;
    v[3] = (a1 - a3) * 0.5f;
}

// Walsh-Hadamard butterflies across lanes `1 .. limit - 1` (the H4 over each lane's four
// channels runs first); the lane with the bit set keeps `partner - own`.
inline void sage_lane_butterflies(thread float* v, uint lane, ushort limit) {
    for (ushort bit = 1; bit < limit; bit <<= 1) {
        for (int c = 0; c < 4; ++c) {
            const float other = simd_shuffle_xor(v[c], bit);
            v[c] = (lane & bit) != 0 ? other - v[c] : v[c] + other;
        }
    }
}

// Rotations by `rot`: 4 = H4 per lane, 64 = H64 per half-simdgroup, 128 = fixed random signs then
// H128 across the simdgroup, 129 = H128 without the signs. Q and K use the same one, so Q K^T is
// unchanged up to rounding.
inline void sage_rotate(thread float* v, uint lane, int rot) {
    if (rot == 128) {
        const uint signs = lane < 8 ? 0x1035997bu : lane < 16 ? 0x8087f5eeu : lane < 24 ? 0xee2e4e1au : 0x71132418u;
        const uint shift = (lane & 7u) * 4u;
        for (uint c = 0; c < 4; ++c) {
            const uint flip = ((signs >> (shift + c)) & 1u) ^ 1u;
            v[c] = as_type<float>(as_type<uint>(v[c]) ^ (flip << 31));
        }
    }
    sage_convrot4(v);
    if (rot == 64) {
        sage_lane_butterflies(v, lane, 16);
        for (int c = 0; c < 4; ++c) {
            v[c] *= 0.25f;
        }
    } else if (rot == 128 || rot == 129) {
        sage_lane_butterflies(v, lane, 32);
        for (int c = 0; c < 4; ++c) {
            v[c] *= 0.1767766952966369f;
        }
    }
}

// The rotated values a lane owns of row `n`: four channels per 128-channel tile, zero past the
// head dim, and all zero for rows past the sequence (whose rotation still takes part in the
// simdgroup shuffles).
inline void sage_qk_row(device const uchar* in, long in_bh, constant SageQkQuantParams& p, int n,
                        thread const float* bias, thread float* v, uint lane) {
    const int tiles = (p.c + 127) / 128;
    for (int t = 0; t < 2; ++t) {
        for (int c = 0; c < 4; ++c) {
            v[t * 4 + c] = 0.0f;
        }
        const int ch = t * 128 + int(lane) * 4;
        if (t < tiles && n < p.len) {
            for (int c = 0; c < 4; ++c) {
                if (ch + c < p.c) {
                    v[t * 4 + c] = load_any(in, ulong(in_bh + long(n) * p.stride_n + ch + c), p.dtype) - bias[t * 4 + c];
                }
            }
        }
        if (t < tiles) {
            sage_rotate(v + t * 4, lane, p.rot);
        }
    }
}

// One 128-thread group per (row block, head, batch). Q: each simdgroup quantizes two groups of
// rows {block * warp_rows + g + 8 j} (g = 2 * simdgroup + {0, 1}) and writes scale
// `block * 8 + g`. K: each simdgroup quantizes keys {block * warp_rows + 8 j + 2 g + {0, 1}}
// (g = simdgroup) after subtracting the anchor key, and writes scale `block * 4 + g`. The
// scale is absmax / 127 + 1e-7 of the rotated values; codes round to nearest even.
kernel void dk_sage_quant_qk(device const uchar* in [[buffer(0)]],
                             device char* out [[buffer(1)]],
                             device float* scale [[buffer(2)]],
                             device const int* anchors [[buffer(3)]],
                             constant SageQkQuantParams& p [[buffer(4)]],
                             uint3 tg [[threadgroup_position_in_grid]],
                             uint sg [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    const int blk = int(tg.x);
    const int h = int(tg.y);
    const int b = int(tg.z);
    if (h >= p.heads) {
        return;
    }
    const long in_bh = long(b) * p.stride_b + long(h) * p.stride_h;
    const long out_bh = (long(b) * p.heads + h) * long(p.len) * p.c;
    device float* sc_buf = scale + (long(b) * p.heads + h) * p.sc_per_h;
    const int tiles = (p.c + 127) / 128;

    float bias[8];
    for (int i = 0; i < 8; ++i) {
        bias[i] = 0.0f;
    }
    if (p.is_k != 0) {
        const int anchor = anchors[b * p.heads + h];
        if (anchor >= 0) {
            for (int t = 0; t < tiles; ++t) {
                const int ch = t * 128 + int(lane) * 4;
                for (int c = 0; c < 4; ++c) {
                    if (ch + c < p.c) {
                        bias[t * 4 + c] = load_any(in, ulong(in_bh + long(anchor) * p.stride_n + ch + c), p.dtype);
                    }
                }
            }
        }
    }

    const int groups = p.is_k != 0 ? 1 : 2;
    const int rows = p.is_k != 0 ? p.warp_rows / 4 : p.warp_rows / 8;
    for (int g = 0; g < groups; ++g) {
        const int slot = p.is_k != 0 ? int(sg) : int(sg) * 2 + g;
        float v[8];
        float mx = 0.0f;
        for (int i = 0; i < rows; ++i) {
            const int n = p.is_k != 0 ? blk * p.warp_rows + (i / 2) * 8 + slot * 2 + (i % 2)
                                      : blk * p.warp_rows + slot + i * 8;
            sage_qk_row(in, in_bh, p, n, bias, v, lane);
            for (int j = 0; j < 8; ++j) {
                mx = fmax(mx, fabs(v[j]));
            }
        }
        mx = simd_max(mx);
        const float sc = mx / 127.0f + 1e-7f;
        const float inv_sc = 1.0f / sc;
        if (lane == 0) {
            sc_buf[blk * (p.is_k != 0 ? 4 : 8) + slot] = sc;
        }
        for (int i = 0; i < rows; ++i) {
            const int n = p.is_k != 0 ? blk * p.warp_rows + (i / 2) * 8 + slot * 2 + (i % 2)
                                      : blk * p.warp_rows + slot + i * 8;
            sage_qk_row(in, in_bh, p, n, bias, v, lane);
            if (n >= p.len) {
                continue;
            }
            for (int t = 0; t < tiles; ++t) {
                const int ch = t * 128 + int(lane) * 4;
                for (int c = 0; c < 4; ++c) {
                    if (ch + c < p.c) {
                        out[out_bh + long(n) * p.c + ch + c] = sage_sat_i8(v[t * 4 + c] * inv_sc);
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Per-channel V quantization
// ---------------------------------------------------------------------------------------------

struct SageVQuantParams {
    long sb;
    long sh;
    long sn;
    int n;
    int padded_n;
    int h;
    int d;
    uint dtype;
};

// Position of key `src` in a 16-key group of the INT8 MMA V layout.
inline int sage_v_pos(int src) {
    const int w = src & 15;
    return (src & ~15) | ((w & 1) | (((w >> 3) & 1) << 1) | (((w >> 1) & 1) << 2) | (((w >> 2) & 1) << 3));
}

// Key within its 16-key group stored at position `w` (the inverse of `sage_v_pos`).
inline int sage_v_key(int w) {
    return (w & 1) | (((w >> 2) & 1) << 1) | (((w >> 3) & 1) << 2) | (((w >> 1) & 1) << 3);
}

// One 256-thread group per (batch, head, 8-channel tile): scale = max(absmax / 127, 1e-12) per
// channel, then every key of [0, padded_N) written to its permuted position, zero past N.
kernel void dk_sage_quant_v(device const uchar* v [[buffer(0)]],
                            device char* out [[buffer(1)]],
                            device float* scale [[buffer(2)]],
                            constant SageVQuantParams& p [[buffer(3)]],
                            uint gid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float warp_mx[8][8];
    threadgroup float inv_sh[8];
    const int d_tiles = p.d / 8;
    const int d_tile = int(gid) % d_tiles;
    const int bh = int(gid) / d_tiles;
    const int h = bh % p.h;
    const int b = bh / p.h;
    const int d0 = d_tile * 8;
    const long base = long(b) * p.sb + long(h) * p.sh + d0;

    float mx[8];
    for (int i = 0; i < 8; ++i) {
        mx[i] = 0.0f;
    }
    for (int n = int(tid); n < p.n; n += 256) {
        for (int i = 0; i < 8; ++i) {
            mx[i] = fmax(mx[i], fabs(load_any(v, ulong(base + long(n) * p.sn + i), p.dtype)));
        }
    }
    for (int i = 0; i < 8; ++i) {
        mx[i] = simd_max(mx[i]);
    }
    if (lane == 0) {
        for (int i = 0; i < 8; ++i) {
            warp_mx[i][sg] = mx[i];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 8) {
        float val = 0.0f;
        for (int w = 0; w < 8; ++w) {
            val = fmax(val, warp_mx[tid][w]);
        }
        const float sc = fmax(val * (1.0f / 127.0f), 1e-12f);
        scale[(long(b) * p.h + h) * p.d + d0 + tid] = sc;
        inv_sh[tid] = 1.0f / sc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv[8];
    for (int i = 0; i < 8; ++i) {
        inv[i] = inv_sh[i];
    }
    const long out_row = (long(b) * p.h + h) * p.d + d0;
    for (int src = int(tid); src < p.n; src += 256) {
        const int dst = sage_v_pos(src);
        for (int i = 0; i < 8; ++i) {
            out[(out_row + i) * p.padded_n + dst] = sage_sat_i8(load_any(v, ulong(base + long(src) * p.sn + i), p.dtype) * inv[i]);
        }
    }
    for (int src = p.n + int(tid); src < p.padded_n; src += 256) {
        const int dst = sage_v_pos(src);
        for (int i = 0; i < 8; ++i) {
            out[(out_row + i) * p.padded_n + dst] = char(0);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// INT8 attention
// ---------------------------------------------------------------------------------------------

struct SageAttnParams {
    long q_st_bz;
    long q_st_h;
    long k_st_bz;
    long k_st_h;
    long v_st_bz;
    long v_st_h;
    long o_st_bz;
    long o_st_h;
    long mask_st_b;
    long mask_st_h;
    long mask_st_q;
    long mask_st_k;
    int q_st_n;
    int k_st_n;
    int v_st_d;
    int o_st_n;
    int lq;
    int lk;
    int hq;
    int hkv;
    int q_groups;
    int k_tiles;
    int mask_mode;
    int mask_dtype;
    int out_f16;
    float sm_scale;
};

inline thread float2& sage_frag(thread simdgroup_float8x8& m) {
    return reinterpret_cast<thread float2&>(m.thread_elements());
}

inline thread half2& sage_hfrag(thread simdgroup_half8x8& m) {
    return reinterpret_cast<thread half2&>(m.thread_elements());
}

// A probability rounded to unsigned INT8: nearest even, saturated to [0, 255], NaN to 0.
inline float2 sage_u8(float2 v) {
    return float2(sage_is_nan(v.x) ? 0.0f : clamp(rint(v.x), 0.0f, 255.0f), sage_is_nan(v.y) ? 0.0f : clamp(rint(v.y), 0.0f, 255.0f));
}

// Mask value of one element: the additive bias (0 for boolean masks) and whether the key is kept.
inline float sage_mask_bias(device const uchar* mask, long off, int dtype, thread bool& keep) {
    if (dtype == 3) {
        keep = mask[off] != 0;
        return 0.0f;
    }
    const float bias = dtype == 0 ? ((device const float*)mask)[off]
                       : dtype == 1 ? f16_to_f(((device const ushort*)mask)[off])
                                    : bf16_to_f(((device const ushort*)mask)[off]);
    keep = sage_is_finite(bias);
    return bias;
}

// One K chunk (KC keys x D bytes) or V chunk (64 channels x CK keys) moves global -> registers ->
// threadgroup memory, so the next chunk's loads are in flight while the current one computes.
// Thread `tid` owns 16-byte pieces tid, tid + NT, ...
template <int D, int KC, int NT, int R>
inline void sage_load_k(thread uint4* r, device const char* kb, int k_st_n, int lk, int key0, uint tid) {
#pragma clang loop unroll(full)
    for (int u = 0; u < R; ++u) {
        const int i = int(tid) + u * NT;
        if (i < KC * D / 16) {
            const int row = i / (D / 16);
            const int gk = key0 + row;
            r[u] = gk < lk ? *(device const uint4*)(kb + long(gk) * k_st_n + (i - row * (D / 16)) * 16) : uint4(0);
        }
    }
}

template <int D, int KC, int NT, int R>
inline void sage_store_k(thread const uint4* r, threadgroup char* ks, uint tid) {
#pragma clang loop unroll(full)
    for (int u = 0; u < R; ++u) {
        const int i = int(tid) + u * NT;
        if (i < KC * D / 16) {
            const int row = i / (D / 16);
            *(threadgroup uint4*)(ks + row * (D + 16) + (i - row * (D / 16)) * 16) = r[u];
        }
    }
}

template <int CK, int NT, int R>
inline void sage_load_v(thread uint4* r, device const char* vb, int v_st_d, int dc, int kv0, uint tid) {
#pragma clang loop unroll(full)
    for (int u = 0; u < R; ++u) {
        const int i = int(tid) + u * NT;
        if (i < 64 * CK / 16) {
            const int row = i / (CK / 16);
            r[u] = *(device const uint4*)(vb + long(dc + row) * v_st_d + kv0 + (i - row * (CK / 16)) * 16);
        }
    }
}

// V chunks stage key-major ([CK][64] channels): each 16-byte piece of a channel row holds the 16
// permuted keys of one group.
template <int CK, int NT, int R>
inline void sage_store_v(thread const uint4* r, threadgroup char* vs, uint tid) {
#pragma clang loop unroll(full)
    for (int u = 0; u < R; ++u) {
        const int i = int(tid) + u * NT;
        if (i < 64 * CK / 16) {
            const int row = i / (CK / 16);
            const int g = (i - row * (CK / 16)) * 16;
            const uint4 w = r[u];
            const thread char* bytes = (const thread char*)&w;
#pragma clang loop unroll(full)
            for (int x = 0; x < 16; ++x) {
                vs[(g + sage_v_key(x)) * (64 + 16) + row] = bytes[x];
            }
        }
    }
}

// One threadgroup of BQ / 8 simdgroups (BQ * 4 threads) per BQ-row query tile of one (batch, head);
// each simdgroup owns 8 rows. The next K or V chunk loads into registers while the current one
// computes. Keys run in tiles of CK (the CUDA CTA_K) so every online-softmax update, every
// probability scale and every INT32 P V partial covers the same keys as in CUDA. A lane holds row
// fm and columns fn, fn + 1 of each 8x8 fragment; the four lanes of a row (lane bits 0 and 3) hold
// the columns of the four CUDA threads of that row, so per-lane K scales, denominator partials and
// their reduction follow the CUDA thread order. K stages in chunks of KC keys and V in chunks of
// 64 channels so every head dim fits threadgroup memory.
//
// Mask modes: 0 none, 2 per (query, key) mask, 3 per-key mask, 4 prepared per-key FP32 bias rows
// with per-128-key tile constants.
template <int D, int CK, int BQ>
inline void sage_attn_body(device const char* q, device const char* k, device const char* v, device ushort* o,
                           device const float* q_scale, device const float* k_scale, device const float* v_scale,
                           device const uchar* mask, device const float* tile_bias, constant SageAttnParams& p,
                           threadgroup char* qs, threadgroup char* ks, threadgroup char* vs, uint3 tg, uint tid,
                           uint sg, uint lane) {
    constexpr int NT = BQ * 4;
    constexpr int LDQ = D + 16;
    constexpr int KC = CK < 8192 / D ? CK : 8192 / D;
    constexpr int LDK = D + 16;
    constexpr int LDV = 64 + 16;
    constexpr int NJ = CK / 8;
    constexpr int ND = D / 8;
    constexpr int KR = (KC * D / 16 + NT - 1) / NT;
    constexpr int VR = (64 * CK / 16 + NT - 1) / NT;
    constexpr int PR = KR > VR ? KR : VR;
    const int q0 = int(tg.x) * BQ;
    const int h = int(tg.y);
    const int b = int(tg.z);
    const int hk = h / (p.hq / p.hkv);
    device const char* qb = q + long(b) * p.q_st_bz + long(h) * p.q_st_h;
    device const char* kb = k + long(b) * p.k_st_bz + long(hk) * p.k_st_h;
    device const char* vb = v + long(b) * p.v_st_bz + long(hk) * p.v_st_h;

    for (int i = int(tid); i < BQ * D / 16; i += NT) {
        const int r = i / (D / 16);
        const int c = (i - r * (D / 16)) * 16;
        const int gr = q0 + r;
        *(threadgroup uint4*)(qs + r * LDQ + c) =
            gr < p.lq ? *(device const uint4*)(qb + long(gr) * p.q_st_n + c) : uint4(0);
    }

    const int fq = int(lane) / 4;
    const int fm = (fq & 4) + ((int(lane) / 2) % 4);
    const int fn = (fq & 2) * 2 + (int(lane) % 2) * 2;
    const int rl = int(sg) * 8 + fm;
    const int row = q0 + rl;
    const int qwq = D == 256 ? 16 : 32;
    const float qsc = q_scale[((long(b) * p.hq + h) * p.q_groups + row / qwq) * 8 + row % 8];
    const float orig = p.sm_scale * SAGE_LOG2E;
    const long ks_base = (long(b) * p.hkv + hk) * long(p.k_tiles) * 4;
    const long mask_bh = long(b) * p.mask_st_b + long(h) * p.mask_st_h;

    simdgroup_float8x8 acc[ND];
#pragma clang loop unroll(full)
    for (int i = 0; i < ND; ++i) {
        acc[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    float m = -50000.0f;
    float d = 1.0f;
    bool valid = false;

    uint4 pre[PR];
    sage_load_k<D, KC, NT, KR>(pre, kb, p.k_st_n, p.lk, 0, tid);
    for (int t = 0; t < p.k_tiles; ++t) {
        const int kv0 = t * CK;
        simdgroup_float8x8 s[NJ];
#pragma clang loop unroll(full)
        for (int j = 0; j < NJ; ++j) {
            s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
#pragma clang loop unroll(full)
        for (int kc = 0; kc < CK; kc += KC) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sage_store_k<D, KC, NT, KR>(pre, ks, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (kc + KC < CK) {
                sage_load_k<D, KC, NT, KR>(pre, kb, p.k_st_n, p.lk, kv0 + kc + KC, tid);
            } else {
                sage_load_v<CK, NT, VR>(pre, vb, p.v_st_d, 0, kv0, tid);
            }
#pragma clang loop unroll(full)
            for (int d0 = 0; d0 < D; d0 += 8) {
                simdgroup_half8x8 qm;
                sage_hfrag(qm) = half2(*(threadgroup const char2*)(qs + rl * LDQ + d0 + fn));
#pragma clang loop unroll(full)
                for (int jj = 0; jj < KC / 8; ++jj) {
                    // K^T fragment: row d0 + fm, columns (keys) jj * 8 + fn and jj * 8 + fn + 1.
                    threadgroup const char* kp = ks + (jj * 8 + fn) * LDK + d0 + fm;
                    simdgroup_half8x8 km;
                    sage_hfrag(km) = half2(half(kp[0]), half(kp[LDK]));
                    simdgroup_multiply_accumulate(s[kc / 8 + jj], qm, km, s[kc / 8 + jj]);
                }
            }
        }

        // Each path below sets the scores x, the factor a and the bias tb so that the exponent of
        // element x is fma(x, a, tb - tile_max) and the lane's maximum is fma(max(x), a, -offset)
        // + tb, as in the CUDA path the tile takes.
        const float sm = orig * (qsc * k_scale[ks_base + t * 4 + fn / 2]);
        const bool last = t == p.k_tiles - 1;
        float a = sm;
        float tb = 0.0f;
        float m_init = -FLT_MAX;
        bool rounded_sum = true;
        if (p.mask_mode == 0) {
            if (last) {
                // Final tile: raw scores, keys past Lk at -1e30, denominator from FP32 probabilities.
                m_init = -1.0e30f;
                rounded_sum = false;
#pragma clang loop unroll(full)
                for (int j = 0; j < NJ; ++j) {
                    thread float2& e = sage_frag(s[j]);
                    const int c0 = kv0 + j * 8 + fn;
                    e = float2(c0 < p.lk ? e.x : -1.0e30f, c0 + 1 < p.lk ? e.y : -1.0e30f);
                }
            }
        } else if (p.mask_mode == 2 || p.mask_mode == 3) {
            // Scores scaled first, then masked: keep ? score + bias * log2(e) : -50000.
            a = 1.0f;
            m_init = -50000.0f;
            rounded_sum = false;
#pragma clang loop unroll(full)
            for (int j = 0; j < NJ; ++j) {
                thread float2& e = sage_frag(s[j]);
                for (int u = 0; u < 2; ++u) {
                    const int col = kv0 + j * 8 + fn + u;
                    bool keep = col < p.lk && (p.mask_mode == 3 || row < p.lq);
                    float bias = 0.0f;
                    if (keep) {
                        const long off = mask_bh + long(col) * p.mask_st_k + (p.mask_mode == 2 ? long(row) * p.mask_st_q : 0);
                        bias = sage_mask_bias(mask, off, p.mask_dtype, keep);
                    }
                    valid = valid || keep;
                    e[u] = keep ? fma(e[u] * sm, 1.0f, bias * SAGE_LOG2E) : -50000.0f;
                }
            }
        } else {
            const float tile = tile_bias[mask_bh + kv0 / 128];
            if (D == 128 && !last && sage_is_finite(tile)) {
                // Constant-bias tile: the bias joins the exponent offset.
                tb = tile * SAGE_LOG2E;
            } else {
                a = 1.0f;
                m_init = -50000.0f;
                device const float* bias_row = (device const float*)mask + mask_bh;
#pragma clang loop unroll(full)
                for (int j = 0; j < NJ; ++j) {
                    thread float2& e = sage_frag(s[j]);
                    const int c0 = kv0 + j * 8 + fn;
                    e = float2(fma(e.x, sm, bias_row[c0] * SAGE_LOG2E), fma(e.y, sm, bias_row[c0 + 1] * SAGE_LOG2E));
                }
            }
        }

        float mx = m_init;
#pragma clang loop unroll(full)
        for (int j = 0; j < NJ; ++j) {
            const float2 e = sage_frag(s[j]);
            mx = max(mx, max(e.x, e.y));
        }
        float tile_m = fma(mx, a, -SAGE_S_U8_OFFSET) + tb;
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, ushort(1)));
        tile_m = max(tile_m, simd_shuffle_xor(tile_m, ushort(8)));
        const float m_prev = m;
        m = max(m_prev, tile_m);
        const float smaller = precise::exp2(-fabs(m_prev - tile_m));
        const float o_scale = m_prev < tile_m ? smaller : 1.0f;
        const float pv_scale = tile_m < m_prev ? smaller : 1.0f;
        d *= o_scale;
#pragma clang loop unroll(full)
        for (int i = 0; i < ND; ++i) {
            sage_frag(acc[i]) *= o_scale;
        }
        const float neg_m = tb - tile_m;
#pragma clang loop unroll(full)
        for (int j = 0; j < NJ; j += 2) {
            thread float2& e0 = sage_frag(s[j]);
            thread float2& e1 = sage_frag(s[j + 1]);
            const float2 p0 = float2(precise::exp2(fma(e0.x, a, neg_m)), precise::exp2(fma(e0.y, a, neg_m)));
            const float2 p1 = float2(precise::exp2(fma(e1.x, a, neg_m)), precise::exp2(fma(e1.y, a, neg_m)));
            e0 = sage_u8(p0);
            e1 = sage_u8(p1);
            const float sum = rounded_sum ? (e0.x + e0.y) + (e1.x + e1.y) : (p0.x + p0.y) + (p1.x + p1.y);
            d = fma(sum, pv_scale, d);
        }

#pragma clang loop unroll(full)
        for (int dc = 0; dc < D; dc += 64) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            sage_store_v<CK, NT, VR>(pre, vs, tid);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (dc + 64 < D) {
                sage_load_v<CK, NT, VR>(pre, vb, p.v_st_d, dc + 64, kv0, tid);
            } else if (t + 1 < p.k_tiles) {
                sage_load_k<D, KC, NT, KR>(pre, kb, p.k_st_n, p.lk, kv0 + CK, tid);
            }
            simdgroup_float8x8 part[8];
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                part[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
#pragma clang loop unroll(full)
            for (int j = 0; j < NJ; ++j) {
                simdgroup_half8x8 pm;
                sage_hfrag(pm) = half2(sage_frag(s[j]));
#pragma clang loop unroll(full)
                for (int i = 0; i < 8; ++i) {
                    // V fragment: row (key) j * 8 + fm, columns (channels) i * 8 + fn and + 1.
                    simdgroup_half8x8 vm;
                    sage_hfrag(vm) = half2(*(threadgroup const char2*)(vs + (j * 8 + fm) * LDV + i * 8 + fn));
                    simdgroup_multiply_accumulate(part[i], pm, vm, part[i]);
                }
            }
#pragma clang loop unroll(full)
            for (int i = 0; i < 8; ++i) {
                sage_frag(acc[dc / 8 + i]) = fma(sage_frag(part[i]), float2(pv_scale), sage_frag(acc[dc / 8 + i]));
            }
        }
    }

    d += simd_shuffle_xor(d, ushort(1));
    d += simd_shuffle_xor(d, ushort(8));
    const float d_rcp = 1.0f / d;
    if (p.mask_mode == 2 || p.mask_mode == 3) {
        int any = valid ? 1 : 0;
        any |= simd_shuffle_xor(any, ushort(1));
        any |= simd_shuffle_xor(any, ushort(8));
        valid = any != 0;
    }
    const bool zero_row = (p.mask_mode == 2 || p.mask_mode == 3) && !valid;
    if (row >= p.lq) {
        return;
    }
    device const float* vsc = v_scale + (long(b) * p.hkv + hk) * D;
    device ushort* orow = o + long(b) * p.o_st_bz + long(h) * p.o_st_h + long(row) * p.o_st_n;
#pragma clang loop unroll(full)
    for (int i = 0; i < ND; ++i) {
        const int c = i * 8 + fn;
        float2 e = sage_frag(acc[i]) * d_rcp;
        if (zero_row) {
            e = float2(0.0f);
        }
        e *= float2(vsc[c], vsc[c + 1]);
        if (p.out_f16 != 0) {
            orow[c] = f_to_f16(e.x);
            orow[c + 1] = f_to_f16(e.y);
        } else {
            orow[c] = f_to_bf16(e.x);
            orow[c + 1] = f_to_bf16(e.y);
        }
    }
}

#define SAGE_ATTN_KERNEL(NAME, D, CK, BQ)                                                             \
    kernel void NAME(device const char* q [[buffer(0)]],                                           \
                     device const char* k [[buffer(1)]],                                           \
                     device const char* v [[buffer(2)]],                                           \
                     device ushort* o [[buffer(3)]],                                               \
                     device const float* q_scale [[buffer(4)]],                                    \
                     device const float* k_scale [[buffer(5)]],                                    \
                     device const float* v_scale [[buffer(6)]],                                    \
                     device const uchar* mask [[buffer(7)]],                                       \
                     device const float* tile_bias [[buffer(8)]],                                  \
                     constant SageAttnParams& p [[buffer(9)]],                                     \
                     uint3 tg [[threadgroup_position_in_grid]],                                    \
                     uint tid [[thread_index_in_threadgroup]],                                     \
                     uint sg [[simdgroup_index_in_threadgroup]],                                   \
                     uint sl [[thread_index_in_simdgroup]]) {                                      \
        constexpr int KC = CK < 8192 / D ? CK : 8192 / D;                                           \
        threadgroup uint4 qs[BQ * (D + 16) / 16];                                                  \
        threadgroup uint4 ks[KC * (D + 16) / 16];                                                  \
        threadgroup uint4 vs[CK * (64 + 16) / 16];                                                    \
        sage_attn_body<D, CK, BQ>(q, k, v, o, q_scale, k_scale, v_scale, mask, tile_bias, p,            \
                              (threadgroup char*)qs, (threadgroup char*)ks, (threadgroup char*)vs, \
                              tg, tid, sg, sl);                                                    \
    }

SAGE_ATTN_KERNEL(dk_sage_attn_d64_k64, 64, 64, 64)
SAGE_ATTN_KERNEL(dk_sage_attn_d128_k64, 128, 64, 64)
SAGE_ATTN_KERNEL(dk_sage_attn_d128_k128, 128, 128, 64)
SAGE_ATTN_KERNEL(dk_sage_attn_d256_k64, 256, 64, 32)
SAGE_ATTN_KERNEL(dk_sage_attn_d256_k128, 256, 128, 32)
