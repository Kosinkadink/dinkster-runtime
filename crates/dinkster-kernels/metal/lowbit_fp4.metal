// 4-bit weight and activation kernels: NVFP4 (E2M1 values with UE4M3 scales per 16 elements and
// an FP32 per-row scale) activation quantization, dequantization, the fused M = 1 GEMV and the
// offline FP32 -> NVFP4 quantizer; W4A8 ConvRot (16-entry FP32 codebook, E4M3 group scales, FP32
// channel scales, INT8 activations) GEMV, INT8 unpack and the offline FP32 -> W4A8 quantizer.
// Lookup helpers come from `lowbit.metal`, which precedes this file in the program.

constant float kLowbitE2m1[16] = {0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
                                  -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// Positive block scale to UE4M3: 0 for non-positive or NaN input, saturating at 448.
inline uchar lowbit_f_to_ue4m3(float v) {
    if (!(v > 0.0f)) {
        return 0;
    }
    return f_to_fp8e4m3(fmin(v, 448.0f));
}

// E2M1 code of `v` (already clamped to [-6, 6]), round to nearest even; the sign bit is kept for
// zero results, as the CUDA FP4 conversion intrinsic does.
inline uchar lowbit_e2m1(float v) {
    const uchar sign = signbit(v) ? uchar(8) : uchar(0);
    const float a = fabs(v);
    uchar code;
    if (a <= 0.25f) {
        code = 0;
    } else if (a < 0.75f) {
        code = 1;
    } else if (a <= 1.25f) {
        code = 2;
    } else if (a < 1.75f) {
        code = 3;
    } else if (a <= 2.5f) {
        code = 4;
    } else if (a < 3.5f) {
        code = 5;
    } else if (a <= 5.0f) {
        code = 6;
    } else {
        code = 7;
    }
    return sign | code;
}

inline uchar lowbit_pack_e2m1(float v0, float v1) { return lowbit_e2m1(v0) | uchar(lowbit_e2m1(v1) << 4); }

// cvt.rni.sat.s8.f32: round to nearest even, saturate, NaN -> 0.
inline int lowbit_i8_rn_sat(float v) {
    if ((as_type<uint>(v) & 0x7fffffffu) > 0x7f800000u) {
        return 0;
    }
    return int(clamp(rint(v), -128.0f, 127.0f));
}

// Butterfly sum over the simdgroup (CUDA __shfl_xor_sync tree); every lane gets the same value.
inline float lowbit_sum_xor(float v) {
    for (ushort mask = 16; mask > 0; mask >>= 1) {
        v += simd_shuffle_xor(v, mask);
    }
    return v;
}

inline float lowbit_block_sum_xor(float v, threadgroup float* red, uint tid, uint sg, uint lane) {
    v = lowbit_sum_xor(v);
    if (lane == 0) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = tid < 8 ? red[lane] : 0.0f;
    if (sg == 0) {
        t = lowbit_sum_xor(t);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        red[0] = t;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = red[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// ---------------------------------------------------------------------------------------------
// dk_nvfp4_quant_act: one 256-thread group per padded row
// ---------------------------------------------------------------------------------------------

struct LowbitNvfp4ActParams {
    long m_real;
    long k;
    float rms_eps;
    uint dtype;   // 1 FP16, 2 BF16
    int act_mode; // 0 none, 1 GELU-tanh, 2 SwiGLU (rows hold 2K values), 3 RMSNorm
    int has_rms_w;
    int has_pre;
    int has_smooth;
    int has_act_out;
};

inline float lowbit_nvfp4_act(device const uchar* x, device const uchar* rms_w, device const uchar* pre,
                              device const uchar* smooth, constant LowbitNvfp4ActParams& p, ulong base, long c,
                              float rstd, thread float& raw) {
    const uint dt = p.dtype;
    float v;
    if (p.act_mode == 3) {
        const float xn = lowbit_round(load_any(x, base + ulong(c), dt) * rstd, dt);
        const float wv = p.has_rms_w != 0 ? load_any(rms_w, ulong(c), dt) : 1.0f;
        v = lowbit_round(xn * wv, dt);
    } else if (p.act_mode == 2) {
        const float sg = lowbit_round(silu_f(load_any(x, base + ulong(c), dt)), dt);
        v = lowbit_round(sg * load_any(x, base + ulong(p.k + c), dt), dt);
    } else if (p.act_mode == 1) {
        v = lowbit_round(gelu_tanh_f(load_any(x, base + ulong(c), dt)), dt);
    } else {
        v = load_any(x, base + ulong(c), dt);
    }
    if (p.has_pre != 0) {
        v *= load_any(pre, ulong(c), dt);
    }
    raw = v;
    if (p.has_smooth != 0) {
        const float sm = load_any(smooth, ulong(c), dt);
        v = fabs(sm) > 1e-12f ? v / sm : 0.0f;
    }
    return v;
}

kernel void dk_nvfp4_quant_act(device const uchar* x [[buffer(0)]], device const uchar* rms_w [[buffer(1)]],
                               device const uchar* pre [[buffer(2)]], device const uchar* smooth [[buffer(3)]],
                               device uchar* act_out [[buffer(4)]], device uchar* q [[buffer(5)]],
                               device uchar* sfa [[buffer(6)]], device float* scale2 [[buffer(7)]],
                               constant LowbitNvfp4ActParams& p [[buffer(8)]],
                               uint row_u [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const long row = long(row_u);
    const long k = p.k;
    const long k_half = k >> 1;
    const long k_blks = k >> 4;
    device uchar* q_row = q + row * k_half;
    device uchar* sf_row = sfa + row * k_blks;
    if (row >= p.m_real) {
        for (long i = tid; i < k_half; i += 256) {
            q_row[i] = 0;
        }
        for (long i = tid; i < k_blks; i += 256) {
            sf_row[i] = 0;
        }
        if (tid == 0) {
            scale2[row] = 0.0f;
        }
        return;
    }
    const ulong base = ulong(row * (p.act_mode == 2 ? 2 * k : k));

    float rstd = 1.0f;
    if (p.act_mode == 3) {
        float sq = 0.0f;
        for (long c = tid; c < k; c += 256) {
            const float v = load_any(x, base + ulong(c), p.dtype);
            sq = fma(v, v, sq);
        }
        rstd = precise::rsqrt(lowbit_block_sum_xor(sq, red, tid, sg, lane) / float(k) + p.rms_eps);
    }

    float local_max = 0.0f;
    for (long c = tid; c < k; c += 256) {
        float raw;
        const float v = lowbit_nvfp4_act(x, rms_w, pre, smooth, p, base, c, rstd, raw);
        if (p.has_act_out != 0) {
            store_any(act_out, ulong(row * k + c), p.dtype, raw);
        }
        local_max = fmax(local_max, fabs(v));
    }
    local_max = simd_max(local_max);
    if (lane == 0) {
        red[sg] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float row_max = 0.0f;
    for (int i = 0; i < 8; ++i) {
        row_max = fmax(row_max, red[i]);
    }
    float s2 = row_max / (448.0f * 6.0f);
    if (!(s2 > 0.0f)) {
        s2 = 1e-12f;
    }
    if (tid == 0) {
        scale2[row] = s2;
    }
    const float inv_s2 = 1.0f / s2;

    for (long blk = tid; blk < k_blks; blk += 256) {
        float vals[16];
        float bmax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float raw;
            vals[i] = lowbit_nvfp4_act(x, rms_w, pre, smooth, p, base, (blk << 4) + i, rstd, raw);
            bmax = fmax(bmax, fabs(vals[i]));
        }
        const uchar bs = lowbit_f_to_ue4m3((bmax * (1.0f / 6.0f)) * inv_s2);
        sf_row[blk] = bs;
        const float q_bs = fp8e4m3_to_f(bs) * s2;
        const float inv_total = q_bs > 0.0f ? 1.0f / q_bs : 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float a0 = fmin(fmax(vals[2 * j] * inv_total, -6.0f), 6.0f);
            const float a1 = fmin(fmax(vals[2 * j + 1] * inv_total, -6.0f), 6.0f);
            q_row[(blk << 3) + j] = lowbit_pack_e2m1(a0, a1);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// dk_nvfp4_dequant_tile: rows [row_offset, row_offset + row_count) of [N, K] NVFP4 to BF16/FP16
// ---------------------------------------------------------------------------------------------

struct LowbitNvfp4DequantParams {
    long row_offset;
    long k;
    ulong total_blocks;
    uint dtype;
};

kernel void dk_nvfp4_dequant_tile(device const uchar* w [[buffer(0)]], device const uchar* sfb [[buffer(1)]],
                                  device const float* w_scale2 [[buffer(2)]], device uchar* out [[buffer(3)]],
                                  constant LowbitNvfp4DequantParams& p [[buffer(4)]],
                                  uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const long k_blks = p.k >> 4;
    for (ulong idx = gid; idx < p.total_blocks; idx += gsz) {
        const long r_local = long(idx) / k_blks;
        const long blk = long(idx) - r_local * k_blks;
        const long r = p.row_offset + r_local;
        const float sc = fp8e4m3_to_f(sfb[r * k_blks + blk]) * w_scale2[r];
        device const uchar* src = w + r * (p.k >> 1) + (blk << 3);
        const ulong dst = ulong(r_local * p.k + (blk << 4));
        for (int j = 0; j < 8; ++j) {
            const uchar b = src[j];
            store_any(out, dst + ulong(2 * j), p.dtype, kLowbitE2m1[b & 0xf] * sc);
            store_any(out, dst + ulong(2 * j + 1), p.dtype, kLowbitE2m1[b >> 4] * sc);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// dk_nvfp4_gemv_fused_bf16: 256-thread groups, one output row per simdgroup
// ---------------------------------------------------------------------------------------------

struct LowbitNvfp4GemvParams {
    int n;
    int k;
    float rms_eps;
    int act_mode; // 0 none, 1 SwiGLU (x holds [gate | up]), 2 RMSNorm, 3 GELU-tanh
    int staged;   // activation staged in threadgroup memory
    int vec;      // K % 32 == 0 and 16-byte aligned rows: two scale blocks per lane step
    int has_rms_w;
    int has_pre;
    int has_smooth;
    int has_act_out;
    int has_bias;
    int has_residual;
};

// The BF16 activation value the CUDA kernel stages; `raw` is the value before smoothing.
inline float lowbit_nvfp4_gemv_act(device const ushort* x, device const ushort* rms_w, device const ushort* pre,
                                   device const ushort* smooth, constant LowbitNvfp4GemvParams& p, float rstd, int c,
                                   thread float& raw) {
    float v;
    if (p.act_mode == 2) {
        const float xn = bf16_to_f(f_to_bf16(bf16_to_f(x[c]) * rstd));
        const float wv = p.has_rms_w != 0 ? bf16_to_f(rms_w[c]) : 1.0f;
        v = bf16_to_f(f_to_bf16(xn * wv));
    } else if (p.act_mode == 1) {
        const float sg = bf16_to_f(f_to_bf16(silu_f(bf16_to_f(x[c]))));
        v = bf16_to_f(f_to_bf16(sg * bf16_to_f(x[p.k + c])));
    } else if (p.act_mode == 3) {
        v = bf16_to_f(f_to_bf16(gelu_tanh_f(bf16_to_f(x[c]))));
    } else {
        v = bf16_to_f(x[c]);
    }
    if (p.has_pre != 0) {
        v *= bf16_to_f(pre[c]);
    }
    raw = v;
    if (p.has_smooth != 0) {
        const float sm = bf16_to_f(smooth[c]);
        v = fabs(sm) > 1e-12f ? v / sm : 0.0f;
    }
    return bf16_to_f(f_to_bf16(v));
}

kernel void dk_nvfp4_gemv_fused_bf16(device const ushort* x [[buffer(0)]], device const ushort* rms_w [[buffer(1)]],
                                     device const ushort* pre [[buffer(2)]], device const ushort* smooth [[buffer(3)]],
                                     device ushort* act_out [[buffer(4)]], device const uchar* w [[buffer(5)]],
                                     device const uchar* sfb [[buffer(6)]], device const float* w_scale2 [[buffer(7)]],
                                     device const ushort* bias [[buffer(8)]], device const ushort* residual [[buffer(9)]],
                                     device ushort* out [[buffer(10)]], constant LowbitNvfp4GemvParams& p [[buffer(11)]],
                                     threadgroup ushort* sx [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int k = p.k;
    float rstd = 1.0f;
    if (p.act_mode == 2) {
        float sq = 0.0f;
        for (int c = int(tid); c < k; c += 256) {
            const float v = bf16_to_f(x[c]);
            sq = fma(v, v, sq);
        }
        rstd = precise::rsqrt(lowbit_block_sum_xor(sq, red, tid, sg, lane) / float(k) + p.rms_eps);
    }
    const bool write_act = p.has_act_out != 0 && tg == 0;
    if (p.staged != 0 || write_act) {
        for (int c = int(tid); c < k; c += 256) {
            float raw;
            const float v = lowbit_nvfp4_gemv_act(x, rms_w, pre, smooth, p, rstd, c, raw);
            if (write_act) {
                act_out[c] = f_to_bf16(raw);
            }
            if (p.staged != 0) {
                sx[c] = f_to_bf16(v);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int n = int(tg) * 8 + int(sg);
    if (n >= p.n) {
        return;
    }
    device const uchar* w_row = w + long(n) * (k >> 1);
    device const uchar* sf_row = sfb + long(n) * (k >> 4);
    float raw;
#define LOWBIT_X(c) (p.staged != 0 ? bf16_to_f(sx[(c)]) : lowbit_nvfp4_gemv_act(x, rms_w, pre, smooth, p, rstd, (c), raw))
    float acc = 0.0f;
    if (p.vec != 0) {
        for (int vi = int(lane); vi < (k >> 5); vi += 32) {
            const float s0 = fp8e4m3_to_f(sf_row[2 * vi]);
            const float s1 = fp8e4m3_to_f(sf_row[2 * vi + 1]);
            device const uchar* wb = w_row + (vi << 4);
            const int c0 = vi << 5;
            float sub0 = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const uchar b = wb[j];
                sub0 = fma(kLowbitE2m1[b & 0xf], LOWBIT_X(c0 + 2 * j), sub0);
                sub0 = fma(kLowbitE2m1[b >> 4], LOWBIT_X(c0 + 2 * j + 1), sub0);
            }
            float sub1 = 0.0f;
            for (int j = 8; j < 16; ++j) {
                const uchar b = wb[j];
                sub1 = fma(kLowbitE2m1[b & 0xf], LOWBIT_X(c0 + 2 * j), sub1);
                sub1 = fma(kLowbitE2m1[b >> 4], LOWBIT_X(c0 + 2 * j + 1), sub1);
            }
            acc = fma(sub0, s0, acc);
            acc = fma(sub1, s1, acc);
        }
    } else {
        for (int blk = int(lane); blk < (k >> 4); blk += 32) {
            const float s = fp8e4m3_to_f(sf_row[blk]);
            device const uchar* wb = w_row + (blk << 3);
            const int c0 = blk << 4;
            float sub = 0.0f;
            for (int j = 0; j < 8; ++j) {
                const uchar b = wb[j];
                sub = fma(kLowbitE2m1[b & 0xf], LOWBIT_X(c0 + 2 * j), sub);
                sub = fma(kLowbitE2m1[b >> 4], LOWBIT_X(c0 + 2 * j + 1), sub);
            }
            acc = fma(sub, s, acc);
        }
    }
#undef LOWBIT_X
    acc = lowbit_sum_xor(acc);
    if (lane == 0) {
        acc *= w_scale2[n];
        if (p.has_bias != 0) {
            acc += bf16_to_f(bias[n]);
        }
        if (p.has_residual != 0) {
            acc = bf16_to_f(residual[n]) + bf16_to_f(f_to_bf16(acc));
        }
        out[n] = f_to_bf16(acc);
    }
}

// ---------------------------------------------------------------------------------------------
// W4A8 ConvRot: element c of row r is i8(codebook[nibble] * E4M3 group scale), the even column
// in the low nibble.
// ---------------------------------------------------------------------------------------------

inline int lowbit_w4a8_weight(device const uchar* w_row, device const uchar* sr_row, constant float* lut, long c,
                              int group_size) {
    const uchar b = w_row[c >> 1];
    const uchar nib = (c & 1) != 0 ? uchar(b >> 4) : uchar(b & 0xf);
    return lowbit_i8_rn_sat(lut[nib] * fp8e4m3_to_f(sr_row[c / group_size]));
}

struct LowbitW4a8GemvParams {
    int n;
    int k;
    int group_size;
    int has_bias;
    int has_residual;
};

// The INT32 dot product is exact, so it matches the CUDA DP4A path for any lane assignment.
kernel void dk_w4a8_gemv_i8act_bf16(device const char* act [[buffer(0)]], device const float* row_scale [[buffer(1)]],
                                    device const uchar* w [[buffer(2)]], device const uchar* s_rel [[buffer(3)]],
                                    device const float* s_channel [[buffer(4)]], constant float* lut [[buffer(5)]],
                                    device const ushort* bias [[buffer(6)]], device const ushort* residual [[buffer(7)]],
                                    device ushort* out [[buffer(8)]], constant LowbitW4a8GemvParams& p [[buffer(9)]],
                                    uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                                    uint lane [[thread_index_in_simdgroup]]) {
    const int n = int(tg) * 8 + int(sg);
    if (n >= p.n) {
        return;
    }
    const int k_pairs = p.k >> 1;
    const int n_groups = p.k / p.group_size;
    device const uchar* w_row = w + long(n) * k_pairs;
    device const uchar* sr_row = s_rel + long(n) * n_groups;
    int acc = 0;
    for (int c = int(lane) * 2; c < 2 * k_pairs; c += 64) {
        acc += lowbit_w4a8_weight(w_row, sr_row, lut, c, p.group_size) * int(act[c]);
        acc += lowbit_w4a8_weight(w_row, sr_row, lut, c + 1, p.group_size) * int(act[c + 1]);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        float val = float(acc) * row_scale[0] * s_channel[n];
        if (p.has_bias != 0) {
            val += bf16_to_f(bias[n]);
        }
        if (p.has_residual != 0) {
            val = bf16_to_f(residual[n]) + bf16_to_f(f_to_bf16(val));
        }
        out[n] = f_to_bf16(val);
    }
}

struct LowbitW4a8UnpackParams {
    long row_offset;
    long k;
    ulong total;
    int group_size;
};

kernel void dk_w4a8_unpack_i8_tile(device const uchar* w [[buffer(0)]], device const uchar* s_rel [[buffer(1)]],
                                   constant float* lut [[buffer(2)]], device char* out [[buffer(3)]],
                                   constant LowbitW4a8UnpackParams& p [[buffer(4)]],
                                   uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const long chunks = p.k >> 4;
    const long n_groups = p.k / p.group_size;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long r_local = long(idx) / chunks;
        const long c16 = long(idx) - r_local * chunks;
        const long r = p.row_offset + r_local;
        device const uchar* w_row = w + r * (p.k >> 1);
        device const uchar* sr_row = s_rel + r * n_groups;
        for (int e = 0; e < 16; ++e) {
            const long c = (c16 << 4) + e;
            out[r_local * p.k + c] = char(lowbit_w4a8_weight(w_row, sr_row, lut, c, p.group_size));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Offline quantizers: dk_quantize_f32_to_nvfp4_hi_first and dk_quantize_f32_to_w4a8_convrot256
// ---------------------------------------------------------------------------------------------

struct LowbitNvfp4QuantParams {
    long k;
    ulong total;
    float per_tensor_scale;
};

// One 16-element block per thread; codes are stored high nibble first (ComfyUI layout).
kernel void dk_quantize_f32_to_nvfp4_hi_first(device const float* w [[buffer(0)]], device uchar* q [[buffer(1)]],
                                              device uchar* scales [[buffer(2)]],
                                              constant LowbitNvfp4QuantParams& p [[buffer(3)]],
                                              uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const long k_blks = p.k >> 4;
    const float ts = p.per_tensor_scale;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long r = long(idx) / k_blks;
        const long blk = long(idx) - r * k_blks;
        device const float* src = w + r * p.k + (blk << 4);
        float vals[16];
        float bmax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            vals[i] = src[i];
            bmax = fmax(bmax, fabs(vals[i]));
        }
        const float inv_ts = ts > 0.0f ? 1.0f / ts : 0.0f;
        const uchar bs = lowbit_f_to_ue4m3((bmax * (1.0f / 6.0f)) * inv_ts);
        scales[idx] = bs;
        const float total_sc = fp8e4m3_to_f(bs) * ts;
        const float inv_sc = total_sc > 0.0f ? 1.0f / total_sc : 0.0f;
        for (int j = 0; j < 8; ++j) {
            const float a0 = fmin(fmax(vals[2 * j] * inv_sc, -6.0f), 6.0f);
            const float a1 = fmin(fmax(vals[2 * j + 1] * inv_sc, -6.0f), 6.0f);
            const uchar lo = lowbit_pack_e2m1(a0, a1);
            q[r * (p.k >> 1) + (blk << 3) + j] = uchar((lo << 4) | (lo >> 4));
        }
    }
}

struct LowbitW4a8QuantParams {
    long k;
};

// Group scale by two alternating least-squares refinements of the codebook fit; also returns
// the codes of the last assignment.
inline float lowbit_w4a8_als(thread const float* gw, constant float* lut, thread uchar* codes) {
    float gmax = 0.0f;
    for (int i = 0; i < 16; ++i) {
        gmax = fmax(gmax, fabs(gw[i]));
    }
    float gs = fmax(gmax, 1e-8f);
    for (int als = 0; als < 2; ++als) {
        const float inv_gs = 1.0f / gs;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = 0; i < 16; ++i) {
            const float nv = gw[i] * inv_gs;
            int best_c = 0;
            float best_d = fabs(nv - lut[0]);
            for (int c = 1; c < 16; ++c) {
                const float d = fabs(nv - lut[c]);
                if (d < best_d) {
                    best_d = d;
                    best_c = c;
                }
            }
            codes[i] = uchar(best_c);
            const float lv = lut[best_c];
            num = fma(gw[i], lv, num);
            den = fma(lv, lv, den);
        }
        gs = fmax(num / fmax(den, 1e-8f), 1e-8f);
    }
    return gs;
}

// One 256-thread group per row: rotate each 256-group by H4^(x4) / 16 into `rot` (FP32 scratch),
// fit per-16 group scales, derive the row's channel scale from the largest fitted value, then
// store E4M3 relative scales and the codes nearest to each value on the INT8 grid the GEMV uses.
kernel void dk_quantize_f32_to_w4a8_convrot256(device const float* w [[buffer(0)]], constant float* lut [[buffer(1)]],
                                               device uchar* q [[buffer(2)]], device uchar* s_rel [[buffer(3)]],
                                               device float* s_channel [[buffer(4)]], device float* rot [[buffer(5)]],
                                               constant LowbitW4a8QuantParams& p [[buffer(6)]],
                                               uint row_u [[threadgroup_position_in_grid]],
                                               uint tid [[thread_index_in_threadgroup]],
                                               uint sg [[simdgroup_index_in_threadgroup]],
                                               uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[256];
    threadgroup float red[8];
    const long row = long(row_u);
    const long k = p.k;
    device const float* src = w + row * k;
    device float* rot_row = rot + row * k;

    for (long g = 0; g < k; g += 256) {
        const long col = g + long(tid);
        buf[tid] = col < k ? src[col] : 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = 1; stride <= 64; stride *= 4) {
            const int qd = (int(tid) / stride) & 3;
            const int base = int(tid) - qd * stride;
            const float out_v =
                lowbit_h4_dot(qd, buf[base], buf[base + stride], buf[base + 2 * stride], buf[base + 3 * stride]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            buf[tid] = out_v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (col < k) {
            rot_row[col] = buf[tid] * 0.0625f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_device);

    const long k_blks = k >> 4;
    float local_max = 0.0f;
    for (long blk = tid; blk < k_blks; blk += 256) {
        float gw[16];
        for (int i = 0; i < 16; ++i) {
            gw[i] = rot_row[(blk << 4) + i];
        }
        uchar codes[16];
        const float gs = lowbit_w4a8_als(gw, lut, codes);
        for (int i = 0; i < 16; ++i) {
            local_max = fmax(local_max, fabs(lut[codes[i]] * gs));
        }
    }
    local_max = simd_max(local_max);
    if (lane == 0) {
        red[sg] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float rmax = 0.0f;
    for (int i = 0; i < 8; ++i) {
        rmax = fmax(rmax, red[i]);
    }
    const float s_chan = fmax(rmax / 127.0f, 1e-8f);
    if (tid == 0) {
        s_channel[row] = s_chan;
    }
    const float inv_s_chan = 1.0f / s_chan;

    for (long blk = tid; blk < k_blks; blk += 256) {
        float gw[16];
        for (int i = 0; i < 16; ++i) {
            gw[i] = rot_row[(blk << 4) + i];
        }
        uchar codes[16];
        const float gs = lowbit_w4a8_als(gw, lut, codes);
        const uchar sr = lowbit_f_to_ue4m3(gs * inv_s_chan);
        s_rel[row * k_blks + blk] = sr;
        const float sr_f = fp8e4m3_to_f(sr);
        float grid_lv[16];
        for (int c = 0; c < 16; ++c) {
            grid_lv[c] = float(lowbit_i8_rn_sat(lut[c] * sr_f));
        }
        for (int j = 0; j < 8; ++j) {
            const float t0 = gw[2 * j] * inv_s_chan;
            const float t1 = gw[2 * j + 1] * inv_s_chan;
            int c0 = 0;
            int c1 = 0;
            float d0 = fabs(t0 - grid_lv[0]);
            float d1 = fabs(t1 - grid_lv[0]);
            for (int c = 1; c < 16; ++c) {
                const float e0 = fabs(t0 - grid_lv[c]);
                if (e0 < d0) {
                    d0 = e0;
                    c0 = c;
                }
                const float e1 = fabs(t1 - grid_lv[c]);
                if (e1 < d1) {
                    d1 = e1;
                    c1 = c;
                }
            }
            q[row * (k >> 1) + (blk << 3) + j] = uchar((c0 & 0xf) | ((c1 & 0xf) << 4));
        }
    }
}
