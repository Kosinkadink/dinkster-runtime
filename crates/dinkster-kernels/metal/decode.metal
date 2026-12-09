// LLM decode kernels (the M = 1 QK RMSNorm + RoPE and the GQA decode attention) and the W4A8
// ConvRot GEMV over INT8 activations (16-entry FP32 codebook, E4M3 group scales, FP32 channel
// scales). Scalars that change every decode step live in device memory so recorded graphs replay
// unchanged.

struct AttnQkDecodeParams {
    int h_q;
    int head_dim;
    int max_seq_len;
    int add_one;
    int has_q_norm;
    int has_k_norm;
    float eps;
};

// One simdgroup per head of the single decode token: optional RMSNorm with a BF16 weight (plus 1
// when `add_one`), then split-half RoPE at the clamped `*cache_pos`, in place.
kernel void dk_qk_rms_rope_decode_bf16(device ushort* q [[buffer(0)]],
                                       device ushort* k [[buffer(1)]],
                                       device const ushort* q_norm_w [[buffer(2)]],
                                       device const ushort* k_norm_w [[buffer(3)]],
                                       device const float* cos_table [[buffer(4)]],
                                       device const float* sin_table [[buffer(5)]],
                                       device const int* cache_pos [[buffer(6)]],
                                       constant AttnQkDecodeParams& p [[buffer(7)]],
                                       uint tg [[threadgroup_position_in_grid]],
                                       uint sl [[thread_index_in_simdgroup]]) {
    const int head = int(tg);
    const int lane = int(sl);
    const bool is_q = head < p.h_q;
    const int local_h = is_q ? head : head - p.h_q;
    const int hd = p.head_dim;
    device ushort* vec = (is_q ? q : k) + long(local_h) * hd;
    device const ushort* nw = is_q ? q_norm_w : k_norm_w;
    const bool has_nw = (is_q ? p.has_q_norm : p.has_k_norm) != 0;

    int pos = cache_pos[0];
    if (pos < 0) {
        pos = 0;
    }
    if (pos >= p.max_seq_len) {
        pos = p.max_seq_len - 1;
    }

    float rstd = 1.0f;
    if (has_nw) {
        float sq = 0.0f;
        for (int d = lane; d < hd; d += 32) {
            const float x = bf16_to_f(vec[d]);
            sq += x * x;
        }
        rstd = rsqrt(simd_sum(sq) / float(hd) + p.eps);
    }

    const int half_d = hd >> 1;
    device const float* c_row = cos_table + long(pos) * half_d;
    device const float* s_row = sin_table + long(pos) * half_d;
    const float one = p.add_one != 0 ? 1.0f : 0.0f;
    for (int i = lane; i < half_d; i += 32) {
        float x0 = bf16_to_f(vec[i]);
        float x1 = bf16_to_f(vec[half_d + i]);
        if (has_nw) {
            const float w0 = bf16_to_f(nw[i]) + one;
            const float w1 = bf16_to_f(nw[half_d + i]) + one;
            x0 = bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(x0 * rstd)) * w0));
            x1 = bf16_to_f(f_to_bf16(bf16_to_f(f_to_bf16(x1 * rstd)) * w1));
        }
        const float cv = c_row[i];
        const float sv = s_row[i];
        vec[i] = f_to_bf16(x0 * cv - x1 * sv);
        vec[half_d + i] = f_to_bf16(x1 * cv + x0 * sv);
    }
}

struct AttnGqaParams {
    int max_kv_len;
    int hq;
    int hkv;
    int head_dim;
    int has_k_new;
    int has_v_new;
};

// One 128-thread group per query head. The first query head of each KV group appends k_new and
// v_new at the clamped `*cache_pos`; every group then attends over keys 0..pos (0..pos-1 without
// k_new), reading the new row from k_new / v_new so no group depends on another group's write.
// Simdgroup w takes keys w, w + 4, ...; head_dim <= 256.
kernel void dk_gqa_decode_fallback_bf16(device const ushort* q [[buffer(0)]],
                                        device ushort* k_cache [[buffer(1)]],
                                        device ushort* v_cache [[buffer(2)]],
                                        device const ushort* k_new [[buffer(3)]],
                                        device const ushort* v_new [[buffer(4)]],
                                        device const int* cache_pos [[buffer(5)]],
                                        device ushort* out [[buffer(6)]],
                                        constant AttnGqaParams& p [[buffer(7)]],
                                        uint tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float s_m[4];
    threadgroup float s_l[4];
    threadgroup float s_o[4][256];
    const int head_q = int(tg);
    const int lane = int(sl);
    const int warp = int(sg);
    const int hd = p.head_dim;
    const int ngroups = p.hq / p.hkv;
    const int head_kv = head_q / ngroups;
    const long kv_width = long(p.hkv) * hd;

    int pos = cache_pos[0];
    if (pos < 0) {
        pos = 0;
    }
    if (pos >= p.max_kv_len) {
        pos = p.max_kv_len - 1;
    }
    const bool fresh = p.has_k_new != 0 && p.has_v_new != 0;
    device const ushort* kn = k_new + long(head_kv) * hd;
    device const ushort* vn = v_new + long(head_kv) * hd;
    if ((head_q % ngroups) == 0 && fresh) {
        device ushort* kc = k_cache + long(pos) * kv_width + long(head_kv) * hd;
        device ushort* vc = v_cache + long(pos) * kv_width + long(head_kv) * hd;
        for (int d = int(tid); d < hd; d += 128) {
            kc[d] = kn[d];
            vc[d] = vn[d];
        }
    }

    const int seq_len = p.has_k_new != 0 ? pos + 1 : pos;
    const float scale = rsqrt(float(hd));
    device const ushort* q_h = q + long(head_q) * hd;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float o_reg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int t = warp; t < seq_len; t += 4) {
        const bool from_new = fresh && t == pos;
        device const ushort* k_t = from_new ? kn : k_cache + long(t) * kv_width + long(head_kv) * hd;
        device const ushort* v_t = from_new ? vn : v_cache + long(t) * kv_width + long(head_kv) * hd;
        float dot = 0.0f;
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) {
                dot += bf16_to_f(q_h[d]) * bf16_to_f(k_t[d]);
            }
        }
        dot = simd_sum(dot) * scale;
        const float m_new = max(m_i, dot);
        const float alpha = (m_i <= -1e29f) ? 0.0f : precise::exp(m_i - m_new);
        const float pr = precise::exp(dot - m_new);
        l_i = l_i * alpha + pr;
        for (int j = 0; j < 8; ++j) {
            const int d = j * 32 + lane;
            if (d < hd) {
                o_reg[j] = o_reg[j] * alpha + pr * bf16_to_f(v_t[d]);
            }
        }
        m_i = m_new;
    }

    if (lane == 0) {
        s_m[warp] = m_i;
        s_l[warp] = l_i;
    }
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        if (d < hd) {
            s_o[warp][d] = o_reg[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (warp != 0) {
        return;
    }
    const float g_m = max(max(s_m[0], s_m[1]), max(s_m[2], s_m[3]));
    float w_sc[4];
    float g_l = 0.0f;
    for (int w = 0; w < 4; ++w) {
        w_sc[w] = (s_l[w] > 0.0f && s_m[w] > -1e29f) ? precise::exp(s_m[w] - g_m) : 0.0f;
        g_l += s_l[w] * w_sc[w];
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    device ushort* out_h = out + long(head_q) * hd;
    for (int j = 0; j < 8; ++j) {
        const int d = j * 32 + lane;
        if (d < hd) {
            const float sum = s_o[0][d] * w_sc[0] + s_o[1][d] * w_sc[1] + s_o[2][d] * w_sc[2] + s_o[3][d] * w_sc[3];
            out_h[d] = f_to_bf16(sum * inv_l);
        }
    }
}

inline int lowbit_i8_rn_sat(float v) {
    if (isnan(v)) {
        return 0;
    }
    return int(clamp(rint(v), -128.0f, 127.0f));
}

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
