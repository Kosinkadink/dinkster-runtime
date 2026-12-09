// LLM decode helpers: token embedding gather, the M = 1 QK RMSNorm + RoPE, KV cache writes, the
// GQA decode attention and the on-device token sampler. Scalars that change every step (cache
// position, step index, RNG state) live in device memory so recorded graphs replay unchanged.

struct AttnEmbedParams {
    int vocab_size;
    int dim;
    int w_scale_is_scalar;
    int is_int8;
    int convrot_group_size;
};

inline int attn_clamp_token(int tok, int vocab_size) {
    if (tok < 0) {
        tok = 0;
    }
    if (tok >= vocab_size) {
        tok = vocab_size - 1;
    }
    return tok;
}

// Grid (num_tokens, ceil(dim / 256)) of 256 threads. BF16 rows copy through; INT8 rows scale by
// the row (or scalar) scale and, for ConvRot256 weights, undo the 256-wide rotation of each
// column block in threadgroup memory (radix-4 butterflies, then the 1/16 normalization).
kernel void dk_llm_embed_gather_bf16(device const uchar* weight [[buffer(0)]],
                                     device const float* w_scales [[buffer(1)]],
                                     device const int* token_ids [[buffer(2)]],
                                     device ushort* out [[buffer(3)]],
                                     constant AttnEmbedParams& p [[buffer(4)]],
                                     uint2 tg [[threadgroup_position_in_grid]],
                                     uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float smem_rot[256];
    const long t = long(tg.x);
    const int col = int(tg.y) * 256 + int(tid);
    const int tok = attn_clamp_token(token_ids[t], p.vocab_size);

    if (p.is_int8 == 0) {
        if (col < p.dim) {
            out[t * p.dim + col] = ((device const ushort*)weight)[long(tok) * p.dim + col];
        }
        return;
    }

    const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[tok];
    float val = col < p.dim ? float(((device const char*)weight)[long(tok) * p.dim + col]) * ws : 0.0f;
    if (p.convrot_group_size == 256) {
        smem_rot[tid] = val;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int stride = 1; stride <= 64; stride *= 4) {
            const int qd = (int(tid) / stride) & 3;
            const int base = int(tid) - qd * stride;
            const float nxt = (smem_rot[base] + smem_rot[base + stride] + smem_rot[base + 2 * stride] +
                               smem_rot[base + 3 * stride]) -
                              2.0f * smem_rot[base + (3 - qd) * stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            smem_rot[tid] = nxt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        val = smem_rot[tid] * 0.0625f;
    }
    if (col < p.dim) {
        out[t * p.dim + col] = f_to_bf16(val);
    }
}

kernel void dk_llm_embed_gather_fp8_bf16(device const uchar* w_fp8 [[buffer(0)]],
                                         device const float* w_scales [[buffer(1)]],
                                         device const int* token_ids [[buffer(2)]],
                                         device ushort* out [[buffer(3)]],
                                         constant AttnEmbedParams& p [[buffer(4)]],
                                         uint2 tg [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    const long t = long(tg.x);
    const int col = int(tg.y) * 256 + int(tid);
    if (col >= p.dim) {
        return;
    }
    const int tok = attn_clamp_token(token_ids[t], p.vocab_size);
    const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[tok];
    out[t * p.dim + col] = f_to_bf16(fp8e4m3_to_f(w_fp8[long(tok) * p.dim + col]) * ws);
}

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

struct AttnKvWriteParams {
    long src_row_stride;
    ulong total;
    int start_pos;
    int kv_width;
};

// Copies [seq_len, kv_width] rows (row stride `src_row_stride`) into caches of kv_width-wide
// rows starting at row `start_pos`.
kernel void dk_kv_cache_write_prefill_bf16(device const ushort* k_src [[buffer(0)]],
                                           device const ushort* v_src [[buffer(1)]],
                                           device ushort* k_cache [[buffer(2)]],
                                           device ushort* v_cache [[buffer(3)]],
                                           constant AttnKvWriteParams& p [[buffer(4)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long s = long(idx / ulong(p.kv_width));
        const long c = long(idx % ulong(p.kv_width));
        const long dst = (long(p.start_pos) + s) * p.kv_width + c;
        const long src = s * p.src_row_stride + c;
        k_cache[dst] = k_src[src];
        v_cache[dst] = v_src[src];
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

// Tree reduction over the group's 256 (value, index) pairs: larger value wins, equal values go
// to the lower non-negative index. The winner ends in slot 0.
inline void attn_argmax_256(threadgroup float* s_val, threadgroup int* s_idx, uint tid) {
    for (uint s = 128; s >= 1; s >>= 1) {
        if (tid < s) {
            const float ov = s_val[tid + s];
            const int oi = s_idx[tid + s];
            const float mv = s_val[tid];
            const int mi = s_idx[tid];
            if (ov > mv || (ov == mv && oi >= 0 && (mi < 0 || oi < mi))) {
                s_val[tid] = ov;
                s_idx[tid] = oi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Sampler pass 1: 64 groups of 256 threads; each group writes the top 4 (value, index) pairs of
// its grid-stride shard of the logits.
kernel void dk_llm_sample_token_bf16_top4(device const ushort* logits [[buffer(0)]],
                                          device float* cand_vals [[buffer(1)]],
                                          device int* cand_idxs [[buffer(2)]],
                                          constant int& vocab_size [[buffer(3)]],
                                          uint bid [[threadgroup_position_in_grid]],
                                          uint groups [[threadgroups_per_grid]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int best_i[4] = {-1, -1, -1, -1};
    const int grid_stride = int(groups) * 256;
    for (int i = int(bid) * 256 + int(tid); i < vocab_size; i += grid_stride) {
        const float v = bf16_to_f(logits[i]);
        if (v > best_v[3]) {
            int pos = 3;
            while (pos > 0 && v > best_v[pos - 1]) {
                best_v[pos] = best_v[pos - 1];
                best_i[pos] = best_i[pos - 1];
                --pos;
            }
            best_v[pos] = v;
            best_i[pos] = i;
        }
    }

    int ptr = 0;
    for (int k = 0; k < 4; ++k) {
        s_val[tid] = best_v[ptr];
        s_idx[tid] = best_i[ptr];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attn_argmax_256(s_val, s_idx, tid);
        const int win_i = s_idx[0];
        if (tid == 0) {
            cand_vals[bid * 4 + k] = s_val[0];
            cand_idxs[bid * 4 + k] = win_i;
        }
        if (best_i[ptr] == win_i && ptr < 3) {
            ++ptr;
        } else if (best_i[ptr] == win_i) {
            best_v[ptr] = -1e30f;
            best_i[ptr] = -1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

struct AttnSampleParams {
    int max_steps;
    int do_sample;
    int top_k;
    float temperature;
    float top_p;
};

inline void attn_commit_token(int chosen, device int* cur_tok, device int* gen_ids, device int* step_idx,
                              device int* cache_pos, int max_steps) {
    cur_tok[0] = chosen;
    const int step = step_idx[0];
    if (step >= 0 && step < max_steps) {
        gen_ids[step] = chosen;
    }
    step_idx[0] = step + 1;
    cache_pos[0] = cache_pos[0] + 1;
}

// Sampler pass 2: one group over the 256 candidates. Greedy argmax, or temperature + top-k
// (at most 64) + top-p sampling with an xorshift64* draw; writes the token, records it in
// gen_ids[*step_idx] and advances the step index and cache position.
kernel void dk_llm_sample_token_bf16_pick(device const float* cand_vals [[buffer(0)]],
                                          device const int* cand_idxs [[buffer(1)]],
                                          device int* cur_tok [[buffer(2)]],
                                          device int* gen_ids [[buffer(3)]],
                                          device int* step_idx [[buffer(4)]],
                                          device int* cache_pos [[buffer(5)]],
                                          device ulong* rng_state [[buffer(6)]],
                                          constant AttnSampleParams& p [[buffer(7)]],
                                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float s_val[256];
    threadgroup int s_idx[256];
    threadgroup float s_top_v[64];
    threadgroup int s_top_i[64];
    float my_v = cand_vals[tid];
    int my_i = cand_idxs[tid];

    if (p.do_sample == 0 || p.temperature <= 1e-5f || p.top_k == 1) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attn_argmax_256(s_val, s_idx, tid);
        if (tid == 0) {
            attn_commit_token(s_idx[0] >= 0 ? s_idx[0] : 0, cur_tok, gen_ids, step_idx, cache_pos, p.max_steps);
        }
        return;
    }

    const int eff_k = (p.top_k > 0 && p.top_k < 64) ? p.top_k : 64;
    for (int k = 0; k < eff_k; ++k) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        attn_argmax_256(s_val, s_idx, tid);
        const int win_i = s_idx[0];
        if (tid == 0) {
            s_top_v[k] = s_val[0];
            s_top_i[k] = win_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (my_i == win_i) {
            my_v = -1e30f;
            my_i = -1;
        }
    }
    if (tid != 0) {
        return;
    }

    const float inv_t = 1.0f / p.temperature;
    const float max_logit = s_top_v[0] * inv_t;
    float probs[64];
    float sum_p = 0.0f;
    int valid_k = 0;
    for (int k = 0; k < eff_k; ++k) {
        if (s_top_i[k] < 0) {
            break;
        }
        const float pr = precise::exp(s_top_v[k] * inv_t - max_logit);
        probs[k] = pr;
        sum_p += pr;
        ++valid_k;
    }
    if (valid_k <= 0 || sum_p <= 0.0f) {
        valid_k = 1;
        probs[0] = 1.0f;
        sum_p = 1.0f;
    }

    float cum = 0.0f;
    int keep_k = valid_k;
    if (p.top_p > 0.0f && p.top_p < 1.0f) {
        for (int k = 0; k < valid_k; ++k) {
            cum += probs[k] / sum_p;
            if (cum >= p.top_p) {
                keep_k = k + 1;
                break;
            }
        }
    }
    float kept_sum = 0.0f;
    for (int k = 0; k < keep_k; ++k) {
        kept_sum += probs[k];
    }

    ulong st = rng_state[0];
    if (st == 0) {
        st = 0x9e3779b97f4a7c15UL;
    }
    st ^= st >> 12;
    st ^= st << 25;
    st ^= st >> 27;
    rng_state[0] = st;
    const ulong rnd = st * 0x2545F4914F6CDD1DUL;
    const float u = (float(rnd >> 40) * (1.0f / 16777216.0f)) * kept_sum;

    int chosen = s_top_i[0];
    float acc_p = 0.0f;
    for (int k = 0; k < keep_k; ++k) {
        acc_p += probs[k];
        if (u <= acc_p || k == keep_k - 1) {
            chosen = s_top_i[k];
            break;
        }
    }
    if (chosen < 0) {
        chosen = 0;
    }
    attn_commit_token(chosen, cur_tok, gen_ids, step_idx, cache_pos, p.max_steps);
}
