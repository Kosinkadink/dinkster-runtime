// Attention kernels.
//
// With FA_D defined (the padded head dimension, a multiple of 16) this file builds the
// FlashAttention-2 forward (fa2/fa2_api.cu: dk_fa2_fwd) for one head-dimension bucket; without it,
// the FP32 / masked SDPA, decode, softmax, T5 bias, KV-cache and token sampler kernels.

#define FOR8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

#ifdef FA_D

// Each 16-wide subgroup owns 8 query rows: one XMX 8x16 tile row block. Q stays in registers as
// the DPAS A operand, S and O accumulate in FP32 registers, and K / V tiles of FA_BN keys are
// staged in local memory in the packed layout the DPAS B operand reads with one block read:
// block (kc, dc) holds 8 rows j of 16 dwords; lane n of row j is the pair along the reduction
// dimension (two consecutive head dims of key n for K, two consecutive keys of column n for V).
// 32 subgroups (all threads of an Xe2 core in 256-register mode) share each staged tile, which
// measured fastest on the B570, where local-memory operand reads and K / V staging rather than
// XMX throughput bound the kernel.
//
// Above 192 (the 256 bucket; CUDA's FA2 stops at 192) Q and O no longer fit one subgroup's
// registers, so FA_SPLIT = 2 subgroups share each 8-row block: each holds half of the head
// dimension of Q and O, computes QK^T over its half, and the pair adds the two partial scores
// through local memory. a + b == b + a, so both see bit-identical scores and run the same softmax;
// each then accumulates P * V for its half of O.
#define FA_NDC (FA_D / 16)
#if FA_D > 192
#define FA_SPLIT 2
#define FA_BN 16
#else
#define FA_SPLIT 1
#define FA_BN 64
#endif
#define FA_HDC (FA_NDC / FA_SPLIT)
#define FA_NKC (FA_BN / 16)
#define FA_SG 32
#define FA_WG (FA_SG * 16)
#define FA_ROWS (FA_SG / FA_SPLIT * 8)
#define FA_TILE_U (FA_BN * FA_D / 2)

#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io) && \
    !defined(DK_ATTN_NO_XMX)
inline float8 fa_mad(short8 a, int8 b, float8 c, const int bf) {
    return bf ? intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, c)
              : intel_sub_group_f16_f16_matrix_mad_k16(a, b, c);
}
#else
inline float8 fa_mad(short8 a, int8 b, float8 c, const int bf) {
    float rc[8];
    vstore8(c, 0, rc);
    short sa[8];
    vstore8(a, 0, sa);
    uint bw[8];
    vstore8(as_uint8(b), 0, bw);
    for (int j = 0; j < 8; ++j) {
        ushort2 bp = as_ushort2(bw[j]);
        float b0 = bf ? bf16_to_f32(bp.x) : f16_to_f32(bp.x);
        float b1 = bf ? bf16_to_f32(bp.y) : f16_to_f32(bp.y);
        for (int r = 0; r < 8; ++r) {
            ushort a0 = as_ushort((short)sub_group_broadcast((int)sa[r], 2 * j));
            ushort a1 = as_ushort((short)sub_group_broadcast((int)sa[r], 2 * j + 1));
            float fa0 = bf ? bf16_to_f32(a0) : f16_to_f32(a0);
            float fa1 = bf ? bf16_to_f32(a1) : f16_to_f32(a1);
            rc[r] = fma(fa0, b0, fma(fa1, b1, rc[r]));
        }
    }
    return vload8(0, rc);
}
#endif

inline short8 fa_pack8(float8 x, const int bf) {
    return bf ? as_short8(intel_convert_bfloat168_as_ushort8(x)) : as_short8(convert_half8_rte(x));
}

inline void fa2_body(const __global ushort* q, long q_sb, long q_ss, long q_sh,
                     const __global ushort* k, long k_sb, long k_ss, long k_sh,
                     const __global ushort* v, long v_sb, long v_ss, long v_sh,
                     __global ushort* o, long o_sb, long o_ss, long o_sh,
                     int sq, int skv, int ratio, int head_dim, float scale_log2, int is_causal,
                     int norm_p, __local uint* kp, __local uint* vp, __local uint* sx, const int bf) {
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int h = get_group_id(1);
    const long bi = get_group_id(2);
    const int row0 = get_group_id(0) * FA_ROWS;
    const int r0 = row0 + sg / FA_SPLIT * 8;
    // First 16-wide head-dimension chunk of Q and O this subgroup holds.
    const int dc0 = sg % FA_SPLIT * FA_HDC;
    // Bottom-right aligned causal mask: key j is visible to query i when j <= i + skv - sq.
    const int diag = skv - sq;

    const __global ushort* qb = q + bi * q_sb + (long)h * q_sh;
    const __global ushort* kb = k + bi * k_sb + (long)(h / ratio) * k_sh;
    const __global ushort* vb = v + bi * v_sb + (long)(h / ratio) * v_sh;
    __global ushort* ob = o + bi * o_sb + (long)h * o_sh;

    short8 aq[FA_HDC];
#pragma unroll
    for (int dc = 0; dc < FA_HDC; ++dc) {
        const int d = (dc0 + dc) * 16 + lane;
#define LOAD_Q(m) aq[dc].s##m = (r0 + m < sq && d < head_dim) ? as_short(qb[(long)(r0 + m) * q_ss + d]) : (short)0;
        FOR8(LOAD_Q)
#undef LOAD_Q
    }

    float8 acc[FA_HDC];
#pragma unroll
    for (int dc = 0; dc < FA_HDC; ++dc) acc[dc] = (float8)(0.0f);
    float8 m_run = (float8)(-INFINITY);
    float8 l_lane = (float8)(0.0f);
    float8 out_scale = (float8)(1.0f);

    // Keys past the last visible one of the work-group's last row are never loaded.
    int kv_end = skv;
    if (is_causal) {
        const int last_row = min(row0 + FA_ROWS, sq) - 1;
        kv_end = clamp(last_row + diag + 1, 0, skv);
    }
    const bool sg_rows = r0 < sq;

    for (int kv0 = 0; kv0 < kv_end; kv0 += FA_BN) {
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int idx = lid; idx < FA_BN * (FA_D / 8); idx += FA_WG) {
            const int key = idx % FA_BN;
            const int d0 = (idx / FA_BN) * 8;
            uint4 w = (uint4)(0u);
            if (kv0 + key < skv && d0 < head_dim) w = as_uint4(vload8(0, kb + (long)(kv0 + key) * k_ss + d0));
            __local uint* dst = kp + (((key >> 4) * FA_NDC + (d0 >> 4)) * 8 + ((d0 & 15) >> 1)) * 16 + (key & 15);
            dst[0] = w.x;
            dst[16] = w.y;
            dst[32] = w.z;
            dst[48] = w.w;
        }
        for (int idx = lid; idx < (FA_BN / 2) * (FA_D / 8); idx += FA_WG) {
            const int d0 = (idx % (FA_D / 8)) * 8;
            const int key = (idx / (FA_D / 8)) * 2;
            ushort8 e0 = (ushort8)(0), e1 = (ushort8)(0);
            if (d0 < head_dim) {
                if (kv0 + key < skv) e0 = vload8(0, vb + (long)(kv0 + key) * v_ss + d0);
                if (kv0 + key + 1 < skv) e1 = vload8(0, vb + (long)(kv0 + key + 1) * v_ss + d0);
            }
            uint8 packed = convert_uint8(e0) | (convert_uint8(e1) << 16);
            vstore8(packed, 0, vp + (((key >> 4) * FA_NDC + (d0 >> 4)) * 8 + ((key & 15) >> 1)) * 16 + (d0 & 15));
        }
        barrier(CLK_LOCAL_MEM_FENCE);

        // Subgroups whose rows are all past sq or fully masked in this tile skip the math (both
        // subgroups of a split pair share their rows, so they skip together).
        const bool active = sg_rows && !(is_causal && kv0 > r0 + 7 + diag);
#if FA_SPLIT == 1
        if (!active) continue;
#endif
        float8 s[FA_NKC];
#pragma unroll
        for (int kc = 0; kc < FA_NKC; ++kc) {
            s[kc] = (float8)(0.0f);
#if FA_SPLIT == 2
            if (!active) continue;
#endif
#pragma unroll
            for (int dc = 0; dc < FA_HDC; ++dc) {
                int8 bk = as_int8(intel_sub_group_block_read8(kp + (kc * FA_NDC + dc0 + dc) * 128));
                s[kc] = fa_mad(aq[dc], bk, s[kc], bf);
            }
        }
#if FA_SPLIT == 2
        // Every subgroup reaches this barrier, active or not.
        __local uint* mine = sx + sg * (FA_NKC * 128);
        if (active) {
#pragma unroll
            for (int kc = 0; kc < FA_NKC; ++kc) intel_sub_group_block_write8(mine + kc * 128, as_uint8(s[kc]));
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (active) {
            __local uint* other = sx + (sg ^ 1) * (FA_NKC * 128);
#pragma unroll
            for (int kc = 0; kc < FA_NKC; ++kc) s[kc] += as_float8(intel_sub_group_block_read8(other + kc * 128));
        }
        if (!active) continue;
#endif

        if (kv0 + FA_BN > skv || (is_causal && kv0 + FA_BN - 1 > r0 + diag)) {
#pragma unroll
            for (int kc = 0; kc < FA_NKC; ++kc) {
                const int key = kv0 + kc * 16 + lane;
#define MASK_S(m) if (key >= skv || (is_causal && key > r0 + m + diag)) s[kc].s##m = -INFINITY;
                FOR8(MASK_S)
#undef MASK_S
            }
        }

        float8 tmax = s[0];
#pragma unroll
        for (int kc = 1; kc < FA_NKC; ++kc) tmax = fmax(tmax, s[kc]);
        float8 m_new;
#define RED_MAX(m) m_new.s##m = fmax(m_run.s##m, sub_group_reduce_max(tmax.s##m));
        FOR8(RED_MAX)
#undef RED_MAX
        // A row with no visible key yet keeps max 0 so exp2 of -inf scores is 0, as in FA2.
        const float8 m_safe = select(m_new, (float8)(0.0f), isequal(m_new, (float8)(-INFINITY)));
        if (any(isnotequal(m_new, m_run))) {
            const float8 alpha = native_exp2((m_run - m_safe) * scale_log2);
            l_lane *= alpha;
#pragma unroll
            for (int dc = 0; dc < FA_HDC; ++dc) acc[dc] *= alpha;
        }
        m_run = m_new;
        const float8 m_scaled = m_safe * scale_log2;

        float8 p[FA_NKC];
        float8 psum = (float8)(0.0f);
#pragma unroll
        for (int kc = 0; kc < FA_NKC; ++kc) {
            p[kc] = native_exp2(fma(s[kc], (float8)(scale_log2), -m_scaled));
            psum += p[kc];
        }
        if (norm_p) {
            // Single-tile short sequences: CUDA normalizes P before rounding it (fa2_short_seq_wmma).
            float8 tot;
#define RED_SUM(m) tot.s##m = sub_group_reduce_add(psum.s##m);
            FOR8(RED_SUM)
#undef RED_SUM
            const float8 inv = select((float8)(0.0f), 1.0f / tot, isgreater(tot, (float8)(0.0f)));
#pragma unroll
            for (int kc = 0; kc < FA_NKC; ++kc) p[kc] *= inv;
        } else {
            l_lane += psum;
        }
        short8 ap[FA_NKC];
#pragma unroll
        for (int kc = 0; kc < FA_NKC; ++kc) ap[kc] = fa_pack8(p[kc], bf);

#pragma unroll
        for (int dc = 0; dc < FA_HDC; ++dc) {
#pragma unroll
            for (int kc = 0; kc < FA_NKC; ++kc) {
                int8 bv = as_int8(intel_sub_group_block_read8(vp + (kc * FA_NDC + dc0 + dc) * 128));
                acc[dc] = fa_mad(ap[kc], bv, acc[dc], bf);
            }
        }
    }

    if (!sg_rows) return;
    if (!norm_p) {
        float8 l;
#define RED_L(m) l.s##m = sub_group_reduce_add(l_lane.s##m);
        FOR8(RED_L)
#undef RED_L
        // Rows without any visible key (or a NaN sum) are written as zeros, as FA2 does.
        out_scale = select(1.0f / l, (float8)(1.0f), isequal(l, (float8)(0.0f)) | isnan(l));
    }
#pragma unroll
    for (int dc = 0; dc < FA_HDC; ++dc) {
        const int d = (dc0 + dc) * 16 + lane;
        if (d < head_dim) {
            const float8 r = acc[dc] * out_scale;
#define STORE_O(m) if (r0 + m < sq) ob[(long)(r0 + m) * o_ss + d] = bf ? f32_to_bf16(r.s##m) : f32_to_f16(r.s##m);
            FOR8(STORE_O)
#undef STORE_O
        }
    }
}

#define FA_KERNEL(NAME, BF)                                                                           \
    __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(FA_WG, 1, 1))) \
    __kernel void NAME(const __global ushort* q, long q_sb, long q_ss, long q_sh,                     \
                       const __global ushort* k, long k_sb, long k_ss, long k_sh,                     \
                       const __global ushort* v, long v_sb, long v_ss, long v_sh,                     \
                       __global ushort* o, long o_sb, long o_ss, long o_sh, int sq, int skv,           \
                       int ratio, int head_dim, float scale_log2, int is_causal, int norm_p) {         \
        __local uint kp[FA_TILE_U] __attribute__((aligned(64)));                                      \
        __local uint vp[FA_TILE_U] __attribute__((aligned(64)));                                      \
        __local uint sx[FA_SPLIT == 2 ? FA_SG * FA_NKC * 128 : 1] __attribute__((aligned(64)));      \
        fa2_body(q, q_sb, q_ss, q_sh, k, k_sb, k_ss, k_sh, v, v_sb, v_ss, v_sh, o, o_sb, o_ss, o_sh,   \
                 sq, skv, ratio, head_dim, scale_log2, is_causal, norm_p, kp, vp, sx, BF);            \
    }

FA_KERNEL(fa2_fwd_bf16, 1)
FA_KERNEL(fa2_fwd_f16, 0)

#else

// One 128-item group (8 subgroups) per query row; subgroup g takes keys g, g + 8, ... with its
// 16 lanes splitting the head dimension, keeps an online softmax, and the 8 partial states are
// merged in local memory (kernels.cu sdpa_f32_kernel / strided_sdpa_f32_kernel,
// vae3d_dit_te.cu masked_biased_sdpa_bf16_kernel). `q_scale` multiplies Q before the dot,
// `s_scale` multiplies the dot; `m_init` / `m_floor` are the running-max start value and the
// threshold at or below which the previous state is treated as empty.
#define SDPA_MAX_D 256
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void sdpa_rows_any(const __global void* q, long q_sb, long q_ss, long q_sh,
                            const __global void* k, long k_sb, long k_ss, long k_sh,
                            const __global void* v, long v_sb, long v_ss, long v_sh,
                            __global void* o, long o_sb, long o_ss, long o_sh,
                            const __global float* bias, int bias_heads, const __global int* valid_lens,
                            int s_len, int head_dim, int out_dim, float q_scale, float s_scale,
                            int is_causal, float m_init, float m_floor, int code) {
    __local float s_m[8];
    __local float s_l[8];
    __local float s_o[8 * SDPA_MAX_D];
    const int qi = get_group_id(0);
    const int hi = get_group_id(1);
    const long bi = get_group_id(2);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();

    const long q_off = bi * q_sb + (long)qi * q_ss + (long)hi * q_sh;
    float qv[SDPA_MAX_D / 16];
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
        const int d = i * 16 + lane;
        qv[i] = d < head_dim ? ld(q, q_off + d, code) * q_scale : 0.0f;
    }

    int k_limit = s_len;
    if (valid_lens) k_limit = min(k_limit, valid_lens[bi]);
    if (is_causal) k_limit = min(k_limit, qi + 1);
    // Keep key 0 when everything is masked so the row stays finite.
    if (k_limit <= 0) k_limit = 1;

    const __global float* bias_row = 0;
    if (bias && bias_heads > 0) bias_row = bias + ((long)(bias_heads == 1 ? 0 : hi) * s_len + qi) * s_len;

    float m_i = m_init;
    float l_i = 0.0f;
    float acc[SDPA_MAX_D / 16];
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) acc[i] = 0.0f;

    for (int ki = sg; ki < k_limit; ki += 8) {
        const long k_off = bi * k_sb + (long)ki * k_ss + (long)hi * k_sh;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
            const int d = i * 16 + lane;
            if (d < head_dim) dot = fma(qv[i], ld(k, k_off + d, code), dot);
        }
        // dk_sdpa_f32 dots over every dimension even past the 256 it writes.
        for (int d = SDPA_MAX_D + lane; d < head_dim; d += 16) {
            dot = fma(ld(q, q_off + d, code) * q_scale, ld(k, k_off + d, code), dot);
        }
        dot = sub_group_reduce_add(dot) * s_scale;
        if (bias_row) dot += bias_row[ki];
        const float m_new = fmax(m_i, dot);
        const float alpha = m_i <= m_floor ? 0.0f : exp(m_i - m_new);
        const float pr = exp(dot - m_new);
        l_i = l_i * alpha + pr;
        m_i = m_new;
        const long v_off = bi * v_sb + (long)ki * v_ss + (long)hi * v_sh;
#pragma unroll
        for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
            const int d = i * 16 + lane;
            if (d < out_dim) acc[i] = acc[i] * alpha + pr * ld(v, v_off + d, code);
        }
    }

    if (lane == 0) {
        s_m[sg] = m_i;
        s_l[sg] = l_i;
    }
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
        const int d = i * 16 + lane;
        if (d < out_dim) s_o[sg * SDPA_MAX_D + d] = acc[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m_g = s_m[0];
    for (int w = 1; w < 8; ++w) m_g = fmax(m_g, s_m[w]);
    float wt[8];
    float l_g = 0.0f;
    for (int w = 0; w < 8; ++w) {
        wt[w] = s_l[w] > 0.0f ? exp(s_m[w] - m_g) : 0.0f;
        l_g += s_l[w] * wt[w];
    }
    const float inv_l = l_g > 0.0f ? 1.0f / l_g : 0.0f;
    const long o_off = bi * o_sb + (long)qi * o_ss + (long)hi * o_sh;
    for (int d = get_local_id(0); d < out_dim; d += 128) {
        float val = 0.0f;
        for (int w = 0; w < 8; ++w) val += s_o[w * SDPA_MAX_D + d] * wt[w];
        st(o, o_off + d, code, val * inv_l);
    }
}

// Portable 128-GRF FlashAttention fallback for non-256-GRF / non-XMX16 Intel GPUs (Xe-HPG
// Alchemist SIMD8 and Xe-LP / Xe-LPG integrated GPUs), supporting GQA, rectangular sq != skv,
// arbitrary [b, s, h] strides, and bottom-right causal masking up to head_dim 256.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void fa_portable_rows(const __global ushort* q, long q_sb, long q_ss, long q_sh,
                               const __global ushort* k, long k_sb, long k_ss, long k_sh,
                               const __global ushort* v, long v_sb, long v_ss, long v_sh,
                               __global ushort* o, long o_sb, long o_ss, long o_sh,
                               int sq, int skv, int ratio, int head_dim, float scale,
                               int is_causal, int is_bf16) {
    __local float s_m[8];
    __local float s_l[8];
    __local float s_o[8 * SDPA_MAX_D];
    const int qi = get_group_id(0);
    const int hi = get_group_id(1);
    const long bi = get_group_id(2);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int code = is_bf16 ? DK_BF16 : DK_F16;
    const int hk = hi / ratio;
    const int diag = skv - sq;

    const long q_off = bi * q_sb + (long)qi * q_ss + (long)hi * q_sh;
    float qv[SDPA_MAX_D / 16];
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
        const int d = i * 16 + lane;
        qv[i] = d < head_dim ? ld(q, q_off + d, code) : 0.0f;
    }

    const int k_limit = is_causal ? clamp(qi + diag + 1, 0, skv) : skv;
    if (k_limit <= 0) {
        const long o_off = bi * o_sb + (long)qi * o_ss + (long)hi * o_sh;
        for (int d = get_local_id(0); d < head_dim; d += 128) st(o, o_off + d, code, 0.0f);
        return;
    }

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float acc[SDPA_MAX_D / 16];
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) acc[i] = 0.0f;

    for (int ki = sg; ki < k_limit; ki += 8) {
        const long k_off = bi * k_sb + (long)ki * k_ss + (long)hk * k_sh;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
            const int d = i * 16 + lane;
            if (d < head_dim) dot = fma(qv[i], ld(k, k_off + d, code), dot);
        }
        dot = sub_group_reduce_add(dot) * scale;
        const float m_new = fmax(m_i, dot);
        const float alpha = m_i == -INFINITY ? 0.0f : exp(m_i - m_new);
        const float pr = exp(dot - m_new);
        l_i = l_i * alpha + pr;
        m_i = m_new;
        const long v_off = bi * v_sb + (long)ki * v_ss + (long)hk * v_sh;
#pragma unroll
        for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
            const int d = i * 16 + lane;
            if (d < head_dim) acc[i] = acc[i] * alpha + pr * ld(v, v_off + d, code);
        }
    }

    if (lane == 0) {
        s_m[sg] = m_i;
        s_l[sg] = l_i;
    }
#pragma unroll
    for (int i = 0; i < SDPA_MAX_D / 16; ++i) {
        const int d = i * 16 + lane;
        if (d < head_dim) s_o[sg * SDPA_MAX_D + d] = acc[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float m_g = s_m[0];
    for (int w = 1; w < 8; ++w) m_g = fmax(m_g, s_m[w]);
    float wt[8];
    float l_g = 0.0f;
    for (int w = 0; w < 8; ++w) {
        wt[w] = s_l[w] > 0.0f ? exp(s_m[w] - m_g) : 0.0f;
        l_g += s_l[w] * wt[w];
    }
    const float inv_l = l_g > 0.0f ? 1.0f / l_g : 0.0f;
    const long o_off = bi * o_sb + (long)qi * o_ss + (long)hi * o_sh;
    for (int d = get_local_id(0); d < head_dim; d += 128) {
        float val = 0.0f;
        for (int w = 0; w < 8; ++w) val += s_o[w * SDPA_MAX_D + d] * wt[w];
        st(o, o_off + d, code, val * inv_l);
    }
}

// Single-token decode attention over a KV cache (kernels.cu gqa_decode_fallback_bf16_kernel and
// the dk_fa2_splitkv_decode contract). One 128-item group per (query head, batch). The new K / V
// row, when given, is written into the cache at the position by the first query head of its KV
// group and read from k_new / v_new directly for that position, so no group depends on another
// group's write. `dot_dim` caps the dimensions used (128 in the fallback), `clamp_pos` clamps the
// position into the cache, and `round_p` rounds probabilities to the element type before P * V.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void decode_attn_any(const __global ushort* q, __global ushort* k_cache, __global ushort* v_cache,
                              long kv_sb, long kv_ss, long kv_sh, const __global ushort* k_new,
                              const __global ushort* v_new, long kn_sb, long kn_sh,
                              const __global int* cache_pos, __global ushort* out, int max_kv_len,
                              int hq, int hkv, int head_dim, int dot_dim, int clamp_pos, int round_p,
                              int code) {
    __local float s_m[8];
    __local float s_l[8];
    __local float s_o[8 * 128];
    const int hqi = get_group_id(0);
    const long bi = get_group_id(1);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int ngroups = hq / hkv;
    const int hk = hqi / ngroups;
    const bool has_new = k_new && v_new;

    int pos = cache_pos[bi];
    if (clamp_pos) pos = clamp(pos, 0, max_kv_len - 1);
    const bool write_new = has_new && pos >= 0 && pos < max_kv_len;
    const __global ushort* kn = has_new ? k_new + bi * kn_sb + (long)hk * kn_sh : 0;
    const __global ushort* vn = has_new ? v_new + bi * kn_sb + (long)hk * kn_sh : 0;
    __global ushort* kc = k_cache + bi * kv_sb + (long)hk * kv_sh;
    __global ushort* vc = v_cache + bi * kv_sb + (long)hk * kv_sh;
    if (write_new && hqi % ngroups == 0) {
        for (int d = get_local_id(0); d < head_dim; d += 128) {
            kc[(long)pos * kv_ss + d] = kn[d];
            vc[(long)pos * kv_ss + d] = vn[d];
        }
    }
    int seq_len = has_new ? pos + 1 : pos;
    seq_len = min(seq_len, max_kv_len);

    const float scale = rsqrt((float)head_dim);
    const __global ushort* qh = q + (bi * hq + hqi) * (long)head_dim;
    float qv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 16 + lane;
        qv[i] = d < dot_dim ? ld(qh, d, code) : 0.0f;
    }

    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
    for (int t = sg; t < seq_len; t += 8) {
        const bool fresh = has_new && t == pos;
        const __global ushort* kt = fresh ? kn : kc + (long)t * kv_ss;
        const __global ushort* vt = fresh ? vn : vc + (long)t * kv_ss;
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 16 + lane;
            if (d < dot_dim) dot += qv[i] * ld(kt, d, code);
        }
        dot = sub_group_reduce_add(dot) * scale;
        const float m_new = fmax(m_i, dot);
        const float alpha = m_i <= -1e29f ? 0.0f : exp(m_i - m_new);
        const float pr = exp(dot - m_new);
        l_i = l_i * alpha + pr;
        const float pv = round_p ? round_to(pr, code) : pr;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int d = i * 16 + lane;
            if (d < dot_dim) acc[i] = acc[i] * alpha + pv * ld(vt, d, code);
        }
        m_i = m_new;
    }

    if (lane == 0) {
        s_m[sg] = m_i;
        s_l[sg] = l_i;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int d = i * 16 + lane;
        if (d < dot_dim) s_o[sg * 128 + d] = acc[i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    float m_g = s_m[0];
    for (int w = 1; w < 8; ++w) m_g = fmax(m_g, s_m[w]);
    float wt[8];
    float l_g = 0.0f;
    for (int w = 0; w < 8; ++w) {
        wt[w] = (s_l[w] > 0.0f && s_m[w] > -1e29f) ? exp(s_m[w] - m_g) : 0.0f;
        l_g += s_l[w] * wt[w];
    }
    const float inv_l = l_g > 0.0f ? 1.0f / l_g : 0.0f;
    __global ushort* oh = out + (bi * hq + hqi) * (long)head_dim;
    for (int d = get_local_id(0); d < dot_dim; d += 128) {
        float val = 0.0f;
        for (int w = 0; w < 8; ++w) val += s_o[w * 128 + d] * wt[w];
        oh[d] = code == DK_BF16 ? f32_to_bf16(val * inv_l) : f32_to_f16(val * inv_l);
    }
}

// In-place BF16 row softmax (kernels.cu softmax_rows_bf16_kernel).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void softmax_rows_bf16(__global ushort* x, int cols) {
    __global ushort* r = x + (long)get_group_id(0) * cols;
    const int t = get_local_id(0);
    float mx = -1e30f;
    for (int c = t; c < cols; c += 256) mx = fmax(mx, bf16_to_f32(r[c]));
    const float row_max = wg_max(mx);
    float sum = 0.0f;
    for (int c = t; c < cols; c += 256) sum += exp(bf16_to_f32(r[c]) - row_max);
    const float inv_sum = 1.0f / fmax(wg_sum(sum), 1e-20f);
    for (int c = t; c < cols; c += 256) r[c] = f32_to_bf16(exp(bf16_to_f32(r[c]) - row_max) * inv_sum);
}

// T5 bidirectional relative-position bias [heads, s, s] from a [num_buckets, heads] table
// (vae3d_dit_te.cu t5_rel_pos_bias_f32_kernel).
__kernel void t5_rel_pos_bias_f32(const __global float* table, __global float* out, int s_len, int heads,
                                  int num_buckets, int max_distance) {
    const long idx = get_global_id(0);
    const long ss = (long)s_len * s_len;
    if (idx >= (long)heads * ss) return;
    const int h = (int)(idx / ss);
    const int rem = (int)(idx % ss);
    const int rel = rem % s_len - rem / s_len;
    const int half_buckets = num_buckets / 2;
    int bucket = rel > 0 ? half_buckets : 0;
    const int abs_rel = abs(rel);
    const int max_exact = half_buckets / 2;
    if (abs_rel < max_exact) {
        bucket += abs_rel;
    } else {
        const float ratio = (float)abs_rel / (float)max_exact;
        const float denom = log((float)max_distance / (float)max_exact);
        int val = max_exact + (int)(log(ratio) / denom * (float)(half_buckets - max_exact));
        if (val > half_buckets - 1) val = half_buckets - 1;
        bucket += val;
    }
    out[idx] = table[bucket * heads + h];
}

// Copies [seq_len, kv_width] K and V rows (source row stride in elements) into the caches at
// start_pos (kernels.cu kv_cache_write_prefill_bf16_kernel).
__kernel void kv_cache_write_prefill_bf16(const __global ushort* k_src, const __global ushort* v_src,
                                          long src_row_stride, __global ushort* k_cache,
                                          __global ushort* v_cache, int start_pos, int seq_len, int kv_width) {
    const long idx = get_global_id(0);
    if (idx >= (long)seq_len * kv_width) return;
    const int s = (int)(idx / kv_width);
    const int c = (int)(idx % kv_width);
    const long dst = (long)(start_pos + s) * kv_width + c;
    const long src = (long)s * src_row_stride + c;
    k_cache[dst] = k_src[src];
    v_cache[dst] = v_src[src];
}

// Token sampler (kernels.cu llm_sample_stage1_bf16_kernel / llm_sample_stage2_kernel). The
// reductions keep CUDA's order and tie rule: larger value wins, equal values prefer the smaller
// valid index.
inline void top_reduce(__local float* s_val, __local int* s_idx, int tid) {
    for (int s = 128; s >= 1; s >>= 1) {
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
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// 64 groups of 256 items; each group writes the top 4 (value, index) pairs of its shard.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void llm_sample_stage1_bf16(const __global ushort* logits, __global float* cand_vals,
                                     __global int* cand_idxs, int vocab_size) {
    __local float s_val[256];
    __local int s_idx[256];
    const int tid = get_local_id(0);
    const int bid = get_group_id(0);
    const int stride = get_num_groups(0) * 256;
    float best_v[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int best_i[4] = {-1, -1, -1, -1};
    for (int i = bid * 256 + tid; i < vocab_size; i += stride) {
        const float v = bf16_to_f32(logits[i]);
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
    for (int kk = 0; kk < 4; ++kk) {
        s_val[tid] = best_v[ptr];
        s_idx[tid] = best_i[ptr];
        barrier(CLK_LOCAL_MEM_FENCE);
        top_reduce(s_val, s_idx, tid);
        const int win_i = s_idx[0];
        if (tid == 0) {
            cand_vals[bid * 4 + kk] = s_val[0];
            cand_idxs[bid * 4 + kk] = win_i;
        }
        if (best_i[ptr] == win_i && ptr < 3) {
            ++ptr;
        } else if (best_i[ptr] == win_i) {
            best_v[ptr] = -1e30f;
            best_i[ptr] = -1;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// One group of 256 items over the 256 candidates: greedy argmax, or temperature + top-k + top-p
// sampling with a xorshift64* draw; then advances the step and cache position counters.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void llm_sample_stage2(const __global float* cand_vals, const __global int* cand_idxs,
                                __global int* cur_tok, __global int* gen_ids, __global int* step_idx,
                                __global int* cache_pos, __global ulong* rng_state, int max_steps,
                                int do_sample, float temperature, int top_k, float top_p) {
    __local float s_val[256];
    __local int s_idx[256];
    __local float s_top_v[64];
    __local int s_top_i[64];
    const int tid = get_local_id(0);
    float my_v = cand_vals[tid];
    int my_i = cand_idxs[tid];

    if (!do_sample || temperature <= 1e-5f || top_k == 1) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        barrier(CLK_LOCAL_MEM_FENCE);
        top_reduce(s_val, s_idx, tid);
        if (tid == 0) {
            const int chosen = s_idx[0] >= 0 ? s_idx[0] : 0;
            *cur_tok = chosen;
            const int step = *step_idx;
            if (step >= 0 && step < max_steps) gen_ids[step] = chosen;
            *step_idx = step + 1;
            *cache_pos = *cache_pos + 1;
        }
        return;
    }

    const int eff_k = (top_k > 0 && top_k < 64) ? top_k : 64;
    for (int kk = 0; kk < eff_k; ++kk) {
        s_val[tid] = my_v;
        s_idx[tid] = my_i;
        barrier(CLK_LOCAL_MEM_FENCE);
        top_reduce(s_val, s_idx, tid);
        const int win_i = s_idx[0];
        if (tid == 0) {
            s_top_v[kk] = s_val[0];
            s_top_i[kk] = win_i;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (my_i == win_i) {
            my_v = -1e30f;
            my_i = -1;
        }
    }

    if (tid == 0) {
        const float inv_t = 1.0f / temperature;
        const float max_logit = s_top_v[0] * inv_t;
        float probs[64];
        float sum_p = 0.0f;
        int valid_k = 0;
        for (int kk = 0; kk < eff_k; ++kk) {
            if (s_top_i[kk] < 0) break;
            // nvcc contracts `v * inv_t - max_logit` into one FMA.
            const float pr = exp(fma(s_top_v[kk], inv_t, -max_logit));
            probs[kk] = pr;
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
        if (top_p > 0.0f && top_p < 1.0f) {
            for (int kk = 0; kk < valid_k; ++kk) {
                cum += probs[kk] / sum_p;
                if (cum >= top_p) {
                    keep_k = kk + 1;
                    break;
                }
            }
        }
        float kept_sum = 0.0f;
        for (int kk = 0; kk < keep_k; ++kk) kept_sum += probs[kk];

        ulong st = *rng_state;
        if (st == 0) st = 0x9e3779b97f4a7c15UL;
        st ^= st >> 12;
        st ^= st << 25;
        st ^= st >> 27;
        *rng_state = st;
        const ulong rnd = st * 0x2545F4914F6CDD1DUL;
        const float u = ((float)(rnd >> 40) * (1.0f / 16777216.0f)) * kept_sum;

        int chosen = s_top_i[0];
        float acc_p = 0.0f;
        for (int kk = 0; kk < keep_k; ++kk) {
            acc_p += probs[kk];
            if (u <= acc_p || kk == keep_k - 1) {
                chosen = s_top_i[kk];
                break;
            }
        }
        if (chosen < 0) chosen = 0;
        *cur_tok = chosen;
        const int step = *step_idx;
        if (step >= 0 && step < max_steps) gen_ids[step] = chosen;
        *step_idx = step + 1;
        *cache_pos = *cache_pos + 1;
    }
}

#endif
