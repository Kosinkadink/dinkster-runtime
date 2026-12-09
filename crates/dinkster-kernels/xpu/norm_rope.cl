// Per-head RMSNorm, RoPE (split-half, interleaved pairs and the [.., rot_pairs, 2, 2] rotation
// matrix layout), AdaLN modulation, gated residuals, GroupNorm and the Wan channel RMSNorm.
//
// Sources in cuda/: kernels.cu (rope_per_head_inplace_kernel, rms_adaln_segmented_kernel,
// qk_rms_rope_split_half_inplace_kernel, strided_rms_split_rope_kernel,
// qk_rms_rope_decode_bf16_kernel, rms_rope_2x2_per_head_bf16_kernel,
// rms_rope_2x2_full_or_none_bf16_kernel, layernorm_adaln_bf16_kernel,
// gated_residual_adaln_bf16_kernel, groupnorm_silu_nhwc_bf16_kernel), vae3d_dit_te.cu
// (rms_modulate_bf16_kernel, rms_tanh_gated_residual_bf16_kernel, wan_rms_norm_nthwc_bf16_kernel)
// and implicit_conv.cu (fused_qk_rms_rope_2x2_inplace_bf16_kernel,
// fused_dual_qkv_qk_rms_rope_joint_pack_bf16_kernel, rms_tanh_resid_rms_modulate_bf16_kernel).
//
// Row reductions use one 256-item work-group per row. Per-head kernels run 64-item work-groups
// of four 16-wide subgroups, one subgroup per (row, head): group id 0 is the row and group id 1
// covers four heads. In-place per-head kernels have each work-item rewrite only the elements it
// reads after the reduction, so the reduction is the only point that orders reads and writes.

#if defined(cl_khr_fp64)
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
typedef double gn_acc_t;
#else
// Devices without FP64 accumulate the GroupNorm moments in FP32.
typedef float gn_acc_t;
#endif

#define HEADS_PER_GROUP 4
#define HEAD_LANES 16

inline float rbf(float v) { return bf16_to_f32(f32_to_bf16(v)); }

// One work-item per rotated pair of x [rows, heads, head_dim]; cos / sin are
// [rows, heads, head_dim / 2]. split_pe pairs (p, p + half), otherwise (2p, 2p + 1).
__kernel void rope_per_head_bf16(__global ushort* x, const __global float* cos_t, const __global float* sin_t,
                                 long total_pairs, int head_dim, int split_pe) {
    long idx = get_global_id(0);
    if (idx >= total_pairs) return;
    int pairs = head_dim / 2;
    int p = (int)(idx % pairs);
    __global ushort* head = x + (idx / pairs) * head_dim;
    float c = cos_t[idx];
    float s = sin_t[idx];
    int i0 = split_pe ? p : 2 * p;
    int i1 = split_pe ? p + pairs : 2 * p + 1;
    float x0 = bf16_to_f32(head[i0]);
    float x1 = bf16_to_f32(head[i1]);
    head[i0] = f32_to_bf16(c * x0 - s * x1);
    head[i1] = f32_to_bf16(s * x0 + c * x1);
}

// RMSNorm(x) * w rounded to BF16, then * (1 + scale[seg]) + shift[seg]. The BF16 output also
// rounds scale, shift and the product to BF16 before the final add.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_adaln_segmented_bf16(const __global ushort* x, const __global ushort* w,
                                       const __global float* shift_t, const __global float* scale_t,
                                       const __global int* seg_ids, __global void* out, long dim, float eps,
                                       int out_is_f32) {
    long m = get_group_id(0);
    int t = get_local_id(0);
    const __global ushort* xr = x + m * dim;
    long seg = seg_ids[m];
    const __global float* sh = shift_t + seg * dim;
    const __global float* sc = scale_t + seg * dim;
    float sum_sq = 0.0f;
    for (long d = t; d < dim; d += 256) {
        float v = bf16_to_f32(xr[d]);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(wg_sum(sum_sq) / (float)dim + eps);
    for (long d = t; d < dim; d += 256) {
        float wv = w ? bf16_to_f32(w[d]) : 1.0f;
        float h = rbf(bf16_to_f32(xr[d]) * inv_rms * wv);
        if (out_is_f32) {
            ((__global float*)out)[m * dim + d] = h * (1.0f + sc[d]) + sh[d];
        } else {
            float m1 = rbf(h * (1.0f + rbf(sc[d])));
            ((__global ushort*)out)[m * dim + d] = f32_to_bf16(m1 + rbf(sh[d]));
        }
    }
}

// In-place per-head RMSNorm (skipped when there is no weight and eps <= 0) with the normalized
// value rounded to the element type, then split-half RoPE over the first rot_dim elements.
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void qk_rms_rope_split_half(__global void* q_base, long q_stride_s, __global void* k_base, long k_stride_s,
                                     const __global void* q_w, const __global void* k_w,
                                     const __global float* cos_t, const __global float* sin_t, int h_q, int h_k,
                                     int head_dim, int rot_dim, float eps, int add_one, int code) {
    long s = get_group_id(0);
    int hi = (int)get_group_id(1) * HEADS_PER_GROUP + (int)get_sub_group_id();
    int lane = get_sub_group_local_id();
    if (hi >= h_q + h_k) return;
    bool is_q = hi < h_q;
    long off = is_q ? s * q_stride_s + (long)hi * head_dim : s * k_stride_s + (long)(hi - h_q) * head_dim;
    __global void* row = is_q ? q_base : k_base;
    const __global void* nw = is_q ? q_w : k_w;
    bool do_norm = nw || eps > 0.0f;

    float inv_rms = 1.0f;
    if (do_norm) {
        float sum_sq = 0.0f;
        for (int d = lane; d < head_dim; d += HEAD_LANES) {
            float v = ld(row, off + d, code);
            sum_sq = fma(v, v, sum_sq);
        }
        inv_rms = rsqrt(sub_group_reduce_add(sum_sq) / (float)head_dim + eps);
    }
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);

#define QK_NORMED(d)                                                                     \
    (do_norm ? round_to(ld(row, off + (d), code) * inv_rms *                            \
                            ((nw ? ld(nw, (d), code) : 1.0f) + (add_one ? 1.0f : 0.0f)), \
                        code)                                                            \
             : ld(row, off + (d), code))

    int pairs = rot_dim / 2;
    int tail = 0;
    if (cos_t && sin_t && pairs > 0) {
        const __global float* cr = cos_t + s * pairs;
        const __global float* sr = sin_t + s * pairs;
        for (int p = lane; p < pairs; p += HEAD_LANES) {
            float x0 = QK_NORMED(p);
            float x1 = QK_NORMED(p + pairs);
            float c = cr[p];
            float sn = sr[p];
            st(row, off + p, code, c * x0 - sn * x1);
            st(row, off + p + pairs, code, sn * x0 + c * x1);
        }
        tail = rot_dim;
    }
    for (int d = tail + lane; d < head_dim; d += HEAD_LANES) st(row, off + d, code, QK_NORMED(d));
#undef QK_NORMED
}

// Strided row -> contiguous [rows, dim]: full-row RMSNorm with the normalized value rounded to
// BF16 before split-half RoPE per head (cos / sin [rows, heads * head_dim / 2]), or plain
// RMSNorm without rounding when there is no table.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void strided_rms_split_rope_bf16(const __global ushort* src, long src_stride, const __global ushort* w,
                                          const __global float* cos_t, const __global float* sin_t,
                                          __global ushort* dst, long dim, int heads, int head_dim, float eps) {
    long row = get_group_id(0);
    int t = get_local_id(0);
    const __global ushort* sr = src + row * src_stride;
    __global ushort* dr = dst + row * dim;
    float sq = 0.0f;
    for (long c = t; c < dim; c += 256) {
        float v = bf16_to_f32(sr[c]);
        sq = fma(v, v, sq);
    }
    float inv_rms = rsqrt(wg_sum(sq) / (float)dim + eps);
    if (cos_t && sin_t) {
        int half_hd = head_dim >> 1;
        long total_pairs = (long)heads * half_hd;
        const __global float* cr = cos_t + row * total_pairs;
        const __global float* snr = sin_t + row * total_pairs;
        for (long pi = t; pi < total_pairs; pi += 256) {
            int h = (int)(pi / half_hd);
            int p = (int)(pi % half_hd);
            int i0 = h * head_dim + p;
            int i1 = i0 + half_hd;
            float w0 = w ? bf16_to_f32(w[i0]) : 1.0f;
            float w1 = w ? bf16_to_f32(w[i1]) : 1.0f;
            float x0 = rbf(bf16_to_f32(sr[i0]) * inv_rms * w0);
            float x1 = rbf(bf16_to_f32(sr[i1]) * inv_rms * w1);
            float cs = cr[pi];
            float sn = snr[pi];
            dr[i0] = f32_to_bf16(cs * x0 - sn * x1);
            dr[i1] = f32_to_bf16(cs * x1 + sn * x0);
        }
    } else {
        for (long c = t; c < dim; c += 256) {
            float wv = w ? bf16_to_f32(w[c]) : 1.0f;
            dr[c] = f32_to_bf16(bf16_to_f32(sr[c]) * inv_rms * wv);
        }
    }
}

// Single-token in-place QK RMSNorm + split-half RoPE at the position read from device memory,
// clamped to [0, max_seq_len). With a weight, x * rstd and then * (w + add_one) each round to
// BF16; without one the head is not normalized.
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void qk_rms_rope_decode_bf16(__global ushort* q, __global ushort* k, const __global ushort* q_w,
                                      const __global ushort* k_w, const __global float* cos_t,
                                      const __global float* sin_t, const __global int* cache_pos, int h_q, int h_k,
                                      int head_dim, int max_seq_len, float eps, int add_one) {
    int hi = (int)get_group_id(1) * HEADS_PER_GROUP + (int)get_sub_group_id();
    int lane = get_sub_group_local_id();
    if (hi >= h_q + h_k) return;
    bool is_q = hi < h_q;
    __global ushort* vec = (is_q ? q : k) + (long)(is_q ? hi : hi - h_q) * head_dim;
    const __global ushort* nw = is_q ? q_w : k_w;
    int pos = *cache_pos;
    if (pos < 0) pos = 0;
    if (pos >= max_seq_len) pos = max_seq_len - 1;

    float rstd = 1.0f;
    if (nw) {
        float sq = 0.0f;
        for (int d = lane; d < head_dim; d += HEAD_LANES) {
            float v = bf16_to_f32(vec[d]);
            sq += v * v;
        }
        rstd = rsqrt(sub_group_reduce_add(sq) / (float)head_dim + eps);
    }
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);

    int half_hd = head_dim >> 1;
    const __global float* cr = cos_t + (long)pos * half_hd;
    const __global float* sr = sin_t + (long)pos * half_hd;
    float one = add_one ? 1.0f : 0.0f;
    for (int p = lane; p < half_hd; p += HEAD_LANES) {
        float x0 = bf16_to_f32(vec[p]);
        float x1 = bf16_to_f32(vec[half_hd + p]);
        if (nw) {
            x0 = rbf(rbf(x0 * rstd) * (bf16_to_f32(nw[p]) + one));
            x1 = rbf(rbf(x1 * rstd) * (bf16_to_f32(nw[half_hd + p]) + one));
        }
        float cv = cr[p];
        float sv = sr[p];
        vec[p] = f32_to_bf16(x0 * cv - x1 * sv);
        vec[half_hd + p] = f32_to_bf16(x1 * cv + x0 * sv);
    }
}

// Applies the [freqs_b, s_count, rot_pairs, 2, 2] rotation to interleaved pair p of a head:
// (y0, y1) = ((a, b), (c, d)) * (x0, x1); pairs at or past rot_pairs pass through.
inline float2 rope_2x2(const __global float* f_row, int p, int rot_pairs, float x0, float x1) {
    if (f_row && p < rot_pairs) {
        float4 f = vload4(p, f_row);
        return (float2)(f.x * x0 + f.y * x1, f.z * x0 + f.w * x1);
    }
    return (float2)(x0, x1);
}

inline const __global float* freqs_row(const __global float* freqs, int freqs_b, int b, int s_count, int s,
                                       int rot_pairs) {
    if (!freqs) return 0;
    int fb = freqs_b <= 1 ? 0 : b % freqs_b;
    return freqs + ((long)fb * s_count + s) * rot_pairs * 4;
}

// Per-head RMSNorm(head_dim) * w + 2x2 RoPE without intermediate rounding, from a strided
// head to a strided destination head. Shared by the strided, in-place and joint-pack entry points.
// The sum of squares covers the first sq_len elements: the whole head in kernels.cu, whole pairs
// in implicit_conv.cu.
inline void head_rms_rope_2x2(const __global ushort* in, __global ushort* out, const __global ushort* w,
                              const __global float* f_row, int rot_pairs, int head_dim, int sq_len, float eps,
                              int lane) {
    int pairs = head_dim >> 1;
    float sum_sq = 0.0f;
    for (int d = lane; d < sq_len; d += HEAD_LANES) {
        float v = bf16_to_f32(in[d]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrt(sub_group_reduce_add(sum_sq) / (float)head_dim + eps);
    sub_group_barrier(CLK_GLOBAL_MEM_FENCE);
    for (int p = lane; p < pairs; p += HEAD_LANES) {
        float x0 = bf16_to_f32(in[2 * p]) * inv_rms;
        float x1 = bf16_to_f32(in[2 * p + 1]) * inv_rms;
        if (w) {
            x0 *= bf16_to_f32(w[2 * p]);
            x1 *= bf16_to_f32(w[2 * p + 1]);
        }
        float2 y = rope_2x2(f_row, p, rot_pairs, x0, x1);
        out[2 * p] = f32_to_bf16(y.x);
        out[2 * p + 1] = f32_to_bf16(y.y);
    }
}

// norm_mode 1: per-head RMSNorm + 2x2 RoPE. Groups: (b_count * s_count, ceil(heads / 4)).
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void rms_rope_2x2_per_head_bf16(const __global ushort* src, long src_b_stride, long src_s_stride,
                                         const __global ushort* w, const __global float* freqs, int freqs_b,
                                         int rot_pairs, __global ushort* dst, long dst_b_stride, long dst_s_stride,
                                         int s_count, int heads, int head_dim, float eps) {
    int row = get_group_id(0);
    int h = (int)get_group_id(1) * HEADS_PER_GROUP + (int)get_sub_group_id();
    if (h >= heads) return;
    int b = row / s_count;
    int s = row - b * s_count;
    head_rms_rope_2x2(src + b * src_b_stride + s * src_s_stride + (long)h * head_dim,
                      dst + b * dst_b_stride + s * dst_s_stride + (long)h * head_dim, w,
                      freqs_row(freqs, freqs_b, b, s_count, s, rot_pairs), rot_pairs, head_dim, head_dim, eps,
                      get_sub_group_local_id());
}

// norm_mode 2: RMSNorm over heads * head_dim; any other mode: no norm. Then 2x2 RoPE per head.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_rope_2x2_full_or_none_bf16(const __global ushort* src, long src_b_stride, long src_s_stride,
                                             const __global ushort* w, const __global float* freqs, int freqs_b,
                                             int rot_pairs, __global ushort* dst, long dst_b_stride,
                                             long dst_s_stride, int s_count, int heads, int head_dim,
                                             int do_full_rms, float eps) {
    int row = get_group_id(0);
    int t = get_local_id(0);
    int b = row / s_count;
    int s = row - b * s_count;
    int dim = heads * head_dim;
    const __global ushort* in = src + b * src_b_stride + s * src_s_stride;
    __global ushort* out = dst + b * dst_b_stride + s * dst_s_stride;
    float inv_rms = 1.0f;
    if (do_full_rms) {
        float sum_sq = 0.0f;
        for (int d = t; d < dim; d += 256) {
            float v = bf16_to_f32(in[d]);
            sum_sq += v * v;
        }
        inv_rms = rsqrt(wg_sum(sum_sq) / (float)dim + eps);
    }
    int pairs_per_head = head_dim >> 1;
    const __global float* f_row = freqs_row(freqs, freqs_b, b, s_count, s, rot_pairs);
    for (int gp = t; gp < (dim >> 1); gp += 256) {
        int d0 = gp << 1;
        float x0 = bf16_to_f32(in[d0]);
        float x1 = bf16_to_f32(in[d0 + 1]);
        if (do_full_rms) {
            x0 *= inv_rms;
            x1 *= inv_rms;
            if (w) {
                x0 *= bf16_to_f32(w[d0]);
                x1 *= bf16_to_f32(w[d0 + 1]);
            }
        }
        float2 y = rope_2x2(f_row, gp % pairs_per_head, rot_pairs, x0, x1);
        out[d0] = f32_to_bf16(y.x);
        out[d0 + 1] = f32_to_bf16(y.y);
    }
}

// In-place Q and K per-head RMSNorm + 2x2 RoPE on a [b, s, qkv_s_stride] buffer; K heads start
// at k_elem_offset and go to k_compact [b * s, n_kv_heads, head_dim] when it is given.
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void fused_qk_rms_rope_2x2_inplace_bf16(__global ushort* qkv, long qkv_b_stride, long qkv_s_stride,
                                                 int k_elem_offset, __global ushort* k_compact,
                                                 const __global ushort* q_w, const __global ushort* k_w,
                                                 const __global float* freqs, int freqs_b, int rot_pairs,
                                                 int s_count, int n_q_heads, int n_kv_heads, int head_dim,
                                                 float eps) {
    int row = get_group_id(0);
    int h = (int)get_group_id(1) * HEADS_PER_GROUP + (int)get_sub_group_id();
    if (h >= n_q_heads + n_kv_heads) return;
    int b = row / s_count;
    int s = row - b * s_count;
    bool is_k = h >= n_q_heads;
    int local_h = is_k ? h - n_q_heads : h;
    __global ushort* head = qkv + b * qkv_b_stride + s * qkv_s_stride + (is_k ? k_elem_offset : 0) +
                            (long)local_h * head_dim;
    __global ushort* out = (is_k && k_compact) ? k_compact + ((long)row * n_kv_heads + local_h) * head_dim : head;
    head_rms_rope_2x2(head, out, is_k ? k_w : q_w, freqs_row(freqs, freqs_b, b, s_count, s, rot_pairs), rot_pairs,
                      head_dim, head_dim & ~1, eps, get_sub_group_local_id());
}

// Text and image [b, s, 3 * D] QKV rows -> joint Q, K, V [b, s_txt + s_img, D] (batch stride
// joint_b_stride), with per-stream Q / K RMSNorm weights and 2x2 tables [freqs_b, s_stream, ..].
// Groups: (b * (s_txt + s_img), ceil(3 * num_heads / 4)).
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void fused_dual_qkv_joint_pack_bf16(const __global ushort* txt_qkv, long txt_b_stride, long txt_s_stride,
                                             const __global ushort* txt_q_w, const __global ushort* txt_k_w,
                                             const __global float* pe_txt, const __global ushort* img_qkv,
                                             long img_b_stride, long img_s_stride, const __global ushort* img_q_w,
                                             const __global ushort* img_k_w, const __global float* pe_img,
                                             int freqs_b, int rot_pairs, __global ushort* joint_q,
                                             __global ushort* joint_k, __global ushort* joint_v, long joint_b_stride,
                                             int s_txt, int s_img, int num_heads, int head_dim, float eps) {
    int s_tot = s_txt + s_img;
    int row = get_group_id(0);
    int comp_h = (int)get_group_id(1) * HEADS_PER_GROUP + (int)get_sub_group_id();
    int lane = get_sub_group_local_id();
    if (comp_h >= 3 * num_heads) return;
    int b = row / s_tot;
    int s_joint = row - b * s_tot;
    bool is_img = s_joint >= s_txt;
    int s_local = is_img ? s_joint - s_txt : s_joint;
    int d = num_heads * head_dim;
    const __global ushort* src_row = is_img ? img_qkv + b * img_b_stride + s_local * img_s_stride
                                            : txt_qkv + b * txt_b_stride + s_local * txt_s_stride;
    int comp = comp_h / num_heads;
    int h = comp_h - comp * num_heads;
    long dst_off = b * joint_b_stride + (long)s_joint * d + (long)h * head_dim;
    const __global ushort* head_in = src_row + (long)comp * d + (long)h * head_dim;
    if (comp == 2) {
        for (int e = lane; e < (head_dim >> 1) * 2; e += HEAD_LANES) joint_v[dst_off + e] = head_in[e];
        return;
    }
    const __global ushort* w = comp == 0 ? (is_img ? img_q_w : txt_q_w) : (is_img ? img_k_w : txt_k_w);
    const __global float* f_row = freqs_row(is_img ? pe_img : pe_txt, freqs_b, b, is_img ? s_img : s_txt, s_local,
                                            rot_pairs);
    head_rms_rope_2x2(head_in, (comp == 0 ? joint_q : joint_k) + dst_off, w, f_row, rot_pairs, head_dim,
                      head_dim & ~1, eps, lane);
}

// LayerNorm(dim) with optional affine, then y * (1 + scale + base_scale) + (shift + base_shift)
// when any modulation is given. Modulation rows: [b, s % mod_s] (row 0 when mod_s <= 1).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void layernorm_adaln_bf16(const __global ushort* x, const __global ushort* norm_w,
                                   const __global ushort* norm_b, const __global ushort* shift, long shift_b_stride,
                                   long shift_s_stride, const __global ushort* scale, long scale_b_stride,
                                   long scale_s_stride, const __global ushort* base_shift,
                                   const __global ushort* base_scale, int mod_s, __global ushort* out, int s_count,
                                   int dim, float eps) {
    int row = get_group_id(0);
    int t = get_local_id(0);
    int b = row / s_count;
    int s = row - b * s_count;
    int ms = mod_s <= 1 ? 0 : s % mod_s;
    const __global ushort* xr = x + (long)row * dim;
    __global ushort* orow = out + (long)row * dim;
    const __global ushort* shr = shift ? shift + b * shift_b_stride + ms * shift_s_stride : 0;
    const __global ushort* scr = scale ? scale + b * scale_b_stride + ms * scale_s_stride : 0;
    bool has_mod = shr || scr || base_shift || base_scale;

    float sum = 0.0f;
    for (int c = t; c < dim; c += 256) sum += bf16_to_f32(xr[c]);
    float mean = wg_sum(sum) / (float)dim;
    float var_sum = 0.0f;
    for (int c = t; c < dim; c += 256) {
        float diff = bf16_to_f32(xr[c]) - mean;
        var_sum += diff * diff;
    }
    float inv_std = rsqrt(wg_sum(var_sum) / (float)dim + eps);
    for (int c = t; c < dim; c += 256) {
        float y = (bf16_to_f32(xr[c]) - mean) * inv_std;
        if (norm_w) y *= bf16_to_f32(norm_w[c]);
        if (norm_b) y += bf16_to_f32(norm_b[c]);
        if (has_mod) {
            float sc = (scr ? bf16_to_f32(scr[c]) : 0.0f) + (base_scale ? bf16_to_f32(base_scale[c]) : 0.0f);
            float sh = (shr ? bf16_to_f32(shr[c]) : 0.0f) + (base_shift ? bf16_to_f32(base_shift[c]) : 0.0f);
            y = fma(y, 1.0f + sc, sh);
        }
        orow[c] = f32_to_bf16(y);
    }
}

// x[b, s, c] += branch[b, s, c] * (gate[b, s % mod_s, c] + base_gate[c]), gate 1 when neither is
// given. x is contiguous [b, s, dim]; branch and gate are strided.
__kernel void gated_residual_adaln_bf16(__global ushort* x, const __global ushort* branch, long branch_b_stride,
                                        long branch_s_stride, const __global ushort* gate, long gate_b_stride,
                                        long gate_s_stride, const __global ushort* base_gate, int mod_s, int s_count,
                                        int dim, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int c = (int)(idx % dim);
    long row = idx / dim;
    long b = row / s_count;
    long s = row - b * s_count;
    long ms = mod_s <= 1 ? 0 : s % mod_s;
    float br = bf16_to_f32(branch[b * branch_b_stride + s * branch_s_stride + c]);
    float g = 1.0f;
    if (gate || base_gate) {
        g = (gate ? bf16_to_f32(gate[b * gate_b_stride + ms * gate_s_stride + c]) : 0.0f) +
            (base_gate ? bf16_to_f32(base_gate[c]) : 0.0f);
    }
    x[idx] = f32_to_bf16(fma(br, g, bf16_to_f32(x[idx])));
}

// NHWC GroupNorm with FP64 moment sums (var = E[x^2] - mean^2, clamped at 0), FP32 affine and
// optional SiLU. One work-group per (n, group).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void groupnorm_silu_nhwc_bf16(const __global ushort* x, const __global float* w, const __global float* bias,
                                       __global ushort* out, int hw, int c, int num_groups, float eps,
                                       int apply_silu) {
    int ng = get_group_id(0);
    int t = get_local_id(0);
    int b = ng / num_groups;
    int g = ng - b * num_groups;
    int c_per_g = c / num_groups;
    int c_start = g * c_per_g;
    long group_elems = (long)hw * c_per_g;
    long base = (long)b * hw * c + c_start;
    gn_acc_t local_sum = 0;
    gn_acc_t local_sq = 0;
    for (long i = t; i < group_elems; i += 256) {
        long sp = i / c_per_g;
        int gc = (int)(i - sp * c_per_g);
        float v = bf16_to_f32(x[base + sp * c + gc]);
        local_sum += (gn_acc_t)v;
        local_sq += (gn_acc_t)(v * v);
    }
    gn_acc_t mean_d = work_group_reduce_add(local_sum) / (gn_acc_t)group_elems;
    gn_acc_t sq_d = work_group_reduce_add(local_sq) / (gn_acc_t)group_elems;
    float mean = (float)mean_d;
    float var = (float)fmax((gn_acc_t)0, sq_d - mean_d * mean_d);
    float inv_std = rsqrt(var + eps);
    for (long i = t; i < group_elems; i += 256) {
        long sp = i / c_per_g;
        int gc = (int)(i - sp * c_per_g);
        int ch = c_start + gc;
        float v = (bf16_to_f32(x[base + sp * c + gc]) - mean) * inv_std;
        if (w) v *= w[ch];
        if (bias) v += bias[ch];
        if (apply_silu) v = silu_f(v);
        out[base + sp * c + gc] = f32_to_bf16(v);
    }
}

// RMSNorm(x) * w * (1 + scale[b]) with scale broadcast over the sequence.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_modulate_bf16(const __global ushort* x, const __global ushort* w, const __global ushort* scale,
                                long scale_b_stride, __global ushort* out, int s_count, int dim, float eps) {
    int row = get_group_id(0);
    int t = get_local_id(0);
    int b = row / s_count;
    const __global ushort* xr = x + (long)row * dim;
    __global ushort* orow = out + (long)row * dim;
    const __global ushort* scr = scale ? scale + b * scale_b_stride : 0;
    float sq = 0.0f;
    for (int d = t; d < dim; d += 256) {
        float v = bf16_to_f32(xr[d]);
        sq += v * v;
    }
    float inv_rms = rsqrt(wg_sum(sq) / (float)dim + eps);
    for (int d = t; d < dim; d += 256) {
        float wv = w ? bf16_to_f32(w[d]) : 1.0f;
        float normed = bf16_to_f32(xr[d]) * inv_rms * wv;
        float mod = scr ? 1.0f + bf16_to_f32(scr[d]) : 1.0f;
        orow[d] = f32_to_bf16(normed * mod);
    }
}

// x += tanh(gate[b]) * RMSNorm(branch) * w, gate 1 when absent.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_tanh_gated_residual_bf16(__global ushort* x, const __global ushort* branch,
                                           const __global ushort* w, const __global ushort* gate,
                                           long gate_b_stride, int s_count, int dim, float eps) {
    int row = get_group_id(0);
    int t = get_local_id(0);
    int b = row / s_count;
    __global ushort* xr = x + (long)row * dim;
    const __global ushort* br = branch + (long)row * dim;
    const __global ushort* gr = gate ? gate + b * gate_b_stride : 0;
    float sq = 0.0f;
    for (int d = t; d < dim; d += 256) {
        float v = bf16_to_f32(br[d]);
        sq += v * v;
    }
    float inv_rms = rsqrt(wg_sum(sq) / (float)dim + eps);
    for (int d = t; d < dim; d += 256) {
        float wv = w ? bf16_to_f32(w[d]) : 1.0f;
        float normed = bf16_to_f32(br[d]) * inv_rms * wv;
        float g = gr ? tanh(bf16_to_f32(gr[d])) : 1.0f;
        xr[d] = f32_to_bf16(bf16_to_f32(xr[d]) + g * normed);
    }
}

// The gated residual above, then RMSNorm of the BF16 result * mod_w * (1 + scale[b]) into mod_out.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_tanh_resid_rms_modulate_bf16(__global ushort* x, const __global ushort* branch,
                                               const __global ushort* res_w, const __global ushort* gate,
                                               long gate_b_stride, const __global ushort* mod_w,
                                               const __global ushort* scale, long scale_b_stride,
                                               __global ushort* mod_out, int s_count, int dim, float eps) {
    int row = get_group_id(0);
    int t = get_local_id(0);
    int b = row / s_count;
    __global ushort* xr = x + (long)row * dim;
    const __global ushort* br = branch + (long)row * dim;
    __global ushort* orow = mod_out + (long)row * dim;
    const __global ushort* gr = gate ? gate + b * gate_b_stride : 0;
    const __global ushort* scr = scale ? scale + b * scale_b_stride : 0;
    float sq_br = 0.0f;
    for (int d = t; d < dim; d += 256) {
        float v = bf16_to_f32(br[d]);
        sq_br += v * v;
    }
    float inv_rms_br = rsqrt(wg_sum(sq_br) / (float)dim + eps);
    float sq_x = 0.0f;
    for (int d = t; d < dim; d += 256) {
        float wv = res_w ? bf16_to_f32(res_w[d]) : 1.0f;
        float normed = bf16_to_f32(br[d]) * inv_rms_br * wv;
        float g = gr ? tanh(bf16_to_f32(gr[d])) : 1.0f;
        ushort xn = f32_to_bf16(bf16_to_f32(xr[d]) + g * normed);
        xr[d] = xn;
        float xf = bf16_to_f32(xn);
        sq_x += xf * xf;
    }
    float inv_rms_x = rsqrt(wg_sum(sq_x) / (float)dim + eps);
    // Each work-item reads back only the elements it wrote above.
    for (int d = t; d < dim; d += 256) {
        float wv = mod_w ? bf16_to_f32(mod_w[d]) : 1.0f;
        float normed = bf16_to_f32(xr[d]) * inv_rms_x * wv;
        float mod = scr ? 1.0f + bf16_to_f32(scr[d]) : 1.0f;
        orow[d] = f32_to_bf16(normed * mod);
    }
}

// F.normalize(x, dim=channels, eps=1e-12) * sqrt(C) * gamma, optional SiLU, per NTHWC row.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void wan_rms_norm_nthwc_bf16(const __global ushort* x, const __global float* gamma, __global ushort* out,
                                      int c, int apply_silu) {
    long row = get_group_id(0);
    int t = get_local_id(0);
    const __global ushort* xr = x + row * c;
    __global ushort* orow = out + row * c;
    float sq = 0.0f;
    for (int i = t; i < c; i += 256) {
        float v = bf16_to_f32(xr[i]);
        sq += v * v;
    }
    float l2 = fmax(sqrt(wg_sum(sq)), 1e-12f);
    float scale = sqrt((float)c) / l2;
    for (int i = t; i < c; i += 256) {
        float v = bf16_to_f32(xr[i]) * scale * gamma[i];
        if (apply_silu) v = v / (1.0f + exp(-v));
        orow[i] = f32_to_bf16(v);
    }
}
