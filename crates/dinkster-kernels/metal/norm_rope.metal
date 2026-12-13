// RMSNorm + RoPE: per-head split-half and interleaved RoPE, and RMSNorm fused with split-half or
// ComfyUI [rot_pairs, 2, 2] RoPE over strided rows, packed QKV rows and dual text/image streams.
// Uses `norm_group_sum` and `norm_rb` from `norm.metal`, which precedes this file in the MSL
// program. Per-head kernels run one simdgroup per head like the CUDA warp kernels.

// Rounds `v` through the storage type `dtype` (0 FP32, 1 FP16, 2 BF16).
inline float norm_round(float v, uint dtype) {
    if (dtype == 0u) {
        return v;
    }
    return dtype == 1u ? f16_to_f(f_to_f16(v)) : bf16_to_f(f_to_bf16(v));
}

struct NormRopeHeadParams {
    ulong total;
    int head_dim;
    int split_pe;
};

// In-place per-head RoPE: x [rows, heads, head_dim], cos/sin [rows, heads, head_dim / 2]; pairs
// are split halves (split_pe) or interleaved neighbours.
kernel void dk_rope_per_head_bf16(device ushort* x [[buffer(0)]],
                                  device const float* cos_table [[buffer(1)]],
                                  device const float* sin_table [[buffer(2)]],
                                  constant NormRopeHeadParams& p [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint gsz [[threads_per_grid]]) {
    const int pairs = p.head_dim / 2;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const int pi = int(idx % ulong(pairs));
        device ushort* head = x + long(idx / ulong(pairs)) * p.head_dim;
        const float c = cos_table[idx];
        const float s = sin_table[idx];
        const int i0 = p.split_pe != 0 ? pi : 2 * pi;
        const int i1 = p.split_pe != 0 ? pi + pairs : 2 * pi + 1;
        const float x0 = bf16_to_f(head[i0]);
        const float x1 = bf16_to_f(head[i1]);
        head[i0] = f_to_bf16(c * x0 - s * x1);
        head[i1] = f_to_bf16(s * x0 + c * x1);
    }
}

struct NormQkSplitParams {
    long q_stride_s;
    long k_stride_s;
    int h_q;
    int h_k;
    int head_dim;
    int rot_dim;
    float eps;
    int add_one;
    int has_qw;
    int has_kw;
    int has_rope;
};

// One simdgroup per (token, head) over Q heads then K heads: RMSNorm (skipped when the head has
// no weight and eps <= 0), rounding to the storage type, then split-half RoPE on the first
// rot_dim channels, in place. The normalized head is staged in `sh` (head_dim floats).
inline void norm_qk_split_half(device uchar* q, device uchar* k, device const uchar* qw, device const uchar* kw,
                               device const float* cos_table, device const float* sin_table,
                               constant NormQkSplitParams& p, uint dtype, uint2 tg, uint lane,
                               threadgroup float* sh) {
    const long s = long(tg.x);
    const int head = int(tg.y);
    const bool is_q = head < p.h_q;
    const int local_h = is_q ? head : head - p.h_q;
    device uchar* base = is_q ? q : k;
    const ulong row = ulong((is_q ? s * p.q_stride_s : s * p.k_stride_s) + long(local_h) * p.head_dim);
    device const uchar* nw = is_q ? qw : kw;
    const bool has_nw = (is_q ? p.has_qw : p.has_kw) != 0;
    const bool do_norm = has_nw || p.eps > 0.0f;

    float inv_rms = 1.0f;
    if (do_norm) {
        float sq = 0.0f;
        for (int d = int(lane); d < p.head_dim; d += 32) {
            const float v = load_any(base, row + ulong(d), dtype);
            sq = fma(v, v, sq);
        }
        inv_rms = precise::rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);
    }
    for (int d = int(lane); d < p.head_dim; d += 32) {
        float wv = has_nw ? load_any(nw, ulong(d), dtype) : 1.0f;
        if (p.add_one != 0) {
            wv += 1.0f;
        }
        const float v = load_any(base, row + ulong(d), dtype);
        sh[d] = norm_round(do_norm ? v * inv_rms * wv : v, dtype);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int pairs = p.rot_dim / 2;
    if (p.has_rope != 0 && pairs > 0) {
        device const float* c_ptr = cos_table + s * pairs;
        device const float* s_ptr = sin_table + s * pairs;
        for (int i = int(lane); i < pairs; i += 32) {
            const float x0 = sh[i];
            const float x1 = sh[i + pairs];
            const float c = c_ptr[i];
            const float sn = s_ptr[i];
            store_any(base, row + ulong(i), dtype, c * x0 - sn * x1);
            store_any(base, row + ulong(i + pairs), dtype, sn * x0 + c * x1);
        }
        for (int d = p.rot_dim + int(lane); d < p.head_dim; d += 32) {
            store_any(base, row + ulong(d), dtype, sh[d]);
        }
    } else {
        for (int d = int(lane); d < p.head_dim; d += 32) {
            store_any(base, row + ulong(d), dtype, sh[d]);
        }
    }
}

#define NORM_QK_SPLIT_KERNEL(NAME, DTYPE)                                                     \
    kernel void NAME(device uchar* q [[buffer(0)]],                                           \
                     device uchar* k [[buffer(1)]],                                           \
                     device const uchar* qw [[buffer(2)]],                                    \
                     device const uchar* kw [[buffer(3)]],                                    \
                     device const float* cos_table [[buffer(4)]],                             \
                     device const float* sin_table [[buffer(5)]],                             \
                     constant NormQkSplitParams& p [[buffer(6)]],                             \
                     threadgroup float* sh [[threadgroup(0)]],                                \
                     uint2 tg [[threadgroup_position_in_grid]],                               \
                     uint lane [[thread_index_in_threadgroup]]) {                             \
        norm_qk_split_half(q, k, qw, kw, cos_table, sin_table, p, DTYPE, tg, lane, sh);       \
    }

NORM_QK_SPLIT_KERNEL(dk_qk_rms_rope_split_half_bf16, 2u)
NORM_QK_SPLIT_KERNEL(dk_qk_rms_rope_split_half_f16, 1u)
NORM_QK_SPLIT_KERNEL(dk_qk_rms_rope_split_half_f32, 0u)

struct NormStridedRopeParams {
    long src_stride;
    long dim;
    int heads;
    int head_dim;
    float eps;
    int has_w;
    int has_rope;
};

// dst[row, :] = RMSNorm(src[row * src_stride, :dim]) * w, then split-half RoPE per head with
// cos/sin [rows, heads, head_dim / 2]; normalized values round to BF16 before the rotation.
kernel void dk_strided_rms_split_rope_bf16(device const ushort* src [[buffer(0)]],
                                           device const ushort* rms_w [[buffer(1)]],
                                           device const float* cos_tab [[buffer(2)]],
                                           device const float* sin_tab [[buffer(3)]],
                                           device ushort* dst [[buffer(4)]],
                                           constant NormStridedRopeParams& p [[buffer(5)]],
                                           uint row [[threadgroup_position_in_grid]],
                                           uint tid [[thread_index_in_threadgroup]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const ushort* s_row = src + long(row) * p.src_stride;
    device ushort* d_row = dst + long(row) * p.dim;
    float sq = 0.0f;
    for (long c = long(tid); c < p.dim; c += 256) {
        const float v = bf16_to_f(s_row[c]);
        sq = fma(v, v, sq);
    }
    const float inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(p.dim) + p.eps);

    if (p.has_rope != 0) {
        const int half_hd = p.head_dim >> 1;
        const long total_pairs = long(p.heads) * half_hd;
        device const float* c_row = cos_tab + long(row) * total_pairs;
        device const float* sn_row = sin_tab + long(row) * total_pairs;
        for (long pi = long(tid); pi < total_pairs; pi += 256) {
            const int h = int(pi / half_hd);
            const int pp = int(pi % half_hd);
            const int i0 = h * p.head_dim + pp;
            const int i1 = i0 + half_hd;
            const float w0 = p.has_w != 0 ? bf16_to_f(rms_w[i0]) : 1.0f;
            const float w1 = p.has_w != 0 ? bf16_to_f(rms_w[i1]) : 1.0f;
            const float x0 = norm_rb(bf16_to_f(s_row[i0]) * inv_rms * w0);
            const float x1 = norm_rb(bf16_to_f(s_row[i1]) * inv_rms * w1);
            const float cs = c_row[pi];
            const float sn = sn_row[pi];
            d_row[i0] = f_to_bf16(cs * x0 - sn * x1);
            d_row[i1] = f_to_bf16(cs * x1 + sn * x0);
        }
    } else {
        for (long c = long(tid); c < p.dim; c += 256) {
            const float wv = p.has_w != 0 ? bf16_to_f(rms_w[c]) : 1.0f;
            d_row[c] = f_to_bf16(bf16_to_f(s_row[c]) * inv_rms * wv);
        }
    }
}

// Applies the ComfyUI [rot_pairs, 2, 2] rotation of pair `pi` from a [freqs_b, S, rot_pairs, 2, 2]
// FP32 table row; pairs at or past rot_pairs pass through.
inline float2 norm_rope_2x2(device const float* f_row, bool has_freqs, int rot_pairs, int pi, float x0, float x1) {
    if (!has_freqs || pi >= rot_pairs) {
        return float2(x0, x1);
    }
    device const float* f = f_row + long(pi) * 4;
    return float2(f[0] * x0 + f[1] * x1, f[2] * x0 + f[3] * x1);
}

struct NormRope2x2Params {
    long src_b_stride;
    long src_s_stride;
    long dst_b_stride;
    long dst_s_stride;
    int freqs_b;
    int rot_pairs;
    int s_count;
    int heads;
    int head_dim;
    int do_full_rms;
    float eps;
    int has_w;
    int has_freqs;
};

// Per-head RMSNorm(head_dim) + 2x2 RoPE, one simdgroup per (row, head).
kernel void dk_rms_rope_2x2_strided_bf16_per_head(device const ushort* src [[buffer(0)]],
                                                  device const ushort* rms_w [[buffer(1)]],
                                                  device const float* freqs [[buffer(2)]],
                                                  device ushort* dst [[buffer(3)]],
                                                  constant NormRope2x2Params& p [[buffer(4)]],
                                                  uint2 tg [[threadgroup_position_in_grid]],
                                                  uint lane [[thread_index_in_threadgroup]]) {
    const int row = int(tg.x);
    const int h = int(tg.y);
    const int b = row / p.s_count;
    const int s = row - b * p.s_count;
    device const ushort* row_in = src + long(b) * p.src_b_stride + long(s) * p.src_s_stride + long(h) * p.head_dim;
    device ushort* row_out = dst + long(b) * p.dst_b_stride + long(s) * p.dst_s_stride + long(h) * p.head_dim;
    float sq = 0.0f;
    for (int d = int(lane); d < p.head_dim; d += 32) {
        const float v = bf16_to_f(row_in[d]);
        sq += v * v;
    }
    const float inv_rms = precise::rsqrt(simd_sum(sq) / float(p.head_dim) + p.eps);
    const int fb = p.freqs_b <= 1 ? 0 : b % p.freqs_b;
    device const float* f_row = freqs + (long(fb) * p.s_count + s) * p.rot_pairs * 4;
    const int pairs = p.head_dim >> 1;
    for (int pi = int(lane); pi < pairs; pi += 32) {
        const int d0 = pi << 1;
        float x0 = bf16_to_f(row_in[d0]) * inv_rms;
        float x1 = bf16_to_f(row_in[d0 + 1]) * inv_rms;
        if (p.has_w != 0) {
            x0 *= bf16_to_f(rms_w[d0]);
            x1 *= bf16_to_f(rms_w[d0 + 1]);
        }
        const float2 y = norm_rope_2x2(f_row, p.has_freqs != 0, p.rot_pairs, pi, x0, x1);
        row_out[d0] = f_to_bf16(y.x);
        row_out[d0 + 1] = f_to_bf16(y.y);
    }
}

// Full-row RMSNorm(heads * head_dim) or no norm + 2x2 RoPE, one 256-thread group per row.
kernel void dk_rms_rope_2x2_strided_bf16_full(device const ushort* src [[buffer(0)]],
                                              device const ushort* rms_w [[buffer(1)]],
                                              device const float* freqs [[buffer(2)]],
                                              device ushort* dst [[buffer(3)]],
                                              constant NormRope2x2Params& p [[buffer(4)]],
                                              uint row [[threadgroup_position_in_grid]],
                                              uint tid [[thread_index_in_threadgroup]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int b = int(row) / p.s_count;
    const int s = int(row) - b * p.s_count;
    const int dim = p.heads * p.head_dim;
    device const ushort* row_in = src + long(b) * p.src_b_stride + long(s) * p.src_s_stride;
    device ushort* row_out = dst + long(b) * p.dst_b_stride + long(s) * p.dst_s_stride;
    float inv_rms = 1.0f;
    if (p.do_full_rms != 0) {
        float sq = 0.0f;
        for (int d = int(tid); d < dim; d += 256) {
            const float v = bf16_to_f(row_in[d]);
            sq += v * v;
        }
        inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(dim) + p.eps);
    }
    const int pairs_per_head = p.head_dim >> 1;
    const int fb = p.freqs_b <= 1 ? 0 : b % p.freqs_b;
    device const float* f_row = freqs + (long(fb) * p.s_count + s) * p.rot_pairs * 4;
    for (int gp = int(tid); gp < (dim >> 1); gp += 256) {
        const int d0 = gp << 1;
        float x0 = bf16_to_f(row_in[d0]);
        float x1 = bf16_to_f(row_in[d0 + 1]);
        if (p.do_full_rms != 0) {
            x0 *= inv_rms;
            x1 *= inv_rms;
            if (p.has_w != 0) {
                x0 *= bf16_to_f(rms_w[d0]);
                x1 *= bf16_to_f(rms_w[d0 + 1]);
            }
        }
        const float2 y = norm_rope_2x2(f_row, p.has_freqs != 0, p.rot_pairs, gp % pairs_per_head, x0, x1);
        row_out[d0] = f_to_bf16(y.x);
        row_out[d0 + 1] = f_to_bf16(y.y);
    }
}

// Per-head RMSNorm over the head's interleaved pairs + 2x2 RoPE for one simdgroup. The sum of
// squares covers 2 * (head_dim / 2) channels and divides by head_dim, as the CUDA kernels do.
inline void norm_head_rms_rope_2x2(device const ushort* in, device ushort* out, device const ushort* w, bool has_w,
                                   device const float* f_row, bool has_freqs, int rot_pairs, int head_dim,
                                   float eps, uint lane) {
    const int pairs = head_dim >> 1;
    float sq = 0.0f;
    for (int pi = int(lane); pi < pairs; pi += 32) {
        const float x0 = bf16_to_f(in[2 * pi]);
        const float x1 = bf16_to_f(in[2 * pi + 1]);
        sq += x0 * x0 + x1 * x1;
    }
    const float inv_rms = precise::rsqrt(simd_sum(sq) / float(head_dim) + eps);
    for (int pi = int(lane); pi < pairs; pi += 32) {
        float x0 = bf16_to_f(in[2 * pi]) * inv_rms;
        float x1 = bf16_to_f(in[2 * pi + 1]) * inv_rms;
        if (has_w) {
            x0 *= bf16_to_f(w[2 * pi]);
            x1 *= bf16_to_f(w[2 * pi + 1]);
        }
        const float2 y = norm_rope_2x2(f_row, has_freqs, rot_pairs, pi, x0, x1);
        out[2 * pi] = f_to_bf16(y.x);
        out[2 * pi + 1] = f_to_bf16(y.y);
    }
}

struct NormQkInplaceParams {
    long qkv_b_stride;
    long qkv_s_stride;
    int k_elem_offset;
    int freqs_b;
    int rot_pairs;
    int s_count;
    int n_q_heads;
    int n_kv_heads;
    int head_dim;
    float eps;
    int has_k_compact;
    int has_qw;
    int has_kw;
    int has_freqs;
};

// Q heads then K heads of a packed QKV row, four heads per 128-thread group: per-head RMSNorm +
// 2x2 RoPE in place, or for K heads into k_compact [rows, n_kv_heads, head_dim] when given.
kernel void dk_fused_qk_rms_rope_2x2_inplace_bf16(device ushort* qkv [[buffer(0)]],
                                                  device ushort* k_compact [[buffer(1)]],
                                                  device const ushort* q_w [[buffer(2)]],
                                                  device const ushort* k_w [[buffer(3)]],
                                                  device const float* freqs [[buffer(4)]],
                                                  constant NormQkInplaceParams& p [[buffer(5)]],
                                                  uint2 tg [[threadgroup_position_in_grid]],
                                                  uint sg [[simdgroup_index_in_threadgroup]],
                                                  uint lane [[thread_index_in_simdgroup]]) {
    const int row = int(tg.x);
    const int h_idx = int(tg.y) * 4 + int(sg);
    if (h_idx >= p.n_q_heads + p.n_kv_heads) {
        return;
    }
    const int b = row / p.s_count;
    const int s = row - b * p.s_count;
    const bool is_k = h_idx >= p.n_q_heads;
    const int local_h = is_k ? h_idx - p.n_q_heads : h_idx;
    const long elem_off = long(is_k ? p.k_elem_offset : 0) + long(local_h) * p.head_dim;
    device ushort* head = qkv + long(b) * p.qkv_b_stride + long(s) * p.qkv_s_stride + elem_off;
    device ushort* out = (is_k && p.has_k_compact != 0)
                             ? k_compact + (long(row) * p.n_kv_heads + local_h) * p.head_dim
                             : head;
    const int fb = p.freqs_b <= 1 ? 0 : b % p.freqs_b;
    device const float* f_row = freqs + (long(fb) * p.s_count + s) * p.rot_pairs * 4;
    norm_head_rms_rope_2x2(head, out, is_k ? k_w : q_w, (is_k ? p.has_kw : p.has_qw) != 0, f_row, p.has_freqs != 0,
                           p.rot_pairs, p.head_dim, p.eps, lane);
}

struct NormJointPackParams {
    long txt_b_stride;
    long txt_s_stride;
    long img_b_stride;
    long img_s_stride;
    long joint_b_stride;
    int freqs_b;
    int rot_pairs;
    int s_txt;
    int s_img;
    int num_heads;
    int head_dim;
    float eps;
    int has_txt_q_w;
    int has_txt_k_w;
    int has_pe_txt;
    int has_img_q_w;
    int has_img_k_w;
    int has_pe_img;
};

// Packs text then image tokens of two [B, S, 3 * D] QKV streams into joint Q/K/V [B, S_txt + S_img, D]:
// per-head RMSNorm + 2x2 RoPE (each stream's own weights and PE table) for Q and K, a copy for V.
// Four (component, head) slots per 128-thread group.
kernel void dk_fused_dual_qkv_qk_rms_rope_joint_pack_bf16(device const ushort* txt_qkv [[buffer(0)]],
                                                          device const ushort* txt_q_w [[buffer(1)]],
                                                          device const ushort* txt_k_w [[buffer(2)]],
                                                          device const float* pe_txt [[buffer(3)]],
                                                          device const ushort* img_qkv [[buffer(4)]],
                                                          device const ushort* img_q_w [[buffer(5)]],
                                                          device const ushort* img_k_w [[buffer(6)]],
                                                          device const float* pe_img [[buffer(7)]],
                                                          device ushort* joint_q [[buffer(8)]],
                                                          device ushort* joint_k [[buffer(9)]],
                                                          device ushort* joint_v [[buffer(10)]],
                                                          constant NormJointPackParams& p [[buffer(11)]],
                                                          uint2 tg [[threadgroup_position_in_grid]],
                                                          uint sg [[simdgroup_index_in_threadgroup]],
                                                          uint lane [[thread_index_in_simdgroup]]) {
    const int s_tot = p.s_txt + p.s_img;
    const int row = int(tg.x);
    const int comp_h = int(tg.y) * 4 + int(sg);
    if (comp_h >= 3 * p.num_heads) {
        return;
    }
    const int b = row / s_tot;
    const int s_joint = row - b * s_tot;
    const bool is_img = s_joint >= p.s_txt;
    const int s_local = is_img ? s_joint - p.s_txt : s_joint;
    const int s_len = is_img ? p.s_img : p.s_txt;
    const int d = p.num_heads * p.head_dim;
    device const ushort* src_row = is_img ? img_qkv + long(b) * p.img_b_stride + long(s_local) * p.img_s_stride
                                          : txt_qkv + long(b) * p.txt_b_stride + long(s_local) * p.txt_s_stride;
    const int comp = comp_h / p.num_heads;
    const int h = comp_h - comp * p.num_heads;
    const long dst_off = long(b) * p.joint_b_stride + long(s_joint) * d + long(h) * p.head_dim;
    const int pairs = p.head_dim >> 1;

    if (comp == 2) {
        device const ushort* v_in = src_row + 2 * d + h * p.head_dim;
        device ushort* v_out = joint_v + dst_off;
        for (int i = int(lane); i < pairs; i += 32) {
            v_out[2 * i] = v_in[2 * i];
            v_out[2 * i + 1] = v_in[2 * i + 1];
        }
        return;
    }

    device const ushort* w;
    bool has_w;
    if (comp == 0) {
        w = is_img ? img_q_w : txt_q_w;
        has_w = (is_img ? p.has_img_q_w : p.has_txt_q_w) != 0;
    } else {
        w = is_img ? img_k_w : txt_k_w;
        has_w = (is_img ? p.has_img_k_w : p.has_txt_k_w) != 0;
    }
    const int fb = p.freqs_b <= 1 ? 0 : b % p.freqs_b;
    device const float* f_row = (is_img ? pe_img : pe_txt) + (long(fb) * s_len + s_local) * p.rot_pairs * 4;
    norm_head_rms_rope_2x2(src_row + comp * d + h * p.head_dim, (comp == 0 ? joint_q : joint_k) + dst_off, w, has_w,
                           f_row, (is_img ? p.has_pe_img : p.has_pe_txt) != 0, p.rot_pairs, p.head_dim, p.eps,
                           lane);
}
