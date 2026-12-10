// Row normalizations (RMSNorm, LayerNorm, GroupNorm) and their fused AdaLN modulation and
// gated-residual epilogues; the fused RMSNorm + RoPE kernels are in `norm_rope.metal`.
//
// Row kernels run one 256-thread group (8 simdgroups) per row and reduce in FP32 like the CUDA
// block reductions. Every point where the CUDA kernels round an intermediate to the storage type
// rounds here too, and every `fmaf` (explicit or a contracted `a * b + c` whose result is not
// rounded to BF16) is an `fma` here.

// Sum of `v` over a 256-thread group, returned to every thread.
inline float norm_group_sum(float v, threadgroup float* red, uint sg, uint sl) {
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

inline float norm_rb(float v) { return bf16_to_f(f_to_bf16(v)); }

// ---------------------------------------------------------------------------------------------
// RMSNorm and LayerNorm over contiguous rows
// ---------------------------------------------------------------------------------------------

struct NormRmsParams {
    long dim;
    float eps;
    int add_one;
    int has_w;
};

inline void norm_rms_row(device const uchar* x, device const uchar* w, device uchar* out,
                         constant NormRmsParams& p, uint dtype, uint row, uint tid, uint sg, uint sl,
                         threadgroup float* red) {
    const ulong base = ulong(row) * ulong(p.dim);
    float sq = 0.0f;
    for (long d = long(tid); d < p.dim; d += 256) {
        const float v = load_any(x, base + ulong(d), dtype);
        sq = fma(v, v, sq);
    }
    const float inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(p.dim) + p.eps);
    for (long d = long(tid); d < p.dim; d += 256) {
        float wv = p.has_w != 0 ? load_any(w, ulong(d), dtype) : 1.0f;
        if (p.add_one != 0) {
            wv += 1.0f;
        }
        const float normed = load_any(x, base + ulong(d), dtype) * inv_rms;
        store_any(out, base + ulong(d), dtype, normed * wv);
    }
}

#define NORM_RMS_KERNEL(NAME, DTYPE)                                                          \
    kernel void NAME(device const uchar* x [[buffer(0)]],                                     \
                     device const uchar* w [[buffer(1)]],                                     \
                     device uchar* out [[buffer(2)]],                                         \
                     constant NormRmsParams& p [[buffer(3)]],                                 \
                     uint row [[threadgroup_position_in_grid]],                               \
                     uint tid [[thread_index_in_threadgroup]],                                \
                     uint sg [[simdgroup_index_in_threadgroup]],                              \
                     uint sl [[thread_index_in_simdgroup]]) {                                 \
        threadgroup float red[8];                                                             \
        norm_rms_row(x, w, out, p, DTYPE, row, tid, sg, sl, red);                             \
    }

NORM_RMS_KERNEL(dk_rms_norm_bf16, 2u)
NORM_RMS_KERNEL(dk_rms_norm_f16, 1u)

struct NormLayerParams {
    long dim;
    float eps;
    int has_w;
    int has_b;
};

inline void norm_layer_row(device const uchar* x, device const uchar* w, device const uchar* b,
                           device uchar* out, constant NormLayerParams& p, uint dtype, uint row, uint tid,
                           uint sg, uint sl, threadgroup float* red) {
    const ulong base = ulong(row) * ulong(p.dim);
    float sum = 0.0f;
    for (long d = long(tid); d < p.dim; d += 256) {
        sum += load_any(x, base + ulong(d), dtype);
    }
    const float mean = norm_group_sum(sum, red, sg, sl) / float(p.dim);
    float var_sum = 0.0f;
    for (long d = long(tid); d < p.dim; d += 256) {
        const float diff = load_any(x, base + ulong(d), dtype) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    const float inv_std = precise::rsqrt(norm_group_sum(var_sum, red, sg, sl) / float(p.dim) + p.eps);
    for (long d = long(tid); d < p.dim; d += 256) {
        const float n = (load_any(x, base + ulong(d), dtype) - mean) * inv_std;
        const float wv = p.has_w != 0 ? load_any(w, ulong(d), dtype) : 1.0f;
        const float bv = p.has_b != 0 ? load_any(b, ulong(d), dtype) : 0.0f;
        store_any(out, base + ulong(d), dtype, fma(n, wv, bv));
    }
}

#define NORM_LAYER_KERNEL(NAME, DTYPE)                                                        \
    kernel void NAME(device const uchar* x [[buffer(0)]],                                     \
                     device const uchar* w [[buffer(1)]],                                     \
                     device const uchar* b [[buffer(2)]],                                     \
                     device uchar* out [[buffer(3)]],                                         \
                     constant NormLayerParams& p [[buffer(4)]],                               \
                     uint row [[threadgroup_position_in_grid]],                               \
                     uint tid [[thread_index_in_threadgroup]],                                \
                     uint sg [[simdgroup_index_in_threadgroup]],                              \
                     uint sl [[thread_index_in_simdgroup]]) {                                 \
        threadgroup float red[8];                                                             \
        norm_layer_row(x, w, b, out, p, DTYPE, row, tid, sg, sl, red);                        \
    }

NORM_LAYER_KERNEL(dk_layer_norm_bf16, 2u)
NORM_LAYER_KERNEL(dk_layer_norm_f16, 1u)
NORM_LAYER_KERNEL(dk_layer_norm_f32, 0u)

// ---------------------------------------------------------------------------------------------
// RMSNorm + AdaLN modulation
// ---------------------------------------------------------------------------------------------

struct NormRmsAdalnSegParams {
    long dim;
    float eps;
    int has_w;
    int out_is_f32;
};

// out[m] = RMSNorm(x[m]) * (1 + scale[seg[m]]) + shift[seg[m]], FP32 tables indexed by segment.
kernel void dk_rms_adaln_segmented_bf16(device const ushort* x [[buffer(0)]],
                                        device const ushort* w [[buffer(1)]],
                                        device const float* shift_table [[buffer(2)]],
                                        device const float* scale_table [[buffer(3)]],
                                        device const int* seg_ids [[buffer(4)]],
                                        device uchar* out [[buffer(5)]],
                                        constant NormRmsAdalnSegParams& p [[buffer(6)]],
                                        uint m [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const ushort* x_row = x + long(m) * p.dim;
    const long seg = long(seg_ids[m]);
    device const float* sh_row = shift_table + seg * p.dim;
    device const float* sc_row = scale_table + seg * p.dim;
    float sq = 0.0f;
    for (long d = long(tid); d < p.dim; d += 256) {
        const float v = bf16_to_f(x_row[d]);
        sq = fma(v, v, sq);
    }
    const float inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(p.dim) + p.eps);
    for (long d = long(tid); d < p.dim; d += 256) {
        const float wv = p.has_w != 0 ? bf16_to_f(w[d]) : 1.0f;
        const float h = norm_rb(bf16_to_f(x_row[d]) * inv_rms * wv);
        const ulong o = ulong(m) * ulong(p.dim) + ulong(d);
        if (p.out_is_f32 != 0) {
            ((device float*)out)[o] = fma(h, 1.0f + sc_row[d], sh_row[d]);
        } else {
            const float sc_t = norm_rb(sc_row[d]);
            const float sh_t = norm_rb(sh_row[d]);
            const float m1 = norm_rb(h * (1.0f + sc_t));
            ((device ushort*)out)[o] = f_to_bf16(m1 + sh_t);
        }
    }
}

struct NormLnAdalnParams {
    long shift_b_stride;
    long shift_s_stride;
    long scale_b_stride;
    long scale_s_stride;
    int mod_s;
    int s_count;
    int dim;
    float eps;
    int has_w;
    int has_b;
    int has_shift;
    int has_scale;
    int has_base_shift;
    int has_base_scale;
};

// y = LayerNorm(x) * (1 + scale[b, s % mod_s] + base_scale) + (shift[b, s % mod_s] + base_shift),
// with the modulation skipped when no modulation input is given.
kernel void dk_layernorm_adaln_bf16(device const ushort* x [[buffer(0)]],
                                    device const ushort* norm_w [[buffer(1)]],
                                    device const ushort* norm_b [[buffer(2)]],
                                    device const ushort* shift [[buffer(3)]],
                                    device const ushort* scale [[buffer(4)]],
                                    device const ushort* base_shift [[buffer(5)]],
                                    device const ushort* base_scale [[buffer(6)]],
                                    device ushort* out [[buffer(7)]],
                                    constant NormLnAdalnParams& p [[buffer(8)]],
                                    uint row [[threadgroup_position_in_grid]],
                                    uint tid [[thread_index_in_threadgroup]],
                                    uint sg [[simdgroup_index_in_threadgroup]],
                                    uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int b = int(row) / p.s_count;
    const int s = int(row) - b * p.s_count;
    const int ms = p.mod_s <= 1 ? 0 : s % p.mod_s;
    device const ushort* x_row = x + long(row) * p.dim;
    device ushort* out_row = out + long(row) * p.dim;
    device const ushort* sh_row = shift + long(b) * p.shift_b_stride + long(ms) * p.shift_s_stride;
    device const ushort* sc_row = scale + long(b) * p.scale_b_stride + long(ms) * p.scale_s_stride;
    const bool has_mod = p.has_shift != 0 || p.has_scale != 0 || p.has_base_shift != 0 || p.has_base_scale != 0;

    float sum = 0.0f;
    for (int c = int(tid); c < p.dim; c += 256) {
        sum += bf16_to_f(x_row[c]);
    }
    const float mean = norm_group_sum(sum, red, sg, sl) / float(p.dim);
    float var_sum = 0.0f;
    for (int c = int(tid); c < p.dim; c += 256) {
        const float diff = bf16_to_f(x_row[c]) - mean;
        var_sum += diff * diff;
    }
    const float inv_std = precise::rsqrt(norm_group_sum(var_sum, red, sg, sl) / float(p.dim) + p.eps);

    for (int c = int(tid); c < p.dim; c += 256) {
        float y = (bf16_to_f(x_row[c]) - mean) * inv_std;
        if (p.has_w != 0) {
            y *= bf16_to_f(norm_w[c]);
        }
        if (p.has_b != 0) {
            y += bf16_to_f(norm_b[c]);
        }
        if (has_mod) {
            const float sc = (p.has_scale != 0 ? bf16_to_f(sc_row[c]) : 0.0f) +
                             (p.has_base_scale != 0 ? bf16_to_f(base_scale[c]) : 0.0f);
            const float sh = (p.has_shift != 0 ? bf16_to_f(sh_row[c]) : 0.0f) +
                             (p.has_base_shift != 0 ? bf16_to_f(base_shift[c]) : 0.0f);
            y = fma(y, 1.0f + sc, sh);
        }
        out_row[c] = f_to_bf16(y);
    }
}

struct NormGatedAdalnParams {
    long branch_b_stride;
    long branch_s_stride;
    long gate_b_stride;
    long gate_s_stride;
    ulong total;
    int mod_s;
    int s_count;
    int dim;
    int has_gate;
    int has_base_gate;
};

// x[b, s, c] += branch[b, s, c] * (gate[b, s % mod_s, c] + base_gate[c]); the gate is 1 when
// neither gate input is given.
kernel void dk_gated_residual_adaln_bf16(device ushort* x [[buffer(0)]],
                                         device const ushort* branch [[buffer(1)]],
                                         device const ushort* gate [[buffer(2)]],
                                         device const ushort* base_gate [[buffer(3)]],
                                         constant NormGatedAdalnParams& p [[buffer(4)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const int c = int(idx % ulong(p.dim));
        const long row = long(idx / ulong(p.dim));
        const int b = int(row / p.s_count);
        const int s = int(row - long(b) * p.s_count);
        const int ms = p.mod_s <= 1 ? 0 : s % p.mod_s;
        const float br = bf16_to_f(branch[long(b) * p.branch_b_stride + long(s) * p.branch_s_stride + c]);
        float g = 1.0f;
        if (p.has_gate != 0 || p.has_base_gate != 0) {
            g = (p.has_gate != 0 ? bf16_to_f(gate[long(b) * p.gate_b_stride + long(ms) * p.gate_s_stride + c])
                                 : 0.0f) +
                (p.has_base_gate != 0 ? bf16_to_f(base_gate[c]) : 0.0f);
        }
        x[idx] = f_to_bf16(fma(br, g, bf16_to_f(x[idx])));
    }
}

// The same update 8 channels at a time when dim, every stride and every pointer are multiples
// of 8 elements; the host keeps total / 8 below 2^32 so rows split in 32 bits.
kernel void dk_gated_residual_adaln_bf16_v8(device ushort* x [[buffer(0)]],
                                            device const ushort* branch [[buffer(1)]],
                                            device const ushort* gate [[buffer(2)]],
                                            device const ushort* base_gate [[buffer(3)]],
                                            constant NormGatedAdalnParams& p [[buffer(4)]],
                                            uint gid [[thread_position_in_grid]],
                                            uint gsz [[threads_per_grid]]) {
    const uint dv = uint(p.dim) >> 3;
    const uint nv = uint(p.total >> 3);
    for (uint i = gid; i < nv; i += gsz) {
        const uint row = i / dv;
        const uint c = (i - row * dv) * 8u;
        const uint b = row / uint(p.s_count);
        const uint s = row - b * uint(p.s_count);
        const uint ms = p.mod_s <= 1 ? 0u : s % uint(p.mod_s);
        const uint4 br = *(device const uint4*)(branch + long(b) * p.branch_b_stride + long(s) * p.branch_s_stride + c);
        const uint4 gt = p.has_gate != 0
                             ? *(device const uint4*)(gate + long(b) * p.gate_b_stride + long(ms) * p.gate_s_stride + c)
                             : uint4(0);
        const uint4 bg = p.has_base_gate != 0 ? *(device const uint4*)(base_gate + c) : uint4(0);
        device uint4* xp = (device uint4*)(x + ulong(i) * 8u);
        const uint4 xv = *xp;
        uint4 o;
        for (int j = 0; j < 4; ++j) {
            uint packed = 0;
            for (int h = 0; h < 2; ++h) {
                const int sh = 16 * h;
                float g = 1.0f;
                if (p.has_gate != 0 || p.has_base_gate != 0) {
                    g = (p.has_gate != 0 ? bf16_to_f(ushort(gt[j] >> sh)) : 0.0f) +
                        (p.has_base_gate != 0 ? bf16_to_f(ushort(bg[j] >> sh)) : 0.0f);
                }
                const float v = fma(bf16_to_f(ushort(br[j] >> sh)), g, bf16_to_f(ushort(xv[j] >> sh)));
                packed |= uint(f_to_bf16(v)) << sh;
            }
            o[j] = packed;
        }
        *xp = o;
    }
}

struct NormRmsModParams {
    long scale_b_stride;
    int s_count;
    int dim;
    float eps;
    int has_w;
    int has_scale;
};

// out = RMSNorm(x) * w * (1 + scale[b]).
kernel void dk_rms_modulate_bf16(device const ushort* x [[buffer(0)]],
                                 device const ushort* rms_w [[buffer(1)]],
                                 device const ushort* scale [[buffer(2)]],
                                 device ushort* out [[buffer(3)]],
                                 constant NormRmsModParams& p [[buffer(4)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int b = int(row) / p.s_count;
    device const ushort* x_row = x + long(row) * p.dim;
    device ushort* o_row = out + long(row) * p.dim;
    device const ushort* sc_row = scale + long(b) * p.scale_b_stride;
    float sq = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
        const float v = bf16_to_f(x_row[d]);
        sq += v * v;
    }
    const float inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(p.dim) + p.eps);
    for (int d = int(tid); d < p.dim; d += 256) {
        const float wv = p.has_w != 0 ? bf16_to_f(rms_w[d]) : 1.0f;
        const float normed = bf16_to_f(x_row[d]) * inv_rms * wv;
        const float mod = p.has_scale != 0 ? 1.0f + bf16_to_f(sc_row[d]) : 1.0f;
        o_row[d] = f_to_bf16(normed * mod);
    }
}

struct NormRmsTanhParams {
    long gate_b_stride;
    int s_count;
    int dim;
    float eps;
    int has_w;
    int has_gate;
};

// x += tanh(gate[b]) * RMSNorm(branch) * w.
kernel void dk_rms_tanh_gated_residual_bf16(device ushort* x [[buffer(0)]],
                                            device const ushort* branch [[buffer(1)]],
                                            device const ushort* rms_w [[buffer(2)]],
                                            device const ushort* gate [[buffer(3)]],
                                            constant NormRmsTanhParams& p [[buffer(4)]],
                                            uint row [[threadgroup_position_in_grid]],
                                            uint tid [[thread_index_in_threadgroup]],
                                            uint sg [[simdgroup_index_in_threadgroup]],
                                            uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int b = int(row) / p.s_count;
    device ushort* x_row = x + long(row) * p.dim;
    device const ushort* br_row = branch + long(row) * p.dim;
    device const ushort* g_row = gate + long(b) * p.gate_b_stride;
    float sq = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
        const float v = bf16_to_f(br_row[d]);
        sq += v * v;
    }
    const float inv_rms = precise::rsqrt(norm_group_sum(sq, red, sg, sl) / float(p.dim) + p.eps);
    for (int d = int(tid); d < p.dim; d += 256) {
        const float wv = p.has_w != 0 ? bf16_to_f(rms_w[d]) : 1.0f;
        const float normed = bf16_to_f(br_row[d]) * inv_rms * wv;
        const float g = p.has_gate != 0 ? precise::tanh(bf16_to_f(g_row[d])) : 1.0f;
        x_row[d] = f_to_bf16(fma(g, normed, bf16_to_f(x_row[d])));
    }
}

struct NormTanhResidModParams {
    long gate_b_stride;
    long scale_b_stride;
    int s_count;
    int dim;
    float eps;
    int has_res_w;
    int has_gate;
    int has_mod_w;
    int has_scale;
};

// x += tanh(gate[b]) * RMSNorm(branch) * res_w (rounded to BF16), then
// mod_out = RMSNorm(x) * mod_w * (1 + scale[b]) from the updated row. Each thread re-reads only
// the elements it wrote, so the in-place update needs no barrier.
kernel void dk_rms_tanh_resid_rms_modulate_bf16(device ushort* x [[buffer(0)]],
                                                device const ushort* branch [[buffer(1)]],
                                                device const ushort* res_w [[buffer(2)]],
                                                device const ushort* gate [[buffer(3)]],
                                                device const ushort* mod_w [[buffer(4)]],
                                                device const ushort* scale [[buffer(5)]],
                                                device ushort* mod_out [[buffer(6)]],
                                                constant NormTanhResidModParams& p [[buffer(7)]],
                                                uint row [[threadgroup_position_in_grid]],
                                                uint tid [[thread_index_in_threadgroup]],
                                                uint sg [[simdgroup_index_in_threadgroup]],
                                                uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    const int b = int(row) / p.s_count;
    device ushort* x_row = x + long(row) * p.dim;
    device const ushort* br_row = branch + long(row) * p.dim;
    device ushort* o_row = mod_out + long(row) * p.dim;
    device const ushort* g_row = gate + long(b) * p.gate_b_stride;
    device const ushort* sc_row = scale + long(b) * p.scale_b_stride;

    float sq_br = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
        const float v = bf16_to_f(br_row[d]);
        sq_br += v * v;
    }
    const float inv_rms_br = precise::rsqrt(norm_group_sum(sq_br, red, sg, sl) / float(p.dim) + p.eps);

    float sq_x = 0.0f;
    for (int d = int(tid); d < p.dim; d += 256) {
        const float wv = p.has_res_w != 0 ? bf16_to_f(res_w[d]) : 1.0f;
        const float normed = bf16_to_f(br_row[d]) * inv_rms_br * wv;
        const float g = p.has_gate != 0 ? precise::tanh(bf16_to_f(g_row[d])) : 1.0f;
        const ushort xn = f_to_bf16(fma(g, normed, bf16_to_f(x_row[d])));
        x_row[d] = xn;
        const float xf = bf16_to_f(xn);
        sq_x += xf * xf;
    }
    const float inv_rms_x = precise::rsqrt(norm_group_sum(sq_x, red, sg, sl) / float(p.dim) + p.eps);

    for (int d = int(tid); d < p.dim; d += 256) {
        const float wv = p.has_mod_w != 0 ? bf16_to_f(mod_w[d]) : 1.0f;
        const float normed = bf16_to_f(x_row[d]) * inv_rms_x * wv;
        const float mod = p.has_scale != 0 ? 1.0f + bf16_to_f(sc_row[d]) : 1.0f;
        o_row[d] = f_to_bf16(normed * mod);
    }
}

struct NormWanRmsParams {
    int c;
    int apply_silu;
};

// F.normalize(x, dim = channels, eps = 1e-12) * sqrt(C) * gamma, optionally followed by SiLU.
kernel void dk_wan_rms_norm_nthwc_bf16(device const ushort* x [[buffer(0)]],
                                       device const float* gamma [[buffer(1)]],
                                       device ushort* out [[buffer(2)]],
                                       constant NormWanRmsParams& p [[buffer(3)]],
                                       uint row [[threadgroup_position_in_grid]],
                                       uint tid [[thread_index_in_threadgroup]],
                                       uint sg [[simdgroup_index_in_threadgroup]],
                                       uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float red[8];
    device const ushort* x_row = x + long(row) * p.c;
    device ushort* o_row = out + long(row) * p.c;
    float sq = 0.0f;
    for (int i = int(tid); i < p.c; i += 256) {
        const float v = bf16_to_f(x_row[i]);
        sq += v * v;
    }
    const float l2 = max(precise::sqrt(norm_group_sum(sq, red, sg, sl)), 1e-12f);
    const float scale = precise::sqrt(float(p.c)) / l2;
    for (int i = int(tid); i < p.c; i += 256) {
        float v = bf16_to_f(x_row[i]) * scale * gamma[i];
        if (p.apply_silu != 0) {
            v = silu_f(v);
        }
        o_row[i] = f_to_bf16(v);
    }
}

// ---------------------------------------------------------------------------------------------
// GroupNorm + SiLU with double-float statistics
// ---------------------------------------------------------------------------------------------

// The CUDA kernel accumulates the group sum and sum of squares in FP64 so the variance
// E[x^2] - E[x]^2 does not cancel. Apple GPUs have no FP64, so the statistics use double-float
// pairs (hi, lo) with error-free transformations, which carry about 48 significant bits.
inline float2 norm_quick_two_sum(float a, float b) {
    const float s = a + b;
    return float2(s, b - (s - a));
}

inline float2 norm_two_sum(float a, float b) {
    const float s = a + b;
    const float bb = s - a;
    return float2(s, (a - (s - bb)) + (b - bb));
}

inline float2 norm_df_add(float2 a, float2 b) {
    float2 s = norm_two_sum(a.x, b.x);
    const float2 t = norm_two_sum(a.y, b.y);
    s.y += t.x;
    s = norm_quick_two_sum(s.x, s.y);
    s.y += t.y;
    return norm_quick_two_sum(s.x, s.y);
}

inline float2 norm_df_mul(float2 a, float2 b) {
    const float pr = a.x * b.x;
    float e = fma(a.x, b.x, -pr);
    e = fma(a.x, b.y, e);
    e = fma(a.y, b.x, e);
    return norm_quick_two_sum(pr, e);
}

inline float2 norm_df_div(float2 a, float2 b) {
    const float q1 = a.x / b.x;
    float2 r = norm_df_add(a, -norm_df_mul(b, float2(q1, 0.0f)));
    const float q2 = r.x / b.x;
    r = norm_df_add(r, -norm_df_mul(b, float2(q2, 0.0f)));
    const float q3 = r.x / b.x;
    return norm_df_add(norm_quick_two_sum(q1, q2), float2(q3, 0.0f));
}

constant uint kGroupNormThreads = 1024;

// Double-float sum over a kGroupNormThreads-thread group, returned to every thread.
inline float2 norm_df_group_sum(float2 v, threadgroup float2* red, uint sg, uint sl) {
    for (ushort off = 16; off > 0; off >>= 1) {
        v = norm_df_add(v, simd_shuffle_xor(v, off));
    }
    if (sl == 0) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 t = sl < kGroupNormThreads / 32 ? red[sl] : float2(0.0f);
    for (ushort off = 16; off > 0; off >>= 1) {
        t = norm_df_add(t, simd_shuffle_xor(t, off));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

struct NormGroupParams {
    int hw;
    int c;
    int num_groups;
    float eps;
    int apply_silu;
    int has_w;
    int has_b;
    int pair_terms;
};

// Walks flat item indices tid, tid + kGroupNormThreads, ... over `rows` rows of `cols` items as (row, col)
// pairs, so the loops below need no division per item.
struct NormGroupWalk {
    uint r;
    uint j;
    uint dr;
    uint dj;
    uint cols;
    NormGroupWalk(uint tid, uint cols_) : r(tid / cols_), j(tid % cols_), dr(kGroupNormThreads / cols_),
                                          dj(kGroupNormThreads % cols_), cols(cols_) {}
    void next() {
        j += dj;
        r += dr;
        if (j >= cols) {
            j -= cols;
            r += 1;
        }
    }
};

inline float norm_group_affine(float v, int ch, device const float* w, device const float* bias,
                               constant NormGroupParams& p) {
    if (p.has_w != 0) {
        v *= w[ch];
    }
    if (p.has_b != 0) {
        v += bias[ch];
    }
    return p.apply_silu != 0 ? silu_f(v) : v;
}

// One kGroupNormThreads-thread group per (image, group) of an NHWC tensor. `pair_terms` mirrors the CUDA
// `__nv_bfloat162` path, which adds each channel pair in FP32 before the FP64 accumulation; it
// also moves both channels of a pair in one 32-bit access.
kernel void dk_groupnorm_silu_nhwc_bf16(device const ushort* x [[buffer(0)]],
                                        device const float* w [[buffer(1)]],
                                        device const float* bias [[buffer(2)]],
                                        device ushort* out [[buffer(3)]],
                                        constant NormGroupParams& p [[buffer(4)]],
                                        uint ng [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float2 red[32];
    const int b = int(ng) / p.num_groups;
    const int g = int(ng) - b * p.num_groups;
    const int c_per_g = p.c / p.num_groups;
    if (c_per_g == 0) {
        return;  // Empty groups: nothing to write, as on CUDA.
    }
    const int c_start = g * c_per_g;
    const uint rows = uint(p.hw);
    const long group_elems = long(p.hw) * c_per_g;
    device const ushort* x_b = x + long(b) * p.hw * p.c + c_start;
    device ushort* out_b = out + long(b) * p.hw * p.c + c_start;
    // Pair-path views; the launcher only takes that path for even `c`, `c_per_g` and 4-byte alignment.
    device const uint* x2 = (device const uint*)x_b;
    device uint* out2 = (device uint*)out_b;
    const ulong c2 = ulong(p.c >> 1);

    float2 sum = float2(0.0f);
    float2 sq = float2(0.0f);
    if (p.pair_terms != 0) {
        for (NormGroupWalk it(tid, uint(c_per_g >> 1)); it.r < rows; it.next()) {
            const uint v = x2[it.r * c2 + it.j];
            const float v0 = bf16_to_f(ushort(v));
            const float v1 = bf16_to_f(ushort(v >> 16));
            sum = norm_df_add(sum, float2(v0 + v1, 0.0f));
            sq = norm_df_add(sq, float2(v0 * v0 + v1 * v1, 0.0f));
        }
    } else {
        for (NormGroupWalk it(tid, uint(c_per_g)); it.r < rows; it.next()) {
            const float v = bf16_to_f(x_b[ulong(it.r) * ulong(p.c) + it.j]);
            sum = norm_df_add(sum, float2(v, 0.0f));
            sq = norm_df_add(sq, float2(v * v, 0.0f));
        }
    }
    const float n_hi = float(group_elems);
    const float2 n = float2(n_hi, float(group_elems - long(n_hi)));
    const float2 mean_d = norm_df_div(norm_df_group_sum(sum, red, sg, sl), n);
    const float2 sq_d = norm_df_div(norm_df_group_sum(sq, red, sg, sl), n);
    const float2 var_d = norm_df_add(sq_d, -norm_df_mul(mean_d, mean_d));
    const float mean = mean_d.x;
    const float var = var_d.x > 0.0f ? var_d.x : 0.0f;
    const float inv_std = precise::rsqrt(var + p.eps);

    if (p.pair_terms != 0) {
        for (NormGroupWalk it(tid, uint(c_per_g >> 1)); it.r < rows; it.next()) {
            const ulong at = it.r * c2 + it.j;
            const uint v = x2[at];
            const int ch = c_start + int(it.j) * 2;
            const float y0 = norm_group_affine((bf16_to_f(ushort(v)) - mean) * inv_std, ch, w, bias, p);
            const float y1 = norm_group_affine((bf16_to_f(ushort(v >> 16)) - mean) * inv_std, ch + 1, w, bias, p);
            out2[at] = uint(f_to_bf16(y0)) | (uint(f_to_bf16(y1)) << 16);
        }
    } else {
        for (NormGroupWalk it(tid, uint(c_per_g)); it.r < rows; it.next()) {
            const ulong at = ulong(it.r) * ulong(p.c) + it.j;
            const float y = (bf16_to_f(x_b[at]) - mean) * inv_std;
            out_b[at] = f_to_bf16(norm_group_affine(y, c_start + int(it.j), w, bias, p));
        }
    }
}
