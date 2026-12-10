// Elementwise kernels: activations, gated and scaled residual epilogues, scaling, transposes,
// concatenation and row softmax. Each mirrors the CUDA kernel of the same entry point: FP32 math
// with storage rounding at the same points. Element loops are grid-stride over `ulong` indices
// because the launcher caps the grid.

// erf(x) for FP32 with about 1 ulp error (minimax polynomials; the outer range goes through
// exp). Metal has no erf, and the exact-GELU kernels need one that tracks CUDA's erff.
inline float act_erf(float a) {
    const float t = fabs(a);
    const float s = a * a;
    float r;
    if (t > 0.927734375f) {
        r = fma(-1.72853470e-5f, t, 3.83197126e-4f);
        const float u = fma(-3.88396438e-3f, t, 2.42546219e-2f);
        r = fma(r, s, u);
        r = fma(r, t, -1.06777877e-1f);
        r = fma(r, t, -6.34846687e-1f);
        r = fma(r, t, -1.28717512e-1f);
        r = fma(r, t, -t);
        r = copysign(1.0f - precise::exp(r), a);
    } else {
        r = -5.96761703e-4f;
        r = fma(r, s, 4.99119423e-3f);
        r = fma(r, s, -2.67681349e-2f);
        r = fma(r, s, 1.12819925e-1f);
        r = fma(r, s, -3.76125336e-1f);
        r = fma(r, s, 1.28379166e-1f);
        r = fma(r, a, a);
    }
    return r;
}

inline float act_gelu_exact(float x) { return 0.5f * x * (1.0f + act_erf(x * 0.70710678118654752440f)); }

inline float act_quick_gelu(float x) { return x / (1.0f + precise::exp(-1.702f * x)); }

inline float act_relu(float x) { return x > 0.0f ? x : 0.0f; }

// Storage dtype codes as in `common.metal`: 0 = FP32, 1 = FP16, 2 = BF16.
enum : uint { ACT_F32 = 0u, ACT_F16 = 1u, ACT_BF16 = 2u };

struct ActN {
    ulong n;
};

// y[i] = EXPR(v) with v = x[i], both in storage dtype DT.
#define ACT_UNARY(NAME, DT, EXPR)                                                            \
    kernel void NAME(device const uchar* x [[buffer(0)]],                                   \
                     device uchar* y [[buffer(1)]],                                         \
                     constant ActN& p [[buffer(2)]],                                        \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.n; i += gsz) {                                            \
            const float v = load_any(x, i, DT);                                             \
            store_any(y, i, DT, EXPR);                                                      \
        }                                                                                   \
    }

ACT_UNARY(dk_silu_f32, ACT_F32, silu_f(v))
ACT_UNARY(dk_silu_bf16, ACT_BF16, silu_f(v))
ACT_UNARY(dk_gelu_tanh_bf16, ACT_BF16, gelu_tanh_f(v))
ACT_UNARY(dk_gelu_tanh_f16, ACT_F16, gelu_tanh_f(v))
ACT_UNARY(dk_relu_bf16, ACT_BF16, act_relu(v))
ACT_UNARY(dk_gelu_exact_bf16, ACT_BF16, act_gelu_exact(v))
ACT_UNARY(dk_quick_gelu_bf16, ACT_BF16, act_quick_gelu(v))

// dst[i] += src[i] in storage dtype DT.
#define ACT_ADD_INPLACE(NAME, DT)                                                            \
    kernel void NAME(device uchar* dst [[buffer(0)]],                                       \
                     device const uchar* src [[buffer(1)]],                                 \
                     constant ActN& p [[buffer(2)]],                                        \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.n; i += gsz) {                                            \
            store_any(dst, i, DT, load_any(dst, i, DT) + load_any(src, i, DT));             \
        }                                                                                   \
    }

ACT_ADD_INPLACE(dk_add_inplace_bf16, ACT_BF16)
ACT_ADD_INPLACE(dk_add_inplace_f16, ACT_F16)
ACT_ADD_INPLACE(dk_add_inplace_f32, ACT_F32)

struct ActSwigluParams {
    ulong total;
    long half_dim;
};

// out[r, c] = silu(x[r, c]) * x[r, half_dim + c] for x [rows, 2 * half_dim].
#define ACT_SWIGLU(NAME, DT)                                                                 \
    kernel void NAME(device const uchar* x [[buffer(0)]],                                   \
                     device uchar* out [[buffer(1)]],                                       \
                     constant ActSwigluParams& p [[buffer(2)]],                             \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.total; i += gsz) {                                        \
            const long r = long(i) / p.half_dim;                                            \
            const long c = long(i) - r * p.half_dim;                                        \
            const ulong base = ulong(r * 2 * p.half_dim + c);                               \
            const float gate = load_any(x, base, DT);                                       \
            const float up = load_any(x, base + ulong(p.half_dim), DT);                     \
            store_any(out, i, DT, silu_f(gate) * up);                                       \
        }                                                                                   \
    }

ACT_SWIGLU(dk_swiglu_bf16, ACT_BF16)
ACT_SWIGLU(dk_swiglu_f16, ACT_F16)

struct ActVisionParams {
    ulong n;
    int act_mode;
};

// act_mode 0 = exact GELU, 1 = quick GELU, otherwise tanh GELU.
kernel void dk_vision_act_f32(device const float* x [[buffer(0)]],
                              device float* out [[buffer(1)]],
                              constant ActVisionParams& p [[buffer(2)]],
                              uint gid [[thread_position_in_grid]],
                              uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        const float v = x[i];
        float y;
        if (p.act_mode == 0) {
            y = act_gelu_exact(v);
        } else if (p.act_mode == 1) {
            y = act_quick_gelu(v);
        } else {
            y = gelu_tanh_f(v);
        }
        out[i] = y;
    }
}

struct ActRowsDimParams {
    ulong total;
    long dim;
};

// x[m, d] += gate_table[seg_ids[m], d] * branch[m, d]
kernel void dk_gated_residual_segmented_bf16(device ushort* x [[buffer(0)]],
                                             device const ushort* branch [[buffer(1)]],
                                             device const float* gate_table [[buffer(2)]],
                                             device const int* seg_ids [[buffer(3)]],
                                             constant ActRowsDimParams& p [[buffer(4)]],
                                             uint gid [[thread_position_in_grid]],
                                             uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long m = long(i) / p.dim;
        const long d = long(i) - m * p.dim;
        const float g = gate_table[long(seg_ids[m]) * p.dim + d];
        x[i] = f_to_bf16(bf16_to_f(x[i]) + g * bf16_to_f(branch[i]));
    }
}

// x[m, d] += gate_row[d] * branch[m, d] with a BF16 gate row.
kernel void dk_uniform_gated_residual_bf16(device ushort* x [[buffer(0)]],
                                           device const ushort* branch [[buffer(1)]],
                                           device const ushort* gate_row [[buffer(2)]],
                                           constant ActRowsDimParams& p [[buffer(3)]],
                                           uint gid [[thread_position_in_grid]],
                                           uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long d = long(i % ulong(p.dim));
        x[i] = f_to_bf16(bf16_to_f(x[i]) + bf16_to_f(gate_row[d]) * bf16_to_f(branch[i]));
    }
}

// x[m, d] += scale[d] * branch[m, d] in FP16.
kernel void dk_scaled_residual_f16(device ushort* x [[buffer(0)]],
                                   device const ushort* branch [[buffer(1)]],
                                   device const float* scale [[buffer(2)]],
                                   constant ActRowsDimParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long d = long(i % ulong(p.dim));
        x[i] = f_to_f16(f16_to_f(x[i]) + scale[d] * f16_to_f(branch[i]));
    }
}

struct ActScaleShiftParams {
    ulong total;
    long dim;
    int has_seg_ids;
};

// out[m, d] = x[m, d] * (1 + scale[seg, d]) + shift[seg, d], with the table values and the
// product rounded to BF16 before the shift is added; seg = seg_ids[m] or 0 without seg_ids.
kernel void dk_scale_shift_segmented_bf16(device const ushort* x [[buffer(0)]],
                                          device const float* shift_table [[buffer(1)]],
                                          device const float* scale_table [[buffer(2)]],
                                          device const int* seg_ids [[buffer(3)]],
                                          device ushort* out [[buffer(4)]],
                                          constant ActScaleShiftParams& p [[buffer(5)]],
                                          uint gid [[thread_position_in_grid]],
                                          uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long m = long(i) / p.dim;
        const long d = long(i) - m * p.dim;
        const long seg = p.has_seg_ids ? long(seg_ids[m]) : 0;
        const float xv = bf16_to_f(x[i]);
        const float sc = bf16_to_f(f_to_bf16(scale_table[seg * p.dim + d]));
        const float sh = bf16_to_f(f_to_bf16(shift_table[seg * p.dim + d]));
        const float m1 = bf16_to_f(f_to_bf16(xv * (1.0f + sc)));
        out[i] = f_to_bf16(m1 + sh);
    }
}

struct ActHeadGateParams {
    ulong total;
    int heads;
    int head_dim;
};

// out[r, h, d] *= 2 * sigmoid(gate_logits[r, h]), the gate rounded to BF16 first.
kernel void dk_apply_head_sigmoid_gate_bf16(device ushort* out [[buffer(0)]],
                                            device const ushort* gate_logits [[buffer(1)]],
                                            constant ActHeadGateParams& p [[buffer(2)]],
                                            uint gid [[thread_position_in_grid]],
                                            uint gsz [[threads_per_grid]]) {
    const long inner = long(p.heads) * p.head_dim;
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / inner;
        const int h = int((long(i) - r * inner) / p.head_dim);
        const float gl = bf16_to_f(gate_logits[r * p.heads + h]);
        const float gate = bf16_to_f(f_to_bf16(2.0f / (1.0f + precise::exp(-gl))));
        out[i] = f_to_bf16(bf16_to_f(out[i]) * gate);
    }
}

struct ActScaleParams {
    ulong n;
    float scale;
};

// x[i] *= scale in BF16.
kernel void dk_scale_bf16(device ushort* x [[buffer(0)]],
                          constant ActScaleParams& p [[buffer(1)]],
                          uint gid [[thread_position_in_grid]],
                          uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        x[i] = f_to_bf16(bf16_to_f(x[i]) * p.scale);
    }
}

// dst[i] += scale * src[i] in BF16.
kernel void dk_scaled_add_bf16(device ushort* dst [[buffer(0)]],
                               device const ushort* src [[buffer(1)]],
                               constant ActScaleParams& p [[buffer(2)]],
                               uint gid [[thread_position_in_grid]],
                               uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        dst[i] = f_to_bf16(bf16_to_f(dst[i]) + p.scale * bf16_to_f(src[i]));
    }
}

struct ActNegateParams {
    ulong n;
    uint dtype;
};

// dst[i] = -dst[i] in storage dtype `dtype`.
kernel void dk_negate_inplace_any(device uchar* dst [[buffer(0)]],
                                  constant ActNegateParams& p [[buffer(1)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        store_any(dst, i, p.dtype, -load_any(dst, i, p.dtype));
    }
}

struct ActClampScaleParams {
    ulong n;
    float scale;
    float lo;
    float hi;
};

// x[i] = min(hi, max(lo, x[i] * scale)); a NaN product becomes lo.
kernel void dk_clamp_scale_f32(device float* x [[buffer(0)]],
                               constant ActClampScaleParams& p [[buffer(1)]],
                               uint gid [[thread_position_in_grid]],
                               uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.n; i += gsz) {
        x[i] = fmin(p.hi, fmax(p.lo, x[i] * p.scale));
    }
}

struct ActGegluParams {
    ulong total;
    int dim;
    int act_mode;
};

// out[r, c] = x[r, c] * gelu_exact(x[r, dim + c]) for x [rows, 2 * dim].
kernel void dk_geglu_bf16(device const ushort* proj [[buffer(0)]],
                          device ushort* out [[buffer(1)]],
                          constant ActGegluParams& p [[buffer(2)]],
                          uint gid [[thread_position_in_grid]],
                          uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / p.dim;
        const long c = long(i) - r * p.dim;
        device const ushort* row = proj + r * 2 * p.dim;
        out[i] = f_to_bf16(bf16_to_f(row[c]) * act_gelu_exact(bf16_to_f(row[c + p.dim])));
    }
}

// The same over 8-element chunks: dim % 8 == 0, both pointers 16-byte aligned and fewer than 2^32
// input chunks, so each chunk sits in one row and indexes with 32-bit arithmetic.
kernel void dk_geglu_bf16_v8(device const uint4* proj [[buffer(0)]],
                             device uint4* out [[buffer(1)]],
                             constant ActGegluParams& p [[buffer(2)]],
                             uint gid [[thread_position_in_grid]],
                             uint gsz [[threads_per_grid]]) {
    const uint chunks = uint(p.total / 8ul);
    const uint dim8 = uint(p.dim) / 8u;
    for (uint i = gid; i < chunks; i += gsz) {
        const uint r = i / dim8;
        const uint c = i - r * dim8;
        const uint4 xv = proj[r * 2u * dim8 + c];
        const uint4 gv = proj[r * 2u * dim8 + dim8 + c];
        uint4 o;
        for (uint j = 0; j < 4; ++j) {
            const float lo = as_type<float>(xv[j] << 16) * act_gelu_exact(as_type<float>(gv[j] << 16));
            const float hi = as_type<float>(xv[j] & 0xffff0000u) * act_gelu_exact(as_type<float>(gv[j] & 0xffff0000u));
            o[j] = uint(f_to_bf16(lo)) | (uint(f_to_bf16(hi)) << 16);
        }
        out[i] = o;
    }
}

// out[r, c] = act(x[r, c]) * x[r, dim + c]; act_mode 0 = tanh GELU, 1 = exact GELU, otherwise ReLU.
kernel void dk_geglu_split_bf16(device const ushort* wi [[buffer(0)]],
                                device ushort* out [[buffer(1)]],
                                constant ActGegluParams& p [[buffer(2)]],
                                uint gid [[thread_position_in_grid]],
                                uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / p.dim;
        const long c = long(i) - r * p.dim;
        device const ushort* row = wi + r * 2 * p.dim;
        const float a = bf16_to_f(row[c]);
        const float b = bf16_to_f(row[c + p.dim]);
        float act_a;
        if (p.act_mode == 0) {
            act_a = gelu_tanh_f(a);
        } else if (p.act_mode == 1) {
            act_a = act_gelu_exact(a);
        } else {
            act_a = fmax(a, 0.0f);
        }
        out[i] = f_to_bf16(act_a * b);
    }
}

struct ActBiasResidParams {
    ulong total;
    int cols;
    float resid_scale;
    int has_bias;
    int has_resid;
};

// y[r, c] = y[r, c] + bias[c] + resid_scale * resid[r, c]; bias and resid are optional.
kernel void dk_bias_add_residual_bf16(device ushort* y [[buffer(0)]],
                                      device const float* bias [[buffer(1)]],
                                      device const ushort* resid [[buffer(2)]],
                                      constant ActBiasResidParams& p [[buffer(3)]],
                                      uint gid [[thread_position_in_grid]],
                                      uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const int c = int(i % ulong(p.cols));
        float v = bf16_to_f(y[i]);
        if (p.has_bias) {
            v += bias[c];
        }
        if (p.has_resid) {
            v = fma(p.resid_scale, bf16_to_f(resid[i]), v);
        }
        y[i] = f_to_bf16(v);
    }
}

// The same over 8-element chunks: cols % 8 == 0, every pointer 16-byte aligned and fewer than
// 2^32 chunks, so a chunk never crosses a row and its column needs only 32-bit arithmetic.
kernel void dk_bias_add_residual_bf16_v8(device uint4* y [[buffer(0)]],
                                         device const float4* bias [[buffer(1)]],
                                         device const uint4* resid [[buffer(2)]],
                                         constant ActBiasResidParams& p [[buffer(3)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    const uint chunks = uint(p.total / 8ul);
    const uint col_chunks = uint(p.cols) / 8u;
    for (uint i = gid; i < chunks; i += gsz) {
        const uint4 yv = y[i];
        float v[8];
        for (uint j = 0; j < 4; ++j) {
            v[2 * j] = as_type<float>(yv[j] << 16);
            v[2 * j + 1] = as_type<float>(yv[j] & 0xffff0000u);
        }
        if (p.has_bias) {
            const uint c = (i % col_chunks) * 2u;
            const float4 b0 = bias[c];
            const float4 b1 = bias[c + 1u];
            for (uint j = 0; j < 4; ++j) {
                v[j] += b0[j];
                v[4 + j] += b1[j];
            }
        }
        if (p.has_resid) {
            const uint4 rv = resid[i];
            for (uint j = 0; j < 4; ++j) {
                v[2 * j] = fma(p.resid_scale, as_type<float>(rv[j] << 16), v[2 * j]);
                v[2 * j + 1] = fma(p.resid_scale, as_type<float>(rv[j] & 0xffff0000u), v[2 * j + 1]);
            }
        }
        uint4 o;
        for (uint j = 0; j < 4; ++j) {
            o[j] = uint(f_to_bf16(v[2 * j])) | (uint(f_to_bf16(v[2 * j + 1])) << 16);
        }
        y[i] = o;
    }
}

struct ActFluxMlpParams {
    long src_row_stride;
    long dst_row_stride;
    ulong total;
    int hidden;
    int act_type;
};

// dst[r, c] = act(src row r) for c < hidden: act_type 1 = silu(x1) * x2, 2 = silu(x2) * x1,
// otherwise tanh GELU of x1, where x1 = src[r, c] and x2 = src[r, hidden + c].
kernel void dk_flux_mlp_act_strided_bf16(device const ushort* src [[buffer(0)]],
                                         device ushort* dst [[buffer(1)]],
                                         constant ActFluxMlpParams& p [[buffer(2)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / p.hidden;
        const long c = long(i) - r * p.hidden;
        device const ushort* row = src + r * p.src_row_stride;
        const float x1 = bf16_to_f(row[c]);
        float y;
        if (p.act_type == 1) {
            y = silu_f(x1) * bf16_to_f(row[c + p.hidden]);
        } else if (p.act_type == 2) {
            y = silu_f(bf16_to_f(row[c + p.hidden])) * x1;
        } else {
            y = gelu_tanh_f(x1);
        }
        dst[r * p.dst_row_stride + c] = f_to_bf16(y);
    }
}

// The same activation 8 columns at a time when hidden, both row strides and both pointers are
// multiples of 8 elements; the host keeps total / 8 below 2^32 so rows split in 32 bits.
kernel void dk_flux_mlp_act_strided_bf16_v8(device const ushort* src [[buffer(0)]],
                                            device ushort* dst [[buffer(1)]],
                                            constant ActFluxMlpParams& p [[buffer(2)]],
                                            uint gid [[thread_position_in_grid]],
                                            uint gsz [[threads_per_grid]]) {
    const uint hv = uint(p.hidden) >> 3;
    const uint nv = uint(p.total >> 3);
    for (uint i = gid; i < nv; i += gsz) {
        const uint r = i / hv;
        const uint c = (i - r * hv) * 8u;
        device const ushort* row = src + long(r) * p.src_row_stride + c;
        const uint4 a = *(device const uint4*)row;
        const uint4 g = p.act_type == 1 || p.act_type == 2 ? *(device const uint4*)(row + p.hidden) : uint4(0);
        uint4 o;
        for (int j = 0; j < 4; ++j) {
            uint packed = 0;
            for (int h = 0; h < 2; ++h) {
                const float x1 = bf16_to_f(ushort(a[j] >> (16 * h)));
                const float x2 = bf16_to_f(ushort(g[j] >> (16 * h)));
                float y;
                if (p.act_type == 1) {
                    y = silu_f(x1) * x2;
                } else if (p.act_type == 2) {
                    y = silu_f(x2) * x1;
                } else {
                    y = gelu_tanh_f(x1);
                }
                packed |= uint(f_to_bf16(y)) << (16 * h);
            }
            o[j] = packed;
        }
        *(device uint4*)(dst + long(r) * p.dst_row_stride + c) = o;
    }
}

struct ActMaskedTailParams {
    ulong total;
    int s_len;
    int dim;
};

// Zeroes x[b, s, :] for s >= valid_lens[b].
kernel void dk_zero_masked_tail_bf16(device ushort* x [[buffer(0)]],
                                     device const int* valid_lens [[buffer(1)]],
                                     constant ActMaskedTailParams& p [[buffer(2)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long row = long(i / ulong(p.dim));
        const long b = row / p.s_len;
        const long s = row - b * p.s_len;
        if (s >= valid_lens[b]) {
            x[i] = 0;
        }
    }
}

struct ActConcatParams {
    ulong total;
    int c_a;
    int c_b;
};

// out[r, :] = [a[r, :c_a], b[r, :c_b]]
kernel void dk_concat_last_dim_bf16(device const ushort* a [[buffer(0)]],
                                    device const ushort* b [[buffer(1)]],
                                    device ushort* out [[buffer(2)]],
                                    constant ActConcatParams& p [[buffer(3)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsz [[threads_per_grid]]) {
    const long c_tot = long(p.c_a) + p.c_b;
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / c_tot;
        const long c = long(i) - r * c_tot;
        out[i] = c < p.c_a ? a[r * p.c_a + c] : b[r * p.c_b + (c - p.c_a)];
    }
}

struct ActTransposeParams {
    long rows;
    long cols;
    ulong total;
    uint src_dtype;
    uint dst_dtype;
};

// dst[c, r] = src[r, c] for src [rows, cols], converting between storage dtypes.
#define ACT_TRANSPOSE(NAME)                                                                  \
    kernel void NAME(device const uchar* src [[buffer(0)]],                                 \
                     device uchar* dst [[buffer(1)]],                                       \
                     constant ActTransposeParams& p [[buffer(2)]],                          \
                     uint gid [[thread_position_in_grid]],                                  \
                     uint gsz [[threads_per_grid]]) {                                       \
        for (ulong i = gid; i < p.total; i += gsz) {                                        \
            const long r = long(i) / p.cols;                                                \
            const long c = long(i) - r * p.cols;                                            \
            store_any(dst, ulong(c * p.rows + r), p.dst_dtype, load_any(src, i, p.src_dtype)); \
        }                                                                                   \
    }

ACT_TRANSPOSE(dk_transpose_to_f32)
ACT_TRANSPOSE(dk_transpose_to_bf16)
ACT_TRANSPOSE(dk_transpose_from_bf16)

struct ActSoftmaxParams {
    int cols;
};

// One 256-thread group per row: x[row, :] = softmax(x[row, :]) in place. As in the CUDA block
// reduction, the second reduction stage pads with 0, so the subtracted row maximum is
// max(row max, 0); probabilities use a sum clamped below at 1e-20.
kernel void dk_softmax_rows_bf16(device ushort* x [[buffer(0)]],
                                 constant ActSoftmaxParams& p [[buffer(1)]],
                                 uint row [[threadgroup_position_in_grid]],
                                 uint tid [[thread_position_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float red[8];
    device ushort* r_ptr = x + long(row) * p.cols;

    float local_max = -1e30f;
    for (int c = int(tid); c < p.cols; c += 256) {
        local_max = fmax(local_max, bf16_to_f(r_ptr[c]));
    }
    local_max = simd_max(local_max);
    if (lane == 0) {
        red[sg] = local_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float row_max = simd_max(lane < 8 ? red[lane] : 0.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float local_sum = 0.0f;
    for (int c = int(tid); c < p.cols; c += 256) {
        local_sum += precise::exp(bf16_to_f(r_ptr[c]) - row_max);
    }
    local_sum = simd_sum(local_sum);
    if (lane == 0) {
        red[sg] = local_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_sum = 1.0f / fmax(simd_sum(lane < 8 ? red[lane] : 0.0f), 1e-20f);

    for (int c = int(tid); c < p.cols; c += 256) {
        r_ptr[c] = f_to_bf16(precise::exp(bf16_to_f(r_ptr[c]) - row_max) * inv_sum);
    }
}

struct ActLoraLanesParams {
    ulong total;
    int s_tokens;
    int rank_sum;
    int num_adapters;
    int mask_has_lane_dim;
    int has_mask;
};

// mid[lane, s, r] *= hook_scales[lane, adapter_ids[r]] * mask, where mask is
// spatial_mask[lane, s] or spatial_mask[s] (1 without a mask).
kernel void dk_scale_bypass_lora_lanes_bf16(device ushort* mid [[buffer(0)]],
                                            device const float* hook_scales [[buffer(1)]],
                                            device const int* adapter_ids [[buffer(2)]],
                                            device const float* spatial_mask [[buffer(3)]],
                                            constant ActLoraLanesParams& p [[buffer(4)]],
                                            uint gid [[thread_position_in_grid]],
                                            uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long ls = long(i / ulong(p.rank_sum));
        const int r = int(long(i) - ls * p.rank_sum);
        const int s = int(ls % p.s_tokens);
        const int lane = int(ls / p.s_tokens);
        float sc = hook_scales[lane * p.num_adapters + adapter_ids[r]];
        if (p.has_mask) {
            sc *= spatial_mask[p.mask_has_lane_dim ? long(lane) * p.s_tokens + s : long(s)];
        }
        mid[i] = f_to_bf16(bf16_to_f(mid[i]) * sc);
    }
}

struct ActPddParams {
    ulong total;
    int pdd_steps;
    int patch_dim;
    float w[8];
};

// out[r, d] = sum over k < min(pdd_steps, 8) of w[k] * raw[r, k, d].
kernel void dk_pdd_head_combine_f32(device const float* raw [[buffer(0)]],
                                    device float* out [[buffer(1)]],
                                    constant ActPddParams& p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long r = long(i) / p.patch_dim;
        const long d = long(i) - r * p.patch_dim;
        device const float* base = raw + r * long(p.pdd_steps) * p.patch_dim + d;
        float acc = 0.0f;
        for (int k = 0; k < p.pdd_steps && k < 8; ++k) {
            acc = fma(p.w[k], base[long(k) * p.patch_dim], acc);
        }
        out[i] = acc;
    }
}

struct ActSnakeParams {
    ulong total;
    int c;
    int l;
    int is_log;
};

// out = x + sin(a * x)^2 / (b + 1e-9) per channel, with a = exp(alpha), b = exp(beta) when
// is_log and a = alpha, b = beta otherwise; x is [B, C, L].
kernel void dk_snake_f32(device const float* x [[buffer(0)]],
                         device const float* alpha [[buffer(1)]],
                         device const float* beta [[buffer(2)]],
                         device float* out [[buffer(3)]],
                         constant ActSnakeParams& p [[buffer(4)]],
                         uint gid [[thread_position_in_grid]],
                         uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const int c = int((long(i) / p.l) % p.c);
        const float a = p.is_log ? precise::exp(alpha[c]) : alpha[c];
        const float b = p.is_log ? precise::exp(beta[c]) : beta[c];
        const float xv = x[i];
        const float s = precise::sin(a * xv);
        out[i] = xv + (s * s) / (b + 1e-9f);
    }
}
