// INT8 ConvRot kernels: Hadamard-rotated row quantization of activations and FP32 weights, the
// inverse rotation back to FP32, the INT8 GEMM dequant epilogue, the INT8 embedding gather and
// the M = 1 GEMV whose prologue quantizes its own input row.
//
// The rotations are products of the 4x4 matrix H4 (rows of +-1/2 with the minus sign on the
// anti-diagonal) over the four base-4 digits of a 256-element group, or over the first three
// digits for 64-element groups. Every butterfly keeps the operand order of the CUDA kernel it
// ports, so the rotated values, the row absmax and the INT8 codes match it bit for bit wherever
// the inputs to the rotation match.

// Row d of H4 (without the 1/2) dotted with (x0, x1, x2, x3), summed left to right.
inline float lowbit_h4_dot(int d, float x0, float x1, float x2, float x3) {
    switch (d) {
    case 0:
        return x0 + x1 + x2 - x3;
    case 1:
        return x0 + x1 - x2 + x3;
    case 2:
        return x0 - x1 + x2 + x3;
    default:
        return -x0 + x1 + x2 + x3;
    }
}

// The same row as the CUDA shared-memory butterflies write it: the sum of all four, minus twice
// the anti-diagonal term.
inline float lowbit_h4_sub2(int q, float m0, float m1, float m2, float m3) {
    const float m[4] = {m0, m1, m2, m3};
    return (((m0 + m1) + m2) + m3) - 2.0f * m[3 - q];
}

inline float lowbit_round(float v, uint dtype) {
    if (dtype == 1u) {
        return f16_to_f(f_to_f16(v));
    }
    if (dtype == 2u) {
        return bf16_to_f(f_to_bf16(v));
    }
    return v;
}

inline float lowbit_round_h(float v) { return f16_to_f(f_to_f16(v)); }

// CUDA warp_reduce_sum (shfl_down tree); the full sum lands in lane 0.
inline float lowbit_sum_down(float v) {
    for (ushort off = 16; off > 0; off >>= 1) {
        v += simd_shuffle_down(v, off);
    }
    return v;
}

inline int lowbit_isum_down(int v) {
    for (ushort off = 16; off > 0; off >>= 1) {
        v += simd_shuffle_down(v, off);
    }
    return v;
}

// Block sum in the CUDA order: shfl_down tree per simdgroup, then the same tree over the
// `nsg` partials in simdgroup 0. Every thread gets the result.
inline float lowbit_block_sum(float v, threadgroup float* red, uint nsg, uint sg, uint lane) {
    v = lowbit_sum_down(v);
    if (lane == 0) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float t = lane < nsg ? red[lane] : 0.0f;
        t = lowbit_sum_down(t);
        if (lane == 0) {
            red[32] = t;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float r = red[32];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

inline float lowbit_block_max(float v, threadgroup float* red, uint nsg, uint sg, uint lane) {
    v = simd_max(v);
    if (lane == 0) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = 0.0f;
    for (uint i = 0; i < nsg; ++i) {
        r = fmax(r, red[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return r;
}

// Element of a 256-group held in register j of `lane` by the simdgroup rotations:
// digits d0 = lane bits 0-1, d1 = lane bits 2-3, d2 = lane bit 4 | (j & 1) << 1, d3 = j >> 1.
inline int lowbit_e_of(uint lane, int j) {
    const int d0 = int(lane & 3u);
    const int d1 = int((lane >> 2) & 3u);
    const int d2 = int((lane >> 4) & 1u) | ((j & 1) << 1);
    const int d3 = j >> 1;
    return d0 + 4 * d1 + 16 * d2 + 64 * d3;
}

// 256-point rotation of `kernels.cu` (`h4_bfly` and the shuffle stages): 0.5 per stage.
inline void lowbit_rot256_simd(thread float* v, uint lane) {
    for (int stage = 0; stage < 2; ++stage) {
        const ushort sh = stage == 0 ? 1 : 4;
        for (int j = 0; j < 8; ++j) {
            const float s0 = v[j];
            const float a1 = simd_shuffle_xor(s0, sh);
            const float a2 = simd_shuffle_xor(s0, ushort(2 * sh));
            const float a3 = simd_shuffle_xor(s0, ushort(3 * sh));
            v[j] = 0.5f * ((s0 + a1) + (a2 - a3));
        }
    }
    float nv[8];
    for (int j = 0; j < 8; ++j) {
        const float s0 = v[j];
        const float p_lane = simd_shuffle_xor(s0, ushort(16));
        const float s1 = v[j ^ 1];
        const float p_both = simd_shuffle_xor(s1, ushort(16));
        nv[j] = 0.5f * ((s0 + p_lane) + (s1 - p_both));
    }
    for (int j = 0; j < 8; ++j) {
        const int j0 = j & 1;
        v[j] = 0.5f * lowbit_h4_dot(j >> 1, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6]);
    }
}

// 256-point rotation of `int8_linear.cu` (`convrot64_quantize_row`): each stage writes
// 0.5 * h4_dot(d, x0..x3) over the digit at stride 1, 4, 16 and 64, in that order.
inline void lowbit_fht256_simd(thread float* v, uint lane) {
    for (int stage = 0; stage < 2; ++stage) {
        const ushort sh = stage == 0 ? 1 : 4;
        const int d = int((lane / uint(sh)) & 3u);
        for (int j = 0; j < 8; ++j) {
            float a[4];
            a[0] = v[j];
            a[1] = simd_shuffle_xor(v[j], sh);
            a[2] = simd_shuffle_xor(v[j], ushort(2 * sh));
            a[3] = simd_shuffle_xor(v[j], ushort(3 * sh));
            v[j] = 0.5f * lowbit_h4_dot(d, a[d], a[d ^ 1], a[d ^ 2], a[d ^ 3]);
        }
    }
    const int b4 = int((lane >> 4) & 1u);
    float p[8];
    for (int j = 0; j < 8; ++j) {
        p[j] = simd_shuffle_xor(v[j], ushort(16));
    }
    float nv[8];
    for (int j = 0; j < 8; ++j) {
        const int d = b4 | ((j & 1) << 1);
        float x[4];
        for (int i = 0; i < 4; ++i) {
            const int jj = (j & ~1) | (i >> 1);
            x[i] = (i & 1) == b4 ? v[jj] : p[jj];
        }
        nv[j] = 0.5f * lowbit_h4_dot(d, x[0], x[1], x[2], x[3]);
    }
    for (int j = 0; j < 8; ++j) {
        const int j0 = j & 1;
        v[j] = 0.5f * lowbit_h4_dot(j >> 1, nv[j0], nv[j0 + 2], nv[j0 + 4], nv[j0 + 6]);
    }
}

// In-place 64-group rotation of the 256 values in `buf` (one per thread), as the CUDA fallback
// kernels do it: strides 1, 4, 16, each 0.5 * (sum - 2 * anti-diagonal term).
inline float lowbit_rot64_tg(float v, threadgroup float* buf, uint tid) {
    buf[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int stride = 1; stride <= 16; stride *= 4) {
        const int q = (int(tid) / stride) & 3;
        const int base = int(tid) - q * stride;
        const float nxt = 0.5f * lowbit_h4_sub2(q, buf[base], buf[base + stride], buf[base + 2 * stride],
                                                buf[base + 3 * stride]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        buf[tid] = nxt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return buf[tid];
}

inline uint lowbit_pcg_hash(uint x) {
    const uint state = x * 747796405u + 2891336453u;
    const uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// ---------------------------------------------------------------------------------------------
// Row quantizers: dk_hadamard_quant_int8_{bf16,f16} and dk_rotate_quant_f32_to_i8
// ---------------------------------------------------------------------------------------------

struct LowbitRowQuantParams {
    long k;
    ulong sr_seed;     // stochastic rounding seed (0 = round to nearest even)
    float rms_eps;
    uint dtype;        // rounding type of the quantizer: 1 FP16, 2 BF16
    int act_mode;      // activations: 0 none, 1 SwiGLU, 2 RMSNorm, 3 GELU-tanh, other: x * rms_w
    int rot;           // 0 none, 64 = 64-groups in threadgroup memory, 256 = 256-groups in simdgroups
    int has_rms_w;
    int src_f32;       // 1: FP32 weights rounded to FP16 on load (no activation)
    int round_rot;     // round the rotated value to `dtype` before the absmax
    int scale_div;     // scale = absmax / 127 instead of absmax * (1 / 127)
    int cap_f16;       // clamp the absmax to 65504 before the scale
};

inline float lowbit_rq_load(device const uchar* x, device const uchar* rms_w, constant LowbitRowQuantParams& p,
                            long row, long col, float inv_rms) {
    if (p.src_f32 != 0) {
        return lowbit_round_h(((device const float*)x)[row * p.k + col]);
    }
    const uint dt = p.dtype;
    const ulong base = ulong(row * (p.act_mode == 1 ? 2 * p.k : p.k));
    const float v = load_any(x, base + ulong(col), dt);
    switch (p.act_mode) {
    case 0:
        return v;
    case 1:
        return lowbit_round(silu_f(v) * load_any(x, base + ulong(p.k + col), dt), dt);
    case 3:
        return lowbit_round(gelu_tanh_f(v), dt);
    default: {
        const float rw = p.has_rms_w != 0 ? load_any(rms_w, ulong(col), dt) : 1.0f;
        return lowbit_round(v * inv_rms * rw, dt);
    }
    }
}

inline char lowbit_rq_code(float v, float sc_t, long idx, constant LowbitRowQuantParams& p) {
    const float val_t = lowbit_round(v, p.dtype);
    const float scaled = lowbit_round(val_t / sc_t, p.dtype);
    int qv;
    if (p.sr_seed != 0) {
        const ulong key = ulong(idx) + p.sr_seed;
        const uint folded = uint(key) ^ uint(key >> 32);
        const half noise = half(float(lowbit_pcg_hash(folded) >> 8) * 0x1.0p-24f);
        qv = int(floor(float(half(scaled) + noise)));
    } else {
        qv = int(rint(scaled));
    }
    return char(max(-128, min(127, qv)));
}

// One threadgroup per row. Pass 0 rotates and takes the row absmax; pass 1 recomputes the same
// rotation and stores the codes, so no row-sized staging is needed for any K.
inline void lowbit_row_quant(device const uchar* x, device const uchar* rms_w, device char* q, device float* scales,
                             constant LowbitRowQuantParams& p, threadgroup float* buf, threadgroup float* red,
                             uint row, uint tid, uint nthreads, uint sg, uint lane) {
    const uint nsg = nthreads / 32u;
    const long k = p.k;
    float inv_rms = 1.0f;
    if (p.src_f32 == 0 && p.act_mode == 2) {
        const ulong base = ulong(long(row) * k);
        float sq = 0.0f;
        for (long c = tid; c < k; c += nthreads) {
            const float v = load_any(x, base + ulong(c), p.dtype);
            sq = fma(v, v, sq);
        }
        inv_rms = precise::rsqrt(lowbit_block_sum(sq, red, nsg, sg, lane) / float(k) + p.rms_eps);
    }

    float local_max = 0.0f;
    float sc_t = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        if (p.rot == 256) {
            const int n_groups = int(k / 256);
            for (int g = int(sg); g < n_groups; g += int(nsg)) {
                const long base = long(g) * 256;
                float v[8];
                for (int j = 0; j < 8; ++j) {
                    v[j] = lowbit_rq_load(x, rms_w, p, row, base + lowbit_e_of(lane, j), inv_rms);
                }
                lowbit_rot256_simd(v, lane);
                for (int j = 0; j < 8; ++j) {
                    const float r = p.round_rot != 0 ? lowbit_round(v[j], p.dtype) : v[j];
                    if (pass == 0) {
                        local_max = fmax(local_max, fabs(r));
                    } else {
                        const long col = base + lowbit_e_of(lane, j);
                        q[long(row) * k + col] = lowbit_rq_code(r, sc_t, long(row) * k + col, p);
                    }
                }
            }
        } else {
            const long num_blocks = (k + 255) / 256;
            for (long b = 0; b < num_blocks; ++b) {
                const long col = b * 256 + long(tid);
                float v = col < k ? lowbit_rq_load(x, rms_w, p, row, col, inv_rms) : 0.0f;
                if (p.rot == 64) {
                    v = lowbit_rot64_tg(v, buf, tid);
                }
                if (col < k) {
                    if (pass == 0) {
                        local_max = fmax(local_max, fabs(v));
                    } else {
                        q[long(row) * k + col] = lowbit_rq_code(v, sc_t, long(row) * k + col, p);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (pass == 0) {
            float amax = lowbit_block_max(local_max, red, nsg, sg, lane);
            if (p.cap_f16 != 0) {
                amax = fmin(amax, 65504.0f);
            }
            const float sc = fmax(p.scale_div != 0 ? amax / 127.0f : amax * (1.0f / 127.0f), 1e-30f);
            if (tid == 0) {
                scales[row] = sc;
            }
            sc_t = lowbit_round(sc, p.dtype);
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(512)]] void
dk_hadamard_quant_int8(device const uchar* x [[buffer(0)]], device const uchar* rms_w [[buffer(1)]],
                       device char* q [[buffer(2)]], device float* row_scales [[buffer(3)]],
                       constant LowbitRowQuantParams& p [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint nthreads [[threads_per_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[256];
    threadgroup float red[33];
    lowbit_row_quant(x, rms_w, q, row_scales, p, buf, red, row, tid, nthreads, sg, lane);
}

[[kernel, max_total_threads_per_threadgroup(512)]] void
dk_rotate_quant_f32_to_i8(device const uchar* w [[buffer(0)]], device char* q [[buffer(1)]],
                          device float* w_scales [[buffer(2)]], constant LowbitRowQuantParams& p [[buffer(3)]],
                          uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint nthreads [[threads_per_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float buf[256];
    threadgroup float red[33];
    lowbit_row_quant(w, w, q, w_scales, p, buf, red, row, tid, nthreads, sg, lane);
}

// ---------------------------------------------------------------------------------------------
// dk_dequant_convrot_i8_to_f32: W = (Q * w_scale) rotated back (H is symmetric and orthogonal)
// ---------------------------------------------------------------------------------------------

struct LowbitDequantRotParams {
    long n;
    long k;
    int group_size;
    int w_scale_is_scalar;
};

// group_size 256 with K % 256 == 0: one simdgroup per (row, group), FP16-rounded output.
kernel void dk_dequant_convrot_i8_to_f32_g256(device const char* qw [[buffer(0)]],
                                              device const float* w_scales [[buffer(1)]],
                                              device float* out [[buffer(2)]],
                                              constant LowbitDequantRotParams& p [[buffer(3)]],
                                              uint tg [[threadgroup_position_in_grid]],
                                              uint ntg [[threadgroups_per_grid]],
                                              uint sg [[simdgroup_index_in_threadgroup]],
                                              uint lane [[thread_index_in_simdgroup]]) {
    const long groups = p.k / 256;
    const long items = p.n * groups;
    for (long item = long(tg) * 8 + long(sg); item < items; item += long(ntg) * 8) {
        const long row = item / groups;
        const long base = row * p.k + (item - row * groups) * 256;
        const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[row];
        float v[8];
        for (int j = 0; j < 8; ++j) {
            v[j] = float(qw[base + lowbit_e_of(lane, j)]) * ws;
        }
        lowbit_rot256_simd(v, lane);
        for (int j = 0; j < 8; ++j) {
            out[base + lowbit_e_of(lane, j)] = lowbit_round_h(v[j]);
        }
    }
}

// Every other shape: one 256-thread group per row; group_size 256 and 64 rotate each 256-column
// block (zero-padded past K) in threadgroup memory, any other group size only scales.
kernel void dk_dequant_convrot_i8_to_f32(device const char* qw [[buffer(0)]], device const float* w_scales [[buffer(1)]],
                                         device float* out [[buffer(2)]],
                                         constant LowbitDequantRotParams& p [[buffer(3)]],
                                         uint row [[threadgroup_position_in_grid]],
                                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup float buf[256];
    const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[row];
    const long num_blocks = (p.k + 255) / 256;
    const int max_stride = p.group_size == 256 ? 64 : 16;
    for (long b = 0; b < num_blocks; ++b) {
        const long col = b * 256 + long(tid);
        float v = col < p.k ? float(qw[long(row) * p.k + col]) * ws : 0.0f;
        if (p.group_size == 256 || p.group_size == 64) {
            buf[tid] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int stride = 1; stride <= max_stride; stride *= 4) {
                const int q = (int(tid) / stride) & 3;
                const int base = int(tid) - q * stride;
                const float nxt = lowbit_h4_sub2(q, buf[base], buf[base + stride], buf[base + 2 * stride],
                                                 buf[base + 3 * stride]);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                buf[tid] = nxt;
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            v = buf[tid] * (p.group_size == 256 ? 0.0625f : 0.125f);
        }
        if (col < p.k) {
            out[long(row) * p.k + col] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// ---------------------------------------------------------------------------------------------
// dk_int8_dequant_epilogue_{bf16,f16} and dk_int8_embedding_gather_bf16
// ---------------------------------------------------------------------------------------------

struct LowbitEpilogueParams {
    long m;
    long n;
    ulong total;
    uint dtype; // 1 FP16, 2 BF16
    int mode;   // 0 store, 1 segment gate, 2 per-column scale, 3 residual add, 4 gate in the output dtype
    int w_scale_is_scalar;
    int has_bias;
};

// out = epilogue(c_i32 * row_scale * w_scale + bias), rounded to the output dtype first,
// except mode 5, which adds the residual before the one rounding.
kernel void dk_int8_dequant_epilogue(device const int* c [[buffer(0)]], device const float* row_scales [[buffer(1)]],
                                     device const float* w_scales [[buffer(2)]], device const float* bias [[buffer(3)]],
                                     device const uchar* residual [[buffer(4)]],
                                     device const float* gate_or_scale [[buffer(5)]],
                                     device const int* seg_ids [[buffer(6)]], device uchar* out [[buffer(7)]],
                                     constant LowbitEpilogueParams& p [[buffer(8)]],
                                     uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    const uint dt = p.dtype;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long m = long(idx / ulong(p.n));
        const long n = long(idx - ulong(m) * ulong(p.n));
        const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[n];
        float val = float(c[idx]) * row_scales[m] * ws;
        if (p.has_bias != 0) {
            val += lowbit_round(bias[n], dt);
        }
        if (p.mode == 5) {
            store_any(out, idx, dt, load_any(residual, idx, dt) + val);
            continue;
        }
        val = lowbit_round(val, dt);
        if (p.mode == 1) {
            const float g = lowbit_round(gate_or_scale[long(seg_ids[m]) * p.n + n], dt);
            val = load_any(residual, idx, dt) + g * val;
        } else if (p.mode == 2) {
            val = load_any(residual, idx, dt) + lowbit_round(gate_or_scale[n], dt) * val;
        } else if (p.mode == 3) {
            val = load_any(residual, idx, dt) + val;
        } else if (p.mode == 4) {
            val = load_any(residual, idx, dt) + load_any((device const uchar*)gate_or_scale, ulong(n), dt) * val;
        }
        store_any(out, idx, dt, val);
    }
}

struct LowbitEmbedParams {
    long dim;
    ulong total;
    int w_scale_is_scalar;
};

kernel void dk_int8_embedding_gather_bf16(device const char* w [[buffer(0)]], device const float* w_scales [[buffer(1)]],
                                          device const long* token_ids [[buffer(2)]], device ushort* out [[buffer(3)]],
                                          constant LowbitEmbedParams& p [[buffer(4)]],
                                          uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long t = long(idx / ulong(p.dim));
        const long d = long(idx - ulong(t) * ulong(p.dim));
        const long tok = token_ids[t];
        const float ws = p.w_scale_is_scalar != 0 ? w_scales[0] : w_scales[tok];
        out[idx] = f_to_bf16(float(w[tok * p.dim + d]) * ws);
    }
}

// ---------------------------------------------------------------------------------------------
// dk_int8_gemv_convrot_fused: M = 1 INT8 ConvRot GEMV with the activation quantizer as prologue
// ---------------------------------------------------------------------------------------------

struct LowbitConvrotGemvParams {
    int n;
    int k;
    float act_eps;
    uint in_dtype;  // 0 FP32, 1 FP16, 2 BF16
    uint out_dtype; // 0 FP32, 1 FP16, 2 BF16
    int act;        // 0 none, 1 GELU-tanh, 2 SwiGLU, 3 RMSNorm, 4 SiTU
    int scale_per_col;
    int has_bias;
    int has_residual;
};

// expm1 accurate near zero (MSL has none): exp(x) - 1 corrected by x / log(exp(x)).
inline float lowbit_expm1(float x) {
    const float u = precise::exp(x);
    if (u == 1.0f) {
        return x;
    }
    const float um1 = u - 1.0f;
    if (um1 == -1.0f) {
        return -1.0f;
    }
    if ((as_type<uint>(u) & 0x7fffffffu) == 0x7f800000u) {
        return u;
    }
    return um1 * x / precise::log(u);
}

inline float lowbit_stable_tanh(float x) {
    const float t = lowbit_expm1(-2.0f * fabs(x));
    return copysign(-t / (t + 2.0f), x);
}

inline float lowbit_convrot_act(device const uchar* x, device const uchar* act_w, constant LowbitConvrotGemvParams& p,
                                int col, float rstd) {
    const uint dt = p.in_dtype;
    const float v = load_any(x, ulong(col), dt);
    switch (p.act) {
    case 1:
        return 0.5f * v * (1.0f + precise::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v)));
    case 2:
        return (v / (1.0f + precise::exp(-v))) * load_any(x, ulong(p.k + col), dt);
    case 3:
        return v * rstd * load_any(act_w, ulong(col), dt);
    case 4: {
        const float gate = load_any(x, ulong(p.k + col), dt);
        const float gate_cap = 4.0f * lowbit_stable_tanh(gate / 4.0f);
        const float hidden_cap = 25.0f * lowbit_stable_tanh(v / 25.0f);
        return gate_cap / (1.0f + precise::exp(-gate)) * hidden_cap;
    }
    default:
        return v;
    }
}

inline float lowbit_finite_max(uint dtype) {
    return dtype == 1u ? 65504.0f : (dtype == 2u ? 3.38953139e38f : FLT_MAX);
}

// 512 threads (16 simdgroups, one output column each per step). The prologue rotates the input
// row 256 columns per simdgroup, takes the absmax, then rotates again and stores the INT8 row in
// threadgroup memory; every threadgroup repeats it, so all of them use identical codes.
[[kernel, max_total_threads_per_threadgroup(512)]] void
dk_int8_gemv_convrot_fused(device const uchar* x [[buffer(0)]], device const uchar* act_w [[buffer(1)]],
                           device const char* weight [[buffer(2)]], device const float* w_scales [[buffer(3)]],
                           device const uchar* bias [[buffer(4)]], device const uchar* residual [[buffer(5)]],
                           device uchar* out [[buffer(6)]], constant LowbitConvrotGemvParams& p [[buffer(7)]],
                           threadgroup char* qx [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
                           uint ntg [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[33];
    const uint nsg = 16;
    const int k = p.k;
    float rstd = 1.0f;
    if (p.act == 3) {
        float sq = 0.0f;
        for (int c = int(tid); c < k; c += 512) {
            const float v = load_any(x, ulong(c), p.in_dtype);
            sq = fma(v, v, sq);
        }
        rstd = precise::rsqrt(lowbit_block_sum(sq, red, nsg, sg, lane) / float(k) + p.act_eps);
    }

    const int n_groups = k / 256;
    float local_max = 0.0f;
    float scale = 0.0f;
    float scale_t = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (int g = int(sg); g < n_groups; g += int(nsg)) {
            float v[8];
            for (int j = 0; j < 8; ++j) {
                v[j] = lowbit_convrot_act(x, act_w, p, g * 256 + lowbit_e_of(lane, j), rstd);
            }
            lowbit_fht256_simd(v, lane);
            for (int j = 0; j < 8; ++j) {
                if (pass == 0) {
                    local_max = fmax(local_max, fabs(v[j]));
                } else {
                    const float scaled = lowbit_round(lowbit_round(v[j], p.in_dtype) / scale_t, p.in_dtype);
                    const float qv = fmin(127.0f, fmax(-128.0f, rint(scaled)));
                    qx[g * 256 + lowbit_e_of(lane, j)] = char(qv);
                }
            }
        }
        if (pass == 0) {
            const float amax = lowbit_block_max(local_max, red, nsg, sg, lane);
            scale = fmax(fmin(amax, lowbit_finite_max(p.in_dtype)) * (1.0f / 127.0f), 1.0e-30f);
            scale_t = lowbit_round(scale, p.in_dtype);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int k16 = k >> 4;
    for (int n0 = int(tg) * 16; n0 < p.n; n0 += int(ntg) * 16) {
        const int n = n0 + int(sg);
        if (n >= p.n) {
            continue;
        }
        device const char* w_row = weight + long(n) * k;
        int acc = 0;
        for (int i = int(lane); i < k16; i += 32) {
            for (int e = 0; e < 16; ++e) {
                acc += int(qx[i * 16 + e]) * int(w_row[i * 16 + e]);
            }
        }
        acc = lowbit_isum_down(acc);
        if (lane == 0) {
            const float ws = w_scales[p.scale_per_col != 0 ? n : 0];
            float value = float(acc) * scale * ws;
            if (p.has_bias != 0) {
                value += load_any(bias, ulong(n), p.out_dtype);
            }
            if (p.has_residual != 0) {
                const float linear = lowbit_round(value, p.out_dtype);
                value = load_any(residual, ulong(n), p.out_dtype) + 1.0f * linear;
            }
            store_any(out, ulong(n), p.out_dtype, value);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// launch_quantize_int8_rowwise_convrot64_kernel: the GEMV prologue above for every row
// ---------------------------------------------------------------------------------------------

struct LowbitConvrot64QuantParams {
    LowbitConvrotGemvParams g;  // k, act_eps, in_dtype and act are used
    ulong seed;
    int stochastic;
};

// One 512-thread threadgroup per row, with the same two-pass rotation, absmax, scale and codes as
// the fused GEMV prologue, so both paths quantize a row identically. Stochastic rounding adds
// pcg_hash noise rounded to the input type, as `convrot64_quantize_row` does.
[[kernel, max_total_threads_per_threadgroup(512)]] void
dk_quantize_int8_rowwise_convrot64(device const uchar* x [[buffer(0)]], device const uchar* act_w [[buffer(1)]],
                                   device char* q [[buffer(2)]], device float* scales [[buffer(3)]],
                                   constant LowbitConvrot64QuantParams& p [[buffer(4)]],
                                   uint row [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[33];
    const uint nsg = 16;
    const int k = p.g.k;
    const uint dt = p.g.in_dtype;
    const ulong width = (p.g.act == 2 || p.g.act == 4) ? 2ul : 1ul;
    device const uchar* xr = x + ulong(row) * ulong(k) * width * (dt == 0u ? 4ul : 2ul);
    const long row_off = long(row) * long(k);
    float rstd = 1.0f;
    if (p.g.act == 3) {
        float sq = 0.0f;
        for (int c = int(tid); c < k; c += 512) {
            const float v = load_any(xr, ulong(c), dt);
            sq = fma(v, v, sq);
        }
        rstd = precise::rsqrt(lowbit_block_sum(sq, red, nsg, sg, lane) / float(k) + p.g.act_eps);
    }

    const int n_groups = k / 256;
    float local_max = 0.0f;
    float scale_t = 0.0f;
    for (int pass = 0; pass < 2; ++pass) {
        for (int g = int(sg); g < n_groups; g += int(nsg)) {
            float v[8];
            for (int j = 0; j < 8; ++j) {
                v[j] = lowbit_convrot_act(xr, act_w, p.g, g * 256 + lowbit_e_of(lane, j), rstd);
            }
            lowbit_fht256_simd(v, lane);
            for (int j = 0; j < 8; ++j) {
                if (pass == 0) {
                    local_max = fmax(local_max, fabs(v[j]));
                    continue;
                }
                const long idx = row_off + g * 256 + lowbit_e_of(lane, j);
                const float scaled = lowbit_round(lowbit_round(v[j], dt) / scale_t, dt);
                float qv;
                if (p.stochastic != 0) {
                    const ulong key = ulong(idx) + p.seed;
                    const uint folded = uint(key) ^ uint(key >> 32);
                    const float noise = lowbit_round(float(lowbit_pcg_hash(folded) >> 8) * 0x1.0p-24f, dt);
                    qv = floor(lowbit_round(scaled + noise, dt));
                } else {
                    qv = rint(scaled);
                }
                q[idx] = char(fmin(127.0f, fmax(-128.0f, qv)));
            }
        }
        if (pass == 0) {
            const float amax = lowbit_block_max(local_max, red, nsg, sg, lane);
            const float scale = fmax(fmin(amax, lowbit_finite_max(dt)) * (1.0f / 127.0f), 1.0e-30f);
            scale_t = lowbit_round(scale, dt);
            if (tid == 0) {
                scales[row] = scale;
            }
        }
    }
}
