// Elementwise activations, residual updates, strided copies and transposes (kernels.cu and
// vae3d_dit_te.cu). One work-item per output element unless noted. Where the CUDA source writes
// `a + b * c` in FP32, nvcc contracts it to one fused multiply-add, so these kernels call fma()
// explicitly to round the same way.

inline float quick_gelu_f(float v) { return v / (1.0f + exp(-1.702f * v)); }

// 0 = GELU (erf), 1 = quick GELU, 2 = GELU (tanh), otherwise ReLU (x > 0 ? x : 0, so NaN -> 0).
inline float act_f(float v, int mode) {
    if (mode == 0) return gelu_erf_f(v);
    if (mode == 1) return quick_gelu_f(v);
    if (mode == 2) return gelu_tanh_f(v);
    return v > 0.0f ? v : 0.0f;
}

// y = act(x) over BF16 (relu, gelu_exact, quick_gelu) or FP32 (vision activations).
__kernel void act_any(const __global void* x, __global void* y, long n, int mode, int code) {
    long i = get_global_id(0);
    if (i < n) st(y, i, code, act_f(ld(x, i, code), mode));
}

__kernel void clamp_scale_f32(__global float* x, float scale, float lo, float hi, long n) {
    long i = get_global_id(0);
    if (i < n) x[i] = fmin(hi, fmax(lo, x[i] * scale));
}

__kernel void negate_any(__global void* x, long n, int code) {
    long i = get_global_id(0);
    if (i < n) st(x, i, code, -ld(x, i, code));
}

// dst += scale * src
__kernel void scaled_add_bf16(__global ushort* dst, const __global ushort* src, float scale, long n) {
    long i = get_global_id(0);
    if (i < n) stb(dst, i, fma(scale, ldb(src, i), ldb(dst, i)));
}

// src [rows, cols] -> dst [cols, rows] through a 16x16 local tile, so reads and writes are both
// contiguous along the work-group's first dimension.
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void transpose_any(const __global void* src, __global void* dst, long rows, long cols,
                            int src_code, int dst_code) {
    __local float tile[16][17];
    int tx = get_local_id(0);
    int ty = get_local_id(1);
    long c0 = (long)get_group_id(0) * 16;
    long r0 = (long)get_group_id(1) * 16;
    long r = r0 + ty;
    long c = c0 + tx;
    if (r < rows && c < cols) tile[ty][tx] = ld(src, r * cols + c, src_code);
    barrier(CLK_LOCAL_MEM_FENCE);
    long orow = c0 + ty;
    long ocol = r0 + tx;
    if (orow < cols && ocol < rows) st(dst, orow * rows + ocol, dst_code, tile[tx][ty]);
}

// x[m, d] = x + gate_row[d] * branch
__kernel void uniform_gated_residual_bf16(__global ushort* x, const __global ushort* branch,
                                          const __global ushort* gate_row, long rows, long dim) {
    long i = get_global_id(0);
    if (i >= rows * dim) return;
    stb(x, i, fma(ldb(gate_row, i % dim), ldb(branch, i), ldb(x, i)));
}

// x[m, d] = x + gate_table[seg_ids[m], d] * branch
__kernel void gated_residual_segmented_bf16(__global ushort* x, const __global ushort* branch,
                                            const __global float* gate_table,
                                            const __global int* seg_ids, long rows, long dim) {
    long i = get_global_id(0);
    if (i >= rows * dim) return;
    long m = i / dim;
    long d = i % dim;
    float g = gate_table[(long)seg_ids[m] * dim + d];
    stb(x, i, fma(g, ldb(branch, i), ldb(x, i)));
}

// x[m, d] = x + scale[d] * branch, FP16
__kernel void scaled_residual_f16(__global ushort* x, const __global ushort* branch,
                                  const __global float* scale, long rows, long dim) {
    long i = get_global_id(0);
    if (i >= rows * dim) return;
    float v = fma(scale[i % dim], f16_to_f32(branch[i]), f16_to_f32(x[i]));
    x[i] = f32_to_f16(v);
}

// out = bf16(bf16(x * (1 + bf16(scale))) + bf16(shift)) with the tables indexed by seg_ids[m]
// (segment 0 when seg_ids is null).
__kernel void scale_shift_segmented_bf16(const __global ushort* x, const __global float* shift_table,
                                         const __global float* scale_table,
                                         const __global int* seg_ids, __global ushort* out,
                                         long rows, long dim) {
    long i = get_global_id(0);
    if (i >= rows * dim) return;
    long m = i / dim;
    long d = i % dim;
    long t = (long)(seg_ids ? seg_ids[m] : 0) * dim + d;
    float sc = round_to(scale_table[t], DK_BF16);
    float sh = round_to(shift_table[t], DK_BF16);
    float m1 = round_to(ldb(x, i) * (1.0f + sc), DK_BF16);
    stb(out, i, m1 + sh);
}

// y[r, c] = y + bias[c] (if bias) then fma(resid_scale, resid, .) (if resid)
__kernel void bias_add_residual_bf16(__global ushort* y, const __global float* bias,
                                     const __global ushort* resid, long rows, long cols,
                                     float resid_scale) {
    long i = get_global_id(0);
    if (i >= rows * cols) return;
    float v = ldb(y, i);
    if (bias) v += bias[i % cols];
    if (resid) v = fma(resid_scale, ldb(resid, i), v);
    stb(y, i, v);
}

// Flux single-block MLP activation from a strided source row into a strided destination row:
// act_type 1 = silu(x1) * x2, 2 = silu(x2) * x1, otherwise gelu_tanh(x1), where x1 is column c
// and x2 is column c + hidden.
__kernel void flux_mlp_act_strided_bf16(const __global ushort* src, long src_row_stride,
                                        __global ushort* dst, long dst_row_stride, long rows,
                                        long hidden, int act_type) {
    long i = get_global_id(0);
    if (i >= rows * hidden) return;
    long r = i / hidden;
    long c = i - r * hidden;
    const __global ushort* s_row = src + r * src_row_stride;
    float x1 = ldb(s_row, c);
    float y;
    if (act_type == 1) {
        y = silu_f(x1) * ldb(s_row, c + hidden);
    } else if (act_type == 2) {
        y = silu_f(ldb(s_row, c + hidden)) * x1;
    } else {
        y = gelu_tanh_f(x1);
    }
    stb(dst, r * dst_row_stride + c, y);
}

// Gated activations over rows of [a | b] with `dim` columns per half:
// out[r, c] = act(p[r, c]) * p[r, dim + c], act by mode 0 = gelu_tanh, 1 = gelu_erf, otherwise
// relu as fmax(a, 0) (dk_geglu_split_bf16). dk_geglu_bf16 applies gelu_erf to the second half
// instead (x * gelu(gate)), selected by gate_second.
__kernel void geglu_bf16(const __global ushort* proj, __global ushort* out, long rows, long dim,
                         int act_mode, int gate_second) {
    long i = get_global_id(0);
    if (i >= rows * dim) return;
    long r = i / dim;
    long c = i - r * dim;
    const __global ushort* row = proj + r * 2 * dim;
    float a = ldb(row, c);
    float b = ldb(row, dim + c);
    if (gate_second) {
        float t = a;
        a = b;
        b = t;
    }
    float act_a;
    if (act_mode == 0) {
        act_a = gelu_tanh_f(a);
    } else if (act_mode == 1) {
        act_a = gelu_erf_f(a);
    } else {
        act_a = fmax(a, 0.0f);
    }
    stb(out, i, act_a * b);
}

// dst[b, s, c] = src[b, s, c] with independent batch and sequence strides (raw BF16 copy).
__kernel void copy_2d_strided_bf16(const __global ushort* src, long src_b_stride, long src_s_stride,
                                   __global ushort* dst, long dst_b_stride, long dst_s_stride,
                                   long s_count, long cols, long total) {
    long i = get_global_id(0);
    if (i >= total) return;
    long c = i % cols;
    long row = i / cols;
    long b = row / s_count;
    long s = row - b * s_count;
    dst[b * dst_b_stride + s * dst_s_stride + c] = src[b * src_b_stride + s * src_s_stride + c];
}

// [rows, c_a] ++ [rows, c_b] -> [rows, c_a + c_b] (raw BF16 copy).
__kernel void concat_last_dim_bf16(const __global ushort* a, long c_a, const __global ushort* b,
                                   long c_b, __global ushort* out, long rows) {
    long i = get_global_id(0);
    long c_tot = c_a + c_b;
    if (i >= rows * c_tot) return;
    long r = i / c_tot;
    long c = i - r * c_tot;
    out[i] = c < c_a ? a[r * c_a + c] : b[r * c_b + (c - c_a)];
}

// Zeroes x[b, s, :] for s >= valid_lens[b].
__kernel void zero_masked_tail_bf16(__global ushort* x, const __global int* valid_lens, long s_len,
                                    long dim, long total) {
    long i = get_global_id(0);
    if (i >= total) return;
    long row = i / dim;
    long bi = row / s_len;
    long si = row % s_len;
    if (si >= valid_lens[bi]) x[i] = 0;
}
