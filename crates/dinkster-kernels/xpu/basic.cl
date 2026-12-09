// Casts, activations, residual adds and row norms (kernels.cu: cast_kernel, silu_kernel,
// gelu_tanh_kernel, swiglu_kernel, add_inplace_kernel, scale_bf16_kernel, rms_norm_kernel,
// layer_norm_kernel). One work-item per element; norms use one 256-item group per row.

__kernel void cast_any(const __global void* src, __global void* dst, long n, int src_code, int dst_code) {
    long i = get_global_id(0);
    if (i < n) st(dst, i, dst_code, ld(src, i, src_code));
}

__kernel void silu_any(const __global void* x, __global void* y, long n, int code) {
    long i = get_global_id(0);
    if (i < n) st(y, i, code, silu_f(ld(x, i, code)));
}

__kernel void gelu_tanh_any(const __global void* x, __global void* y, long n, int code) {
    long i = get_global_id(0);
    if (i < n) st(y, i, code, gelu_tanh_f(ld(x, i, code)));
}

__kernel void swiglu_any(const __global void* x, __global void* out, long rows, long half_dim, int code) {
    long i = get_global_id(0);
    if (i >= rows * half_dim) return;
    long r = i / half_dim;
    long c = i % half_dim;
    float gate = ld(x, r * 2 * half_dim + c, code);
    float up = ld(x, r * 2 * half_dim + half_dim + c, code);
    st(out, i, code, silu_f(gate) * up);
}

__kernel void add_inplace_any(__global void* dst, const __global void* src, long n, int code) {
    long i = get_global_id(0);
    if (i < n) st(dst, i, code, ld(dst, i, code) + ld(src, i, code));
}

__kernel void scale_any(__global void* x, float scale, long n, int code) {
    long i = get_global_id(0);
    if (i < n) st(x, i, code, ld(x, i, code) * scale);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void rms_norm_any(const __global void* x, const __global void* w, __global void* out, long dim,
                           float eps, int add_one, int code) {
    long base = (long)get_group_id(0) * dim;
    int t = get_local_id(0);
    float sum_sq = 0.0f;
    for (long d = t; d < dim; d += 256) {
        float v = ld(x, base + d, code);
        sum_sq = fma(v, v, sum_sq);
    }
    float inv_rms = rsqrt(wg_sum(sum_sq) / (float)dim + eps);
    for (long d = t; d < dim; d += 256) {
        float wv = w ? ld(w, d, code) : 1.0f;
        if (add_one) wv += 1.0f;
        float normed = ld(x, base + d, code) * inv_rms;
        st(out, base + d, code, normed * wv);
    }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void layer_norm_any(const __global void* x, const __global void* w, const __global void* b,
                             __global void* out, long dim, float eps, int code) {
    long base = (long)get_group_id(0) * dim;
    int t = get_local_id(0);
    float sum = 0.0f;
    for (long d = t; d < dim; d += 256) sum += ld(x, base + d, code);
    float mean = wg_sum(sum) / (float)dim;
    float var_sum = 0.0f;
    for (long d = t; d < dim; d += 256) {
        float diff = ld(x, base + d, code) - mean;
        var_sum = fma(diff, diff, var_sum);
    }
    float inv_std = rsqrt(wg_sum(var_sum) / (float)dim + eps);
    for (long d = t; d < dim; d += 256) {
        float n = (ld(x, base + d, code) - mean) * inv_std;
        float wv = w ? ld(w, d, code) : 1.0f;
        float bv = b ? ld(b, d, code) : 0.0f;
        st(out, base + d, code, n * wv + bv);
    }
}
