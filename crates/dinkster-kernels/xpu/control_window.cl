// Control-slot accumulation, AdaIN blending, bypass-LoRA lane scaling, N-D and AnimateDiff
// sliding-window gather / scatter-add / finalize, AnimateDiff motion-module layouts, 1D audio
// conv / Snake / upsample and audio / video packing (kernels.cu, implicit_conv.cu, quant4.cu).
// Element-wise kernels run one work-item per output; row reductions use one 256-item group.

// FP32 atomic add through compare-and-swap; window scatters overlap only where windows meet.
inline void atomic_add_f32(__global float* p, float v) {
    volatile __global uint* u = (volatile __global uint*)p;
    uint old = *u;
    uint assumed;
    do {
        assumed = old;
        old = atomic_cmpxchg(u, assumed, as_uint(as_float(assumed) + v));
    } while (old != assumed);
}

// Bilinear mask sample with align_corners=false and edge clamping (sample_mask_bilinear_align_false).
inline float sample_mask(const __global float* mask, int mf, int h_mask, int w_mask, int h_dst, int w_dst,
                         int yi, int xi) {
    const __global float* plane = mask + (long)mf * h_mask * w_mask;
    if (h_mask == h_dst && w_mask == w_dst) return plane[yi * w_mask + xi];
    float fy = ((float)yi + 0.5f) * ((float)h_mask / (float)h_dst) - 0.5f;
    float fx = ((float)xi + 0.5f) * ((float)w_mask / (float)w_dst) - 0.5f;
    int y0 = (int)floor(fy);
    int x0 = (int)floor(fx);
    float wy = fy - (float)y0;
    float wx = fx - (float)x0;
    int y1 = clamp(y0 + 1, 0, h_mask - 1);
    int x1 = clamp(x0 + 1, 0, w_mask - 1);
    y0 = clamp(y0, 0, h_mask - 1);
    x0 = clamp(x0, 0, w_mask - 1);
    float v00 = plane[y0 * w_mask + x0];
    float v01 = plane[y0 * w_mask + x1];
    float v10 = plane[y1 * w_mask + x0];
    float v11 = plane[y1 * w_mask + x1];
    float top = v00 + wx * (v01 - v00);
    float bot = v10 + wx * (v11 - v10);
    return top + wy * (bot - top);
}

// dst[lane, tok_offset + tok, ch] (+)= scale(lane, frame, pixel) * src[lane % src_b, tok, ch].
__kernel void accum_modulated_control_bf16(const __global ushort* src, long src_b_stride, __global ushort* dst,
                                           long dst_b_stride, long dst_tok_offset,
                                           const __global float* lane_frame_scales,
                                           const __global float* block_weights, int block_idx,
                                           float scalar_block_weight, const __global float* mask, int src_b, int f,
                                           int h_dst, int w_dst, int c, int mask_f, int h_mask, int w_mask,
                                           int accumulate, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long ch = idx % c;
    long rem = idx / c;
    long hw = (long)h_dst * w_dst;
    long fhw = (long)f * hw;
    long tok = rem % fhw;
    int lane = (int)(rem / fhw);
    int fi = (int)(tok / hw);
    int sp = (int)(tok - fi * hw);

    float sc = lane_frame_scales ? lane_frame_scales[(long)lane * f + fi] : 1.0f;
    sc *= block_weights ? block_weights[block_idx] : scalar_block_weight;
    if (mask && mask_f > 0 && h_mask > 0 && w_mask > 0) {
        int yi = sp / w_dst;
        int xi = sp - yi * w_dst;
        sc *= sample_mask(mask, fi % mask_f, h_mask, w_mask, h_dst, w_dst, yi, xi);
    }
    if (accumulate && sc == 0.0f) return;

    int s_lane = src_b <= 1 ? 0 : lane % src_b;
    long s_off = (long)s_lane * src_b_stride + tok * c + ch;
    long d_off = (long)lane * dst_b_stride + (dst_tok_offset + tok) * c + ch;
    float val = sc * ldb(src, s_off);
    if (accumulate) val += ldb(dst, d_off);
    stb(dst, d_off, val);
}

// Per (lane, channel) AdaIN: blends x toward the reference's channel mean / std over the tokens.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void adain_spatial_blend_bf16(__global ushort* x, long x_b_stride, const __global ushort* ref,
                                       long ref_b_stride, const __global float* lane_scales,
                                       const __global float* block_weights, int block_idx,
                                       float scalar_block_weight, const __global float* mask, int ref_b, int h_dst,
                                       int w_dst, int s_ref, int c, int h_mask, int w_mask, float eps) {
    int lane = get_group_id(0);
    int ch = get_group_id(1);
    int t = get_local_id(0);
    float alpha_base = lane_scales ? lane_scales[lane] : 1.0f;
    alpha_base *= block_weights ? block_weights[block_idx] : scalar_block_weight;
    // Uniform across the group, so the reductions below are reached by all or none of it.
    if (fabs(alpha_base) < 1e-8f) return;

    int s_x = h_dst * w_dst;
    int r_lane = ref_b <= 1 ? 0 : lane % ref_b;
    __global ushort* xb = x + (long)lane * x_b_stride + ch;
    const __global ushort* rb = ref + (long)r_lane * ref_b_stride + ch;

    float sum_x = 0.0f, sq_x = 0.0f, sum_r = 0.0f, sq_r = 0.0f;
    for (int s = t; s < s_x; s += 256) {
        float v = ldb(xb, (long)s * c);
        sum_x += v;
        sq_x += v * v;
    }
    for (int s = t; s < s_ref; s += 256) {
        float v = ldb(rb, (long)s * c);
        sum_r += v;
        sq_r += v * v;
    }
    sum_x = wg_sum(sum_x);
    sq_x = wg_sum(sq_x);
    sum_r = wg_sum(sum_r);
    sq_r = wg_sum(sq_r);
    float mu_x = sum_x / (float)s_x;
    float var_x = fmax(0.0f, sq_x / (float)s_x - mu_x * mu_x);
    float mu_r = sum_r / (float)s_ref;
    float var_r = fmax(0.0f, sq_r / (float)s_ref - mu_r * mu_r);
    float inv_std_x = rsqrt(var_x + eps);
    float std_r = sqrt(var_r + eps);

    for (int s = t; s < s_x; s += 256) {
        float a = alpha_base;
        if (mask && h_mask > 0 && w_mask > 0) {
            int yi = s / w_dst;
            int xi = s - yi * w_dst;
            a *= sample_mask(mask, 0, h_mask, w_mask, h_dst, w_dst, yi, xi);
        }
        float xv = ldb(xb, (long)s * c);
        float styled = (xv - mu_x) * inv_std_x * std_r + mu_r;
        stb(xb, (long)s * c, xv + a * (styled - xv));
    }
}

// mid[lane, s, r] *= hook_scales[lane, adapter_ids[r]] * mask[(lane,) s].
__kernel void scale_bypass_lora_lanes_bf16(__global ushort* mid, const __global float* hook_scales,
                                           const __global int* adapter_ids, const __global float* spatial_mask,
                                           int s_tokens, int rank_sum, int num_adapters, int mask_has_lane_dim,
                                           long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int r = (int)(idx % rank_sum);
    long ls = idx / rank_sum;
    int s = (int)(ls % s_tokens);
    int lane = (int)(ls / s_tokens);
    float sc = hook_scales[(long)lane * num_adapters + adapter_ids[r]];
    if (spatial_mask) sc *= spatial_mask[mask_has_lane_dim ? (long)lane * s_tokens + s : (long)s];
    stb(mid, idx, ldb(mid, idx) * sc);
}

// Decomposes a flat [outer, sub_t, mid_c, sub_h, sub_w] index.
#define WINDOW_COORDS(idx)                  \
    int wi = (int)((idx) % sub_w);          \
    long q1 = (idx) / sub_w;                \
    int hi = (int)(q1 % sub_h);             \
    long q2 = q1 / sub_h;                   \
    int mc = (int)(q2 % mid_c);             \
    long q3 = q2 / mid_c;                   \
    int ti = (int)(q3 % sub_t);             \
    long o = q3 / sub_t;                    \
    int ft = t_idxs ? t_idxs[ti] : ti;      \
    int fh = h_idxs ? h_idxs[hi] : hi;      \
    int fw = w_idxs ? w_idxs[wi] : wi;

// Copies elements bit for bit from the full [outer, full_t, mid_c, full_h, full_w] volume.
__kernel void window_gather_nd(const __global void* src, const __global int* t_idxs, const __global int* h_idxs,
                               const __global int* w_idxs, __global void* dst, int full_t, int mid_c, int full_h,
                               int full_w, int sub_t, int sub_h, int sub_w, int wide, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    WINDOW_COORDS(idx)
    long s = (((o * full_t + ft) * mid_c + mc) * full_h + fh) * full_w + fw;
    if (wide) {
        ((__global uint*)dst)[idx] = ((const __global uint*)src)[s];
    } else {
        ((__global ushort*)dst)[idx] = ((const __global ushort*)src)[s];
    }
}

// Adds each window element times its (t, h, w) weight into acc_val, and the weight into acc_w
// once per (t, h, w) position; rows before t_skip_front and after sub_t are skipped.
__kernel void window_scatter_add_nd_f32(const __global void* sub_src, const __global int* t_idxs,
                                        const __global int* h_idxs, const __global int* w_idxs,
                                        const __global float* t_weights, const __global float* h_weights,
                                        const __global float* w_weights, __global float* acc_val,
                                        __global float* acc_w, int full_t, int mid_c, int full_h, int full_w,
                                        int sub_t, int sub_t_raw, int t_skip_front, int sub_h, int sub_w, int code,
                                        long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    WINDOW_COORDS(idx)
    float wt = t_weights ? t_weights[ti] : 1.0f;
    float wh = h_weights ? h_weights[hi] : 1.0f;
    float ww = w_weights ? w_weights[wi] : 1.0f;
    float w_prod = (wt * wh) * ww;
    long s = (((o * sub_t_raw + ti + t_skip_front) * mid_c + mc) * sub_h + hi) * sub_w + wi;
    float val = ld(sub_src, s, code);
    long d = (((o * full_t + ft) * mid_c + mc) * full_h + fh) * full_w + fw;
    atomic_add_f32(acc_val + d, val * w_prod);
    if (o == 0 && mc == 0) atomic_add_f32(acc_w + ((long)ft * full_h + fh) * full_w + fw, w_prod);
}

__kernel void window_finalize_nd(const __global float* acc_val, const __global float* acc_w, __global void* dst,
                                 int full_t, int mid_c, int full_h, int full_w, int code, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int fw = (int)(idx % full_w);
    long q1 = idx / full_w;
    int fh = (int)(q1 % full_h);
    int ft = (int)((q1 / full_h / mid_c) % full_t);
    float denom = acc_w[((long)ft * full_h + fh) * full_w + fw];
    st(dst, idx, code, denom > 0.0f ? acc_val[idx] / denom : 0.0f);
}

// (B*F, S, C) -> (B*S, F, C), adding pe[f, c] for frames below pe_len.
__kernel void ad_bfsc_to_bsfc_pe_bf16(const __global ushort* src, const __global float* pe, __global ushort* dst,
                                      int f, int s, int c, int pe_len, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long ch = idx % c;
    long r1 = idx / c;
    int fr = (int)(r1 % f);
    long r2 = r1 / f;
    long sp = r2 % s;
    long b = r2 / s;
    float v = ldb(src, ((b * f + fr) * s + sp) * c + ch);
    if (pe && fr < pe_len) v += pe[(long)fr * c + ch];
    stb(dst, idx, v);
}

// (B*S, F, C) -> (B*F, S, C), stored (add == 0) or added onto dst in BF16 (add != 0).
__kernel void ad_bsfc_to_bfsc_bf16(const __global ushort* src, __global ushort* dst, int f, int s, int c, int add,
                                   long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long ch = idx % c;
    long r1 = idx / c;
    long sp = r1 % s;
    long r2 = r1 / s;
    long fr = r2 % f;
    long b = r2 / f;
    long si = ((b * s + sp) * f + fr) * c + ch;
    if (add) {
        stb(dst, idx, ldb(dst, idx) + ldb(src, si));
    } else {
        dst[idx] = src[si];
    }
}

// One group per (B*F, S) row: LayerNorm over C, optional bias and pe, written to the (B*S, F) row.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void ad_ln_bfsc_to_bsfc_pe_bf16(const __global ushort* src, const __global ushort* ln_w,
                                         const __global ushort* ln_b, const __global float* pe,
                                         __global ushort* dst, int f, int s, int c, int pe_len, float eps) {
    long row = get_group_id(0);
    int t = get_local_id(0);
    long sp = row % s;
    long bf = row / s;
    int fr = (int)(bf % f);
    long b = bf / f;
    const __global ushort* in_row = src + row * c;
    __global ushort* out_row = dst + ((b * s + sp) * f + fr) * c;
    const __global float* pe_row = (pe && fr < pe_len) ? pe + (long)fr * c : 0;

    float sum = 0.0f, sq = 0.0f;
    for (int i = t; i < c; i += 256) {
        float v = ldb(in_row, i);
        sum += v;
        sq += v * v;
    }
    float mean = wg_sum(sum) / (float)c;
    float var = wg_sum(sq) / (float)c - mean * mean;
    float inv_std = rsqrt(fmax(var, 0.0f) + eps);
    for (int i = t; i < c; i += 256) {
        float y = (ldb(in_row, i) - mean) * inv_std * (ln_w ? ldb(ln_w, i) : 1.0f);
        if (ln_b) y += ldb(ln_b, i);
        if (pe_row) y += pe_row[i];
        stb(out_row, i, y);
    }
}

__kernel void ad_gather_window_bf16(const __global ushort* src, const __global int* sub_idxs, __global ushort* dst,
                                    int full_f, int sub_f, long s_c, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long sc = idx % s_c;
    long rem = idx / s_c;
    int sf = (int)(rem % sub_f);
    long b = rem / sub_f;
    dst[idx] = src[(b * full_f + sub_idxs[sf]) * s_c + sc];
}

__kernel void ad_scatter_add_window_f32(const __global ushort* sub, const __global int* sub_idxs,
                                        const __global float* weights, __global float* acc_val,
                                        __global float* acc_w, int full_f, int sub_f, long s_c, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long sc = idx % s_c;
    long rem = idx / s_c;
    int sf = (int)(rem % sub_f);
    long b = rem / sub_f;
    int ff = sub_idxs[sf];
    float w = weights[sf];
    atomic_add_f32(acc_val + (b * full_f + ff) * s_c + sc, ldb(sub, idx) * w);
    if (b == 0 && sc == 0) atomic_add_f32(acc_w + ff, w);
}

__kernel void ad_finalize_window_bf16(const __global float* acc_val, const __global float* acc_w,
                                      __global ushort* dst, int full_f, long s_c, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int ff = (int)((idx / s_c) % full_f);
    stb(dst, idx, acc_val[idx] / fmax(acc_w[ff], 1e-12f));
}

// x [B, Cin, Lin], weight [Cout, Cin/groups, K] -> out [B, Cout, Lout]; pad_mode 1 replicates edges.
__kernel void conv1d_f32(const __global float* x, const __global float* weight, const __global float* bias,
                         __global float* out, int cin, int lin, int cout, int lout, int k, int stride, int pad_left,
                         int dilation, int groups, int pad_mode, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int l_out = (int)(idx % lout);
    long tmp = idx / lout;
    int c_out = (int)(tmp % cout);
    long b = tmp / cout;
    int cin_per_g = cin / groups;
    int cin_start = c_out / (cout / groups) * cin_per_g;
    float sum = bias ? bias[c_out] : 0.0f;
    const __global float* w_ptr = weight + (long)c_out * cin_per_g * k;
    const __global float* x_b = x + b * cin * lin;
    for (int ci = 0; ci < cin_per_g; ++ci) {
        const __global float* x_c = x_b + (long)(cin_start + ci) * lin;
        const __global float* w_c = w_ptr + (long)ci * k;
        for (int kk = 0; kk < k; ++kk) {
            int l_in = l_out * stride - pad_left + kk * dilation;
            float xv = 0.0f;
            if (l_in >= 0 && l_in < lin) {
                xv = x_c[l_in];
            } else if (pad_mode == 1) {
                xv = x_c[clamp(l_in, 0, lin - 1)];
            }
            sum = fma(xv, w_c[kk], sum);
        }
    }
    out[idx] = sum;
}

// x [B, Cin, Lin], weight [Cin, Cout/groups, K] -> out [B, Cout, Lout] cropped by pad, times scale_mul.
__kernel void conv_transpose1d_f32(const __global float* x, const __global float* weight,
                                   const __global float* bias, __global float* out, int cin, int lin, int cout,
                                   int lout, int k, int stride, int pad, int groups, float scale_mul, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int l_out = (int)(idx % lout);
    long tmp = idx / lout;
    int c_out = (int)(tmp % cout);
    long b = tmp / cout;
    int cin_per_g = cin / groups;
    int cout_per_g = cout / groups;
    int c_out_local = c_out % cout_per_g;
    int cin_start = c_out / cout_per_g * cin_per_g;
    float sum = bias ? bias[c_out] : 0.0f;
    const __global float* x_b = x + b * cin * lin;
    int t_shifted = l_out + pad;
    for (int kk = 0; kk < k; ++kk) {
        int diff = t_shifted - kk;
        if (diff < 0 || diff % stride != 0) continue;
        int l_in = diff / stride;
        if (l_in >= lin) continue;
        for (int ci = 0; ci < cin_per_g; ++ci) {
            long cin_idx = cin_start + ci;
            float wv = weight[(cin_idx * cout_per_g + c_out_local) * k + kk];
            sum = fma(x_b[cin_idx * lin + l_in], wv, sum);
        }
    }
    out[idx] = sum * scale_mul;
}

// out = x + sin^2(a x) / (b + 1e-9), with a = exp(alpha), b = exp(beta) when is_log.
__kernel void snake_f32(const __global float* x, const __global float* alpha, const __global float* beta,
                        __global float* out, int c, int l, int is_log, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int ch = (int)((idx / l) % c);
    float a = is_log ? exp(alpha[ch]) : alpha[ch];
    float bv = is_log ? exp(beta[ch]) : beta[ch];
    float xv = x[idx];
    float s = sin(a * xv);
    out[idx] = xv + (s * s) / (bv + 1e-9f);
}

// Replicate pad (5, 5), depthwise transposed conv with stride 2 and a 12-tap filter, times 2,
// cropped [15:-15], so out has 2 * Lin samples per row.
__kernel void upsample1d_kaiser2x12_f32(const __global float* x, const __global float* filter12,
                                        __global float* out, int lin, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    int lout = 2 * lin;
    int y_i = (int)(idx % lout);
    const __global float* x_bc = x + (idx / lout) * lin;
    int full_t = y_i + 15;
    float sum = 0.0f;
    for (int kk = full_t & 1; kk < 12; kk += 2) {
        int m = (full_t - kk) >> 1;
        sum = fma(x_bc[clamp(m - 5, 0, lin - 1)], filter12[kk], sum);
    }
    out[idx] = sum * 2.0f;
}

// [8, aud_t, 16] -> [aud_t, 128] BF16 and back.
__kernel void ltx_audio_patchify_to_bf16(const __global void* src, __global ushort* dst, long aud_t, int code) {
    long idx = get_global_id(0);
    if (idx >= aud_t * 128) return;
    long t = idx / 128;
    long cf = idx % 128;
    stb(dst, idx, ld(src, ((cf / 16) * aud_t + t) * 16 + cf % 16, code));
}

__kernel void ltx_audio_unpatchify_from_bf16(const __global ushort* src, __global void* dst, long aud_t, int code) {
    long idx = get_global_id(0);
    if (idx >= aud_t * 128) return;
    long t = idx / 128;
    long cf = idx % 128;
    st(dst, ((cf / 16) * aud_t + t) * 16 + cf % 16, code, ldb(src, idx));
}

// [24, T, H, W] -> [T * ceil(H/2) * ceil(W/2), 96] FP32 2x2 patches, zero past the edges.
__kernel void h3_patchify_video_to_f32(const __global void* src, __global float* dst, int vid_t, int orig_h,
                                       int orig_w, int hp, int wp, int code, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long r = idx / 96;
    int col = (int)(idx % 96);
    int w = (int)(r % wp);
    int h = (int)((r / wp) % hp);
    long t = r / ((long)hp * wp);
    int yh = 2 * h + ((col >> 1) & 1);
    int xw = 2 * w + (col & 1);
    float v = 0.0f;
    if (yh < orig_h && xw < orig_w) v = ld(src, (((long)(col >> 2) * vid_t + t) * orig_h + yh) * orig_w + xw, code);
    dst[idx] = v;
}

// Inverse of h3_patchify_video_to_f32 with negation.
__kernel void h3_unpatchify_neg_video_from_f32(const __global float* src, __global void* dst, int vid_t,
                                               int orig_h, int orig_w, int hp, int wp, int code, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long plane_hw = (long)orig_h * orig_w;
    long plane_thw = (long)vid_t * plane_hw;
    int xw = (int)(idx % orig_w);
    int yh = (int)((idx / orig_w) % orig_h);
    long t = (idx / plane_hw) % vid_t;
    int c = (int)(idx / plane_thw);
    long r = (t * hp + (yh >> 1)) * wp + (xw >> 1);
    int col = (c * 2 + (yh & 1)) * 2 + (xw & 1);
    st(dst, idx, code, -src[r * 96 + col]);
}

// [32, 2, T] (channel-major) -> [2 * T, 32] FP32.
__kernel void h3_pack_audio_to_f32(const __global void* src, __global float* dst, int aud_t, int code, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long r = idx >> 5;
    long c = idx & 31;
    long ch = r / aud_t;
    long t = r % aud_t;
    dst[idx] = ld(src, (c * 2 + ch) * aud_t + t, code);
}

__kernel void h3_unpack_neg_audio_from_f32(const __global float* src, __global void* dst, int aud_t, int code,
                                           long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long t = idx % aud_t;
    long ch = (idx / aud_t) & 1;
    long c = idx / (2 * (long)aud_t);
    st(dst, idx, code, -src[(ch * aud_t + t) * 32 + c]);
}

// out[r, d] = sum over k < min(pdd_steps, 8) of w_k * raw[r, k, d].
__kernel void pdd_head_combine_f32(const __global float* raw, __global float* out, int pdd_steps, int patch_dim,
                                   float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7,
                                   long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long r = idx / patch_dim;
    long d = idx - r * patch_dim;
    const __global float* row = raw + r * pdd_steps * patch_dim + d;
    float w[8] = {w0, w1, w2, w3, w4, w5, w6, w7};
    float acc = 0.0f;
    for (int k = 0; k < pdd_steps && k < 8; ++k) acc += w[k] * row[(long)k * patch_dim];
    out[idx] = acc;
}
