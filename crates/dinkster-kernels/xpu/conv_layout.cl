// Convolutions, im2col, layout conversions, patchify and resampling for the UNet / VAE / Wan
// paths (kernels.cu, vae3d_dit_te.cu, implicit_conv.cu). Element-wise kernels use one
// work-item per output element; the implicit-GEMM convolution uses 64 x 64 output tiles.

// out[r, h, d] *= round_bf16(2 * sigmoid(gate_logits[r, h]))
__kernel void apply_head_sigmoid_gate(__global ushort* out, const __global ushort* gate_logits, long rows,
                                      int heads, int head_dim) {
    long idx = get_global_id(0);
    long inner = (long)heads * head_dim;
    if (idx >= rows * inner) return;
    long r = idx / inner;
    int h = (int)((idx % inner) / head_dim);
    float gl = ldb(gate_logits, r * heads + h);
    float gate = round_to(2.0f / (1.0f + exp(-gl)), DK_BF16);
    stb(out, idx, ldb(out, idx) * gate);
}

// Direct 3D convolution over NCTHW with weight [Cout, Cin, Kt, Kh, Kw]; spatial taps outside the
// input are skipped (zero pad) or mirrored (reflect_spatial), temporal taps outside are skipped.
__kernel void conv3d_direct(const __global void* x, const __global void* weight, const __global void* bias,
                            __global void* out, int B, int Cin, int Tin, int Hin, int Win, int Cout, int Tout,
                            int Hout, int Wout, int Kt, int Kh, int Kw, int s_t, int sh, int sw, int front_pad_t,
                            int pad_h_top, int pad_w_left, int reflect_spatial, int code) {
    long idx = get_global_id(0);
    long total = (long)B * Cout * Tout * Hout * Wout;
    if (idx >= total) return;
    int wo = (int)(idx % Wout);
    long t1 = idx / Wout;
    int ho = (int)(t1 % Hout);
    long t2 = t1 / Hout;
    int to = (int)(t2 % Tout);
    long t3 = t2 / Tout;
    int co = (int)(t3 % Cout);
    int b = (int)(t3 / Cout);

    float sum = bias ? ld(bias, co, code) : 0.0f;
    long w_co = (long)co * Cin * Kt * Kh * Kw;
    long x_b = (long)b * Cin * Tin * Hin * Win;
    for (int ci = 0; ci < Cin; ++ci) {
        long x_c = x_b + (long)ci * Tin * Hin * Win;
        long w_c = w_co + (long)ci * Kt * Kh * Kw;
        for (int kt = 0; kt < Kt; ++kt) {
            int ti = to * s_t - front_pad_t + kt;
            if (ti < 0 || ti >= Tin) continue;
            for (int kh = 0; kh < Kh; ++kh) {
                int hi = ho * sh - pad_h_top + kh;
                if (reflect_spatial) {
                    if (hi < 0) hi = -hi;
                    if (hi >= Hin) hi = 2 * Hin - 2 - hi;
                } else if (hi < 0 || hi >= Hin) {
                    continue;
                }
                for (int kw = 0; kw < Kw; ++kw) {
                    int wi = wo * sw - pad_w_left + kw;
                    if (reflect_spatial) {
                        if (wi < 0) wi = -wi;
                        if (wi >= Win) wi = 2 * Win - 2 - wi;
                    } else if (wi < 0 || wi >= Win) {
                        continue;
                    }
                    float xv = ld(x, x_c + ((long)ti * Hin + hi) * Win + wi, code);
                    float wv = ld(weight, w_c + (kt * Kh + kh) * Kw + kw, code);
                    sum = fma(xv, wv, sum);
                }
            }
        }
    }
    st(out, idx, code, sum);
}

// NCHW (any element type) -> NHWC BF16, one item per destination element.
__kernel void nchw_to_nhwc(const __global void* src, __global ushort* dst, int n, int c, int hw, int code) {
    long idx = get_global_id(0);
    if (idx >= (long)n * hw * c) return;
    int ch = (int)(idx % c);
    long rem = idx / c;
    int sp = (int)(rem % hw);
    int b = (int)(rem / hw);
    stb(dst, idx, ld(src, ((long)b * c + ch) * hw + sp, code));
}

// NHWC BF16 -> NCHW (any element type), one item per destination element.
__kernel void nhwc_to_nchw(const __global ushort* src, __global void* dst, int n, int c, int hw, int code) {
    long idx = get_global_id(0);
    if (idx >= (long)n * c * hw) return;
    int sp = (int)(idx % hw);
    long rem = idx / hw;
    int ch = (int)(rem % c);
    int b = (int)(rem / c);
    st(dst, idx, code, ldb(src, ((long)b * hw + sp) * c + ch));
}

// Causal 3D im2col slice over NTHWC BF16. The temporal sequence of batch item b is
// [zeros(t_pad_zeros), cache(t_cache), x(t_x)]; rows row_offset .. row_offset + row_count of the
// [B * t_out * h_out * w_out, kt * kh * kw * c_in] column matrix (c_in innermost) are written to
// col starting at its row 0. The 2D NHWC im2col is the case t_x = t_out = kt = st = 1.
__kernel void causal_im2col_3d(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache,
                               __global ushort* col, long row_offset, long row_count, int t_pad_zeros, int h_in,
                               int w_in, int c_in, int t_out, int h_out, int w_out, int kt, int kh, int kw,
                               int s_t, int sh, int sw, int pad_h_top, int pad_w_left) {
    int k_col = kt * kh * kw * c_in;
    long idx = get_global_id(0);
    if (idx >= row_count * (long)k_col) return;
    int cl = (int)(idx % k_col);
    long out_row = row_offset + idx / k_col;

    int ci = cl % c_in;
    int k_rem1 = cl / c_in;
    int kwi = k_rem1 % kw;
    int k_rem2 = k_rem1 / kw;
    int khi = k_rem2 % kh;
    int kti = k_rem2 / kh;

    int ow = (int)(out_row % w_out);
    long r1 = out_row / w_out;
    int oh = (int)(r1 % h_out);
    long r2 = r1 / h_out;
    int ot = (int)(r2 % t_out);
    int b = (int)(r2 / t_out);

    int ih = oh * sh - pad_h_top + khi;
    int iw = ow * sw - pad_w_left + kwi;
    int it_virt = ot * s_t + kti;

    ushort val = 0;
    if (ih >= 0 && ih < h_in && iw >= 0 && iw < w_in && it_virt >= t_pad_zeros) {
        int it_after_pad = it_virt - t_pad_zeros;
        long hw_c = (long)h_in * w_in * c_in;
        long spatial_c = ((long)ih * w_in + iw) * c_in + ci;
        if (it_after_pad < t_cache && cache) {
            val = cache[((long)b * t_cache + it_after_pad) * hw_c + spatial_c];
        } else {
            int it_x = it_after_pad - t_cache;
            if (it_x >= 0 && it_x < t_x) val = x[((long)b * t_x + it_x) * hw_c + spatial_c];
        }
    }
    col[idx] = val;
}

// Broadcasts embedding [n_emb, C] (h += emb) or [n_emb, 2C] (h = silu(h * (1 + scale) + shift))
// into NHWC [n, hw, c] in place.
__kernel void add_emb_nhwc(__global ushort* h, const __global ushort* emb, int n, int n_emb, int hw, int c,
                           int is_scale_shift) {
    long idx = get_global_id(0);
    if (idx >= (long)n * hw * c) return;
    int ch = (int)(idx % c);
    int b = (int)((idx / c) / hw);
    int eb = (n_emb <= 1) ? 0 : ((n_emb == n) ? b : ((b * n_emb) / n));
    float hv = ldb(h, idx);
    if (is_scale_shift != 0) {
        float sc = ldb(emb, (long)eb * (2 * c) + ch);
        float sh = ldb(emb, (long)eb * (2 * c) + c + ch);
        stb(h, idx, silu_f(fma(hv, 1.0f + sc, sh)));
    } else {
        stb(h, idx, hv + ldb(emb, (long)eb * c + ch));
    }
}

// NHWC [n, h, w, c] -> [n, 2h, 2w, c] nearest-neighbor upsample.
__kernel void upsample2x_nearest_nhwc(const __global ushort* src, __global ushort* dst, int n, int h_in,
                                      int w_in, int c) {
    long idx = get_global_id(0);
    int h_out = h_in * 2;
    int w_out = w_in * 2;
    if (idx >= (long)n * h_out * w_out * c) return;
    int ch = (int)(idx % c);
    long rem1 = idx / c;
    int ow = (int)(rem1 % w_out);
    long rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);
    dst[idx] = src[(((long)b * h_in + (oh >> 1)) * w_in + (ow >> 1)) * c + ch];
}

// NHWC [n, h, w, c] -> [n, h/2, w/2, c] 2x2 average pool.
__kernel void avgpool2x_nhwc(const __global ushort* src, __global ushort* dst, int n, int h_in, int w_in,
                             int c) {
    long idx = get_global_id(0);
    int h_out = h_in >> 1;
    int w_out = w_in >> 1;
    if (idx >= (long)n * h_out * w_out * c) return;
    int ch = (int)(idx % c);
    long rem1 = idx / c;
    int ow = (int)(rem1 % w_out);
    long rem2 = rem1 / w_out;
    int oh = (int)(rem2 % h_out);
    int b = (int)(rem2 / h_out);
    int ih = oh << 1;
    int iw = ow << 1;
    float s00 = ldb(src, (((long)b * h_in + ih) * w_in + iw) * c + ch);
    float s01 = ldb(src, (((long)b * h_in + ih) * w_in + (iw + 1)) * c + ch);
    float s10 = ldb(src, (((long)b * h_in + (ih + 1)) * w_in + iw) * c + ch);
    float s11 = ldb(src, (((long)b * h_in + (ih + 1)) * w_in + (iw + 1)) * c + ch);
    stb(dst, idx, 0.25f * ((s00 + s01) + (s10 + s11)));
}

// [B, C, F, H, W] -> [B, F_p * H_p * W_p, C * pt * ph * pw] BF16 tokens. Features are
// (c, qt, qh, qw) ordered, or (qt, qh, qw, c) when c_innermost; out-of-range positions wrap.
__kernel void patchify_3d(const __global void* src, __global ushort* dst, int b_count, int c_in, int f_in,
                          int h_in, int w_in, int f_p, int h_p, int w_p, int pt, int ph, int pw,
                          int c_innermost, int code) {
    long idx = get_global_id(0);
    int patch_vol = pt * ph * pw;
    int feat_dim = c_in * patch_vol;
    int num_tok = f_p * h_p * w_p;
    if (idx >= (long)b_count * num_tok * feat_dim) return;
    int feat = (int)(idx % feat_dim);
    long rem1 = idx / feat_dim;
    int tok = (int)(rem1 % num_tok);
    int b = (int)(rem1 / num_tok);

    int c, pv;
    if (c_innermost != 0) {
        c = feat % c_in;
        pv = feat / c_in;
    } else {
        c = feat / patch_vol;
        pv = feat - c * patch_vol;
    }
    int qw = pv % pw;
    int qth = pv / pw;
    int qh = qth % ph;
    int qt = qth / ph;

    int wp = tok % w_p;
    int fhp = tok / w_p;
    int hp = fhp % h_p;
    int fp = fhp / h_p;

    int fi = (fp * pt + qt) % f_in;
    int hi = (hp * ph + qh) % h_in;
    int wi = (wp * pw + qw) % w_in;
    long src_off = ((((long)b * c_in + c) * f_in + fi) * h_in + hi) * w_in + wi;
    stb(dst, idx, ld(src, src_off, code));
}

// [B, tokens (stride src_b_stride per batch), feat_dim] BF16 -> [B, C, F, H, W] (any type).
__kernel void unpatchify_3d(const __global ushort* src, long src_b_stride, __global void* dst, int b_count,
                            int c_out, int f_out, int h_out, int w_out, int h_p, int w_p, int pt, int ph, int pw,
                            int c_innermost, int code) {
    long idx = get_global_id(0);
    if (idx >= (long)b_count * c_out * f_out * h_out * w_out) return;
    int wi = (int)(idx % w_out);
    long r1 = idx / w_out;
    int hi = (int)(r1 % h_out);
    long r2 = r1 / h_out;
    int fi = (int)(r2 % f_out);
    long r3 = r2 / f_out;
    int c = (int)(r3 % c_out);
    int b = (int)(r3 / c_out);

    int fp = fi / pt;
    int qt = fi - fp * pt;
    int hp = hi / ph;
    int qh = hi - hp * ph;
    int wp = wi / pw;
    int qw = wi - wp * pw;

    int tok = (fp * h_p + hp) * w_p + wp;
    int patch_vol = pt * ph * pw;
    int feat_dim = c_out * patch_vol;
    int pv = (qt * ph + qh) * pw + qw;
    int feat = (c_innermost != 0) ? (pv * c_out + c) : (c * patch_vol + pv);
    st(dst, idx, code, ldb(src, (long)b * src_b_stride + (long)tok * feat_dim + feat));
}

// NCHW F32 -> [B, (H/p) * (W/p), C * p * p] F32 patches, (c, qh, qw) feature order.
__kernel void patchify_2d_nchw_f32(const __global float* src, __global float* dst, int b_count, int c_in,
                                   int h_in, int w_in, int p) {
    int h_p = h_in / p;
    int w_p = w_in / p;
    int num_tok = h_p * w_p;
    int patch_vol = p * p;
    int feat_dim = c_in * patch_vol;
    long idx = get_global_id(0);
    if (idx >= (long)b_count * num_tok * feat_dim) return;
    int feat = (int)(idx % feat_dim);
    long rem = idx / feat_dim;
    int tok = (int)(rem % num_tok);
    int b = (int)(rem / num_tok);
    int c = feat / patch_vol;
    int pv = feat - c * patch_vol;
    int qh = pv / p;
    int qw = pv - qh * p;
    int hp = tok / w_p;
    int wp = tok - hp * w_p;
    dst[idx] = src[(((long)b * c_in + c) * h_in + hp * p + qh) * w_in + wp * p + qw];
}

// [B, T, HW, 2C] -> [B, 2T, HW, C]: output frame 2t + s takes channel half s of input frame t.
__kernel void wan_time_upsample2x_interleave(const __global ushort* src, __global ushort* dst, int b_count,
                                             int t_in, int hw, int c) {
    long idx = get_global_id(0);
    if (idx >= (long)b_count * (2 * t_in) * hw * c) return;
    int ci = (int)(idx % c);
    long r1 = idx / c;
    int hwi = (int)(r1 % hw);
    long r2 = r1 / hw;
    int t_out = (int)(r2 % (2 * t_in));
    int b = (int)(r2 / (2 * t_in));
    int sub = t_out & 1;
    int ti = t_out >> 1;
    dst[idx] = src[(((long)b * t_in + ti) * hw + hwi) * (2 * c) + (sub * c + ci)];
}

// Wan 2.2 AvgDown3D over NTHWC BF16 (front zero-pad in time to a multiple of factor_t, channel
// groups averaged in (ci, ft, fsh, fsw) order), optionally added to dst.
__kernel void wan_avg_down_3d(const __global ushort* src, __global ushort* dst, int b_count, int t_in, int h_in,
                              int w_in, int c_in, int c_out, int factor_t, int factor_s, int add_to_dst) {
    int pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    int t_out = (t_in + pad_t) / factor_t;
    int h_out = h_in / factor_s;
    int w_out = w_in / factor_s;
    int factor = factor_t * factor_s * factor_s;
    int group_size = (c_in * factor) / c_out;
    long idx = get_global_id(0);
    if (idx >= (long)b_count * t_out * h_out * w_out * c_out) return;
    int co = (int)(idx % c_out);
    long r1 = idx / c_out;
    int ow = (int)(r1 % w_out);
    long r2 = r1 / w_out;
    int oh = (int)(r2 % h_out);
    long r3 = r2 / h_out;
    int ot = (int)(r3 % t_out);
    int b = (int)(r3 / t_out);

    int fs2 = factor_s * factor_s;
    float sum = 0.0f;
    for (int g = 0; g < group_size; ++g) {
        int flat_c = co * group_size + g;
        int ci = flat_c / factor;
        int rem_f = flat_c - ci * factor;
        int ft = rem_f / fs2;
        int rem_s = rem_f - ft * fs2;
        int fsh = rem_s / factor_s;
        int fsw = rem_s - fsh * factor_s;
        int it_pad = ot * factor_t + ft;
        if (it_pad >= pad_t) {
            int it = it_pad - pad_t;
            int ih = oh * factor_s + fsh;
            int iw = ow * factor_s + fsw;
            sum += ldb(src, ((((long)b * t_in + it) * h_in + ih) * w_in + iw) * c_in + ci);
        }
    }
    float mean = sum / (float)group_size;
    if (add_to_dst != 0) mean += ldb(dst, idx);
    stb(dst, idx, mean);
}

// Wan 2.2 DupUp3D over NTHWC BF16 (the first factor_t - 1 frames dropped on the first chunk),
// optionally added to dst.
__kernel void wan_dup_up_3d(const __global ushort* src, __global ushort* dst, int b_count, int t_in, int h_in,
                            int w_in, int c_in, int c_out, int factor_t, int factor_s, int first_chunk,
                            int add_to_dst) {
    int t_skip = (first_chunk != 0) ? (factor_t - 1) : 0;
    int t_out = t_in * factor_t - t_skip;
    int h_out = h_in * factor_s;
    int w_out = w_in * factor_s;
    int factor = factor_t * factor_s * factor_s;
    int repeats = (c_out * factor) / c_in;
    long idx = get_global_id(0);
    if (idx >= (long)b_count * t_out * h_out * w_out * c_out) return;
    int co = (int)(idx % c_out);
    long r1 = idx / c_out;
    int ow = (int)(r1 % w_out);
    long r2 = r1 / w_out;
    int oh = (int)(r2 % h_out);
    long r3 = r2 / h_out;
    int ot_sliced = (int)(r3 % t_out);
    int b = (int)(r3 / t_out);

    int ot_full = ot_sliced + t_skip;
    int it = ot_full / factor_t;
    int ft = ot_full - it * factor_t;
    int ih = oh / factor_s;
    int fsh = oh - ih * factor_s;
    int iw = ow / factor_s;
    int fsw = ow - iw * factor_s;
    int flat_c = ((co * factor_t + ft) * factor_s + fsh) * factor_s + fsw;
    int ci = flat_c / repeats;
    float v = ldb(src, ((((long)b * t_in + it) * h_in + ih) * w_in + iw) * c_in + ci);
    if (add_to_dst != 0) v += ldb(dst, idx);
    stb(dst, idx, v);
}

// [B, C, T, H, W] (any type) -> [B, T, H/p, W/p, C*p*p] BF16 with (c, r_w, q_h) channel order.
__kernel void wan_ncthw_to_nthwc_patchify(const __global void* src, __global ushort* dst, int b_count, int c_in,
                                          int t_len, int h_in, int w_in, int p, int code) {
    int h_p = h_in / p;
    int w_p = w_in / p;
    int c_out = c_in * p * p;
    long idx = get_global_id(0);
    if (idx >= (long)b_count * t_len * h_p * w_p * c_out) return;
    int co = (int)(idx % c_out);
    long r1 = idx / c_out;
    int wp = (int)(r1 % w_p);
    long r2 = r1 / w_p;
    int hp = (int)(r2 % h_p);
    long r3 = r2 / h_p;
    int ti = (int)(r3 % t_len);
    int b = (int)(r3 / t_len);
    int q_h = co % p;
    int cr = co / p;
    int r_w = cr % p;
    int ci = cr / p;
    int hi = hp * p + q_h;
    int wi = wp * p + r_w;
    stb(dst, idx, ld(src, ((((long)b * c_in + ci) * t_len + ti) * h_in + hi) * w_in + wi, code));
}

// [B, T, H_p, W_p, C*p*p] BF16 -> [B, C, T, H_p*p, W_p*p] (any type), inverse of the above.
__kernel void wan_nthwc_unpatchify_to_ncthw(const __global ushort* src, __global void* dst, int b_count,
                                            int c_out, int t_len, int h_p, int w_p, int p, int code) {
    int h_out = h_p * p;
    int w_out = w_p * p;
    int c_in = c_out * p * p;
    long idx = get_global_id(0);
    if (idx >= (long)b_count * c_out * t_len * h_out * w_out) return;
    int wi = (int)(idx % w_out);
    long r1 = idx / w_out;
    int hi = (int)(r1 % h_out);
    long r2 = r1 / h_out;
    int ti = (int)(r2 % t_len);
    long r3 = r2 / t_len;
    int co = (int)(r3 % c_out);
    int b = (int)(r3 / c_out);
    int hp = hi / p;
    int q_h = hi - hp * p;
    int wp = wi / p;
    int r_w = wi - wp * p;
    int ci = (co * p + r_w) * p + q_h;
    st(dst, idx, code, ldb(src, ((((long)b * t_len + ti) * h_p + hp) * w_p + wp) * c_in + ci));
}

// Implicit-GEMM causal 3D convolution over NTHWC BF16 (2D NHWC when t_x = t_out = kt = st = 1):
// out[m, n] = sum_k col[m, k] * w[n, k] + bias[n] + resid_scale * resid[m, n], where col is the
// causal_im2col_3d matrix gathered on the fly, products accumulate in FP32 and out is rounded to
// BF16 once. resid may alias out: each item reads its residual before writing the same element.
// A 16 x 16 work-group computes a 64 x 64 tile; each item owns a 4 x 4 block.
#define IC_TM 64
#define IC_TN 64
#define IC_TK 16

__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void implicit_conv_bf16(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache,
                                 int t_pad_zeros, const __global ushort* w, const __global float* bias,
                                 const __global ushort* resid, float resid_scale, __global ushort* out,
                                 long m_total, int h_in, int w_in, int c_in, int c_out, int t_out, int h_out,
                                 int w_out, int kt, int kh, int kw, int s_t, int sh, int sw, int pad_h_top,
                                 int pad_w_left) {
    __local float As[IC_TK][IC_TM + 1];
    __local float Bs[IC_TK][IC_TN + 1];
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int lid = ty * 16 + tx;
    const long m0 = (long)get_group_id(1) * IC_TM;
    const long n0 = (long)get_group_id(0) * IC_TN;

    // This item stages tile rows lr + 16 * i (i < 4) at tile column kc.
    const int kc = lid % IC_TK;
    const int lr = lid / IC_TK;
    int a_b[4];
    int a_ot[4];
    int a_ih[4];
    int a_iw[4];
    for (int i = 0; i < 4; ++i) {
        long gm = m0 + lr + 16 * i;
        if (gm < m_total) {
            int ow = (int)(gm % w_out);
            long r1 = gm / w_out;
            int oh = (int)(r1 % h_out);
            long r2 = r1 / h_out;
            a_ot[i] = (int)(r2 % t_out);
            a_b[i] = (int)(r2 / t_out);
            a_ih[i] = oh * sh - pad_h_top;
            a_iw[i] = ow * sw - pad_w_left;
        } else {
            a_ot[i] = 0;
            a_b[i] = 0;
            a_ih[i] = -h_in - kh;
            a_iw[i] = -w_in - kw;
        }
    }
    const long hw_c = (long)h_in * w_in * c_in;
    const long k_total = (long)kt * kh * kw * c_in;

    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (long k0 = 0; k0 < k_total; k0 += IC_TK) {
        long gk = k0 + kc;
        bool k_ok = gk < k_total;
        int ci = (int)(gk % c_in);
        int tap = (int)(gk / c_in);
        int kwi = tap % kw;
        int khi = (tap / kw) % kh;
        int kti = tap / (kw * kh);
        for (int i = 0; i < 4; ++i) {
            float v = 0.0f;
            int ih = a_ih[i] + khi;
            int iw = a_iw[i] + kwi;
            if (k_ok && (uint)ih < (uint)h_in && (uint)iw < (uint)w_in) {
                int it_virt = a_ot[i] * s_t + kti;
                if (it_virt >= t_pad_zeros) {
                    int it_after = it_virt - t_pad_zeros;
                    long sp = ((long)ih * w_in + iw) * c_in + ci;
                    if (it_after < t_cache && cache) {
                        v = ldb(cache, ((long)a_b[i] * t_cache + it_after) * hw_c + sp);
                    } else {
                        int it_x = it_after - t_cache;
                        if ((uint)it_x < (uint)t_x) v = ldb(x, ((long)a_b[i] * t_x + it_x) * hw_c + sp);
                    }
                }
            }
            As[kc][lr + 16 * i] = v;
            long gn = n0 + lr + 16 * i;
            Bs[kc][lr + 16 * i] = (k_ok && gn < c_out) ? ldb(w, gn * k_total + gk) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < IC_TK; ++kk) {
            float a[4];
            float b[4];
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    const bool has_resid = resid && resid_scale != 0.0f;
    for (int i = 0; i < 4; ++i) {
        long gm = m0 + ty + 16 * i;
        if (gm >= m_total) continue;
        for (int j = 0; j < 4; ++j) {
            long gn = n0 + tx + 16 * j;
            if (gn >= c_out) continue;
            long o = gm * c_out + gn;
            float v = acc[i][j] + (bias ? bias[gn] : 0.0f);
            if (has_resid) v += resid_scale * ldb(resid, o);
            stb(out, o, v);
        }
    }
}

// The same convolution on the XMX matrix engines when c_in is a multiple of 16, so each 16-deep
// K chunk stays inside one filter tap and covers 16 consecutive channels of one input pixel. A
// work-group of 8 sub-groups (16 wide) computes a 128 x 64 output tile (rows are output pixels,
// columns output channels): per stage, work-item i gathers 16, 32 or 64 channels of row i and, for
// i < 64, of weight row i into local memory in the layouts the DPAS operands block-read, and each
// sub-group then multiplies its 32 x 32 sub-tile as 4 x 2 blocks of 8 x 16. Products accumulate in
// FP32 and the epilogue matches implicit_conv_bf16.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)
#define CX_M 128
#define CX_N 64
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void implicit_conv_xmx_bf16(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache,
                                     int t_pad_zeros, const __global ushort* w, const __global float* bias,
                                     const __global ushort* resid, float resid_scale, __global ushort* out,
                                     long m_total, int h_in, int w_in, int c_in, int c_out, int t_out, int h_out,
                                     int w_out, int kt, int kh, int kw, int s_t, int sh, int sw, int pad_h_top,
                                     int pad_w_left) {
    // As: [chunk][row][16 channels]; Bs: [chunk][16-column block][8 channel pairs][16 columns].
    __local ushort As[4 * CX_M * 16] __attribute__((aligned(64)));
    __local uint Bs[4 * CX_N * 8] __attribute__((aligned(64)));
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const long mb = (long)get_group_id(1) * CX_M;
    const long nb = (long)get_group_id(0) * CX_N;
    const int sm = (sg & 3) * 32;
    const int sn = (sg >> 2) * 32;
    const int nchunk = (c_in % 64 == 0) ? 4 : (c_in % 32 == 0) ? 2 : 1;

    // Geometry of this item's A row; a row past the end fails every bounds check.
    int g_b = 0, g_t = -(1 << 20), g_h = -(1 << 20), g_w = -(1 << 20);
    const long gm_a = mb + lid;
    if (gm_a < m_total) {
        int ow = (int)(gm_a % w_out);
        long r1 = gm_a / w_out;
        int oh = (int)(r1 % h_out);
        long r2 = r1 / h_out;
        g_t = (int)(r2 % t_out) * s_t - t_pad_zeros;
        g_b = (int)(r2 / t_out);
        g_h = oh * sh - pad_h_top;
        g_w = ow * sw - pad_w_left;
    }
    const long hw_c = (long)h_in * w_in * c_in;
    const long k_total = (long)kt * kh * kw * c_in;
    const long gn_b = nb + lid;
    const bool b_row = lid < CX_N && gn_b < c_out;
    const __global ushort* wrow = w + (b_row ? gn_b : 0) * k_total;

    float8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (float8)(0.0f);

    long k = 0;
    for (int kti = 0; kti < kt; ++kti) {
        for (int khi = 0; khi < kh; ++khi) {
            for (int kwi = 0; kwi < kw; ++kwi) {
                const __global ushort* src = 0;
                {
                    int ih = g_h + khi;
                    int iw = g_w + kwi;
                    int it = g_t + kti;
                    if ((uint)ih < (uint)h_in && (uint)iw < (uint)w_in && it >= 0) {
                        long sp = ((long)ih * w_in + iw) * c_in;
                        if (it < t_cache) {
                            if (cache) src = cache + ((long)g_b * t_cache + it) * hw_c + sp;
                        } else if (it - t_cache < t_x) {
                            src = x + ((long)g_b * t_x + (it - t_cache)) * hw_c + sp;
                        }
                    }
                }
                for (int ci0 = 0; ci0 < c_in; ci0 += 16 * nchunk, k += 16 * nchunk) {
                    for (int c = 0; c < nchunk; ++c) {
                        uint8 av = src ? vload8(0, (const __global uint*)(src + ci0 + 16 * c)) : (uint8)(0);
                        vstore8(av, 0, (__local uint*)(As + (c * CX_M + lid) * 16));
                        if (lid < CX_N) {
                            uint8 bv = b_row ? vload8(0, (const __global uint*)(wrow + k + 16 * c)) : (uint8)(0);
                            __local uint* bp = Bs + ((c * 4 + (lid >> 4)) * 8) * 16 + (lid & 15);
                            bp[0] = bv.s0;
                            bp[16] = bv.s1;
                            bp[32] = bv.s2;
                            bp[48] = bv.s3;
                            bp[64] = bv.s4;
                            bp[80] = bv.s5;
                            bp[96] = bv.s6;
                            bp[112] = bv.s7;
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                    for (int c = 0; c < nchunk; ++c) {
                        const __local uint* bq = Bs + ((c * 4 + (sn >> 4)) * 8) * 16;
                        int8 b0 = as_int8(intel_sub_group_block_read8(bq));
                        int8 b1 = as_int8(intel_sub_group_block_read8(bq + 128));
                        for (int i = 0; i < 4; ++i) {
                            short8 a = as_short8(intel_sub_group_block_read_us8(As + (c * CX_M + sm + 8 * i) * 16));
                            acc[i][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc[i][0]);
                            acc[i][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc[i][1]);
                        }
                    }
                    barrier(CLK_LOCAL_MEM_FENCE);
                }
            }
        }
    }

    const bool has_resid = resid && resid_scale != 0.0f;
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            long gn = nb + sn + 16 * j + lane;
            if (gn >= c_out) continue;
            float bv = bias ? bias[gn] : 0.0f;
            for (int r = 0; r < 8; ++r) {
                long gm = mb + sm + 8 * i + r;
                if (gm >= m_total) break;
                long o = gm * c_out + gn;
                float v = ((float*)&acc[i][j])[r] + bv;
                if (has_resid) v += resid_scale * ldb(resid, o);
                stb(out, o, v);
            }
        }
    }
}
#endif
