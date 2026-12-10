// AnimateDiff temporal layout changes and context-window gather / scatter-add / finalize.
//
// AnimateDiff motion modules switch between the spatial layout `(B * F, S, C)` ("bfsc") and the
// temporal layout `(B * S, F, C)` ("bsfc"). Context windows run the model on a subset of frames
// (or of `(T, H, W)` positions), accumulate each window's weighted output into FP32 sums with
// atomic adds, so duplicate indices inside one window all count, and finally divide by the
// summed weights.

// The N-D window entry points use their own dtype codes: 0 = FP32, 1 = BF16, 2 = FP16 (any other
// code is treated as FP32, as the CUDA launchers do).
inline float window_load(device const uchar* base, ulong i, int dtype) {
    if (dtype == 1) {
        return bf16_to_f(((device const ushort*)base)[i]);
    }
    if (dtype == 2) {
        return f16_to_f(((device const ushort*)base)[i]);
    }
    return ((device const float*)base)[i];
}

inline void window_store(device uchar* base, ulong i, int dtype, float v) {
    if (dtype == 1) {
        ((device ushort*)base)[i] = f_to_bf16(v);
    } else if (dtype == 2) {
        ((device ushort*)base)[i] = f_to_f16(v);
    } else {
        ((device float*)base)[i] = v;
    }
}

struct WindowAdPermuteParams {
    ulong total;
    int f;
    int s;
    int c;
    int pe_len;
    int has_pe;
};

// dst[(b * S + sp) * F + fr, ch] = src[(b * F + fr) * S + sp, ch] + pe[fr, ch] (for fr < pe_len).
kernel void dk_ad_bfsc_to_bsfc_pe_bf16(device const ushort* src [[buffer(0)]],
                                       device const float* pe [[buffer(1)]],
                                       device ushort* dst [[buffer(2)]],
                                       constant WindowAdPermuteParams& p [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]],
                                       uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long ch = long(idx % ulong(p.c));
        const ulong rem1 = idx / ulong(p.c);
        const int fr = int(rem1 % ulong(p.f));
        const ulong rem2 = rem1 / ulong(p.f);
        const long sp = long(rem2 % ulong(p.s));
        const long b = long(rem2 / ulong(p.s));
        float v = bf16_to_f(src[((b * p.f + fr) * p.s + sp) * p.c + ch]);
        if (p.has_pe != 0 && fr < p.pe_len) {
            v += pe[long(fr) * p.c + ch];
        }
        dst[idx] = f_to_bf16(v);
    }
}

// dst[(b * F + fr) * S + sp, ch] = src[(b * S + sp) * F + fr, ch].
kernel void dk_ad_bsfc_to_bfsc_bf16(device const ushort* src [[buffer(0)]],
                                    device ushort* dst [[buffer(1)]],
                                    constant WindowAdPermuteParams& p [[buffer(2)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long ch = long(idx % ulong(p.c));
        const ulong rem1 = idx / ulong(p.c);
        const long sp = long(rem1 % ulong(p.s));
        const ulong rem2 = rem1 / ulong(p.s);
        const long fr = long(rem2 % ulong(p.f));
        const long b = long(rem2 / ulong(p.f));
        dst[idx] = src[((b * p.s + sp) * p.f + fr) * p.c + ch];
    }
}

// In-place dst[(b * F + fr) * S + sp, ch] += src[(b * S + sp) * F + fr, ch], rounded to BF16.
kernel void dk_ad_bsfc_to_bfsc_add_bf16(device const ushort* src [[buffer(0)]],
                                        device ushort* dst [[buffer(1)]],
                                        constant WindowAdPermuteParams& p [[buffer(2)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long ch = long(idx % ulong(p.c));
        const ulong rem1 = idx / ulong(p.c);
        const long sp = long(rem1 % ulong(p.s));
        const ulong rem2 = rem1 / ulong(p.s);
        const long fr = long(rem2 % ulong(p.f));
        const long b = long(rem2 / ulong(p.f));
        const float add = bf16_to_f(src[((b * p.s + sp) * p.f + fr) * p.c + ch]);
        dst[idx] = f_to_bf16(bf16_to_f(dst[idx]) + add);
    }
}

struct WindowAdLnParams {
    int f;
    int s;
    int c;
    int pe_len;
    float eps;
    int has_bias;
    int has_pe;
};

// One 128-thread group per bfsc row: LayerNorm over C (FP32 statistics, weight required, bias
// optional), plus the temporal positional encoding row `fr`, written to the row's bsfc position.
kernel void dk_ad_ln_bfsc_to_bsfc_pe_bf16(device const ushort* src [[buffer(0)]],
                                          device const ushort* ln_w [[buffer(1)]],
                                          device const ushort* ln_b [[buffer(2)]],
                                          device const float* pe [[buffer(3)]],
                                          device ushort* dst [[buffer(4)]],
                                          constant WindowAdLnParams& p [[buffer(5)]],
                                          uint row [[threadgroup_position_in_grid]],
                                          uint tid [[thread_index_in_threadgroup]],
                                          uint sg [[simdgroup_index_in_threadgroup]],
                                          uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float2 red[4];
    const long row_bfsc = long(row);
    const long sp = row_bfsc % p.s;
    const long bf = row_bfsc / p.s;
    const long fr = bf % p.f;
    const long b = bf / p.f;
    const long row_bsfc = (b * p.s + sp) * p.f + fr;
    device const ushort* in_row = src + row_bfsc * p.c;
    device ushort* out_row = dst + row_bsfc * p.c;
    const bool use_pe = p.has_pe != 0 && fr < p.pe_len;
    device const float* pe_row = pe + fr * p.c;

    float2 acc = float2(0.0f);
    for (int i = int(tid); i < p.c; i += 128) {
        const float v = bf16_to_f(in_row[i]);
        acc.x += v;
        acc.y += v * v;
    }
    acc = simd_sum(acc);
    if (sl == 0) {
        red[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float2 t = red[0] + red[1] + red[2] + red[3];
    const float mean = t.x / float(p.c);
    const float var = t.y / float(p.c) - mean * mean;
    const float inv_std = precise::rsqrt(max(var, 0.0f) + p.eps);

    for (int i = int(tid); i < p.c; i += 128) {
        float y = (bf16_to_f(in_row[i]) - mean) * inv_std * bf16_to_f(ln_w[i]);
        if (p.has_bias != 0) {
            y += bf16_to_f(ln_b[i]);
        }
        if (use_pe) {
            y += pe_row[i];
        }
        out_row[i] = f_to_bf16(y);
    }
}

struct WindowAdParams {
    long s_c;
    ulong total;
    int full_f;
    int sub_f;
};

// dst[b, sf, :] = src[b, sub_idxs[sf], :] over (b_cond, frames, S * C) BF16 tensors.
kernel void dk_ad_gather_window_bf16(device const ushort* src [[buffer(0)]],
                                     device const int* sub_idxs [[buffer(1)]],
                                     device ushort* dst [[buffer(2)]],
                                     constant WindowAdParams& p [[buffer(3)]],
                                     uint gid [[thread_position_in_grid]],
                                     uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long sc_idx = long(idx % ulong(p.s_c));
        const ulong rem = idx / ulong(p.s_c);
        const int sf = int(rem % ulong(p.sub_f));
        const long b = long(rem / ulong(p.sub_f));
        const long ff = long(sub_idxs[sf]);
        dst[idx] = src[(b * p.full_f + ff) * p.s_c + sc_idx];
    }
}

// acc_val[b, sub_idxs[sf], :] += weights[sf] * sub[b, sf, :]; acc_w[sub_idxs[sf]] += weights[sf]
// once per window frame (from the b = 0, sc = 0 element).
kernel void dk_ad_scatter_add_window_f32(device const ushort* sub [[buffer(0)]],
                                         device const int* sub_idxs [[buffer(1)]],
                                         device const float* weights [[buffer(2)]],
                                         device atomic_float* acc_val [[buffer(3)]],
                                         device atomic_float* acc_w [[buffer(4)]],
                                         constant WindowAdParams& p [[buffer(5)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long sc_idx = long(idx % ulong(p.s_c));
        const ulong rem = idx / ulong(p.s_c);
        const int sf = int(rem % ulong(p.sub_f));
        const long b = long(rem / ulong(p.sub_f));
        const int ff = sub_idxs[sf];
        const float w = weights[sf];
        const long dst_off = (b * p.full_f + ff) * p.s_c + sc_idx;
        atomic_fetch_add_explicit(&acc_val[dst_off], bf16_to_f(sub[idx]) * w, memory_order_relaxed);
        if (b == 0 && sc_idx == 0) {
            atomic_fetch_add_explicit(&acc_w[ff], w, memory_order_relaxed);
        }
    }
}

// dst[b, ff, :] = acc_val[b, ff, :] / max(acc_w[ff], 1e-12), rounded to BF16.
kernel void dk_ad_finalize_window_bf16(device const float* acc_val [[buffer(0)]],
                                       device const float* acc_w [[buffer(1)]],
                                       device ushort* dst [[buffer(2)]],
                                       constant WindowAdParams& p [[buffer(3)]],
                                       uint gid [[thread_position_in_grid]],
                                       uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const int ff = int((idx / ulong(p.s_c)) % ulong(p.full_f));
        const float w = max(acc_w[ff], 1e-12f);
        dst[idx] = f_to_bf16(acc_val[idx] / w);
    }
}

struct WindowNdParams {
    ulong total;
    int outer;
    int full_t;
    int mid_c;
    int full_h;
    int full_w;
    int sub_t;
    int sub_t_raw;
    int t_skip_front;
    int sub_h;
    int sub_w;
    int dtype;
    int has_t_idxs;
    int has_h_idxs;
    int has_w_idxs;
    int has_t_weights;
    int has_h_weights;
    int has_w_weights;
};

// Window position of flat index `idx` over [outer, sub_t, mid_c, sub_h, sub_w].
struct WindowNdPos {
    long o;
    int ti;
    int mc;
    int hi;
    int wi;
};

inline WindowNdPos window_nd_pos(ulong idx, constant WindowNdParams& p) {
    WindowNdPos r;
    r.wi = int(idx % ulong(p.sub_w));
    const ulong q1 = idx / ulong(p.sub_w);
    r.hi = int(q1 % ulong(p.sub_h));
    const ulong q2 = q1 / ulong(p.sub_h);
    r.mc = int(q2 % ulong(p.mid_c));
    const ulong q3 = q2 / ulong(p.mid_c);
    r.ti = int(q3 % ulong(p.sub_t));
    r.o = long(q3 / ulong(p.sub_t));
    return r;
}

// dst[o, ti, mc, hi, wi] = src[o, t_idxs[ti], mc, h_idxs[hi], w_idxs[wi]] over the canonical 5-D
// layout [outer, T, mid_c, H, W]; a NULL index array means the identity along that axis.
kernel void dk_window_gather_nd(device const uchar* src [[buffer(0)]],
                                device const int* t_idxs [[buffer(1)]],
                                device const int* h_idxs [[buffer(2)]],
                                device const int* w_idxs [[buffer(3)]],
                                device uchar* dst [[buffer(4)]],
                                constant WindowNdParams& p [[buffer(5)]],
                                uint gid [[thread_position_in_grid]],
                                uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const WindowNdPos q = window_nd_pos(idx, p);
        const long ft = p.has_t_idxs != 0 ? t_idxs[q.ti] : q.ti;
        const long fh = p.has_h_idxs != 0 ? h_idxs[q.hi] : q.hi;
        const long fw = p.has_w_idxs != 0 ? w_idxs[q.wi] : q.wi;
        const long src_idx = (((q.o * p.full_t + ft) * p.mid_c + q.mc) * p.full_h + fh) * p.full_w + fw;
        if (p.dtype == 1 || p.dtype == 2) {
            ((device ushort*)dst)[idx] = ((device const ushort*)src)[src_idx];
        } else {
            ((device float*)dst)[idx] = ((device const float*)src)[src_idx];
        }
    }
}

// acc_val[o, ft, mc, fh, fw] += w * sub[o, ti + t_skip_front, mc, hi, wi] with
// w = (t_w[ti] * h_w[hi]) * w_w[wi]; the (o = 0, mc = 0) element also adds w to acc_w[ft, fh, fw].
// The source has `sub_t_raw` frames, of which `t_skip_front` leading and any trailing ones beyond
// `t_skip_front + sub_t` are skipped.
kernel void dk_window_scatter_add_nd_f32(device const uchar* sub [[buffer(0)]],
                                         device const int* t_idxs [[buffer(1)]],
                                         device const int* h_idxs [[buffer(2)]],
                                         device const int* w_idxs [[buffer(3)]],
                                         device const float* t_weights [[buffer(4)]],
                                         device const float* h_weights [[buffer(5)]],
                                         device const float* w_weights [[buffer(6)]],
                                         device atomic_float* acc_val [[buffer(7)]],
                                         device atomic_float* acc_w [[buffer(8)]],
                                         constant WindowNdParams& p [[buffer(9)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const WindowNdPos q = window_nd_pos(idx, p);
        const long ft = p.has_t_idxs != 0 ? t_idxs[q.ti] : q.ti;
        const long fh = p.has_h_idxs != 0 ? h_idxs[q.hi] : q.hi;
        const long fw = p.has_w_idxs != 0 ? w_idxs[q.wi] : q.wi;
        const float wt = p.has_t_weights != 0 ? t_weights[q.ti] : 1.0f;
        const float wh = p.has_h_weights != 0 ? h_weights[q.hi] : 1.0f;
        const float ww = p.has_w_weights != 0 ? w_weights[q.wi] : 1.0f;
        const float w_prod = (wt * wh) * ww;

        const long raw_ti = long(q.ti) + p.t_skip_front;
        const long src_idx = (((q.o * p.sub_t_raw + raw_ti) * p.mid_c + q.mc) * p.sub_h + q.hi) * p.sub_w + q.wi;
        const float val = window_load(sub, ulong(src_idx), p.dtype);

        const long dst_idx = (((q.o * p.full_t + ft) * p.mid_c + q.mc) * p.full_h + fh) * p.full_w + fw;
        atomic_fetch_add_explicit(&acc_val[dst_idx], val * w_prod, memory_order_relaxed);
        if (q.o == 0 && q.mc == 0) {
            const long w_idx = (ft * p.full_h + fh) * p.full_w + fw;
            atomic_fetch_add_explicit(&acc_w[w_idx], w_prod, memory_order_relaxed);
        }
    }
}

// dst[o, ft, mc, fh, fw] = acc_val / acc_w[ft, fh, fw] where the weight is positive, else 0.
kernel void dk_window_finalize_nd(device const float* acc_val [[buffer(0)]],
                                  device const float* acc_w [[buffer(1)]],
                                  device uchar* dst [[buffer(2)]],
                                  constant WindowNdParams& p [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint gsz [[threads_per_grid]]) {
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const long fw = long(idx % ulong(p.full_w));
        const ulong q1 = idx / ulong(p.full_w);
        const long fh = long(q1 % ulong(p.full_h));
        const ulong q2 = q1 / ulong(p.full_h);
        const ulong q3 = q2 / ulong(p.mid_c);
        const long ft = long(q3 % ulong(p.full_t));
        const float denom = acc_w[(ft * p.full_h + fh) * p.full_w + fw];
        const float norm = denom > 0.0f ? acc_val[idx] / denom : 0.0f;
        window_store(dst, idx, p.dtype, norm);
    }
}
