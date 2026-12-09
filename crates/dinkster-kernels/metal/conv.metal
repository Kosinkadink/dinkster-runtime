// Layout conversions, im2col, patchify / unpatchify and up / down sampling. Every kernel is a
// grid-stride loop over its output elements in the index order of the CUDA kernel it mirrors;
// storage dtypes use the `load_any` / `store_any` codes (0 FP32, 1 FP16, 2 BF16), to which the
// launchers translate each entry point's own dtype convention.

#define CONV_ARGS uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]
#define CONV_LOOP(TOTAL) for (ulong i = gid; i < (TOTAL); i += gsz)

// ---------------------------------------------------------------------------------------------
// NCHW <-> NHWC
// ---------------------------------------------------------------------------------------------

struct ConvLayoutParams {
    ulong total;
    int c;
    int hw;
    uint dtype;
};

// dst[b, sp, ch] (BF16) = src[b, ch, sp] (any dtype).
kernel void dk_nchw_to_nhwc_bf16(device const uchar* src [[buffer(0)]],
                                 device ushort* dst [[buffer(1)]],
                                 constant ConvLayoutParams& p [[buffer(2)]],
                                 CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long ch = long(i % ulong(p.c));
        const long rem = long(i / ulong(p.c));
        const long sp = rem % p.hw;
        const long b = rem / p.hw;
        dst[i] = f_to_bf16(load_any(src, ulong((b * p.c + ch) * p.hw + sp), p.dtype));
    }
}

// dst[b, ch, sp] (any dtype) = src[b, sp, ch] (BF16).
kernel void dk_nhwc_bf16_to_nchw(device const ushort* src [[buffer(0)]],
                                 device uchar* dst [[buffer(1)]],
                                 constant ConvLayoutParams& p [[buffer(2)]],
                                 CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long sp = long(i % ulong(p.hw));
        const long rem = long(i / ulong(p.hw));
        const long ch = rem % p.c;
        const long b = rem / p.c;
        store_any(dst, i, p.dtype, bf16_to_f(src[(b * p.hw + sp) * p.c + ch]));
    }
}

// ---------------------------------------------------------------------------------------------
// NHWC 2D im2col
// ---------------------------------------------------------------------------------------------

struct ConvIm2col2dParams {
    long row_offset;
    ulong total;
    int h_in;
    int w_in;
    int c_in;
    int h_out;
    int w_out;
    int kh;
    int kw;
    int stride_h;
    int stride_w;
    int pad_top;
    int pad_left;
};

// col[r, (ky * kw + kx) * c_in + ch] = x[b, oy * stride_h - pad_top + ky, ox * stride_w - pad_left
// + kx, ch] for output pixel row_offset + r, zero outside the input.
kernel void dk_im2col_2d_nhwc_bf16(device const ushort* x [[buffer(0)]],
                                   device ushort* col [[buffer(1)]],
                                   constant ConvIm2col2dParams& p [[buffer(2)]],
                                   CONV_ARGS) {
    const int k_area = p.kh * p.kw;
    CONV_LOOP(p.total) {
        const int ch = int(i % ulong(p.c_in));
        const long rem1 = long(i / ulong(p.c_in));
        const int k_idx = int(rem1 % k_area);
        const long out_pix = p.row_offset + rem1 / k_area;
        const int ow = int(out_pix % p.w_out);
        const long rem2 = out_pix / p.w_out;
        const int oh = int(rem2 % p.h_out);
        const long b = rem2 / p.h_out;
        const int r = k_idx / p.kw;
        const int s = k_idx - r * p.kw;
        const int ih = oh * p.stride_h - p.pad_top + r;
        const int iw = ow * p.stride_w - p.pad_left + s;
        ushort v = 0;
        if (uint(ih) < uint(p.h_in) && uint(iw) < uint(p.w_in)) {
            v = x[((b * p.h_in + ih) * p.w_in + iw) * p.c_in + ch];
        }
        col[i] = v;
    }
}

// The same copy 8 channels (16 bytes) per item, for c_in % 8 == 0, 16-byte aligned buffers and
// indices that fit in 32 bits (checked by the launcher).
kernel void dk_im2col_2d_nhwc_bf16_v8(device const uint4* x [[buffer(0)]],
                                      device uint4* col [[buffer(1)]],
                                      constant ConvIm2col2dParams& p [[buffer(2)]],
                                      CONV_ARGS) {
    const uint cv = uint(p.c_in) >> 3;
    const uint k_area = uint(p.kh * p.kw);
    const uint total = uint(p.total >> 3);
    for (uint i = gid; i < total; i += gsz) {
        const uint seg = i / cv;
        const uint c8 = i - seg * cv;
        const uint k_idx = seg % k_area;
        const uint out_pix = uint(p.row_offset) + seg / k_area;
        const uint ow = out_pix % uint(p.w_out);
        const uint rem = out_pix / uint(p.w_out);
        const uint oh = rem % uint(p.h_out);
        const uint b = rem / uint(p.h_out);
        const int r = int(k_idx / uint(p.kw));
        const int s = int(k_idx) - r * p.kw;
        const int ih = int(oh) * p.stride_h - p.pad_top + r;
        const int iw = int(ow) * p.stride_w - p.pad_left + s;
        uint4 v = uint4(0u);
        if (uint(ih) < uint(p.h_in) && uint(iw) < uint(p.w_in)) {
            v = x[((ulong(b) * uint(p.h_in) + uint(ih)) * uint(p.w_in) + uint(iw)) * cv + c8];
        }
        col[i] = v;
    }
}

// ---------------------------------------------------------------------------------------------
// NHWC embedding add, 2x nearest upsample, 2x average pool
// ---------------------------------------------------------------------------------------------

struct ConvAddEmbParams {
    ulong total;
    int n;
    int n_emb;
    int hw;
    int c;
    int is_scale_shift;
};

// h[b, sp, ch] = silu(h * (1 + scale[eb, ch]) + shift[eb, ch]) for scale-shift embeddings
// `[n_emb, 2c]`, else h + emb[eb, ch]; batch item b reads embedding row eb = b * n_emb / n.
kernel void dk_add_emb_nhwc_bf16(device ushort* h [[buffer(0)]],
                                 device const ushort* emb [[buffer(1)]],
                                 constant ConvAddEmbParams& p [[buffer(2)]],
                                 CONV_ARGS) {
    CONV_LOOP(p.total) {
        const int ch = int(i % ulong(p.c));
        const int b = int((i / ulong(p.c)) / ulong(p.hw));
        const int eb = (p.n_emb <= 1) ? 0 : ((p.n_emb == p.n) ? b : ((b * p.n_emb) / p.n));
        const float hv = bf16_to_f(h[i]);
        if (p.is_scale_shift != 0) {
            const float sc = bf16_to_f(emb[long(eb) * (2 * p.c) + ch]);
            const float sh = bf16_to_f(emb[long(eb) * (2 * p.c) + p.c + ch]);
            h[i] = f_to_bf16(silu_f(fma(hv, 1.0f + sc, sh)));
        } else {
            h[i] = f_to_bf16(hv + bf16_to_f(emb[long(eb) * p.c + ch]));
        }
    }
}

struct ConvSample2xParams {
    ulong total;
    int h_in;
    int w_in;
    int c;
};

// [n, h_in, w_in, c] -> [n, 2 h_in, 2 w_in, c], each output pixel copying its source pixel.
kernel void dk_upsample2x_nearest_nhwc_bf16(device const ushort* src [[buffer(0)]],
                                            device ushort* dst [[buffer(1)]],
                                            constant ConvSample2xParams& p [[buffer(2)]],
                                            CONV_ARGS) {
    const int h_out = p.h_in * 2;
    const int w_out = p.w_in * 2;
    CONV_LOOP(p.total) {
        const int ch = int(i % ulong(p.c));
        const long rem1 = long(i / ulong(p.c));
        const int ow = int(rem1 % w_out);
        const long rem2 = rem1 / w_out;
        const int oh = int(rem2 % h_out);
        const long b = rem2 / h_out;
        dst[i] = src[((b * p.h_in + (oh >> 1)) * p.w_in + (ow >> 1)) * p.c + ch];
    }
}

// [n, h_in, w_in, c] -> [n, h_in / 2, w_in / 2, c], the mean of each 2x2 window (an odd last
// row or column is dropped).
kernel void dk_avgpool2x_nhwc_bf16(device const ushort* src [[buffer(0)]],
                                   device ushort* dst [[buffer(1)]],
                                   constant ConvSample2xParams& p [[buffer(2)]],
                                   CONV_ARGS) {
    const int h_out = p.h_in >> 1;
    const int w_out = p.w_in >> 1;
    CONV_LOOP(p.total) {
        const int ch = int(i % ulong(p.c));
        const long rem1 = long(i / ulong(p.c));
        const int ow = int(rem1 % w_out);
        const long rem2 = rem1 / w_out;
        const int oh = int(rem2 % h_out);
        const long b = rem2 / h_out;
        const long row0 = (b * p.h_in + (oh << 1)) * p.w_in + (ow << 1);
        const long row1 = row0 + p.w_in;
        const float s00 = bf16_to_f(src[row0 * p.c + ch]);
        const float s01 = bf16_to_f(src[(row0 + 1) * p.c + ch]);
        const float s10 = bf16_to_f(src[row1 * p.c + ch]);
        const float s11 = bf16_to_f(src[(row1 + 1) * p.c + ch]);
        dst[i] = f_to_bf16(0.25f * ((s00 + s01) + (s10 + s11)));
    }
}

// ---------------------------------------------------------------------------------------------
// Patchify / unpatchify
// ---------------------------------------------------------------------------------------------

struct ConvPatchify2dParams {
    ulong total;
    int c_in;
    int h_in;
    int w_in;
    int p;
};

// [B, C, H, W] FP32 -> [B, (H / p) * (W / p), C * p * p] in (c, qh, qw) order; a remainder that
// does not fill a patch is dropped.
kernel void dk_patchify_2d_nchw_f32(device const float* src [[buffer(0)]],
                                    device float* dst [[buffer(1)]],
                                    constant ConvPatchify2dParams& p [[buffer(2)]],
                                    CONV_ARGS) {
    const int w_p = p.w_in / p.p;
    const int num_tok = (p.h_in / p.p) * w_p;
    const int patch_vol = p.p * p.p;
    const int feat_dim = p.c_in * patch_vol;
    CONV_LOOP(p.total) {
        const int feat = int(i % ulong(feat_dim));
        const long rem = long(i / ulong(feat_dim));
        const int tok = int(rem % num_tok);
        const long b = rem / num_tok;
        const int c = feat / patch_vol;
        const int pv = feat - c * patch_vol;
        const int qh = pv / p.p;
        const int qw = pv - qh * p.p;
        const int hp = tok / w_p;
        const int wp = tok - hp * w_p;
        dst[i] = src[((b * p.c_in + c) * p.h_in + hp * p.p + qh) * p.w_in + wp * p.p + qw];
    }
}

struct ConvPatchify3dParams {
    ulong total;
    int c_in;
    int f_in;
    int h_in;
    int w_in;
    int f_p;
    int h_p;
    int w_p;
    int pt;
    int ph;
    int pw;
    int c_innermost;
    uint dtype;
};

// [B, C, F, H, W] -> [B, F_p * H_p * W_p, C * pt * ph * pw] BF16 with features in (c, qt, qh, qw)
// order, or (qt, qh, qw, c) when c_innermost; partial patches wrap around (index modulo the
// input extent).
kernel void dk_patchify_3d_ex_to_bf16(device const uchar* src [[buffer(0)]],
                                      device ushort* dst [[buffer(1)]],
                                      constant ConvPatchify3dParams& p [[buffer(2)]],
                                      CONV_ARGS) {
    const int patch_vol = p.pt * p.ph * p.pw;
    const int feat_dim = p.c_in * patch_vol;
    const int num_tok = p.f_p * p.h_p * p.w_p;
    CONV_LOOP(p.total) {
        const int feat = int(i % ulong(feat_dim));
        const long rem1 = long(i / ulong(feat_dim));
        const int tok = int(rem1 % num_tok);
        const long b = rem1 / num_tok;
        int c;
        int pv;
        if (p.c_innermost != 0) {
            c = feat % p.c_in;
            pv = feat / p.c_in;
        } else {
            c = feat / patch_vol;
            pv = feat - c * patch_vol;
        }
        const int qw = pv % p.pw;
        const int qth = pv / p.pw;
        const int qh = qth % p.ph;
        const int qt = qth / p.ph;
        const int wp = tok % p.w_p;
        const int fhp = tok / p.w_p;
        const int hp = fhp % p.h_p;
        const int fp = fhp / p.h_p;
        const int fi = (fp * p.pt + qt) % p.f_in;
        const int hi = (hp * p.ph + qh) % p.h_in;
        const int wi = (wp * p.pw + qw) % p.w_in;
        const long off = (((b * p.c_in + c) * p.f_in + fi) * p.h_in + hi) * p.w_in + wi;
        dst[i] = f_to_bf16(load_any(src, ulong(off), p.dtype));
    }
}

struct ConvUnpatchify3dParams {
    long src_b_stride;
    ulong total;
    int c_out;
    int f_out;
    int h_out;
    int w_out;
    int h_p;
    int w_p;
    int pt;
    int ph;
    int pw;
    int c_innermost;
    uint dtype;
};

// [B, tokens (row stride src_b_stride per batch), C * pt * ph * pw] BF16 -> [B, C, F, H, W] with
// features in (c, qt, qh, qw) order, or (qt, qh, qw, c) when c_innermost.
kernel void dk_unpatchify_3d_from_bf16(device const ushort* src [[buffer(0)]],
                                       device uchar* dst [[buffer(1)]],
                                       constant ConvUnpatchify3dParams& p [[buffer(2)]],
                                       CONV_ARGS) {
    const int patch_vol = p.pt * p.ph * p.pw;
    const int feat_dim = p.c_out * patch_vol;
    CONV_LOOP(p.total) {
        const int wi = int(i % ulong(p.w_out));
        const long r1 = long(i / ulong(p.w_out));
        const int hi = int(r1 % p.h_out);
        const long r2 = r1 / p.h_out;
        const int fi = int(r2 % p.f_out);
        const long r3 = r2 / p.f_out;
        const int c = int(r3 % p.c_out);
        const long b = r3 / p.c_out;
        const int fp = fi / p.pt;
        const int qt = fi - fp * p.pt;
        const int hp = hi / p.ph;
        const int qh = hi - hp * p.ph;
        const int wp = wi / p.pw;
        const int qw = wi - wp * p.pw;
        const int tok = (fp * p.h_p + hp) * p.w_p + wp;
        const int pv = (qt * p.ph + qh) * p.pw + qw;
        const int feat = (p.c_innermost != 0) ? (pv * p.c_out + c) : (c * patch_vol + pv);
        store_any(dst, i, p.dtype, bf16_to_f(src[b * p.src_b_stride + long(tok) * feat_dim + feat]));
    }
}

struct ConvWanPatchParams {
    ulong total;
    int c;
    int t_len;
    int h_in;
    int w_in;
    int h_p;
    int w_p;
    int patch_size;
    uint dtype;
};

// [B, C, T, H, W] (any dtype) -> [B, T, H / p, W / p, C * p * p] BF16 with channels in
// (c, r_w, q_h) order (`b c f (h q) (w r) -> b (c r q) f h w`); `c` is C.
kernel void dk_wan_ncthw_to_nthwc_patchify_bf16(device const uchar* src [[buffer(0)]],
                                                device ushort* dst [[buffer(1)]],
                                                constant ConvWanPatchParams& p [[buffer(2)]],
                                                CONV_ARGS) {
    const int ps = p.patch_size;
    const int c_out = p.c * ps * ps;
    CONV_LOOP(p.total) {
        const int co = int(i % ulong(c_out));
        const long r1 = long(i / ulong(c_out));
        const int wp = int(r1 % p.w_p);
        const long r2 = r1 / p.w_p;
        const int hp = int(r2 % p.h_p);
        const long r3 = r2 / p.h_p;
        const int ti = int(r3 % p.t_len);
        const long b = r3 / p.t_len;
        const int q_h = co % ps;
        const int cr = co / ps;
        const int r_w = cr % ps;
        const int ci = cr / ps;
        const long off = (((b * p.c + ci) * p.t_len + ti) * p.h_in + hp * ps + q_h) * p.w_in + wp * ps + r_w;
        dst[i] = f_to_bf16(load_any(src, ulong(off), p.dtype));
    }
}

// The inverse: [B, T, H_p, W_p, C * p * p] BF16 -> [B, C, T, H_p * p, W_p * p] (any dtype); `c` is
// C and h_in / w_in are H_p * p / W_p * p.
kernel void dk_wan_nthwc_unpatchify_to_ncthw(device const ushort* src [[buffer(0)]],
                                             device uchar* dst [[buffer(1)]],
                                             constant ConvWanPatchParams& p [[buffer(2)]],
                                             CONV_ARGS) {
    const int ps = p.patch_size;
    const int c_in = p.c * ps * ps;
    CONV_LOOP(p.total) {
        const int wi = int(i % ulong(p.w_in));
        const long r1 = long(i / ulong(p.w_in));
        const int hi = int(r1 % p.h_in);
        const long r2 = r1 / p.h_in;
        const int ti = int(r2 % p.t_len);
        const long r3 = r2 / p.t_len;
        const int co = int(r3 % p.c);
        const long b = r3 / p.c;
        const int hp = hi / ps;
        const int q_h = hi - hp * ps;
        const int wp = wi / ps;
        const int r_w = wi - wp * ps;
        const int ci = (co * ps + r_w) * ps + q_h;
        const long off = (((b * p.t_len + ti) * p.h_p + hp) * p.w_p + wp) * c_in + ci;
        store_any(dst, i, p.dtype, bf16_to_f(src[off]));
    }
}

struct ConvAudioParams {
    ulong total;
    long aud_t;
    uint dtype;
};

// LTX audio latents [8, aud_t, 16] (any dtype) <-> tokens [aud_t, 128] BF16, feature = c * 16 + f.
kernel void dk_ltx_audio_patchify_to_bf16(device const uchar* src [[buffer(0)]],
                                          device ushort* dst [[buffer(1)]],
                                          constant ConvAudioParams& p [[buffer(2)]],
                                          CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long t = long(i / 128);
        const long cf = long(i % 128);
        const long off = ((cf / 16) * p.aud_t + t) * 16 + cf % 16;
        dst[i] = f_to_bf16(load_any(src, ulong(off), p.dtype));
    }
}

kernel void dk_ltx_audio_unpatchify_from_bf16(device const ushort* src [[buffer(0)]],
                                              device uchar* dst [[buffer(1)]],
                                              constant ConvAudioParams& p [[buffer(2)]],
                                              CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long t = long(i / 128);
        const long cf = long(i % 128);
        const long off = ((cf / 16) * p.aud_t + t) * 16 + cf % 16;
        store_any(dst, ulong(off), p.dtype, bf16_to_f(src[i]));
    }
}

// Audio [32, 2, aud_t] (any dtype) -> FP32 rows [2 * aud_t, 32] (row = ch * aud_t + t), and the
// negated inverse.
kernel void dk_h3_pack_audio_to_f32(device const uchar* src [[buffer(0)]],
                                    device float* dst [[buffer(1)]],
                                    constant ConvAudioParams& p [[buffer(2)]],
                                    CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long r = long(i >> 5);
        const long c = long(i & 31);
        const long ch = r / p.aud_t;
        const long t = r % p.aud_t;
        dst[i] = load_any(src, ulong((c * 2 + ch) * p.aud_t + t), p.dtype);
    }
}

kernel void dk_h3_unpack_neg_audio_from_f32(device const float* src [[buffer(0)]],
                                            device uchar* dst [[buffer(1)]],
                                            constant ConvAudioParams& p [[buffer(2)]],
                                            CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long t = long(i % ulong(p.aud_t));
        const long ch = long(i / ulong(p.aud_t)) & 1;
        const long c = long(i / ulong(2 * p.aud_t));
        store_any(dst, i, p.dtype, -src[(ch * p.aud_t + t) * 32 + c]);
    }
}

struct ConvH3VideoParams {
    ulong total;
    int vid_t;
    int orig_h;
    int orig_w;
    int hp;
    int wp;
    uint dtype;
};

// Video [24, T, H, W] (any dtype) -> FP32 rows [T * ceil(H / 2) * ceil(W / 2), 96] with columns
// (c, p, q) for the 2x2 patch, zero past the frame edge; and the negated inverse.
kernel void dk_h3_patchify_video_to_f32(device const uchar* src [[buffer(0)]],
                                        device float* dst [[buffer(1)]],
                                        constant ConvH3VideoParams& p [[buffer(2)]],
                                        CONV_ARGS) {
    CONV_LOOP(p.total) {
        const long r = long(i / 96);
        const int col = int(i % 96);
        const int w = int(r % p.wp);
        const int h = int((r / p.wp) % p.hp);
        const int t = int(r / (long(p.hp) * p.wp));
        const int yh = 2 * h + ((col >> 1) & 1);
        const int xw = 2 * w + (col & 1);
        float v = 0.0f;
        if (yh < p.orig_h && xw < p.orig_w) {
            const long off = ((long(col >> 2) * p.vid_t + t) * p.orig_h + yh) * p.orig_w + xw;
            v = load_any(src, ulong(off), p.dtype);
        }
        dst[i] = v;
    }
}

kernel void dk_h3_unpatchify_neg_video_from_f32(device const float* src [[buffer(0)]],
                                                device uchar* dst [[buffer(1)]],
                                                constant ConvH3VideoParams& p [[buffer(2)]],
                                                CONV_ARGS) {
    const long plane_hw = long(p.orig_h) * p.orig_w;
    const long plane_thw = long(p.vid_t) * plane_hw;
    CONV_LOOP(p.total) {
        const long li = long(i);
        const int xw = int(li % p.orig_w);
        const int yh = int((li / p.orig_w) % p.orig_h);
        const int t = int((li / plane_hw) % p.vid_t);
        const int c = int(li / plane_thw);
        const long r = (long(t) * p.hp + (yh >> 1)) * p.wp + (xw >> 1);
        const int col = (c * 2 + (yh & 1)) * 2 + (xw & 1);
        store_any(dst, i, p.dtype, -src[r * 96 + col]);
    }
}

// ---------------------------------------------------------------------------------------------
// Wan causal 3D im2col and 3D resampling (NTHWC BF16)
// ---------------------------------------------------------------------------------------------

struct ConvWanIm2colParams {
    long row_offset;
    ulong total;
    int t_x;
    int t_cache;
    int t_pad_zeros;
    int h_in;
    int w_in;
    int c_in;
    int t_out;
    int h_out;
    int w_out;
    int kt;
    int kh;
    int kw;
    int st;
    int sh;
    int sw;
    int pad_h_top;
    int pad_w_left;
    int has_cache;
};

// Causal im2col over the virtual frame sequence [zeros(t_pad_zeros), cache(t_cache), x(t_x)]:
// col[r, ((kt * kh + ky) * kw + kx) * c_in + ci] for output row row_offset + r. Without a cache
// buffer its frames read as zeros.
kernel void dk_wan_causal_im2col_3d_slice_bf16(device const ushort* x [[buffer(0)]],
                                               device const ushort* cache [[buffer(1)]],
                                               device ushort* col [[buffer(2)]],
                                               constant ConvWanIm2colParams& p [[buffer(3)]],
                                               CONV_ARGS) {
    const int k_col = p.kt * p.kh * p.kw * p.c_in;
    const long hw_c = long(p.h_in) * p.w_in * p.c_in;
    CONV_LOOP(p.total) {
        const int cc = int(i % ulong(k_col));
        const long out_row = p.row_offset + long(i / ulong(k_col));
        const int ci = cc % p.c_in;
        const int k_rem1 = cc / p.c_in;
        const int kwi = k_rem1 % p.kw;
        const int k_rem2 = k_rem1 / p.kw;
        const int khi = k_rem2 % p.kh;
        const int kti = k_rem2 / p.kh;
        const int ow = int(out_row % p.w_out);
        const long r1 = out_row / p.w_out;
        const int oh = int(r1 % p.h_out);
        const long r2 = r1 / p.h_out;
        const int ot = int(r2 % p.t_out);
        const long b = r2 / p.t_out;
        const int ih = oh * p.sh - p.pad_h_top + khi;
        const int iw = ow * p.sw - p.pad_w_left + kwi;
        const int it_virt = ot * p.st + kti;
        ushort v = 0;
        if (ih >= 0 && ih < p.h_in && iw >= 0 && iw < p.w_in && it_virt >= p.t_pad_zeros) {
            const int it = it_virt - p.t_pad_zeros;
            const long spatial_c = (long(ih) * p.w_in + iw) * p.c_in + ci;
            if (it < p.t_cache && p.has_cache != 0) {
                v = cache[(b * p.t_cache + it) * hw_c + spatial_c];
            } else {
                const int it_x = it - p.t_cache;
                if (it_x >= 0 && it_x < p.t_x) {
                    v = x[(b * p.t_x + it_x) * hw_c + spatial_c];
                }
            }
        }
        col[i] = v;
    }
}

struct ConvTimeUpParams {
    ulong total;
    int t_in;
    int hw;
    int c;
};

// [B, T, HW, 2C] -> [B, 2T, HW, C]: output frame 2t + s takes channel half s of input frame t.
kernel void dk_wan_time_upsample2x_interleave_bf16(device const ushort* src [[buffer(0)]],
                                                   device ushort* dst [[buffer(1)]],
                                                   constant ConvTimeUpParams& p [[buffer(2)]],
                                                   CONV_ARGS) {
    CONV_LOOP(p.total) {
        const int ci = int(i % ulong(p.c));
        const long r1 = long(i / ulong(p.c));
        const int hwi = int(r1 % p.hw);
        const long r2 = r1 / p.hw;
        const int t_out = int(r2 % (2 * p.t_in));
        const long b = r2 / (2 * p.t_in);
        const long off = ((b * p.t_in + (t_out >> 1)) * p.hw + hwi) * (2 * p.c) + (t_out & 1) * p.c + ci;
        dst[i] = src[off];
    }
}

struct ConvResample3dParams {
    ulong total;
    int t_in;
    int h_in;
    int w_in;
    int c_in;
    int c_out;
    int factor_t;
    int factor_s;
    int first_chunk;
    int add_to_dst;
};

// Wan 2.2 AvgDown3D: front-pads time to a multiple of factor_t, folds each factor_t x factor_s
// x factor_s block into channels (ci, ft, fsh, fsw) and averages groups of (c_in * factor) /
// c_out folded channels; optionally adds the previous dst value before rounding.
kernel void dk_wan_avg_down_3d_bf16(device const ushort* src [[buffer(0)]],
                                    device ushort* dst [[buffer(1)]],
                                    constant ConvResample3dParams& p [[buffer(2)]],
                                    CONV_ARGS) {
    const int pad_t = (p.factor_t - (p.t_in % p.factor_t)) % p.factor_t;
    const int t_out = (p.t_in + pad_t) / p.factor_t;
    const int h_out = p.h_in / p.factor_s;
    const int w_out = p.w_in / p.factor_s;
    const int fs2 = p.factor_s * p.factor_s;
    const int factor = p.factor_t * fs2;
    const int group_size = (p.c_in * factor) / p.c_out;
    CONV_LOOP(p.total) {
        const int co = int(i % ulong(p.c_out));
        const long r1 = long(i / ulong(p.c_out));
        const int ow = int(r1 % w_out);
        const long r2 = r1 / w_out;
        const int oh = int(r2 % h_out);
        const long r3 = r2 / h_out;
        const int ot = int(r3 % t_out);
        const long b = r3 / t_out;
        float sum = 0.0f;
        for (int g = 0; g < group_size; ++g) {
            const int flat_c = co * group_size + g;
            const int ci = flat_c / factor;
            const int rem_f = flat_c - ci * factor;
            const int ft = rem_f / fs2;
            const int rem_s = rem_f - ft * fs2;
            const int fsh = rem_s / p.factor_s;
            const int fsw = rem_s - fsh * p.factor_s;
            const int it_pad = ot * p.factor_t + ft;
            if (it_pad >= pad_t) {
                const int it = it_pad - pad_t;
                const int ih = oh * p.factor_s + fsh;
                const int iw = ow * p.factor_s + fsw;
                sum += bf16_to_f(src[(((b * p.t_in + it) * p.h_in + ih) * p.w_in + iw) * p.c_in + ci]);
            }
        }
        float mean = sum / float(group_size);
        if (p.add_to_dst != 0) {
            mean += bf16_to_f(dst[i]);
        }
        dst[i] = f_to_bf16(mean);
    }
}

// Wan 2.2 DupUp3D: the inverse fold, each output (co, ft, fsh, fsw) reading input channel
// flat / ((c_out * factor) / c_in); first_chunk drops the first factor_t - 1 output frames;
// optionally adds the previous dst value before rounding.
kernel void dk_wan_dup_up_3d_bf16(device const ushort* src [[buffer(0)]],
                                  device ushort* dst [[buffer(1)]],
                                  constant ConvResample3dParams& p [[buffer(2)]],
                                  CONV_ARGS) {
    const int t_skip = (p.first_chunk != 0) ? (p.factor_t - 1) : 0;
    const int t_out = p.t_in * p.factor_t - t_skip;
    const int h_out = p.h_in * p.factor_s;
    const int w_out = p.w_in * p.factor_s;
    const int factor = p.factor_t * p.factor_s * p.factor_s;
    const int repeats = (p.c_out * factor) / p.c_in;
    CONV_LOOP(p.total) {
        const int co = int(i % ulong(p.c_out));
        const long r1 = long(i / ulong(p.c_out));
        const int ow = int(r1 % w_out);
        const long r2 = r1 / w_out;
        const int oh = int(r2 % h_out);
        const long r3 = r2 / h_out;
        const int ot_full = int(r3 % t_out) + t_skip;
        const long b = r3 / t_out;
        const int it = ot_full / p.factor_t;
        const int ft = ot_full - it * p.factor_t;
        const int ih = oh / p.factor_s;
        const int fsh = oh - ih * p.factor_s;
        const int iw = ow / p.factor_s;
        const int fsw = ow - iw * p.factor_s;
        const int ci = (((co * p.factor_t + ft) * p.factor_s + fsh) * p.factor_s + fsw) / repeats;
        float v = bf16_to_f(src[(((b * p.t_in + it) * p.h_in + ih) * p.w_in + iw) * p.c_in + ci]);
        if (p.add_to_dst != 0) {
            v += bf16_to_f(dst[i]);
        }
        dst[i] = f_to_bf16(v);
    }
}

#undef CONV_LOOP
#undef CONV_ARGS
