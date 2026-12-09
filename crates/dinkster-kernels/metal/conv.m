// Metal launchers for layout conversions, im2col, patchify / unpatchify, up / down sampling and
// direct 1D / 3D convolutions (`conv.metal`, `conv_direct.metal`). Each launcher keeps the CUDA
// entry point's early returns, derives the same output extents, and translates the entry
// point's dtype code to the `load_any` / `store_any` codes (0 FP32, 1 FP16, 2 BF16).

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

// Entry points whose CUDA code is 1 = BF16, 2 = FP16, anything else FP32.
static uint32_t conv_dtype_bf16_first(int code) { return code == 1 ? 2u : (code == 2 ? 1u : 0u); }

// Entry points whose CUDA code is 0 = FP32, 1 = FP16, anything else BF16.
static uint32_t conv_dtype_f32_first(int code) { return code == 0 ? 0u : (code == 1 ? 1u : 2u); }

static void conv_linear2(const char* fn, const void* src, void* dst, const void* params, size_t length,
                         uint64_t total, void* stream) {
    const void* ptrs[2] = {src, dst};
    dk_k_linear(fn, stream, ptrs, 2, params, length, total);
}

// ---------------------------------------------------------------------------------------------
// NCHW <-> NHWC
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t c;
    int32_t hw;
    uint32_t dtype;
} DkConvLayoutParams;

void dk_nchw_to_nhwc_bf16(const void* src, void* dst_bf16, int n, int c, int hw, int in_dtype_code, void* stream) {
    const int64_t total = (int64_t)n * c * hw;
    if (total <= 0) {
        return;
    }
    DkConvLayoutParams p = {(uint64_t)total, c, hw, conv_dtype_bf16_first(in_dtype_code)};
    conv_linear2("dk_nchw_to_nhwc_bf16", src, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_nhwc_bf16_to_nchw(const void* src_bf16, void* dst, int n, int c, int hw, int out_dtype_code, void* stream) {
    const int64_t total = (int64_t)n * c * hw;
    if (total <= 0) {
        return;
    }
    DkConvLayoutParams p = {(uint64_t)total, c, hw, conv_dtype_bf16_first(out_dtype_code)};
    conv_linear2("dk_nhwc_bf16_to_nchw", src_bf16, dst, &p, sizeof(p), p.total, stream);
}

// ---------------------------------------------------------------------------------------------
// NHWC 2D im2col
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t row_offset;
    uint64_t total;
    int32_t h_in;
    int32_t w_in;
    int32_t c_in;
    int32_t h_out;
    int32_t w_out;
    int32_t kh;
    int32_t kw;
    int32_t stride_h;
    int32_t stride_w;
    int32_t pad_top;
    int32_t pad_left;
} DkConvIm2col2dParams;

void dk_im2col_2d_slice_nhwc_bf16(const void* x_bf16, void* col_bf16, int64_t row_offset, int64_t row_count, int h_in,
                                  int w_in, int c_in, int h_out, int w_out, int kh, int kw, int stride_h, int stride_w,
                                  int pad_top, int pad_left, void* stream) {
    if (row_count <= 0 || h_out <= 0 || w_out <= 0 || c_in <= 0 || kh <= 0 || kw <= 0) {
        return;
    }
    const uint64_t total = (uint64_t)row_count * (uint64_t)kh * (uint64_t)kw * (uint64_t)c_in;
    DkConvIm2col2dParams p = {row_offset, total,  h_in,     w_in,     c_in,    h_out,   w_out,
                              kh,         kw,     stride_h, stride_w, pad_top, pad_left};
    // Device pointers are buffer contents addresses, so host alignment is device alignment.
    const int vec = c_in % 8 == 0 && (((uintptr_t)x_bf16 | (uintptr_t)col_bf16) & 15) == 0 &&
                    total / 8 <= UINT32_MAX && (uint64_t)(row_offset + row_count) <= UINT32_MAX;
    if (vec) {
        conv_linear2("dk_im2col_2d_nhwc_bf16_v8", x_bf16, col_bf16, &p, sizeof(p), total / 8, stream);
    } else {
        conv_linear2("dk_im2col_2d_nhwc_bf16", x_bf16, col_bf16, &p, sizeof(p), p.total, stream);
    }
}

void dk_im2col_2d_nhwc_bf16(const void* x_bf16, void* col_bf16, int n, int h_in, int w_in, int c_in, int h_out,
                            int w_out, int kh, int kw, int stride_h, int stride_w, int pad_top, int pad_left,
                            void* stream) {
    dk_im2col_2d_slice_nhwc_bf16(x_bf16, col_bf16, 0, (int64_t)n * h_out * w_out, h_in, w_in, c_in, h_out, w_out, kh,
                                 kw, stride_h, stride_w, pad_top, pad_left, stream);
}

// ---------------------------------------------------------------------------------------------
// NHWC embedding add, 2x nearest upsample, 2x average pool
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t n;
    int32_t n_emb;
    int32_t hw;
    int32_t c;
    int32_t is_scale_shift;
} DkConvAddEmbParams;

void dk_add_emb_nhwc_bf16(void* h_bf16, const void* emb_bf16, int n, int n_emb, int hw, int c, int is_scale_shift,
                          void* stream) {
    const int64_t total = (int64_t)n * hw * c;
    if (total <= 0) {
        return;
    }
    DkConvAddEmbParams p = {(uint64_t)total, n, n_emb, hw, c, is_scale_shift};
    const void* ptrs[2] = {h_bf16, emb_bf16};
    dk_k_linear("dk_add_emb_nhwc_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t h_in;
    int32_t w_in;
    int32_t c;
} DkConvSample2xParams;

void dk_upsample2x_nearest_nhwc_bf16(const void* src_bf16, void* dst_bf16, int n, int h_in, int w_in, int c,
                                     void* stream) {
    const int64_t total = (int64_t)n * (h_in * 2) * (w_in * 2) * c;
    if (total <= 0) {
        return;
    }
    DkConvSample2xParams p = {(uint64_t)total, h_in, w_in, c};
    conv_linear2("dk_upsample2x_nearest_nhwc_bf16", src_bf16, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_avgpool2x_nhwc_bf16(const void* src_bf16, void* dst_bf16, int n, int h_in, int w_in, int c, void* stream) {
    const int64_t total = (int64_t)n * (h_in >> 1) * (w_in >> 1) * c;
    if (total <= 0) {
        return;
    }
    DkConvSample2xParams p = {(uint64_t)total, h_in, w_in, c};
    conv_linear2("dk_avgpool2x_nhwc_bf16", src_bf16, dst_bf16, &p, sizeof(p), p.total, stream);
}

// ---------------------------------------------------------------------------------------------
// Patchify / unpatchify
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t c_in;
    int32_t h_in;
    int32_t w_in;
    int32_t p;
} DkConvPatchify2dParams;

void dk_patchify_2d_nchw_f32(const float* src_nchw, float* dst_patches, int b_count, int c_in, int h_in, int w_in,
                             int patch_size, void* stream) {
    if (b_count <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || patch_size <= 0) {
        return;
    }
    const int h_p = h_in / patch_size;
    const int w_p = w_in / patch_size;
    const int64_t total = (int64_t)b_count * h_p * w_p * c_in * patch_size * patch_size;
    if (total <= 0) {
        return;
    }
    DkConvPatchify2dParams p = {(uint64_t)total, c_in, h_in, w_in, patch_size};
    conv_linear2("dk_patchify_2d_nchw_f32", src_nchw, dst_patches, &p, sizeof(p), p.total, stream);
}

typedef struct {
    uint64_t total;
    int32_t c_in;
    int32_t f_in;
    int32_t h_in;
    int32_t w_in;
    int32_t f_p;
    int32_t h_p;
    int32_t w_p;
    int32_t pt;
    int32_t ph;
    int32_t pw;
    int32_t c_innermost;
    uint32_t dtype;
} DkConvPatchify3dParams;

void dk_patchify_3d_ex_to_bf16(const void* src, void* dst_bf16, int b_count, int c_in, int f_in, int h_in, int w_in,
                               int pt, int ph, int pw, int c_innermost, int in_dtype_code, void* stream) {
    const int f_p = (f_in + pt - 1) / pt;
    const int h_p = (h_in + ph - 1) / ph;
    const int w_p = (w_in + pw - 1) / pw;
    const int64_t total = (int64_t)b_count * f_p * h_p * w_p * c_in * pt * ph * pw;
    if (total <= 0) {
        return;
    }
    DkConvPatchify3dParams p = {(uint64_t)total, c_in, f_in, h_in, w_in, f_p, h_p, w_p, pt, ph, pw, c_innermost,
                                conv_dtype_bf16_first(in_dtype_code)};
    conv_linear2("dk_patchify_3d_ex_to_bf16", src, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_patchify_3d_to_bf16(const void* src, void* dst_bf16, int b_count, int c_in, int f_in, int h_in, int w_in,
                            int pt, int ph, int pw, int in_dtype_code, void* stream) {
    dk_patchify_3d_ex_to_bf16(src, dst_bf16, b_count, c_in, f_in, h_in, w_in, pt, ph, pw, 0, in_dtype_code, stream);
}

typedef struct {
    int64_t src_b_stride;
    uint64_t total;
    int32_t c_out;
    int32_t f_out;
    int32_t h_out;
    int32_t w_out;
    int32_t h_p;
    int32_t w_p;
    int32_t pt;
    int32_t ph;
    int32_t pw;
    int32_t c_innermost;
    uint32_t dtype;
} DkConvUnpatchify3dParams;

void dk_unpatchify_3d_from_bf16(const void* src_bf16, int64_t src_b_stride, void* dst, int b_count, int c_out,
                                int f_out, int h_out, int w_out, int pt, int ph, int pw, int c_innermost,
                                int out_dtype_code, void* stream) {
    const int h_p = (h_out + ph - 1) / ph;
    const int w_p = (w_out + pw - 1) / pw;
    const int64_t total = (int64_t)b_count * c_out * f_out * h_out * w_out;
    if (total <= 0) {
        return;
    }
    DkConvUnpatchify3dParams p = {src_b_stride, (uint64_t)total, c_out, f_out, h_out, w_out, h_p, w_p, pt, ph, pw,
                                  c_innermost,  conv_dtype_bf16_first(out_dtype_code)};
    conv_linear2("dk_unpatchify_3d_from_bf16", src_bf16, dst, &p, sizeof(p), p.total, stream);
}

typedef struct {
    uint64_t total;
    int32_t c;
    int32_t t_len;
    int32_t h_in;
    int32_t w_in;
    int32_t h_p;
    int32_t w_p;
    int32_t patch_size;
    uint32_t dtype;
} DkConvWanPatchParams;

void dk_wan_ncthw_to_nthwc_patchify_bf16(const void* src, void* dst_bf16, int b_count, int c_in, int t_len, int h_in,
                                         int w_in, int patch_size, int in_dtype_code, void* stream) {
    const int h_p = h_in / patch_size;
    const int w_p = w_in / patch_size;
    const int64_t total = (int64_t)b_count * t_len * h_p * w_p * (c_in * patch_size * patch_size);
    if (total <= 0) {
        return;
    }
    DkConvWanPatchParams p = {(uint64_t)total, c_in, t_len, h_in, w_in, h_p, w_p, patch_size,
                              conv_dtype_bf16_first(in_dtype_code)};
    conv_linear2("dk_wan_ncthw_to_nthwc_patchify_bf16", src, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_wan_nthwc_unpatchify_to_ncthw(const void* src_bf16, void* dst, int b_count, int c_out, int t_len, int h_p,
                                      int w_p, int patch_size, int out_dtype_code, void* stream) {
    const int64_t total = (int64_t)b_count * c_out * t_len * (h_p * patch_size) * (w_p * patch_size);
    if (total <= 0) {
        return;
    }
    DkConvWanPatchParams p = {(uint64_t)total, c_out, t_len, h_p * patch_size, w_p * patch_size, h_p, w_p, patch_size,
                              conv_dtype_bf16_first(out_dtype_code)};
    conv_linear2("dk_wan_nthwc_unpatchify_to_ncthw", src_bf16, dst, &p, sizeof(p), p.total, stream);
}

typedef struct {
    uint64_t total;
    int64_t aud_t;
    uint32_t dtype;
} DkConvAudioParams;

void dk_ltx_audio_patchify_to_bf16(const void* src, void* dst_bf16, int64_t aud_t, int in_dtype_code, void* stream) {
    const int64_t total = aud_t * 128;
    if (total <= 0) {
        return;
    }
    DkConvAudioParams p = {(uint64_t)total, aud_t, conv_dtype_f32_first(in_dtype_code)};
    conv_linear2("dk_ltx_audio_patchify_to_bf16", src, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_ltx_audio_unpatchify_from_bf16(const void* src_bf16, void* dst, int64_t aud_t, int out_dtype_code,
                                       void* stream) {
    const int64_t total = aud_t * 128;
    if (total <= 0) {
        return;
    }
    DkConvAudioParams p = {(uint64_t)total, aud_t, conv_dtype_f32_first(out_dtype_code)};
    conv_linear2("dk_ltx_audio_unpatchify_from_bf16", src_bf16, dst, &p, sizeof(p), p.total, stream);
}

void dk_h3_pack_audio_to_f32(const void* src, float* dst_f32, int aud_t, int in_dtype_code, void* stream) {
    const int64_t total = (int64_t)2 * aud_t * 32;
    if (total <= 0) {
        return;
    }
    DkConvAudioParams p = {(uint64_t)total, aud_t, conv_dtype_f32_first(in_dtype_code)};
    conv_linear2("dk_h3_pack_audio_to_f32", src, dst_f32, &p, sizeof(p), p.total, stream);
}

void dk_h3_unpack_neg_audio_from_f32(const float* src_f32, void* dst, int aud_t, int out_dtype_code, void* stream) {
    const int64_t total = (int64_t)32 * 2 * aud_t;
    if (total <= 0) {
        return;
    }
    DkConvAudioParams p = {(uint64_t)total, aud_t, conv_dtype_f32_first(out_dtype_code)};
    conv_linear2("dk_h3_unpack_neg_audio_from_f32", src_f32, dst, &p, sizeof(p), p.total, stream);
}

typedef struct {
    uint64_t total;
    int32_t vid_t;
    int32_t orig_h;
    int32_t orig_w;
    int32_t hp;
    int32_t wp;
    uint32_t dtype;
} DkConvH3VideoParams;

void dk_h3_patchify_video_to_f32(const void* src, float* dst_f32, int vid_t, int orig_h, int orig_w,
                                 int in_dtype_code, void* stream) {
    const int hp = (orig_h + 1) / 2;
    const int wp = (orig_w + 1) / 2;
    const int64_t total = (int64_t)vid_t * hp * wp * 96;
    if (total <= 0) {
        return;
    }
    DkConvH3VideoParams p = {(uint64_t)total, vid_t, orig_h, orig_w, hp, wp, conv_dtype_f32_first(in_dtype_code)};
    conv_linear2("dk_h3_patchify_video_to_f32", src, dst_f32, &p, sizeof(p), p.total, stream);
}

void dk_h3_unpatchify_neg_video_from_f32(const float* src_f32, void* dst, int vid_t, int orig_h, int orig_w,
                                         int out_dtype_code, void* stream) {
    const int hp = (orig_h + 1) / 2;
    const int wp = (orig_w + 1) / 2;
    const int64_t total = (int64_t)24 * vid_t * orig_h * orig_w;
    if (total <= 0) {
        return;
    }
    DkConvH3VideoParams p = {(uint64_t)total, vid_t, orig_h, orig_w, hp, wp, conv_dtype_f32_first(out_dtype_code)};
    conv_linear2("dk_h3_unpatchify_neg_video_from_f32", src_f32, dst, &p, sizeof(p), p.total, stream);
}

// ---------------------------------------------------------------------------------------------
// Wan causal 3D im2col and 3D resampling
// ---------------------------------------------------------------------------------------------

typedef struct {
    int64_t row_offset;
    uint64_t total;
    int32_t t_x;
    int32_t t_cache;
    int32_t t_pad_zeros;
    int32_t h_in;
    int32_t w_in;
    int32_t c_in;
    int32_t t_out;
    int32_t h_out;
    int32_t w_out;
    int32_t kt;
    int32_t kh;
    int32_t kw;
    int32_t st;
    int32_t sh;
    int32_t sw;
    int32_t pad_h_top;
    int32_t pad_w_left;
    int32_t has_cache;
} DkConvWanIm2colParams;

void dk_wan_causal_im2col_3d_slice_bf16(const void* x_bf16, int t_x, const void* cache_bf16, int t_cache,
                                        void* col_bf16, int64_t row_offset, int64_t row_count, int t_pad_zeros,
                                        int h_in, int w_in, int c_in, int t_out, int h_out, int w_out, int kt, int kh,
                                        int kw, int st, int sh, int sw, int pad_h_top, int pad_w_left, void* stream) {
    const int k_col = kt * kh * kw * c_in;
    const int64_t total = row_count * (int64_t)k_col;
    if (total <= 0) {
        return;
    }
    DkConvWanIm2colParams p = {row_offset, (uint64_t)total, t_x,   t_cache,   t_pad_zeros, h_in,
                               w_in,       c_in,            t_out, h_out,     w_out,       kt,
                               kh,         kw,              st,    sh,        sw,          pad_h_top,
                               pad_w_left, cache_bf16 != NULL};
    const void* ptrs[3] = {x_bf16, cache_bf16, col_bf16};
    dk_k_linear("dk_wan_causal_im2col_3d_slice_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t t_in;
    int32_t hw;
    int32_t c;
} DkConvTimeUpParams;

void dk_wan_time_upsample2x_interleave_bf16(const void* src_bf16, void* dst_bf16, int b_count, int t_in, int hw, int c,
                                            void* stream) {
    const int64_t total = (int64_t)b_count * (2 * t_in) * hw * c;
    if (total <= 0) {
        return;
    }
    DkConvTimeUpParams p = {(uint64_t)total, t_in, hw, c};
    conv_linear2("dk_wan_time_upsample2x_interleave_bf16", src_bf16, dst_bf16, &p, sizeof(p), p.total, stream);
}

typedef struct {
    uint64_t total;
    int32_t t_in;
    int32_t h_in;
    int32_t w_in;
    int32_t c_in;
    int32_t c_out;
    int32_t factor_t;
    int32_t factor_s;
    int32_t first_chunk;
    int32_t add_to_dst;
} DkConvResample3dParams;

void dk_wan_avg_down_3d_bf16(const void* src_bf16, void* dst_bf16, int b_count, int t_in, int h_in, int w_in,
                             int c_in, int c_out, int factor_t, int factor_s, int add_to_dst, void* stream) {
    const int pad_t = (factor_t - (t_in % factor_t)) % factor_t;
    const int t_out = (t_in + pad_t) / factor_t;
    const int64_t total = (int64_t)b_count * t_out * (h_in / factor_s) * (w_in / factor_s) * c_out;
    if (total <= 0) {
        return;
    }
    DkConvResample3dParams p = {(uint64_t)total, t_in, h_in, w_in, c_in, c_out, factor_t, factor_s, 0, add_to_dst};
    conv_linear2("dk_wan_avg_down_3d_bf16", src_bf16, dst_bf16, &p, sizeof(p), p.total, stream);
}

void dk_wan_dup_up_3d_bf16(const void* src_bf16, void* dst_bf16, int b_count, int t_in, int h_in, int w_in, int c_in,
                           int c_out, int factor_t, int factor_s, int first_chunk, int add_to_dst, void* stream) {
    const int t_skip = (first_chunk != 0) ? (factor_t - 1) : 0;
    const int t_out = t_in * factor_t - t_skip;
    const int64_t total = (int64_t)b_count * t_out * (h_in * factor_s) * (w_in * factor_s) * c_out;
    if (total <= 0) {
        return;
    }
    DkConvResample3dParams p = {(uint64_t)total, t_in,     h_in,     w_in,        c_in,
                                c_out,           factor_t, factor_s, first_chunk, add_to_dst};
    conv_linear2("dk_wan_dup_up_3d_bf16", src_bf16, dst_bf16, &p, sizeof(p), p.total, stream);
}

// ---------------------------------------------------------------------------------------------
// Direct 1D / 3D convolutions
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint64_t total;
    int32_t cin;
    int32_t lin;
    int32_t cout;
    int32_t lout;
    int32_t k;
    int32_t stride;
    int32_t pad_left;
    int32_t dilation;
    int32_t groups;
    int32_t pad_mode;
    int32_t has_bias;
} DkConvConv1dParams;

void dk_conv1d_f32(const float* x, const float* weight, const float* bias, float* out, int B, int Cin, int Lin,
                   int Cout, int Lout, int K, int stride, int pad_left, int dilation, int groups, int pad_mode,
                   void* stream) {
    const int64_t total = (int64_t)B * Cout * Lout;
    if (total <= 0) {
        return;
    }
    DkConvConv1dParams p = {(uint64_t)total, Cin,    Lin,      Cout,     Lout,     K,
                            stride,          pad_left, dilation, groups, pad_mode, bias != NULL};
    const void* ptrs[4] = {x, weight, bias, out};
    dk_k_linear("dk_conv1d_f32", stream, ptrs, 4, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    float scale_mul;
    int32_t cin;
    int32_t lin;
    int32_t cout;
    int32_t lout;
    int32_t k;
    int32_t stride;
    int32_t pad;
    int32_t groups;
    int32_t has_bias;
} DkConvTranspose1dParams;

void dk_conv_transpose1d_f32(const float* x, const float* weight, const float* bias, float* out, int B, int Cin,
                             int Lin, int Cout, int Lout, int K, int stride, int pad, int groups, float scale_mul,
                             void* stream) {
    const int64_t total = (int64_t)B * Cout * Lout;
    if (total <= 0) {
        return;
    }
    DkConvTranspose1dParams p = {(uint64_t)total, scale_mul, Cin, Lin, Cout, Lout, K, stride, pad, groups,
                                 bias != NULL};
    const void* ptrs[4] = {x, weight, bias, out};
    dk_k_linear("dk_conv_transpose1d_f32", stream, ptrs, 4, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t lin;
} DkConvKaiserParams;

void dk_upsample1d_kaiser2x12_f32(const float* x, const float* filter12, float* out, int B, int C, int Lin,
                                  void* stream) {
    const int64_t total = (int64_t)B * C * (2 * Lin);
    if (total <= 0) {
        return;
    }
    DkConvKaiserParams p = {(uint64_t)total, Lin};
    const void* ptrs[3] = {x, filter12, out};
    dk_k_linear("dk_upsample1d_kaiser2x12_f32", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t cin;
    int32_t tin;
    int32_t hin;
    int32_t win;
    int32_t cout;
    int32_t tout;
    int32_t hout;
    int32_t wout;
    int32_t kt;
    int32_t kh;
    int32_t kw;
    int32_t st;
    int32_t sh;
    int32_t sw;
    int32_t front_pad_t;
    int32_t pad_h_top;
    int32_t pad_w_left;
    int32_t reflect_spatial;
    int32_t has_bias;
} DkConvConv3dParams;

void dk_conv3d_f16(const void* x, const void* weight, const void* bias, void* out, int B, int Cin, int Tin, int Hin,
                   int Win, int Cout, int Tout, int Hout, int Wout, int Kt, int Kh, int Kw, int st, int sh, int sw,
                   int front_pad_t, int pad_h_top, int pad_w_left, int reflect_spatial, void* stream) {
    const int64_t total = (int64_t)B * Cout * Tout * Hout * Wout;
    if (total <= 0) {
        return;
    }
    DkConvConv3dParams p = {(uint64_t)total, Cin, Tin, Hin, Win, Cout, Tout, Hout, Wout, Kt, Kh, Kw, st, sh, sw,
                            front_pad_t, pad_h_top, pad_w_left, reflect_spatial, bias != NULL};
    const void* ptrs[4] = {x, weight, bias, out};
    dk_k_linear("dk_conv3d_f16", stream, ptrs, 4, &p, sizeof(p), p.total);
}
