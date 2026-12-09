// Metal launchers for the AnimateDiff layout changes and the context-window gather / scatter-add /
// finalize kernels in `window.metal`. Size checks and early returns follow the CUDA launchers.

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

typedef struct {
    uint64_t total;
    int32_t f;
    int32_t s;
    int32_t c;
    int32_t pe_len;
    int32_t has_pe;
} WindowAdPermuteParams;

void dk_ad_bfsc_to_bsfc_pe_bf16(const void* src_bf16, const float* pe_f32, void* dst_bf16, int b_cond, int f, int s,
                                int c, int pe_len, void* stream) {
    const int64_t total = (int64_t)b_cond * f * s * c;
    if (total <= 0) {
        return;
    }
    WindowAdPermuteParams p = {(uint64_t)total, f, s, c, pe_len, pe_f32 != NULL};
    const void* ptrs[3] = {src_bf16, pe_f32, dst_bf16};
    dk_k_linear("dk_ad_bfsc_to_bsfc_pe_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

void dk_ad_bsfc_to_bfsc_bf16(const void* src_bf16, void* dst_bf16, int b_cond, int f, int s, int c, void* stream) {
    const int64_t total = (int64_t)b_cond * f * s * c;
    if (total <= 0) {
        return;
    }
    WindowAdPermuteParams p = {(uint64_t)total, f, s, c, 0, 0};
    const void* ptrs[2] = {src_bf16, dst_bf16};
    dk_k_linear("dk_ad_bsfc_to_bfsc_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

void dk_ad_bsfc_to_bfsc_add_bf16(const void* src_bsfc_bf16, void* dst_bfsc_bf16, int b_cond, int f, int s, int c,
                                 void* stream) {
    const int64_t total_rows = (int64_t)b_cond * f * s;
    if (total_rows <= 0 || c <= 0) {
        return;
    }
    WindowAdPermuteParams p = {(uint64_t)total_rows * (uint64_t)c, f, s, c, 0, 0};
    const void* ptrs[2] = {src_bsfc_bf16, dst_bfsc_bf16};
    dk_k_linear("dk_ad_bsfc_to_bfsc_add_bf16", stream, ptrs, 2, &p, sizeof(p), p.total);
}

typedef struct {
    int32_t f;
    int32_t s;
    int32_t c;
    int32_t pe_len;
    float eps;
    int32_t has_bias;
    int32_t has_pe;
} WindowAdLnParams;

void dk_ad_ln_bfsc_to_bsfc_pe_bf16(const void* src_bfsc_bf16, const void* ln_w_bf16, const void* ln_b_bf16,
                                   const float* pe_f32, void* dst_bsfc_bf16, int b_cond, int f, int s, int c,
                                   int pe_len, float eps, void* stream) {
    const int64_t total_rows = (int64_t)b_cond * f * s;
    if (total_rows <= 0 || c <= 0) {
        return;
    }
    WindowAdLnParams p = {f, s, c, pe_len, eps, ln_b_bf16 != NULL, pe_f32 != NULL};
    const void* ptrs[5] = {src_bfsc_bf16, ln_w_bf16, ln_b_bf16, pe_f32, dst_bsfc_bf16};
    dk_k_launch("dk_ad_ln_bfsc_to_bsfc_pe_bf16", stream, ptrs, 5, &p, sizeof(p),
                MTLSizeMake((NSUInteger)total_rows, 1, 1), MTLSizeMake(128, 1, 1), 0);
}

typedef struct {
    int64_t s_c;
    uint64_t total;
    int32_t full_f;
    int32_t sub_f;
} WindowAdParams;

void dk_ad_gather_window_bf16(const void* src_bfsc_bf16, const int32_t* sub_idxs_dev, void* dst_sub_bf16, int b_cond,
                              int full_f, int sub_f, int64_t s_c, void* stream) {
    const int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (total <= 0) {
        return;
    }
    WindowAdParams p = {s_c, (uint64_t)total, full_f, sub_f};
    const void* ptrs[3] = {src_bfsc_bf16, sub_idxs_dev, dst_sub_bf16};
    dk_k_linear("dk_ad_gather_window_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

void dk_ad_scatter_add_window_f32(const void* sub_bfsc_bf16, const int32_t* sub_idxs_dev, const float* weights_f32,
                                  float* acc_val_f32, float* acc_w_f32, int b_cond, int full_f, int sub_f, int64_t s_c,
                                  void* stream) {
    const int64_t total = (int64_t)b_cond * sub_f * s_c;
    if (total <= 0) {
        return;
    }
    WindowAdParams p = {s_c, (uint64_t)total, full_f, sub_f};
    const void* ptrs[5] = {sub_bfsc_bf16, sub_idxs_dev, weights_f32, acc_val_f32, acc_w_f32};
    dk_k_linear("dk_ad_scatter_add_window_f32", stream, ptrs, 5, &p, sizeof(p), p.total);
}

void dk_ad_finalize_window_bf16(const float* acc_val_f32, const float* acc_w_f32, void* dst_bfsc_bf16, int b_cond,
                                int full_f, int64_t s_c, void* stream) {
    const int64_t total = (int64_t)b_cond * full_f * s_c;
    if (total <= 0) {
        return;
    }
    WindowAdParams p = {s_c, (uint64_t)total, full_f, 0};
    const void* ptrs[3] = {acc_val_f32, acc_w_f32, dst_bfsc_bf16};
    dk_k_linear("dk_ad_finalize_window_bf16", stream, ptrs, 3, &p, sizeof(p), p.total);
}

typedef struct {
    uint64_t total;
    int32_t outer;
    int32_t full_t;
    int32_t mid_c;
    int32_t full_h;
    int32_t full_w;
    int32_t sub_t;
    int32_t sub_t_raw;
    int32_t t_skip_front;
    int32_t sub_h;
    int32_t sub_w;
    int32_t dtype;
    int32_t has_t_idxs;
    int32_t has_h_idxs;
    int32_t has_w_idxs;
    int32_t has_t_weights;
    int32_t has_h_weights;
    int32_t has_w_weights;
} WindowNdParams;

void dk_window_gather_nd(const void* src, const int32_t* t_idxs, const int32_t* h_idxs, const int32_t* w_idxs,
                         void* dst, int outer, int full_t, int mid_c, int full_h, int full_w, int sub_t, int sub_h,
                         int sub_w, int dtype_code, void* stream) {
    const int64_t total = (int64_t)outer * sub_t * mid_c * sub_h * sub_w;
    if (total <= 0) {
        return;
    }
    WindowNdParams p = {(uint64_t)total, outer, full_t, mid_c, full_h, full_w, sub_t, sub_t, 0, sub_h, sub_w,
                        dtype_code, t_idxs != NULL, h_idxs != NULL, w_idxs != NULL, 0, 0, 0};
    const void* ptrs[5] = {src, t_idxs, h_idxs, w_idxs, dst};
    dk_k_linear("dk_window_gather_nd", stream, ptrs, 5, &p, sizeof(p), p.total);
}

void dk_window_scatter_add_nd_f32(const void* sub_src, const int32_t* t_idxs, const int32_t* h_idxs,
                                  const int32_t* w_idxs, const float* t_weights, const float* h_weights,
                                  const float* w_weights, float* acc_val_f32, float* acc_w_f32, int outer, int full_t,
                                  int mid_c, int full_h, int full_w, int sub_t, int sub_t_raw, int t_skip_front,
                                  int sub_h, int sub_w, int dtype_code, void* stream) {
    const int64_t total = (int64_t)outer * sub_t * mid_c * sub_h * sub_w;
    if (total <= 0) {
        return;
    }
    WindowNdParams p = {(uint64_t)total, outer,     full_t,         mid_c,          full_h,
                        full_w,          sub_t,     sub_t_raw,      t_skip_front,   sub_h,
                        sub_w,           dtype_code, t_idxs != NULL, h_idxs != NULL, w_idxs != NULL,
                        t_weights != NULL, h_weights != NULL, w_weights != NULL};
    const void* ptrs[9] = {sub_src, t_idxs, h_idxs, w_idxs, t_weights, h_weights, w_weights, acc_val_f32, acc_w_f32};
    dk_k_linear("dk_window_scatter_add_nd_f32", stream, ptrs, 9, &p, sizeof(p), p.total);
}

void dk_window_finalize_nd(const float* acc_val_f32, const float* acc_w_f32, void* dst, int outer, int full_t,
                           int mid_c, int full_h, int full_w, int dtype_code, void* stream) {
    const int64_t total = (int64_t)outer * full_t * mid_c * full_h * full_w;
    if (total <= 0) {
        return;
    }
    WindowNdParams p = {(uint64_t)total, outer, full_t, mid_c, full_h, full_w, 0, 0, 0, 1, 1,
                        dtype_code, 0, 0, 0, 0, 0, 0};
    const void* ptrs[3] = {acc_val_f32, acc_w_f32, dst};
    dk_k_linear("dk_window_finalize_nd", stream, ptrs, 3, &p, sizeof(p), p.total);
}
