// Implicit-GEMM convolution over NTHWC BF16 on the XMX matrix engines with 2D block reads, for
// c_in a multiple of 32 and w_out a multiple of 8. Same contract as implicit_conv_bf16 in
// conv_layout.cl: out[m, n] = sum_k col[m, k] * w[n, k] + bias[n] + resid_scale * resid[m, n],
// rows m are output pixels (b, t, h, w), k runs over (kt, kh, kw, c_in) with c_in innermost, the
// temporal sequence of batch item b is [zeros(t_pad_zeros), cache(t_cache), x(t_x)], products
// accumulate in FP32 and out is rounded to BF16 once. resid may alias out.
//
// Each sub-group owns 64 output pixels x 32 output channels (8 x 2 DPAS blocks of 8 x 16, in 256
// registers per thread) and steps K by 32 channels of one filter tap. Its pixels split into groups
// of `rows` (8, 16 or 32, dividing w_out) consecutive pixels of one output row; for a tap, the
// input pixels a group reads lie on one input row at a fixed stride, so 2D block reads of `rows`
// rows x 16 channels gather its A operands: the surface is that input row with a pitch of stride x
// c_in elements, and taps that fall left or right of the row land outside the surface, which the
// read returns as zeros (the padding). Groups whose tap row or frame lies outside the input read a
// block outside the surface instead. B operands come from transposed 32-bit reads of the
// [c_out, K] weights, already in VNNI order, which the work-group prefetches CV_PREFETCH K steps
// ahead. Work-groups of wg_m x wg_n sub-groups run in bands of CV_GROUP_M row tiles so the ones
// running at the same time share input rows and weights in the L2 cache.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)

#define CV_PREFETCH 3
#define CV_GROUP_M 4

// Reads `rows` (8, 16 or 32) pixels x 16 channels: one channel per work-item, one row per element.
__attribute__((always_inline))
inline void cv_read_a(const __global ushort* base, int width, int height, int pitch, int2 coord,
                      __private ushort* dst, const int rows) {
    if (rows == 32) {
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)base, width, height, pitch, coord, dst);
    } else if (rows == 16) {
        intel_sub_group_2d_block_read_16b_16r16x1c((__global void*)base, width, height, pitch, coord, dst);
    } else {
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)base, width, height, pitch, coord, dst);
    }
}

// Surface of each pixel group for one filter tap: input pixel iw = ow * sw + kwi - pad_w_left is
// row (iw - phase) / sw of the surface that starts at pixel phase of the input row. A group whose
// tap row or frame lies outside the input reads rows -64 .. -33 of a valid surface, all zeros.
__attribute__((always_inline))
inline void cv_tap_bases(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache, int h_in,
                         int w_in, int c_in, int sw, int pad_w_left, long frame, const int* g_b, const int* g_t,
                         const int* g_h, const int* g_w, int kti, int khi, int kwi, const __global ushort** g_base,
                         int* g_y, int* a_height, const int ngroups) {
    const int dw = kwi - pad_w_left;
    const int phase = ((dw % sw) + sw) % sw;
    const int y_off = (dw - phase) / sw;
    *a_height = (w_in - phase + sw - 1) / sw;
    __attribute__((opencl_unroll_hint))
    for (int g = 0; g < ngroups; ++g) {
        const int ih = g_h[g] + khi;
        const int it = g_t[g] + kti;
        const __global ushort* f = 0;
        if ((uint)ih < (uint)h_in && it >= 0) {
            if (it < t_cache) {
                if (cache) f = cache + ((long)g_b[g] * t_cache + it) * frame;
            } else if (it - t_cache < t_x) {
                f = x + ((long)g_b[g] * t_x + (it - t_cache)) * frame;
            }
        }
        g_base[g] = f ? f + ((long)ih * w_in + phase) * c_in : x;
        g_y[g] = f ? g_w[g] + y_off : -64;
    }
}

// One 32-deep K step (channels ci0 .. ci0 + 31 of one tap, weight column k) of the 64 x 32 tile.
__attribute__((always_inline))
inline void cv_step(float8 acc[8][2], const __global ushort* w, int w_pitch, int c_out, int k, int n0, int ci0,
                    const __global ushort** g_base, const int* g_y, int a_width, int a_height, int a_pitch,
                    const int rows) {
    const int ngroups = 64 / rows;
    // A: channels ci0 + 16 h .. + 15 of pixel group g; single-block reads measured faster than
    // two-block ones.
    ushort a_raw[8][2][32];
    __attribute__((opencl_unroll_hint))
    for (int g = 0; g < ngroups; ++g)
        __attribute__((opencl_unroll_hint))
        for (int h = 0; h < 2; ++h)
            cv_read_a(g_base[g], a_width, a_height, a_pitch, (int2)(ci0 + 16 * h, g_y[g]), a_raw[g][h], rows);
    // B: weight rows n0 + 16 j .. + 15 and K step h, transposed into VNNI pairs.
    uint b_raw[2][2][8];
    __attribute__((opencl_unroll_hint))
    for (int h = 0; h < 2; ++h)
        __attribute__((opencl_unroll_hint))
        for (int j = 0; j < 2; ++j)
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)w, w_pitch, c_out, w_pitch,
                                                                (int2)(k / 2 + 8 * h, n0 + 16 * j), b_raw[h][j]);
    __attribute__((opencl_unroll_hint))
    for (int h = 0; h < 2; ++h) {
        const int8 b0 = as_int8(vload8(0, b_raw[h][0]));
        const int8 b1 = as_int8(vload8(0, b_raw[h][1]));
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 8; ++i) {
            const int g = i * 8 / rows;
            const int q = i % (rows / 8);
            const short8 a = as_short8(vload8(0, a_raw[g][h] + 8 * q));
            acc[i][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc[i][0]);
            acc[i][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc[i][1]);
        }
    }
}

__attribute__((always_inline))
inline void conv_xmx2d_body(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache,
                            int t_pad_zeros, const __global ushort* w, const __global float* bias,
                            const __global ushort* resid, float resid_scale, __global ushort* out,
                            int m_total, int h_in, int w_in, int c_in, int c_out, int t_out, int h_out,
                            int w_out, int kt, int kh, int kw, int s_t, int sh, int sw, int pad_h_top,
                            int pad_w_left, int block_store, const int wg_m, const int wg_n,
                            const int rows) {
    const int ngroups = 64 / rows;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int nsg = wg_m * wg_n;
    const int tile_m = 64 * wg_m;
    const int tile_n = 32 * wg_n;
    const int m_tiles = (m_total + tile_m - 1) / tile_m;
    const int n_tiles = (c_out + tile_n - 1) / tile_n;
    const int gid = get_group_id(0);
    const int band = CV_GROUP_M * n_tiles;
    const int first_m = (gid / band) * CV_GROUP_M;
    const int band_m = min(m_tiles - first_m, CV_GROUP_M);
    const int in_band = gid % band;
    const int mb = (first_m + in_band % band_m) * tile_m;
    const int nb = (in_band / band_m) * tile_n;
    const int m0 = mb + (sg % wg_m) * 64;
    const int n0 = nb + (sg / wg_m) * 32;

    const int k_total = kt * kh * kw * c_in;
    const int w_pitch = k_total * 2;
    const int pb_rows = tile_n / nsg;
    const int pb0 = nb + sg * pb_rows;
    for (int s = 0; s < CV_PREFETCH; ++s)
        for (int r = 0; r < pb_rows; r += 8)
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)w, w_pitch, c_out, w_pitch, (int2)(32 * s, pb0 + r));

    // Output position of each pixel group; a group past the end gets a time index that no tap
    // can bring inside the sequence.
    int g_b[8], g_t[8], g_h[8], g_w[8];
    __attribute__((opencl_unroll_hint))
    for (int g = 0; g < ngroups; ++g) {
        const int m = m0 + g * rows;
        const int ow = m % w_out;
        const int r1 = m / w_out;
        const int oh = r1 % h_out;
        const int r2 = r1 / h_out;
        g_w[g] = ow;
        g_h[g] = oh * sh - pad_h_top;
        g_t[g] = m < m_total ? (r2 % t_out) * s_t - t_pad_zeros : -(1 << 28);
        g_b[g] = r2 / t_out;
    }
    const long frame = (long)h_in * w_in * c_in;
    const int a_width = c_in * 2;
    const int a_pitch = sw * c_in * 2;

    float8 acc[8][2];
    __attribute__((opencl_unroll_hint))
    for (int i = 0; i < 8; ++i) {
        acc[i][0] = (float8)(0.0f);
        acc[i][1] = (float8)(0.0f);
    }

    int k = 0;
    for (int kti = 0; kti < kt; ++kti)
        for (int khi = 0; khi < kh; ++khi)
            for (int kwi = 0; kwi < kw; ++kwi) {
                const __global ushort* g_base[8];
                int g_y[8];
                int a_height;
                cv_tap_bases(x, t_x, cache, t_cache, h_in, w_in, c_in, sw, pad_w_left, frame, g_b, g_t, g_h, g_w,
                             kti, khi, kwi, g_base, g_y, &a_height, ngroups);
                for (int ci0 = 0; ci0 < c_in; ci0 += 32, k += 32) {
                    const int kp = k + 32 * CV_PREFETCH;
                    if (kp < k_total)
                        for (int r = 0; r < pb_rows; r += 8)
                            intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)w, w_pitch, c_out, w_pitch,
                                                                         (int2)(kp, pb0 + r));
                    cv_step(acc, w, w_pitch, c_out, k, n0, ci0, g_base, g_y, a_width, a_height, a_pitch, rows);
                }
            }

    const bool has_resid = resid && resid_scale != 0.0f;
    if (block_store) {
        // 2D block writes (and residual reads) of each 8 x 16 accumulator block, which match the
        // DPAS result layout; the hardware drops rows past m_total and columns past c_out.
        const int o_pitch = c_out * 2;
        __attribute__((opencl_unroll_hint))
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 16 * j + lane;
            const float bv = (bias && n < c_out) ? bias[n] : 0.0f;
            __attribute__((opencl_unroll_hint))
            for (int i = 0; i < 8; ++i) {
                const int2 coord = (int2)(n0 + 16 * j, m0 + 8 * i);
                float8 v = acc[i][j] + bv;
                if (has_resid) {
                    ushort r[8];
                    intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)resid, o_pitch, m_total, o_pitch, coord, r);
                    v += resid_scale * as_float8(convert_uint8(vload8(0, r)) << 16);
                }
                ushort o[8];
                vstore8(intel_convert_bfloat168_as_ushort8(v), 0, o);
                intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)out, o_pitch, m_total, o_pitch, coord, o);
            }
        }
        return;
    }
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 16 * j + lane;
        const bool n_ok = n < c_out;
        const float bv = (bias && n_ok) ? bias[n] : 0.0f;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 8; ++i) {
            const float8 t = acc[i][j];
            const float vals[8] = {t.s0, t.s1, t.s2, t.s3, t.s4, t.s5, t.s6, t.s7};
            __attribute__((opencl_unroll_hint))
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + 8 * i + r;
                if (n_ok && m < m_total) {
                    const long o = (long)m * c_out + n;
                    float v = vals[r] + bv;
                    if (has_resid) v += resid_scale * ldb(resid, o);
                    stb(out, o, v);
                }
            }
        }
    }
}

#define CONV_XMX2D_KERNEL(NAME, WG_M, WG_N, ROWS)                                                                         \
    __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * WG_M * WG_N, 1, 1)))     \
    __kernel void NAME(const __global ushort* x, int t_x, const __global ushort* cache, int t_cache, int t_pad_zeros,  \
                       const __global ushort* w, const __global float* bias, const __global ushort* resid,            \
                       float resid_scale, __global ushort* out, int m_total, int h_in, int w_in, int c_in, int c_out, \
                       int t_out, int h_out, int w_out, int kt, int kh, int kw, int s_t, int sh, int sw,               \
                       int pad_h_top, int pad_w_left, int block_store) {                                               \
        conv_xmx2d_body(x, t_x, cache, t_cache, t_pad_zeros, w, bias, resid, resid_scale, out, m_total, h_in, w_in,   \
                        c_in, c_out, t_out, h_out, w_out, kt, kh, kw, s_t, sh, sw, pad_h_top, pad_w_left,             \
                        block_store, WG_M, WG_N, ROWS);                                                                           \
    }

CONV_XMX2D_KERNEL(conv_xmx2d_r32_4x4, 4, 4, 32)
CONV_XMX2D_KERNEL(conv_xmx2d_r16_4x4, 4, 4, 16)
CONV_XMX2D_KERNEL(conv_xmx2d_r8_4x4, 4, 4, 8)
CONV_XMX2D_KERNEL(conv_xmx2d_r32_4x5, 4, 5, 32)
CONV_XMX2D_KERNEL(conv_xmx2d_r16_4x5, 4, 5, 16)
CONV_XMX2D_KERNEL(conv_xmx2d_r8_4x5, 4, 5, 8)

#endif
