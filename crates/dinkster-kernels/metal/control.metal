// ControlNet-style residual injection: scaled, masked accumulation of a control signal into
// the hidden state, and per-channel AdaIN style transfer blended by a spatial mask.

// Bilinear sample (align_corners = false) of mask plane `mf` at destination pixel (yi, xi).
inline float sample_mask_bilinear(device const float* mask, int mf, int h_mask, int w_mask, int h_dst, int w_dst,
                                  int yi, int xi) {
    device const float* plane = mask + long(mf) * h_mask * w_mask;
    if (h_mask == h_dst && w_mask == w_dst) {
        return plane[yi * w_mask + xi];
    }
    const float fy = (float(yi) + 0.5f) * (float(h_mask) / float(h_dst)) - 0.5f;
    const float fx = (float(xi) + 0.5f) * (float(w_mask) / float(w_dst)) - 0.5f;
    int y0 = int(floor(fy));
    int x0 = int(floor(fx));
    const float wy = fy - float(y0);
    const float wx = fx - float(x0);
    const int y1 = clamp(y0 + 1, 0, h_mask - 1);
    const int x1 = clamp(x0 + 1, 0, w_mask - 1);
    y0 = clamp(y0, 0, h_mask - 1);
    x0 = clamp(x0, 0, w_mask - 1);
    const float v00 = plane[y0 * w_mask + x0];
    const float v01 = plane[y0 * w_mask + x1];
    const float v10 = plane[y1 * w_mask + x0];
    const float v11 = plane[y1 * w_mask + x1];
    const float top = v00 + wx * (v01 - v00);
    const float bot = v10 + wx * (v11 - v10);
    return top + wy * (bot - top);
}

struct AccumControlParams {
    long src_b_stride;
    long dst_b_stride;
    long dst_tok_offset;
    ulong total;
    float scalar_block_weight;
    int block_idx;
    int src_b;
    int f;
    int h_dst;
    int w_dst;
    int c;
    int mask_f;
    int h_mask;
    int w_mask;
    int accumulate;
    int has_lane_frame_scales;
    int has_block_weights;
    int has_mask;
};

// dst[lane, dst_tok_offset + tok, ch] (+)= scale * src[lane % src_b, tok, ch], where the scale is
// the lane/frame scale times the block weight times the bilinear mask at the token's pixel.
kernel void dk_accum_modulated_control_bf16(device const ushort* src [[buffer(0)]],
                                            device ushort* dst [[buffer(1)]],
                                            device const float* lane_frame_scales [[buffer(2)]],
                                            device const float* block_weights [[buffer(3)]],
                                            device const float* mask [[buffer(4)]],
                                            constant AccumControlParams& p [[buffer(5)]],
                                            uint gid [[thread_position_in_grid]],
                                            uint gsz [[threads_per_grid]]) {
    const int hw = p.h_dst * p.w_dst;
    const int fhw = p.f * hw;
    for (ulong idx = gid; idx < p.total; idx += gsz) {
        const int ch = int(idx % ulong(p.c));
        const ulong rem = idx / ulong(p.c);
        const int tok = int(rem % ulong(fhw));
        const int lane = int(rem / ulong(fhw));
        const int fi = tok / hw;
        const int sp = tok - fi * hw;

        float sc = p.has_lane_frame_scales != 0 ? lane_frame_scales[lane * p.f + fi] : 1.0f;
        sc *= p.has_block_weights != 0 ? block_weights[p.block_idx] : p.scalar_block_weight;
        if (p.has_mask != 0 && p.mask_f > 0 && p.h_mask > 0 && p.w_mask > 0) {
            const int yi = sp / p.w_dst;
            const int xi = sp - yi * p.w_dst;
            sc *= sample_mask_bilinear(mask, fi % p.mask_f, p.h_mask, p.w_mask, p.h_dst, p.w_dst, yi, xi);
        }
        if (p.accumulate != 0 && sc == 0.0f) {
            continue;
        }
        const int s_lane = p.src_b <= 1 ? 0 : lane % p.src_b;
        const long s_off = long(s_lane) * p.src_b_stride + long(tok) * p.c + ch;
        const long d_off = long(lane) * p.dst_b_stride + (p.dst_tok_offset + tok) * p.c + ch;
        float val = sc * bf16_to_f(src[s_off]);
        if (p.accumulate != 0) {
            val += bf16_to_f(dst[d_off]);
        }
        dst[d_off] = f_to_bf16(val);
    }
}

struct AdainParams {
    long x_b_stride;
    long ref_b_stride;
    float scalar_block_weight;
    float eps;
    int block_idx;
    int ref_b;
    int h_dst;
    int w_dst;
    int s_ref;
    int c;
    int h_mask;
    int w_mask;
    int has_lane_scales;
    int has_block_weights;
    int has_mask;
};

// One 256-thread group per (lane, channel): normalizes x's channel to the reference channel's mean
// and standard deviation and blends toward it by alpha times the mask (plane 0).
kernel void dk_adain_spatial_blend_bf16(device ushort* x [[buffer(0)]],
                                        device const ushort* ref [[buffer(1)]],
                                        device const float* lane_scales [[buffer(2)]],
                                        device const float* block_weights [[buffer(3)]],
                                        device const float* mask [[buffer(4)]],
                                        constant AdainParams& p [[buffer(5)]],
                                        uint2 tg [[threadgroup_position_in_grid]],
                                        uint tid [[thread_index_in_threadgroup]],
                                        uint sg [[simdgroup_index_in_threadgroup]],
                                        uint sl [[thread_index_in_simdgroup]]) {
    threadgroup float4 red[8];
    const int lane = int(tg.x);
    const int ch = int(tg.y);
    float alpha = p.has_lane_scales != 0 ? lane_scales[lane] : 1.0f;
    alpha *= p.has_block_weights != 0 ? block_weights[p.block_idx] : p.scalar_block_weight;
    const int s_x = p.h_dst * p.w_dst;
    if (fabs(alpha) < 1e-8f || s_x <= 0 || p.s_ref <= 0) {
        return;
    }
    const int r_lane = p.ref_b <= 1 ? 0 : lane % p.ref_b;
    device ushort* xb = x + long(lane) * p.x_b_stride + ch;
    device const ushort* rb = ref + long(r_lane) * p.ref_b_stride + ch;

    float4 acc = float4(0.0f);
    for (int s = int(tid); s < s_x; s += 256) {
        const float v = bf16_to_f(xb[long(s) * p.c]);
        acc.x += v;
        acc.y += v * v;
    }
    for (int s = int(tid); s < p.s_ref; s += 256) {
        const float v = bf16_to_f(rb[long(s) * p.c]);
        acc.z += v;
        acc.w += v * v;
    }
    acc = simd_sum(acc);
    if (sl == 0) {
        red[sg] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float4 t = float4(0.0f);
        for (int i = 0; i < 8; ++i) {
            t += red[i];
        }
        const float mu_x = t.x / float(s_x);
        const float var_x = max(0.0f, t.y / float(s_x) - mu_x * mu_x);
        const float mu_r = t.z / float(p.s_ref);
        const float var_r = max(0.0f, t.w / float(p.s_ref) - mu_r * mu_r);
        red[0] = float4(mu_x, rsqrt(var_x + p.eps), mu_r, sqrt(var_r + p.eps));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float4 st = red[0];
    for (int s = int(tid); s < s_x; s += 256) {
        float a = alpha;
        if (p.has_mask != 0 && p.h_mask > 0 && p.w_mask > 0) {
            const int yi = s / p.w_dst;
            const int xi = s - yi * p.w_dst;
            a *= sample_mask_bilinear(mask, 0, p.h_mask, p.w_mask, p.h_dst, p.w_dst, yi, xi);
        }
        const float xv = bf16_to_f(xb[long(s) * p.c]);
        const float styled = (xv - st.x) * st.y * st.w + st.z;
        xb[long(s) * p.c] = f_to_bf16(xv + a * (styled - xv));
    }
}
