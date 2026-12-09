// Direct 1D / 3D convolutions: one output element per grid-stride iteration, accumulating with
// FMA in the order of the CUDA kernels so FP32 results track them closely.

struct ConvConv1dParams {
    ulong total;
    int cin;
    int lin;
    int cout;
    int lout;
    int k;
    int stride;
    int pad_left;
    int dilation;
    int groups;
    int pad_mode;
    int has_bias;
};

// x [B, Cin, Lin], weight [Cout, Cin / groups, K] -> out [B, Cout, Lout]; positions outside the
// input read zero (pad_mode 0) or the nearest edge sample (pad_mode 1).
kernel void dk_conv1d_f32(device const float* x [[buffer(0)]],
                          device const float* weight [[buffer(1)]],
                          device const float* bias [[buffer(2)]],
                          device float* out [[buffer(3)]],
                          constant ConvConv1dParams& p [[buffer(4)]],
                          uint gid [[thread_position_in_grid]],
                          uint gsz [[threads_per_grid]]) {
    const int cin_per_g = p.cin / p.groups;
    const int cout_per_g = p.cout / p.groups;
    for (ulong i = gid; i < p.total; i += gsz) {
        const int l_out = int(i % ulong(p.lout));
        const long tmp = long(i / ulong(p.lout));
        const int c_out = int(tmp % p.cout);
        const long b = tmp / p.cout;
        const int cin_start = (c_out / cout_per_g) * cin_per_g;
        float sum = p.has_bias != 0 ? bias[c_out] : 0.0f;
        device const float* w_ptr = weight + long(c_out) * cin_per_g * p.k;
        device const float* x_b = x + b * p.cin * p.lin;
        for (int ci = 0; ci < cin_per_g; ++ci) {
            device const float* x_c = x_b + long(cin_start + ci) * p.lin;
            device const float* w_c = w_ptr + long(ci) * p.k;
            for (int k = 0; k < p.k; ++k) {
                const int l_in = l_out * p.stride - p.pad_left + k * p.dilation;
                float xv = 0.0f;
                if (l_in >= 0 && l_in < p.lin) {
                    xv = x_c[l_in];
                } else if (p.pad_mode == 1) {
                    xv = x_c[max(0, min(p.lin - 1, l_in))];
                }
                sum = fma(xv, w_c[k], sum);
            }
        }
        out[i] = sum;
    }
}

struct ConvTranspose1dParams {
    ulong total;
    float scale_mul;
    int cin;
    int lin;
    int cout;
    int lout;
    int k;
    int stride;
    int pad;
    int groups;
    int has_bias;
};

// x [B, Cin, Lin], weight [Cin, Cout / groups, K] -> out [B, Cout, Lout], where output position
// l receives x[l_in] * w[k] for every l + pad = l_in * stride + k; the sum (bias included) is
// scaled by scale_mul.
kernel void dk_conv_transpose1d_f32(device const float* x [[buffer(0)]],
                                    device const float* weight [[buffer(1)]],
                                    device const float* bias [[buffer(2)]],
                                    device float* out [[buffer(3)]],
                                    constant ConvTranspose1dParams& p [[buffer(4)]],
                                    uint gid [[thread_position_in_grid]],
                                    uint gsz [[threads_per_grid]]) {
    const int cin_per_g = p.cin / p.groups;
    const int cout_per_g = p.cout / p.groups;
    for (ulong i = gid; i < p.total; i += gsz) {
        const int l_out = int(i % ulong(p.lout));
        const long tmp = long(i / ulong(p.lout));
        const int c_out = int(tmp % p.cout);
        const long b = tmp / p.cout;
        const int c_out_local = c_out % cout_per_g;
        const int cin_start = (c_out / cout_per_g) * cin_per_g;
        float sum = p.has_bias != 0 ? bias[c_out] : 0.0f;
        device const float* x_b = x + b * p.cin * p.lin;
        const int t_shifted = l_out + p.pad;
        for (int k = 0; k < p.k; ++k) {
            const int diff = t_shifted - k;
            if (diff >= 0 && (diff % p.stride) == 0) {
                const int l_in = diff / p.stride;
                if (l_in < p.lin) {
                    for (int ci = 0; ci < cin_per_g; ++ci) {
                        const int cin_idx = cin_start + ci;
                        const float wv = weight[(long(cin_idx) * cout_per_g + c_out_local) * p.k + k];
                        sum = fma(x_b[long(cin_idx) * p.lin + l_in], wv, sum);
                    }
                }
            }
        }
        out[i] = sum * p.scale_mul;
    }
}

struct ConvKaiserParams {
    ulong total;
    int lin;
};

// BigVGAN UpSample1d (ratio 2, 12 taps): replicate pad (5, 5), depthwise transposed conv with
// stride 2, times 2, cropped [15:-15] -> [B, C, 2 Lin].
kernel void dk_upsample1d_kaiser2x12_f32(device const float* x [[buffer(0)]],
                                         device const float* filter12 [[buffer(1)]],
                                         device float* out [[buffer(2)]],
                                         constant ConvKaiserParams& p [[buffer(3)]],
                                         uint gid [[thread_position_in_grid]],
                                         uint gsz [[threads_per_grid]]) {
    const int lout = 2 * p.lin;
    for (ulong i = gid; i < p.total; i += gsz) {
        const int y_i = int(i % ulong(lout));
        device const float* x_bc = x + long(i / ulong(lout)) * p.lin;
        const int full_t = y_i + 15;
        float sum = 0.0f;
        for (int k = full_t & 1; k < 12; k += 2) {
            const int m = (full_t - k) >> 1;
            sum = fma(x_bc[max(0, min(p.lin - 1, m - 5))], filter12[k], sum);
        }
        out[i] = sum * 2.0f;
    }
}

struct ConvConv3dParams {
    ulong total;
    int cin;
    int tin;
    int hin;
    int win;
    int cout;
    int tout;
    int hout;
    int wout;
    int kt;
    int kh;
    int kw;
    int st;
    int sh;
    int sw;
    int front_pad_t;
    int pad_h_top;
    int pad_w_left;
    int reflect_spatial;
    int has_bias;
};

// FP16 x [B, Cin, T, H, W], weight [Cout, Cin, Kt, Kh, Kw] -> out [B, Cout, Tout, Hout, Wout],
// FP32 accumulation. Time is zero padded at the front; space is zero padded, or reflected once
// when reflect_spatial.
kernel void dk_conv3d_f16(device const ushort* x [[buffer(0)]],
                          device const ushort* weight [[buffer(1)]],
                          device const ushort* bias [[buffer(2)]],
                          device ushort* out [[buffer(3)]],
                          constant ConvConv3dParams& p [[buffer(4)]],
                          uint gid [[thread_position_in_grid]],
                          uint gsz [[threads_per_grid]]) {
    const long kvol = long(p.kt) * p.kh * p.kw;
    const long in_vol = long(p.tin) * p.hin * p.win;
    for (ulong i = gid; i < p.total; i += gsz) {
        const int wo = int(i % ulong(p.wout));
        const long t1 = long(i / ulong(p.wout));
        const int ho = int(t1 % p.hout);
        const long t2 = t1 / p.hout;
        const int to = int(t2 % p.tout);
        const long t3 = t2 / p.tout;
        const int co = int(t3 % p.cout);
        const long b = t3 / p.cout;
        float sum = p.has_bias != 0 ? f16_to_f(bias[co]) : 0.0f;
        device const ushort* w_co = weight + long(co) * p.cin * kvol;
        device const ushort* x_b = x + b * p.cin * in_vol;
        for (int ci = 0; ci < p.cin; ++ci) {
            device const ushort* x_c = x_b + long(ci) * in_vol;
            device const ushort* w_c = w_co + long(ci) * kvol;
            for (int kt = 0; kt < p.kt; ++kt) {
                const int ti = to * p.st - p.front_pad_t + kt;
                if (ti < 0 || ti >= p.tin) {
                    continue;
                }
                for (int kh = 0; kh < p.kh; ++kh) {
                    int hi = ho * p.sh - p.pad_h_top + kh;
                    if (p.reflect_spatial != 0) {
                        if (hi < 0) {
                            hi = -hi;
                        }
                        if (hi >= p.hin) {
                            hi = 2 * p.hin - 2 - hi;
                        }
                    } else if (hi < 0 || hi >= p.hin) {
                        continue;
                    }
                    for (int kw = 0; kw < p.kw; ++kw) {
                        int wi = wo * p.sw - p.pad_w_left + kw;
                        if (p.reflect_spatial != 0) {
                            if (wi < 0) {
                                wi = -wi;
                            }
                            if (wi >= p.win) {
                                wi = 2 * p.win - 2 - wi;
                            }
                        } else if (wi < 0 || wi >= p.win) {
                            continue;
                        }
                        const float xv = f16_to_f(x_c[(long(ti) * p.hin + hi) * p.win + wi]);
                        const float wv = f16_to_f(w_c[(kt * p.kh + kh) * p.kw + kw]);
                        sum = fma(xv, wv, sum);
                    }
                }
            }
        }
        out[i] = f_to_f16(sum);
    }
}
