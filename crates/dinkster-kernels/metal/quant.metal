// Quantized weight decoding (FP8, MXFP8, GGUF), activation smoothing, MXFP8 activation
// quantization into the swizzled scale layout, and the M = 1 low-rank (SVD) residual.

inline float half_bytes_to_f(device const uchar* p) { return float(as_type<half>(ushort(p[0] | (p[1] << 8)))); }

constant char kIq4nlValues[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void k4_scale_min(int j, device const uchar* q, thread float& sc, thread float& mn) {
    if (j < 4) {
        sc = float(q[j] & 63u);
        mn = float(q[j + 4] & 63u);
    } else {
        sc = float((q[j + 4] & 0x0fu) | ((q[j - 4] >> 6) << 4));
        mn = float((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Element `e` of one GGUF block. Every layout stores element e = outer * 32 + lane, with the
// per-lane field positions of the ggml reference decoders.
inline float gguf_value(device const uchar* blk, uint type, int e) {
    const int lane = e & 31;
    const int outer = e >> 5;
    const int nib_lo = lane < 16;
    switch (type) {
    case 8u: // Q8_0
        return float(as_type<char>(blk[2 + lane])) * half_bytes_to_f(blk);
    case 2u: { // Q4_0
        const uchar b = blk[2 + (lane & 15)];
        return float(int(nib_lo ? (b & 0x0fu) : (b >> 4)) - 8) * half_bytes_to_f(blk);
    }
    case 3u: { // Q4_1
        const uchar b = blk[4 + (lane & 15)];
        return float(nib_lo ? (b & 0x0fu) : (b >> 4)) * half_bytes_to_f(blk) + half_bytes_to_f(blk + 2);
    }
    case 6u: { // Q5_0
        const uint qh = uint(blk[2]) | uint(blk[3]) << 8 | uint(blk[4]) << 16 | uint(blk[5]) << 24;
        const uchar b = blk[6 + (lane & 15)];
        const int q = int(nib_lo ? (b & 0x0fu) : (b >> 4)) | int(((qh >> lane) & 1u) << 4);
        return float(q - 16) * half_bytes_to_f(blk);
    }
    case 7u: { // Q5_1
        const uint qh = uint(blk[4]) | uint(blk[5]) << 8 | uint(blk[6]) << 16 | uint(blk[7]) << 24;
        const uchar b = blk[8 + (lane & 15)];
        const int q = int(nib_lo ? (b & 0x0fu) : (b >> 4)) | int(((qh >> lane) & 1u) << 4);
        return float(q) * half_bytes_to_f(blk) + half_bytes_to_f(blk + 2);
    }
    case 12u:   // Q4_K
    case 13u: { // Q5_K
        const int chunk = outer >> 1;
        const int hi = outer & 1;
        float sc;
        float mn;
        k4_scale_min(chunk * 2 + hi, blk + 4, sc, mn);
        const uchar qv = blk[(type == 12u ? 16 : 48) + chunk * 32 + lane];
        float q = float(hi ? (qv >> 4) : (qv & 0x0fu));
        if (type == 13u && (blk[16 + lane] & ((hi ? 2u : 1u) << (chunk * 2))) != 0) {
            q += 16.0f;
        }
        return half_bytes_to_f(blk) * sc * q - half_bytes_to_f(blk + 2) * mn;
    }
    case 14u: { // Q6_K
        const int nh = outer >> 2;
        const int qi = outer & 3;
        const uchar ql = blk[nh * 64 + lane + (qi & 1) * 32];
        const uchar qh = blk[128 + nh * 32 + lane];
        const int q = int((qi >> 1) ? (ql >> 4) : (ql & 0x0fu)) | int(((qh >> (2 * qi)) & 3u) << 4);
        const float sc = float(as_type<char>(blk[192 + nh * 8 + (lane >> 4) + 2 * qi]));
        return half_bytes_to_f(blk + 208) * sc * float(q - 32);
    }
    case 10u: { // Q2_K
        const int nh = outer >> 2;
        const int s = outer & 3;
        const uchar sc = blk[nh * 8 + s * 2 + (lane >> 4)];
        const uchar qv = blk[16 + nh * 32 + lane];
        return half_bytes_to_f(blk + 80) * float(sc & 0x0fu) * float((qv >> (s * 2)) & 3u) -
               half_bytes_to_f(blk + 82) * float(sc >> 4);
    }
    case 11u: { // Q3_K
        const int nh = outer >> 2;
        const int s = outer & 3;
        const int is = nh * 8 + s * 2 + (lane >> 4);
        const int lsc = (blk[96 + (is & 7)] >> ((is >> 3) * 4)) & 0x0f;
        const int hsc = (blk[104 + (is & 3)] >> ((is >> 2) * 2)) & 0x03;
        const int low2 = int((blk[32 + nh * 32 + lane] >> (s * 2)) & 3u);
        const int hi_sub = ((blk[lane] >> (nh * 4 + s)) & 1u) ? 0 : 4;
        return half_bytes_to_f(blk + 108) * float((lsc | (hsc << 4)) - 32) * float(low2 - hi_sub);
    }
    case 20u: { // IQ4_NL
        const uchar b = blk[2 + (lane & 15)];
        return half_bytes_to_f(blk) * float(kIq4nlValues[nib_lo ? (b & 0x0fu) : (b >> 4)]);
    }
    case 23u: { // IQ4_XS
        const uint scales_h = uint(blk[2]) | uint(blk[3]) << 8;
        const int sl = (blk[4 + (outer >> 1)] >> (4 * (outer & 1))) & 0x0f;
        const int sh = (scales_h >> (2 * outer)) & 0x03;
        const uchar qb = blk[8 + outer * 16 + (lane & 15)];
        return half_bytes_to_f(blk) * float((sl | (sh << 4)) - 32) * float(kIq4nlValues[nib_lo ? (qb & 0x0fu) : (qb >> 4)]);
    }
    default:
        return 0.0f;
    }
}

// Weight formats shared by the dequant tile and the fused GEMV.
#define DK_W_BF16 0
#define DK_W_MXFP8 1
#define DK_W_FP8 2
#define DK_W_GGUF 3

struct WeightLayout {
    long k;
    int format;
    uint ggml_type;
    int blk_elems;
    int blk_bytes;
    int scale_is_scalar;
};

// Weight[row, c] before any per-row FP8 tensor scale (the FP8 GEMV applies that after its sum).
inline float weight_value(device const uchar* w, device const uchar* scale, constant WeightLayout& l, long row, long c) {
    switch (l.format) {
    case DK_W_BF16:
        return bf16_to_f(((device const ushort*)w)[row * l.k + c]);
    case DK_W_MXFP8:
        return fp8e4m3_to_f(w[row * l.k + c]) * e8m0_to_f(scale[row * (l.k >> 5) + (c >> 5)]);
    case DK_W_FP8:
        return fp8e4m3_to_f(w[row * l.k + c]);
    default: {
        const long blk = row * (l.k / l.blk_elems) + c / l.blk_elems;
        return gguf_value(w + blk * l.blk_bytes, l.ggml_type, int(c % l.blk_elems));
    }
    }
}

inline float fp8_row_scale(device const uchar* scale, constant WeightLayout& l, long row) {
    device const float* s = (device const float*)scale;
    return l.scale_is_scalar != 0 ? s[0] : s[row];
}

struct DequantParams {
    WeightLayout w;
    long row_offset;
    ulong total;
    uint out_dtype; // 1 FP16, 2 BF16
};

// out[r, c] = decoded weight[row_offset + r, c] in the output dtype.
kernel void dk_dequant_tile(device const uchar* w [[buffer(0)]],
                            device const uchar* scale [[buffer(1)]],
                            device uchar* out [[buffer(2)]],
                            constant DequantParams& p [[buffer(3)]],
                            uint gid [[thread_position_in_grid]],
                            uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const long row = p.row_offset + long(i / ulong(p.w.k));
        const long c = long(i % ulong(p.w.k));
        float v = weight_value(w, scale, p.w, row, c);
        if (p.w.format == DK_W_FP8) {
            v *= fp8_row_scale(scale, p.w, row);
        }
        store_any(out, i, p.out_dtype, v);
    }
}

// FP8 tile for K % 16 == 0 with 16-byte aligned weights, one thread per 16 weights. E4M3 bits
// shifted into the FP16 layout give the value times 2^-8 exactly (subnormals included), so the
// result matches `dk_dequant_tile` bit for bit. The host keeps total / 16 below 2^32.
kernel void dk_dequant_fp8_v16(device const uint4* w [[buffer(0)]],
                               device const float* scale [[buffer(1)]],
                               device uint4* out [[buffer(2)]],
                               constant DequantParams& p [[buffer(3)]],
                               uint gid [[thread_position_in_grid]],
                               uint gsz [[threads_per_grid]]) {
    const uint kv = uint(p.w.k >> 4);
    const uint n16 = uint(p.total >> 4);
    for (uint ch = gid; ch < n16; ch += gsz) {
        const uint r = ch / kv;
        const ulong row = ulong(p.row_offset) + ulong(r);
        const float rs = p.w.scale_is_scalar != 0 ? scale[0] : scale[row];
        const uint4 q = w[row * ulong(kv) + ulong(ch - r * kv)];
        uint packed[8];
        for (int j = 0; j < 16; ++j) {
            const uint b = (q[j >> 2] >> (8 * (j & 3))) & 0xffu;
            float v = float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7fu) << 7)))) * 256.0f;
            v = (b & 0x7fu) == 0x7fu ? NAN : v;
            const uint o = p.out_dtype == 1u ? uint(f_to_f16(v * rs)) : uint(f_to_bf16(v * rs));
            packed[j >> 1] = (j & 1) ? (packed[j >> 1] | (o << 16)) : o;
        }
        out[ulong(ch) * 2] = uint4(packed[0], packed[1], packed[2], packed[3]);
        out[ulong(ch) * 2 + 1] = uint4(packed[4], packed[5], packed[6], packed[7]);
    }
}

template <uint T>
inline void gguf_chunk_store(device const uchar* blk, int outer, device uchar* out, ulong base, uint dt) {
    for (int lane = 0; lane < 32; ++lane) {
        store_any(out, base + ulong(lane), dt, gguf_value(blk, T, outer * 32 + lane));
    }
}

// The same tile for K % 32 == 0, one thread per 32-element chunk: the row split costs one
// division per chunk instead of two per element, and GGUF chunks decode with the block type
// fixed at compile time.
kernel void dk_dequant_tile_chunks(device const uchar* w [[buffer(0)]],
                                   device const uchar* scale [[buffer(1)]],
                                   device uchar* out [[buffer(2)]],
                                   constant DequantParams& p [[buffer(3)]],
                                   uint gid [[thread_position_in_grid]],
                                   uint gsz [[threads_per_grid]]) {
    const ulong kc = ulong(p.w.k) >> 5;
    const ulong nchunks = p.total >> 5;
    for (ulong ch = gid; ch < nchunks; ch += gsz) {
        const ulong r = ch / kc;
        const uint cc = uint(ch - r * kc);
        const long row = p.row_offset + long(r);
        const ulong base = ch << 5;
        if (p.w.format == DK_W_GGUF) {
            const uint sh = p.w.blk_elems == 256 ? 3u : 0u;
            device const uchar* blk = w + (row * (p.w.k / p.w.blk_elems) + long(cc >> sh)) * p.w.blk_bytes;
            const int outer = int(cc & ((1u << sh) - 1u));
            switch (p.w.ggml_type) {
            case 8u: gguf_chunk_store<8u>(blk, outer, out, base, p.out_dtype); break;
            case 2u: gguf_chunk_store<2u>(blk, outer, out, base, p.out_dtype); break;
            case 3u: gguf_chunk_store<3u>(blk, outer, out, base, p.out_dtype); break;
            case 6u: gguf_chunk_store<6u>(blk, outer, out, base, p.out_dtype); break;
            case 7u: gguf_chunk_store<7u>(blk, outer, out, base, p.out_dtype); break;
            case 10u: gguf_chunk_store<10u>(blk, outer, out, base, p.out_dtype); break;
            case 11u: gguf_chunk_store<11u>(blk, outer, out, base, p.out_dtype); break;
            case 12u: gguf_chunk_store<12u>(blk, outer, out, base, p.out_dtype); break;
            case 13u: gguf_chunk_store<13u>(blk, outer, out, base, p.out_dtype); break;
            case 14u: gguf_chunk_store<14u>(blk, outer, out, base, p.out_dtype); break;
            case 20u: gguf_chunk_store<20u>(blk, outer, out, base, p.out_dtype); break;
            case 23u: gguf_chunk_store<23u>(blk, outer, out, base, p.out_dtype); break;
            default: break;
            }
        } else {
            const float rs = p.w.format == DK_W_FP8 ? fp8_row_scale(scale, p.w, row) : 1.0f;
            for (int lane = 0; lane < 32; ++lane) {
                const float v = weight_value(w, scale, p.w, row, long(cc) * 32 + lane);
                store_any(out, base + ulong(lane), p.out_dtype, v * rs);
            }
        }
    }
}

struct SmoothParams {
    ulong total;
    long k;
    uint dtype;
    int has_pre_quant;
    int has_smooth;
};

// x_out = x_in * pre_quant_scale[c] / smooth_scale[c], with a near-zero smoothing factor giving 0.
kernel void dk_apply_prequant_or_smooth(device const uchar* x [[buffer(0)]],
                                        device const uchar* pre_quant [[buffer(1)]],
                                        device const uchar* smooth [[buffer(2)]],
                                        device uchar* out [[buffer(3)]],
                                        constant SmoothParams& p [[buffer(4)]],
                                        uint gid [[thread_position_in_grid]],
                                        uint gsz [[threads_per_grid]]) {
    for (ulong i = gid; i < p.total; i += gsz) {
        const ulong c = i % ulong(p.k);
        float v = load_any(x, i, p.dtype);
        if (p.has_pre_quant != 0) {
            v *= load_any(pre_quant, c, p.dtype);
        }
        if (p.has_smooth != 0) {
            const float sm = load_any(smooth, c, p.dtype);
            v = fabs(sm) > 1e-12f ? v / sm : 0.0f;
        }
        store_any(out, i, p.dtype, v);
    }
}

struct MxQuantParams {
    long m;
    long k;
    long kb_count;
    long c_tiles;
    uint dtype; // 0 FP32, 1 FP16, 2 BF16
    int act_mode; // 0 none, 1 GELU-tanh
};

// One simdgroup per (row, 4-block tile): each lane quantizes 4 consecutive elements, the 8 lanes
// of a 32-element block agree on its E8M0 scale, and lane 0 stores the tile's 4 scales at their
// 128x4 swizzled position.
kernel void dk_mxfp8_quantize_act_swizzled(device const uchar* x [[buffer(0)]],
                                           device uchar* q [[buffer(1)]],
                                           device uchar* scale_swiz [[buffer(2)]],
                                           constant MxQuantParams& p [[buffer(3)]],
                                           uint tg [[threadgroup_position_in_grid]],
                                           uint sg [[simdgroup_index_in_threadgroup]],
                                           uint lane [[thread_index_in_simdgroup]]) {
    const long tile = long(tg) * 8 + long(sg);
    if (tile >= p.m * p.c_tiles) {
        return;
    }
    const long row = tile / p.c_tiles;
    const long ct = tile - row * p.c_tiles;
    const long kb = (ct << 2) + long(lane >> 3);
    const long col0 = (ct << 7) + long(lane << 2);
    const bool valid = kb < p.kb_count;

    float4 v = float4(0.0f);
    if (valid) {
        for (int e = 0; e < 4; ++e) {
            float f = load_any(x, ulong(row * p.k + col0 + e), p.dtype);
            v[e] = p.act_mode == 1 ? gelu_tanh_f(f) : f;
        }
    }
    float amax = max(max(fabs(v.x), fabs(v.y)), max(fabs(v.z), fabs(v.w)));
    amax = max(amax, simd_shuffle_xor(amax, 4));
    amax = max(amax, simd_shuffle_xor(amax, 2));
    amax = max(amax, simd_shuffle_xor(amax, 1));

    uint e8m0 = 0;
    float inv_scale = 0.0f;
    if (valid && amax > 0.0f) {
        const float min_e8m0 = as_type<float>(0x00400000u);
        const uint u = as_type<uint>(max(amax * (1.0f / 448.0f), min_e8m0));
        const uint exp_b = u <= 0x00400000u ? 0u : min((u + 0x007fffffu) >> 23, 254u);
        e8m0 = exp_b;
        inv_scale = 1.0f / (exp_b == 0u ? min_e8m0 : as_type<float>(exp_b << 23));
    }
    if (valid) {
        for (int e = 0; e < 4; ++e) {
            q[row * p.k + col0 + e] = amax > 0.0f ? f_to_fp8e4m3(clamp(v[e] * inv_scale, -448.0f, 448.0f)) : uchar(0);
        }
    }
    const uint s0 = simd_shuffle(e8m0, ushort(0));
    const uint s1 = simd_shuffle(e8m0, ushort(8));
    const uint s2 = simd_shuffle(e8m0, ushort(16));
    const uint s3 = simd_shuffle(e8m0, ushort(24));
    if (lane == 0) {
        const long rem = row & 127;
        const long idx = (((row >> 7) * p.c_tiles + ct) << 9) + ((rem & 31) << 4) + ((rem >> 5) << 2);
        scale_swiz[idx] = uchar(s0);
        scale_swiz[idx + 1] = uchar(s1);
        scale_swiz[idx + 2] = uchar(s2);
        scale_swiz[idx + 3] = uchar(s3);
    }
}

struct SvdParams {
    int n;
    int k;
    int r;
};

// mid[j] = dot(x, down[j, :]) for each rank j; one simdgroup per j.
kernel void dk_svd_down_m1_bf16(device const ushort* x [[buffer(0)]],
                                device const ushort* down [[buffer(1)]],
                                device float* mid [[buffer(2)]],
                                constant SvdParams& p [[buffer(3)]],
                                uint tg [[threadgroup_position_in_grid]],
                                uint sg [[simdgroup_index_in_threadgroup]],
                                uint lane [[thread_index_in_simdgroup]]) {
    const int j = int(tg) * 8 + int(sg);
    if (j >= p.r) {
        return;
    }
    float acc = 0.0f;
    for (int c = int(lane); c < p.k; c += 32) {
        acc = fma(bf16_to_f(x[c]), bf16_to_f(down[long(j) * p.k + c]), acc);
    }
    acc = simd_sum(acc);
    if (lane == 0) {
        mid[j] = acc;
    }
}

// y[n] += dot(mid, up[n, :]).
kernel void dk_svd_up_add_m1_bf16(device const float* mid [[buffer(0)]],
                                  device const ushort* up [[buffer(1)]],
                                  device ushort* y [[buffer(2)]],
                                  constant SvdParams& p [[buffer(3)]],
                                  uint gid [[thread_position_in_grid]],
                                  uint gsz [[threads_per_grid]]) {
    for (int n = int(gid); n < p.n; n += int(gsz)) {
        float acc = 0.0f;
        for (int j = 0; j < p.r; ++j) {
            acc = fma(mid[j], bf16_to_f(up[long(n) * p.r + j]), acc);
        }
        y[n] = f_to_bf16(bf16_to_f(y[n]) + acc);
    }
}
