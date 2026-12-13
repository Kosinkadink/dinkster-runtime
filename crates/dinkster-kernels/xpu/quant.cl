// Low-bit weight dequantizers, activation quantizers, fused M = 1 GEMVs and embedding gathers
// (quant4.cu, kernels.cu and ck/ops/int8_linear.cu). Tile dequantizers run one work-item per
// output element; row quantizers and rotations run one 256-item group per row; GEMVs run one
// 16-wide sub-group per output row, 16 rows per 256-item group, with the activated input row
// staged in local memory by every group.

#define GEMV_ATTR __attribute__((reqd_work_group_size(256, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
#define ROW_ATTR __attribute__((reqd_work_group_size(256, 1, 1)))

// E2M1 values indexed by nibble (quant4.cu c_e2m1_lut).
__constant float c_e2m1_lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

// ggml kvalues_iq4nl (quant4.cu iq4nl_val_dev).
__constant float c_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f
};

inline float rb(float v) { return round_to(v, DK_BF16); }

// E8M0 block scale: 2^(e - 127), with 0xff (NaN) read as 0 like the CUDA kernels.
inline float e8m0_to_f32(uchar e) { return e == 255 ? 0.0f : as_float((uint)e << 23); }

// f32 -> OCP E4M3FN, round to nearest even, saturating to +-448 (NaN stays NaN), matching
// the __nv_fp8_e4m3 constructor.
inline uchar f32_to_e4m3_satfinite(float v) {
    uchar sign = (uchar)((as_uint(v) >> 24) & 0x80u);
    float a = fabs(v);
    if (isnan(v)) return sign | 0x7f;
    if (a >= 448.0f) return sign | 0x7e;
    if (a < 0.015625f) return sign | (uchar)rint(a * 512.0f);
    uint ua = as_uint(a);
    uint r = ua + 0x7ffffu + ((ua >> 20) & 1u);
    uint code = (((r >> 23) - 120u) << 3) | ((r >> 20) & 7u);
    return sign | (uchar)min(code, 0x7eu);
}

inline uint pcg_hash(uint x) {
    uint state = x * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Stochastic-rounding noise in [0, 1) for flat element index `idx`.
inline float sr_noise(long idx, ulong seed) {
    ulong key = (ulong)idx + seed;
    uint folded = (uint)key ^ (uint)(key >> 32);
    return (float)(pcg_hash(folded) >> 8) * 0x1.0p-24f;
}

inline int hsum16(int16 v) {
    int8 a = v.lo + v.hi;
    int4 b = a.lo + a.hi;
    int2 c = b.lo + b.hi;
    return c.x + c.y;
}

// ---------------------------------------------------------------------------------------------
// Hadamard rotations over 256 values held one per work-item in `s`
// ---------------------------------------------------------------------------------------------

// One radix-4 stage on digit `stride`: output digit d mixes the four inputs m[0..3] with
// m[3 - d] negated. The variants keep each CUDA kernel's FP32 addition order.
#define ROT_PAIR 0    // 0.5 * ((m[d] + m[d^1]) + (m[d^2] - m[d^3]))   (warp-shuffle stages)
#define ROT_SEQ 1     // 0.5 * (((y0 + y1) + y2) + y3)                  (ordered H4 rows)
#define ROT_UNNORM 2  // (((m0 + m1) + m2) + m3) - 2 m[3-d]             (shared-memory dequant)
#define ROT_HALFSUB 3 // 0.5 * ((((m0 + m1) + m2) + m3) - 2 m[3-d])     (shared-memory quant)
#define ROT_SEQ_UNNORM 4 // ((y0 + y1) + y2) + y3                       (W4A8 weight quantizer)

inline void rot_stage(__local float* s, int tid, int stride, int variant) {
    int d = (tid / stride) & 3;
    int base = tid - d * stride;
    float m[4];
    for (int i = 0; i < 4; ++i) m[i] = s[base + i * stride];
    float r;
    if (variant == ROT_PAIR) {
        r = 0.5f * ((m[d] + m[d ^ 1]) + (m[d ^ 2] - m[d ^ 3]));
    } else if (variant == ROT_SEQ || variant == ROT_SEQ_UNNORM) {
        float y[4];
        for (int i = 0; i < 4; ++i) y[i] = (i == 3 - d) ? -m[i] : m[i];
        r = ((y[0] + y[1]) + y[2]) + y[3];
        if (variant == ROT_SEQ) r *= 0.5f;
    } else {
        float t = (((m[0] + m[1]) + m[2]) + m[3]) - 2.0f * m[3 - d];
        r = variant == ROT_UNNORM ? t : 0.5f * t;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    s[tid] = r;
    barrier(CLK_LOCAL_MEM_FENCE);
}

#define RM_NONE 0
#define RM_REG256 1     // kernels.cu warp kernels: pairwise digits 0..2, ordered H4 on digit 3
#define RM_SEQ256 2     // int8_linear.cu convrot64: ordered H4 on all four digits
#define RM_UNNORM256 3  // kernels.cu shared-memory dequant, group 256, then * 1/16
#define RM_UNNORM64 4   // kernels.cu shared-memory dequant, group 64, then * 1/8
#define RM_HALFSUB64 5  // kernels.cu shared-memory quantizers, group 64
#define RM_SEQ_UNNORM256 6 // quant4.cu W4A8 quantizer: unnormalized ordered H4 stages, then * 1/16

// Rotates the work-group's 256 values; every work-item must call it with the same mode.
inline float rotate256(__local float* s, int tid, float v, int mode) {
    if (mode == RM_NONE) return v;
    s[tid] = v;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (mode == RM_REG256) {
        rot_stage(s, tid, 1, ROT_PAIR);
        rot_stage(s, tid, 4, ROT_PAIR);
        rot_stage(s, tid, 16, ROT_PAIR);
        rot_stage(s, tid, 64, ROT_SEQ);
    } else if (mode == RM_SEQ256) {
        rot_stage(s, tid, 1, ROT_SEQ);
        rot_stage(s, tid, 4, ROT_SEQ);
        rot_stage(s, tid, 16, ROT_SEQ);
        rot_stage(s, tid, 64, ROT_SEQ);
    } else if (mode == RM_UNNORM256) {
        rot_stage(s, tid, 1, ROT_UNNORM);
        rot_stage(s, tid, 4, ROT_UNNORM);
        rot_stage(s, tid, 16, ROT_UNNORM);
        rot_stage(s, tid, 64, ROT_UNNORM);
        return s[tid] * 0.0625f;
    } else if (mode == RM_UNNORM64) {
        rot_stage(s, tid, 1, ROT_UNNORM);
        rot_stage(s, tid, 4, ROT_UNNORM);
        rot_stage(s, tid, 16, ROT_UNNORM);
        return s[tid] * 0.125f;
    } else if (mode == RM_SEQ_UNNORM256) {
        rot_stage(s, tid, 1, ROT_SEQ_UNNORM);
        rot_stage(s, tid, 4, ROT_SEQ_UNNORM);
        rot_stage(s, tid, 16, ROT_SEQ_UNNORM);
        rot_stage(s, tid, 64, ROT_SEQ_UNNORM);
        return s[tid] * 0.0625f;
    } else {
        rot_stage(s, tid, 1, ROT_HALFSUB);
        rot_stage(s, tid, 4, ROT_HALFSUB);
        rot_stage(s, tid, 16, ROT_HALFSUB);
    }
    return s[tid];
}

// ---------------------------------------------------------------------------------------------
// Tile dequantizers and gathers
// ---------------------------------------------------------------------------------------------

__kernel void fp8_dequant_tile(const __global uchar* w, const __global float* ws, int ws_scalar,
                               __global void* out, int code, long row_offset, long k, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long r = row_offset + idx / k;
    long c = idx % k;
    float s = ws_scalar ? ws[0] : ws[r];
    st(out, idx, code, fp8e4m3_to_f32(w[r * k + c]) * s);
}

__kernel void mxfp8_dequant_tile(const __global uchar* w, const __global uchar* sc, __global void* out,
                                 int code, long row_offset, long k, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long r = row_offset + idx / k;
    long c = idx % k;
    float s = e8m0_to_f32(sc[r * (k >> 5) + (c >> 5)]);
    st(out, idx, code, fp8e4m3_to_f32(w[r * k + c]) * s);
}

__kernel void nvfp4_dequant_tile(const __global uchar* w, const __global uchar* sfb, const __global float* ws2,
                                 __global void* out, int code, long row_offset, long k, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long kb = k >> 4;
    long c = idx % k;
    if (c >= kb * 16) return;
    long r = row_offset + idx / k;
    float s = fp8e4m3_to_f32(sfb[r * kb + (c >> 4)]) * ws2[r];
    uchar b = w[r * (k >> 1) + (c >> 1)];
    st(out, idx, code, c_e2m1_lut[(c & 1) ? (b >> 4) : (b & 15)] * s);
}

inline float half_at(const __global uchar* p) { return f16_to_f32((ushort)(p[0] | ((uint)p[1] << 8))); }

inline void scale_min_k4(int j, const __global uchar* q, float* d, float* m) {
    if (j < 4) {
        *d = (float)(q[j] & 63);
        *m = (float)(q[j + 4] & 63);
    } else {
        *d = (float)((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4));
        *m = (float)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
    }
}

// Element `i` of one GGUF block `b` of `ggml_type`, with the CUDA kernels' arithmetic.
inline float gguf_val(const __global uchar* b, uint t, int i) {
    switch (t) {
    case 8: // Q8_0
        return (float)(char)b[2 + i] * half_at(b);
    case 2: { // Q4_0
        uchar q = b[2 + (i & 15)];
        return (float)((i < 16 ? (q & 15) : (q >> 4)) - 8) * half_at(b);
    }
    case 3: { // Q4_1
        uchar q = b[4 + (i & 15)];
        return fma((float)(i < 16 ? (q & 15) : (q >> 4)), half_at(b), half_at(b + 2));
    }
    case 6: { // Q5_0
        uint qh = b[2] | ((uint)b[3] << 8) | ((uint)b[4] << 16) | ((uint)b[5] << 24);
        uchar q = b[6 + (i & 15)];
        int lo = i < 16 ? (q & 15) : (q >> 4);
        int hi = (int)(((qh >> i) & 1u) << 4);
        return (float)((lo | hi) - 16) * half_at(b);
    }
    case 7: { // Q5_1
        uint qh = b[4] | ((uint)b[5] << 8) | ((uint)b[6] << 16) | ((uint)b[7] << 24);
        uchar q = b[8 + (i & 15)];
        int lo = i < 16 ? (q & 15) : (q >> 4);
        int hi = (int)(((qh >> i) & 1u) << 4);
        return fma((float)(lo | hi), half_at(b), half_at(b + 2));
    }
    case 12:   // Q4_K
    case 13: { // Q5_K
        int chunk = i >> 6, upper = (i >> 5) & 1, lane = i & 31;
        float sc, mn;
        scale_min_k4(chunk * 2 + upper, b + 4, &sc, &mn);
        float dd = half_at(b) * sc;
        float mm = half_at(b + 2) * mn;
        if (t == 12) {
            uchar qv = b[16 + chunk * 32 + lane];
            return fma(dd, (float)(upper ? (qv >> 4) : (qv & 15)), -mm);
        }
        uchar qv = b[48 + chunk * 32 + lane];
        uchar qhl = b[16 + lane];
        float h = (qhl & ((upper ? 2u : 1u) << (chunk * 2))) ? 16.0f : 0.0f;
        return fma(dd, (float)(upper ? (qv >> 4) : (qv & 15)) + h, -mm);
    }
    case 14: { // Q6_K
        int nh = i >> 7, quarter = (i >> 5) & 3, lane = i & 31;
        uchar l = b[nh * 64 + lane + (quarter & 1) * 32];
        int lo = quarter < 2 ? (l & 15) : (l >> 4);
        int hv = (b[128 + nh * 32 + lane] >> (2 * quarter)) & 3;
        float sc = (float)(char)b[192 + nh * 8 + (lane >> 4) + 2 * quarter];
        return half_at(b + 208) * sc * (float)((lo | (hv << 4)) - 32);
    }
    case 10: { // Q2_K
        int nh = i >> 7, s = (i >> 5) & 3, lane = i & 31;
        uchar qv = b[16 + nh * 32 + lane];
        uchar sc = b[nh * 8 + s * 2 + (lane >> 4)];
        float dl = half_at(b + 80) * (float)(sc & 15);
        float ml = half_at(b + 82) * (float)(sc >> 4);
        return fma(dl, (float)((qv >> (2 * s)) & 3), -ml);
    }
    case 11: { // Q3_K
        int nh = i >> 7, s = (i >> 5) & 3, lane = i & 31;
        int is = nh * 8 + s * 2 + (lane >> 4);
        int lsc = (b[96 + (is & 7)] >> ((is >> 3) * 4)) & 15;
        int hsc = (b[104 + (is & 3)] >> ((is >> 2) * 2)) & 3;
        int low2 = (b[32 + nh * 32 + lane] >> (2 * s)) & 3;
        int hi_sub = ((b[lane] >> (nh * 4 + s)) & 1) ? 0 : 4;
        return half_at(b + 108) * (float)((lsc | (hsc << 4)) - 32) * (float)(low2 - hi_sub);
    }
    case 20: { // IQ4_NL
        uchar q = b[2 + (i & 15)];
        return half_at(b) * c_iq4nl[i < 16 ? (q & 15) : (q >> 4)];
    }
    case 23: { // IQ4_XS
        int ib = i >> 5, lane = i & 31;
        uint sh16 = b[2] | ((uint)b[3] << 8);
        int sl = (b[4 + (ib >> 1)] >> (4 * (ib & 1))) & 15;
        int sh = (sh16 >> (2 * ib)) & 3;
        float dl = half_at(b) * (float)((sl | (sh << 4)) - 32);
        uchar q = b[8 + ib * 16 + (lane & 15)];
        return dl * c_iq4nl[lane < 16 ? (q & 15) : (q >> 4)];
    }
    }
    return 0.0f;
}

__kernel void gguf_dequant_tile(const __global uchar* raw, uint t, int blk_elems, int blk_bytes, __global void* out,
                                int code, long start_block, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long blk = idx / blk_elems;
    int i = (int)(idx - blk * blk_elems);
    st(out, idx, code, gguf_val(raw + (start_block + blk) * blk_bytes, t, i));
}

__kernel void fp8_embed_gather(const __global uchar* w, const __global float* ws, int ws_scalar,
                               const __global int* tokens, __global ushort* out, int vocab, int dim, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long t = idx / dim;
    long c = idx % dim;
    int tok = clamp(tokens[t], 0, vocab - 1);
    float s = ws_scalar ? ws[0] : ws[tok];
    stb(out, idx, fp8e4m3_to_f32(w[(long)tok * dim + c]) * s);
}

__kernel void int8_embed_gather(const __global char* w, const __global float* ws, int ws_scalar,
                                const __global long* tokens, __global ushort* out, long dim, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long t = idx / dim;
    long tok = tokens[t];
    float s = ws_scalar ? ws[0] : ws[tok];
    stb(out, idx, (float)w[tok * dim + idx % dim] * s);
}

// Group (token, 256-column block): BF16 copy, or INT8 * scale with an optional ConvRot-256
// un-rotation over the zero-padded block.
ROW_ATTR __kernel void llm_embed_gather(const __global void* weight, const __global float* ws, int ws_scalar,
                                        int is_int8, int group, const __global int* tokens, __global ushort* out,
                                        int vocab, int dim) {
    __local float s[256];
    long t = get_group_id(0);
    int tid = get_local_id(0);
    long col = (long)get_group_id(1) * 256 + tid;
    int tok = clamp(tokens[t], 0, vocab - 1);
    if (!is_int8) {
        if (col < dim) out[t * dim + col] = ((const __global ushort*)weight)[(long)tok * dim + col];
        return;
    }
    float sc = ws_scalar ? ws[0] : ws[tok];
    float v = col < dim ? (float)((const __global char*)weight)[(long)tok * dim + col] * sc : 0.0f;
    v = rotate256(s, tid, v, group == 256 ? RM_UNNORM256 : RM_NONE);
    if (col < dim) stb(out, t * dim + col, v);
}

// ---------------------------------------------------------------------------------------------
// INT8 ConvRot weights and activations
// ---------------------------------------------------------------------------------------------

ROW_ATTR __kernel void dequant_convrot(const __global char* q, const __global float* ws, int ws_scalar,
                                       __global float* out, long K, int group) {
    __local float s[256];
    long row = get_group_id(0);
    int tid = get_local_id(0);
    float sc = ws_scalar ? ws[0] : ws[row];
    bool reg = group == 256 && K % 256 == 0;
    int mode = reg ? RM_REG256 : group == 256 ? RM_UNNORM256 : group == 64 ? RM_UNNORM64 : RM_NONE;
    for (long b = 0; b < (K + 255) / 256; ++b) {
        long col = b * 256 + tid;
        float v = col < K ? (float)q[row * K + col] * sc : 0.0f;
        v = rotate256(s, tid, v, mode);
        if (reg) v = round_to(v, DK_F16);
        if (col < K) out[row * K + col] = v;
    }
}

ROW_ATTR __kernel void rotate_quant(const __global float* w, __global char* q, __global float* scales, long K,
                                    int group, ulong seed) {
    __local float s[256];
    long row = get_group_id(0);
    int tid = get_local_id(0);
    bool reg = group == 256 && K % 256 == 0 && K <= 28672;
    int mode = reg ? RM_REG256 : group == 64 ? RM_HALFSUB64 : RM_NONE;
    long nb = (K + 255) / 256;
    float amax = 0.0f;
    for (long b = 0; b < nb; ++b) {
        long col = b * 256 + tid;
        float v = col < K ? round_to(w[row * K + col], DK_F16) : 0.0f;
        v = rotate256(s, tid, v, mode);
        if (reg) v = round_to(v, DK_F16);
        if (col < K) amax = fmax(amax, fabs(v));
    }
    float sc = fmax(fmin(wg_max(amax), 65504.0f) * (1.0f / 127.0f), 1e-30f);
    if (tid == 0) scales[row] = sc;
    float sc_h = round_to(sc, DK_F16);
    for (long b = 0; b < nb; ++b) {
        long col = b * 256 + tid;
        float v = col < K ? round_to(w[row * K + col], DK_F16) : 0.0f;
        v = rotate256(s, tid, v, mode);
        if (col < K) {
            long idx = row * K + col;
            float scaled = round_to(round_to(v, DK_F16) / sc_h, DK_F16);
            int qv;
            if (seed != 0) {
                float noise = round_to(sr_noise(idx, seed), DK_F16);
                qv = (int)floor(round_to(scaled + noise, DK_F16));
            } else {
                qv = (int)rint(scaled);
            }
            q[idx] = (char)clamp(qv, -128, 127);
        }
    }
}

// act: 0 none, 1 SwiGLU over [gate | up], 2 RMSNorm, 3 GELU-tanh; values round through the
// activation dtype.
inline float hq_act(const __global void* xr, long K, long col, int act, float inv_rms, const __global void* rw,
                    int code) {
    if (act == 1) return round_to(silu_f(ld(xr, col, code)) * ld(xr, K + col, code), code);
    if (act == 3) return round_to(gelu_tanh_f(ld(xr, col, code)), code);
    if (act == 2) return round_to(ld(xr, col, code) * inv_rms * (rw ? ld(rw, col, code) : 1.0f), code);
    return ld(xr, col, code);
}

ROW_ATTR __kernel void hadamard_quant(const __global ushort* x, const __global ushort* rms_w, __global char* q,
                                      __global float* row_scales, long K, int group, int act, float eps, int code) {
    __local float s[256];
    long row = get_group_id(0);
    int tid = get_local_id(0);
    const __global ushort* xr = x + row * (act == 1 ? 2 * K : K);
    float inv_rms = 1.0f;
    if (act == 2) {
        float sq = 0.0f;
        for (long c = tid; c < K; c += 256) {
            float v = ld(xr, c, code);
            sq = fma(v, v, sq);
        }
        inv_rms = rsqrt(wg_sum(sq) / (float)K + eps);
    }
    bool reg = group == 256 && K % 256 == 0 && K <= 28672;
    int mode = reg ? RM_REG256 : group == 64 ? RM_HALFSUB64 : RM_NONE;
    long nb = (K + 255) / 256;
    float amax = 0.0f;
    for (long b = 0; b < nb; ++b) {
        long col = b * 256 + tid;
        float v = col < K ? hq_act(xr, K, col, act, inv_rms, rms_w, code) : 0.0f;
        v = rotate256(s, tid, v, mode);
        if (col < K) amax = fmax(amax, fabs(v));
    }
    float rmax = wg_max(amax);
    float sc = reg ? fmax(rmax * (1.0f / 127.0f), 1e-30f) : fmax(rmax / 127.0f, 1e-30f);
    if (tid == 0) row_scales[row] = sc;
    float sc_t = round_to(sc, code);
    for (long b = 0; b < nb; ++b) {
        long col = b * 256 + tid;
        float v = col < K ? hq_act(xr, K, col, act, inv_rms, rms_w, code) : 0.0f;
        v = rotate256(s, tid, v, mode);
        if (col < K) {
            float scaled = round_to(round_to(v, code) / sc_t, code);
            q[row * K + col] = (char)clamp((int)rint(scaled), -128, 127);
        }
    }
}

inline float stable_tanh(float x) {
    float t = expm1(-2.0f * fabs(x));
    return copysign(-t / (t + 2.0f), x);
}

inline float finite_max_for(int code) {
    return code == DK_F16 ? 65504.0f : code == DK_BF16 ? 3.38953139e38f : FLT_MAX;
}

// comfy-kitchen input activation codes: 0 none, 1 GELU-tanh, 2 SwiGLU [gate | up],
// 3 RMSNorm, 4 SiTU [hidden | gate]. Values stay in FP32.
inline float cr64_act(const __global void* x, long xbase, long col, long K, int act, const __global void* aw,
                      float rstd, int code) {
    if (act == 2) {
        float g = ld(x, xbase + col, code);
        return (g / (1.0f + exp(-g))) * ld(x, xbase + K + col, code);
    }
    if (act == 4) {
        float h = ld(x, xbase + col, code);
        float g = ld(x, xbase + K + col, code);
        float gate_cap = 4.0f * stable_tanh(g / 4.0f);
        float hidden_cap = 25.0f * stable_tanh(h / 25.0f);
        return gate_cap / (1.0f + exp(-g)) * hidden_cap;
    }
    float v = ld(x, xbase + col, code);
    if (act == 3) return v * rstd * ld(aw, col, code);
    if (act == 1) return gelu_tanh_f(v);
    return v;
}

inline float cr64_rstd(const __global void* x, long xbase, long K, int act, float eps, int code) {
    if (act != 3) return 1.0f;
    float sq = 0.0f;
    for (long c = get_local_id(0); c < K; c += 256) {
        float v = ld(x, xbase + c, code);
        sq = fma(v, v, sq);
    }
    return rsqrt(wg_sum(sq) / (float)K + eps);
}

// Row scale of the ConvRot-256 quantizer: FP32 absmax of the rotated row over 127.
inline float cr64_scale(__local float* s, const __global void* x, long xbase, long K, int act,
                        const __global void* aw, float rstd, int code) {
    int tid = get_local_id(0);
    float amax = 0.0f;
    for (long g = 0; g < K / 256; ++g) {
        float y = rotate256(s, tid, cr64_act(x, xbase, g * 256 + tid, K, act, aw, rstd, code), RM_SEQ256);
        amax = fmax(amax, fabs(y));
    }
    return fmax(fmin(wg_max(amax), finite_max_for(code)) * (1.0f / 127.0f), 1e-30f);
}

inline float cr64_quant(float y, float scale, int code, int stoch, long idx, ulong seed) {
    float scaled = round_to(round_to(y, code) / round_to(scale, code), code);
    float qf = stoch ? floor(round_to(scaled + round_to(sr_noise(idx, seed), code), code)) : rint(scaled);
    return fmin(127.0f, fmax(-128.0f, qf));
}

ROW_ATTR __kernel void convrot64_quant(const __global void* x, __global char* q, __global float* scales, long K,
                                       int code, int stoch, int act, ulong seed, const __global void* aw, float eps) {
    __local float s[256];
    long row = get_group_id(0);
    int tid = get_local_id(0);
    long xbase = row * K * ((act == 2 || act == 4) ? 2 : 1);
    float rstd = cr64_rstd(x, xbase, K, act, eps, code);
    float scale = cr64_scale(s, x, xbase, K, act, aw, rstd, code);
    for (long g = 0; g < K / 256; ++g) {
        long col = g * 256 + tid;
        float y = rotate256(s, tid, cr64_act(x, xbase, col, K, act, aw, rstd, code), RM_SEQ256);
        q[row * K + col] = (char)cr64_quant(y, scale, code, stoch, row * K + col, seed);
    }
    if (tid == 0) scales[row] = scale;
}

// M = 1 ConvRot GEMV: every group quantizes the input row into local memory, then each
// sub-group computes exact INT32 dots for its rows, striding over the row blocks.
GEMV_ATTR __kernel void int8_gemv_convrot(const __global void* x, int in_code, int act, const __global void* aw,
                                          float eps, const __global char* w, const __global float* ws, long ws_size,
                                          const __global void* bias, int has_bias, __global void* out, int out_code,
                                          int N, int K, const __global void* residual, __local char* qx) {
    __local float s[256];
    int tid = get_local_id(0);
    float rstd = cr64_rstd(x, 0, K, act, eps, in_code);
    float x_scale = cr64_scale(s, x, 0, K, act, aw, rstd, in_code);
    for (int g = 0; g < K / 256; ++g) {
        int col = g * 256 + tid;
        float y = rotate256(s, tid, cr64_act(x, 0, col, K, act, aw, rstd, in_code), RM_SEQ256);
        qx[col] = (char)cr64_quant(y, x_scale, in_code, 0, 0, 0);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    int lane = get_sub_group_local_id();
    for (int n0 = get_group_id(0) * 16; n0 < N; n0 += get_num_groups(0) * 16) {
        int n = n0 + get_sub_group_id();
        if (n >= N) continue;
        const __global char* wr = w + (long)n * K;
        int acc = 0;
        for (int i = lane; i < K / 16; i += 16) {
            acc += hsum16(convert_int16(vload16(i, wr)) * convert_int16(vload16(i, qx)));
        }
        acc = sub_group_reduce_add(acc);
        if (lane == 0) {
            float value = (float)acc * x_scale * ws[ws_size == 1 ? 0 : n];
            if (has_bias) value += ld(bias, n, out_code);
            if (residual) value = ld(residual, n, out_code) + round_to(value, out_code);
            st(out, n, out_code, value);
        }
    }
}

__kernel void int8_dequant_epilogue(const __global int* c, const __global float* row_scales, const __global float* ws,
                                    int ws_scalar, const __global float* bias, const __global void* residual,
                                    const __global float* gate, const __global int* seg_ids, __global void* out,
                                    long M, long N, int mode, int code) {
    long idx = get_global_id(0);
    if (idx >= M * N) return;
    long m = idx / N;
    long n = idx % N;
    float val = (float)c[idx] * row_scales[m] * (ws_scalar ? ws[0] : ws[n]);
    if (bias) val += round_to(bias[n], code);
    if (mode == 5) {
        st(out, idx, code, ld(residual, idx, code) + val);
        return;
    }
    val = round_to(val, code);
    if (mode == 1) {
        val = fma(round_to(gate[(long)seg_ids[m] * N + n], code), val, ld(residual, idx, code));
    } else if (mode == 2) {
        val = fma(round_to(gate[n], code), val, ld(residual, idx, code));
    } else if (mode == 3) {
        val = ld(residual, idx, code) + val;
    } else if (mode == 4) {
        val = fma(ld(gate, n, code), val, ld(residual, idx, code));
    }
    st(out, idx, code, val);
}

// ---------------------------------------------------------------------------------------------
// Pre-quant / smooth scales and FP8 activation quantization
// ---------------------------------------------------------------------------------------------

__kernel void apply_prequant_or_smooth(const __global void* x, const __global void* pqs, const __global void* sm,
                                       __global void* out, long rows, long k, int code) {
    long idx = get_global_id(0);
    if (idx >= rows * k) return;
    long c = idx % k;
    float v = ld(x, idx, code);
    if (pqs) v *= ld(pqs, c, code);
    if (sm) {
        float d = ld(sm, c, code);
        v = fabs(d) > 1e-12f ? v / d : 0.0f;
    }
    st(out, idx, code, v);
}

// act: 0 none, 1 GELU-tanh, 2 SwiGLU [gate | up], 3 RMSNorm; rounded through the dtype.
inline float fq_act(const __global void* xr, long c, long K, int act, const __global void* rw, float rstd, int code) {
    if (act == 3) {
        float xn = round_to(ld(xr, c, code) * rstd, code);
        return round_to(xn * (rw ? ld(rw, c, code) : 1.0f), code);
    }
    if (act == 2) {
        float sg = round_to(silu_f(ld(xr, c, code)), code);
        return round_to(sg * ld(xr, K + c, code), code);
    }
    if (act == 1) return round_to(gelu_tanh_f(ld(xr, c, code)), code);
    return ld(xr, c, code);
}

inline float fq_rstd(const __global void* xr, long K, int act, float eps, int code) {
    if (act != 3) return 1.0f;
    float sq = 0.0f;
    for (long c = get_local_id(0); c < K; c += 256) {
        float v = ld(xr, c, code);
        sq = fma(v, v, sq);
    }
    return rsqrt(wg_sum(sq) / (float)K + eps);
}

ROW_ATTR __kernel void fp8_quant_static(const __global ushort* x, int act, const __global void* rw, float eps,
                                        const __global float* scale, __global uchar* q, long K, int code) {
    long row = get_group_id(0);
    const __global ushort* xr = x + row * (act == 2 ? 2 * K : K);
    float rstd = fq_rstd(xr, K, act, eps, code);
    float sc = *scale;
    float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    for (long c = get_local_id(0); c < K; c += 256) {
        float v = fq_act(xr, c, K, act, rw, rstd, code);
        q[row * K + c] = f32_to_e4m3_satfinite(fmin(fmax(v * inv, -448.0f), 448.0f));
    }
}

__kernel void fp8_reset_max(__global uint* max_bits) {
    if (get_global_id(0) == 0) *max_bits = 0u;
}

ROW_ATTR __kernel void fp8_absmax(const __global ushort* x, int act, const __global void* rw, float eps,
                                  __global ushort* cache, __global uint* max_bits, long K, int code) {
    long row = get_group_id(0);
    const __global ushort* xr = x + row * (act == 2 ? 2 * K : K);
    float rstd = fq_rstd(xr, K, act, eps, code);
    float lmax = 0.0f;
    for (long c = get_local_id(0); c < K; c += 256) {
        float v = fq_act(xr, c, K, act, rw, rstd, code);
        if (cache) st(cache, row * K + c, code, v);
        lmax = fmax(lmax, fabs(v));
    }
    float rmax = wg_max(lmax);
    if (get_local_id(0) == 0 && rmax > 0.0f) atomic_max(max_bits, as_uint(rmax));
}

__kernel void fp8_finalize_scale(const __global uint* max_bits, __global float* scale_out) {
    if (get_global_id(0) != 0) return;
    float sc = as_float(*max_bits) * (1.0f / 448.0f);
    *scale_out = sc > 0.0f ? sc : 1e-12f;
}

__kernel void fp8_quant_scaled(const __global ushort* xa, const __global float* scale, __global uchar* q, long total,
                               int code) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    float sc = *scale;
    float inv = sc > 0.0f ? 1.0f / sc : 0.0f;
    q[idx] = f32_to_e4m3_satfinite(fmin(fmax(ld(xa, idx, code) * inv, -448.0f), 448.0f));
}

// ---------------------------------------------------------------------------------------------
// Fused M = 1 GEMVs over a BF16 input row (act: 0 none, 1 SwiGLU, 2 RMSNorm, 3 GELU-tanh)
// ---------------------------------------------------------------------------------------------

inline float gemv_rstd(const __global ushort* x, int K, int act, float eps) {
    if (act != 2) return 1.0f;
    float sq = 0.0f;
    for (int c = get_local_id(0); c < K; c += 256) {
        float v = bf16_to_f32(x[c]);
        sq = fma(v, v, sq);
    }
    return rsqrt(wg_sum(sq) / (float)K + eps);
}

inline float gemv_act(const __global ushort* x, const __global ushort* rms_w, int c, int K, int act, float rstd) {
    if (act == 2) {
        float xn = rb(bf16_to_f32(x[c]) * rstd);
        return rb(xn * (rms_w ? bf16_to_f32(rms_w[c]) : 1.0f));
    }
    if (act == 1) return rb(rb(silu_f(bf16_to_f32(x[c]))) * bf16_to_f32(x[K + c]));
    if (act == 3) return rb(gelu_tanh_f(bf16_to_f32(x[c])));
    return bf16_to_f32(x[c]);
}

inline void gemv_stage(const __global ushort* x, const __global ushort* rms_w, float eps, int K, int act,
                       __local ushort* s_x) {
    float rstd = gemv_rstd(x, K, act, eps);
    for (int c = get_local_id(0); c < K; c += 256) s_x[c] = f32_to_bf16(gemv_act(x, rms_w, c, K, act, rstd));
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline float gemv_stage_opt(const __global ushort* x, const __global ushort* rms_w, float eps, int K, int act,
                            int use_slm, __local ushort* s_x) {
    float rstd = gemv_rstd(x, K, act, eps);
    if (use_slm) {
        for (int c = get_local_id(0); c < K; c += 256) s_x[c] = f32_to_bf16(gemv_act(x, rms_w, c, K, act, rstd));
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    return rstd;
}

inline float gemv_x_val(const __local ushort* s_x, int use_slm, const __global ushort* x,
                        const __global ushort* rms_w, int c, int K, int act, float rstd) {
    return use_slm ? bf16_to_f32(s_x[c]) : rb(gemv_act(x, rms_w, c, K, act, rstd));
}

// BF16 output with the linear result rounded to BF16 before a residual add.
inline void gemv_store_rounded(__global ushort* out, int n, float acc, const __global ushort* bias,
                               const __global ushort* residual) {
    if (bias) acc += bf16_to_f32(bias[n]);
    if (residual) acc = bf16_to_f32(residual[n]) + rb(acc);
    out[n] = f32_to_bf16(acc);
}

// BF16 output with bias and residual added in FP32.
inline void gemv_store_f32(__global ushort* out, int n, float acc, const __global ushort* bias,
                           const __global ushort* residual) {
    if (bias) acc += bf16_to_f32(bias[n]);
    if (residual) acc += bf16_to_f32(residual[n]);
    out[n] = f32_to_bf16(acc);
}

GEMV_ATTR __kernel void bf16_gemv(const __global ushort* x, const __global ushort* rms_w, float eps,
                                  const __global ushort* w, const __global ushort* bias,
                                  const __global ushort* residual, __global ushort* out, int N, int K, int act,
                                  int use_slm, __local ushort* s_x) {
    float rstd = gemv_stage_opt(x, rms_w, eps, K, act, use_slm, s_x);
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    const __global ushort* wr = w + (long)n * K;
    float acc = 0.0f;
    if (use_slm) {
        int k8 = K & ~7;
        for (int c = lane * 8; c < k8; c += 128) {
            ushort8 wv = vload8(0, wr + c);
            ushort8 xv = vload8(0, s_x + c);
            acc = fma(bf16_to_f32(wv.s0), bf16_to_f32(xv.s0), acc);
            acc = fma(bf16_to_f32(wv.s1), bf16_to_f32(xv.s1), acc);
            acc = fma(bf16_to_f32(wv.s2), bf16_to_f32(xv.s2), acc);
            acc = fma(bf16_to_f32(wv.s3), bf16_to_f32(xv.s3), acc);
            acc = fma(bf16_to_f32(wv.s4), bf16_to_f32(xv.s4), acc);
            acc = fma(bf16_to_f32(wv.s5), bf16_to_f32(xv.s5), acc);
            acc = fma(bf16_to_f32(wv.s6), bf16_to_f32(xv.s6), acc);
            acc = fma(bf16_to_f32(wv.s7), bf16_to_f32(xv.s7), acc);
        }
        for (int c = k8 + lane; c < K; c += 16) acc = fma(bf16_to_f32(wr[c]), bf16_to_f32(s_x[c]), acc);
    } else {
        for (int c = lane; c < K; c += 16) {
            acc = fma(bf16_to_f32(wr[c]), rb(gemv_act(x, rms_w, c, K, act, rstd)), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_rounded(out, n, acc, bias, residual);
}

GEMV_ATTR __kernel void fp8_gemv(const __global ushort* x, const __global ushort* rms_w, float eps,
                                 const __global uchar* w, const __global float* ws, int ws_scalar,
                                 const __global ushort* bias, const __global ushort* residual, __global ushort* out,
                                 int N, int K, int act, int use_slm, __local ushort* s_x) {
    float rstd = gemv_stage_opt(x, rms_w, eps, K, act, use_slm, s_x);
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    const __global uchar* wr = w + (long)n * K;
    float acc = 0.0f;
    for (int c = lane; c < K; c += 16) {
        acc = fma(fp8e4m3_to_f32(wr[c]), gemv_x_val(s_x, use_slm, x, rms_w, c, K, act, rstd), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_rounded(out, n, acc * (ws_scalar ? ws[0] : ws[n]), bias, residual);
}

// vec16: the CUDA vector path (K % 16 == 0, 16-byte aligned rows) sums each 16-element run
// before applying its E8M0 scale; otherwise every element is scaled first.
GEMV_ATTR __kernel void mxfp8_gemv(const __global ushort* x, const __global ushort* rms_w, float eps,
                                   const __global uchar* w, const __global uchar* sc, const __global ushort* bias,
                                   const __global ushort* residual, __global ushort* out, int N, int K, int act,
                                   int vec16, int use_slm, __local ushort* s_x) {
    float rstd = gemv_stage_opt(x, rms_w, eps, K, act, use_slm, s_x);
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    const __global uchar* wr = w + (long)n * K;
    const __global uchar* sr = sc + (long)n * (K >> 5);
    float acc = 0.0f;
    if (vec16) {
        for (int vi = lane; vi < (K >> 4); vi += 16) {
            float sub = 0.0f;
            for (int j = 0; j < 16; ++j) {
                int c = vi * 16 + j;
                sub = fma(fp8e4m3_to_f32(wr[c]), gemv_x_val(s_x, use_slm, x, rms_w, c, K, act, rstd), sub);
            }
            acc = fma(sub, e8m0_to_f32(sr[vi >> 1]), acc);
        }
    } else {
        for (int c = lane; c < K; c += 16) {
            acc = fma(fp8e4m3_to_f32(wr[c]) * e8m0_to_f32(sr[c >> 5]),
                      gemv_x_val(s_x, use_slm, x, rms_w, c, K, act, rstd), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_f32(out, n, acc, bias, residual);
}

inline float nvfp4_gemv_x_val(const __local ushort* s_x, int use_slm, const __global ushort* x,
                              const __global ushort* rms_w, const __global ushort* pqs,
                              const __global ushort* smooth, int c, int K, int act, float rstd) {
    if (use_slm) return bf16_to_f32(s_x[c]);
    float v = gemv_act(x, rms_w, c, K, act, rstd);
    if (pqs) v *= bf16_to_f32(pqs[c]);
    if (smooth) {
        float sm = bf16_to_f32(smooth[c]);
        v = fabs(sm) > 1e-12f ? v / sm : 0.0f;
    }
    return rb(v);
}

GEMV_ATTR __kernel void nvfp4_gemv(const __global ushort* x, const __global ushort* rms_w, float eps,
                                   const __global ushort* pqs, const __global ushort* smooth,
                                   __global ushort* x_act_out, const __global uchar* w, const __global uchar* sfb,
                                   const __global float* ws2, const __global ushort* bias,
                                   const __global ushort* residual, __global ushort* out, int N, int K, int act,
                                   int use_slm, __local ushort* s_x) {
    float rstd = gemv_rstd(x, K, act, eps);
    bool write_act = x_act_out && get_group_id(0) == 0;
    if (use_slm || write_act) {
        for (int c = get_local_id(0); c < K; c += 256) {
            float v = gemv_act(x, rms_w, c, K, act, rstd);
            if (pqs) v *= bf16_to_f32(pqs[c]);
            if (write_act) x_act_out[c] = f32_to_bf16(v);
            if (use_slm) {
                if (smooth) {
                    float sm = bf16_to_f32(smooth[c]);
                    v = fabs(sm) > 1e-12f ? v / sm : 0.0f;
                }
                s_x[c] = f32_to_bf16(v);
            }
        }
        if (use_slm) barrier(CLK_LOCAL_MEM_FENCE);
    }
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    int kb = K >> 4;
    const __global uchar* wr = w + (long)n * (K >> 1);
    const __global uchar* sr = sfb + (long)n * kb;
    float acc = 0.0f;
    for (int blk = lane; blk < kb; blk += 16) {
        float sub = 0.0f;
        for (int j = 0; j < 8; ++j) {
            uchar b = wr[blk * 8 + j];
            int c0 = blk * 16 + 2 * j;
            sub = fma(c_e2m1_lut[b & 15],
                      nvfp4_gemv_x_val(s_x, use_slm, x, rms_w, pqs, smooth, c0, K, act, rstd), sub);
            sub = fma(c_e2m1_lut[b >> 4],
                      nvfp4_gemv_x_val(s_x, use_slm, x, rms_w, pqs, smooth, c0 + 1, K, act, rstd), sub);
        }
        acc = fma(sub, fp8e4m3_to_f32(sr[blk]), acc);
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_rounded(out, n, acc * ws2[n], bias, residual);
}

GEMV_ATTR __kernel void gguf_gemv(const __global ushort* x, const __global ushort* rms_w, float eps,
                                  const __global uchar* raw, uint t, int blk_elems, int blk_bytes,
                                  const __global ushort* bias, const __global ushort* residual, __global ushort* out,
                                  int N, int K, int act, __local ushort* s_x) {
    gemv_stage(x, rms_w, eps, K, act, s_x);
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    int nb = K / blk_elems;
    const __global uchar* row = raw + (long)n * nb * blk_bytes;
    float acc = 0.0f;
    for (int bi = 0; bi < nb; ++bi) {
        const __global uchar* blk = row + (long)bi * blk_bytes;
        for (int i = lane; i < blk_elems; i += 16) {
            acc = fma(gguf_val(blk, t, i), bf16_to_f32(s_x[bi * blk_elems + i]), acc);
        }
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_f32(out, n, acc, bias, residual);
}

// SVDQuant rank-R residual for M = 1: mid = down . x, then y += up . mid.
GEMV_ATTR __kernel void svd_down(const __global ushort* x, const __global ushort* down, __global float* mid, int R,
                                 int K) {
    int r = get_group_id(0) * 16 + get_sub_group_id();
    if (r >= R) return;
    int lane = get_sub_group_local_id();
    const __global ushort* dr = down + (long)r * K;
    float acc = 0.0f;
    for (int c = lane; c < K; c += 16) acc = fma(bf16_to_f32(x[c]), bf16_to_f32(dr[c]), acc);
    acc = sub_group_reduce_add(acc);
    if (lane == 0) mid[r] = acc;
}

__kernel void svd_up_add(const __global float* mid, const __global ushort* up, __global ushort* y, int N, int R) {
    int n = get_global_id(0);
    if (n >= N) return;
    const __global ushort* ur = up + (long)n * R;
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) acc = fma(mid[r], bf16_to_f32(ur[r]), acc);
    y[n] = f32_to_bf16(bf16_to_f32(y[n]) + acc);
}

// ---------------------------------------------------------------------------------------------
// MXFP8 activation quantizer with cuBLASLt-swizzled E8M0 scales
// ---------------------------------------------------------------------------------------------

// One work-item per (row, 32-column block) of every 4-block scale tile; blocks past K only
// write a zero scale, as the CUDA kernel zero-pads the packed 4-scale word. Scales are the
// smallest power of two >= amax / 448 (at least 2^-127, encoded as 0), the elements E4M3 of
// x / scale.
__kernel void mxfp8_quant_act_swizzled(const __global void* x, int code, int act, __global uchar* q,
                                       __global uchar* sc_swiz, long m_rows, long k, long kb_count,
                                       long c_tiles) {
    long idx = get_global_id(0);
    if (idx >= m_rows * c_tiles * 4) return;
    long m = idx / (c_tiles * 4);
    long blk = idx - m * c_tiles * 4;
    long ct = blk >> 2;
    int c_in = (int)(blk & 3);
    uchar e8m0 = 0;
    if (blk < kb_count) {
        float v[32];
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) {
            float t = ld(x, m * k + blk * 32 + i, code);
            if (act == 1) t = gelu_tanh_f(t);
            v[i] = t;
            amax = fmax(amax, fabs(t));
        }
        float inv_scale = 0.0f;
        if (amax > 0.0f) {
            float min_e8m0 = as_float(0x00400000u);
            uint u = as_uint(fmax(amax * (1.0f / 448.0f), min_e8m0));
            int exp_b = u <= 0x00400000u ? 0 : (int)((u + 0x007fffffu) >> 23);
            exp_b = min(exp_b, 254);
            e8m0 = (uchar)exp_b;
            inv_scale = 1.0f / (exp_b == 0 ? min_e8m0 : as_float((uint)exp_b << 23));
        }
        for (int i = 0; i < 32; ++i) {
            float qs = fmin(fmax(v[i] * inv_scale, -448.0f), 448.0f);
            q[m * k + blk * 32 + i] = amax > 0.0f ? f32_to_e4m3_satfinite(qs) : 0;
        }
    }
    long rem = m & 127;
    long swiz = (((m >> 7) * c_tiles + ct) << 9) + ((rem & 31) << 4) + ((rem >> 5) << 2) + c_in;
    sc_swiz[swiz] = e8m0;
}

// ---------------------------------------------------------------------------------------------
// INT8 x INT8 -> INT32 GEMM with the fused dequant epilogue
// ---------------------------------------------------------------------------------------------

// `C[8 rows x 16 columns] += A[8 x 32] * B[32 x 16]` for one 16-wide sub-group: work-item j holds
// A[r][2j..2j+1] of each row r in `a`, column j of B (32 K-ordered bytes) in `b`, and receives
// column j of C. Devices with 16-wide minimum sub-groups (those with 2D block IO) use the
// matrix engine; others compute the same integers with sub-group broadcasts.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io) && \
    !defined(DK_QUANT_NO_XMX)
inline int8 mad_i8_k32(short8 a, int8 b, int8 acc) { return intel_sub_group_i8_i8_matrix_mad_k32(a, b, acc); }
#else
inline int8 mad_i8_k32(short8 a, int8 b, int8 acc) {
    int ra[8];
    vstore8(acc, 0, ra);
    short sa[8];
    vstore8(a, 0, sa);
    int bw[8];
    vstore8(b, 0, bw);
    for (int j = 0; j < 16; ++j) {
        char2 bj = as_char2((ushort)(bw[j >> 1] >> ((j & 1) * 16)));
        for (int r = 0; r < 8; ++r) {
            char2 aj = as_char2((short)sub_group_broadcast((int)sa[r], j));
            ra[r] += (int)aj.x * (int)bj.x + (int)aj.y * (int)bj.y;
        }
    }
    return vload8(0, ra);
}
#endif

// D = T(acc * xs[m] * ws[n] + bias[n]) with the bias in the output dtype (0 when absent); the
// residual form is D = T(resid[m, n] + rscale[n] * T(...)), or D = T(resid[m, n] + ...) rounded
// once when rscale is null. A: [M, K] row-major, B: [N, K]
// row-major, D: [M, N]. Each sub-group owns 32 rows x 16 columns; K % 8 == 0.
__attribute__((reqd_work_group_size(64, 1, 1))) __attribute__((intel_reqd_sub_group_size(16)))
__kernel void int8_gemm_dequant(const __global char* A, const __global char* B, const __global float* xs,
                                const __global float* ws, const __global void* bias, const __global void* rscale,
                                const __global void* resid, __global void* D, int M, int N, int K, int code) {
    int lane = get_sub_group_local_id();
    int n = (get_group_id(0) * 4 + get_sub_group_id()) * 16 + lane;
    int m0 = get_group_id(1) * 32;
    const __global char* brow = B + (long)min(n, N - 1) * K;
    int8 acc[4];
    for (int t = 0; t < 4; ++t) acc[t] = (int8)(0);
    for (int k0 = 0; k0 < K; k0 += 32) {
        int8 b;
        if (n < N && k0 + 32 <= K) {
            b = (int8)(as_int4(vload16(0, brow + k0)), as_int4(vload16(0, brow + k0 + 16)));
        } else {
            char bb[32];
            for (int i = 0; i < 32; ++i) bb[i] = (n < N && k0 + i < K) ? brow[k0 + i] : 0;
            b = (int8)(as_int4(vload16(0, bb)), as_int4(vload16(0, bb + 16)));
        }
        int kk = k0 + 2 * lane;
        for (int t = 0; t < 4; ++t) {
            short sa[8];
            for (int r = 0; r < 8; ++r) {
                int row = m0 + t * 8 + r;
                sa[r] = (row < M && kk < K) ? as_short(vload2(0, A + (long)row * K + kk)) : (short)0;
            }
            acc[t] = mad_i8_k32(vload8(0, sa), b, acc[t]);
        }
    }
    if (n >= N) return;
    float wsn = ws[n];
    float bn = bias ? ld(bias, n, code) : 0.0f;
    for (int t = 0; t < 4; ++t) {
        int c[8];
        vstore8(acc[t], 0, c);
        for (int r = 0; r < 8; ++r) {
            int row = m0 + t * 8 + r;
            if (row >= M) break;
            long o = (long)row * N + n;
            float v = fma((float)c[r] * xs[row], wsn, bn);
            if (rscale) {
                v = fma(round_to(v, code), ld(rscale, n, code), ld(resid, o, code));
            } else if (resid) {
                v = v + ld(resid, o, code);
            }
            st(D, o, code, v);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// W4A8 ConvRot: 4-bit codebook weights with E4M3 group scales and FP32 row scales
// ---------------------------------------------------------------------------------------------

// INT8 weight: codebook[code] * s_rel rounded to nearest even and saturated (NaN -> 0).
inline char w4a8_i8(float lut, uchar s_rel) { return convert_char_sat_rte(lut * fp8e4m3_to_f32(s_rel)); }

__kernel void w4a8_unpack_i8_tile(const __global uchar* w_q4, const __global uchar* s_rel, const __global float* cb,
                                  __global char* out, long row_offset, long k, int group, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long kc = (k >> 4) << 4;
    long r = idx / kc;
    long c = idx - r * kc;
    long rg = row_offset + r;
    uchar b = w_q4[rg * (k >> 1) + (c >> 1)];
    out[r * k + c] = w4a8_i8(cb[(c & 1) ? (b >> 4) : (b & 15)], s_rel[rg * (k / group) + c / group]);
}

GEMV_ATTR __kernel void w4a8_gemv(const __global char* q_act, const __global float* row_scale, const __global uchar* w_q4,
                                  const __global uchar* s_rel, const __global float* s_channel,
                                  const __global float* cb, const __global ushort* bias,
                                  const __global ushort* residual, __global ushort* out, int N, int K, int group) {
    int n = get_group_id(0) * 16 + get_sub_group_id();
    if (n >= N) return;
    int lane = get_sub_group_local_id();
    const __global uchar* wr = w_q4 + (long)n * (K >> 1);
    const __global uchar* sr = s_rel + (long)n * (K / group);
    int acc = 0;
    for (int c2 = lane; c2 < (K >> 1); c2 += 16) {
        int c = c2 << 1;
        uchar b = wr[c2];
        acc += (int)w4a8_i8(cb[b & 15], sr[c / group]) * (int)q_act[c];
        acc += (int)w4a8_i8(cb[b >> 4], sr[(c + 1) / group]) * (int)q_act[c + 1];
    }
    acc = sub_group_reduce_add(acc);
    if (lane == 0) gemv_store_rounded(out, n, (float)acc * *row_scale * s_channel[n], bias, residual);
}

// f32 -> UE4M3 block scale: non-positive and NaN give 0, larger values saturate at 448.
inline uchar f32_to_ue4m3(float v) { return v > 0.0f ? f32_to_e4m3_satfinite(fmin(v, 448.0f)) : 0; }

// Two alternating least-squares passes for one group's scale against the sorted codebook.
inline float w4a8_als(const float* gw, const float* lut, uchar* codes) {
    float gmax = 0.0f;
    for (int i = 0; i < 16; ++i) gmax = fmax(gmax, fabs(gw[i]));
    float gs = fmax(gmax, 1e-8f);
    for (int als = 0; als < 2; ++als) {
        float inv_gs = 1.0f / gs;
        float num = 0.0f, den = 0.0f;
        for (int i = 0; i < 16; ++i) {
            float nv = gw[i] * inv_gs;
            int best = 0;
            float best_d = fabs(nv - lut[0]);
            for (int c = 1; c < 16; ++c) {
                float d = fabs(nv - lut[c]);
                if (d < best_d) {
                    best_d = d;
                    best = c;
                }
            }
            codes[i] = (uchar)best;
            num = fma(gw[i], lut[best], num);
            den = fma(lut[best], lut[best], den);
        }
        gs = fmax(num / fmax(den, 1e-8f), 1e-8f);
    }
    return gs;
}

// One group per row: Hadamard-256 rotation into `rot`, then per 16-element group an ALS scale,
// a row scale from the largest reconstructed magnitude, and codes chosen against the INT8 grid
// the unpacker reproduces. K % 256 == 0.
ROW_ATTR __kernel void w4a8_quantize(const __global float* w, const __global float* cb, __global uchar* q_w4,
                                     __global uchar* s_rel, __global float* s_channel, __global float* rot, long K) {
    __local float s[256];
    long row = get_group_id(0);
    int tid = get_local_id(0);
    float lut[16];
    for (int i = 0; i < 16; ++i) lut[i] = cb[i];
    const __global float* src = w + row * K;
    __global float* rr = rot + row * K;
    for (long g = 0; g < K; g += 256) rr[g + tid] = rotate256(s, tid, src[g + tid], RM_SEQ_UNNORM256);
    barrier(CLK_GLOBAL_MEM_FENCE);
    long kb = K >> 4;
    float gw[16];
    uchar codes[16];
    float local_max = 0.0f;
    for (long blk = tid; blk < kb; blk += 256) {
        for (int i = 0; i < 16; ++i) gw[i] = rr[blk * 16 + i];
        float gs = w4a8_als(gw, lut, codes);
        for (int i = 0; i < 16; ++i) local_max = fmax(local_max, fabs(lut[codes[i]] * gs));
    }
    float s_chan = fmax(wg_max(local_max) / 127.0f, 1e-8f);
    if (tid == 0) s_channel[row] = s_chan;
    float inv_s_chan = 1.0f / s_chan;
    for (long blk = tid; blk < kb; blk += 256) {
        for (int i = 0; i < 16; ++i) gw[i] = rr[blk * 16 + i];
        float gs = w4a8_als(gw, lut, codes);
        uchar sr = f32_to_ue4m3(gs * inv_s_chan);
        s_rel[row * kb + blk] = sr;
        float grid[16];
        for (int c = 0; c < 16; ++c) grid[c] = (float)w4a8_i8(lut[c], sr);
        for (int j = 0; j < 8; ++j) {
            int cc[2];
            for (int h = 0; h < 2; ++h) {
                float t = gw[2 * j + h] * inv_s_chan;
                int best = 0;
                float best_d = fabs(t - grid[0]);
                for (int c = 1; c < 16; ++c) {
                    float d = fabs(t - grid[c]);
                    if (d < best_d) {
                        best_d = d;
                        best = c;
                    }
                }
                cc[h] = best;
            }
            q_w4[row * (K >> 1) + blk * 8 + j] = (uchar)(cc[0] | (cc[1] << 4));
        }
    }
}

// ---------------------------------------------------------------------------------------------
// NVFP4 quantizers
// ---------------------------------------------------------------------------------------------

// f32 -> E2M1 nibble, round to nearest even (quant4.cu f32_to_e2m1_nibble).
inline uchar f32_to_e2m1(float v) {
    uchar sign = v < 0.0f ? 8 : 0;
    float a = fabs(v);
    uchar c = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5 : a <= 5.0f ? 6 : 7;
    return sign | c;
}

inline uchar pack_e2m1_lo_first(float v0, float v1) { return f32_to_e2m1(v0) | (f32_to_e2m1(v1) << 4); }

// Activated (act: 0 none, 1 GELU-tanh, 2 SwiGLU, 3 RMSNorm), pre-quant-scaled value, before smoothing.
inline float nvfp4_raw(const __global void* xr, long c, long K, int act, const __global void* rw, float rstd,
                       const __global void* pqs, int code) {
    float v = fq_act(xr, c, K, act, rw, rstd, code);
    return pqs ? v * ld(pqs, c, code) : v;
}

inline float nvfp4_smooth(float v, const __global void* sm, long c, int code) {
    if (!sm) return v;
    float d = ld(sm, c, code);
    return fabs(d) > 1e-12f ? v / d : 0.0f;
}

// One group per padded row: rows >= m_real are zeroed. Row scale = absmax / (448 * 6), UE4M3
// scale per 16, E2M1 elements packed low nibble first.
ROW_ATTR __kernel void nvfp4_quant_act(const __global void* x, int act, const __global void* rw, float eps,
                                       const __global void* pqs, const __global void* sm, __global void* x_act_out,
                                       __global uchar* q, __global uchar* sfa, __global float* s2_out, long m_real,
                                       long K, int code) {
    long row = get_group_id(0);
    int tid = get_local_id(0);
    long kh = K >> 1;
    long kb = K >> 4;
    if (row >= m_real) {
        for (long i = tid; i < kh; i += 256) q[row * kh + i] = 0;
        for (long i = tid; i < kb; i += 256) sfa[row * kb + i] = 0;
        if (tid == 0) s2_out[row] = 0.0f;
        return;
    }
    long elem = code == DK_F32 ? 4 : 2;
    const __global uchar* xr = (const __global uchar*)x + row * (act == 2 ? 2 * K : K) * elem;
    float rstd = fq_rstd(xr, K, act, eps, code);
    float lmax = 0.0f;
    for (long c = tid; c < K; c += 256) {
        float raw = nvfp4_raw(xr, c, K, act, rw, rstd, pqs, code);
        if (x_act_out) st(x_act_out, row * K + c, code, raw);
        lmax = fmax(lmax, fabs(nvfp4_smooth(raw, sm, c, code)));
    }
    float s2 = wg_max(lmax) / (448.0f * 6.0f);
    if (!(s2 > 0.0f)) s2 = 1e-12f;
    if (tid == 0) s2_out[row] = s2;
    float inv_s2 = 1.0f / s2;
    for (long blk = tid; blk < kb; blk += 256) {
        float v[16];
        float bmax = 0.0f;
        for (int i = 0; i < 16; ++i) {
            long c = blk * 16 + i;
            v[i] = nvfp4_smooth(nvfp4_raw(xr, c, K, act, rw, rstd, pqs, code), sm, c, code);
            bmax = fmax(bmax, fabs(v[i]));
        }
        uchar bs = f32_to_ue4m3((bmax * (1.0f / 6.0f)) * inv_s2);
        sfa[row * kb + blk] = bs;
        float q_bs = fp8e4m3_to_f32(bs) * s2;
        float inv = q_bs > 0.0f ? 1.0f / q_bs : 0.0f;
        for (int j = 0; j < 8; ++j) {
            q[row * kh + blk * 8 + j] = pack_e2m1_lo_first(fmin(fmax(v[2 * j] * inv, -6.0f), 6.0f),
                                                           fmin(fmax(v[2 * j + 1] * inv, -6.0f), 6.0f));
        }
    }
}

// Offline weight quantizer: one work-item per 16-element block; bytes hold the first element in
// the high nibble (ComfyUI storage).
__kernel void nvfp4_quantize_hi_first(const __global float* w, float pts, __global uchar* q, __global uchar* sc,
                                      long k, long total) {
    long idx = get_global_id(0);
    if (idx >= total) return;
    long kb = k >> 4;
    long r = idx / kb;
    long blk = idx - r * kb;
    const __global float* src = w + r * k + blk * 16;
    float bmax = 0.0f;
    for (int i = 0; i < 16; ++i) bmax = fmax(bmax, fabs(src[i]));
    float inv_ts = pts > 0.0f ? 1.0f / pts : 0.0f;
    uchar bs = f32_to_ue4m3((bmax * (1.0f / 6.0f)) * inv_ts);
    sc[idx] = bs;
    float total_sc = fp8e4m3_to_f32(bs) * pts;
    float inv = total_sc > 0.0f ? 1.0f / total_sc : 0.0f;
    for (int j = 0; j < 8; ++j) {
        uchar lo = pack_e2m1_lo_first(fmin(fmax(src[2 * j] * inv, -6.0f), 6.0f), fmin(fmax(src[2 * j + 1] * inv, -6.0f), 6.0f));
        q[r * (k >> 1) + blk * 8 + j] = (uchar)((lo << 4) | (lo >> 4));
    }
}
