// INT8 SageAttention (cuda/ck/sage_attention: quant_qk_int8.cu, quant_v_int8.cu,
// qk_int_sv_i8_cuda.cuh behind sage_attn_launcher.cu).
//
// Without SA_D this file builds the quantizers: the K anchor detector, per-thread INT8 Q / K with
// the Hadamard rotations and per-channel INT8 V. With SA_D (64, 128 or 256) and SA_CK (the CUDA
// CTA_K, 64 or 128) it builds the attention kernel for that head dimension and key tile.
//
// Every FP32 step follows the CUDA source operation by operation; FMAs are written explicitly
// where CUDA uses fmaf, and contraction is off so the compiler fuses nothing else.

#pragma OPENCL FP_CONTRACT OFF

#define FOR8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

inline float sa_ld(const __global ushort* p, long i, const int bf) {
    const ushort h = p[i];
    return bf ? bf16_to_f32(h) : f16_to_f32(h);
}

#ifndef SA_D

// ---------------------------------------------------------------------------------------------
// K anchor detector (detect_k_anchor)
// ---------------------------------------------------------------------------------------------

#define SA_SAMPLES 9

// One 128-item group per (KV head, batch). Samples nine evenly spaced keys, picks the sample with
// the least residual energy against the others, and keeps it as the anchor (its key index) only
// when it lowers the sampled energy without raising the sampled absmax by more than 12.5%;
// otherwise writes -1. The decision is discrete; work-group reductions replace CUDA's warp trees.
__attribute__((reqd_work_group_size(128, 1, 1))) __kernel void sage_k_anchor(
    const __global ushort* k, long sb, long sh, long sn, int lk, int c, int h_kv, int bf,
    __global int* anchors) {
    __local float smp[SA_SAMPLES * 256];
    const int h = get_group_id(0);
    const int b = get_group_id(1);
    const int tid = get_local_id(0);
    const __global ushort* base = k + b * sb + h * sh;
    for (int idx = tid; idx < SA_SAMPLES * c; idx += 128) {
        const int s = idx / c;
        const int ch = idx - s * c;
        const int row = s * (lk - 1) / (SA_SAMPLES - 1);
        smp[idx] = sa_ld(base, (long)row * sn + ch, bf);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    float oe = 0.0f, om = 0.0f;
    float cand[SA_SAMPLES];
    for (int i = 0; i < SA_SAMPLES; ++i) cand[i] = 0.0f;
    for (int ch = tid; ch < c; ch += 128) {
        float sum = 0.0f;
        for (int s = 0; s < SA_SAMPLES; ++s) {
            const float x = smp[s * c + ch];
            oe = fma(x, x, oe);
            om = fmax(om, fabs(x));
            sum += x;
        }
        for (int i = 0; i < SA_SAMPLES; ++i) {
            const float dist = fma((float)SA_SAMPLES, smp[i * c + ch], -sum);
            cand[i] = fma(dist, dist, cand[i]);
        }
    }
    int best = 0;
    float best_dist = 3.402823466e+38f;
    for (int i = 0; i < SA_SAMPLES; ++i) {
        const float dist = work_group_reduce_add(cand[i]);
        if (dist < best_dist) {
            best = i;
            best_dist = dist;
        }
    }
    float be = 0.0f, bm = 0.0f;
    for (int ch = tid; ch < c; ch += 128) {
        const float a = smp[best * c + ch];
        for (int s = 0; s < SA_SAMPLES; ++s) {
            const float r = smp[s * c + ch] - a;
            be = fma(r, r, be);
            bm = fmax(bm, fabs(r));
        }
    }
    const float toe = work_group_reduce_add(oe);
    const float tom = work_group_reduce_max(om);
    const float tbe = work_group_reduce_add(be);
    const float tbm = work_group_reduce_max(bm);
    if (tid == 0) {
        anchors[b * h_kv + h] = (tbe < toe && tbm <= tom * 1.125f) ? best * (lk - 1) / (SA_SAMPLES - 1) : -1;
    }
}

// ---------------------------------------------------------------------------------------------
// Per-thread INT8 Q / K (quant_q_kernel, quant_k_kernel)
// ---------------------------------------------------------------------------------------------

// Random diagonal applied before the signed H128 (apply_convrot_sign128): bit ch of this 128-bit
// mask clear flips the sign of channel ch. Q and K share it, so Q . K is unchanged.
__constant uint SA_SIGNS[4] = {0x1035997bu, 0x8087f5eeu, 0xee2e4e1au, 0x71132418u};

// Rotates one row held as `cpl` consecutive channels per lane (lane l: channels l * cpl ..).
// rot 4: H4 on each group of four channels; 64: H64; 128: signs, then H128; 129: H128 per
// 128-channel tile. Stages run over channel bits in increasing order as in CUDA (convrot4, then
// the lane butterflies): the lower element of each pair becomes lo + hi and the upper lo - hi,
// with the 0.5 of H4 after the second stage and the remaining normalization last, so the FP32
// results match CUDA's bit for bit.
inline void sa_rotate(float* v, const int cpl, const int lane, const int rot) {
    if (rot == 128) {
#pragma unroll
        for (int k = 0; k < cpl; ++k) {
            const int ch = lane * cpl + k;
            const uint flip = ((SA_SIGNS[ch >> 5] >> (ch & 31)) & 1u) ^ 1u;
            v[k] = as_float(as_uint(v[k]) ^ (flip << 31));
        }
    }
    const int bits = rot == 4 ? 2 : (rot == 64 ? 6 : 7);
#pragma unroll
    for (int bit = 0; bit < bits; ++bit) {
        const int m = 1 << bit;
        if (m < cpl) {
#pragma unroll
            for (int k = 0; k < cpl; ++k) {
                if ((k & m) == 0) {
                    const float lo = v[k];
                    const float hi = v[k | m];
                    v[k] = lo + hi;
                    v[k | m] = lo - hi;
                }
            }
        } else {
            const uint lm = (uint)(m / cpl);
            const bool upper = (lane & lm) != 0;
#pragma unroll
            for (int k = 0; k < cpl; ++k) {
                const float other = intel_sub_group_shuffle_xor(v[k], lm);
                v[k] = upper ? other - v[k] : v[k] + other;
            }
        }
        if (bit == 1) {
#pragma unroll
            for (int k = 0; k < cpl; ++k) v[k] *= 0.5f;
        }
    }
    if (rot == 64) {
#pragma unroll
        for (int k = 0; k < cpl; ++k) v[k] *= 0.25f;
    } else if (rot != 4) {
#pragma unroll
        for (int k = 0; k < cpl; ++k) v[k] *= 0.1767766952966369f;
    }
}

// Loads `cpl` consecutive channels of one row (four at a time) as FP32.
inline void sa_load_row(float* v, const __global ushort* p, const int cpl, const int bf) {
#pragma unroll
    for (int k = 0; k < cpl; k += 4) {
        const float4 f = bf ? as_float4(convert_uint4(vload4(0, p + k)) << (uint4)(16))
                            : vload_half4(0, (const __global half*)(p + k));
        v[k] = f.s0;
        v[k + 1] = f.s1;
        v[k + 2] = f.s2;
        v[k + 3] = f.s3;
    }
}

// One 512-item group (32 subgroups) per block of rows: 128 query rows for Q (is_k 0, `bs` =
// WARPQ), CTA_K keys for K (`bs` = CTA_K), each subgroup holding rows sg + 32 i with `cpl` channels per lane. Every row
// is read once: loaded (minus the K anchor key when one was chosen), rotated and kept in registers
// while the row maxima meet in local memory. A Q scale group is the rows (r / WARPQ) * WARPQ +
// r % 8 + 8 j (index (r / WARPQ) * 8 + r % 8), the rows one CUDA MMA thread holds; a K group is the
// keys of a CTA_K block with equal (r % 8) / 2 (index block * 4 + (r % 8) / 2). Scale = absmax /
// 127 + 1e-7 over the group, codes = rint(x * (1 / scale)) saturated.
inline void sa_quant_body(const __global ushort* x, long sb, long sh, long sn, __global char* out,
                          __global float* scales, const __global int* anchors, int L, int H, int is_k,
                          int bs, int bf, const int cpl, const int rot, __local float* smax) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int blk = get_group_id(0);
    const int h = get_group_id(1);
    const int b = get_group_id(2);
    const int c = cpl * 16;
    const int brows = is_k ? bs : 128;
    const int nrows = brows / 32;
    const int row0 = blk * brows;
    const int ch0 = lane * cpl;
    const __global ushort* base = x + b * sb + h * sh + ch0;
    float bias[16];
#pragma unroll
    for (int k = 0; k < cpl; ++k) bias[k] = 0.0f;
    if (is_k) {
        const int a = anchors[b * H + h];
        if (a >= 0) sa_load_row(bias, base + (long)a * sn, cpl, bf);
    }
    // All loads are issued before the first rotation.
    float v[4][16];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i < nrows && row0 + sg + 32 * i < L) sa_load_row(v[i], base + (long)(row0 + sg + 32 * i) * sn, cpl, bf);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= nrows) break;
        const int lr = sg + 32 * i;
        float mx = 0.0f;
        if (row0 + lr < L) {
#pragma unroll
            for (int k = 0; k < cpl; ++k) v[i][k] -= bias[k];
            sa_rotate(v[i], cpl, lane, rot);
#pragma unroll
            for (int k = 0; k < cpl; ++k) mx = fmax(mx, fabs(v[i][k]));
        }
        mx = sub_group_reduce_max(mx);
        if (lane == 0) smax[lr] = mx;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const long head = (long)b * H + h;
    __global char* ob = out + head * L * c + ch0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        if (i >= nrows) break;
        const int lr = sg + 32 * i;
        float mx = 0.0f;
        int first, g;
        if (is_k) {
            const int otld = (lr & 7) >> 1;
            for (int j = 0; j < brows / 4; ++j) mx = fmax(mx, smax[8 * (j >> 1) + 2 * otld + (j & 1)]);
            first = 2 * otld;
            g = blk * 4 + otld;
        } else {
            first = lr / bs * bs + (lr & 7);
            for (int j = 0; j < bs / 8; ++j) mx = fmax(mx, smax[first + 8 * j]);
            g = (blk * 128 + lr) / bs * 8 + (lr & 7);
        }
        const float sc = mx / 127.0f + 1e-7f;
        const float inv = 1.0f / sc;
        const int groups = is_k ? (L + bs - 1) / bs * 4 : (L + 127) / 128 * (128 / bs) * 8;
        if (lr == first && lane == 0) scales[head * groups + g] = sc;
        if (row0 + lr < L) {
            __global char* o = ob + (long)(row0 + lr) * c;
#pragma unroll
            for (int k = 0; k < cpl; k += 4) {
                vstore4(convert_char4_sat_rte((float4)(v[i][k], v[i][k + 1], v[i][k + 2], v[i][k + 3]) * inv), 0, o + k);
            }
        }
    }
}

// One kernel per head dimension (channels per lane) and rotation, so the rotation unrolls.
#define SA_QUANT_KERNEL(NAME, CPL, ROT)                                                                  \
    __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(512, 1, 1)))      \
    __kernel void NAME(const __global ushort* x, long sb, long sh, long sn, __global char* out,           \
                       __global float* scales, const __global int* anchors, int L, int H, int is_k,       \
                       int bs, int bf) {                                                                  \
        __local float smax[128];                                                                          \
        sa_quant_body(x, sb, sh, sn, out, scales, anchors, L, H, is_k, bs, bf, CPL, ROT, smax);           \
    }

SA_QUANT_KERNEL(sage_quant_qk_c64_r4, 4, 4)
SA_QUANT_KERNEL(sage_quant_qk_c64_r64, 4, 64)
SA_QUANT_KERNEL(sage_quant_qk_c128_r4, 8, 4)
SA_QUANT_KERNEL(sage_quant_qk_c128_r128, 8, 128)
SA_QUANT_KERNEL(sage_quant_qk_c256_r4, 16, 4)
SA_QUANT_KERNEL(sage_quant_qk_c256_r129, 16, 129)

// ---------------------------------------------------------------------------------------------
// Per-channel INT8 V (quant_v_int8_kernel)
// ---------------------------------------------------------------------------------------------

// One 256-item group per (16 channels, KV head, batch). Scale = max(absmax * (1 / 127), 1e-12),
// codes = rint(v * (1 / scale)) saturated, written transposed to [b, h, d, padded] with zeros
// past `n`. Keys stay in order: the attention kernel reads them in the order its P operand uses,
// so CUDA's 16-key MMA permutation has no counterpart here.
__attribute__((reqd_work_group_size(256, 1, 1))) __kernel void sage_quant_v(
    const __global ushort* v, long sb, long sh, long sn, __global char* out, __global float* scales,
    int n, int padded, int H, int D, int bf) {
    const int d0 = get_group_id(0) * 16;
    const int h = get_group_id(1);
    const int b = get_group_id(2);
    const int tid = get_local_id(0);
    const __global ushort* base = v + b * sb + h * sh + d0;
    float m[16];
    for (int k = 0; k < 16; ++k) m[k] = 0.0f;
    for (int i = tid; i < n; i += 256) {
        for (int k = 0; k < 16; ++k) m[k] = fmax(m[k], fabs(sa_ld(base, (long)i * sn + k, bf)));
    }
    float inv[16];
    for (int k = 0; k < 16; ++k) {
        const float val = work_group_reduce_max(m[k]);
        const float sc = fmax(val * (1.0f / 127.0f), 1e-12f);
        inv[k] = 1.0f / sc;
        if (tid == 0) scales[(long)(b * H + h) * D + d0 + k] = sc;
    }
    __global char* ob = out + ((long)(b * H + h) * D + d0) * padded;
    for (int i = tid; i < padded; i += 256) {
        for (int k = 0; k < 16; ++k) {
            ob[(long)k * padded + i] = i < n ? convert_char_sat_rte(sa_ld(base, (long)i * sn + k, bf) * inv[k]) : (char)0;
        }
    }
}

#else
// The attention kernels need 16-wide INT8 DPAS; the launcher checks stream_supports_xmx16.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)

// ---------------------------------------------------------------------------------------------
// Attention (qk_int_sv_i8_attn_kernel, unmasked)
// ---------------------------------------------------------------------------------------------

// Each 16-wide subgroup owns 8 query rows (one XMX row block). Q stays in registers as the INT8
// DPAS A operand; K and V tiles of SA_CK keys are staged in local memory in the packed layouts
// the DPAS B operand reads with one block read, shared by the work-group's 32 subgroups.
//
// Key order: S chunk c (0 or 1) of 32-key block kb puts key kb * 32 + 2 j + c in lane j, so the
// unsigned INT8 P operand of lane j (K positions 2 j and 2 j + 1) packs chunk 0 and chunk 1 of
// that lane, which are keys 2 j and 2 j + 1 in order, and V needs no permutation. Lane j's keys
// are all in K scale group (key % 8) / 2 == j % 4, the group of the CUDA thread holding them.
//
// Per SA_CK tile, as in CUDA: integer scores, the tile maximum m_t of
// fma(s, sm_scale * log2e * q_scale * k_scale, -7.9943534) over the tile, P = rint(exp2(... - m_t))
// in [0, 255], the INT32 P x V partial over the tile, and the FP32 state rescaled by
// exp2(-|m - m_t|) on whichever side is smaller. The last tile masks keys past lk with -1e30 and
// adds the FP32 probabilities to the denominator where earlier tiles add the rounded ones.
//
// At 256 the output accumulator does not fit one subgroup, so SA_SPLIT = 2 subgroups share each
// row block: both compute the full integer scores and softmax (identical), and each accumulates
// P x V for half of the channels.

#define SA_NDC (SA_D / 32)
#define SA_NVC (SA_D / 16)
#define SA_NKB (SA_CK / 32)
#define SA_NS (SA_NKB * 2)
#if SA_D > 128
#define SA_SPLIT 2
#else
#define SA_SPLIT 1
#endif
#define SA_HVC (SA_NVC / SA_SPLIT)
#define SA_SG 32
#define SA_WG (SA_SG * 16)
#define SA_ROWS (SA_SG / SA_SPLIT * 8)
#define SA_TILE_U (SA_CK * SA_D / 4)
// K and V tiles of SA_CK * SA_D bytes each; when both would exceed 48 KiB of shared local memory
// (head_dim 256 with 128-key tiles), V is staged into the K tile after the scores instead.
#define SA_SHARED_KV (2 * SA_CK * SA_D > 48 * 1024)
#define SA_WQ (SA_D == 256 ? 16 : 32)
#define SA_U8_OFFSET 7.9943534f

// P operand of one 32-key block: rint(p0) | rint(p1) << 8 per row. Every probability is at most
// exp2(7.9943534) < 255.5 (the tile maximum maps to that offset), so adding 2^23 rounds it to the
// nearest even integer, as cvt.rni does, and leaves that integer in the low mantissa bits.
inline ushort8 sa_pack_u8(float8 p0, float8 p1) {
    const uint8 a = as_uint8(p0 + 8388608.0f);
    const uint8 b = as_uint8(p1 + 8388608.0f);
    return convert_ushort8(a | (b << (uint8)(8)));
}

// V block (kb, vc): dword i of lane j = keys kb * 32 + 4 i .. 4 i + 3 of channel vc * 16 + j.
// The quantizer zero-fills keys up to the padded length, a whole number of tiles.
inline void sa_stage_v(__local uint* vp, const __global char* vb, int padded, int kv0, int lid) {
    for (int idx = lid; idx < SA_D * SA_CK / 16; idx += SA_WG) {
        const int ch = idx / (SA_CK / 16);
        const int k0 = idx % (SA_CK / 16) * 16;
        const uint4 w = vload4(0, (const __global uint*)(vb + (long)ch * padded + kv0 + k0));
        __local uint* dst = vp + (((k0 >> 5) * SA_NVC + (ch >> 4)) * 8 + ((k0 & 31) >> 2)) * 16 + (ch & 15);
        dst[0] = w.x;
        dst[16] = w.y;
        dst[32] = w.z;
        dst[48] = w.w;
    }
}

inline void sage_attn_body(const __global char* q, const __global char* k, const __global char* v,
                           const __global float* q_scale, const __global float* k_scale,
                           const __global float* v_scale, __global ushort* o, long o_sb, long o_ss, long o_sh,
                           int lq, int lk, int h_q, int ratio, int padded, float sm_log2, __local uint* kp,
                           __local uint* vp, const int bf) {
    const int lid = get_local_id(0);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int h = get_group_id(1);
    const long bi = get_group_id(2);
    const int h_kv = h_q / ratio;
    const long bhq = bi * h_q + h;
    const long bhk = bi * h_kv + h / ratio;
    const int r0 = get_group_id(0) * SA_ROWS + sg / SA_SPLIT * 8;
    const int vc0 = sg % SA_SPLIT * SA_HVC;
    const int ntiles = (lk + SA_CK - 1) / SA_CK;
    const int qgroups = (lq + 127) / 128 * (128 / SA_WQ) * 8;
    const __global char* qb = q + bhq * lq * SA_D;
    const __global char* kb = k + bhk * lk * SA_D;
    const __global char* vb = v + bhk * SA_D * padded;
    const __global float* ksb = k_scale + bhk * ntiles * 4;
    const bool active = r0 < lq;

    short8 aq[SA_NDC];
#pragma unroll
    for (int dc = 0; dc < SA_NDC; ++dc) {
#define LOAD_Q(m) \
    aq[dc].s##m = (r0 + m < lq) ? *(const __global short*)(qb + (long)(r0 + m) * SA_D + dc * 32 + 2 * lane) : (short)0;
        FOR8(LOAD_Q)
#undef LOAD_Q
    }
    float8 qs;
#define LOAD_QS(m) qs.s##m = (r0 + m < lq) ? q_scale[bhq * qgroups + (r0 + m) / SA_WQ * 8 + (r0 + m) % 8] : 1.0f;
    FOR8(LOAD_QS)
#undef LOAD_QS

    float8 acc[SA_HVC];
#pragma unroll
    for (int vc = 0; vc < SA_HVC; ++vc) acc[vc] = (float8)(0.0f);
    // CUDA starts every thread at m = -50000 and d = 1; the four threads of a row sum to 4.
    float8 m_run = (float8)(-50000.0f);
    float8 dsum = (float8)(4.0f);

    for (int t = 0; t < ntiles; ++t) {
        const int kv0 = t * SA_CK;
        barrier(CLK_LOCAL_MEM_FENCE);
        // K block (kb, c, dc): dword i of lane j = bytes 4 i .. 4 i + 3 of head-dim chunk dc of
        // key kb * 32 + 2 j + c. Keys past lk are zero.
        for (int idx = lid; idx < SA_CK * SA_D / 16; idx += SA_WG) {
            const int key = idx / (SA_D / 16);
            const int d0 = idx % (SA_D / 16) * 16;
            uint4 w = (uint4)(0u);
            if (kv0 + key < lk) w = vload4(0, (const __global uint*)(kb + (long)(kv0 + key) * SA_D + d0));
            __local uint* dst =
                kp + ((((key >> 5) * 2 + (key & 1)) * SA_NDC + (d0 >> 5)) * 8 + ((d0 & 31) >> 2)) * 16 + ((key & 31) >> 1);
            dst[0] = w.x;
            dst[16] = w.y;
            dst[32] = w.z;
            dst[48] = w.w;
        }
#if !SA_SHARED_KV
        sa_stage_v(vp, vb, padded, kv0, lid);
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
#if !SA_SHARED_KV
        if (!active) continue;
#endif

        int8 s[SA_NS];
#pragma unroll
        for (int i = 0; i < SA_NS; ++i) {
            s[i] = (int8)(0);
#pragma unroll
            for (int dc = 0; dc < SA_NDC; ++dc) {
                const int8 bk = as_int8(intel_sub_group_block_read8(kp + (i * SA_NDC + dc) * 128));
                s[i] = intel_sub_group_i8_i8_matrix_mad_k32(aq[dc], bk, s[i]);
            }
        }

        const float ks = ksb[t * 4 + (lane & 3)];
        const float8 sm = sm_log2 * (qs * ks);
        const bool last = t + 1 == ntiles;
        float8 ml;
        if (!last) {
            int8 mi = s[0];
#pragma unroll
            for (int i = 1; i < SA_NS; ++i) mi = max(mi, s[i]);
            ml = fma(convert_float8(mi), sm, (float8)(-SA_U8_OFFSET));
        } else {
            float8 mf = (float8)(-1.0e30f);
#pragma unroll
            for (int i = 0; i < SA_NS; ++i) {
                const int key = kv0 + (i >> 1) * 32 + 2 * lane + (i & 1);
                mf = fmax(mf, key < lk ? convert_float8(s[i]) : (float8)(-1.0e30f));
            }
            ml = fma(mf, sm, (float8)(-SA_U8_OFFSET));
        }
        float8 tile_m;
#define RED_MAX(m) tile_m.s##m = sub_group_reduce_max(ml.s##m);
        FOR8(RED_MAX)
#undef RED_MAX
        const float8 m_prev = m_run;
        m_run = fmax(m_prev, tile_m);
        const float8 smaller = native_exp2(-fabs(m_prev - tile_m));
        const float8 o_scale = select((float8)(1.0f), smaller, isless(m_prev, tile_m));
        const float8 ts = select((float8)(1.0f), smaller, isless(tile_m, m_prev));
        dsum *= o_scale;
#pragma unroll
        for (int vc = 0; vc < SA_HVC; ++vc) acc[vc] *= o_scale;
        const float8 neg_m = -tile_m;

        // Rows of P sum exactly through one more DPAS against a B operand of ones (CUDA sums
        // them with dp4a).
        ushort8 ap[SA_NKB];
        float8 tot;
        if (!last) {
            int8 rsum = (int8)(0);
#pragma unroll
            for (int kb2 = 0; kb2 < SA_NKB; ++kb2) {
                const float8 p0 = native_exp2(fma(convert_float8(s[2 * kb2]), sm, neg_m));
                const float8 p1 = native_exp2(fma(convert_float8(s[2 * kb2 + 1]), sm, neg_m));
                ap[kb2] = sa_pack_u8(p0, p1);
                rsum = intel_sub_group_u8_i8_matrix_mad_k32(ap[kb2], (int8)(0x01010101), rsum);
            }
            tot = convert_float8(rsum);
        } else {
            float8 ps = (float8)(0.0f);
#pragma unroll
            for (int kb2 = 0; kb2 < SA_NKB; ++kb2) {
                const int key = kv0 + kb2 * 32 + 2 * lane;
                const float8 x0 = key < lk ? convert_float8(s[2 * kb2]) : (float8)(-1.0e30f);
                const float8 x1 = key + 1 < lk ? convert_float8(s[2 * kb2 + 1]) : (float8)(-1.0e30f);
                const float8 p0 = native_exp2(fma(x0, sm, neg_m));
                const float8 p1 = native_exp2(fma(x1, sm, neg_m));
                ps += p0;
                ps += p1;
                ap[kb2] = sa_pack_u8(p0, p1);
            }
#define RED_FSUM(m) tot.s##m = sub_group_reduce_add(ps.s##m);
            FOR8(RED_FSUM)
#undef RED_FSUM
        }
        dsum = fma(tot, ts, dsum);

#if SA_SHARED_KV
        // V replaces K in the shared tile once every sub-group has its scores.
        barrier(CLK_LOCAL_MEM_FENCE);
        sa_stage_v(vp, vb, padded, kv0, lid);
        barrier(CLK_LOCAL_MEM_FENCE);
#endif
#pragma unroll
        for (int vc = 0; vc < SA_HVC; ++vc) {
            int8 part = (int8)(0);
#pragma unroll
            for (int kb2 = 0; kb2 < SA_NKB; ++kb2) {
                const int8 bv = as_int8(intel_sub_group_block_read8(vp + (kb2 * SA_NVC + vc0 + vc) * 128));
                part = intel_sub_group_u8_i8_matrix_mad_k32(ap[kb2], bv, part);
            }
            acc[vc] = fma(convert_float8(part), ts, acc[vc]);
        }
    }

    if (!active) return;
    const float8 inv = 1.0f / dsum;
    __global ushort* ob = o + bi * o_sb + (long)h * o_sh;
#pragma unroll
    for (int vc = 0; vc < SA_HVC; ++vc) {
        const int ch = (vc0 + vc) * 16 + lane;
        const float8 r = (acc[vc] * inv) * v_scale[bhk * SA_D + ch];
#define STORE_O(m) \
    if (r0 + m < lq) ob[(long)(r0 + m) * o_ss + ch] = bf ? f32_to_bf16(r.s##m) : f32_to_f16(r.s##m);
        FOR8(STORE_O)
#undef STORE_O
    }
}

#define SA_KERNEL(NAME, BF)                                                                               \
    __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(SA_WG, 1, 1)))     \
    __kernel void NAME(const __global char* q, const __global char* k, const __global char* v,            \
                       const __global float* q_scale, const __global float* k_scale,                      \
                       const __global float* v_scale, __global ushort* o, long o_sb, long o_ss, long o_sh, \
                       int lq, int lk, int h_q, int ratio, int padded, float sm_log2) {                    \
        __local uint kp[SA_TILE_U] __attribute__((aligned(64)));                                          \
        __local uint vp[SA_SHARED_KV ? 1 : SA_TILE_U] __attribute__((aligned(64)));                       \
        sage_attn_body(q, k, v, q_scale, k_scale, v_scale, o, o_sb, o_ss, o_sh, lq, lk, h_q, ratio, padded, \
                       sm_log2, kp, SA_SHARED_KV ? kp : vp, BF);                                          \
    }

SA_KERNEL(sage_attn_bf16, 1)
SA_KERNEL(sage_attn_f16, 0)

#endif
#endif
