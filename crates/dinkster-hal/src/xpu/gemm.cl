// Dense GEMM for the XPU HAL: C[M, N] = alpha * A[M, K] * B[N, K]^T + beta * C + bias[N],
// all row-major, matching dk_gemm_float / dk_gemm_s8_s32 / dk_gemm_fp8_bf16 in cuda/hal.cu.
//
// Element codes: 0 = f32, 1 = f16, 2 = bf16, 3 = i8 (inputs) or i32 (output), 4 = FP8 E4M3FN.
// Products accumulate in f32 (i32 for i8 x i8), so every output keeps full FP32 accuracy.
// A 256-item work-group computes a 64 x 64 tile; each item owns a 4 x 4 block.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define TM 64
#define TN 64
#define TK 16

inline float bf16_to_f32(ushort h) { return as_float(((uint)h) << 16); }

inline ushort f32_to_bf16(float f) {
    uint u = as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (ushort)((u >> 16) | 0x40u);
    }
    return (ushort)((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float fp8e4m3_to_f32(uchar x) {
    uint s = (uint)(x & 0x80) << 24;
    uint e = (x >> 3) & 0xf;
    uint m = x & 0x7;
    if ((x & 0x7f) == 0x7f) {
        return as_float(s | 0x7fc00000u);
    }
    if (e == 0) {
        float v = (float)m * 0.001953125f; // m * 2^-9
        return s ? -v : v;
    }
    return as_float(s | ((e + 120u) << 23) | (m << 20));
}

inline float load_in(const __global void* p, long i, int code) {
    switch (code) {
    case 0: return ((const __global float*)p)[i];
    case 1: return vload_half(i, (const __global half*)p);
    case 2: return bf16_to_f32(((const __global ushort*)p)[i]);
    case 3: return (float)((const __global char*)p)[i];
    default: return fp8e4m3_to_f32(((const __global uchar*)p)[i]);
    }
}

inline float load_out(const __global void* p, long i, int code) {
    switch (code) {
    case 0: return ((const __global float*)p)[i];
    case 1: return vload_half(i, (const __global half*)p);
    default: return bf16_to_f32(((const __global ushort*)p)[i]);
    }
}

inline void store_out(__global void* p, long i, int code, float v) {
    switch (code) {
    case 0: ((__global float*)p)[i] = v; break;
    case 1: vstore_half_rte(v, i, (__global half*)p); break;
    default: ((__global ushort*)p)[i] = f32_to_bf16(v); break;
    }
}

__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void gemm_nt(const __global void* A, const __global void* B, const __global void* bias,
                      __global void* C, long M, long N, long K, int in_code, int out_code,
                      int bias_code, float alpha, float beta, const __global float* scale_a,
                      const __global float* scale_b) {
    __local float As[TK][TM + 1];
    __local float Bs[TK][TN + 1];
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int lid = ty * 16 + tx;
    const long m0 = (long)get_group_id(1) * TM;
    const long n0 = (long)get_group_id(0) * TN;
    float acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (long k0 = 0; k0 < K; k0 += TK) {
        // 1024 elements per tile, 4 per item: row r = idx / TK, column c = idx % TK.
        for (int t = 0; t < 4; ++t) {
            int idx = lid + t * 256;
            int r = idx / TK;
            int c = idx % TK;
            long gm = m0 + r;
            long gn = n0 + r;
            long gk = k0 + c;
            As[c][r] = (gm < M && gk < K) ? load_in(A, gm * K + gk, in_code) : 0.0f;
            Bs[c][r] = (gn < N && gk < K) ? load_in(B, gn * K + gk, in_code) : 0.0f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < TK; ++kk) {
            float a[4];
            float b[4];
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] = fma(a[i], b[j], acc[i][j]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    float s = alpha;
    if (scale_a) s *= scale_a[0];
    if (scale_b) s *= scale_b[0];
    for (int i = 0; i < 4; ++i) {
        long gm = m0 + ty + 16 * i;
        if (gm >= M) continue;
        for (int j = 0; j < 4; ++j) {
            long gn = n0 + tx + 16 * j;
            if (gn >= N) continue;
            long o = gm * N + gn;
            float v = s * acc[i][j];
            if (beta != 0.0f) v = fma(beta, load_out(C, o, out_code), v);
            if (bias) v += load_out(bias, gn, bias_code);
            store_out(C, o, out_code, v);
        }
    }
}

// C_i32[M, N] = A_i8[M, K] * B_i8[N, K]^T with exact 32-bit integer accumulation.
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void gemm_nt_s8_s32(const __global char* A, const __global char* B, __global int* C,
                             long M, long N, long K) {
    __local int As[TK][TM + 1];
    __local int Bs[TK][TN + 1];
    const int tx = get_local_id(0);
    const int ty = get_local_id(1);
    const int lid = ty * 16 + tx;
    const long m0 = (long)get_group_id(1) * TM;
    const long n0 = (long)get_group_id(0) * TN;
    int acc[4][4];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = 0;

    for (long k0 = 0; k0 < K; k0 += TK) {
        for (int t = 0; t < 4; ++t) {
            int idx = lid + t * 256;
            int r = idx / TK;
            int c = idx % TK;
            long gm = m0 + r;
            long gn = n0 + r;
            long gk = k0 + c;
            As[c][r] = (gm < M && gk < K) ? (int)A[gm * K + gk] : 0;
            Bs[c][r] = (gn < N && gk < K) ? (int)B[gn * K + gk] : 0;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int kk = 0; kk < TK; ++kk) {
            int a[4];
            int b[4];
            for (int i = 0; i < 4; ++i) a[i] = As[kk][ty + 16 * i];
            for (int j = 0; j < 4; ++j) b[j] = Bs[kk][tx + 16 * j];
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j) acc[i][j] += a[i] * b[j];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = 0; i < 4; ++i) {
        long gm = m0 + ty + 16 * i;
        if (gm >= M) continue;
        for (int j = 0; j < 4; ++j) {
            long gn = n0 + tx + 16 * j;
            if (gn < N) C[gm * N + gn] = acc[i][j];
        }
    }
}

// 16-wide XMX (DPAS) path for BF16 / FP16 inputs with K a multiple of 16, gated on both
// cl_intel_subgroup_matrix_multiply_accumulate and cl_intel_subgroup_2d_block_io so SIMD8
// Xe-HPG Alchemist GPUs compile the program cleanly and fall back to gemm_nt.
#if defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)

inline short8 xmx_load_a(const __global ushort* A, long M, long K, long m0, long k, int lane) {
    short8 a;
    for (int r = 0; r < 8; ++r) {
        long m = m0 + r;
        ((short*)&a)[r] = (m < M) ? (short)A[m * K + k + lane] : (short)0;
    }
    return a;
}

inline int8 xmx_load_b(const __global ushort* B, long N, long K, long n0, long k, int lane) {
    long n = n0 + lane;
    if (n >= N) return (int8)(0);
    return as_int8(vload8(0, (const __global uint*)(B + n * K + k)));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void gemm_nt_xmx(const __global ushort* A, const __global ushort* B, const __global void* bias,
                          __global void* C, long M, long N, long K, int is_f16, int out_code,
                          int bias_code, float alpha, float beta) {
    const int lane = get_sub_group_local_id();
    const long m0 = ((long)get_group_id(1) * 4 + get_local_id(1)) * 32;
    const long n0 = (long)get_group_id(0) * 32;
    if (m0 >= M) return;
    float8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (float8)(0.0f);

    for (long k = 0; k < K; k += 16) {
        int8 b0 = xmx_load_b(B, N, K, n0, k, lane);
        int8 b1 = xmx_load_b(B, N, K, n0 + 16, k, lane);
        for (int i = 0; i < 4; ++i) {
            short8 a = xmx_load_a(A, M, K, m0 + 8 * i, k, lane);
            if (is_f16) {
                acc[i][0] = intel_sub_group_f16_f16_matrix_mad_k16(a, b0, acc[i][0]);
                acc[i][1] = intel_sub_group_f16_f16_matrix_mad_k16(a, b1, acc[i][1]);
            } else {
                acc[i][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc[i][0]);
                acc[i][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc[i][1]);
            }
        }
    }

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            long n = n0 + 16 * j + lane;
            if (n >= N) continue;
            float bv = bias ? load_out(bias, n, bias_code) : 0.0f;
            for (int r = 0; r < 8; ++r) {
                long m = m0 + 8 * i + r;
                if (m >= M) break;
                long o = m * N + n;
                float v = alpha * ((float*)&acc[i][j])[r];
                if (beta != 0.0f) v = fma(beta, load_out(C, o, out_code), v);
                store_out(C, o, out_code, v + bv);
            }
        }
    }
}

// INT8 XMX path for gemm_nt_s8_s32 with K a multiple of 32: the same 32 x 32 sub-group tile, one
// 8 x 16 x 32 DPAS per block and K step, accumulating exactly in INT32. Work-item `lane` holds
// A[m][k0 + 2 lane .. + 1] for 8 rows (short8) and, for output column n0 + lane,
// B[n][k0 .. k0 + 31] as 8 dwords of 4 consecutive K values (int8), the VNNI layout.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void gemm_nt_s8_s32_xmx(const __global char* A, const __global char* B, __global int* C,
                                 long M, long N, long K) {
    const int lane = get_sub_group_local_id();
    const long m0 = ((long)get_group_id(1) * 4 + get_local_id(1)) * 32;
    const long n0 = (long)get_group_id(0) * 32;
    if (m0 >= M) return;
    int8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (int8)(0);

    for (long k = 0; k < K; k += 32) {
        int8 b[2];
        for (int j = 0; j < 2; ++j) {
            long n = n0 + 16 * j + lane;
            b[j] = (n < N) ? as_int8(vload8(0, (const __global uint*)(B + n * K + k))) : (int8)(0);
        }
        for (int i = 0; i < 4; ++i) {
            short8 a;
            for (int r = 0; r < 8; ++r) {
                long m = m0 + 8 * i + r;
                ((short*)&a)[r] = (m < M) ? *(const __global short*)(A + m * K + k + 2 * lane) : (short)0;
            }
            acc[i][0] = intel_sub_group_i8_i8_matrix_mad_k32(a, b[0], acc[i][0]);
            acc[i][1] = intel_sub_group_i8_i8_matrix_mad_k32(a, b[1], acc[i][1]);
        }
    }

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            long n = n0 + 16 * j + lane;
            if (n >= N) continue;
            for (int r = 0; r < 8; ++r) {
                long m = m0 + 8 * i + r;
                if (m >= M) break;
                C[m * N + n] = ((int*)&acc[i][j])[r];
            }
        }
    }
}

#ifdef cl_intel_subgroup_2d_block_io
// Same tile as gemm_nt_xmx, loaded with 2D block reads: one 32-row x 16-column read of A gives
// the four A operands, and a transposed 32-bit read of 16 weight rows x 8 element pairs gives a
// B operand already in VNNI order. Requires 64-byte aligned A and B and a row pitch (2 * K
// bytes) that is a multiple of 64; reads past the matrix edge return zeros.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void gemm_nt_xmx_2d(const __global ushort* A, const __global ushort* B, const __global void* bias,
                             __global void* C, long M, long N, long K, int is_f16, int out_code,
                             int bias_code, float alpha, float beta) {
    const int lane = get_sub_group_local_id();
    const long m0 = ((long)get_group_id(1) * 4 + get_local_id(1)) * 32;
    const long n0 = (long)get_group_id(0) * 32;
    if (m0 >= M) return;
    const int pitch = (int)(K * 2);
    float8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (float8)(0.0f);

    for (int k = 0; k < (int)K; k += 16) {
        ushort a_raw[32];
        uint b_raw[2][8];
        intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)A, pitch, (int)M, pitch, (int2)(k, (int)m0), a_raw);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitch, (int)N, pitch, (int2)(k / 2, (int)n0), b_raw[0]);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitch, (int)N, pitch, (int2)(k / 2, (int)n0 + 16), b_raw[1]);
        int8 b0 = as_int8(vload8(0, b_raw[0]));
        int8 b1 = as_int8(vload8(0, b_raw[1]));
        for (int i = 0; i < 4; ++i) {
            short8 a = as_short8(vload8(0, a_raw + 8 * i));
            if (is_f16) {
                acc[i][0] = intel_sub_group_f16_f16_matrix_mad_k16(a, b0, acc[i][0]);
                acc[i][1] = intel_sub_group_f16_f16_matrix_mad_k16(a, b1, acc[i][1]);
            } else {
                acc[i][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0, acc[i][0]);
                acc[i][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1, acc[i][1]);
            }
        }
    }

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            long n = n0 + 16 * j + lane;
            if (n >= N) continue;
            float bv = bias ? load_out(bias, n, bias_code) : 0.0f;
            for (int r = 0; r < 8; ++r) {
                long m = m0 + 8 * i + r;
                if (m >= M) break;
                long o = m * N + n;
                float v = alpha * ((float*)&acc[i][j])[r];
                if (beta != 0.0f) v = fma(beta, load_out(C, o, out_code), v);
                store_out(C, o, out_code, v + bv);
            }
        }
    }
}

// gemm_nt_s8_s32_xmx with 2D block reads: one 32-row x 32-byte read of A gives the four A
// operands, and a transposed 32-bit read of 16 weight rows x 8 dwords gives a B operand in VNNI
// order. Requires 64-byte aligned A and B and a row pitch (K bytes) that is a multiple of 64.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16, 4, 1)))
__kernel void gemm_nt_s8_s32_xmx_2d(const __global char* A, const __global char* B, __global int* C,
                                    long M, long N, long K) {
    const int lane = get_sub_group_local_id();
    const long m0 = ((long)get_group_id(1) * 4 + get_local_id(1)) * 32;
    const long n0 = (long)get_group_id(0) * 32;
    if (m0 >= M) return;
    const int pitch = (int)K;
    int8 acc[4][2];
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (int8)(0);

    for (int k = 0; k < (int)K; k += 32) {
        ushort a_raw[32];
        uint b_raw[2][8];
        intel_sub_group_2d_block_read_8b_32r32x1c((__global void*)A, pitch, (int)M, pitch, (int2)(k, (int)m0), a_raw);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitch, (int)N, pitch, (int2)(k / 4, (int)n0), b_raw[0]);
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitch, (int)N, pitch, (int2)(k / 4, (int)n0 + 16), b_raw[1]);
        int8 b0 = as_int8(vload8(0, b_raw[0]));
        int8 b1 = as_int8(vload8(0, b_raw[1]));
        for (int i = 0; i < 4; ++i) {
            short8 a = as_short8(vload8(0, a_raw + 8 * i));
            acc[i][0] = intel_sub_group_i8_i8_matrix_mad_k32(a, b0, acc[i][0]);
            acc[i][1] = intel_sub_group_i8_i8_matrix_mad_k32(a, b1, acc[i][1]);
        }
    }

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 2; ++j) {
            long n = n0 + 16 * j + lane;
            if (n >= N) continue;
            for (int r = 0; r < 8; ++r) {
                long m = m0 + 8 * i + r;
                if (m >= M) break;
                C[m * N + n] = ((int*)&acc[i][j])[r];
            }
        }
    }
}
#endif

#endif

// Large-tile XMX GEMM for BF16 / FP16 inputs, built only into the program compiled with
// -cl-intel-256-GRF-per-thread (DK_GEMM_LARGE). Each sub-group owns a 64 x 32 output tile (8 x 2
// DPAS blocks of 8 x 16, 128 registers of FP32 accumulators) and steps K by 32: four 32-row x
// 16-column 2D block reads give the A operands and four transposed 32-bit reads of 16 weight rows
// x 16 elements give the B operands already in VNNI order. A work-group of WG_M x WG_N
// sub-groups covers (64 WG_M) x (32 WG_N) outputs; its sub-groups prefetch the work-group's A and
// B tiles GL_PREFETCH K steps ahead into the cache, so the block reads hit it. Work-groups are
// ordered in bands of GL_GROUP_M M-tiles so the ones running at the same time share A and B rows
// in the L2 cache. Reads past the matrix edges (M, N and K tails) return zeros, so the tile only
// needs masking at the store. K must be a multiple of 8 (the row pitch a multiple of 16 bytes).
#if defined(DK_GEMM_LARGE) && defined(cl_intel_subgroup_matrix_multiply_accumulate) && defined(cl_intel_subgroup_2d_block_io)

#define GL_PREFETCH 3
#define GL_GROUP_M 4

// Epilogue through 2D block writes (and reads, for beta) of each 8 x 16 accumulator block, which
// match the DPAS result layout; the hardware drops the rows and columns past the matrix edge.
// Needs a 64-byte aligned C whose row pitch is a multiple of 16 and at least 64 bytes.
__attribute__((always_inline))
inline void gl_store_blocks(float8 acc[8][2], __global void* C, const __global void* bias, int M, int N, int m0,
                            int n0, float alpha, float beta, int bias_code, const int out_code) {
    const int lane = get_sub_group_local_id();
    const int pitch = N * (out_code == 0 ? 4 : 2);
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 16 * j + lane;
        const float bv = (bias && n < N) ? load_out(bias, n, bias_code) : 0.0f;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 8; ++i) {
            const int2 coord = (int2)(n0 + 16 * j, m0 + 8 * i);
            float8 v = alpha * acc[i][j];
            if (out_code == 0) {
                if (beta != 0.0f) {
                    uint c[8];
                    intel_sub_group_2d_block_read_32b_8r16x1c(C, pitch, M, pitch, coord, c);
                    v = fma((float8)(beta), as_float8(vload8(0, c)), v);
                }
                uint o[8];
                vstore8(as_uint8(v + bv), 0, o);
                intel_sub_group_2d_block_write_32b_8r16x1c(C, pitch, M, pitch, coord, o);
            } else {
                if (beta != 0.0f) {
                    ushort c[8];
                    intel_sub_group_2d_block_read_16b_8r16x1c(C, pitch, M, pitch, coord, c);
                    const ushort8 cv = vload8(0, c);
                    const float8 cf = out_code == 1 ? vload_half8(0, (const __private half*)c)
                                                    : as_float8(convert_uint8(cv) << 16);
                    v = fma((float8)(beta), cf, v);
                }
                v += bv;
                ushort o[8];
                if (out_code == 1) {
                    vstore_half8_rte(v, 0, (__private half*)o);
                } else {
                    vstore8(intel_convert_bfloat168_as_ushort8(v), 0, o);
                }
                intel_sub_group_2d_block_write_16b_8r16x1c(C, pitch, M, pitch, coord, o);
            }
        }
    }
}

__attribute__((always_inline))
inline void gemm_large_body(const __global ushort* A, const __global ushort* B, const __global void* bias,
                            __global void* C, int M, int N, int K, int out_code, int bias_code, float alpha,
                            float beta, int block_store, const int wg_m, const int wg_n, const int is_f16) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int nsg = wg_m * wg_n;
    const int tile_m = 64 * wg_m;
    const int tile_n = 32 * wg_n;
    const int m_tiles = (M + tile_m - 1) / tile_m;
    const int n_tiles = (N + tile_n - 1) / tile_n;
    const int gid = get_group_id(0);
    const int band = GL_GROUP_M * n_tiles;
    const int first_m = (gid / band) * GL_GROUP_M;
    const int band_m = min(m_tiles - first_m, GL_GROUP_M);
    const int in_band = gid % band;
    const int tm = first_m + in_band % band_m;
    const int tn = in_band / band_m;
    const int mb = tm * tile_m;
    const int nb = tn * tile_n;
    const int m0 = mb + (sg % wg_m) * 64;
    const int n0 = nb + (sg / wg_m) * 32;
    const int pitch = K * 2;

    // Rows of the work-group's A and B tiles this sub-group prefetches, 8 at a time.
    const int pa_rows = tile_m / nsg;
    const int pb_rows = tile_n / nsg;
    const int pa0 = mb + sg * pa_rows;
    const int pb0 = nb + sg * pb_rows;
    for (int s = 0; s < GL_PREFETCH; ++s) {
        for (int r = 0; r < pa_rows; r += 8)
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, pitch, M, pitch, (int2)(32 * s, pa0 + r));
        for (int r = 0; r < pb_rows; r += 8)
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, pitch, N, pitch, (int2)(32 * s, pb0 + r));
    }

    float8 acc[8][2];
    for (int i = 0; i < 8; ++i)
        for (int j = 0; j < 2; ++j) acc[i][j] = (float8)(0.0f);

    for (int k = 0; k < K; k += 32) {
        const int kp = k + 32 * GL_PREFETCH;
        if (kp < K) {
            for (int r = 0; r < pa_rows; r += 8)
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, pitch, M, pitch, (int2)(kp, pa0 + r));
            for (int r = 0; r < pb_rows; r += 8)
                intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, pitch, N, pitch, (int2)(kp, pb0 + r));
        }
        // A rows m0 + 32 g .. + 31 and K step h; single-block reads measured faster than the
        // two-block ones.
        ushort a_raw[2][2][32];
        __attribute__((opencl_unroll_hint))
        for (int g = 0; g < 2; ++g)
            __attribute__((opencl_unroll_hint))
            for (int h = 0; h < 2; ++h)
                intel_sub_group_2d_block_read_16b_32r16x1c((__global void*)A, pitch, M, pitch, (int2)(k + 16 * h, m0 + 32 * g),
                                                           a_raw[g][h]);
        // B rows n0 + 16 j .. + 15 and K step h, transposed into VNNI pairs.
        uint b_raw[2][2][8];
        __attribute__((opencl_unroll_hint))
        for (int h = 0; h < 2; ++h)
            __attribute__((opencl_unroll_hint))
            for (int j = 0; j < 2; ++j)
                intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)B, pitch, N, pitch,
                                                                    (int2)(k / 2 + 8 * h, n0 + 16 * j), b_raw[h][j]);
        __attribute__((opencl_unroll_hint))
        for (int h = 0; h < 2; ++h) {
            const int8 b0 = as_int8(vload8(0, b_raw[h][0]));
            const int8 b1 = as_int8(vload8(0, b_raw[h][1]));
            __attribute__((opencl_unroll_hint))
            for (int i = 0; i < 8; ++i) {
                const short8 av = as_short8(vload8(0, a_raw[i / 4][h] + 8 * (i % 4)));
                if (is_f16) {
                    acc[i][0] = intel_sub_group_f16_f16_matrix_mad_k16(av, b0, acc[i][0]);
                    acc[i][1] = intel_sub_group_f16_f16_matrix_mad_k16(av, b1, acc[i][1]);
                } else {
                    acc[i][0] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, b0, acc[i][0]);
                    acc[i][1] = intel_sub_group_bf16_bf16_matrix_mad_k16(av, b1, acc[i][1]);
                }
            }
        }
    }

    if (block_store) {
        switch (out_code) {
        case 0: gl_store_blocks(acc, C, bias, M, N, m0, n0, alpha, beta, bias_code, 0); break;
        case 1: gl_store_blocks(acc, C, bias, M, N, m0, n0, alpha, beta, bias_code, 1); break;
        default: gl_store_blocks(acc, C, bias, M, N, m0, n0, alpha, beta, bias_code, 2); break;
        }
        return;
    }
    // Fully unrolled, so the accumulators are never indexed dynamically and stay in registers.
    __attribute__((opencl_unroll_hint))
    for (int j = 0; j < 2; ++j) {
        const int n = n0 + 16 * j + lane;
        const bool n_ok = n < N;
        const float bv = (bias && n_ok) ? load_out(bias, n, bias_code) : 0.0f;
        __attribute__((opencl_unroll_hint))
        for (int i = 0; i < 8; ++i) {
            const float8 t = acc[i][j];
            const float vals[8] = {t.s0, t.s1, t.s2, t.s3, t.s4, t.s5, t.s6, t.s7};
            __attribute__((opencl_unroll_hint))
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + 8 * i + r;
                if (n_ok && m < M) {
                    const long o = (long)m * N + n;
                    float v = alpha * vals[r];
                    if (beta != 0.0f) v = fma(beta, load_out(C, o, out_code), v);
                    store_out(C, o, out_code, v + bv);
                }
            }
        }
    }
}

#define GEMM_LARGE_KERNEL(NAME, WG_M, WG_N, IS_F16)                                                                    \
    __attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(16 * WG_M * WG_N, 1, 1)))     \
    __kernel void NAME(const __global ushort* A, const __global ushort* B, const __global void* bias,                 \
                       __global void* C, int M, int N, int K, int out_code, int bias_code, float alpha, float beta,   \
                       int block_store) {                                                                              \
        gemm_large_body(A, B, bias, C, M, N, K, out_code, bias_code, alpha, beta, block_store, WG_M, WG_N, IS_F16);     \
    }

GEMM_LARGE_KERNEL(gemm_nt_xmx_l256x256_bf16, 4, 8, 0)
GEMM_LARGE_KERNEL(gemm_nt_xmx_l256x256_f16, 4, 8, 1)
GEMM_LARGE_KERNEL(gemm_nt_xmx_l128x128_bf16, 2, 4, 0)
GEMM_LARGE_KERNEL(gemm_nt_xmx_l128x128_f16, 2, 4, 1)

#endif

