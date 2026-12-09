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

// XMX (DPAS) path for BF16 / FP16 inputs with K a multiple of 16, through
// cl_intel_subgroup_matrix_multiply_accumulate at sub-group size 16. Each sub-group owns a
// 32 x 32 output tile as 4 x 2 blocks of 8 x 16; per K step of 16, work-item `lane` holds
// A[m][k0 + lane] for 8 rows (short8) and, for output column n0 + lane, B[n][k0 .. k0 + 15]
// packed as 8 pairs (int8), the VNNI layout the instruction expects.
#ifdef cl_intel_subgroup_matrix_multiply_accumulate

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
#endif

#endif
