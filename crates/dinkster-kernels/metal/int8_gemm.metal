// INT8 GEMM with the fused dequant epilogue of `cutlass_gemm_int8.cu`:
//   D[m, n] = (sum_k A[m, k] * B[n, k]) * xs[m] * ws[n] + bias[n]
// and its residual form D = resid + rscale[n] * D, with bias, rscale and resid in the output type.
//
// Apple GPUs have no integer matrix unit, so 64 x 64 output tiles run on half 8 x 8 simdgroup
// matrices with FP32 accumulators (4 simdgroups, 32 x 32 each, the HAL GEMM's layout). INT8 is
// exact in half and every product is at most 2^14, so an FP32 sum of up to 1024 products is
// exact; the accumulators move into INT32 registers every 1024 K, which keeps the whole dot
// product the exact INT32 the CUDA kernel computes, for any K.

constant constexpr uint I8G_BM = 64;
constant constexpr uint I8G_BN = 64;
constant constexpr uint I8G_BK = 32;
constant constexpr uint I8G_LD = I8G_BK + 8;
constant constexpr uint I8G_FLUSH = 1024;

struct Int8GemmParams {
    uint m;
    uint n;
    uint k;
    uint out_dtype;  // 0 FP32, 1 FP16, 2 BF16
    int has_bias;
    int residual;    // 1: D = resid + rscale * D
    int vec16;       // K and both bases are multiples of 16 bytes: rows load as uint4
};

inline float i8g_round(float v, uint dtype) {
    return dtype == 1u ? f16_to_f(f_to_f16(v)) : (dtype == 2u ? bf16_to_f(f_to_bf16(v)) : v);
}

// Rows [r0, r0 + 64) x columns [k0, k0 + 32) of the [rows, K] INT8 matrix X into T as half,
// zero outside the matrix. 128 threads: each copies 16 consecutive K of one row.
inline void i8g_load_tile(threadgroup half* T, device const char* X, uint rows, uint r0, uint k0,
                          constant Int8GemmParams& p, uint tid) {
    const uint r = tid >> 1;
    const uint c0 = (tid & 1u) * 16u;
    const uint gr = r0 + r;
    const uint gk = k0 + c0;
    threadgroup half* dst = T + r * I8G_LD + c0;
    if (p.vec16 != 0 && gr < rows && gk + 16u <= p.k) {
        const char4 v[4] = {
            *(device const char4*)(X + ulong(gr) * p.k + gk),
            *(device const char4*)(X + ulong(gr) * p.k + gk + 4),
            *(device const char4*)(X + ulong(gr) * p.k + gk + 8),
            *(device const char4*)(X + ulong(gr) * p.k + gk + 12),
        };
        for (uint i = 0; i < 4u; ++i) {
            *(threadgroup half4*)(dst + 4u * i) = half4(v[i]);
        }
        return;
    }
    for (uint i = 0; i < 16u; ++i) {
        const bool ok = gr < rows && gk + i < p.k;
        dst[i] = ok ? half(X[ulong(gr) * p.k + gk + i]) : half(0.0h);
    }
}

kernel void dk_int8_gemm_dequant(device const char* A [[buffer(0)]],
                                 device const char* B [[buffer(1)]],
                                 device const float* xs [[buffer(2)]],
                                 device const float* ws [[buffer(3)]],
                                 device const uchar* bias [[buffer(4)]],
                                 device const uchar* rscale [[buffer(5)]],
                                 device const uchar* resid [[buffer(6)]],
                                 device uchar* D [[buffer(7)]],
                                 constant Int8GemmParams& p [[buffer(8)]],
                                 uint2 tgp [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half As[I8G_BM * I8G_LD];
    threadgroup half Bs[I8G_BN * I8G_LD];

    const uint m0 = tgp.y * I8G_BM;
    const uint n0 = tgp.x * I8G_BN;
    const uint sm = (sg >> 1) * 32u;
    const uint sn = (sg & 1u) * 32u;
    // This lane's two elements of every 8 x 8 fragment: row fm, columns fn and fn + 1.
    const uint qid = lane >> 2;
    const uint fm = (qid & 4u) + ((lane >> 1) & 3u);
    const uint fn = (qid & 2u) * 2u + (lane & 1u) * 2u;

    simdgroup_float8x8 acc[4][4];
    int2 iacc[4][4];
    for (uint i = 0; i < 4; ++i) {
        for (uint j = 0; j < 4; ++j) {
            acc[i][j] = simdgroup_float8x8(0.0f);
            iacc[i][j] = int2(0);
        }
    }

    for (uint k0 = 0; k0 < p.k; k0 += I8G_BK) {
        i8g_load_tile(As, A, p.m, m0, k0, p, tid);
        i8g_load_tile(Bs, B, p.n, n0, k0, p, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < I8G_BK; kk += 8) {
            simdgroup_half8x8 a[4];
            simdgroup_half8x8 b[4];
            for (uint i = 0; i < 4; ++i) {
                simdgroup_load(a[i], As + (sm + i * 8u) * I8G_LD + kk, I8G_LD);
            }
            for (uint j = 0; j < 4; ++j) {
                simdgroup_load(b[j], Bs + (sn + j * 8u) * I8G_LD + kk, I8G_LD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint done = k0 + I8G_BK;
        if (done % I8G_FLUSH == 0 || done >= p.k) {
            for (uint i = 0; i < 4; ++i) {
                for (uint j = 0; j < 4; ++j) {
                    const thread float2& e = reinterpret_cast<thread float2&>(acc[i][j].thread_elements());
                    iacc[i][j] += int2(e);
                    acc[i][j] = simdgroup_float8x8(0.0f);
                }
            }
        }
    }

    for (uint i = 0; i < 4; ++i) {
        const uint gm = m0 + sm + i * 8u + fm;
        if (gm >= p.m) {
            continue;
        }
        const float x_scale = xs[gm];
        for (uint j = 0; j < 4; ++j) {
            for (uint e = 0; e < 2; ++e) {
                const uint gn = n0 + sn + j * 8u + fn + e;
                if (gn >= p.n) {
                    continue;
                }
                const ulong o = ulong(gm) * p.n + gn;
                float v = float(iacc[i][j][e]) * x_scale * ws[gn];
                if (p.has_bias != 0) {
                    v += load_any(bias, ulong(gn), p.out_dtype);
                }
                if (p.residual != 0) {
                    const float linear = load_any(rscale, ulong(gn), p.out_dtype) * i8g_round(v, p.out_dtype);
                    v = load_any(resid, o, p.out_dtype) + linear;
                }
                store_any(D, o, p.out_dtype, v);
            }
        }
    }
}
