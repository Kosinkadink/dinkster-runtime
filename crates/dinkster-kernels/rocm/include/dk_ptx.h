// HIP implementations of the sm_80 PTX instructions used by the CUDA reference kernels. The build
// replaces each `asm volatile(...)` statement with a call to one of these functions, passing the
// asm output operands (by reference) followed by its input operands, in operand order.
//
// Fragment layouts follow the PTX ISA for `mma.sync.aligned.m16n8k16` / `m16n8k32` and
// `ldmatrix.sync.aligned.m8n8`. A logical warp is 32 lanes (see dk_cuda_compat.h); every lane of
// the logical warp must call the warp-wide functions together, as PTX requires.
#pragma once

typedef __attribute__((address_space(3))) unsigned char dk_lds_u8;

__device__ __forceinline__ size_t __cvta_generic_to_shared(const void* p) {
    return (size_t)(uint32_t)(uintptr_t)(const __attribute__((address_space(3))) void*)p;
}

__device__ __forceinline__ dk_lds_u8* dk_lds_ptr(uint32_t addr) { return (dk_lds_u8*)(uintptr_t)addr; }

__device__ __forceinline__ int dk_logical_lane() { return (int)(__lane_id() & (DK_LOGICAL_WARP - 1)); }

__device__ __forceinline__ uint32_t dk_shfl_u32(uint32_t v, int src) {
    return (uint32_t)__shfl((int)v, src, DK_LOGICAL_WARP);
}

__device__ __forceinline__ float dk_bf16_lo(uint32_t v) { return __uint_as_float(v << 16); }
__device__ __forceinline__ float dk_bf16_hi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }
__device__ __forceinline__ float dk_f16_bits(uint32_t v) {
    _Float16 h;
    const uint16_t b = (uint16_t)v;
    __builtin_memcpy(&h, &b, 2);
    return (float)h;
}
__device__ __forceinline__ float dk_f16_lo(uint32_t v) { return dk_f16_bits(v & 0xffffu); }
__device__ __forceinline__ float dk_f16_hi(uint32_t v) { return dk_f16_bits(v >> 16); }

// D = A * B + C for one m16n8k16 tile with 16-bit inputs packed two per register.
template <bool BF16>
__device__ __forceinline__ void dk_mma_m16n8k16_16bit(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                      uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                      uint32_t b1, float c0, float c1, float c2, float c3) {
    const int lane = dk_logical_lane();
    const int g = lane >> 2;
    const int t = lane & 3;
    // Rows g and g + 8 of A, all 16 columns: lanes 4g..4g+3 hold them.
    float ar0[16], ar1[16];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int src = 4 * g + tt;
        const uint32_t x0 = dk_shfl_u32(a0, src);
        const uint32_t x1 = dk_shfl_u32(a1, src);
        const uint32_t x2 = dk_shfl_u32(a2, src);
        const uint32_t x3 = dk_shfl_u32(a3, src);
        ar0[2 * tt] = BF16 ? dk_bf16_lo(x0) : dk_f16_lo(x0);
        ar0[2 * tt + 1] = BF16 ? dk_bf16_hi(x0) : dk_f16_hi(x0);
        ar1[2 * tt] = BF16 ? dk_bf16_lo(x1) : dk_f16_lo(x1);
        ar1[2 * tt + 1] = BF16 ? dk_bf16_hi(x1) : dk_f16_hi(x1);
        ar0[2 * tt + 8] = BF16 ? dk_bf16_lo(x2) : dk_f16_lo(x2);
        ar0[2 * tt + 9] = BF16 ? dk_bf16_hi(x2) : dk_f16_hi(x2);
        ar1[2 * tt + 8] = BF16 ? dk_bf16_lo(x3) : dk_f16_lo(x3);
        ar1[2 * tt + 9] = BF16 ? dk_bf16_hi(x3) : dk_f16_hi(x3);
    }
    // Columns 2t and 2t + 1 of B, all 16 rows: column n is held by lanes 4n..4n+3.
    float bc0[16], bc1[16];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int s0 = 4 * (2 * t) + tt;
        const int s1 = 4 * (2 * t + 1) + tt;
        const uint32_t y00 = dk_shfl_u32(b0, s0);
        const uint32_t y01 = dk_shfl_u32(b1, s0);
        const uint32_t y10 = dk_shfl_u32(b0, s1);
        const uint32_t y11 = dk_shfl_u32(b1, s1);
        bc0[2 * tt] = BF16 ? dk_bf16_lo(y00) : dk_f16_lo(y00);
        bc0[2 * tt + 1] = BF16 ? dk_bf16_hi(y00) : dk_f16_hi(y00);
        bc0[2 * tt + 8] = BF16 ? dk_bf16_lo(y01) : dk_f16_lo(y01);
        bc0[2 * tt + 9] = BF16 ? dk_bf16_hi(y01) : dk_f16_hi(y01);
        bc1[2 * tt] = BF16 ? dk_bf16_lo(y10) : dk_f16_lo(y10);
        bc1[2 * tt + 1] = BF16 ? dk_bf16_hi(y10) : dk_f16_hi(y10);
        bc1[2 * tt + 8] = BF16 ? dk_bf16_lo(y11) : dk_f16_lo(y11);
        bc1[2 * tt + 9] = BF16 ? dk_bf16_hi(y11) : dk_f16_hi(y11);
    }
    float s00 = c0, s01 = c1, s10 = c2, s11 = c3;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        s00 = fmaf(ar0[k], bc0[k], s00);
        s01 = fmaf(ar0[k], bc1[k], s01);
        s10 = fmaf(ar1[k], bc0[k], s10);
        s11 = fmaf(ar1[k], bc1[k], s11);
    }
    d0 = s00;
    d1 = s01;
    d2 = s10;
    d3 = s11;
}

// D = A * B + C for one m16n8k32 tile with 8-bit inputs packed four per register. `Dec` turns
// one byte into the accumulator type.
template <typename Acc, typename Dec>
__device__ __forceinline__ void dk_mma_m16n8k32_8bit(Acc& d0, Acc& d1, Acc& d2, Acc& d3, uint32_t a0, uint32_t a1,
                                                     uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1, Dec dec) {
    const int lane = dk_logical_lane();
    const int g = lane >> 2;
    const int t = lane & 3;
    Acc ar0[32], ar1[32], bc0[32], bc1[32];
#pragma unroll
    for (int tt = 0; tt < 4; ++tt) {
        const int src = 4 * g + tt;
        const uint32_t x0 = dk_shfl_u32(a0, src);
        const uint32_t x1 = dk_shfl_u32(a1, src);
        const uint32_t x2 = dk_shfl_u32(a2, src);
        const uint32_t x3 = dk_shfl_u32(a3, src);
        const int s0 = 4 * (2 * t) + tt;
        const int s1 = 4 * (2 * t + 1) + tt;
        const uint32_t y00 = dk_shfl_u32(b0, s0);
        const uint32_t y01 = dk_shfl_u32(b1, s0);
        const uint32_t y10 = dk_shfl_u32(b0, s1);
        const uint32_t y11 = dk_shfl_u32(b1, s1);
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            ar0[4 * tt + e] = dec((uint8_t)(x0 >> (8 * e)));
            ar1[4 * tt + e] = dec((uint8_t)(x1 >> (8 * e)));
            ar0[4 * tt + 16 + e] = dec((uint8_t)(x2 >> (8 * e)));
            ar1[4 * tt + 16 + e] = dec((uint8_t)(x3 >> (8 * e)));
            bc0[4 * tt + e] = dec((uint8_t)(y00 >> (8 * e)));
            bc0[4 * tt + 16 + e] = dec((uint8_t)(y01 >> (8 * e)));
            bc1[4 * tt + e] = dec((uint8_t)(y10 >> (8 * e)));
            bc1[4 * tt + 16 + e] = dec((uint8_t)(y11 >> (8 * e)));
        }
    }
    Acc s00 = d0, s01 = d1, s10 = d2, s11 = d3;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        s00 += ar0[k] * bc0[k];
        s01 += ar0[k] * bc1[k];
        s10 += ar1[k] * bc0[k];
        s11 += ar1[k] * bc1[k];
    }
    d0 = s00;
    d1 = s01;
    d2 = s10;
    d3 = s11;
}

// mma.sync.aligned.m16n8k16.row.col.f32.{bf16,f16}.{bf16,f16}.f32 with separate C operands.
__device__ __forceinline__ void dk_ptx_mma_m16n8k16_bf16(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                         uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                         uint32_t b1, float c0, float c1, float c2, float c3) {
    dk_mma_m16n8k16_16bit<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}
__device__ __forceinline__ void dk_ptx_mma_m16n8k16_f16(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                        uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                        uint32_t b1, float c0, float c1, float c2, float c3) {
    dk_mma_m16n8k16_16bit<false>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
}

// The same with D as the accumulator ("+f").
__device__ __forceinline__ void dk_ptx_mma_m16n8k16_bf16_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                             uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                             uint32_t b1) {
    dk_mma_m16n8k16_16bit<true>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
}
__device__ __forceinline__ void dk_ptx_mma_m16n8k16_f16_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                            uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                            uint32_t b1) {
    dk_mma_m16n8k16_16bit<false>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, d0, d1, d2, d3);
}

// mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32, accumulating into D.
__device__ __forceinline__ void dk_ptx_mma_m16n8k32_s8_acc(int& d0, int& d1, int& d2, int& d3, uint32_t a0,
                                                           uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                           uint32_t b1) {
    dk_mma_m16n8k32_8bit<int>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, [](uint8_t v) { return (int)(int8_t)v; });
}

// mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 (OCP E4M3FN), accumulating into D.
__device__ __forceinline__ void dk_ptx_mma_m16n8k32_e4m3_acc(float& d0, float& d1, float& d2, float& d3, uint32_t a0,
                                                             uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                                             uint32_t b1) {
    dk_mma_m16n8k32_8bit<float>(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, [](uint8_t v) { return dk_e4m3_to_f32(v); });
}

// ldmatrix.sync.aligned.m8n8.x2.shared.b16: lanes 0-7 address the rows of matrix 0 and lanes
// 8-15 those of matrix 1; each lane receives elements (lane / 4, 2 * (lane % 4) + {0, 1}).
__device__ __forceinline__ void dk_ptx_ldmatrix_x2(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    const int lane = dk_logical_lane();
    const uint32_t col_bytes = 4u * (uint32_t)(lane & 3);
    const uint32_t row0 = dk_shfl_u32(addr, lane >> 2);
    const uint32_t row1 = dk_shfl_u32(addr, 8 + (lane >> 2));
    r0 = *(const __attribute__((address_space(3))) uint32_t*)(dk_lds_ptr(row0 + col_bytes));
    r1 = *(const __attribute__((address_space(3))) uint32_t*)(dk_lds_ptr(row1 + col_bytes));
}

// ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16: each lane receives elements
// (2 * (lane % 4) + {0, 1}, lane / 4) of each matrix.
__device__ __forceinline__ void dk_ptx_ldmatrix_x2_trans(uint32_t& r0, uint32_t& r1, uint32_t addr) {
    const int lane = dk_logical_lane();
    const uint32_t col_bytes = 2u * (uint32_t)(lane >> 2);
    const int r = 2 * (lane & 3);
    uint32_t out[2];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const uint32_t lo_row = dk_shfl_u32(addr, 8 * m + r);
        const uint32_t hi_row = dk_shfl_u32(addr, 8 * m + r + 1);
        const uint32_t lo = *(const __attribute__((address_space(3))) uint16_t*)(dk_lds_ptr(lo_row + col_bytes));
        const uint32_t hi = *(const __attribute__((address_space(3))) uint16_t*)(dk_lds_ptr(hi_row + col_bytes));
        out[m] = lo | (hi << 16);
    }
    r0 = out[0];
    r1 = out[1];
}

// cp.async copies complete synchronously, so commit / wait are no-ops; the kernels still order
// readers with __syncthreads() as CUDA requires.
__device__ __forceinline__ void dk_ptx_cp_async_commit() {}
__device__ __forceinline__ void dk_ptx_cp_async_wait(int n) { (void)n; }

// 16-byte copy to shared memory, or 16 zero bytes when `valid` is 0.
__device__ __forceinline__ void dk_lds_store16(uint32_t smem, uint4 v) {
    __attribute__((address_space(3))) uint32_t* d = (__attribute__((address_space(3))) uint32_t*)(dk_lds_ptr(smem));
    d[0] = v.x;
    d[1] = v.y;
    d[2] = v.z;
    d[3] = v.w;
}

__device__ __forceinline__ void dk_ptx_cp_async16_zfill(uint32_t smem, const void* gmem, int valid) {
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (valid) v = *(const uint4*)gmem;
    dk_lds_store16(smem, v);
}

// cp.async.cg.shared.global [dst], [src], 16, src_bytes: copies src_bytes and zero-fills the rest.
__device__ __forceinline__ void dk_ptx_cp_async16_src_size(uint32_t smem, const void* gmem, int src_bytes) {
    if (src_bytes >= 16) {
        dk_lds_store16(smem, *(const uint4*)gmem);
        return;
    }
    dk_lds_u8* d = dk_lds_ptr(smem);
    const unsigned char* s = (const unsigned char*)gmem;
    for (int i = 0; i < 16; ++i) d[i] = (i < src_bytes) ? s[i] : (unsigned char)0;
}

// cvt.rni.sat.s8.f32: round to nearest even and saturate to [-128, 127]; NaN gives 0.
__device__ __forceinline__ void dk_ptx_cvt_rni_sat_s8_f32(int& q, float v) {
    if (!(v == v)) {
        q = 0;
        return;
    }
    q = (int)fminf(fmaxf(rintf(v), -128.0f), 127.0f);
}

// ex2.approx.ftz.f32: the hardware base-2 exponential, flushing denormal results to zero.
__device__ __forceinline__ void dk_ptx_ex2_approx_ftz_f32(float& r, float x) {
    r = __builtin_amdgcn_exp2f(x);
    if (fabsf(r) < 1.17549435e-38f) r = 0.0f;
}

// div.rn.f32: IEEE division rounded to nearest even (HIP division is correctly rounded).
__device__ __forceinline__ void dk_ptx_div_rn_f32(float& r, float a, float b) { r = a / b; }
