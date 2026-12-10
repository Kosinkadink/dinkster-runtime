// Metal launchers for the fused INT8 dequant GEMM (`int8_gemm.metal`), under the CUTLASS entry
// points' names and status contract.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>

#include "dk_kernels_launch.h"

typedef struct {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t out_dtype;
    int32_t has_bias;
    int32_t residual;
    int32_t vec16;
} Int8GemmParams;

static bool int8_gemm_dequant(const void* A, const void* B, const void* xs, const void* ws, const void* bias,
                              const void* rscale, const void* resid, void* D, int64_t M, int64_t N, int64_t K,
                              int out_dtype_code, void* stream) {
    if (out_dtype_code < 0 || out_dtype_code > 2 || M < 0 || N < 0 || K < 0 || M > UINT32_MAX - 64 ||
        N > UINT32_MAX - 64 || K > UINT32_MAX - 32) {
        return false;
    }
    // Device pointers are buffer contents addresses, so host alignment is device alignment.
    const int vec16 = K % 16 == 0 && (((uintptr_t)A | (uintptr_t)B) & 15) == 0;
    Int8GemmParams p = {(uint32_t)M,     (uint32_t)N,       (uint32_t)K, (uint32_t)out_dtype_code,
                        bias != NULL,    rscale != NULL,    vec16};
    const void* ptrs[8] = {A, B, xs, ws, bias, rscale, resid, D};
    dk_k_launch("dk_int8_gemm_dequant", stream, ptrs, 8, &p, sizeof(p),
                MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 63) / 64), 1), MTLSizeMake(128, 1, 1), 0);
    return true;
}

bool launch_cutlass_int8_dequant(const void* A, const void* B, const void* xs, const void* ws, const void* bias,
                                 void* D, int64_t M, int64_t N, int64_t K, int out_dtype_code, void* stream) {
    if (M == 0 || N == 0 || K == 0) {
        return true;
    }
    return int8_gemm_dequant(A, B, xs, ws, bias, NULL, NULL, D, M, N, K, out_dtype_code, stream);
}

// Declines K == 0 (so the caller's eager residual and bias path runs) and a missing rscale or
// residual, as the CUDA launcher does.
bool launch_cutlass_int8_dequant_residual(const void* A, const void* B, const void* xs, const void* ws,
                                          const void* bias, const void* rscale, const void* resid, void* D, int64_t M,
                                          int64_t N, int64_t K, int out_dtype_code, void* stream) {
    if (M == 0 || N == 0) {
        return true;
    }
    if (K == 0 || rscale == NULL || resid == NULL) {
        return false;
    }
    return int8_gemm_dequant(A, B, xs, ws, bias, rscale, resid, D, M, N, K, out_dtype_code, stream);
}
