// Apple Metal implementations of the `dinkster-kernels` C ABI (the entry points the CUDA
// sources in `cuda/` export). Each launcher resolves the HAL stream it is given, compiles its
// MSL function once per device, and dispatches through the stream so it is ordered with HAL
// copies and recorded during graph capture. Entry points without a Metal version live in
// `unported.c`.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include "dk_metal.h"
#include "dk_kernels_msl.h"

static id<DkMtlStream> dk_k_stream(void* stream) {
    if (stream != NULL) {
        return (__bridge id<DkMtlStream>)stream;
    }
    Class<DkMtlStreamClass> cls = (Class<DkMtlStreamClass>)NSClassFromString(@"DkMtlStream");
    return cls != Nil ? [cls defaultStream] : nil;
}

// A launch that cannot be encoded (no device, a pointer outside every Metal allocation, a
// pipeline that does not compile) is a programming error with no status to return through the
// C ABI, so it stops the process instead of leaving outputs unwritten.
static void dk_k_fail(const char* fn, int rc) {
    fprintf(stderr, "dinkster-kernels: Metal launch of %s failed (%d)\n", fn, rc);
    abort();
}

static void dk_k_launch(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                        size_t length, MTLSize groups, MTLSize threads, NSUInteger tgmem) {
    @autoreleasepool {
        id<DkMtlStream> s = dk_k_stream(stream);
        if (s == nil) {
            dk_k_fail(fn, -1);
        }
        id<MTLComputePipelineState> pso = [s pipelineNamed:fn source:DK_MSL_KERNELS];
        if (pso == nil) {
            dk_k_fail(fn, -4);
        }
        int rc = [s dispatch:pso
                     buffers:ptrs
                       count:count
                      params:params
                      length:length
                threadgroups:groups
             threadsPerGroup:threads
           threadgroupMemory:tgmem];
        if (rc != 0) {
            dk_k_fail(fn, rc);
        }
    }
}

// Grid-stride launch over `n` items in 256-thread groups (at most 4096 groups).
static void dk_k_linear(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                        size_t length, uint64_t n) {
    if (n == 0) {
        return;
    }
    uint64_t groups = (n + 255) / 256;
    if (groups > 4096) {
        groups = 4096;
    }
    dk_k_launch(fn, stream, ptrs, count, params, length, MTLSizeMake((NSUInteger)groups, 1, 1),
                MTLSizeMake(256, 1, 1), 0);
}

// ---------------------------------------------------------------------------------------------
// Workspaces, plans and capability probes
// ---------------------------------------------------------------------------------------------

static void* g_attn_ws;
static size_t g_attn_ws_cap;

void dk_set_attention_workspace(void* ptr, size_t cap_bytes) {
    g_attn_ws = ptr;
    g_attn_ws_cap = cap_bytes;
}

void dk_get_attention_workspace(void** out_ptr, size_t* out_cap_bytes) {
    if (out_ptr != NULL) {
        *out_ptr = g_attn_ws;
    }
    if (out_cap_bytes != NULL) {
        *out_cap_bytes = g_attn_ws_cap;
    }
}

void dk_set_cutlass_workspace(void* ptr, size_t cap) {
    (void)ptr;
    (void)cap;
}

// No CUTLASS INT8 configuration exists on Metal, so `has_cutlass_int8()` reports false.
int cutlass_int8_selected_config(int64_t m, int64_t n, int64_t k) {
    (void)m;
    (void)n;
    (void)k;
    return -1;
}

// SOL attention needs no planned workspace on Metal: report (stage, total) = (0, 0).
int sol_attn_plan(int batch, int seq_len, int key_len, int num_heads, int n_tok, int64_t* out, int cap) {
    (void)batch;
    (void)seq_len;
    (void)key_len;
    (void)num_heads;
    (void)n_tok;
    if (out == NULL || cap < 2) {
        return -1;
    }
    out[0] = 0;
    out[1] = 0;
    return 2;
}

void dk_prewarm_ck_int8(void) {}
void dk_prewarm_cudnn_sdpa(void) {}
void dk_prewarm_fa_tma_ws(void) {}
void dk_prewarm_sage3_nvfp4(void) {}

// ---------------------------------------------------------------------------------------------
// Elementwise
// ---------------------------------------------------------------------------------------------

static void dk_k_unary(const char* fn, const void* src, void* dst, int64_t n, void* stream) {
    if (n <= 0) {
        return;
    }
    const void* ptrs[2] = {src, dst};
    uint64_t p = (uint64_t)n;
    dk_k_linear(fn, stream, ptrs, 2, &p, sizeof(p), p);
}

void dk_cast_f32_to_bf16(const float* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f32_to_bf16", src, dst, n, stream);
}

void dk_cast_bf16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_bf16_to_f32", src, dst, n, stream);
}

void dk_cast_f32_to_f16(const float* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f32_to_f16", src, dst, n, stream);
}

void dk_cast_f16_to_f32(const void* src, float* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f16_to_f32", src, dst, n, stream);
}

void dk_cast_f16_to_bf16(const void* src, void* dst, int64_t n, void* stream) {
    dk_k_unary("dk_cast_f16_to_bf16", src, dst, n, stream);
}
