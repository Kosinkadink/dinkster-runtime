// Launch helpers shared by every Objective-C file of the Metal kernel library (defined in
// `metal_kernels.m`). Each launcher fills a params struct laid out exactly like its MSL
// counterpart and passes buffer pointers in MSL slot order; the params struct binds at the slot
// after the last buffer. NULL pointers bind no buffer, so kernels learn about optional inputs
// from flags in the params struct.

#pragma once

#import <Metal/Metal.h>

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// Stops the process: a launch that cannot be encoded has no status to return through the C ABI.
void dk_k_fail(const char* fn, int rc);

// Encodes MSL function `fn` on `stream` (NULL = the HAL default stream) with the given grid.
void dk_k_launch(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                 size_t length, MTLSize groups, MTLSize threads, NSUInteger tgmem);

// Grid-stride launch over `n` items in 256-thread groups (at most 4096 groups); no-op for n = 0.
// True when the stream's device multiplies `bfloat` simdgroup matrices natively (Apple9+), the
// condition the kernel library compiles `DK_NATIVE_BF16` under.
bool dk_k_native_bf16(void* stream);
void dk_k_linear(const char* fn, void* stream, const void* const* ptrs, int count, const void* params,
                 size_t length, uint64_t n);

// Elementwise `fn(src, dst, n)` whose params struct is one `ulong n`.
void dk_k_unary(const char* fn, const void* src, void* dst, int64_t n, void* stream);
