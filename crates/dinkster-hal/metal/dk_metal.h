// Shared Objective-C contract between the Metal HAL (`metal_hal.m`) and the Metal kernel
// library in `dinkster-kernels`.
//
// Every `void* stream` handed across the `dk_*` C ABI on Metal is a `DkMtlStream` object owned
// by its HAL context. Kernel code talks to it only through this protocol, so the kernels crate
// has no link-time dependency on the HAL: methods resolve through the Objective-C runtime.
//
// Device pointers are the CPU `contents` addresses of `MTLResourceStorageModeShared` buffers
// (unified memory, one physical copy). `dispatch` resolves each pointer to its buffer and
// offset, encodes in stream order, or records the dispatch while a graph is being captured.

#ifndef DK_METAL_H
#define DK_METAL_H

#import <Metal/Metal.h>

// Maximum pointer arguments one dispatch binds (Metal allows 31 buffer slots; the last used
// slot after the pointers carries the parameter block).
#define DK_MTL_MAX_BUFFERS 24

@protocol DkMtlStream <NSObject>

// Returns the compute pipeline for `function` compiled from MSL `source`, caching per device.
// `source` must be a string with static storage duration; its address keys the library cache.
// The library compiles with IEEE math (fast math off).
- (nullable id<MTLComputePipelineState>)pipelineNamed:(nonnull const char*)function
                                              source:(nonnull const char*)source;

// Encodes (or records while capturing) one dispatch of `pso`: `ptrs[i]` binds at buffer slot i
// (NULL binds nothing), `params` (when `length > 0`) binds by value at slot `count`.
// Returns 0 on success, or a negative code when a pointer does not belong to any Metal
// allocation or the stream is in an error state.
- (int)dispatch:(nonnull id<MTLComputePipelineState>)pso
          buffers:(const void* _Nullable const* _Nullable)ptrs
            count:(int)count
           params:(const void* _Nullable)params
           length:(size_t)length
     threadgroups:(MTLSize)groups
  threadsPerGroup:(MTLSize)threads
threadgroupMemory:(NSUInteger)tgmem;

// GPU family probe: YES on Apple9 and newer (M3 / M4), which run native `bfloat` simdgroup MMA.
- (BOOL)supportsNativeBfloatMatrix;

@end

// Class-side contract of the HAL's `DkMtlStream` class, looked up by name at run time: the
// stream a NULL `stream` argument means (the compute stream of the first open context).
@protocol DkMtlStreamClass <NSObject>
+ (nullable id<DkMtlStream>)defaultStream;
@end

#endif
