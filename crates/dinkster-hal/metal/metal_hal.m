// Apple Metal implementation of the `dinkster-hal` C ABI (the same `dk_*` entry points that
// `cuda/hal.cu` exports), so `CudaBackend`, `VmmAllocation`, `PinnedHostBuffer` and every
// caller run unchanged on Apple Silicon unified memory.
//
// Memory model: every device allocation is one `MTLResourceStorageModeShared` buffer. Its CPU
// `contents` address is the device pointer handed to Rust, so weights live in a single physical
// DRAM copy with no host mirror. A global sorted registry maps any pointer inside an allocation
// back to its buffer and offset when a command is encoded.
//
// Streams: each context owns a compute and a DMA `DkMtlStream` (one `MTLCommandQueue` each).
// Work accumulates in one open command buffer per stream and is committed on sync, on event
// record, or every `DK_MTL_COMMIT_EVERY` dispatches. Events are `MTLSharedEvent` counters.
// Graph capture records the operations issued on the compute stream and replays them.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <os/lock.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include "dk_metal.h"
#include "dk_hal_msl.h"

#define DK_MTL_COMMIT_EVERY 32
#define DK_MTL_MAX_GRID_GROUPS 4096u

// ---------------------------------------------------------------------------------------------
// Devices
// ---------------------------------------------------------------------------------------------

static NSArray<id<MTLDevice>>* dk_devices(void) {
    static NSArray<id<MTLDevice>>* devices;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        NSMutableArray<id<MTLDevice>>* list = [NSMutableArray array];
        id<MTLDevice> def = MTLCreateSystemDefaultDevice();
        if (def != nil) {
            [list addObject:def];
        }
        for (id<MTLDevice> d in MTLCopyAllDevices()) {
            if (def == nil || d.registryID != def.registryID) {
                [list addObject:d];
            }
        }
        devices = [list copy];
    });
    return devices;
}

static id<MTLDevice> dk_device_at(int ordinal) {
    NSArray<id<MTLDevice>>* devs = dk_devices();
    if (ordinal < 0 || (NSUInteger)ordinal >= devs.count) {
        return nil;
    }
    return devs[(NSUInteger)ordinal];
}

// Highest `MTLGPUFamilyAppleN` the device supports (7 = M1, 8 = M2, 9 = M3 / M4).
static int dk_apple_family(id<MTLDevice> dev) {
    int best = 0;
    for (int f = 1; f <= 12; ++f) {
        if ([dev supportsFamily:(MTLGPUFamily)(1000 + f)]) {
            best = f;
        }
    }
    return best;
}

// Apple9+ (M3, M4) multiply `bfloat` simdgroup matrices natively; M1/M2 stage BF16 as FP32 or
// FP16 instead. The kernel libraries' DK_NATIVE_BF16, `supportsNativeBfloatMatrix` (which picks
// launch shapes for kernels compiled under it) and the MPS BF16 GEMM all follow this one test.
static BOOL dk_native_bf16(id<MTLDevice> dev) {
    return dk_apple_family(dev) >= 9;
}

// ---------------------------------------------------------------------------------------------
// Allocation registry: sorted by base address, guarded by one lock.
// ---------------------------------------------------------------------------------------------

enum {
    DK_ALLOC_VMM = 0,
    DK_ALLOC_PINNED = 1,
    DK_ALLOC_REGISTERED = 2,
    DK_ALLOC_IPC_EXPORT = 3,
    DK_ALLOC_IPC_IMPORT = 4,
};

typedef struct {
    uintptr_t base;
    size_t len;
    void* buf; // retained id<MTLBuffer>
    int kind;
    int fd;
    char shm_name[32];
} DkMtlAlloc;

static DkMtlAlloc* g_allocs;
static size_t g_nallocs;
static size_t g_cap_allocs;
static size_t g_registry_bytes;
static os_unfair_lock g_alloc_lock = OS_UNFAIR_LOCK_INIT;
static _Atomic size_t g_pinned_host_bytes;

// Index of the first entry whose base is greater than `p`.
static size_t dk_registry_upper(uintptr_t p) {
    size_t lo = 0;
    size_t hi = g_nallocs;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        if (g_allocs[mid].base <= p) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return lo;
}

static BOOL dk_registry_add(id<MTLBuffer> buf, void* base, size_t len, int kind, int fd, const char* name) {
    os_unfair_lock_lock(&g_alloc_lock);
    if (g_nallocs == g_cap_allocs) {
        size_t cap = g_cap_allocs ? g_cap_allocs * 2 : 256;
        DkMtlAlloc* grown = (DkMtlAlloc*)realloc(g_allocs, cap * sizeof(DkMtlAlloc));
        if (grown == NULL) {
            os_unfair_lock_unlock(&g_alloc_lock);
            return NO;
        }
        g_allocs = grown;
        g_cap_allocs = cap;
    }
    size_t at = dk_registry_upper((uintptr_t)base);
    memmove(&g_allocs[at + 1], &g_allocs[at], (g_nallocs - at) * sizeof(DkMtlAlloc));
    DkMtlAlloc* e = &g_allocs[at];
    memset(e, 0, sizeof(*e));
    e->base = (uintptr_t)base;
    e->len = len;
    e->buf = (__bridge_retained void*)buf;
    e->kind = kind;
    e->fd = fd;
    if (name != NULL) {
        strlcpy(e->shm_name, name, sizeof(e->shm_name));
    }
    g_nallocs += 1;
    g_registry_bytes += len;
    os_unfair_lock_unlock(&g_alloc_lock);
    return YES;
}

// Removes the allocation that starts exactly at `base`, copying its entry to `out`.
// The registry's buffer reference is released; in-flight command buffers keep their own.
static BOOL dk_registry_remove(void* base, DkMtlAlloc* out) {
    os_unfair_lock_lock(&g_alloc_lock);
    size_t up = dk_registry_upper((uintptr_t)base);
    if (up == 0 || g_allocs[up - 1].base != (uintptr_t)base) {
        os_unfair_lock_unlock(&g_alloc_lock);
        return NO;
    }
    size_t at = up - 1;
    DkMtlAlloc e = g_allocs[at];
    memmove(&g_allocs[at], &g_allocs[at + 1], (g_nallocs - at - 1) * sizeof(DkMtlAlloc));
    g_nallocs -= 1;
    g_registry_bytes -= e.len;
    os_unfair_lock_unlock(&g_alloc_lock);
    CFRelease(e.buf);
    e.buf = NULL;
    if (out != NULL) {
        *out = e;
    }
    return YES;
}

static BOOL dk_resolve(const void* p, __strong id<MTLBuffer>* out_buf, NSUInteger* out_off) {
    if (p == NULL) {
        return NO;
    }
    BOOL ok = NO;
    os_unfair_lock_lock(&g_alloc_lock);
    size_t up = dk_registry_upper((uintptr_t)p);
    if (up > 0) {
        const DkMtlAlloc* e = &g_allocs[up - 1];
        if ((uintptr_t)p < e->base + e->len || (e->len == 0 && (uintptr_t)p == e->base)) {
            if (out_buf != NULL) {
                *out_buf = (__bridge id<MTLBuffer>)e->buf;
            }
            if (out_off != NULL) {
                *out_off = (NSUInteger)((uintptr_t)p - e->base);
            }
            ok = YES;
        }
    }
    os_unfair_lock_unlock(&g_alloc_lock);
    return ok;
}

static size_t dk_registry_total_bytes(void) {
    os_unfair_lock_lock(&g_alloc_lock);
    size_t v = g_registry_bytes;
    os_unfair_lock_unlock(&g_alloc_lock);
    return v;
}

static void dk_atomic_sub_floor(_Atomic size_t* v, size_t d) {
    size_t prev = atomic_load_explicit(v, memory_order_relaxed);
    while (prev > 0) {
        size_t next = prev > d ? prev - d : 0;
        if (atomic_compare_exchange_weak_explicit(v, &prev, next, memory_order_relaxed, memory_order_relaxed)) {
            break;
        }
    }
}

static size_t dk_page_bytes(void) {
    return (size_t)vm_page_size;
}

static size_t dk_round_up(size_t v, size_t a) {
    return ((v + a - 1) / a) * a;
}

// ---------------------------------------------------------------------------------------------
// Host memory telemetry (unified memory)
// ---------------------------------------------------------------------------------------------

static size_t dk_env_mib(const char* name) {
    const char* v = getenv(name);
    if (v == NULL) {
        return 0;
    }
    long mib = atol(v);
    return mib > 0 ? ((size_t)mib << 20) : 0;
}

// Total physical RAM and the RAM the OS can hand out now (free, inactive, purgeable and
// speculative pages). `DK_INTEGRATED_RAM_CAP_MIB` simulates a smaller unified pool in which
// this process's Metal allocations consume capacity, so pressure can be exercised on any host.
static void dk_query_os_host_ram(size_t* out_total, size_t* out_avail) {
    static mach_port_t host;
    static vm_size_t page;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        host = mach_host_self();
        if (host_page_size(host, &page) != KERN_SUCCESS || page == 0) {
            page = 16384;
        }
    });
    uint64_t memsize = 0;
    size_t len = sizeof(memsize);
    if (sysctlbyname("hw.memsize", &memsize, &len, NULL, 0) != 0) {
        memsize = 0;
    }
    size_t total_b = (size_t)memsize;
    size_t avail_b = 0;
    vm_statistics64_data_t vs;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vs, &count) == KERN_SUCCESS) {
        uint64_t pages = (uint64_t)vs.free_count + vs.inactive_count + vs.purgeable_count + vs.speculative_count;
        avail_b = (size_t)(pages * (uint64_t)page);
    }
    size_t cap_b = dk_env_mib("DK_INTEGRATED_RAM_CAP_MIB");
    if (cap_b > 0) {
        size_t used = dk_registry_total_bytes();
        size_t cap_avail = cap_b > used ? cap_b - used : 0;
        if (avail_b == 0 || cap_avail < avail_b) {
            avail_b = cap_avail;
        }
        if (total_b == 0 || cap_b < total_b) {
            total_b = cap_b;
        }
    }
    if (out_total != NULL) {
        *out_total = total_b;
    }
    if (out_avail != NULL) {
        *out_avail = avail_b;
    }
}

// Available RAM minus clamp(total / 16, 2 GiB, 8 GiB) on machines with at least 16 GiB, or
// minus max(total / 16, 512 MiB) on smaller ones: the unified-memory headroom rule of `hal.cu`.
static size_t dk_ram_safe_avail_bytes(void) {
    size_t total_b = 0;
    size_t avail_b = 0;
    dk_query_os_host_ram(&total_b, &avail_b);
    if (avail_b == 0) {
        return 0;
    }
    size_t sixteenth = total_b / 16;
    size_t headroom;
    if (total_b >= (16ull << 30)) {
        size_t lo = 2ull << 30;
        size_t hi = 8ull << 30;
        headroom = sixteenth < lo ? lo : (sixteenth > hi ? hi : sixteenth);
    } else {
        headroom = sixteenth > (512ull << 20) ? sixteenth : (512ull << 20);
    }
    return avail_b > headroom ? avail_b - headroom : 0;
}

static size_t dk_pinned_quota_bytes(void) {
    size_t env_b = dk_env_mib("DK_MAX_PINNED_HOST_MIB");
    if (env_b > 0) {
        return env_b;
    }
    size_t total_b = 0;
    dk_query_os_host_ram(&total_b, NULL);
    if (total_b == 0) {
        return 16ull << 30;
    }
    size_t quota = (total_b / 4) * 3;
    return quota > (128ull << 20) ? quota : (128ull << 20);
}

// ---------------------------------------------------------------------------------------------
// Pipelines (compiled at run time from embedded MSL and cached per device and function)
// ---------------------------------------------------------------------------------------------

static os_unfair_lock g_pso_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableDictionary<NSString*, id<MTLLibrary>>* g_libraries;
static NSMutableDictionary<NSString*, id<MTLComputePipelineState>>* g_pipelines;

static id<MTLComputePipelineState> dk_pipeline(id<MTLDevice> dev, const char* function, const char* source) {
    NSString* fkey = [NSString stringWithFormat:@"%llu:%p:%s", dev.registryID, (const void*)source, function];
    os_unfair_lock_lock(&g_pso_lock);
    if (g_pipelines == nil) {
        g_pipelines = [NSMutableDictionary dictionary];
        g_libraries = [NSMutableDictionary dictionary];
    }
    id<MTLComputePipelineState> pso = g_pipelines[fkey];
    if (pso != nil) {
        os_unfair_lock_unlock(&g_pso_lock);
        return pso;
    }
    NSString* lkey = [NSString stringWithFormat:@"%llu:%p", dev.registryID, (const void*)source];
    id<MTLLibrary> lib = g_libraries[lkey];
    NSError* err = nil;
    if (lib == nil) {
        // The HAL's own library uses fast math for the hardware FMA/reciprocal paths, with
        // `precise::` transcendentals and bit-pattern NaN/Inf checks where required. Libraries
        // from `pipelineNamed:source:` match the CUDA kernels bit for bit, which needs IEEE
        // division and error-free float transformations that fast math folds away.
        MTLCompileOptions* opts = [MTLCompileOptions new];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
        opts.fastMathEnabled = source == DK_MSL_HAL;
#pragma clang diagnostic pop
        opts.preprocessorMacros = @{@"DK_NATIVE_BF16" : @(dk_native_bf16(dev) ? 1 : 0)};
        lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:source] options:opts error:&err];
        if (lib == nil) {
            fprintf(stderr, "[dinkster-hal] Metal library compile failed: %s\n",
                    err.localizedDescription.UTF8String);
            os_unfair_lock_unlock(&g_pso_lock);
            return nil;
        }
        g_libraries[lkey] = lib;
    }
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:function]];
    if (fn != nil) {
        // The label names the kernel in DK_METAL_PROFILE output.
        MTLComputePipelineDescriptor* desc = [MTLComputePipelineDescriptor new];
        desc.computeFunction = fn;
        desc.label = fn.name;
        pso = [dev newComputePipelineStateWithDescriptor:desc options:MTLPipelineOptionNone reflection:nil
                                                   error:&err];
    }
    if (pso == nil) {
        fprintf(stderr, "[dinkster-hal] Metal pipeline '%s' unavailable: %s\n", function,
                err ? err.localizedDescription.UTF8String : "function not found");
    } else {
        g_pipelines[fkey] = pso;
    }
    os_unfair_lock_unlock(&g_pso_lock);
    return pso;
}

// ---------------------------------------------------------------------------------------------
// Recorded operations, events and graphs
// ---------------------------------------------------------------------------------------------

@interface DkMtlEvent : NSObject {
@public
    id<MTLSharedEvent> _shared;
    _Atomic uint64_t _next;
    _Atomic uint64_t _recorded;
}
@end

@implementation DkMtlEvent
@end

enum { DK_OP_DISPATCH = 0, DK_OP_SIGNAL = 1, DK_OP_WAIT = 2, DK_OP_MPS_GEMM = 3 };

@interface DkMtlOp : NSObject {
@public
    int _kind;
    id<MTLComputePipelineState> _pso;
    id<MTLBuffer> _bufs[DK_MTL_MAX_BUFFERS];
    NSUInteger _offs[DK_MTL_MAX_BUFFERS];
    int _count;
    NSData* _params;
    MTLSize _groups;
    MTLSize _threads;
    NSUInteger _tgmem;
    DkMtlEvent* _event;
    uint64_t _wait_value;
    NSArray<MPSNDArray*>* _mps_src;
    MPSNDArray* _mps_dst;
    double _mps_alpha;
    double _mps_beta;
    NSString* _label;
}
@end

@implementation DkMtlOp
@end

@interface DkMtlGraph : NSObject {
@public
    NSArray<DkMtlOp*>* _ops;
}
@end

@implementation DkMtlGraph
@end

// ---------------------------------------------------------------------------------------------
// Streams
// ---------------------------------------------------------------------------------------------

@interface DkMtlStream : NSObject <DkMtlStream> {
@public
    id<MTLDevice> _device;
    id<MTLCommandQueue> _queue;
    id<MTLCommandBuffer> _cb;
    id<MTLComputeCommandEncoder> _enc;
    id<MTLCommandBuffer> _last;
    NSMutableArray<DkMtlOp*>* _capture;
    MPSNDArrayMatrixMultiplication* _mm[2];
    os_unfair_lock _lock;
    atomic_int _error;
    NSUInteger _pending;
    BOOL _auto_commit;
}
+ (nullable DkMtlStream*)defaultStream;
@end

static os_unfair_lock g_default_lock = OS_UNFAIR_LOCK_INIT;
static __weak DkMtlStream* g_default_stream;
static os_unfair_lock g_streams_lock = OS_UNFAIR_LOCK_INIT;
static NSPointerArray* g_live_streams;

static void dk_register_live_stream(DkMtlStream* s) {
    os_unfair_lock_lock(&g_streams_lock);
    if (g_live_streams == nil) {
        g_live_streams = [NSPointerArray weakObjectsPointerArray];
    } else if (g_live_streams.count >= 32) {
        [g_live_streams compact];
    }
    [g_live_streams addPointer:(__bridge void*)s];
    os_unfair_lock_unlock(&g_streams_lock);
}

static void dk_stream_ensure_cb(DkMtlStream* s) {
    if (s->_cb != nil) {
        return;
    }
    s->_cb = [s->_queue commandBuffer];
    __weak DkMtlStream* weakOwner = s;
    [s->_cb addCompletedHandler:^(id<MTLCommandBuffer> b) {
        if (b.status == MTLCommandBufferStatusError) {
            DkMtlStream* owner = weakOwner;
            if (owner != nil) {
                atomic_store(&owner->_error, 1);
            }
            fprintf(stderr, "[dinkster-hal] Metal command buffer failed: %s\n",
                    b.error.localizedDescription.UTF8String);
        }
    }];
}

static void dk_stream_end_encoder(DkMtlStream* s) {
    if (s->_enc != nil) {
        [s->_enc endEncoding];
        s->_enc = nil;
    }
}

static void dk_stream_commit_locked(DkMtlStream* s) {
    dk_stream_end_encoder(s);
    if (s->_cb != nil) {
        [s->_cb commit];
        s->_last = s->_cb;
        s->_cb = nil;
        s->_pending = 0;
    }
}

// DK_METAL_PROFILE=1: every dispatch runs in its own command buffer and is waited for, and its GPU
// time is added to a per-kernel total printed to stderr at exit. This serializes the stream, so
// use it to find where time goes, not to measure end-to-end speed.
static os_unfair_lock g_prof_lock = OS_UNFAIR_LOCK_INIT;
static NSMutableDictionary<NSString*, NSMutableArray<NSNumber*>*>* g_prof;

static void dk_profile_report(void) {
    os_unfair_lock_lock(&g_prof_lock);
    NSDictionary* prof = [g_prof copy];
    os_unfair_lock_unlock(&g_prof_lock);
    double total = 0.0;
    for (NSString* k in prof) {
        total += [prof[k][1] doubleValue];
    }
    NSArray* keys = [prof keysSortedByValueUsingComparator:^NSComparisonResult(NSArray* a, NSArray* b) {
        return [b[1] compare:a[1]];
    }];
    fprintf(stderr, "[dinkster-hal] DK_METAL_PROFILE: %.1f ms GPU time in %lu kernels\n", total * 1e3,
            (unsigned long)keys.count);
    for (NSString* k in keys) {
        const double t = [prof[k][1] doubleValue];
        fprintf(stderr, "  %10.2f ms %5.1f%% %8ld calls  %s\n", t * 1e3, total > 0 ? 100.0 * t / total : 0.0,
                [prof[k][0] longValue], k.UTF8String);
    }
}

static BOOL dk_profiling(void) {
    static dispatch_once_t once;
    static BOOL on;
    dispatch_once(&once, ^{
        const char* v = getenv("DK_METAL_PROFILE");
        on = v != NULL && v[0] != '\0' && v[0] != '0';
        if (on) {
            g_prof = [NSMutableDictionary dictionary];
            atexit(dk_profile_report);
        }
    });
    return on;
}

static void dk_profile_add(NSString* name, double seconds) {
    os_unfair_lock_lock(&g_prof_lock);
    NSMutableArray<NSNumber*>* e = g_prof[name];
    if (e == nil) {
        e = [NSMutableArray arrayWithObjects:@0L, @0.0, nil];
        g_prof[name] = e;
    }
    e[0] = @([e[0] longValue] + 1);
    e[1] = @([e[1] doubleValue] + seconds);
    os_unfair_lock_unlock(&g_prof_lock);
}

// Counts one encoded GEMM or dispatch, then commits per DK_MTL_COMMIT_EVERY or profiling.
static void dk_stream_note_work_locked(DkMtlStream* s, NSString* label) {
    s->_pending += 1;
    if (dk_profiling()) {
        id<MTLCommandBuffer> cb = s->_cb;
        dk_stream_commit_locked(s);
        [cb waitUntilCompleted];
        dk_profile_add(label, cb.GPUEndTime - cb.GPUStartTime);
    } else if (s->_auto_commit || s->_pending >= DK_MTL_COMMIT_EVERY) {
        dk_stream_commit_locked(s);
    }
}

static void dk_stream_encode_locked(DkMtlStream* s, DkMtlOp* op) {
    if (op->_kind == DK_OP_MPS_GEMM) {
        // MPS encodes its own compute pass, so the open encoder ends first. The kernel object is
        // per stream because MPS kernels must not encode from two threads at once.
        dk_stream_end_encoder(s);
        dk_stream_ensure_cb(s);
        NSUInteger idx = op->_mps_src.count == 3 ? 1 : 0;
        if (s->_mm[idx] == nil) {
            s->_mm[idx] = [[MPSNDArrayMatrixMultiplication alloc] initWithDevice:s->_device
                                                                     sourceCount:op->_mps_src.count];
        }
        s->_mm[idx].alpha = op->_mps_alpha;
        s->_mm[idx].beta = op->_mps_beta;
        [s->_mm[idx] encodeToCommandBuffer:s->_cb sourceArrays:op->_mps_src destinationArray:op->_mps_dst];
        dk_stream_note_work_locked(s, op->_label);
    } else if (op->_kind == DK_OP_DISPATCH) {
        dk_stream_ensure_cb(s);
        if (s->_enc == nil) {
            s->_enc = [s->_cb computeCommandEncoder];
        }
        id<MTLComputeCommandEncoder> enc = s->_enc;
        [enc setComputePipelineState:op->_pso];
        for (int i = 0; i < op->_count; ++i) {
            if (op->_bufs[i] != nil) {
                [enc setBuffer:op->_bufs[i] offset:op->_offs[i] atIndex:(NSUInteger)i];
            }
        }
        if (op->_params.length > 0) {
            [enc setBytes:op->_params.bytes length:op->_params.length atIndex:(NSUInteger)op->_count];
        }
        if (op->_tgmem > 0) {
            [enc setThreadgroupMemoryLength:((op->_tgmem + 15) & ~(NSUInteger)15) atIndex:0];
        }
        [enc dispatchThreadgroups:op->_groups threadsPerThreadgroup:op->_threads];
        dk_stream_note_work_locked(s, op->_pso.label ?: @"(unlabeled)");
    } else if (op->_kind == DK_OP_SIGNAL) {
        dk_stream_end_encoder(s);
        dk_stream_ensure_cb(s);
        DkMtlEvent* ev = op->_event;
        uint64_t v = atomic_fetch_add(&ev->_next, 1) + 1;
        [s->_cb encodeSignalEvent:ev->_shared value:v];
        atomic_store(&ev->_recorded, v);
        dk_stream_commit_locked(s);
    } else {
        DkMtlEvent* ev = op->_event;
        uint64_t v = op->_wait_value > 0 ? op->_wait_value : atomic_load(&ev->_recorded);
        if (v > 0) {
            dk_stream_end_encoder(s);
            dk_stream_ensure_cb(s);
            [s->_cb encodeWaitForEvent:ev->_shared value:v];
        }
    }
}

// Encodes `op` now, or appends it to the graph being captured on this stream.
static void dk_stream_submit(DkMtlStream* s, DkMtlOp* op) {
    os_unfair_lock_lock(&s->_lock);
    if (s->_capture != nil) {
        [s->_capture addObject:op];
    } else {
        dk_stream_encode_locked(s, op);
    }
    os_unfair_lock_unlock(&s->_lock);
}

static BOOL dk_stream_is_capturing(DkMtlStream* s) {
    os_unfair_lock_lock(&s->_lock);
    BOOL cap = s->_capture != nil;
    os_unfair_lock_unlock(&s->_lock);
    return cap;
}

// Commits pending work and waits for everything committed on the stream so far.
static int dk_stream_sync_impl(DkMtlStream* s) {
    os_unfair_lock_lock(&s->_lock);
    dk_stream_commit_locked(s);
    id<MTLCommandBuffer> last = s->_last;
    os_unfair_lock_unlock(&s->_lock);
    int failed = 0;
    if (last != nil) {
        [last waitUntilCompleted];
        if (last.status == MTLCommandBufferStatusError) {
            failed = 1;
        }
    }
    if (atomic_exchange(&s->_error, 0) != 0) {
        failed = 1;
    }
    return failed ? -1 : 0;
}

// Flushes any open command buffer on `s` without blocking if `s` is not capturing.
static void dk_stream_flush_if_open(DkMtlStream* s) {
    if (s == nil) {
        return;
    }
    os_unfair_lock_lock(&s->_lock);
    if (s->_capture == nil && s->_cb != nil) {
        dk_stream_commit_locked(s);
    }
    os_unfair_lock_unlock(&s->_lock);
}

// Commits and waits for every live non-capturing stream before `munmap` tears down external pages.
static void dk_drain_all_streams(void) {
    NSMutableArray<DkMtlStream*>* snap = [NSMutableArray array];
    os_unfair_lock_lock(&g_streams_lock);
    if (g_live_streams != nil) {
        [g_live_streams compact];
        for (NSUInteger i = 0; i < g_live_streams.count; ++i) {
            DkMtlStream* s = (__bridge DkMtlStream*)[g_live_streams pointerAtIndex:i];
            if (s != nil) {
                [snap addObject:s];
            }
        }
    }
    os_unfair_lock_unlock(&g_streams_lock);
    for (DkMtlStream* s in snap) {
        if (!dk_stream_is_capturing(s)) {
            dk_stream_sync_impl(s);
        }
    }
}

@implementation DkMtlStream

- (instancetype)initWithDevice:(id<MTLDevice>)device {
    self = [super init];
    if (self != nil) {
        _device = device;
        _queue = [device newCommandQueue];
        _lock = OS_UNFAIR_LOCK_INIT;
        atomic_init(&_error, 0);
        if (_queue == nil) {
            return nil;
        }
        dk_register_live_stream(self);
    }
    return self;
}

+ (nullable DkMtlStream*)defaultStream {
    os_unfair_lock_lock(&g_default_lock);
    DkMtlStream* s = g_default_stream;
    os_unfair_lock_unlock(&g_default_lock);
    return s;
}

- (nullable id<MTLComputePipelineState>)pipelineNamed:(const char*)function source:(const char*)source {
    return dk_pipeline(_device, function, source);
}

- (BOOL)supportsNativeBfloatMatrix {
    return dk_native_bf16(_device);
}

- (int)dispatch:(id<MTLComputePipelineState>)pso
          buffers:(const void* const*)ptrs
            count:(int)count
           params:(const void*)params
           length:(size_t)length
     threadgroups:(MTLSize)groups
  threadsPerGroup:(MTLSize)threads
threadgroupMemory:(NSUInteger)tgmem {
    if (count < 0 || count > DK_MTL_MAX_BUFFERS || pso == nil) {
        return -3;
    }
    if (groups.width == 0 || groups.height == 0 || groups.depth == 0) {
        return 0;
    }
    DkMtlOp* op = [DkMtlOp new];
    op->_kind = DK_OP_DISPATCH;
    op->_pso = pso;
    op->_count = count;
    for (int i = 0; i < count; ++i) {
        const void* p = ptrs ? ptrs[i] : NULL;
        if (p == NULL) {
            continue;
        }
        if (!dk_resolve(p, &op->_bufs[i], &op->_offs[i])) {
            fprintf(stderr, "[dinkster-hal] Metal dispatch argument %d (%p) is not a Metal allocation\n", i, p);
            return -2;
        }
    }
    if (length > 0 && params != NULL) {
        op->_params = [NSData dataWithBytes:params length:length];
    }
    op->_groups = groups;
    op->_threads = threads;
    op->_tgmem = tgmem;
    dk_stream_submit(self, op);
    return 0;
}

@end

static DkMtlStream* dk_stream_from(void* stream) {
    if (stream != NULL) {
        return (__bridge DkMtlStream*)stream;
    }
    return [DkMtlStream defaultStream];
}

// Grid-stride launch over `n` work items in 256-thread groups.
static int dk_dispatch_linear(DkMtlStream* s, const char* fn, const void* const* ptrs, int count,
                              const void* params, size_t length, uint64_t n) {
    if (n == 0) {
        return 0;
    }
    id<MTLComputePipelineState> pso = dk_pipeline(s->_device, fn, DK_MSL_HAL);
    if (pso == nil) {
        return -4;
    }
    uint64_t groups = (n + 255) / 256;
    if (groups > DK_MTL_MAX_GRID_GROUPS) {
        groups = DK_MTL_MAX_GRID_GROUPS;
    }
    return [s dispatch:pso
                 buffers:ptrs
                   count:count
                  params:params
                  length:length
            threadgroups:MTLSizeMake((NSUInteger)groups, 1, 1)
         threadsPerGroup:MTLSizeMake(256, 1, 1)
       threadgroupMemory:0];
}

// Widest copy unit (16, 4, 2 or 1 bytes) that divides every address, pitch and length in `bits`.
static size_t dk_common_unit(uintptr_t bits) {
    if ((bits & 15u) == 0) {
        return 16;
    }
    if ((bits & 3u) == 0) {
        return 4;
    }
    if ((bits & 1u) == 0) {
        return 2;
    }
    return 1;
}

static const char* dk_unit_kernel(size_t unit, const char* k1, const char* k2, const char* k4, const char* k16) {
    switch (unit) {
        case 16:
            return k16;
        case 4:
            return k4;
        case 2:
            return k2;
        default:
            return k1;
    }
}

static int dk_gpu_copy(DkMtlStream* s, void* dst, const void* src, size_t bytes) {
    if (bytes == 0 || dst == src) {
        return 0;
    }
    size_t unit = dk_common_unit((uintptr_t)dst | (uintptr_t)src | (uintptr_t)bytes);
    struct {
        uint64_t n;
    } p = {bytes / unit};
    const void* ptrs[2] = {src, dst};
    return dk_dispatch_linear(s, dk_unit_kernel(unit, "dk_copy_u1", "dk_copy_u2", "dk_copy_u4", "dk_copy_u16"),
                              ptrs, 2, &p, sizeof(p), p.n);
}

static int dk_gpu_fill(DkMtlStream* s, void* dst, int value, size_t bytes) {
    if (bytes == 0) {
        return 0;
    }
    BOOL wide = (((uintptr_t)dst | (uintptr_t)bytes) & 15u) == 0;
    struct {
        uint64_t n;
        uint32_t value;
        uint32_t pad;
    } p = {wide ? bytes / 16 : bytes, (uint32_t)value & 0xffu, 0};
    const void* ptrs[1] = {dst};
    return dk_dispatch_linear(s, wide ? "dk_fill_u16" : "dk_fill_u1", ptrs, 1, &p, sizeof(p), p.n);
}

// ---------------------------------------------------------------------------------------------
// Context
// ---------------------------------------------------------------------------------------------

@interface DkMtlContext : NSObject {
@public
    id<MTLDevice> _device;
    int _ordinal;
    DkMtlStream* _compute;
    DkMtlStream* _dma;
    os_unfair_lock _mu;
    size_t _budget;
    size_t _allocated;
    size_t _peak;
    void* _ws;
    size_t _ws_bytes;
    size_t _ws_mapped;
    uint64_t _ws_handle;
}
@end

@implementation DkMtlContext
@end

static DkMtlContext* dk_ctx(void* ctx) {
    return (__bridge DkMtlContext*)ctx;
}

// Bytes that can still be allocated without the unified pool dropping below its OS headroom or
// the GPU working set exceeding `recommendedMaxWorkingSetSize`.
static size_t dk_free_hw_impl(DkMtlContext* c) {
    size_t best = dk_ram_safe_avail_bytes();
    uint64_t wset = c->_device.recommendedMaxWorkingSetSize;
    uint64_t cur = (uint64_t)c->_device.currentAllocatedSize;
    size_t wfree = wset > cur ? (size_t)(wset - cur) : 0;
    return wfree < best ? wfree : best;
}

// Charges `bytes` to the context, refusing past the budget (-100) or when the allocation would
// eat into the unified-memory headroom (-105), so macOS never has to compress or swap weights.
static int dk_charge(DkMtlContext* c, size_t bytes) {
    if (bytes > dk_free_hw_impl(c)) {
        return -105;
    }
    os_unfair_lock_lock(&c->_mu);
    if (c->_allocated + bytes > c->_budget) {
        os_unfair_lock_unlock(&c->_mu);
        return -100;
    }
    c->_allocated += bytes;
    if (c->_allocated > c->_peak) {
        c->_peak = c->_allocated;
    }
    os_unfair_lock_unlock(&c->_mu);
    return 0;
}

static void dk_uncharge(DkMtlContext* c, size_t bytes) {
    os_unfair_lock_lock(&c->_mu);
    c->_allocated = c->_allocated >= bytes ? c->_allocated - bytes : 0;
    os_unfair_lock_unlock(&c->_mu);
}

size_t dk_cuda_allocated_bytes(void* ctx);
int dk_vmm_alloc(void* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle);
int dk_vmm_free(void* ctx, void* ptr, size_t mapped_bytes, uint64_t handle);

int dk_cuda_device_count(void) {
    @autoreleasepool {
        return (int)dk_devices().count;
    }
}

void dk_cuda_bind_thread(void* ctx) {
    (void)ctx;
}

int dk_cuda_device_ordinal(void* ctx) {
    return ctx ? dk_ctx(ctx)->_ordinal : 0;
}

int dk_cuda_init_device(int device_ordinal, size_t budget_bytes, void** out_ctx) {
    @autoreleasepool {
        if (out_ctx == NULL || device_ordinal < 0) {
            return -1;
        }
        *out_ctx = NULL;
        id<MTLDevice> dev = dk_device_at(device_ordinal);
        if (dev == nil) {
            return -3;
        }
        DkMtlContext* c = [DkMtlContext new];
        c->_device = dev;
        c->_ordinal = device_ordinal;
        c->_mu = OS_UNFAIR_LOCK_INIT;
        c->_compute = [[DkMtlStream alloc] initWithDevice:dev];
        if (c->_compute == nil) {
            return -6;
        }
        c->_dma = [[DkMtlStream alloc] initWithDevice:dev];
        if (c->_dma == nil) {
            return -7;
        }
        c->_dma->_auto_commit = YES;
        size_t wset = (size_t)dev.recommendedMaxWorkingSetSize;
        if (wset > 0 && wset < budget_bytes) {
            budget_bytes = wset;
        }
        size_t ram_safe = dk_ram_safe_avail_bytes();
        if (ram_safe > 0 && ram_safe < budget_bytes) {
            budget_bytes = ram_safe;
        }
        c->_budget = budget_bytes;
        // Beyond attention scratch, the FP8 dense path dequantizes whole weights into this buffer
        // (up to 132 MiB for Flux's 21504 x 3072 linear) so one GEMM writes the strided output.
        c->_ws_bytes = budget_bytes >= (16ull << 30)  ? (256ull << 20)
                       : budget_bytes >= (4ull << 30) ? (64ull << 20)
                                                      : (32ull << 20);
        if (dk_vmm_alloc((__bridge void*)c, c->_ws_bytes, &c->_ws, &c->_ws_mapped, &c->_ws_handle) != 0) {
            return -9;
        }
        os_unfair_lock_lock(&g_default_lock);
        if (g_default_stream == nil) {
            g_default_stream = c->_compute;
        }
        os_unfair_lock_unlock(&g_default_lock);
        *out_ctx = (__bridge_retained void*)c;
        return 0;
    }
}

void dk_cuda_destroy(void* ctx) {
    if (ctx == NULL) {
        return;
    }
    @autoreleasepool {
        DkMtlContext* c = (__bridge_transfer DkMtlContext*)ctx;
        dk_stream_sync_impl(c->_compute);
        dk_stream_sync_impl(c->_dma);
        if (c->_ws != NULL) {
            dk_vmm_free((__bridge void*)c, c->_ws, c->_ws_mapped, c->_ws_handle);
            c->_ws = NULL;
        }
        os_unfair_lock_lock(&g_default_lock);
        if (g_default_stream == c->_compute) {
            g_default_stream = nil;
        }
        os_unfair_lock_unlock(&g_default_lock);
    }
}

size_t dk_cuda_nvml_delta_bytes(void* ctx) {
    return ctx ? dk_cuda_allocated_bytes(ctx) : 0;
}

size_t dk_cuda_free_hw_bytes(void* ctx) {
    if (ctx == NULL) {
        return 0;
    }
    @autoreleasepool {
        return dk_free_hw_impl(dk_ctx(ctx));
    }
}

void dk_cuda_wddm_pressure(void* ctx, size_t* out_local_budget, size_t* out_local_usage, size_t* out_nonlocal_usage) {
    size_t used = ctx ? dk_cuda_allocated_bytes(ctx) : 0;
    size_t safe = ctx ? dk_ram_safe_avail_bytes() : 0;
    if (out_local_budget != NULL) {
        *out_local_budget = ctx ? used + safe : 0;
    }
    if (out_local_usage != NULL) {
        *out_local_usage = used;
    }
    if (out_nonlocal_usage != NULL) {
        *out_nonlocal_usage = 0;
    }
}

void dk_cuda_memory_telemetry(void* ctx, int* out_wddm_mode, int* out_is_integrated, int* out_is_tcc,
                              size_t* out_local_budget, size_t* out_local_usage, size_t* out_nonlocal_budget,
                              size_t* out_nonlocal_spill, size_t* out_free_hw_bytes, size_t* out_pinned_host_bytes,
                              size_t* out_pinned_quota_bytes) {
    @autoreleasepool {
        if (out_wddm_mode != NULL) {
            *out_wddm_mode = 0;
        }
        if (out_is_integrated != NULL) {
            *out_is_integrated = (ctx && dk_ctx(ctx)->_device.hasUnifiedMemory) ? 1 : 0;
        }
        if (out_is_tcc != NULL) {
            *out_is_tcc = 0;
        }
        if (out_pinned_host_bytes != NULL) {
            *out_pinned_host_bytes = atomic_load_explicit(&g_pinned_host_bytes, memory_order_relaxed);
        }
        if (out_pinned_quota_bytes != NULL) {
            *out_pinned_quota_bytes = dk_pinned_quota_bytes();
        }
        if (out_free_hw_bytes != NULL) {
            *out_free_hw_bytes = ctx ? dk_free_hw_impl(dk_ctx(ctx)) : 0;
        }
        dk_cuda_wddm_pressure(ctx, out_local_budget, out_local_usage, out_nonlocal_spill);
        if (out_nonlocal_budget != NULL) {
            *out_nonlocal_budget = 0;
        }
    }
}

void dk_host_ram_info(size_t* out_total_bytes, size_t* out_avail_bytes, size_t* out_pinned_used_bytes,
                      size_t* out_pinned_quota_bytes) {
    dk_query_os_host_ram(out_total_bytes, out_avail_bytes);
    if (out_pinned_used_bytes != NULL) {
        *out_pinned_used_bytes = atomic_load_explicit(&g_pinned_host_bytes, memory_order_relaxed);
    }
    if (out_pinned_quota_bytes != NULL) {
        *out_pinned_quota_bytes = dk_pinned_quota_bytes();
    }
}

void dk_cuda_set_budget_bytes(void* ctx, size_t new_budget_bytes) {
    if (ctx == NULL || new_budget_bytes == 0) {
        return;
    }
    DkMtlContext* c = dk_ctx(ctx);
    os_unfair_lock_lock(&c->_mu);
    c->_budget = new_budget_bytes;
    os_unfair_lock_unlock(&c->_mu);
}

size_t dk_cuda_allocated_bytes(void* ctx) {
    DkMtlContext* c = dk_ctx(ctx);
    os_unfair_lock_lock(&c->_mu);
    size_t v = c->_allocated;
    os_unfair_lock_unlock(&c->_mu);
    return v;
}

size_t dk_cuda_peak_bytes(void* ctx) {
    DkMtlContext* c = dk_ctx(ctx);
    os_unfair_lock_lock(&c->_mu);
    size_t v = c->_peak;
    os_unfair_lock_unlock(&c->_mu);
    return v;
}

size_t dk_cuda_budget_bytes(void* ctx) {
    DkMtlContext* c = dk_ctx(ctx);
    os_unfair_lock_lock(&c->_mu);
    size_t v = c->_budget;
    os_unfair_lock_unlock(&c->_mu);
    return v;
}

size_t dk_cuda_vmm_granularity(void* ctx) {
    (void)ctx;
    return dk_page_bytes();
}

void dk_cuda_reset_peak(void* ctx) {
    DkMtlContext* c = dk_ctx(ctx);
    os_unfair_lock_lock(&c->_mu);
    c->_peak = c->_allocated;
    os_unfair_lock_unlock(&c->_mu);
}

void* dk_cuda_compute_stream(void* ctx) {
    return (__bridge void*)dk_ctx(ctx)->_compute;
}

void* dk_cuda_dma_stream(void* ctx) {
    return (__bridge void*)dk_ctx(ctx)->_dma;
}

void* dk_cuda_lt_workspace(void* ctx, size_t* out_bytes) {
    if (ctx == NULL) {
        if (out_bytes != NULL) {
            *out_bytes = 0;
        }
        return NULL;
    }
    if (out_bytes != NULL) {
        *out_bytes = dk_ctx(ctx)->_ws_bytes;
    }
    return dk_ctx(ctx)->_ws;
}

// ---------------------------------------------------------------------------------------------
// Device allocations
// ---------------------------------------------------------------------------------------------

int dk_vmm_alloc(void* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle) {
    if (ctx == NULL || out_ptr == NULL || out_mapped == NULL || out_handle == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlContext* c = dk_ctx(ctx);
        size_t aligned = dk_round_up(req_bytes ? req_bytes : 256, dk_page_bytes());
        if (aligned > c->_device.maxBufferLength) {
            return -101;
        }
        int rc = dk_charge(c, aligned);
        if (rc != 0) {
            return rc;
        }
        id<MTLBuffer> buf = [c->_device newBufferWithLength:aligned
                                                    options:MTLResourceStorageModeShared |
                                                            MTLResourceHazardTrackingModeTracked];
        if (buf == nil) {
            dk_uncharge(c, aligned);
            return -102;
        }
        void* p = buf.contents;
        if (!dk_registry_add(buf, p, aligned, DK_ALLOC_VMM, -1, NULL)) {
            dk_uncharge(c, aligned);
            return -103;
        }
        *out_ptr = p;
        *out_mapped = aligned;
        *out_handle = (uint64_t)(uintptr_t)p;
        return 0;
    }
}

int dk_vmm_free(void* ctx, void* ptr, size_t mapped_bytes, uint64_t handle) {
    (void)handle;
    if (ctx == NULL || ptr == NULL || mapped_bytes == 0) {
        return 0;
    }
    @autoreleasepool {
        DkMtlContext* c = dk_ctx(ctx);
        DkMtlAlloc e;
        if (!dk_registry_remove(ptr, &e)) {
            return -1;
        }
        dk_stream_flush_if_open(c->_compute);
        dk_stream_flush_if_open(c->_dma);
        dk_uncharge(c, e.len);
        return 0;
    }
}

int dk_cuda_enable_p2p_clique(void** ctxs, int num_ctxs, int* out_all_p2p) {
    (void)ctxs;
    if (out_all_p2p != NULL) {
        *out_all_p2p = num_ctxs <= 1 ? 1 : 0;
    }
    return 0;
}

int dk_vmm_grant_peers(void* ctx, void* ptr, size_t mapped_bytes) {
    (void)ctx;
    (void)ptr;
    (void)mapped_bytes;
    return 0;
}

// ---------------------------------------------------------------------------------------------
// Cross-process sharing: POSIX shared memory wrapped as no-copy Metal buffers, so both
// processes address the same physical pages. The 64-byte handle carries a magic tag, the
// mapped size and the shared-memory object name.
// ---------------------------------------------------------------------------------------------

#define DK_IPC_MAGIC "DKMTLSHM"

static _Atomic uint64_t g_ipc_counter;

int dk_ipc_alloc_exportable(void* ctx, size_t req_bytes, void** out_ptr, size_t* out_aligned_bytes,
                            uint8_t* out_handle_64) {
    if (ctx == NULL || out_ptr == NULL || out_aligned_bytes == NULL || out_handle_64 == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlContext* c = dk_ctx(ctx);
        size_t aligned = dk_round_up(req_bytes ? req_bytes : 1, dk_page_bytes());
        int rc = dk_charge(c, aligned);
        if (rc != 0) {
            return rc;
        }
        char name[32];
        snprintf(name, sizeof(name), "/dk.%d.%llu", (int)getpid(),
                 (unsigned long long)atomic_fetch_add(&g_ipc_counter, 1));
        int fd = shm_open(name, O_RDWR | O_CREAT | O_EXCL, 0600);
        if (fd < 0) {
            dk_uncharge(c, aligned);
            return -2;
        }
        if (ftruncate(fd, (off_t)aligned) != 0) {
            close(fd);
            shm_unlink(name);
            dk_uncharge(c, aligned);
            return -3;
        }
        void* p = mmap(NULL, aligned, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            close(fd);
            shm_unlink(name);
            dk_uncharge(c, aligned);
            return -4;
        }
        id<MTLBuffer> buf = [c->_device newBufferWithBytesNoCopy:p
                                                          length:aligned
                                                         options:MTLResourceStorageModeShared
                                                     deallocator:nil];
        if (buf == nil || !dk_registry_add(buf, p, aligned, DK_ALLOC_IPC_EXPORT, fd, name)) {
            munmap(p, aligned);
            close(fd);
            shm_unlink(name);
            dk_uncharge(c, aligned);
            return -5;
        }
        memset(out_handle_64, 0, 64);
        memcpy(out_handle_64, DK_IPC_MAGIC, 8);
        uint64_t sz = (uint64_t)aligned;
        memcpy(out_handle_64 + 8, &sz, sizeof(sz));
        strlcpy((char*)out_handle_64 + 16, name, 48);
        *out_ptr = p;
        *out_aligned_bytes = aligned;
        return 0;
    }
}

int dk_ipc_free_exportable(void* ctx, void* ptr, size_t aligned_bytes) {
    (void)aligned_bytes;
    if (ctx == NULL || ptr == NULL) {
        return 0;
    }
    @autoreleasepool {
        dk_drain_all_streams();
        DkMtlAlloc e;
        if (!dk_registry_remove(ptr, &e)) {
            return -1;
        }
        munmap(ptr, e.len);
        if (e.fd >= 0) {
            close(e.fd);
        }
        shm_unlink(e.shm_name);
        dk_uncharge(dk_ctx(ctx), e.len);
        return 0;
    }
}

int dk_ipc_open_handle(void* ctx, const uint8_t* handle_64, void** out_base_ptr) {
    if (ctx == NULL || handle_64 == NULL || out_base_ptr == NULL) {
        return -1;
    }
    @autoreleasepool {
        if (memcmp(handle_64, DK_IPC_MAGIC, 8) != 0) {
            return -2;
        }
        uint64_t sz = 0;
        memcpy(&sz, handle_64 + 8, sizeof(sz));
        char name[48];
        memcpy(name, handle_64 + 16, sizeof(name));
        name[sizeof(name) - 1] = '\0';
        int fd = shm_open(name, O_RDWR, 0600);
        if (fd < 0) {
            return -3;
        }
        void* p = mmap(NULL, (size_t)sz, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        close(fd);
        if (p == MAP_FAILED) {
            return -4;
        }
        id<MTLBuffer> buf = [dk_ctx(ctx)->_device newBufferWithBytesNoCopy:p
                                                                    length:(NSUInteger)sz
                                                                   options:MTLResourceStorageModeShared
                                                               deallocator:nil];
        if (buf == nil || !dk_registry_add(buf, p, (size_t)sz, DK_ALLOC_IPC_IMPORT, -1, NULL)) {
            munmap(p, (size_t)sz);
            return -5;
        }
        *out_base_ptr = p;
        return 0;
    }
}

int dk_ipc_close_handle(void* ctx, void* base_ptr) {
    (void)ctx;
    if (base_ptr == NULL) {
        return 0;
    }
    @autoreleasepool {
        dk_drain_all_streams();
        DkMtlAlloc e;
        if (!dk_registry_remove(base_ptr, &e)) {
            return -1;
        }
        munmap(base_ptr, e.len);
        return 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Host memory. "Pinned" host buffers are shared Metal buffers too, so copies between them and
// device allocations are ordered GPU copies on the stream instead of synchronous CPU copies.
// ---------------------------------------------------------------------------------------------

int dk_host_alloc_pinned(size_t bytes, void** out_ptr) {
    if (out_ptr == NULL) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = dk_device_at(0);
        if (dev == nil) {
            return -1;
        }
        size_t len = dk_round_up(bytes ? bytes : 64, dk_page_bytes());
        id<MTLBuffer> buf = [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (buf == nil || !dk_registry_add(buf, buf.contents, len, DK_ALLOC_PINNED, -1, NULL)) {
            return -1;
        }
        atomic_fetch_add_explicit(&g_pinned_host_bytes, len, memory_order_relaxed);
        *out_ptr = buf.contents;
        return 0;
    }
}

void dk_host_free_pinned(void* ptr) {
    if (ptr == NULL) {
        return;
    }
    @autoreleasepool {
        DkMtlAlloc e;
        if (dk_registry_remove(ptr, &e)) {
            dk_atomic_sub_floor(&g_pinned_host_bytes, e.len);
        }
    }
}

void dk_host_free_pinned_sized(void* ptr, size_t bytes) {
    (void)bytes;
    dk_host_free_pinned(ptr);
}

int dk_host_alloc_mapped_portable(size_t bytes, void** out_host_ptr, void** out_dev_ptr) {
    if (out_host_ptr == NULL || out_dev_ptr == NULL) {
        return -1;
    }
    int rc = dk_host_alloc_pinned(bytes ? bytes : 4096, out_host_ptr);
    if (rc == 0) {
        *out_dev_ptr = *out_host_ptr;
    }
    return rc;
}

int dk_host_alloc_huge_unpinned(size_t bytes, void** out_ptr, size_t* out_mapped) {
    if (out_ptr == NULL || out_mapped == NULL) {
        return -1;
    }
    size_t mapped = dk_round_up(bytes ? bytes : 4096, 2ull << 20);
    void* p = mmap(NULL, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    if (p == MAP_FAILED) {
        return -1;
    }
    *out_ptr = p;
    *out_mapped = mapped;
    return 0;
}

int dk_host_register_pinned(void* ptr, size_t mapped_bytes) {
    if (ptr == NULL || mapped_bytes == 0) {
        return -1;
    }
    @autoreleasepool {
        size_t used = atomic_load_explicit(&g_pinned_host_bytes, memory_order_relaxed);
        if (used + mapped_bytes > dk_pinned_quota_bytes()) {
            return -106;
        }
        id<MTLDevice> dev = dk_device_at(0);
        if (dev == nil || ((uintptr_t)ptr % dk_page_bytes()) != 0 || (mapped_bytes % dk_page_bytes()) != 0) {
            return -1;
        }
        id<MTLBuffer> buf = [dev newBufferWithBytesNoCopy:ptr
                                                   length:mapped_bytes
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
        if (buf == nil || !dk_registry_add(buf, ptr, mapped_bytes, DK_ALLOC_REGISTERED, -1, NULL)) {
            return -1;
        }
        atomic_fetch_add_explicit(&g_pinned_host_bytes, mapped_bytes, memory_order_relaxed);
        return 0;
    }
}

void dk_host_free_huge(void* ptr, size_t mapped_bytes, int is_registered) {
    if (ptr == NULL || mapped_bytes == 0) {
        return;
    }
    @autoreleasepool {
        DkMtlAlloc e;
        if (is_registered) {
            dk_drain_all_streams();
            if (dk_registry_remove(ptr, &e)) {
                dk_atomic_sub_floor(&g_pinned_host_bytes, e.len);
            }
        }
        munmap(ptr, mapped_bytes);
    }
}

// ---------------------------------------------------------------------------------------------
// Copies. Device-side copies are ordered kernels on the stream. A copy that touches ordinary
// pageable host memory drains the stream first and then copies on the CPU, which gives the
// same ordering as a CUDA pageable copy and is the fastest path on unified memory.
// ---------------------------------------------------------------------------------------------

static int dk_host_copy_after_drain(DkMtlStream* s, void* dst, const void* src, size_t bytes) {
    if (dk_stream_is_capturing(s)) {
        fprintf(stderr, "[dinkster-hal] pageable host copy is not allowed during graph capture\n");
        return -1;
    }
    if (dk_stream_sync_impl(s) != 0) {
        return -1;
    }
    memcpy(dst, src, bytes);
    return 0;
}

int dk_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) {
        return 0;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil || !dk_resolve(dst, NULL, NULL)) {
            fprintf(stderr, "[dinkster-hal] dk_memcpy_h2d_async(%zu B): destination %p is not a Metal allocation\n",
                    bytes, dst);
            return -1;
        }
        if (dk_resolve(src, NULL, NULL)) {
            return dk_gpu_copy(s, dst, src, bytes);
        }
        return dk_host_copy_after_drain(s, dst, src, bytes);
    }
}

int dk_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) {
        return 0;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil || !dk_resolve(src, NULL, NULL)) {
            fprintf(stderr, "[dinkster-hal] dk_memcpy_d2h_async(%zu B): source %p is not a Metal allocation\n",
                    bytes, src);
            return -1;
        }
        if (dk_resolve(dst, NULL, NULL)) {
            return dk_gpu_copy(s, dst, src, bytes);
        }
        return dk_host_copy_after_drain(s, dst, src, bytes);
    }
}

int dk_memcpy_h2d_staged(void* ctx, void* dst_dev, const void* src_unpinned, size_t bytes, void* stream) {
    if (bytes == 0) {
        return 0;
    }
    if (ctx == NULL || dst_dev == NULL || src_unpinned == NULL) {
        return -1;
    }
    void* st = stream ? stream : dk_cuda_dma_stream(ctx);
    int rc = dk_memcpy_h2d_async(dst_dev, src_unpinned, bytes, st);
    if (rc != 0) {
        return rc;
    }
    @autoreleasepool {
        return dk_stream_sync_impl(dk_stream_from(st));
    }
}

int dk_memcpy_d2h_staged(void* ctx, void* dst_unpinned, const void* src_dev, size_t bytes, void* stream) {
    if (bytes == 0) {
        return 0;
    }
    if (ctx == NULL || dst_unpinned == NULL || src_dev == NULL) {
        return -1;
    }
    void* st = stream ? stream : dk_cuda_dma_stream(ctx);
    int rc = dk_memcpy_d2h_async(dst_unpinned, src_dev, bytes, st);
    if (rc != 0) {
        return rc;
    }
    @autoreleasepool {
        return dk_stream_sync_impl(dk_stream_from(st));
    }
}

int dk_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0 || dst == src) {
        return 0;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        return dk_gpu_copy(s, dst, src, bytes);
    }
}

int dk_memcpy_peer_async(void* dst, void* dst_ctx, const void* src, void* src_ctx, size_t bytes, void* stream) {
    (void)dst_ctx;
    (void)src_ctx;
    return dk_memcpy_d2d_async(dst, src, bytes, stream);
}

int dk_memcpy_2d_d2d_async(void* dst, size_t dpitch, const void* src, size_t spitch, size_t width_bytes,
                           size_t height_rows, void* stream) {
    if (width_bytes == 0 || height_rows == 0) {
        return 0;
    }
    if (width_bytes > dpitch || width_bytes > spitch) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        size_t unit = dk_common_unit((uintptr_t)dst | (uintptr_t)src | (uintptr_t)dpitch | (uintptr_t)spitch |
                                     (uintptr_t)width_bytes);
        struct {
            uint64_t dpitch;
            uint64_t spitch;
            uint64_t width;
            uint64_t height;
        } p = {dpitch / unit, spitch / unit, width_bytes / unit, height_rows};
        const void* ptrs[2] = {src, dst};
        return dk_dispatch_linear(
            s, dk_unit_kernel(unit, "dk_copy2d_u1", "dk_copy2d_u2", "dk_copy2d_u4", "dk_copy2d_u16"), ptrs, 2,
            &p, sizeof(p), p.width * p.height);
    }
}

int dk_memset_async(void* dst, int val, size_t bytes, void* stream) {
    if (bytes == 0) {
        return 0;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        return dk_gpu_fill(s, dst, val, bytes);
    }
}

int dk_stream_sync(void* stream) {
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        return dk_stream_sync_impl(s);
    }
}

// ---------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------

static int dk_event_new(id<MTLDevice> dev, void** out_ev) {
    if (dev == nil || out_ev == NULL) {
        return -1;
    }
    DkMtlEvent* ev = [DkMtlEvent new];
    ev->_shared = [dev newSharedEvent];
    if (ev->_shared == nil) {
        return -1;
    }
    atomic_init(&ev->_next, 0);
    atomic_init(&ev->_recorded, 0);
    *out_ev = (__bridge_retained void*)ev;
    return 0;
}

int dk_event_create(void** out_ev) {
    @autoreleasepool {
        return dk_event_new(dk_device_at(0), out_ev);
    }
}

int dk_event_create_on_ctx(void* ctx, void** out_ev) {
    @autoreleasepool {
        return dk_event_new(ctx ? dk_ctx(ctx)->_device : dk_device_at(0), out_ev);
    }
}

void dk_event_destroy(void* ev) {
    if (ev != NULL) {
        CFRelease(ev);
    }
}

int dk_event_record(void* ev, void* stream) {
    if (ev == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        DkMtlOp* op = [DkMtlOp new];
        op->_kind = DK_OP_SIGNAL;
        op->_event = (__bridge DkMtlEvent*)ev;
        dk_stream_submit(s, op);
        return 0;
    }
}

int dk_stream_wait_event(void* stream, void* ev) {
    if (ev == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_stream_from(stream);
        if (s == nil) {
            return -1;
        }
        DkMtlOp* op = [DkMtlOp new];
        op->_kind = DK_OP_WAIT;
        op->_event = (__bridge DkMtlEvent*)ev;
        dk_stream_submit(s, op);
        return 0;
    }
}

int dk_event_sync(void* ev) {
    if (ev == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlEvent* e = (__bridge DkMtlEvent*)ev;
        uint64_t v = atomic_load(&e->_recorded);
        if (v == 0 || e->_shared.signaledValue >= v) {
            return 0;
        }
        static MTLSharedEventListener* listener;
        static dispatch_once_t once;
        dispatch_once(&once, ^{
            listener = [[MTLSharedEventListener alloc]
                initWithDispatchQueue:dispatch_queue_create("dinkster.metal.events", DISPATCH_QUEUE_CONCURRENT)];
        });
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [e->_shared notifyListener:listener
                           atValue:v
                             block:^(id<MTLSharedEvent> shared, uint64_t value) {
                               (void)shared;
                               (void)value;
                               dispatch_semaphore_signal(sem);
                             }];
        dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
        return 0;
    }
}

// ---------------------------------------------------------------------------------------------
// Graph capture and replay on the compute stream
// ---------------------------------------------------------------------------------------------

int dk_graph_begin_capture(void* ctx) {
    if (ctx == NULL) {
        return -1;
    }
    DkMtlStream* s = dk_ctx(ctx)->_compute;
    os_unfair_lock_lock(&s->_lock);
    int rc = 0;
    if (s->_capture != nil) {
        rc = -1;
    } else {
        s->_capture = [NSMutableArray array];
    }
    os_unfair_lock_unlock(&s->_lock);
    return rc;
}

int dk_graph_end_capture(void* ctx, void** out_exec) {
    if (ctx == NULL || out_exec == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_ctx(ctx)->_compute;
        os_unfair_lock_lock(&s->_lock);
        NSArray<DkMtlOp*>* ops = [s->_capture copy];
        s->_capture = nil;
        os_unfair_lock_unlock(&s->_lock);
        if (ops == nil) {
            return -1;
        }
        // Pin external event waits to their capture-time signaled counter so later unrelated
        // reuses of that event cannot stall graph replay, while intra-graph signal -> wait pairs
        // keep `_wait_value == 0` so each replay waits on the fresh counter it just signaled.
        NSMutableSet<NSValue*>* intra_signaled = [NSMutableSet set];
        for (DkMtlOp* op in ops) {
            if (op->_kind == DK_OP_SIGNAL && op->_event != nil) {
                [intra_signaled addObject:[NSValue valueWithNonretainedObject:op->_event]];
            } else if (op->_kind == DK_OP_WAIT && op->_event != nil) {
                NSValue* key = [NSValue valueWithNonretainedObject:op->_event];
                if (![intra_signaled containsObject:key]) {
                    op->_wait_value = atomic_load(&op->_event->_recorded);
                }
            }
        }
        DkMtlGraph* g = [DkMtlGraph new];
        g->_ops = ops;
        *out_exec = (__bridge_retained void*)g;
        return 0;
    }
}

int dk_graph_launch(void* ctx, void* exec) {
    if (ctx == NULL || exec == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_ctx(ctx)->_compute;
        DkMtlGraph* g = (__bridge DkMtlGraph*)exec;
        os_unfair_lock_lock(&s->_lock);
        int rc = 0;
        if (s->_capture != nil) {
            rc = -1;
        } else {
            for (DkMtlOp* op in g->_ops) {
                dk_stream_encode_locked(s, op);
            }
            dk_stream_commit_locked(s);
        }
        os_unfair_lock_unlock(&s->_lock);
        return rc;
    }
}

void dk_graph_destroy(void* exec) {
    if (exec != NULL) {
        CFRelease(exec);
    }
}

// ---------------------------------------------------------------------------------------------
// Dense GEMMs: row-major C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C (+ bias[N])
// ---------------------------------------------------------------------------------------------

typedef struct {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    float alpha;
    float beta;
    uint32_t has_bias;
    uint32_t scale_mode;
    uint32_t scale_col_tiles;
} DkGemmParams;

static const char* dk_gemm_kernel(int dtype_code) {
    switch (dtype_code) {
        case 0:
            return "dk_gemm_f32";
        case 1:
            return "dk_gemm_f16";
        case 2:
            return "dk_gemm_bf16";
        case 3:
            return "dk_gemm_s8_s32";
        case 4:
            return "dk_gemm_fp8_bf16";
        case 6:
            return "dk_gemm_mxfp8_bf16";
        case 5:
            return "dk_gemm_bf16_f32";
        default:
            return NULL;
    }
}

// `preferPackedRows` (macOS 15) is checked at run time by `dk_gemm_mps`; `@available` would need a
// compiler-rt symbol the Rust link does not provide.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunguarded-availability-new"
static MPSNDArray* dk_mps_matrix(const void* p, MPSDataType type, NSUInteger rows, NSUInteger cols,
                                 BOOL transpose) {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
    if (!dk_resolve(p, &buf, &off)) {
        return nil;
    }
    MPSNDArrayDescriptor* d = [MPSNDArrayDescriptor descriptorWithDataType:type
                                                                     shape:@[ @(rows), @(cols) ]];
    d.preferPackedRows = YES;
    if (transpose) {
        [d transposeDimension:0 withDimension:1];
    }
    return [[MPSNDArray alloc] initWithBuffer:buf offset:off descriptor:d];
}

// Encodes C = alpha * (A @ B^T) + bias or alpha * (A @ B^T) + beta * C with Apple's
// MPSNDArrayMatrixMultiplication, which runs 5 to 10% faster than the HAL kernels on the same
// shapes; its third source broadcasts a [1, N] bias, and reading C as that source in place is
// exact. Returns 1 when the caller should use the HAL kernel instead: f32 or mixed-precision
// GEMMs, a bias together with beta != 0, bf16 before Apple9 (no native bfloat matrix units), or
// macOS before 15.
static int dk_gemm_mps(DkMtlStream* s, int dtype_code, const void* A, const void* B, const void* bias, void* C,
                       int64_t M, int64_t N, int64_t K, float alpha, float beta) {
    static int has_packed_rows = -1;
    if (has_packed_rows < 0) {
        has_packed_rows = [MPSNDArrayDescriptor instancesRespondToSelector:@selector(setPreferPackedRows:)] &&
                          getenv("DK_METAL_NO_MPS_GEMM") == NULL;
    }
    if ((beta != 0.0f && bias != NULL) || !has_packed_rows) {
        return 1;
    }
    MPSDataType type;
    if (dtype_code == 1) {
        type = MPSDataTypeFloat16;
    } else if (dtype_code == 2 && dk_native_bf16(s->_device)) {
        type = MPSDataTypeBFloat16;
    } else {
        return 1;
    }
    MPSNDArray* a = dk_mps_matrix(A, type, (NSUInteger)M, (NSUInteger)K, NO);
    MPSNDArray* b = dk_mps_matrix(B, type, (NSUInteger)N, (NSUInteger)K, YES);
    MPSNDArray* c = dk_mps_matrix(C, type, (NSUInteger)M, (NSUInteger)N, NO);
    if (a == nil || b == nil || c == nil) {
        return -2;
    }
    DkMtlOp* op = [DkMtlOp new];
    op->_kind = DK_OP_MPS_GEMM;
    if (bias != NULL) {
        MPSNDArray* bi = dk_mps_matrix(bias, type, 1, (NSUInteger)N, NO);
        if (bi == nil) {
            return -2;
        }
        op->_mps_src = @[ a, b, bi ];
        op->_mps_beta = 1.0;
    } else if (beta != 0.0f) {
        op->_mps_src = @[ a, b, c ];
        op->_mps_beta = beta;
    } else {
        op->_mps_src = @[ a, b ];
    }
    op->_mps_dst = c;
    op->_mps_alpha = alpha;
    op->_label = dtype_code == 1 ? @"mps_gemm_f16" : @"mps_gemm_bf16";
    dk_stream_submit(s, op);
    return 0;
}
#pragma clang diagnostic pop

static int dk_gemm_launch(void* ctx, int dtype_code, const void* A, const void* B, const void* bias, void* C,
                          const void* sa, const void* sb, int64_t M, int64_t N, int64_t K, float alpha, float beta,
                          uint32_t scale_mode) {
    if (ctx == NULL || M < 0 || N < 0 || K < 0 || M > UINT32_MAX || N > UINT32_MAX || K > UINT32_MAX) {
        return -1;
    }
    if (M == 0 || N == 0) {
        return 0;
    }
    const char* fn = dk_gemm_kernel(dtype_code);
    if (fn == NULL) {
        return -1;
    }
    @autoreleasepool {
        DkMtlStream* s = dk_ctx(ctx)->_compute;
        if (scale_mode == 0) {
            int rc = dk_gemm_mps(s, dtype_code, A, B, bias, C, M, N, K, alpha, beta);
            if (rc <= 0) {
                return rc;
            }
        }
        id<MTLComputePipelineState> pso = dk_pipeline(s->_device, fn, DK_MSL_HAL);
        if (pso == nil) {
            return -4;
        }
        DkGemmParams p;
        p.M = (uint32_t)M;
        p.N = (uint32_t)N;
        p.K = (uint32_t)K;
        p.alpha = alpha;
        p.beta = beta;
        p.has_bias = bias != NULL ? 1u : 0u;
        p.scale_mode = scale_mode;
        p.scale_col_tiles = (uint32_t)((((uint64_t)K + 31) / 32 + 3) / 4);
        MTLSize groups = MTLSizeMake((NSUInteger)((N + 63) / 64), (NSUInteger)((M + 63) / 64), 1);
        if (dtype_code == 3) {
            const void* ptrs[3] = {A, B, C};
            return [s dispatch:pso
                         buffers:ptrs
                           count:3
                          params:&p
                          length:sizeof(p)
                    threadgroups:groups
                 threadsPerGroup:MTLSizeMake(256, 1, 1)
               threadgroupMemory:0];
        }
        const void* ptrs[6] = {A, B, bias, C, sa, sb};
        return [s dispatch:pso
                     buffers:ptrs
                       count:6
                      params:&p
                      length:sizeof(p)
                threadgroups:groups
             threadsPerGroup:MTLSizeMake(128, 1, 1)
           threadgroupMemory:0];
    }
}

int dk_gemm_prewarm(void* ctx, int64_t M, int64_t N, int64_t K, int dtype_code, int has_bias) {
    (void)M;
    (void)N;
    (void)K;
    (void)has_bias;
    const char* fn = dk_gemm_kernel(dtype_code);
    if (ctx == NULL || fn == NULL) {
        return -1;
    }
    @autoreleasepool {
        return dk_pipeline(dk_ctx(ctx)->_device, fn, DK_MSL_HAL) != nil ? 0 : -1;
    }
}

int dk_gemm_float(void* ctx, const void* A, const void* B, const void* bias, void* C, int64_t M, int64_t N,
                  int64_t K, int dtype_code, float alpha, float beta) {
    if (dtype_code != 0 && dtype_code != 1 && dtype_code != 2 && dtype_code != 5) {
        return -1;
    }
    return dk_gemm_launch(ctx, dtype_code, A, B, bias, C, NULL, NULL, M, N, K, alpha, beta, 0);
}

int dk_gemm_s8_s32(void* ctx, const int8_t* A, const int8_t* B, int32_t* C, int64_t M, int64_t N, int64_t K) {
    return dk_gemm_launch(ctx, 3, A, B, NULL, C, NULL, NULL, M, N, K, 1.0f, 0.0f, 0);
}

int dk_gemm_fp8_bf16(void* ctx, const void* A, const void* B, const float* d_scale_a, const float* d_scale_b,
                     const void* bias, void* C, int64_t M, int64_t N, int64_t K, float alpha, float beta) {
    if (d_scale_a == NULL || d_scale_b == NULL) {
        return -1;
    }
    return dk_gemm_launch(ctx, 4, A, B, bias, C, d_scale_a, d_scale_b, M, N, K, alpha, beta, 1);
}

int dk_gemm_mxfp8_bf16(void* ctx, const void* A, const void* B, const void* d_scale_a_swiz,
                       const void* d_scale_b_swiz, const void* bias, void* C, int64_t M, int64_t N, int64_t K,
                       float alpha, float beta) {
    if (d_scale_a_swiz == NULL || d_scale_b_swiz == NULL || (K % 32) != 0) {
        return -1;
    }
    return dk_gemm_launch(ctx, 6, A, B, bias, C, d_scale_a_swiz, d_scale_b_swiz, M, N, K, alpha, beta, 2);
}

// ---------------------------------------------------------------------------------------------
// Metal-only device query used by `MetalBackend::capabilities`.
// ---------------------------------------------------------------------------------------------

int dk_metal_device_info(void* ctx, int* out_apple_family, int* out_unified_memory) {
    if (ctx == NULL) {
        return -1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = dk_ctx(ctx)->_device;
        if (out_apple_family != NULL) {
            *out_apple_family = dk_apple_family(dev);
        }
        if (out_unified_memory != NULL) {
            *out_unified_memory = dev.hasUnifiedMemory ? 1 : 0;
        }
        return 0;
    }
}

size_t dk_metal_max_buffer_length(void* ctx) {
    if (ctx == NULL) {
        return SIZE_MAX;
    }
    @autoreleasepool {
        id<MTLDevice> dev = dk_ctx(ctx)->_device;
        size_t lim = (size_t)dev.maxBufferLength;
        size_t page = dk_page_bytes();
        if (lim == 0) {
            return SIZE_MAX;
        }
        return lim >= page ? (lim & ~(page - 1)) : lim;
    }
}
