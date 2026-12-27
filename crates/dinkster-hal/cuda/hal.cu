#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cublasLt.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3dkmthk.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <limits.h>
#include <memory>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string>
#include <string.h>
#include <thread>
#include <unordered_map>
#include <vector>
#include <mutex>

namespace {

struct PlanKey {
    int64_t m;
    int64_t n;
    int64_t k;
    int dtype_code; // 0=f32, 1=f16, 2=bf16, 3=int8_s32, 4=fp8_bf16, 5=bf16_f32, 6=mxfp8_bf16, 8=f16_f32, 9=bf16_unsplit
    int has_bias;
    int64_t plan_m = 0; // nonzero: `m` rows of the product of `plan_m` rows, run with its algorithm
    bool operator==(const PlanKey& o) const {
        return m == o.m && n == o.n && k == o.k && dtype_code == o.dtype_code && has_bias == o.has_bias &&
            plan_m == o.plan_m;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = (size_t)k.m * 1315423911ULL;
        h ^= (size_t)k.n * 2654435761ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 2246822519ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)(k.dtype_code * 31 + k.has_bias);
        h ^= (size_t)k.plan_m * 0x9e3779b97f4a7c15ULL;
        return h;
    }
};

struct CachedGemmPlan {
    PlanKey key{};
    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    cublasLtMatmulAlgo_t candidates[16]{};
    size_t candidate_ws[16]{};
    int num_candidates = 0;
    bool autotuned = false;
    bool valid = false;
};

struct GlobalTuneKey {
    int sm_arch;
    PlanKey plan;
    bool operator==(const GlobalTuneKey& o) const {
        return sm_arch == o.sm_arch && plan == o.plan;
    }
};

struct GlobalTuneKeyHash {
    size_t operator()(const GlobalTuneKey& k) const {
        return PlanKeyHash{}(k.plan) ^ ((size_t)k.sm_arch * 2654435761ULL);
    }
};

static std::mutex g_autotune_mu;
static std::unordered_map<GlobalTuneKey, int, GlobalTuneKeyHash> g_autotune_winners;

struct NvmlMemInfo {
    unsigned long long total;
    unsigned long long free;
    unsigned long long used;
};

using NvmlInitFn = int (*)();
using NvmlGetByUuidFn = int (*)(const char*, void**);
using NvmlGetByPciFn = int (*)(const char*, void**);
using NvmlGetMemFn = int (*)(void*, NvmlMemInfo*);

// nvmlDeviceGetComputeRunningProcesses_v3 uses nvmlProcessInfo_v2_t.
struct NvmlProcessInfo {
    unsigned int pid;
    unsigned long long usedGpuMemory;
    unsigned int gpuInstanceId;
    unsigned int computeInstanceId;
};
using NvmlProcessesFn = int (*)(void*, unsigned int*, NvmlProcessInfo*);

static size_t process_gpu_bytes(void* dev, NvmlProcessesFn processes, bool allow_absent) {
    if (!dev || !processes) return SIZE_MAX;
#ifdef _WIN32
    const unsigned int pid = GetCurrentProcessId();
#else
    const unsigned int pid = (unsigned int)getpid();
#endif
    NvmlProcessInfo local[16];
    unsigned int count = 16;
    NvmlProcessInfo* entries = local;
    std::vector<NvmlProcessInfo> extra;
    int rc = processes(dev, &count, entries);
    if (rc == 7) { // NVML_ERROR_INSUFFICIENT_SIZE
        extra.resize(count + 8);
        count = (unsigned int)extra.size();
        entries = extra.data();
        rc = processes(dev, &count, entries);
    }
    if (rc != 0) return SIZE_MAX;
    for (unsigned int i = 0; i < count; ++i) {
        if (entries[i].pid == pid) return (size_t)entries[i].usedGpuMemory;
    }
    // NVML may omit this PID before context creation or after final release.
    // During execution an absent row cannot prove that the charge disappeared.
    return allow_absent ? 0 : SIZE_MAX;
}

static void* load_dyn_symbol(void* lib, const char* sym) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), sym));
#else
    return dlsym(lib, sym);
#endif
}

#ifdef _WIN32
// Dynamic nvcuda.dll Driver API binding on Windows so dinkster-cli.exe, dinkster_ffi.dll,
// and headless CI test binaries carry zero hard PE import entries for nvcuda.dll.
struct WinCuDriverApi {
    using FnInit = CUresult (CUDAAPI *)(unsigned int);
    using FnDeviceGetCount = CUresult (CUDAAPI *)(int*);
    using FnDeviceGet = CUresult (CUDAAPI *)(CUdevice*, int);
    using FnDeviceGetAttribute = CUresult (CUDAAPI *)(int*, CUdevice_attribute, CUdevice);
    using FnDeviceGetUuid = CUresult (CUDAAPI *)(CUuuid*, CUdevice);
    using FnDeviceGetLuid = CUresult (CUDAAPI *)(char*, unsigned int*, CUdevice);
    using FnDeviceGetPCIBusId = CUresult (CUDAAPI *)(char*, int, CUdevice);
    using FnDeviceCanAccessPeer = CUresult (CUDAAPI *)(int*, CUdevice, CUdevice);
    using FnDevicePrimaryCtxRetain = CUresult (CUDAAPI *)(CUcontext*, CUdevice);
    using FnDevicePrimaryCtxRelease = CUresult (CUDAAPI *)(CUdevice);
    using FnCtxGetCurrent = CUresult (CUDAAPI *)(CUcontext*);
    using FnCtxSetCurrent = CUresult (CUDAAPI *)(CUcontext);
    using FnCtxEnablePeerAccess = CUresult (CUDAAPI *)(CUcontext, unsigned int);
    using FnMemcpyPeerAsync = CUresult (CUDAAPI *)(CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, size_t, CUstream);
    using FnMemGetAllocationGranularity = CUresult (CUDAAPI *)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnMemAddressReserve = CUresult (CUDAAPI *)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnMemAddressFree = CUresult (CUDAAPI *)(CUdeviceptr, size_t);
    using FnMemCreate = CUresult (CUDAAPI *)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnMemRelease = CUresult (CUDAAPI *)(CUmemGenericAllocationHandle);
    using FnMemMap = CUresult (CUDAAPI *)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnMemUnmap = CUresult (CUDAAPI *)(CUdeviceptr, size_t);
    using FnMemSetAccess = CUresult (CUDAAPI *)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);
    using FnModuleGetLoadingMode = CUresult (CUDAAPI *)(CUmoduleLoadingMode*);

    FnInit init = nullptr;
    FnDeviceGetCount device_get_count = nullptr;
    FnDeviceGet device_get = nullptr;
    FnDeviceGetAttribute device_get_attr = nullptr;
    FnDeviceGetUuid device_get_uuid = nullptr;
    FnDeviceGetLuid device_get_luid = nullptr;
    FnDeviceGetPCIBusId device_get_pci_bus_id = nullptr;
    FnDeviceCanAccessPeer device_can_access_peer = nullptr;
    FnDevicePrimaryCtxRetain primary_ctx_retain = nullptr;
    FnDevicePrimaryCtxRelease primary_ctx_release = nullptr;
    FnCtxGetCurrent ctx_get_current = nullptr;
    FnCtxSetCurrent ctx_set_current = nullptr;
    FnCtxEnablePeerAccess ctx_enable_peer_access = nullptr;
    FnMemcpyPeerAsync memcpy_peer_async = nullptr;
    FnMemGetAllocationGranularity vmm_granularity = nullptr;
    FnMemAddressReserve vmm_reserve = nullptr;
    FnMemAddressFree vmm_free = nullptr;
    FnMemCreate vmm_create = nullptr;
    FnMemRelease vmm_release = nullptr;
    FnMemMap vmm_map = nullptr;
    FnMemUnmap vmm_unmap = nullptr;
    FnMemSetAccess vmm_set_access = nullptr;
    FnModuleGetLoadingMode module_get_loading_mode = nullptr;
};

static const WinCuDriverApi& get_win_cu_driver() {
    static WinCuDriverApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        HMODULE h = GetModuleHandleA("nvcuda.dll");
        if (!h) {
            h = LoadLibraryA("nvcuda.dll");
        }
        if (!h) return;
        void* lib = reinterpret_cast<void*>(h);
        api.init = reinterpret_cast<WinCuDriverApi::FnInit>(load_dyn_symbol(lib, "cuInit"));
        api.device_get_count = reinterpret_cast<WinCuDriverApi::FnDeviceGetCount>(load_dyn_symbol(lib, "cuDeviceGetCount"));
        api.device_get = reinterpret_cast<WinCuDriverApi::FnDeviceGet>(load_dyn_symbol(lib, "cuDeviceGet"));
        api.device_get_attr = reinterpret_cast<WinCuDriverApi::FnDeviceGetAttribute>(load_dyn_symbol(lib, "cuDeviceGetAttribute"));
        api.device_get_uuid = reinterpret_cast<WinCuDriverApi::FnDeviceGetUuid>(load_dyn_symbol(lib, "cuDeviceGetUuid_v2"));
        api.device_get_luid = reinterpret_cast<WinCuDriverApi::FnDeviceGetLuid>(load_dyn_symbol(lib, "cuDeviceGetLuid"));
        api.device_get_pci_bus_id = reinterpret_cast<WinCuDriverApi::FnDeviceGetPCIBusId>(load_dyn_symbol(lib, "cuDeviceGetPCIBusId"));
        api.device_can_access_peer = reinterpret_cast<WinCuDriverApi::FnDeviceCanAccessPeer>(load_dyn_symbol(lib, "cuDeviceCanAccessPeer"));
        api.primary_ctx_retain = reinterpret_cast<WinCuDriverApi::FnDevicePrimaryCtxRetain>(load_dyn_symbol(lib, "cuDevicePrimaryCtxRetain"));
        api.primary_ctx_release = reinterpret_cast<WinCuDriverApi::FnDevicePrimaryCtxRelease>(load_dyn_symbol(lib, "cuDevicePrimaryCtxRelease_v2"));
        if (!api.primary_ctx_release) {
            api.primary_ctx_release = reinterpret_cast<WinCuDriverApi::FnDevicePrimaryCtxRelease>(load_dyn_symbol(lib, "cuDevicePrimaryCtxRelease"));
        }
        api.ctx_get_current = reinterpret_cast<WinCuDriverApi::FnCtxGetCurrent>(load_dyn_symbol(lib, "cuCtxGetCurrent"));
        api.ctx_set_current = reinterpret_cast<WinCuDriverApi::FnCtxSetCurrent>(load_dyn_symbol(lib, "cuCtxSetCurrent"));
        api.ctx_enable_peer_access = reinterpret_cast<WinCuDriverApi::FnCtxEnablePeerAccess>(load_dyn_symbol(lib, "cuCtxEnablePeerAccess"));
        api.memcpy_peer_async = reinterpret_cast<WinCuDriverApi::FnMemcpyPeerAsync>(load_dyn_symbol(lib, "cuMemcpyPeerAsync"));
        api.vmm_granularity = reinterpret_cast<WinCuDriverApi::FnMemGetAllocationGranularity>(load_dyn_symbol(lib, "cuMemGetAllocationGranularity"));
        api.vmm_reserve = reinterpret_cast<WinCuDriverApi::FnMemAddressReserve>(load_dyn_symbol(lib, "cuMemAddressReserve"));
        api.vmm_free = reinterpret_cast<WinCuDriverApi::FnMemAddressFree>(load_dyn_symbol(lib, "cuMemAddressFree"));
        api.vmm_create = reinterpret_cast<WinCuDriverApi::FnMemCreate>(load_dyn_symbol(lib, "cuMemCreate"));
        api.vmm_release = reinterpret_cast<WinCuDriverApi::FnMemRelease>(load_dyn_symbol(lib, "cuMemRelease"));
        api.vmm_map = reinterpret_cast<WinCuDriverApi::FnMemMap>(load_dyn_symbol(lib, "cuMemMap"));
        api.vmm_unmap = reinterpret_cast<WinCuDriverApi::FnMemUnmap>(load_dyn_symbol(lib, "cuMemUnmap"));
        api.vmm_set_access = reinterpret_cast<WinCuDriverApi::FnMemSetAccess>(load_dyn_symbol(lib, "cuMemSetAccess"));
        api.module_get_loading_mode = reinterpret_cast<WinCuDriverApi::FnModuleGetLoadingMode>(load_dyn_symbol(lib, "cuModuleGetLoadingMode"));
    });
    return api;
}

#ifdef cuDevicePrimaryCtxRelease
#undef cuDevicePrimaryCtxRelease
#endif
#ifdef cuDeviceGetUuid
#undef cuDeviceGetUuid
#endif
#ifdef cuMemcpyPeerAsync
#undef cuMemcpyPeerAsync
#endif

#define cuInit(flags) (get_win_cu_driver().init ? get_win_cu_driver().init(flags) : CUDA_ERROR_NO_DEVICE)
#define cuDeviceGetCount(cnt) (get_win_cu_driver().device_get_count ? get_win_cu_driver().device_get_count(cnt) : CUDA_ERROR_NO_DEVICE)
#define cuDeviceGet(dev, ord) (get_win_cu_driver().device_get ? get_win_cu_driver().device_get(dev, ord) : CUDA_ERROR_NO_DEVICE)
#define cuDeviceGetAttribute(pi, attr, dev) (get_win_cu_driver().device_get_attr ? get_win_cu_driver().device_get_attr(pi, attr, dev) : CUDA_ERROR_INVALID_VALUE)
#define cuDeviceGetUuid(uuid, dev) (get_win_cu_driver().device_get_uuid ? get_win_cu_driver().device_get_uuid(uuid, dev) : CUDA_ERROR_NOT_SUPPORTED)
#define cuDeviceGetLuid(luid, mask, dev) (get_win_cu_driver().device_get_luid ? get_win_cu_driver().device_get_luid(luid, mask, dev) : CUDA_ERROR_NOT_SUPPORTED)
#define cuDeviceGetPCIBusId(bus, len, dev) (get_win_cu_driver().device_get_pci_bus_id ? get_win_cu_driver().device_get_pci_bus_id(bus, len, dev) : CUDA_ERROR_INVALID_VALUE)
#define cuDeviceCanAccessPeer(can, d0, d1) (get_win_cu_driver().device_can_access_peer ? get_win_cu_driver().device_can_access_peer(can, d0, d1) : CUDA_ERROR_INVALID_DEVICE)
#define cuDevicePrimaryCtxRetain(pctx, dev) (get_win_cu_driver().primary_ctx_retain ? get_win_cu_driver().primary_ctx_retain(pctx, dev) : CUDA_ERROR_INVALID_DEVICE)
#define cuDevicePrimaryCtxRelease(dev) (get_win_cu_driver().primary_ctx_release ? get_win_cu_driver().primary_ctx_release(dev) : CUDA_ERROR_INVALID_DEVICE)
#define cuCtxGetCurrent(c) (get_win_cu_driver().ctx_get_current ? get_win_cu_driver().ctx_get_current(c) : CUDA_ERROR_INVALID_CONTEXT)
#define cuCtxSetCurrent(c) (get_win_cu_driver().ctx_set_current ? get_win_cu_driver().ctx_set_current(c) : CUDA_ERROR_INVALID_CONTEXT)
#define cuCtxEnablePeerAccess(c, f) (get_win_cu_driver().ctx_enable_peer_access ? get_win_cu_driver().ctx_enable_peer_access(c, f) : CUDA_ERROR_INVALID_CONTEXT)
#define cuMemcpyPeerAsync(d, dc, s, sc, n, st) (get_win_cu_driver().memcpy_peer_async ? get_win_cu_driver().memcpy_peer_async(d, dc, s, sc, n, st) : CUDA_ERROR_NOT_SUPPORTED)
#define cuMemGetAllocationGranularity(g, p, f) (get_win_cu_driver().vmm_granularity ? get_win_cu_driver().vmm_granularity(g, p, f) : CUDA_ERROR_NOT_SUPPORTED)
#define cuMemAddressReserve(p, sz, al, a, f) (get_win_cu_driver().vmm_reserve ? get_win_cu_driver().vmm_reserve(p, sz, al, a, f) : CUDA_ERROR_OUT_OF_MEMORY)
#define cuMemAddressFree(p, sz) (get_win_cu_driver().vmm_free ? get_win_cu_driver().vmm_free(p, sz) : CUDA_ERROR_INVALID_VALUE)
#define cuMemCreate(h, sz, p, f) (get_win_cu_driver().vmm_create ? get_win_cu_driver().vmm_create(h, sz, p, f) : CUDA_ERROR_OUT_OF_MEMORY)
#define cuMemRelease(h) (get_win_cu_driver().vmm_release ? get_win_cu_driver().vmm_release(h) : CUDA_ERROR_INVALID_VALUE)
#define cuMemMap(p, sz, o, h, f) (get_win_cu_driver().vmm_map ? get_win_cu_driver().vmm_map(p, sz, o, h, f) : CUDA_ERROR_OUT_OF_MEMORY)
#define cuMemUnmap(p, sz) (get_win_cu_driver().vmm_unmap ? get_win_cu_driver().vmm_unmap(p, sz) : CUDA_ERROR_INVALID_VALUE)
#define cuMemSetAccess(p, sz, d, c) (get_win_cu_driver().vmm_set_access ? get_win_cu_driver().vmm_set_access(p, sz, d, c) : CUDA_ERROR_INVALID_VALUE)
#define cuModuleGetLoadingMode(m) (get_win_cu_driver().module_get_loading_mode ? get_win_cu_driver().module_get_loading_mode(m) : CUDA_ERROR_NOT_SUPPORTED)
#endif

// ============================================================================
// Unified Kernel-Mode WDDM D3DKMT Probe (Native Windows gdi32.dll + WSL2 /dev/dxg libdxcore.so)
// ============================================================================
// Bypasses user-mode DXGI display-session enumeration so WDDM Local/NonLocal segment telemetry
// and zero-spill admission work identically in Console, Remote Desktop (RDP), Session 0
// services/SSH, secondary headless GPUs, and WSL2 Linux guests.

struct DkWddmLuid {
    uint32_t LowPart;
    int32_t HighPart;
};

struct DkD3dkmtOpenAdapterFromLuid {
    DkWddmLuid AdapterLuid;
    uint32_t hAdapter;
};

struct DkD3dkmtCloseAdapter {
    uint32_t hAdapter;
};

struct DkD3dkmtAdapterInfo {
    uint32_t hAdapter;
    DkWddmLuid AdapterLuid;
    uint32_t NumOfSources;
    uint32_t bPresentMoveRegionsPreferred;
};

struct DkD3dkmtEnumAdapters2 {
    uint32_t NumAdapters;
    DkD3dkmtAdapterInfo* pAdapters;
};

struct DkD3dkmtAdapterAddress {
    uint32_t BusNumber;
    uint32_t DeviceNumber;
    uint32_t FunctionNumber;
};

struct DkD3dkmtQueryAdapterInfo {
    uint32_t hAdapter;
    uint32_t Type; // KMTQAITYPE_ADAPTERADDRESS = 6
    void* pPrivateDriverData;
    uint32_t PrivateDriverDataSize;
};

struct DkD3dkmtQueryVideoMemoryInfo {
    void* hProcess;
    uint32_t hAdapter;
    uint32_t MemorySegmentGroup; // 0 = LOCAL, 1 = NON_LOCAL
    uint64_t Budget;
    uint64_t CurrentUsage;
    uint64_t CurrentReservation;
    uint64_t AvailableForReservation;
    uint32_t PhysicalAdapterIndex;
};

#ifdef _WIN32
#define DK_D3DKMT_CALL __stdcall
#else
#define DK_D3DKMT_CALL
#endif

using FnD3dkmtOpenFromLuid = int (DK_D3DKMT_CALL*)(DkD3dkmtOpenAdapterFromLuid*);
using FnD3dkmtCloseAdapter = int (DK_D3DKMT_CALL*)(const DkD3dkmtCloseAdapter*);
using FnD3dkmtEnumAdapters2 = int (DK_D3DKMT_CALL*)(DkD3dkmtEnumAdapters2*);
using FnD3dkmtQueryAdapterInfo = int (DK_D3DKMT_CALL*)(const DkD3dkmtQueryAdapterInfo*);
using FnD3dkmtQueryVideoMemoryInfo = int (DK_D3DKMT_CALL*)(DkD3dkmtQueryVideoMemoryInfo*);

struct WddmD3dkmtApi {
    void* lib = nullptr;
    int mode = 0; // 0 = unavailable, 1 = Windows gdi32.dll, 2 = WSL2 /dev/dxg libdxcore.so
    FnD3dkmtOpenFromLuid open_from_luid = nullptr;
    FnD3dkmtCloseAdapter close_adapter = nullptr;
    FnD3dkmtEnumAdapters2 enum_adapters2 = nullptr;
    FnD3dkmtQueryAdapterInfo query_adapter_info = nullptr;
    FnD3dkmtQueryVideoMemoryInfo query_vidmem_info = nullptr;
};

static const WddmD3dkmtApi& get_wddm_api() {
    static WddmD3dkmtApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        const char* dis = getenv("DK_DISABLE_WDDM_PROBE");
        if (dis && strcmp(dis, "1") == 0) return;
        void* h = nullptr;
        int mode = 0;
#ifdef _WIN32
        h = reinterpret_cast<void*>(LoadLibraryA("gdi32.dll"));
        mode = 1;
#else
        if (access("/dev/dxg", R_OK) == 0) {
            const char* cands[] = {
                "/usr/lib/wsl/lib/libdxcore.so",
                "libdxcore.so",
            };
            for (const char* p : cands) {
                h = dlopen(p, RTLD_LAZY | RTLD_LOCAL);
                if (h) {
                    mode = 2;
                    break;
                }
            }
        }
#endif
        if (!h) return;
        auto fn_open = reinterpret_cast<FnD3dkmtOpenFromLuid>(load_dyn_symbol(h, "D3DKMTOpenAdapterFromLuid"));
        auto fn_close = reinterpret_cast<FnD3dkmtCloseAdapter>(load_dyn_symbol(h, "D3DKMTCloseAdapter"));
        auto fn_enum2 = reinterpret_cast<FnD3dkmtEnumAdapters2>(load_dyn_symbol(h, "D3DKMTEnumAdapters2"));
        auto fn_qai = reinterpret_cast<FnD3dkmtQueryAdapterInfo>(load_dyn_symbol(h, "D3DKMTQueryAdapterInfo"));
        auto fn_qvmi = reinterpret_cast<FnD3dkmtQueryVideoMemoryInfo>(load_dyn_symbol(h, "D3DKMTQueryVideoMemoryInfo"));
        if (!fn_qvmi || (!fn_open && !fn_enum2)) {
            return;
        }
        api.lib = h;
        api.mode = mode;
        api.open_from_luid = fn_open;
        api.close_adapter = fn_close;
        api.enum_adapters2 = fn_enum2;
        api.query_adapter_info = fn_qai;
        api.query_vidmem_info = fn_qvmi;
    });
    return api;
}

static void close_wddm_adapter(uint32_t adapter) {
    if (!adapter) return;
    const auto& w = get_wddm_api();
    if (w.close_adapter) {
        DkD3dkmtCloseAdapter ca{adapter};
        w.close_adapter(&ca);
    }
}

static bool query_d3dkmt_segments(
    uint32_t h_adapter,
    DkD3dkmtQueryVideoMemoryInfo* out_local,
    DkD3dkmtQueryVideoMemoryInfo* out_nonlocal
) {
    const WddmD3dkmtApi& w = get_wddm_api();
    if (w.mode == 0 || h_adapter == 0 || !w.query_vidmem_info) return false;
    DkD3dkmtQueryVideoMemoryInfo loc{};
    loc.hProcess = nullptr;
    loc.hAdapter = h_adapter;
    loc.MemorySegmentGroup = 0; // D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL
    if (w.query_vidmem_info(&loc) != 0) return false;
    if (out_local) *out_local = loc;
    if (!out_nonlocal) return true;

    DkD3dkmtQueryVideoMemoryInfo nonloc{};
    nonloc.hProcess = nullptr;
    nonloc.hAdapter = h_adapter;
    nonloc.MemorySegmentGroup = 1; // D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL
    if (w.query_vidmem_info(&nonloc) != 0) {
        nonloc = DkD3dkmtQueryVideoMemoryInfo{};
    }
    *out_nonlocal = nonloc;
    return true;
}

static uint32_t open_wddm_adapter_for_cuda_dev(CUdevice cu_dev, int* out_mode) {
    if (out_mode) *out_mode = 0;
    const WddmD3dkmtApi& w = get_wddm_api();
    if (w.mode == 0) return 0;

    // 1. Direct LUID match (succeeds on Native Windows across Console, RDP, and Session 0).
    char cuda_luid_bytes[8] = {0};
    unsigned int node_mask = 0;
    if (w.open_from_luid && cuDeviceGetLuid(cuda_luid_bytes, &node_mask, cu_dev) == CUDA_SUCCESS) {
        DkD3dkmtOpenAdapterFromLuid oa{};
        memcpy(&oa.AdapterLuid, cuda_luid_bytes, 8);
        if (w.open_from_luid(&oa) == 0 && oa.hAdapter != 0) {
            if (out_mode) *out_mode = w.mode;
            return oa.hAdapter;
        }
    }

    // 2. PCI Bus/Device match via D3DKMTEnumAdapters2 + KMTQAITYPE_ADAPTERADDRESS (6).
    // Required in WSL2 where libcuda.so.1 reports the Windows host LUID while /dev/dxg
    // assigns a per-VM guest LUID, and disambiguates discrete GPUs from CPU iGPUs.
    if (w.enum_adapters2) {
        int pci_bus = -1;
        int pci_dev = -1;
        cuDeviceGetAttribute(&pci_bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, cu_dev);
        cuDeviceGetAttribute(&pci_dev, CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID, cu_dev);

        DkD3dkmtEnumAdapters2 ea{};
        if (w.enum_adapters2(&ea) == 0 && ea.NumAdapters > 0 && ea.NumAdapters <= 64) {
            std::vector<DkD3dkmtAdapterInfo> list(ea.NumAdapters);
            ea.pAdapters = list.data();
            if (w.enum_adapters2(&ea) == 0) {
                uint32_t matched = 0;
                uint32_t fallback_discrete = 0;
                for (uint32_t i = 0; i < ea.NumAdapters; ++i) {
                    uint32_t h = list[i].hAdapter;
                    if (h == 0) continue;
                    bool is_match = false;
                    if (w.query_adapter_info && pci_bus >= 0 && pci_dev >= 0) {
                        DkD3dkmtAdapterAddress addr{};
                        DkD3dkmtQueryAdapterInfo qai{};
                        qai.hAdapter = h;
                        qai.Type = 6; // KMTQAITYPE_ADAPTERADDRESS
                        qai.pPrivateDriverData = &addr;
                        qai.PrivateDriverDataSize = sizeof(addr);
                        if (w.query_adapter_info(&qai) == 0 &&
                            (int)addr.BusNumber == pci_bus &&
                            (int)addr.DeviceNumber == pci_dev) {
                            is_match = true;
                        }
                    }
                    if (is_match && matched == 0) {
                        matched = h;
                        continue;
                    }
                    if (fallback_discrete == 0 && pci_bus < 0) {
                        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
                        if (query_d3dkmt_segments(h, &loc, &nonloc) && loc.Budget > 0 && nonloc.Budget > 0) {
                            fallback_discrete = h;
                            continue;
                        }
                    }
                    if (w.close_adapter) {
                        DkD3dkmtCloseAdapter ca{h};
                        w.close_adapter(&ca);
                    }
                }
                uint32_t winner = (matched != 0) ? matched : fallback_discrete;
                if (matched != 0 && fallback_discrete != 0 && w.close_adapter) {
                    DkD3dkmtCloseAdapter ca{fallback_discrete};
                    w.close_adapter(&ca);
                }
                if (winner != 0) {
                    if (out_mode) *out_mode = w.mode;
                    return winner;
                }
            }
        }
    }
    return 0;
}

// ============================================================================
// Cross-Platform Host RAM Telemetry & Process-Wide Pinned Aperture Quota
// ============================================================================

static std::atomic<size_t> g_pinned_host_bytes{0};
static std::atomic<size_t> g_wddm_nonlocal_budget_hint{0};

static void query_os_host_ram(size_t* out_total, size_t* out_avail) {
    size_t total_b = 0;
    size_t avail_b = 0;
#ifdef _WIN32
    MEMORYSTATUSEX ms{};
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        total_b = (size_t)ms.ullTotalPhys;
        avail_b = (size_t)ms.ullAvailPhys;
    }
#else
    FILE* fp = fopen("/proc/meminfo", "r");
    if (fp) {
        char line[256];
        unsigned long long val_kb = 0;
        while (fgets(line, sizeof(line), fp)) {
            if (sscanf(line, "MemTotal: %llu kB", &val_kb) == 1) {
                total_b = (size_t)(val_kb * 1024ULL);
            } else if (sscanf(line, "MemAvailable: %llu kB", &val_kb) == 1) {
                avail_b = (size_t)(val_kb * 1024ULL);
            }
        }
        fclose(fp);
    }
#endif
    if (const char* cap_env = getenv("DK_INTEGRATED_RAM_CAP_MIB")) {
        long cap_mib = atol(cap_env);
        if (cap_mib > 0) {
            size_t cap_b = (size_t)cap_mib << 20;
            if (avail_b == 0 || cap_b < avail_b) avail_b = cap_b;
            if (total_b == 0 || cap_b < total_b) total_b = cap_b;
        }
    }
    if (out_total) *out_total = total_b;
    if (out_avail) *out_avail = avail_b;
}

static size_t compute_pinned_host_quota_bytes() {
    constexpr const char* key = "DK_MAX_PINNED_HOST_MIB";
#ifdef _WIN32
    // Rust updates the process environment, not the C runtime's private copy.
    char value[32];
    DWORD len = GetEnvironmentVariableA(key, value, sizeof(value));
    const char* env_mib = len && len < sizeof(value) ? value : nullptr;
#else
    const char* env_mib = getenv(key);
#endif
    long mib = env_mib ? atol(env_mib) : 0;
    if (mib > 0) {
        return (size_t)mib << 20;
    }
    size_t total_b = 0;
    size_t avail_b = 0;
    query_os_host_ram(&total_b, &avail_b);
    if (total_b == 0) return (size_t)16ULL << 30;

    const WddmD3dkmtApi& w = get_wddm_api();
    if (w.mode != 0) {
        // Under Windows WDDM and WSL2 /dev/dxg, cuMemHostRegister pins pages against both
        // the OS working set and WDDM's NonLocal aperture (~50% of physical host RAM).
        // Leave room for staging buffers and other processes on both budgets.
        size_t quota = (total_b / 100) * 38;
        size_t nl_hint = g_wddm_nonlocal_budget_hint.load(std::memory_order_relaxed);
        if (nl_hint > 0) {
            size_t nl_cap = (nl_hint / 100) * 75;
            if (nl_cap > 0 && nl_cap < quota) quota = nl_cap;
        }
        return quota > (128ULL << 20) ? quota : (128ULL << 20);
    }
    // Bare-metal Linux: allow up to 75% of total RAM when RLIMIT_MEMLOCK permits.
    return (total_b / 4) * 3;
}

static size_t query_integrated_ram_safe_avail_bytes() {
    size_t total_b = 0;
    size_t avail_b = 0;
    query_os_host_ram(&total_b, &avail_b);
    if (avail_b == 0) return 0;
    // Reserve clamp(total_ram / 16, 2 GiB, 8 GiB) on >= 16 GiB unified-memory systems
    // (DGX Spark GB10 on Linux, RTX Spark GB10 on Windows, Strix Halo, Jetson) so Linux
    // oom-killer and Windows DWM commit exhaustion are never triggered, while honoring
    // smaller simulated caps (e.g. DK_INTEGRATED_RAM_CAP_MIB < 16 GiB) via max(512 MiB, total / 16).
    size_t sixteenth = total_b / 16;
    size_t headroom = 0;
    if (total_b >= (16ULL << 30)) {
        size_t min_hr = 2ULL << 30;
        size_t max_hr = 8ULL << 30;
        headroom = (sixteenth < min_hr) ? min_hr : ((sixteenth > max_hr) ? max_hr : sixteenth);
    } else {
        headroom = (sixteenth > (512ULL << 20)) ? sixteenth : (512ULL << 20);
    }
    return (avail_b > headroom) ? (avail_b - headroom) : 0;
}

static size_t configured_wddm_headroom_bytes() {
    if (const char* env_mib = getenv("DK_WDDM_HEADROOM_MIB")) {
        long mib = atol(env_mib);
        if (mib > 0) {
            return (size_t)mib << 20;
        }
    }
    return 0;
}

// Computes involuntary WDDM VRAM -> Shared GPU Memory spillover in bytes by subtracting:
//   (1) CUDA primary-context UMD aperture baseline (`nonlocal_baseline_bytes`, ~74 MiB on Win11),
//   (2) Intentional pinned host DMA allocations (`g_pinned_host_bytes` from cudaHostAlloc /
//       cudaHostRegister, which WDDM maps 1:1 into D3DKMT_MEMORY_SEGMENT_GROUP_NON_LOCAL), and
//   (3) Up to 32 MiB of CUDA Graph / cuBLASLt / cuDNN UMD command-ring pushbuffers.
static size_t compute_wddm_vram_spill_bytes(size_t nonlocal_baseline_bytes, uint64_t raw_nonlocal_usage) {
    size_t pinned = g_pinned_host_bytes.load(std::memory_order_relaxed);
    size_t pinned_aligned = (pinned + ((2ULL << 20) - 1)) & ~((2ULL << 20) - 1);
    size_t expected_aperture = nonlocal_baseline_bytes + pinned_aligned + (32ULL << 20);
    return ((size_t)raw_nonlocal_usage > expected_aperture)
        ? ((size_t)raw_nonlocal_usage - expected_aperture)
        : 0;
}

// How the local memory of a WDDM adapter stands for this process at one reading.
struct WddmLocalReading {
    uint64_t budget;      // Local.Budget; 0 when the system gives none
    uint64_t usage;       // Local.CurrentUsage
    size_t spill;         // moved to shared memory: the system's count, or an estimate
    bool spill_counted;   // the system counted `spill` itself, on a discrete adapter
    size_t ledger_usage;  // device memory this process's ledgers hold
};

// True when `usage` already holds what has spilled. A discrete adapter's Local.CurrentUsage
// goes on counting memory after the system moves it to shared memory, so the system's own
// count of what it moved is part of it, and the budget alone says whether the process holds
// too much. An estimate from growth of the shared segment is not part of local usage, and
// without a budget there is nothing to hold the usage against.
static bool wddm_spill_is_in_usage(const WddmLocalReading& r) {
    return r.spill_counted && r.budget > 0;
}

// Spilled bytes owed back whatever the budget says: none when they are part of local usage.
static size_t wddm_spill_owed_bytes(const WddmLocalReading& r) {
    return wddm_spill_is_in_usage(r) ? 0 : r.spill;
}

// Bytes of the local budget in use, each counted once.
static size_t wddm_local_used_bytes(const WddmLocalReading& r) {
    return std::max((size_t)r.usage + wddm_spill_owed_bytes(r), r.ledger_usage);
}

// Bytes of the local budget left with `headroom` to spare.
static size_t wddm_local_avail_bytes(const WddmLocalReading& r, size_t headroom) {
    size_t used_plus_guard = wddm_local_used_bytes(r) + headroom;
    return ((size_t)r.budget > used_plus_guard) ? ((size_t)r.budget - used_plus_guard) : 0;
}

// True when `aligned` more bytes would pass the local budget or what the device has free
// (`raw_phys_free`, SIZE_MAX when unknown) with `headroom` to spare. `local` is null when the
// segments could not be read.
static bool wddm_refuses(
    const WddmLocalReading* local, size_t raw_phys_free, size_t aligned, size_t headroom
) {
    if (local && local->budget > 0
        && wddm_local_used_bytes(*local) + aligned + headroom > (size_t)local->budget) {
        return true;
    }
    return raw_phys_free != SIZE_MAX && aligned + headroom > raw_phys_free;
}

// Signed bytes this process holds beyond its local budget or beyond the device with `safety`
// to spare; negative is room. Spill that is not part of local usage is owed whole on top.
static int64_t wddm_signed_deficit(
    const WddmLocalReading* local, size_t raw_phys_free, int64_t safety
) {
    const int64_t unknown = INT64_MIN / 4;
    int64_t over_budget = (local && local->budget > 0)
        ? ((int64_t)std::max(local->ledger_usage, (size_t)local->usage) + safety
            - (int64_t)local->budget)
        : unknown;
    int64_t over_device = (raw_phys_free != SIZE_MAX)
        ? (safety - (int64_t)raw_phys_free)
        : unknown;
    int64_t deficit = std::max(over_budget, over_device);
    size_t owed = local ? wddm_spill_owed_bytes(*local) : 0;
    if (owed > 0) {
        deficit = std::max(deficit, (int64_t)owed + safety);
    }
    return deficit;
}

// What a reading's deficit has become after this process's own usage changed by
// `usage_delta` bytes since, with `min_free_headroom` more to keep free: memory the process
// returned is credited at once, before the system's figures are read again. `spill_owed`
// is the spill owed beside the deficit at the reading, which returned memory retires too.
static size_t wddm_deficit_since_reading(
    int64_t deficit, size_t spill_owed, int64_t usage_delta, size_t min_free_headroom
) {
    int64_t cur_def_at_safety = deficit + usage_delta;
    size_t spill = spill_owed;
    if (spill > 0 && usage_delta < 0) {
        size_t retired = (size_t)(-usage_delta);
        spill = (spill > retired) ? (spill - retired) : 0;
    }

    if (spill == 0 && cur_def_at_safety <= 0) {
        return 0;
    }
    int64_t wanted = cur_def_at_safety + (int64_t)min_free_headroom;
    int64_t floor_want = (int64_t)spill + (int64_t)min_free_headroom;
    if (wanted < floor_want) wanted = floor_want;
    return (wanted > 0) ? (size_t)wanted : 0;
}

// Bytes holders give back at once, before more is mapped. When the spill is part of local
// usage, that is what the process holds beyond its budget or the device, with or without
// anything spilled; otherwise it is the spill itself.
static size_t wddm_overcommit_bytes(const WddmLocalReading& r, int64_t deficit) {
    if (!wddm_spill_is_in_usage(r)) return r.spill;
    return deficit > 0 ? (size_t)deficit : 0;
}

struct LtApi {
#ifdef _WIN32
    decltype(&cublasLtCreate) create = nullptr;
    decltype(&cublasLtDestroy) destroy = nullptr;
    decltype(&cublasLtMatmulDescCreate) desc_create = nullptr;
    decltype(&cublasLtMatmulDescDestroy) desc_destroy = nullptr;
    decltype(&cublasLtMatmulDescSetAttribute) desc_set_attr = nullptr;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = nullptr;
    decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceCreate) pref_create = nullptr;
    decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = nullptr;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set_attr = nullptr;
    decltype(&cublasLtMatmulAlgoGetHeuristic) get_heuristic = nullptr;
    decltype(&cublasLtMatmulAlgoCheck) algo_check = nullptr; // optional
    decltype(&cublasLtMatmul) matmul = nullptr;
#else
    decltype(&cublasLtCreate) create = &cublasLtCreate;
    decltype(&cublasLtDestroy) destroy = &cublasLtDestroy;
    decltype(&cublasLtMatmulDescCreate) desc_create = &cublasLtMatmulDescCreate;
    decltype(&cublasLtMatmulDescDestroy) desc_destroy = &cublasLtMatmulDescDestroy;
    decltype(&cublasLtMatmulDescSetAttribute) desc_set_attr = &cublasLtMatmulDescSetAttribute;
    decltype(&cublasLtMatrixLayoutCreate) layout_create = &cublasLtMatrixLayoutCreate;
    decltype(&cublasLtMatrixLayoutDestroy) layout_destroy = &cublasLtMatrixLayoutDestroy;
    decltype(&cublasLtMatmulPreferenceCreate) pref_create = &cublasLtMatmulPreferenceCreate;
    decltype(&cublasLtMatmulPreferenceDestroy) pref_destroy = &cublasLtMatmulPreferenceDestroy;
    decltype(&cublasLtMatmulPreferenceSetAttribute) pref_set_attr = &cublasLtMatmulPreferenceSetAttribute;
    decltype(&cublasLtMatmulAlgoGetHeuristic) get_heuristic = &cublasLtMatmulAlgoGetHeuristic;
    decltype(&cublasLtMatmulAlgoCheck) algo_check = &cublasLtMatmulAlgoCheck;
    decltype(&cublasLtMatmul) matmul = &cublasLtMatmul;
#endif
};

static bool try_bind_lt_lib(void* lib, LtApi* out) {
    if (!lib || !out) return false;
    LtApi cand{};
    cand.create = reinterpret_cast<decltype(&cublasLtCreate)>(load_dyn_symbol(lib, "cublasLtCreate"));
    cand.destroy = reinterpret_cast<decltype(&cublasLtDestroy)>(load_dyn_symbol(lib, "cublasLtDestroy"));
    cand.desc_create = reinterpret_cast<decltype(&cublasLtMatmulDescCreate)>(load_dyn_symbol(lib, "cublasLtMatmulDescCreate"));
    cand.desc_destroy = reinterpret_cast<decltype(&cublasLtMatmulDescDestroy)>(load_dyn_symbol(lib, "cublasLtMatmulDescDestroy"));
    cand.desc_set_attr = reinterpret_cast<decltype(&cublasLtMatmulDescSetAttribute)>(load_dyn_symbol(lib, "cublasLtMatmulDescSetAttribute"));
    cand.layout_create = reinterpret_cast<decltype(&cublasLtMatrixLayoutCreate)>(load_dyn_symbol(lib, "cublasLtMatrixLayoutCreate"));
    cand.layout_destroy = reinterpret_cast<decltype(&cublasLtMatrixLayoutDestroy)>(load_dyn_symbol(lib, "cublasLtMatrixLayoutDestroy"));
    cand.pref_create = reinterpret_cast<decltype(&cublasLtMatmulPreferenceCreate)>(load_dyn_symbol(lib, "cublasLtMatmulPreferenceCreate"));
    cand.pref_destroy = reinterpret_cast<decltype(&cublasLtMatmulPreferenceDestroy)>(load_dyn_symbol(lib, "cublasLtMatmulPreferenceDestroy"));
    cand.pref_set_attr = reinterpret_cast<decltype(&cublasLtMatmulPreferenceSetAttribute)>(load_dyn_symbol(lib, "cublasLtMatmulPreferenceSetAttribute"));
    cand.get_heuristic = reinterpret_cast<decltype(&cublasLtMatmulAlgoGetHeuristic)>(load_dyn_symbol(lib, "cublasLtMatmulAlgoGetHeuristic"));
    cand.algo_check = reinterpret_cast<decltype(&cublasLtMatmulAlgoCheck)>(load_dyn_symbol(lib, "cublasLtMatmulAlgoCheck"));
    cand.matmul = reinterpret_cast<decltype(&cublasLtMatmul)>(load_dyn_symbol(lib, "cublasLtMatmul"));
    if (!cand.create || !cand.destroy || !cand.desc_create || !cand.desc_destroy || !cand.desc_set_attr ||
        !cand.layout_create || !cand.layout_destroy || !cand.pref_create || !cand.pref_destroy ||
        !cand.pref_set_attr || !cand.get_heuristic || !cand.matmul) {
        return false;
    }
    *out = cand;
    return true;
}

static const LtApi& get_lt_api() {
    static LtApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        const char* env_lib = getenv("DK_CUBLASLT_LIB");
#ifdef _WIN32
        if (env_lib && *env_lib) {
            if (try_bind_lt_lib(reinterpret_cast<void*>(LoadLibraryA(env_lib)), &api)) return;
        }
        const char* dll_names[] = {"cublasLt64_13.dll", "cublasLt64_12.dll"};
        for (const char* dll : dll_names) {
            if (HMODULE h = GetModuleHandleA(dll)) {
                if (try_bind_lt_lib(reinterpret_cast<void*>(h), &api)) return;
            }
            if (HMODULE h = LoadLibraryA(dll)) {
                if (try_bind_lt_lib(reinterpret_cast<void*>(h), &api)) return;
            }
        }
        const char* cuda_env = getenv("CUDA_PATH");
        if (!cuda_env || !*cuda_env) cuda_env = getenv("CUDA_HOME");
        if (cuda_env && *cuda_env) {
            const char* rel_dirs[] = {"\\bin\\x64\\", "\\bin\\"};
            for (const char* rel : rel_dirs) {
                for (const char* dll : dll_names) {
                    std::string cand_path = std::string(cuda_env) + rel + dll;
                    if (HMODULE h = LoadLibraryA(cand_path.c_str())) {
                        if (try_bind_lt_lib(reinterpret_cast<void*>(h), &api)) return;
                    }
                }
            }
        }
#else
        if (env_lib && *env_lib) {
            if (try_bind_lt_lib(dlopen(env_lib, RTLD_LAZY | RTLD_LOCAL), &api)) return;
        }
        if (void* h = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_NOLOAD)) {
            if (try_bind_lt_lib(h, &api)) return;
        }
        if (void* h = dlopen("libcublasLt.so.13", RTLD_LAZY | RTLD_LOCAL)) {
            if (try_bind_lt_lib(h, &api)) return;
        }
#endif
    });
    return api;
}

} // namespace

// Independent budgets share CUDA's primary context. Charge a change once,
// to the ledger that observes it, even if several backends probe together.
struct DeviceContextUsage {
    std::mutex mu;
    size_t baseline = 0;
    bool baseline_known = false;
    size_t primary = SIZE_MAX;
    size_t growth = 0;
    size_t charged = 0;
    size_t retained = 0;
    std::atomic<size_t> process_vram_bytes{SIZE_MAX};
    std::vector<struct DkDeviceLedger*> ledgers;
};
static DeviceContextUsage device_context_usage[64];

struct DkDeviceLedger {
    std::mutex mu;
    size_t budget_bytes = 0;
    std::atomic<bool> host_grants{false};
    std::atomic<size_t> context_overhead_bytes{0};
    DeviceContextUsage* usage = nullptr;
    NvmlProcessesFn processes = nullptr;
    size_t allocated_bytes = 0;
    size_t peak_allocated_bytes = 0;
    size_t nonlocal_init_baseline_bytes = 0;
    std::atomic<size_t> nonlocal_baseline_bytes{0};
    uint64_t poll_last_ms = 0;
    size_t poll_our_usage_at_check = 0;
    int64_t poll_deficit_sync = INT64_MIN / 4;
    size_t poll_spill_bytes = 0;
    size_t poll_external_phys_used = 0;
    std::vector<CUdevice> peer_devs;

    void set_context_charge(size_t charge) {
        std::lock_guard<std::mutex> lock(mu);
        allocated_bytes = allocated_bytes - context_overhead_bytes.exchange(charge) + charge;
        peak_allocated_bytes = std::max(peak_allocated_bytes, allocated_bytes);
    }
};

// Unregister before destruction so even concurrent last-lane closes can safely
// transfer the primary context to a surviving budget under the device lock.
static void release_ledger(DkDeviceLedger* ledger) {
    if (auto* usage = ledger->usage) {
        std::lock_guard<std::mutex> lock(usage->mu);
        auto& live = usage->ledgers;
        live.erase(std::find(live.begin(), live.end(), ledger));
        if (live.empty()) {
            usage->retained = usage->charged;
            usage->charged = 0;
        } else if (size_t charge = ledger->context_overhead_bytes.load()) {
            auto* survivor = live.front();
            survivor->set_context_charge(survivor->context_overhead_bytes.load() + charge);
        }
    }
    delete ledger;
}

static std::atomic<size_t> g_device_vmm_bytes[64]{};
static std::atomic<size_t> g_device_inproc_ext_bytes[64]{};

static inline void note_device_vmm_add(int ord, size_t bytes) {
    if (ord >= 0 && ord < 64 && bytes > 0) {
        g_device_vmm_bytes[ord].fetch_add(bytes, std::memory_order_relaxed);
    }
}

static inline void note_device_vmm_sub(int ord, size_t bytes) {
    if (ord >= 0 && ord < 64 && bytes > 0) {
        size_t cur = g_device_vmm_bytes[ord].load(std::memory_order_relaxed);
        while (true) {
            size_t next = (cur > bytes) ? (cur - bytes) : 0;
            if (g_device_vmm_bytes[ord].compare_exchange_weak(
                    cur, next, std::memory_order_relaxed, std::memory_order_relaxed)) {
                break;
            }
        }
    }
}

static inline uint64_t hal_monotonic_ms() {
    using namespace std::chrono;
    return (uint64_t)duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

struct DkCudaContext {
    int device_ordinal;
    int sm_arch;
    CUdevice cu_dev;
    CUcontext cu_ctx;
    cudaStream_t compute_stream;
    cudaStream_t dma_stream;
    cublasLtHandle_t lt_handle;

    void* lt_workspace;
    size_t lt_workspace_bytes;
    size_t lt_workspace_mapped;
    uint64_t lt_workspace_handle;
    cudaEvent_t tune_start;
    cudaEvent_t tune_stop;
    bool autotune_enabled;

    size_t vmm_granularity;

    std::shared_ptr<DkDeviceLedger> ledger;

    CUuuid uuid;
    std::shared_ptr<void> nvml_lib;
    void* nvml_dev;
    NvmlGetMemFn nvml_get_mem;
    size_t nvml_baseline_used;

    int wddm_mode; // 0 = bare-metal/TCC, 1 = Windows D3DKMT, 2 = WSL2 /dev/dxg D3DKMT
    uint32_t wddm_adapter;
    size_t nonlocal_baseline_bytes;
    size_t wddm_headroom_bytes;
    int is_integrated;
    int is_tcc;
    int vmm_supported;

    // Grow the DMA ring only when transfers overlap and pin quota remains.
    static constexpr int STAGE_RING_SLOTS = 12;
    std::mutex stage_ring_mu;
    void* stage_ring_buf[STAGE_RING_SLOTS];
    cudaEvent_t stage_ring_ev[STAGE_RING_SLOTS];
    bool stage_ring_slot_used[STAGE_RING_SLOTS];
    int stage_ring_cursor;
    size_t stage_ring_chunk_bytes;

    std::mutex plans_mu;
    std::unordered_map<PlanKey, CachedGemmPlan, PlanKeyHash> plans;
};

static inline size_t device_process_our_usage_bytes(const DkCudaContext* ctx) {
    if (!ctx) return 0;
    int ord = ctx->device_ordinal;
    size_t ctx_ovh = ctx->ledger ? ctx->ledger->context_overhead_bytes.load() : 0;
    if (ord >= 0 && ord < 64) {
        return ctx_ovh
            + g_device_vmm_bytes[ord].load(std::memory_order_relaxed)
            + g_device_inproc_ext_bytes[ord].load(std::memory_order_relaxed);
    }
    return ctx_ovh;
}

// Subtract physical pages from every ledger on this device, including pages
// retained for reuse. A second backend starts with the primary context live.
static size_t process_overhead(int ord, void* dev, NvmlProcessesFn processes, uint32_t adapter,
                               bool allow_absent, size_t* measured = nullptr) {
    if (ord < 0 || ord >= 64) return SIZE_MAX;
    const size_t mapped = g_device_vmm_bytes[ord].load();
    const size_t external = g_device_inproc_ext_bytes[ord].load();
    // WDDM owns residency and NVML reports process memory as unavailable.
    // Keep the same counter across the baseline and subsequent samples.
    size_t usage;
    if (adapter) {
        DkD3dkmtQueryVideoMemoryInfo local{};
        if (!query_d3dkmt_segments(adapter, &local, nullptr)) return SIZE_MAX;
        usage = (size_t)local.CurrentUsage;
    } else {
        usage = process_gpu_bytes(dev, processes, allow_absent);
    }
    if (measured) *measured = usage;
    if (usage == SIZE_MAX || mapped != g_device_vmm_bytes[ord].load() ||
        external != g_device_inproc_ext_bytes[ord].load()) return SIZE_MAX;
    return usage > mapped + external ? usage - mapped - external : 0;
}

static void refresh_context_charge(DkCudaContext* ctx, bool released = false) {
    auto& ledger = *ctx->ledger;
    if (!ledger.usage) {
        if (ctx->device_ordinal >= 0 && ctx->device_ordinal < 64)
            device_context_usage[ctx->device_ordinal].process_vram_bytes.store(SIZE_MAX);
        return;
    }
    auto& usage = *ledger.usage;
    std::lock_guard<std::mutex> device_lock(usage.mu);
    // A later process total cannot identify allocations made before this open.
    if (!usage.baseline_known) {
        usage.process_vram_bytes.store(SIZE_MAX);
        return;
    }
    size_t measured = SIZE_MAX;
    const size_t now = process_overhead(ctx->device_ordinal, ctx->nvml_dev, ledger.processes,
                                        ctx->wddm_adapter, released && usage.ledgers.size() == 1,
                                        &measured);
    usage.process_vram_bytes.store(measured);
    if (now == SIZE_MAX) return;
    usage.growth = now > usage.primary ? now - usage.primary : 0;
    const size_t others = usage.charged - ledger.context_overhead_bytes.load();
    const size_t accounted = usage.baseline + others;
    const size_t charge = now > accounted ? now - accounted : 0;
    usage.charged = others + charge;
    ledger.set_context_charge(charge);
}

static thread_local CUcontext g_tls_bound_ctx = nullptr;

static inline void bind_ctx(DkCudaContext* ctx) {
    if (ctx && g_tls_bound_ctx != ctx->cu_ctx) {
        cudaSetDevice(ctx->device_ordinal);
        cuCtxSetCurrent(ctx->cu_ctx);
        g_tls_bound_ctx = ctx->cu_ctx;
    }
}

extern "C" {

bool dk_stage_reserve(size_t bytes);
void dk_stage_return(size_t bytes);
static std::mutex staging_mu;
static std::vector<DkCudaContext*> staging_contexts;

static void register_staging(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lock(staging_mu);
    staging_contexts.push_back(ctx);
}

static bool free_stage_slot(DkCudaContext* ctx, int slot) {
    if (cudaFreeHost(ctx->stage_ring_buf[slot]) != cudaSuccess) return false;
    ctx->stage_ring_buf[slot] = nullptr;
    ctx->stage_ring_slot_used[slot] = false;
    g_pinned_host_bytes.fetch_sub(ctx->stage_ring_chunk_bytes, std::memory_order_relaxed);
    dk_stage_return(ctx->stage_ring_chunk_bytes);
    return true;
}

size_t dk_cuda_trim_staging(size_t bytes) {
    // A transfer can outlive the lock that queued it. Never wait on work
    // that might itself be asking the host pool for memory.
    std::lock_guard<std::mutex> lock(staging_mu);
    CUcontext previous = nullptr;
    if (staging_contexts.empty() || cuCtxGetCurrent(&previous) != CUDA_SUCCESS) return 0;
    size_t freed = 0;
    for (auto* ctx : staging_contexts) {
        std::unique_lock<std::mutex> ring(ctx->stage_ring_mu, std::try_to_lock);
        if (!ring || cuCtxSetCurrent(ctx->cu_ctx) != CUDA_SUCCESS) continue;
        for (int s = DkCudaContext::STAGE_RING_SLOTS - 1; s >= 0 && freed < bytes; --s) {
            if (ctx->stage_ring_buf[s] && cudaEventQuery(ctx->stage_ring_ev[s]) == cudaSuccess &&
                free_stage_slot(ctx, s)) {
                freed += ctx->stage_ring_chunk_bytes;
            }
        }
        if (freed >= bytes) break;
    }
    if (cuCtxSetCurrent(previous) != CUDA_SUCCESS) g_tls_bound_ctx = nullptr;
    return freed;
}

// Whether the driver's library is in this process, so that it can be asked what context a
// thread is in. Asking does not load it: on a system without the driver nothing is loaded
// for the question, and no thread is in a context there.
static bool driver_in_process() {
#ifdef _WIN32
    return GetModuleHandleA("nvcuda.dll") != nullptr;
#else
    return true;
#endif
}

// What the calling thread is bound to on the device: the driver context it is in, null
// for none, and the context this layer last bound it to. A caller that lends its thread to
// others, who bind it to contexts of their own, reads this first and gives it to
// dk_cuda_restore_thread_binding when they are done.
//
// The context is the driver's word, whoever made it: a thread may be in one that another
// library made, before this layer has made any. Returns whether the driver said. When it
// did not, what the thread is in is not known, which is not the same as none, and there is
// nothing to put back.
int dk_cuda_thread_binding(void** out_current, void** out_bound) {
    CUcontext current = nullptr;
    const bool read = driver_in_process() && cuCtxGetCurrent(&current) == CUDA_SUCCESS;
    *out_current = read ? current : nullptr;
    *out_bound = g_tls_bound_ctx;
    return read ? 1 : 0;
}

// Puts the calling thread back in the driver context dk_cuda_thread_binding read, or in
// none when it read none. Nothing is done for a thread nobody has bound since, nor when
// the driver does not say what the thread is in now. Otherwise the thread's next call that
// binds a context binds it anew: a context of this layer that went meanwhile, as the last
// on its device, may have taken the device's driver context along. A thread whose own
// context went that way is left in none.
void dk_cuda_restore_thread_binding(void* current, void* bound) {
    CUcontext was = static_cast<CUcontext>(current), now = nullptr;
    if (cuCtxGetCurrent(&now) != CUDA_SUCCESS) return;
    if (now == was && g_tls_bound_ctx == static_cast<CUcontext>(bound)) return;
    if (now != was && cuCtxSetCurrent(was) != CUDA_SUCCESS) cuCtxSetCurrent(nullptr);
    g_tls_bound_ctx = nullptr;
}

int dk_vmm_alloc(DkCudaContext* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle);
int dk_vmm_free(DkCudaContext* ctx, void* ptr, size_t mapped_bytes, uint64_t handle);
int dk_vmm_range_reserve(DkCudaContext* ctx, size_t bytes, void** out_ptr);
int dk_vmm_range_free(DkCudaContext* ctx, void* ptr, size_t bytes);
int dk_vmm_page_map(DkCudaContext* ctx, void* ptr, size_t bytes, uint64_t* inout_handle);
int dk_vmm_page_unmap(DkCudaContext* ctx, void* ptr, size_t bytes, uint64_t handle, int release);
size_t dk_cuda_allocated_bytes(DkCudaContext* ctx);
size_t dk_cuda_budget_bytes(DkCudaContext* ctx);
void dk_cuda_destroy(DkCudaContext* ctx);
int dk_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream);
int dk_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream);

int dk_cuda_device_count() {
    if (cuInit(0) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0;
    return count;
}

int dk_cuda_can_access_peer(int source, int target) {
    CUdevice src, dst;
    int access = 0;
    return cuInit(0) == CUDA_SUCCESS && cuDeviceGet(&src, source) == CUDA_SUCCESS &&
           cuDeviceGet(&dst, target) == CUDA_SUCCESS &&
           cuDeviceCanAccessPeer(&access, src, dst) == CUDA_SUCCESS && access;
}

void dk_cuda_bind_thread(DkCudaContext* ctx) {
    bind_ctx(ctx);
}

void dk_cuda_bind_ordinal(int device_ordinal) {
    if (device_ordinal >= 0) {
        int cur = -1;
        if (cudaGetDevice(&cur) != cudaSuccess || cur != device_ordinal) {
            if (cudaSetDevice(device_ordinal) == cudaSuccess) {
                g_tls_bound_ctx = nullptr;
            }
        }
    }
}

int dk_cuda_device_ordinal(DkCudaContext* ctx) {
    return ctx ? ctx->device_ordinal : 0;
}

int dk_cuda_device_uuid(DkCudaContext* ctx, uint8_t* out) {
    memcpy(out, ctx->uuid.bytes, sizeof(ctx->uuid.bytes));
    return 0;
}

size_t dk_cuda_context_bytes(DkCudaContext* ctx, int growth_only) {
    auto* usage = ctx->ledger->usage;
    if (!usage) return 0;
    std::lock_guard<std::mutex> lock(usage->mu);
    return growth_only ? usage->growth : usage->charged;
}

size_t dk_cuda_process_vram_bytes(int ordinal) {
    if (ordinal < 0 || ordinal >= 64) return SIZE_MAX;
    return device_context_usage[ordinal].process_vram_bytes.load();
}

size_t dk_cuda_idle_context_bytes(int ordinal) {
    if (ordinal < 0 || ordinal >= 64) return 0;
    auto& usage = device_context_usage[ordinal];
    std::lock_guard<std::mutex> lock(usage.mu);
    return usage.ledgers.empty() ? usage.retained : 0;
}

static void load_plan_kernels(DkCudaContext* ctx);

int dk_cuda_init_device(int device_ordinal, size_t budget_bytes, DkCudaContext** out_ctx) {
    if (!out_ctx || device_ordinal < 0) return -1;

    if (cuInit(0) != CUDA_SUCCESS) return -2;
    int dev_count = 0;
    if (cuDeviceGetCount(&dev_count) != CUDA_SUCCESS || device_ordinal >= dev_count) return -3;
    CUdevice cu_dev = 0;
    if (cuDeviceGet(&cu_dev, device_ordinal) != CUDA_SUCCESS) return -4;

    // Measure the baseline before creating the context. CUDA ordinals and
    // NVML indices can name different cards even without CUDA_VISIBLE_DEVICES.
    CUuuid uuid{};
    const bool has_uuid = cuDeviceGetUuid(&uuid, cu_dev) == CUDA_SUCCESS;
#ifdef _WIN32
    void* nvml_lib = reinterpret_cast<void*>(LoadLibraryA("nvml.dll"));
#else
    void* nvml_lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
    void* nvml_dev = nullptr;
    NvmlGetMemFn nvml_get_mem = nullptr;
    bool initialized = false;
    size_t nvml_base = 0;
    if (nvml_lib) {
        auto fn_init = reinterpret_cast<NvmlInitFn>(load_dyn_symbol(nvml_lib, "nvmlInit_v2"));
        auto fn_pci = reinterpret_cast<NvmlGetByPciFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetHandleByPciBusId_v2"));
        auto fn_uuid = reinterpret_cast<NvmlGetByUuidFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetHandleByUUID"));
        nvml_get_mem = reinterpret_cast<NvmlGetMemFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetMemoryInfo"));
        if (fn_init && nvml_get_mem && fn_init() == 0) {
            initialized = true;
            char pci_bus_id[64] = {0};
            if (fn_pci && cuDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), cu_dev) == CUDA_SUCCESS) {
                if (fn_pci(pci_bus_id, &nvml_dev) != 0) nvml_dev = nullptr;
            }
            if (!nvml_dev && has_uuid && fn_uuid) {
                char id[41] = "GPU-";
                size_t pos = 4;
                for (int i = 0; i < 16; ++i) {
                    if (i == 4 || i == 6 || i == 8 || i == 10) id[pos++] = '-';
                    snprintf(id + pos, 3, "%02x", (unsigned char)uuid.bytes[i]);
                    pos += 2;
                }
                if (fn_uuid(id, &nvml_dev) != 0) nvml_dev = nullptr;
            }
            if (nvml_dev) {
                NvmlMemInfo info{};
                if (nvml_get_mem(nvml_dev, &info) == 0) {
                    nvml_base = (size_t)info.used;
                }
            }
        }
    }

    // Card-wide usage includes other processes starting at the same time. Only charge
    // the growth of this process; global free memory still limits physical allocations.
    auto processes = nvml_dev ? reinterpret_cast<NvmlProcessesFn>(
        load_dyn_symbol(nvml_lib, "nvmlDeviceGetComputeRunningProcesses_v3")) : nullptr;
    if (nvml_dev && !processes) {
        processes = reinterpret_cast<NvmlProcessesFn>(
            load_dyn_symbol(nvml_lib, "nvmlDeviceGetComputeRunningProcesses_v2"));
    }
    std::shared_ptr<void> nvml_owner(nvml_lib, [initialized](void* lib) {
        if (!lib) return;
        if (initialized) {
            auto shutdown = reinterpret_cast<NvmlInitFn>(load_dyn_symbol(lib, "nvmlShutdown"));
            if (shutdown) shutdown();
        }
#ifdef _WIN32
        FreeLibrary(reinterpret_cast<HMODULE>(lib));
#else
        dlclose(lib);
#endif
    });
    int tcc = 0, mode = 0;
    cuDeviceGetAttribute(&tcc, CU_DEVICE_ATTRIBUTE_TCC_DRIVER, cu_dev);
    const uint32_t adapter = tcc ? 0 : open_wddm_adapter_for_cuda_dev(cu_dev, &mode);
    const size_t process_base = process_overhead(device_ordinal, nvml_dev, processes, adapter, true);
    CUcontext cu_ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev) != CUDA_SUCCESS || !cu_ctx) {
        close_wddm_adapter(adapter);
        return -5;
    }
    // Measure the primary context before the runtime loads its modules.
    const size_t primary = process_overhead(device_ordinal, nvml_dev, processes, adapter, false);
    if (cudaSetDevice(device_ordinal) != cudaSuccess) {
        close_wddm_adapter(adapter);
        cuDevicePrimaryCtxRelease(cu_dev);
        return -3;
    }
    cuCtxSetCurrent(cu_ctx);
    g_tls_bound_ctx = cu_ctx;

    std::unique_ptr<DkCudaContext, decltype(&dk_cuda_destroy)> owner(new DkCudaContext{}, dk_cuda_destroy);
    auto* ctx = owner.get();
    ctx->device_ordinal = device_ordinal;
    int cc_maj = 0, cc_min = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device_ordinal);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device_ordinal);
    ctx->sm_arch = cc_maj * 10 + cc_min;
    ctx->cu_dev = cu_dev;
    ctx->cu_ctx = cu_ctx;
    ctx->uuid = has_uuid ? uuid : CUuuid{};
    ctx->nvml_lib = std::move(nvml_owner);
    ctx->nvml_dev = nvml_dev;
    ctx->nvml_get_mem = nvml_get_mem;
    ctx->nvml_baseline_used = nvml_base;
    ctx->lt_workspace = nullptr;
    ctx->lt_workspace_bytes = (budget_bytes >= (4ULL << 30)) ? (64ULL << 20) : (32ULL << 20);
    ctx->lt_workspace_mapped = 0;
    ctx->lt_workspace_handle = 0;
    ctx->wddm_mode = mode;
    ctx->wddm_adapter = adapter;
    ctx->nonlocal_baseline_bytes = 0;
    ctx->wddm_headroom_bytes = configured_wddm_headroom_bytes();
    ctx->is_integrated = 0;
    ctx->is_tcc = tcc;
    ctx->vmm_supported = 1;
    for (int s = 0; s < DkCudaContext::STAGE_RING_SLOTS; ++s) {
        ctx->stage_ring_buf[s] = nullptr;
        ctx->stage_ring_ev[s] = nullptr;
        ctx->stage_ring_slot_used[s] = false;
    }
    ctx->stage_ring_cursor = 0;
    ctx->stage_ring_chunk_bytes = 32ULL << 20;

    {
        int attr_val = 0;
        if (cuDeviceGetAttribute(&attr_val, CU_DEVICE_ATTRIBUTE_INTEGRATED, cu_dev) == CUDA_SUCCESS) {
            ctx->is_integrated = (attr_val != 0) ? 1 : 0;
        }
        attr_val = 1;
        if (cuDeviceGetAttribute(&attr_val, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) == CUDA_SUCCESS) {
            ctx->vmm_supported = (attr_val != 0) ? 1 : 0;
        }
    }

    if (ctx->is_tcc == 0) {
        if (ctx->wddm_adapter != 0) {
            DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
            if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
                ctx->nonlocal_baseline_bytes = (size_t)nonloc.CurrentUsage;
                if (nonloc.Budget > 0) {
                    g_wddm_nonlocal_budget_hint.store((size_t)nonloc.Budget, std::memory_order_relaxed);
                }
            }
        }
    }
    if (ctx->is_integrated != 0) {
        size_t ram_safe = query_integrated_ram_safe_avail_bytes();
        if (ram_safe > 0 && ram_safe < budget_bytes) {
            budget_bytes = ram_safe;
        }
    }

    if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) return -6;
    if (cudaStreamCreateWithFlags(&ctx->dma_stream, cudaStreamNonBlocking) != cudaSuccess) return -7;
    if (!get_lt_api().create || get_lt_api().create(&ctx->lt_handle) != CUBLAS_STATUS_SUCCESS) return -8;
    load_plan_kernels(ctx);
    ctx->tune_start = nullptr;
    ctx->tune_stop = nullptr;
    // cuBLASLt plans use heuristic 0 by default, so a given GPU, library and shape always run the
    // same kernel and the same seed gives the same output. Timing the heuristic candidates on each
    // cold start (DK_ENABLE_LT_AUTOTUNE=1) can pick a different split-K or tile variant from run to
    // run under clock jitter. DK_DISABLE_LT_AUTOTUNE=1 still forces it off.
    const char* en_tune = getenv("DK_ENABLE_LT_AUTOTUNE");
    const char* dis_tune = getenv("DK_DISABLE_LT_AUTOTUNE");
    ctx->autotune_enabled = (en_tune && strcmp(en_tune, "1") == 0) && !(dis_tune && strcmp(dis_tune, "1") == 0);
    if (ctx->autotune_enabled) {
        if (cudaEventCreate(&ctx->tune_start) != cudaSuccess || cudaEventCreate(&ctx->tune_stop) != cudaSuccess) {
            ctx->autotune_enabled = false;
        }
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = (int)cu_dev;
    size_t gran = 2ULL << 20;
    if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) == CUDA_SUCCESS && gran > 0) {
        ctx->vmm_granularity = gran;
    } else {
        ctx->vmm_granularity = 2ULL << 20;
    }

    ctx->ledger = std::shared_ptr<DkDeviceLedger>(new DkDeviceLedger, release_ledger);
    ctx->ledger->budget_bytes = budget_bytes;
    if (device_ordinal < 64) {
        auto& usage = device_context_usage[device_ordinal];
        std::lock_guard<std::mutex> lock(usage.mu);
        if (usage.ledgers.empty()) {
            // Carry the last charge into the first live budget even if the probe failed.
            usage.baseline_known = process_base != SIZE_MAX;
            if (usage.baseline_known) {
                const size_t delta = process_base > usage.baseline ? process_base - usage.baseline : 0;
                usage.retained = std::min(delta, usage.retained);
                usage.baseline = process_base - usage.retained;
            }
            usage.charged = usage.retained;
            ctx->ledger->set_context_charge(usage.charged);
            usage.primary = primary;
            usage.growth = 0;
        }
        usage.ledgers.push_back(ctx->ledger.get());
        ctx->ledger->usage = &usage;
    }
    if (process_base == SIZE_MAX) {
        fprintf(stderr, "[dinkster-hal] CUDA device %d: per-process VRAM usage unavailable; "
            "the budget covers managed pages and the last known context charge. CUDA usage can exceed it.\n",
            device_ordinal);
    }
    ctx->ledger->processes = processes;
    refresh_context_charge(ctx);
    ctx->ledger->nonlocal_init_baseline_bytes = ctx->nonlocal_baseline_bytes;
    ctx->ledger->nonlocal_baseline_bytes.store(ctx->nonlocal_baseline_bytes, std::memory_order_relaxed);

    if (dk_cuda_allocated_bytes(ctx) > ctx->ledger->budget_bytes) {
        return -10;
    }

    // The cuBLASLt workspace of `lt_workspace_bytes` is allocated by the caller from the
    // device's memory pool and handed over with `dk_cuda_set_lt_workspace`.

    register_staging(ctx);
    *out_ctx = owner.release();
    return 0;
}

int dk_cuda_clone_lane(DkCudaContext* parent, DkCudaContext** out_ctx) {
    if (!parent || !out_ctx) return -1;
    bind_ctx(parent);
    CUcontext cu_ctx = nullptr;
    if (cuDevicePrimaryCtxRetain(&cu_ctx, parent->cu_dev) != CUDA_SUCCESS || !cu_ctx) return -5;
    cuCtxSetCurrent(cu_ctx);
    g_tls_bound_ctx = cu_ctx;

    std::unique_ptr<DkCudaContext, decltype(&dk_cuda_destroy)> owner(new DkCudaContext{}, dk_cuda_destroy);
    auto* ctx = owner.get();
    ctx->device_ordinal = parent->device_ordinal;
    ctx->sm_arch = parent->sm_arch;
    ctx->cu_dev = parent->cu_dev;
    ctx->cu_ctx = cu_ctx;
    ctx->compute_stream = nullptr;
    ctx->dma_stream = nullptr;
    ctx->lt_handle = nullptr;
    ctx->lt_workspace = nullptr;
    ctx->lt_workspace_bytes = parent->lt_workspace_bytes;
    ctx->lt_workspace_mapped = 0;
    ctx->lt_workspace_handle = 0;
    ctx->tune_start = nullptr;
    ctx->tune_stop = nullptr;
    ctx->autotune_enabled = false;
    ctx->vmm_granularity = parent->vmm_granularity;
    ctx->ledger = parent->ledger;
    ctx->uuid = parent->uuid;
    ctx->nvml_lib = parent->nvml_lib;
    ctx->nvml_dev = parent->nvml_dev;
    ctx->nvml_get_mem = parent->nvml_get_mem;
    ctx->nvml_baseline_used = parent->nvml_baseline_used;
    ctx->wddm_mode = parent->wddm_mode;
    ctx->wddm_adapter = (parent->is_tcc == 0)
        ? open_wddm_adapter_for_cuda_dev(parent->cu_dev, &ctx->wddm_mode)
        : 0;
    ctx->nonlocal_baseline_bytes = parent->nonlocal_baseline_bytes;
    ctx->wddm_headroom_bytes = parent->wddm_headroom_bytes;
    ctx->is_integrated = parent->is_integrated;
    ctx->is_tcc = parent->is_tcc;
    ctx->vmm_supported = parent->vmm_supported;
    for (int s = 0; s < DkCudaContext::STAGE_RING_SLOTS; ++s) {
        ctx->stage_ring_buf[s] = nullptr;
        ctx->stage_ring_ev[s] = nullptr;
        ctx->stage_ring_slot_used[s] = false;
    }
    ctx->stage_ring_cursor = 0;
    ctx->stage_ring_chunk_bytes = parent->stage_ring_chunk_bytes;

    if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) return -6;
    if (cudaStreamCreateWithFlags(&ctx->dma_stream, cudaStreamNonBlocking) != cudaSuccess) return -7;
    if (!get_lt_api().create || get_lt_api().create(&ctx->lt_handle) != CUBLAS_STATUS_SUCCESS) return -8;
    register_staging(ctx);
    *out_ctx = owner.release();
    return 0;
}

int dk_cuda_init(size_t budget_bytes, DkCudaContext** out_ctx) {
    return dk_cuda_init_device(0, budget_bytes, out_ctx);
}

void dk_cuda_destroy(DkCudaContext* ctx) {
    if (!ctx) return;
    {
        std::lock_guard<std::mutex> lock(staging_mu);
        auto it = std::find(staging_contexts.begin(), staging_contexts.end(), ctx);
        if (it != staging_contexts.end()) staging_contexts.erase(it);
    }
    bind_ctx(ctx);
    if (ctx->compute_stream) cudaStreamSynchronize(ctx->compute_stream);
    if (ctx->dma_stream) cudaStreamSynchronize(ctx->dma_stream);
    const LtApi& lt = get_lt_api();
    for (auto& kv : ctx->plans) {
        if (kv.second.op_desc) lt.desc_destroy(kv.second.op_desc);
        if (kv.second.a_desc) lt.layout_destroy(kv.second.a_desc);
        if (kv.second.b_desc) lt.layout_destroy(kv.second.b_desc);
        if (kv.second.c_desc) lt.layout_destroy(kv.second.c_desc);
    }
    if (ctx->tune_start) cudaEventDestroy(ctx->tune_start);
    if (ctx->tune_stop) cudaEventDestroy(ctx->tune_stop);
    for (int s = 0; s < DkCudaContext::STAGE_RING_SLOTS; ++s) {
        if (ctx->stage_ring_ev[s]) cudaEventDestroy(ctx->stage_ring_ev[s]);
        if (ctx->stage_ring_buf[s]) free_stage_slot(ctx, s);
    }
    if (ctx->lt_workspace) {
        dk_vmm_free(ctx, ctx->lt_workspace, ctx->lt_workspace_mapped, ctx->lt_workspace_handle);
    }
    if (ctx->lt_handle) lt.destroy(ctx->lt_handle);
    if (ctx->compute_stream) cudaStreamDestroy(ctx->compute_stream);
    if (ctx->dma_stream) cudaStreamDestroy(ctx->dma_stream);
    if (g_tls_bound_ctx == ctx->cu_ctx) g_tls_bound_ctx = nullptr;
    cuDevicePrimaryCtxRelease(ctx->cu_dev);
    if (ctx->ledger) refresh_context_charge(ctx, ctx->ledger.use_count() == 1);
    close_wddm_adapter(ctx->wddm_adapter);
    delete ctx;
}

size_t dk_cuda_nvml_delta_bytes(DkCudaContext* ctx) {
    if (!ctx || !ctx->nvml_dev || !ctx->nvml_get_mem) return ctx ? dk_cuda_allocated_bytes(ctx) : 0;
    NvmlMemInfo info{};
    if (ctx->nvml_get_mem(ctx->nvml_dev, &info) != 0) return dk_cuda_allocated_bytes(ctx);
    return (info.used > ctx->nvml_baseline_used) ? (size_t)(info.used - ctx->nvml_baseline_used) : 0;
}

static size_t query_raw_phys_free_and_total_bytes(DkCudaContext* ctx, size_t* out_total) {
    size_t raw_free = SIZE_MAX;
    size_t best_total = 0;
    size_t cuda_free = 0, cuda_total = 0;
    if (cudaMemGetInfo(&cuda_free, &cuda_total) == cudaSuccess) {
        if (cuda_free < raw_free) raw_free = cuda_free;
        if (cuda_total > best_total) best_total = cuda_total;
    }
    if (ctx && ctx->nvml_dev && ctx->nvml_get_mem) {
        NvmlMemInfo nvml_info{};
        if (ctx->nvml_get_mem(ctx->nvml_dev, &nvml_info) == 0 && nvml_info.total > 0) {
            if ((size_t)nvml_info.free < raw_free) raw_free = (size_t)nvml_info.free;
            best_total = (size_t)nvml_info.total;
        }
    }
    if (out_total) *out_total = best_total;
    return raw_free;
}

static size_t query_raw_phys_free_bytes(DkCudaContext* ctx) {
    return query_raw_phys_free_and_total_bytes(ctx, nullptr);
}

static size_t observe_ctx_wddm_spill_bytes(
    DkCudaContext* ctx,
    const DkD3dkmtQueryVideoMemoryInfo& loc,
    const DkD3dkmtQueryVideoMemoryInfo& nonloc,
    size_t raw_phys_free,
    bool* out_counted = nullptr
) {
    if (out_counted) *out_counted = false;
#ifdef _WIN32
    // CurrentUsage reports the requested segment even after VidMm moves
    // device pages to system memory. Demoted excludes intentional host pins.
    static auto query = reinterpret_cast<decltype(&D3DKMTQueryStatistics)>(
        load_dyn_symbol(get_wddm_api().lib, "D3DKMTQueryStatistics"));
    D3DKMT_QUERYSTATISTICS stats{};
    unsigned int mask = 0;
    if (query && cuDeviceGetLuid(reinterpret_cast<char*>(&stats.AdapterLuid), &mask, ctx->cu_dev) == CUDA_SUCCESS) {
        stats.Type = D3DKMT_QUERYSTATISTICS_PROCESS_SEGMENT_GROUP;
        stats.hProcess = GetCurrentProcess();
        stats.QueryProcessSegmentGroup = D3DKMT_MEMORY_SEGMENT_GROUP_LOCAL;
        if (query(&stats) == 0) {
            size_t demoted = 0;
            for (auto bytes : stats.QueryResult.ProcessSegmentGroupInformation.Demoted) demoted += bytes;
            if (out_counted) *out_counted = true;
            return demoted;
        }
    }
#endif
    size_t init_base = ctx->ledger
        ? ctx->ledger->nonlocal_init_baseline_bytes
        : ctx->nonlocal_baseline_bytes;
    size_t base = ctx->ledger
        ? ctx->ledger->nonlocal_baseline_bytes.load(std::memory_order_relaxed)
        : ctx->nonlocal_baseline_bytes;
    size_t pinned = g_pinned_host_bytes.load(std::memory_order_relaxed);
    size_t pinned_aligned = (pinned + ((2ULL << 20) - 1)) & ~((2ULL << 20) - 1);
    size_t raw_nl = (size_t)nonloc.CurrentUsage;
    size_t unpinned_nl = (raw_nl > pinned_aligned) ? (raw_nl - pinned_aligned) : 0;

    // When physical Local VRAM has >= 768 MiB free, this process is >= 512 MiB below its
    // D3DKMT Local.Budget, and Local.CurrentUsage covers all mapped Dinkster VMM pages
    // (vmm_mapped), Windows VidMm has zero involuntary Local -> NonLocal eviction of our
    // VMM handles; any non-Dinkster NonLocal usage belongs to external host-pinned buffers
    // sharing the process (e.g. PyTorch pin_memory or comfy_aimdo staged host weights).
    // Track that host aperture baseline while Local VRAM is roomy and freeze it whenever
    // Local VRAM tightens or VidMm holds evicted VMM pages in NonLocal.
    size_t vmm_mapped = 0;
    if (ctx->ledger) {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        if (ctx->ledger->allocated_bytes > ctx->ledger->context_overhead_bytes) {
            vmm_mapped = ctx->ledger->allocated_bytes - ctx->ledger->context_overhead_bytes;
        }
    }
    bool loc_covers_vmm = (size_t)loc.CurrentUsage + (64ULL << 20) >= vmm_mapped;
    bool loc_roomy = (loc.Budget == 0)
        || ((size_t)loc.CurrentUsage + (512ULL << 20) < (size_t)loc.Budget);
    bool phys_roomy = (raw_phys_free != SIZE_MAX) && (raw_phys_free >= (768ULL << 20));
    if (ctx->ledger && loc_covers_vmm && loc_roomy && phys_roomy) {
        base = (unpinned_nl > init_base) ? unpinned_nl : init_base;
        ctx->ledger->nonlocal_baseline_bytes.store(base, std::memory_order_relaxed);
    }
    return compute_wddm_vram_spill_bytes(base, nonloc.CurrentUsage);
}

// Reads how the local memory of `ctx`'s adapter stands from segments already queried.
static WddmLocalReading observe_ctx_wddm_local(
    DkCudaContext* ctx,
    const DkD3dkmtQueryVideoMemoryInfo& loc,
    const DkD3dkmtQueryVideoMemoryInfo& nonloc,
    size_t raw_phys_free
) {
    bool counted = false;
    size_t spill = observe_ctx_wddm_spill_bytes(ctx, loc, nonloc, raw_phys_free, &counted);
    // Local and shared memory of an integrated adapter are the same memory.
    return WddmLocalReading{
        loc.Budget,
        loc.CurrentUsage,
        spill,
        counted && ctx->is_integrated == 0,
        device_process_our_usage_bytes(ctx),
    };
}

size_t dk_cuda_free_hw_bytes(DkCudaContext* ctx) {
    if (!ctx) return 0;
    bind_ctx(ctx);
    refresh_context_charge(ctx);
    size_t best_avail = SIZE_MAX;
    size_t raw_phys_free = SIZE_MAX;
    size_t free_b = 0;
    size_t total_b = 0;
    // WDDM can spill into host memory instead of refusing a page. Other
    // CUDA drivers report the space directly; the pool retries refused maps.
    size_t safety = ctx->wddm_mode != 0 ? ctx->wddm_headroom_bytes : 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        raw_phys_free = free_b;
        best_avail = (free_b > safety) ? (free_b - safety) : 0;
    }
    if (ctx->wddm_mode != 0 && ctx->nvml_dev && ctx->nvml_get_mem) {
        // On Windows WDDM, both `cudaMemGetInfo` and `D3DKMTQueryVideoMemoryInfo(CurrentProcess)`
        // are virtualized per-process and blind to physical VRAM consumed by external processes
        // (games, browsers, RDP/NVENC, other CUDA apps). Intersect with `nvmlDeviceGetMemoryInfo`
        // (`nvlddmkm.sys` physical FB manager) so live multi-process pressure triggers immediate
        // zero-thrash block demotion before WDDM silently pages across PCIe.
        NvmlMemInfo nvml_info{};
        if (ctx->nvml_get_mem(ctx->nvml_dev, &nvml_info) == 0 && nvml_info.total > 0) {
            size_t nvml_free = (size_t)nvml_info.free;
            if (nvml_free < raw_phys_free) raw_phys_free = nvml_free;
            size_t nvml_avail = (nvml_free > safety) ? (nvml_free - safety) : 0;
            if (nvml_avail < best_avail) best_avail = nvml_avail;
        }
    }
    if (ctx->wddm_mode != 0 && ctx->is_integrated == 0 && ctx->wddm_adapter != 0) {
        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
            WddmLocalReading local = observe_ctx_wddm_local(ctx, loc, nonloc, raw_phys_free);
            size_t wddm_avail = wddm_local_avail_bytes(local, ctx->wddm_headroom_bytes);
            if (wddm_avail < best_avail) best_avail = wddm_avail;
        }
    } else if (ctx->wddm_mode != 0 && ctx->is_integrated != 0 && ctx->wddm_adapter != 0) {
        // Unified-memory WDDM GPU (e.g. NVIDIA RTX Spark GB10 on Windows): Local + NonLocal
        // address the same physical LPDDR5x package (zero PCIe spill penalty).
        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
            uint64_t uma_budget = loc.Budget + nonloc.Budget;
            uint64_t uma_used = loc.CurrentUsage + nonloc.CurrentUsage;
            if (uma_budget > 0) {
                uint64_t used_plus_guard = uma_used + ctx->wddm_headroom_bytes;
                size_t uma_avail = (uma_budget > used_plus_guard)
                    ? (size_t)(uma_budget - used_plus_guard)
                    : 0;
                if (uma_avail < best_avail) best_avail = uma_avail;
            }
        }
    }
    if (ctx->is_integrated != 0) {
        size_t ram_avail = query_integrated_ram_safe_avail_bytes();
        if (ram_avail < best_avail) best_avail = ram_avail;
    }
    return (best_avail == SIZE_MAX) ? dk_cuda_budget_bytes(ctx) : best_avail;
}

void dk_cuda_wddm_pressure(
    DkCudaContext* ctx,
    size_t* out_local_budget,
    size_t* out_local_usage,
    size_t* out_nonlocal_usage
) {
    if (!ctx) {
        if (out_local_budget) *out_local_budget = 0;
        if (out_local_usage) *out_local_usage = 0;
        if (out_nonlocal_usage) *out_nonlocal_usage = 0;
        return;
    }
    if (ctx->wddm_mode != 0 && ctx->is_integrated == 0 && ctx->wddm_adapter != 0) {
        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
            size_t spill = observe_ctx_wddm_spill_bytes(ctx, loc, nonloc, query_raw_phys_free_bytes(ctx));
            if (out_local_budget) *out_local_budget = (size_t)loc.Budget;
            if (out_local_usage) *out_local_usage = (size_t)loc.CurrentUsage;
            if (out_nonlocal_usage) *out_nonlocal_usage = spill;
            return;
        }
    }
    if (ctx->is_integrated != 0) {
        size_t safe_ram = query_integrated_ram_safe_avail_bytes();
        size_t used = dk_cuda_allocated_bytes(ctx);
        if (out_local_budget) *out_local_budget = used + safe_ram;
        if (out_local_usage) *out_local_usage = used;
        if (out_nonlocal_usage) *out_nonlocal_usage = 0;
        return;
    }
    if (out_local_budget) *out_local_budget = dk_cuda_budget_bytes(ctx);
    if (out_local_usage) *out_local_usage = dk_cuda_nvml_delta_bytes(ctx);
    if (out_nonlocal_usage) *out_nonlocal_usage = 0;
}

// Polls physical NVML/CUDA free memory and Windows/WSL2 WDDM Local.Budget at most once per
// `DK_PRESSURE_POLL_INTERVAL_MS` (`250 ms`), computing a signed own-usage deficit:
//   deficit_wddm = (max(our_usage, loc.CurrentUsage) + safety) - loc.Budget
//   deficit_phys = safety - raw_phys_free
// Between polls, our own VMM map/unmap and reported in-process external deltas adjust the
// signed deficit deterministically (`poll_deficit_sync + (our_usage - poll_our_usage_at_check)`),
// avoiding VidMm/NVML asynchronous migration lag and eliminating unsigned-zero probe parks.
static constexpr uint64_t DK_PRESSURE_POLL_INTERVAL_MS = 250;

static void refresh_pressure_poll_if_due(DkCudaContext* ctx, bool force_refresh) {
    if (!ctx || !ctx->ledger) return;
    uint64_t now_ms = hal_monotonic_ms();
    {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        if (!force_refresh
            && ctx->ledger->poll_last_ms != 0
            && now_ms >= ctx->ledger->poll_last_ms
            && (now_ms - ctx->ledger->poll_last_ms) < DK_PRESSURE_POLL_INTERVAL_MS) {
            return;
        }
    }

    bind_ctx(ctx);
    size_t phys_total = 0;
    size_t raw_free = query_raw_phys_free_and_total_bytes(ctx, &phys_total);
    DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
    bool have_d3dkmt = false;
    if (ctx->wddm_mode != 0 && ctx->is_integrated == 0 && ctx->wddm_adapter != 0) {
        have_d3dkmt = query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc);
    }
    WddmLocalReading local{};
    if (have_d3dkmt) local = observe_ctx_wddm_local(ctx, loc, nonloc, raw_free);

    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    size_t our_usage = device_process_our_usage_bytes(ctx);
    local.ledger_usage = our_usage;
    size_t eff_proc_usage = our_usage;
    if (have_d3dkmt && (size_t)loc.CurrentUsage > eff_proc_usage) {
        eff_proc_usage = (size_t)loc.CurrentUsage;
    }

    int64_t safety = ctx->wddm_mode != 0 ? (int64_t)ctx->wddm_headroom_bytes : 0;
    int64_t def_sync = wddm_signed_deficit(have_d3dkmt ? &local : nullptr, raw_free, safety);

    size_t phys_used = (phys_total > raw_free && raw_free != SIZE_MAX)
        ? (phys_total - raw_free)
        : 0;
    size_t ext_phys_used = (phys_used > eff_proc_usage) ? (phys_used - eff_proc_usage) : 0;

    ctx->ledger->poll_last_ms = hal_monotonic_ms();
    ctx->ledger->poll_our_usage_at_check = our_usage;
    ctx->ledger->poll_deficit_sync = def_sync;
    ctx->ledger->poll_spill_bytes = wddm_spill_owed_bytes(local);
    ctx->ledger->poll_external_phys_used = ext_phys_used;
}

extern "C" void dk_cuda_invalidate_pressure_poll(DkCudaContext* ctx) {
    if (!ctx || !ctx->ledger) return;
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    ctx->ledger->poll_last_ms = 0;
}

extern "C" void dk_cuda_set_external_inproc_bytes(int device_ordinal, size_t bytes) {
    if (device_ordinal < 0 || device_ordinal >= 64) return;
    g_device_inproc_ext_bytes[device_ordinal].store(bytes, std::memory_order_relaxed);
}

extern "C" size_t dk_cuda_external_phys_used_bytes(DkCudaContext* ctx) {
    if (!ctx || !ctx->ledger || ctx->is_integrated != 0) return 0;
    refresh_pressure_poll_if_due(ctx, false);
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    return ctx->ledger->poll_external_phys_used;
}

extern "C" size_t dk_cuda_wddm_deficit_bytes(DkCudaContext* ctx, size_t min_free_headroom) {
    if (!ctx || !ctx->ledger || ctx->wddm_mode == 0 || ctx->is_integrated != 0) return 0;
    refresh_pressure_poll_if_due(ctx, false);

    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    size_t cur_our_usage = device_process_our_usage_bytes(ctx);
    int64_t delta = (int64_t)cur_our_usage - (int64_t)ctx->ledger->poll_our_usage_at_check;
    return wddm_deficit_since_reading(
        ctx->ledger->poll_deficit_sync, ctx->ledger->poll_spill_bytes, delta, min_free_headroom);
}

// Bytes holders of device memory on a discrete WDDM adapter give back at once, before more
// is mapped or run. Where the system counts what it moved to shared memory and gives the
// process a budget, that is what the process holds beyond the budget or the device at the
// configured headroom. It is owed though none of it has moved, and memory the system moved
// while the process is within both is not owed. Where the spill is an estimate or there is
// no budget, it is the spill itself.
extern "C" size_t dk_cuda_wddm_overcommit_bytes(DkCudaContext* ctx) {
    if (!ctx || !ctx->ledger) return 0;
    // Callers on every driver take the context charge to be current after this reading.
    bind_ctx(ctx);
    refresh_context_charge(ctx);
    if (ctx->wddm_mode == 0 || ctx->is_integrated != 0 || ctx->wddm_adapter == 0) return 0;
    DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
    if (!query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) return 0;
    WddmLocalReading local = observe_ctx_wddm_local(ctx, loc, nonloc, SIZE_MAX);
    // The poll's deficit follows this process's own maps and unmaps between readings.
    int64_t deficit = wddm_spill_is_in_usage(local)
        ? (int64_t)dk_cuda_wddm_deficit_bytes(ctx, 0)
        : 0;
    return wddm_overcommit_bytes(local, deficit);
}

// The discrete WDDM memory rules applied to one reading the caller gives, so that readings
// recorded on one system can be checked on any other: the local budget left, whether
// `request_bytes` more would be refused, and what holders would give back at once when the
// process has returned `returned_bytes` since the reading was taken.
extern "C" void dk_cuda_wddm_policy_probe(
    size_t local_budget,
    size_t local_usage,
    size_t spill,
    int spill_counted,
    size_t ledger_usage,
    size_t raw_phys_free,
    size_t headroom,
    size_t request_bytes,
    size_t returned_bytes,
    size_t* out_local_avail,
    int* out_refused,
    size_t* out_overcommit
) {
    WddmLocalReading local{local_budget, local_usage, spill, spill_counted != 0, ledger_usage};
    if (out_local_avail) *out_local_avail = wddm_local_avail_bytes(local, headroom);
    if (out_refused) {
        *out_refused = wddm_refuses(&local, raw_phys_free, request_bytes, headroom) ? 1 : 0;
    }
    if (out_overcommit) {
        int64_t at_reading = wddm_signed_deficit(&local, raw_phys_free, (int64_t)headroom);
        size_t deficit = wddm_deficit_since_reading(
            at_reading, wddm_spill_owed_bytes(local), -(int64_t)returned_bytes, 0);
        *out_overcommit = wddm_overcommit_bytes(local, (int64_t)deficit);
    }
}

void dk_cuda_memory_telemetry(
    DkCudaContext* ctx,
    int* out_wddm_mode,
    int* out_is_integrated,
    int* out_is_tcc,
    size_t* out_local_budget,
    size_t* out_local_usage,
    size_t* out_nonlocal_budget,
    size_t* out_nonlocal_spill,
    size_t* out_free_hw_bytes,
    size_t* out_pinned_host_bytes,
    size_t* out_pinned_quota_bytes
) {
    if (out_wddm_mode) *out_wddm_mode = ctx ? ctx->wddm_mode : get_wddm_api().mode;
    if (out_is_integrated) *out_is_integrated = ctx ? ctx->is_integrated : 0;
    if (out_is_tcc) *out_is_tcc = ctx ? ctx->is_tcc : 0;
    if (out_pinned_host_bytes) *out_pinned_host_bytes = g_pinned_host_bytes.load(std::memory_order_relaxed);
    if (out_pinned_quota_bytes) *out_pinned_quota_bytes = compute_pinned_host_quota_bytes();
    if (!ctx) {
        if (out_local_budget) *out_local_budget = 0;
        if (out_local_usage) *out_local_usage = 0;
        if (out_nonlocal_budget) *out_nonlocal_budget = 0;
        if (out_nonlocal_spill) *out_nonlocal_spill = 0;
        if (out_free_hw_bytes) *out_free_hw_bytes = 0;
        return;
    }
    if (out_free_hw_bytes) *out_free_hw_bytes = dk_cuda_free_hw_bytes(ctx);
    if (ctx->wddm_mode != 0 && ctx->is_integrated == 0 && ctx->wddm_adapter != 0) {
        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
            size_t spill = observe_ctx_wddm_spill_bytes(ctx, loc, nonloc, SIZE_MAX);
            if (out_local_budget) *out_local_budget = (size_t)loc.Budget;
            if (out_local_usage) *out_local_usage = (size_t)loc.CurrentUsage;
            if (out_nonlocal_budget) *out_nonlocal_budget = (size_t)nonloc.Budget;
            if (out_nonlocal_spill) *out_nonlocal_spill = spill;
            return;
        }
    }
    size_t lb = 0, lu = 0, nlu = 0;
    dk_cuda_wddm_pressure(ctx, &lb, &lu, &nlu);
    if (out_local_budget) *out_local_budget = lb;
    if (out_local_usage) *out_local_usage = lu;
    if (out_nonlocal_budget) *out_nonlocal_budget = 0;
    if (out_nonlocal_spill) *out_nonlocal_spill = nlu;
}

void dk_host_ram_info(
    size_t* out_total_bytes,
    size_t* out_avail_bytes,
    size_t* out_pinned_used_bytes,
    size_t* out_pinned_quota_bytes
) {
    query_os_host_ram(out_total_bytes, out_avail_bytes);
    if (out_pinned_used_bytes) *out_pinned_used_bytes = g_pinned_host_bytes.load(std::memory_order_relaxed);
    if (out_pinned_quota_bytes) *out_pinned_quota_bytes = compute_pinned_host_quota_bytes();
}

void dk_cuda_set_budget_bytes(DkCudaContext* ctx, size_t new_budget_bytes) {
    if (!ctx || new_budget_bytes == 0) return;
    refresh_context_charge(ctx);
    // A temporary WDDM contraction limits live admission, not the caller's grant.
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    ctx->ledger->budget_bytes = new_budget_bytes;
}

size_t dk_cuda_allocated_bytes(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    return ctx->ledger->allocated_bytes;
}

size_t dk_cuda_peak_bytes(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    return ctx->ledger->peak_allocated_bytes;
}

size_t dk_cuda_budget_bytes(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    return ctx->ledger->budget_bytes;
}

size_t dk_cuda_vmm_granularity(DkCudaContext* ctx) {
    return ctx->vmm_granularity;
}

void dk_cuda_reset_peak(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    ctx->ledger->peak_allocated_bytes = ctx->ledger->allocated_bytes;
}

void* dk_cuda_compute_stream(DkCudaContext* ctx) { return reinterpret_cast<void*>(ctx->compute_stream); }
void* dk_cuda_dma_stream(DkCudaContext* ctx) { return reinterpret_cast<void*>(ctx->dma_stream); }
// Sets the workspace library calls on this context use, `lt_workspace_bytes` long. The
// caller owns it and keeps it alive until the context is destroyed.
int dk_cuda_set_lt_workspace(DkCudaContext* ctx, void* ptr) {
    if (!ctx) return -1;
    ctx->lt_workspace = ptr;
    ctx->lt_workspace_mapped = 0;
    ctx->lt_workspace_handle = 0;
    return 0;
}

void* dk_cuda_lt_workspace(DkCudaContext* ctx, size_t* out_bytes) {
    if (!ctx) {
        if (out_bytes) *out_bytes = 0;
        return nullptr;
    }
    if (out_bytes) *out_bytes = ctx->lt_workspace_bytes;
    return ctx->lt_workspace;
}

// Admits `aligned` more bytes of device memory: refuses before WDDM would spill, before the
// device runs out, and past the budget, and otherwise counts the bytes as allocated.
// `out_pre_nonlocal` receives the WDDM NonLocal usage to compare with after mapping.
static int vmm_admit(
    DkCudaContext* ctx,
    size_t aligned,
    size_t* out_pre_nonlocal,
    size_t* out_pre_pinned
) {
    size_t pre_nonlocal = ctx->nonlocal_baseline_bytes;
    size_t pre_pinned = g_pinned_host_bytes.load(std::memory_order_relaxed);
    if (ctx->wddm_mode != 0 && ctx->wddm_adapter != 0) {
        // Pre-flight zero-spill admission across BOTH Native Windows and WSL2 /dev/dxg:
        // verify per-process WDDM Local.Budget AND system-wide physical free VRAM (DWM, RDP, apps).
        size_t free_b = query_raw_phys_free_bytes(ctx);
        DkD3dkmtQueryVideoMemoryInfo loc{}, nonloc{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc, &nonloc)) {
            pre_nonlocal = (size_t)nonloc.CurrentUsage;
            WddmLocalReading local = observe_ctx_wddm_local(ctx, loc, nonloc, free_b);
            if (wddm_refuses(&local, SIZE_MAX, aligned, ctx->wddm_headroom_bytes)) {
                return -105; // Prevent WDDM Shared GPU Memory spillover!
            }
        }
        if (wddm_refuses(nullptr, free_b, aligned, ctx->wddm_headroom_bytes)) {
            return -105; // Physical VRAM consumed by DWM/RDP/external process; refuse before WDDM spills!
        }
    }
    if (ctx->is_integrated != 0) {
        size_t ram_safe = query_integrated_ram_safe_avail_bytes();
        if (aligned > ram_safe) {
            return -105; // Prevent unified-memory Linux oom-killer!
        }
    }

    {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        if (ctx->ledger->allocated_bytes + aligned > ctx->ledger->budget_bytes) {
            return -100; // Hard VRAM budget exceeded!
        }
        ctx->ledger->allocated_bytes += aligned;
        if (ctx->ledger->allocated_bytes > ctx->ledger->peak_allocated_bytes) {
            ctx->ledger->peak_allocated_bytes = ctx->ledger->allocated_bytes;
        }
        note_device_vmm_add(ctx->device_ordinal, aligned);
    }
    *out_pre_nonlocal = pre_nonlocal;
    *out_pre_pinned = pre_pinned;
    return 0;
}

// Grants this device and every peer in the clique read-write access to a mapped range.
static bool vmm_set_access(DkCudaContext* ctx, CUdeviceptr dptr, size_t aligned) {
    std::vector<CUmemAccessDesc> access_list;
    {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        access_list.reserve(1 + ctx->ledger->peer_devs.size());
        CUmemAccessDesc self_acc{};
        self_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        self_acc.location.id = (int)ctx->cu_dev;
        self_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_list.push_back(self_acc);
        for (CUdevice pdev : ctx->ledger->peer_devs) {
            CUmemAccessDesc p_acc{};
            p_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            p_acc.location.id = (int)pdev;
            p_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            access_list.push_back(p_acc);
        }
    }
    if (cuMemSetAccess(dptr, aligned, access_list.data(), access_list.size()) != CUDA_SUCCESS) {
        // Fallback to owner-only access if a peer topology denied VMM peer mapping
        return cuMemSetAccess(dptr, aligned, access_list.data(), 1) == CUDA_SUCCESS;
    }
    return true;
}

// True when WDDM NonLocal usage rose by more than 4 MiB beyond any concurrent pinned-host
// growth since `pre_nonlocal`: such a rise is a spill caused by a concurrent RDP/DWM/external
// allocation.
static bool vmm_spilled(DkCudaContext* ctx, size_t pre_nonlocal, size_t pre_pinned) {
    if (ctx->wddm_mode != 0 && ctx->wddm_adapter != 0) {
        DkD3dkmtQueryVideoMemoryInfo loc_after{}, nonloc_after{};
        if (query_d3dkmt_segments(ctx->wddm_adapter, &loc_after, &nonloc_after)) {
            size_t post_pinned = g_pinned_host_bytes.load(std::memory_order_relaxed);
            size_t pinned_delta = (post_pinned > pre_pinned) ? (post_pinned - pre_pinned) : 0;
            size_t pinned_aligned = (pinned_delta + ((2ULL << 20) - 1)) & ~((2ULL << 20) - 1);
            return (size_t)nonloc_after.CurrentUsage > pre_nonlocal + pinned_aligned + (4ULL << 20);
        }
    }
    return false;
}

static void vmm_unadmit(DkCudaContext* ctx, size_t aligned) {
    note_device_vmm_sub(ctx->device_ordinal, aligned);
    std::lock_guard<std::mutex> lk(ctx->ledger->mu);
    ctx->ledger->allocated_bytes =
        ctx->ledger->allocated_bytes >= aligned ? ctx->ledger->allocated_bytes - aligned : 0;
}

int dk_vmm_alloc(DkCudaContext* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle) {
    if (!ctx) return -1;
    bind_ctx(ctx);
    if (req_bytes == 0) req_bytes = 256;
    size_t gran = ctx->vmm_granularity;
    size_t aligned = ((req_bytes + gran - 1) / gran) * gran;

    size_t pre_nonlocal = 0, pre_pinned = 0;
    int admit_rc = vmm_admit(ctx, aligned, &pre_nonlocal, &pre_pinned);
    if (admit_rc != 0) return admit_rc;

    CUdeviceptr dptr = 0;
    if (cuMemAddressReserve(&dptr, aligned, gran, 0, 0) != CUDA_SUCCESS) {
        vmm_unadmit(ctx, aligned);
        return -101;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = (int)ctx->cu_dev;

    CUmemGenericAllocationHandle handle = 0;
    if (cuMemCreate(&handle, aligned, &prop, 0) != CUDA_SUCCESS) {
        cuMemAddressFree(dptr, aligned);
        vmm_unadmit(ctx, aligned);
        return -102;
    }

    if (cuMemMap(dptr, aligned, 0, handle, 0) != CUDA_SUCCESS) {
        cuMemRelease(handle);
        cuMemAddressFree(dptr, aligned);
        vmm_unadmit(ctx, aligned);
        return -103;
    }

    if (!vmm_set_access(ctx, dptr, aligned)) {
        cuMemUnmap(dptr, aligned);
        cuMemRelease(handle);
        cuMemAddressFree(dptr, aligned);
        vmm_unadmit(ctx, aligned);
        return -104;
    }

    if (vmm_spilled(ctx, pre_nonlocal, pre_pinned)) {
        cuMemUnmap(dptr, aligned);
        cuMemRelease(handle);
        cuMemAddressFree(dptr, aligned);
        vmm_unadmit(ctx, aligned);
        return -105;
    }

    *out_ptr = reinterpret_cast<void*>(dptr);
    *out_mapped = aligned;
    *out_handle = (uint64_t)handle;
    return 0;
}

int dk_vmm_free(DkCudaContext* ctx, void* ptr, size_t mapped_bytes, uint64_t handle) {
    if (!ctx || !ptr || mapped_bytes == 0) return 0;
    bind_ctx(ctx);
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    if (cuMemUnmap(dptr, mapped_bytes) != CUDA_SUCCESS) return -1;
    if (cuMemRelease((CUmemGenericAllocationHandle)handle) != CUDA_SUCCESS) return -2;
    cuMemAddressFree(dptr, mapped_bytes);

    vmm_unadmit(ctx, mapped_bytes);
    return 0;
}

// A reserved address range that pages are mapped into and out of. No physical memory is
// held until `dk_vmm_page_map`.
int dk_vmm_range_reserve(DkCudaContext* ctx, size_t bytes, void** out_ptr) {
    if (!ctx || !out_ptr || bytes == 0 || bytes % ctx->vmm_granularity != 0) return -1;
    bind_ctx(ctx);
    CUdeviceptr dptr = 0;
    if (cuMemAddressReserve(&dptr, bytes, ctx->vmm_granularity, 0, 0) != CUDA_SUCCESS) return -101;
    *out_ptr = reinterpret_cast<void*>(dptr);
    return 0;
}

// Frees a reserved range. Every page in it must be unmapped first.
int dk_vmm_range_free(DkCudaContext* ctx, void* ptr, size_t bytes) {
    if (!ctx || !ptr || bytes == 0) return 0;
    bind_ctx(ctx);
    return cuMemAddressFree(reinterpret_cast<CUdeviceptr>(ptr), bytes) == CUDA_SUCCESS ? 0 : -1;
}

// Maps one page of `bytes` at `ptr` inside a reserved range. With `*inout_handle == 0` a new
// physical page is admitted and created, and its handle is returned; otherwise the given
// handle, which holds its memory already, is mapped. One handle backs one page: the driver
// maps a handle only whole and at offset 0.
int dk_vmm_page_map(DkCudaContext* ctx, void* ptr, size_t bytes, uint64_t* inout_handle) {
    if (!ctx || !ptr || !inout_handle || bytes == 0 || bytes % ctx->vmm_granularity != 0) return -1;
    bind_ctx(ctx);
    CUdeviceptr dptr = reinterpret_cast<CUdeviceptr>(ptr);
    bool created = false;
    size_t pre_nonlocal = ctx->nonlocal_baseline_bytes;
    size_t pre_pinned = g_pinned_host_bytes.load(std::memory_order_relaxed);
    CUmemGenericAllocationHandle handle = (CUmemGenericAllocationHandle)*inout_handle;
    if (handle == 0) {
        int admit_rc = vmm_admit(ctx, bytes, &pre_nonlocal, &pre_pinned);
        if (admit_rc != 0) return admit_rc;
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = (int)ctx->cu_dev;
        if (cuMemCreate(&handle, bytes, &prop, 0) != CUDA_SUCCESS) {
            vmm_unadmit(ctx, bytes);
            return -102;
        }
        created = true;
    }
    int rc = 0;
    if (cuMemMap(dptr, bytes, 0, handle, 0) != CUDA_SUCCESS) {
        rc = -103;
    } else if (!vmm_set_access(ctx, dptr, bytes)) {
        cuMemUnmap(dptr, bytes);
        rc = -104;
    } else if (created && vmm_spilled(ctx, pre_nonlocal, pre_pinned)) {
        cuMemUnmap(dptr, bytes);
        rc = -105;
    }
    if (rc != 0) {
        if (created) {
            cuMemRelease(handle);
            vmm_unadmit(ctx, bytes);
        }
        return rc;
    }
    *inout_handle = (uint64_t)handle;
    return 0;
}

// Unmaps the page at `ptr`. The caller makes sure no queued work still reads it. With
// `release != 0` the physical page goes back to the driver; otherwise the handle keeps its
// memory, which stays counted as allocated, and can be mapped again.
int dk_vmm_page_unmap(DkCudaContext* ctx, void* ptr, size_t bytes, uint64_t handle, int release) {
    if (!ctx || bytes == 0) return 0;
    bind_ctx(ctx);
    if (ptr && cuMemUnmap(reinterpret_cast<CUdeviceptr>(ptr), bytes) != CUDA_SUCCESS) return -1;
    if (release != 0 && handle != 0) {
        if (cuMemRelease((CUmemGenericAllocationHandle)handle) != CUDA_SUCCESS) return -2;
        vmm_unadmit(ctx, bytes);
    }
    return 0;
}


int dk_cuda_enable_p2p_clique(DkCudaContext** ctxs, int num_ctxs, int* out_all_p2p) {
    if (out_all_p2p) *out_all_p2p = (num_ctxs <= 1) ? 1 : 0;
    if (!ctxs || num_ctxs <= 0) return -1;
    if (num_ctxs == 1) return 0;

    // The ranks of a workgroup wait for each other in kernels (`dk_mgpu_system_barrier`, the
    // AllReduce kernels). When CUDA loads kernels on first use, the first launch or attribute
    // query of a kernel holds back every kernel start on its device until the kernels running
    // there end. A rank that waits in a kernel for a rank on the same device then waits forever
    // once that rank's stream reaches such a kernel, so two ranks on one device are refused
    // unless every kernel was loaded with its module. A driver without the query has no lazy
    // loading.
    CUmoduleLoadingMode loading = CU_MODULE_EAGER_LOADING;
    if (cuModuleGetLoadingMode(&loading) == CUDA_SUCCESS && loading == CU_MODULE_LAZY_LOADING) {
        for (int i = 0; i < num_ctxs; ++i) {
            for (int j = i + 1; j < num_ctxs; ++j) {
                if (ctxs[i] && ctxs[j] && ctxs[i]->cu_dev == ctxs[j]->cu_dev) return -2;
            }
        }
    }

    bool all_ok = true;
    for (int i = 0; i < num_ctxs; ++i) {
        if (!ctxs[i]) return -1;
        bind_ctx(ctxs[i]);
        std::vector<CUdevice> peers;
        for (int j = 0; j < num_ctxs; ++j) {
            if (i == j || !ctxs[j]) continue;
            if (ctxs[i]->cu_dev == ctxs[j]->cu_dev) {
                continue;
            }
            int can_access = 0;
            if (cuDeviceCanAccessPeer(&can_access, ctxs[i]->cu_dev, ctxs[j]->cu_dev) == CUDA_SUCCESS && can_access) {
                CUresult pe = cuCtxEnablePeerAccess(ctxs[j]->cu_ctx, 0);
                if (pe == CUDA_SUCCESS || pe == CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED) {
                    bool seen = false;
                    for (CUdevice existing : peers) {
                        if (existing == ctxs[j]->cu_dev) {
                            seen = true;
                            break;
                        }
                    }
                    if (!seen) {
                        peers.push_back(ctxs[j]->cu_dev);
                    }
                } else {
                    all_ok = false;
                }
            } else {
                all_ok = false;
            }
        }
        std::lock_guard<std::mutex> lk(ctxs[i]->ledger->mu);
        ctxs[i]->ledger->peer_devs = peers;
    }
    if (out_all_p2p) *out_all_p2p = all_ok ? 1 : 0;
    return 0;
}

int dk_vmm_grant_peers(DkCudaContext* ctx, void* ptr, size_t mapped_bytes) {
    if (!ctx || !ptr || mapped_bytes == 0) return 0;
    bind_ctx(ctx);
    std::vector<CUmemAccessDesc> access_list;
    {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        if (ctx->ledger->peer_devs.empty()) return 0;
        access_list.reserve(1 + ctx->ledger->peer_devs.size());
        CUmemAccessDesc self_acc{};
        self_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        self_acc.location.id = (int)ctx->cu_dev;
        self_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_list.push_back(self_acc);
        for (CUdevice pdev : ctx->ledger->peer_devs) {
            CUmemAccessDesc p_acc{};
            p_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            p_acc.location.id = (int)pdev;
            p_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            access_list.push_back(p_acc);
        }
    }
    return (cuMemSetAccess(reinterpret_cast<CUdeviceptr>(ptr), mapped_bytes, access_list.data(), access_list.size()) == CUDA_SUCCESS) ? 0 : -1;
}

int dk_memcpy_peer_async(
    void* dst, DkCudaContext* dst_ctx,
    const void* src, DkCudaContext* src_ctx,
    size_t bytes, void* stream
) {
    if (!dst_ctx || !src_ctx) return -1;
    if (bytes == 0) return 0;
    CUresult rc = cuMemcpyPeerAsync(
        reinterpret_cast<CUdeviceptr>(dst), dst_ctx->cu_ctx,
        reinterpret_cast<CUdeviceptr>(src), src_ctx->cu_ctx,
        bytes,
        reinterpret_cast<CUstream>(stream)
    );
    return (rc == CUDA_SUCCESS) ? 0 : -1;
}

int dk_ipc_open_handle(DkCudaContext* ctx, const uint8_t* handle_64, void** out_base_ptr) {
    if (!ctx || !handle_64 || !out_base_ptr) return -1;
    bind_ctx(ctx);
    cudaIpcMemHandle_t h{};
    static_assert(sizeof(cudaIpcMemHandle_t) == 64, "cudaIpcMemHandle_t must be 64 bytes");
    memcpy(&h, handle_64, 64);
    void* base = nullptr;
    cudaError_t err = cudaIpcOpenMemHandle(&base, h, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess || !base) {
        (void)cudaGetLastError();
        fprintf(stderr, "[dinkster-hal] cudaIpcOpenMemHandle failed on dev %d: %s (%s)\n",
                ctx->device_ordinal, cudaGetErrorName(err), cudaGetErrorString(err));
        return -2;
    }
    *out_base_ptr = base;
    return 0;
}

int dk_ipc_close_handle(DkCudaContext* ctx, void* base_ptr) {
    if (!ctx || !base_ptr) return 0;
    bind_ctx(ctx);
    cudaError_t err = cudaIpcCloseMemHandle(base_ptr);
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    return 0;
}

int dk_ipc_alloc_exportable(
    DkCudaContext* ctx,
    size_t req_bytes,
    void** out_ptr,
    size_t* out_aligned_bytes,
    uint8_t* out_handle_64
) {
    if (!ctx || !out_ptr || !out_aligned_bytes || !out_handle_64) return -1;
    // Legacy 64-byte cudaIpcMemHandle_t is unsupported under Windows/WSL2 WDDM (TCC only);
    // return -102 immediately without touching cudaMalloc so callers use fast DKSV binary framing.
    if (ctx->wddm_mode != 0) return -102;
    bind_ctx(ctx);
    size_t aligned = ((req_bytes > 0 ? req_bytes : 256) + 4095) & ~size_t(4095);
    {
        std::lock_guard<std::mutex> lk(ctx->ledger->mu);
        if (ctx->ledger->allocated_bytes + aligned > ctx->ledger->budget_bytes) {
            return -100;
        }
        ctx->ledger->allocated_bytes += aligned;
        if (ctx->ledger->allocated_bytes > ctx->ledger->peak_allocated_bytes) {
            ctx->ledger->peak_allocated_bytes = ctx->ledger->allocated_bytes;
        }
        note_device_vmm_add(ctx->device_ordinal, aligned);
    }
    void* dptr = nullptr;
    if (cudaMalloc(&dptr, aligned) != cudaSuccess || !dptr) {
        (void)cudaGetLastError();
        vmm_unadmit(ctx, aligned);
        return -101;
    }
    cudaIpcMemHandle_t h{};
    if (cudaIpcGetMemHandle(&h, dptr) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(dptr);
        vmm_unadmit(ctx, aligned);
        return -102;
    }
    memcpy(out_handle_64, &h, 64);
    *out_ptr = dptr;
    *out_aligned_bytes = aligned;
    return 0;
}

int dk_ipc_free_exportable(DkCudaContext* ctx, void* ptr, size_t aligned_bytes) {
    if (!ctx || !ptr || aligned_bytes == 0) return 0;
    bind_ctx(ctx);
    if (cudaFree(ptr) != cudaSuccess) return -1;
    vmm_unadmit(ctx, aligned_bytes);
    return 0;
}

int dk_host_alloc_mapped_portable(size_t bytes, void** out_host_ptr, void** out_dev_ptr) {
    if (!out_host_ptr || !out_dev_ptr) return -1;
    size_t req = (bytes > 0) ? bytes : 4096;
    void* hp = nullptr;
    if (cudaHostAlloc(&hp, req, cudaHostAllocPortable | cudaHostAllocMapped) != cudaSuccess || !hp) {
        (void)cudaGetLastError();
        return -1;
    }
    memset(hp, 0, req);
    void* dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
        cudaFreeHost(hp);
        (void)cudaGetLastError();
        return -2;
    }
    *out_host_ptr = hp;
    *out_dev_ptr = dp;
    g_pinned_host_bytes.fetch_add(req, std::memory_order_relaxed);
    return 0;
}

int dk_host_alloc_pinned(size_t bytes, void** out_ptr) {
    size_t req = (bytes > 0) ? bytes : 64;
    if (cudaHostAlloc(out_ptr, req, cudaHostAllocPortable) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    g_pinned_host_bytes.fetch_add(req, std::memory_order_relaxed);
    return 0;
}

void dk_host_free_pinned_sized(void* ptr, size_t bytes) {
    if (ptr) {
        cudaFreeHost(ptr);
        size_t req = (bytes > 0) ? bytes : 64;
        size_t prev = g_pinned_host_bytes.load(std::memory_order_relaxed);
        while (prev > 0) {
            size_t next = (prev > req) ? (prev - req) : 0;
            if (g_pinned_host_bytes.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
        }
    }
}

void dk_host_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int dk_host_alloc_huge_unpinned(size_t bytes, void** out_ptr, size_t* out_mapped) {
    const size_t huge_align = 2ULL << 20;
    size_t req = (bytes > 0) ? bytes : 4096;
    size_t mapped = (req + huge_align - 1) & ~(huge_align - 1);
#ifdef _WIN32
    void* p = VirtualAlloc(nullptr, mapped, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) return -1;
#else
    void* p = mmap(nullptr, mapped, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || !p) return -1;
#ifdef MADV_HUGEPAGE
    madvise(p, mapped, MADV_HUGEPAGE);
#endif
#endif
    *out_ptr = p;
    *out_mapped = mapped;
    return 0;
}

static bool reserve_host_pins(size_t bytes) {
    size_t quota = compute_pinned_host_quota_bytes();
    size_t used = g_pinned_host_bytes.load(std::memory_order_relaxed);
    // DMA staging and parallel packers compete for the same pages.
    do {
        if (used >= quota || bytes > quota - used) return false;
    } while (!g_pinned_host_bytes.compare_exchange_weak(
        used, used + bytes, std::memory_order_relaxed));
    return true;
}

int dk_host_register_pinned(void* ptr, size_t mapped_bytes) {
    if (!ptr || mapped_bytes == 0) return -1;
    if (!reserve_host_pins(mapped_bytes)) return -106;
    if (cudaHostRegister(ptr, mapped_bytes, cudaHostRegisterPortable) != cudaSuccess) {
        g_pinned_host_bytes.fetch_sub(mapped_bytes, std::memory_order_relaxed);
        (void)cudaGetLastError();
        return -1;
    }
    return 0;
}

int dk_cuda_host_unregister_pinned(void* ptr, size_t mapped_bytes) {
    if (!ptr || mapped_bytes == 0) return -1;
    if (cudaHostUnregister(ptr) != cudaSuccess) {
        (void)cudaGetLastError();
        return -1;
    }
    size_t prev = g_pinned_host_bytes.load(std::memory_order_relaxed);
    while (prev > 0) {
        size_t next = (prev > mapped_bytes) ? (prev - mapped_bytes) : 0;
        if (g_pinned_host_bytes.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
    }
    return 0;
}

namespace {

struct AsyncHostDecommitQueue {
    static constexpr size_t QUEUE_LIMIT_BYTES = 8ULL << 30;
    static constexpr size_t MIN_ASYNC_BYTES = 16ULL << 20;

    struct Job {
        void* ptr;
        size_t bytes;
    };

    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_space;
    std::condition_variable cv_idle;
    std::deque<Job> jobs;
    size_t queued_bytes = 0;
    size_t active_bytes = 0;
    bool worker_started = false;

    static void free_os_pages(void* ptr, size_t mapped_bytes) {
#ifdef _WIN32
        (void)mapped_bytes;
        VirtualFree(ptr, 0, MEM_RELEASE);
#else
        munmap(ptr, mapped_bytes);
#endif
    }

    void ensure_started_locked() {
        if (worker_started) return;
        worker_started = true;
        std::thread([this]() {
            std::unique_lock<std::mutex> lk(mu);
            for (;;) {
                cv_work.wait(lk, [this]() { return !jobs.empty(); });
                Job job = jobs.front();
                jobs.pop_front();
                queued_bytes -= job.bytes;
                active_bytes += job.bytes;
                cv_space.notify_all();
                lk.unlock();

                free_os_pages(job.ptr, job.bytes);

                lk.lock();
                active_bytes -= job.bytes;
                if (jobs.empty() && active_bytes == 0) {
                    cv_idle.notify_all();
                }
            }
        }).detach();
    }

    void submit(void* ptr, size_t mapped_bytes) {
        if (mapped_bytes < MIN_ASYNC_BYTES) {
            free_os_pages(ptr, mapped_bytes);
            return;
        }
        std::unique_lock<std::mutex> lk(mu);
        ensure_started_locked();
        cv_space.wait(lk, [this, mapped_bytes]() {
            return jobs.empty() || (queued_bytes + mapped_bytes <= QUEUE_LIMIT_BYTES);
        });
        jobs.push_back(Job{ptr, mapped_bytes});
        queued_bytes += mapped_bytes;
        cv_work.notify_one();
    }

    void flush() {
        std::unique_lock<std::mutex> lk(mu);
        if (!worker_started) return;
        cv_idle.wait(lk, [this]() { return jobs.empty() && active_bytes == 0; });
    }
};

static AsyncHostDecommitQueue& host_decommit_queue() {
    // Intentionally heap-allocated process-lifetime singleton so `__cxa_finalize` / `atexit`
    // never invokes `pthread_cond_destroy` on `cv_work` while the detached worker thread is
    // parked inside `cv_work.wait(...)`.
    static AsyncHostDecommitQueue* q = new AsyncHostDecommitQueue();
    return *q;
}

} // namespace

extern "C" void dk_host_decommit_flush() {
    host_decommit_queue().flush();
}

void dk_host_free_huge(void* ptr, size_t mapped_bytes, int is_registered) {
    if (!ptr || mapped_bytes == 0) return;
    if (is_registered) {
        cudaHostUnregister(ptr);
        (void)cudaGetLastError();
        size_t prev = g_pinned_host_bytes.load(std::memory_order_relaxed);
        while (prev > 0) {
            size_t next = (prev > mapped_bytes) ? (prev - mapped_bytes) : 0;
            if (g_pinned_host_bytes.compare_exchange_weak(prev, next, std::memory_order_relaxed)) break;
        }
    }
    host_decommit_queue().submit(ptr, mapped_bytes);
}

void dk_cuda_require_host_grants(DkCudaContext* ctx) {
    ctx->ledger->host_grants.store(true, std::memory_order_release);
}

static bool ensure_stage_slot(DkCudaContext* ctx, int s) {
    if (ctx->stage_ring_buf[s]) return true;
    // A worker grants the checkpoint buffer, not another copy for DMA.
    if (ctx->ledger->host_grants.load(std::memory_order_acquire)) return false;
    bind_ctx(ctx);
    if (!reserve_host_pins(ctx->stage_ring_chunk_bytes)) return false;
    if (!dk_stage_reserve(ctx->stage_ring_chunk_bytes)) {
        g_pinned_host_bytes.fetch_sub(ctx->stage_ring_chunk_bytes, std::memory_order_relaxed);
        return false;
    }
    if ((!ctx->stage_ring_ev[s] &&
         cudaEventCreateWithFlags(&ctx->stage_ring_ev[s], cudaEventDisableTiming) != cudaSuccess) ||
        cudaHostAlloc(&ctx->stage_ring_buf[s], ctx->stage_ring_chunk_bytes, cudaHostAllocPortable) != cudaSuccess) {
        dk_stage_return(ctx->stage_ring_chunk_bytes);
        g_pinned_host_bytes.fetch_sub(ctx->stage_ring_chunk_bytes, std::memory_order_relaxed);
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

// A replayable graph cannot retain a pointer into reusable host scratch.
static bool can_stage(cudaStream_t stream) {
    cudaStreamCaptureStatus status;
    return cudaStreamIsCapturing(stream, &status) == cudaSuccess && status == cudaStreamCaptureStatusNone;
}

int dk_memcpy_h2d_staged(DkCudaContext* ctx, void* dst_dev, const void* src_unpinned, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (!ctx || !dst_dev || !src_unpinned) return -1;
    std::lock_guard<std::mutex> lk(ctx->stage_ring_mu);
    cudaStream_t st = stream ? reinterpret_cast<cudaStream_t>(stream) : ctx->dma_stream;
    if (!can_stage(st)) return -5;
    if (!ensure_stage_slot(ctx, 0)) {
        // The caller can reuse pageable storage as soon as we return.
        if (dk_memcpy_h2d_async(dst_dev, src_unpinned, bytes, st) != 0) return -3;
        return cudaStreamSynchronize(st) == cudaSuccess ? 0 : -4;
    }
    const size_t chunk_cap = ctx->stage_ring_chunk_bytes;
    size_t off = 0;
    while (off < bytes) {
        size_t n = (bytes - off < chunk_cap) ? (bytes - off) : chunk_cap;
        int slot = ctx->stage_ring_cursor;
        if (!ctx->stage_ring_buf[slot]) {
            if (cudaEventQuery(ctx->stage_ring_ev[0]) == cudaSuccess || !ensure_stage_slot(ctx, slot)) {
                slot = 0;
            }
        }
        if (ctx->stage_ring_slot_used[slot]) {
            if (cudaEventSynchronize(ctx->stage_ring_ev[slot]) != cudaSuccess) return -2;
            ctx->stage_ring_slot_used[slot] = false;
        }
        memcpy(ctx->stage_ring_buf[slot], static_cast<const uint8_t*>(src_unpinned) + off, n);
        if (cudaMemcpyAsync(
                static_cast<uint8_t*>(dst_dev) + off,
                ctx->stage_ring_buf[slot],
                n,
                cudaMemcpyHostToDevice,
                st) != cudaSuccess) {
            return -3;
        }
        if (cudaEventRecord(ctx->stage_ring_ev[slot], st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -4;
        }
        ctx->stage_ring_slot_used[slot] = true;
        ctx->stage_ring_cursor = (slot + 1) % DkCudaContext::STAGE_RING_SLOTS;
        off += n;
    }
    return 0;
}

int dk_memcpy_d2h_staged(DkCudaContext* ctx, void* dst_unpinned, const void* src_dev, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    if (!ctx || !dst_unpinned || !src_dev) return -1;
    std::lock_guard<std::mutex> lk(ctx->stage_ring_mu);
    cudaStream_t st = stream ? reinterpret_cast<cudaStream_t>(stream) : ctx->dma_stream;
    if (!can_stage(st)) return -6;
    if (!ensure_stage_slot(ctx, 0) || (bytes > ctx->stage_ring_chunk_bytes && !ensure_stage_slot(ctx, 1))) {
        if (dk_memcpy_d2h_async(dst_unpinned, src_dev, bytes, st) != 0) return -2;
        return cudaStreamSynchronize(st) == cudaSuccess ? 0 : -5;
    }
    for (int s = 0; s < 2; ++s) {
        if (ctx->stage_ring_slot_used[s]) {
            if (cudaEventSynchronize(ctx->stage_ring_ev[s]) != cudaSuccess) return -1;
            ctx->stage_ring_slot_used[s] = false;
        }
    }
    const size_t chunk_cap = ctx->stage_ring_chunk_bytes;
    size_t off = 0;
    int prev_slot = -1;
    size_t prev_off = 0;
    size_t prev_n = 0;
    int slot = 0;
    while (off < bytes) {
        size_t n = (bytes - off < chunk_cap) ? (bytes - off) : chunk_cap;
        if (cudaMemcpyAsync(
                ctx->stage_ring_buf[slot],
                static_cast<const uint8_t*>(src_dev) + off,
                n,
                cudaMemcpyDeviceToHost,
                st) != cudaSuccess) {
            return -2;
        }
        if (cudaEventRecord(ctx->stage_ring_ev[slot], st) != cudaSuccess) {
            cudaStreamSynchronize(st);
            return -3;
        }
        ctx->stage_ring_slot_used[slot] = true;
        if (prev_slot >= 0) {
            if (cudaEventSynchronize(ctx->stage_ring_ev[prev_slot]) != cudaSuccess) return -4;
            ctx->stage_ring_slot_used[prev_slot] = false;
            memcpy(static_cast<uint8_t*>(dst_unpinned) + prev_off, ctx->stage_ring_buf[prev_slot], prev_n);
        }
        prev_slot = slot;
        prev_off = off;
        prev_n = n;
        off += n;
        slot ^= 1;
    }
    if (prev_slot >= 0) {
        if (cudaEventSynchronize(ctx->stage_ring_ev[prev_slot]) != cudaSuccess) return -5;
        ctx->stage_ring_slot_used[prev_slot] = false;
        memcpy(static_cast<uint8_t*>(dst_unpinned) + prev_off, ctx->stage_ring_buf[prev_slot], prev_n);
    }
    return 0;
}

int dk_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        fprintf(stderr, "[dinkster-hal] dk_memcpy_h2d_async(%zu B) failed: %s (%s)\n", bytes, cudaGetErrorName(err), cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

int dk_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream));
    if (err != cudaSuccess) {
        fprintf(stderr, "[dinkster-hal] dk_memcpy_d2h_async(%zu B) failed: %s (%s)\n", bytes, cudaGetErrorName(err), cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

__global__ static void dk_uva_stream_memcpy_kernel(uint8_t* __restrict__ dst, const uint8_t* __restrict__ src, size_t bytes) {
    size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uintptr_t misalign = (reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u;
    if (misalign == 0 && bytes >= 16) {
        size_t vec_n = bytes >> 4;
        uint4* __restrict__ d4 = reinterpret_cast<uint4*>(dst);
        const uint4* __restrict__ s4 = reinterpret_cast<const uint4*>(src);
        for (size_t i = tid; i < vec_n; i += stride) {
            d4[i] = s4[i];
        }
        size_t tail_base = vec_n << 4;
        for (size_t i = tail_base + tid; i < bytes; i += stride) {
            dst[i] = src[i];
        }
    } else {
        for (size_t i = tid; i < bytes; i += stride) {
            dst[i] = src[i];
        }
    }
}

void dk_uva_stream_memcpy_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0 || dst == src) return;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    int blocks = static_cast<int>((bytes + 4095) / 4096);
    if (blocks < 1) blocks = 1;
    if (blocks > 1024) blocks = 1024;
    dk_uva_stream_memcpy_kernel<<<blocks, 256, 0, st>>>(
        reinterpret_cast<uint8_t*>(dst),
        reinterpret_cast<const uint8_t*>(src),
        bytes
    );
}

int dk_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0 || dst == src) return 0;
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, st);
    if (err == cudaErrorInvalidValue) {
        (void)cudaGetLastError();
        dk_uva_stream_memcpy_async(dst, src, bytes, stream);
        err = cudaGetLastError();
    }
    if (err != cudaSuccess) {
        fprintf(stderr, "[dinkster-hal] dk_memcpy_d2d_async(%zu B) failed: %s (%s)\n", bytes, cudaGetErrorName(err), cudaGetErrorString(err));
        return -1;
    }
    return 0;
}

int dk_memcpy_2d_d2d_async(
    void* dst, size_t dpitch, const void* src, size_t spitch,
    size_t width_bytes, size_t height_rows, void* stream
) {
    return (cudaMemcpy2DAsync(dst, dpitch, src, spitch, width_bytes, height_rows, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess) ? 0 : -1;
}

int dk_memset_async(void* dst, int val, size_t bytes, void* stream) {
    return (cudaMemsetAsync(dst, val, bytes, reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess) ? 0 : -1;
}

int dk_stream_sync(void* stream) {
    return (cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess) ? 0 : -1;
}

int dk_event_create(void** out_ev) {
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return -1;
    *out_ev = reinterpret_cast<void*>(ev);
    return 0;
}

void dk_event_destroy(void* ev) {
    if (ev) cudaEventDestroy(reinterpret_cast<cudaEvent_t>(ev));
}

int dk_event_record(void* ev, void* stream) {
    return (cudaEventRecord(reinterpret_cast<cudaEvent_t>(ev), reinterpret_cast<cudaStream_t>(stream)) == cudaSuccess) ? 0 : -1;
}

int dk_stream_wait_event(void* stream, void* ev) {
    return (cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<cudaEvent_t>(ev), 0) == cudaSuccess) ? 0 : -1;
}

int dk_event_sync(void* ev) {
    return (cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(ev)) == cudaSuccess) ? 0 : -1;
}

int dk_event_create_on_ctx(DkCudaContext* ctx, void** out_ev) {
    if (ctx) bind_ctx(ctx);
    cudaEvent_t ev = nullptr;
    if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) return -1;
    *out_ev = reinterpret_cast<void*>(ev);
    return 0;
}

int dk_graph_begin_capture(DkCudaContext* ctx) {
    bind_ctx(ctx);
    return (cudaStreamBeginCapture(ctx->compute_stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) ? 0 : -1;
}

int dk_graph_end_capture(DkCudaContext* ctx, void** out_exec) {
    bind_ctx(ctx);
    cudaGraph_t graph = nullptr;
    if (cudaStreamEndCapture(ctx->compute_stream, &graph) != cudaSuccess || !graph) {
        (void)cudaGetLastError();
        return -1;
    }
    cudaGraphExec_t exec = nullptr;
    if (cudaGraphInstantiate(&exec, graph, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaGraphDestroy(graph);
        return -2;
    }
    cudaGraphDestroy(graph);
    *out_exec = reinterpret_cast<void*>(exec);
    return 0;
}

int dk_cuda_graph_upload(DkCudaContext* ctx, void* exec) {
    bind_ctx(ctx);
    cudaError_t err = cudaGraphUpload(reinterpret_cast<cudaGraphExec_t>(exec), ctx->compute_stream);
    if (err != cudaSuccess) (void)cudaGetLastError();
    return -static_cast<int>(err);
}

int dk_graph_launch(DkCudaContext* ctx, void* exec) {
    bind_ctx(ctx);
    // The negated CUDA error code, so the caller's message says why the launch failed.
    cudaError_t err = cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), ctx->compute_stream);
    if (err != cudaSuccess) (void)cudaGetLastError();
    return -static_cast<int>(err);
}

void dk_graph_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

static void destroy_plan_descs(CachedGemmPlan* plan) {
    const LtApi& lt = get_lt_api();
    if (plan->op_desc) lt.desc_destroy(plan->op_desc);
    if (plan->a_desc) lt.layout_destroy(plan->a_desc);
    if (plan->b_desc) lt.layout_destroy(plan->b_desc);
    if (plan->c_desc) lt.layout_destroy(plan->c_desc);
    plan->op_desc = nullptr;
    plan->a_desc = plan->b_desc = plan->c_desc = nullptr;
}

constexpr int kMaxHeur = 16;

// Whether products of this type exclude algorithms that sum the inputs in parts.
static bool sums_whole(int dtype_code) {
    return dtype_code == 9 || dtype_code == 4 || dtype_code == 6;
}

// Describes the product `key` names in `plan` and asks the library for its algorithms:
// with `in_parts`, also for those that sum the inputs in parts where the type excludes
// them. False leaves `plan` without descriptors.
static bool query_plan(
    DkCudaContext* ctx,
    const PlanKey& key,
    CachedGemmPlan* plan,
    cublasLtMatmulHeuristicResult_t* heur,
    int* returned,
    bool in_parts = false
) {
    const int64_t M = key.m, N = key.n, K = key.k;
    const int dtype_code = key.dtype_code;
    cudaDataType_t a_type, b_type, c_type, scale_type;
    cublasComputeType_t comp_type;

    if (dtype_code == 0) { // FP32 (exact IEEE-754 23-bit mantissa matching PyTorch FP32)
        a_type = b_type = c_type = scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F_PEDANTIC;
    } else if (dtype_code == 1) { // FP16
        a_type = b_type = c_type = CUDA_R_16F;
        scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 2 || dtype_code == 9) { // BF16, optionally with an unsplit dot product
        a_type = b_type = c_type = CUDA_R_16BF;
        scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 3) { // INT8 -> INT32
        a_type = b_type = CUDA_R_8I;
        c_type = scale_type = CUDA_R_32I;
        comp_type = CUBLAS_COMPUTE_32I;
    } else if (dtype_code == 4) { // FP8 E4M3 -> BF16
        a_type = b_type = CUDA_R_8F_E4M3;
        c_type = CUDA_R_16BF;
        scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 5) { // BF16 x BF16 -> FP32 Tensor Core accumulate!
        a_type = b_type = CUDA_R_16BF;
        c_type = scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 6) { // Blackwell MXFP8 (E4M3 x E4M3 with VEC32_UE8M0 block scales) -> BF16
        a_type = b_type = CUDA_R_8F_E4M3;
        c_type = CUDA_R_16BF;
        scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 8) { // FP16 x FP16 -> FP32
        a_type = b_type = CUDA_R_16F;
        c_type = scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else {
        return false;
    }

    const LtApi& lt = get_lt_api();
    if (lt.desc_create(&plan->op_desc, comp_type, scale_type) != CUBLAS_STATUS_SUCCESS) return false;
    cublasOperation_t trans_a = CUBLAS_OP_T; // B_row[N, K] viewed col-major [K, N]^T -> [N, K]
    cublasOperation_t trans_b = CUBLAS_OP_N; // A_row[M, K] viewed col-major [K, M]
    lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
    if (dtype_code == 6) {
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        if (lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS ||
            lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS) {
            destroy_plan_descs(plan);
            return false;
        }
        const void* dummy_sc = ctx->lt_workspace;
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    } else if (dtype_code == 4) {
        const void* dummy_sc = ctx->lt_workspace;
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    }

    if (key.has_bias && dtype_code != 3) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        const void* dummy_b = ctx->lt_workspace;
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &c_type, sizeof(c_type));
        lt.desc_set_attr(plan->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy_b, sizeof(dummy_b));
    }

    // Column-major C_col[N, M] = (B_col[K, N])^T @ A_col[K, M]
    if (lt.layout_create(&plan->a_desc, a_type, K, N, K) != CUBLAS_STATUS_SUCCESS ||
        lt.layout_create(&plan->b_desc, b_type, K, M, K) != CUBLAS_STATUS_SUCCESS ||
        lt.layout_create(&plan->c_desc, c_type, N, M, N) != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_descs(plan);
        return false;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    lt.pref_create(&pref);
    cublasStatus_t st = lt.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->lt_workspace_bytes, sizeof(ctx->lt_workspace_bytes));
    if (st == CUBLAS_STATUS_SUCCESS && sums_whole(dtype_code) && !in_parts) {
        // A column tile can otherwise round partial sums to BF16 or change
        // the order of FP32 additions when the available scratch space changes.
        // An FP8 or MXFP8 product can otherwise sum in parts at some row counts
        // and not at others, so a row's output would change with the rows
        // multiplied beside it.
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        st = lt.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask));
    }

    *returned = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        st = lt.get_heuristic(
            ctx->lt_handle, plan->op_desc, plan->a_desc, plan->b_desc, plan->c_desc, plan->c_desc,
            pref, kMaxHeur, heur, returned
        );
    }
    lt.pref_destroy(pref);
    if (st != CUBLAS_STATUS_SUCCESS) {
        destroy_plan_descs(plan);
        return false;
    }
    return true;
}

// CUDA loads a library's kernels into device memory when they are first used, and the first
// plan of a type is such a use. With no room for them the library returns no algorithm, with
// room for some it returns other algorithms than it does with room for all, and products
// planned then can keep failing once there is room. Planning one product of every
// type while the context is new takes that memory before anything else can, so a later plan
// returns the same algorithms whatever memory is left. The shape is one every type plans.
static void load_plan_kernels(DkCudaContext* ctx) {
    static const int dtype_codes[] = {0, 1, 2, 3, 4, 5, 6, 8, 9};
    for (int dtype_code : dtype_codes) {
        CachedGemmPlan plan{};
        cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
        int returned = 0;
        if (query_plan(ctx, PlanKey{16, 16, 16, dtype_code, 0}, &plan, heur, &returned)) {
            destroy_plan_descs(&plan);
        }
    }
}

static CachedGemmPlan* get_or_create_plan(
    DkCudaContext* ctx,
    int64_t M, int64_t N, int64_t K,
    int dtype_code, int has_bias
) {
    PlanKey key{M, N, K, dtype_code, has_bias};
    bind_ctx(ctx);
    std::lock_guard<std::mutex> lk(ctx->plans_mu);
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
        return it->second.valid ? &it->second : nullptr;
    }

    CachedGemmPlan plan{};
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
    // The algorithms the library has for the product that fit the workspace. With none,
    // `plan` is left without descriptors.
    auto candidates = [&](bool in_parts) {
        int returned = 0;
        if (!query_plan(ctx, key, &plan, heur, &returned, in_parts)) return 0;
        int n_valid = 0;
        for (int i = 0; i < returned && n_valid < kMaxHeur; ++i) {
            if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ctx->lt_workspace_bytes) {
                plan.candidates[n_valid] = heur[i].algo;
                plan.candidate_ws[n_valid] = heur[i].workspaceSize;
                ++n_valid;
            }
        }
        if (n_valid == 0) destroy_plan_descs(&plan);
        return n_valid;
    };
    int n_valid = candidates(false);
    if (n_valid == 0 && sums_whole(dtype_code)) {
        // The library has no algorithm that sums whole for some products, such as one
        // output with a bias at 8192 or more inputs on some GPUs. Those run summed in
        // parts instead of failing.
        n_valid = candidates(true);
    }
    if (n_valid == 0) return nullptr;

    plan.key = key;
    plan.algo = plan.candidates[0];
    plan.num_candidates = n_valid;
    const uint64_t mnk = (uint64_t)M * (uint64_t)N * (uint64_t)K;
    plan.autotuned = (!ctx->autotune_enabled) || (n_valid <= 1) || (M < 16) || (mnk < (64ULL * 128ULL * 128ULL));
    if (!plan.autotuned) {
        std::lock_guard<std::mutex> glk(g_autotune_mu);
        auto wit = g_autotune_winners.find(GlobalTuneKey{ctx->sm_arch, key});
        if (wit != g_autotune_winners.end() && wit->second >= 0 && wit->second < n_valid &&
            plan.candidate_ws[wit->second] <= ctx->lt_workspace_bytes) {
            plan.algo = plan.candidates[wit->second];
            plan.autotuned = true;
        }
    }
    plan.valid = true;
    auto res = ctx->plans.emplace(key, plan);
    return &res.first->second;
}

static size_t dtype_c_elem_bytes(int dtype_code) {
    if (dtype_code == 0 || dtype_code == 3 || dtype_code == 5 || dtype_code == 8) return 4;
    return 2;
}

static void maybe_autotune_plan(
    DkCudaContext* ctx,
    CachedGemmPlan* p,
    const void* alpha_ptr,
    const void* B,
    const void* A,
    const void* beta_zero_ptr,
    void* C,
    int64_t M,
    int64_t N,
    int dtype_code,
    bool c_safe_to_overwrite
) {
    if (!p || p->autotuned || !ctx->autotune_enabled || p->num_candidates <= 1) return;
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx->compute_stream, &cap_st) != cudaSuccess || cap_st != cudaStreamCaptureStatusNone) {
        return;
    }

    // Serialize cross-rank autotuning and share the winning heuristic index across identical-arch GPUs:
    // eliminates concurrent multi-GPU bus contention during micro-timing AND guarantees identical
    // floating-point Split-K reduction trees across Split-CFG (`cond` / `uncond`) and MultiDiffusion ranks!
    std::lock_guard<std::mutex> glk(g_autotune_mu);
    const GlobalTuneKey gkey{ctx->sm_arch, p->key};
    auto wit = g_autotune_winners.find(gkey);
    if (wit != g_autotune_winners.end() && wit->second >= 0 && wit->second < p->num_candidates &&
        p->candidate_ws[wit->second] <= ctx->lt_workspace_bytes) {
        p->algo = p->candidates[wit->second];
        p->autotuned = true;
        return;
    }

    void* tune_c = C;
    size_t ws_cap = ctx->lt_workspace_bytes;
    if (!c_safe_to_overwrite) {
        const size_t c_bytes = (size_t)M * (size_t)N * dtype_c_elem_bytes(dtype_code);
        const size_t half_ws = (ctx->lt_workspace_bytes / 2) & ~size_t(255);
        if (c_bytes == 0 || c_bytes > half_ws) {
            p->autotuned = true;
            return;
        }
        tune_c = static_cast<uint8_t*>(ctx->lt_workspace) + half_ws;
        ws_cap = half_ws;
    }

    const LtApi& lt = get_lt_api();
    int best_idx = 0;
    float best_ms = 1e30f;
    for (int i = 0; i < p->num_candidates; ++i) {
        if (p->candidate_ws[i] > ws_cap) continue;
        if (lt.matmul(
                ctx->lt_handle, p->op_desc,
                alpha_ptr, B, p->a_desc, A, p->b_desc,
                beta_zero_ptr, tune_c, p->c_desc, tune_c, p->c_desc,
                &p->candidates[i], ctx->lt_workspace, ws_cap, ctx->compute_stream) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cudaEventRecord(ctx->tune_start, ctx->compute_stream);
        cublasStatus_t s1 = lt.matmul(
            ctx->lt_handle, p->op_desc,
            alpha_ptr, B, p->a_desc, A, p->b_desc,
            beta_zero_ptr, tune_c, p->c_desc, tune_c, p->c_desc,
            &p->candidates[i], ctx->lt_workspace, ws_cap, ctx->compute_stream);
        cublasStatus_t s2 = lt.matmul(
            ctx->lt_handle, p->op_desc,
            alpha_ptr, B, p->a_desc, A, p->b_desc,
            beta_zero_ptr, tune_c, p->c_desc, tune_c, p->c_desc,
            &p->candidates[i], ctx->lt_workspace, ws_cap, ctx->compute_stream);
        cudaEventRecord(ctx->tune_stop, ctx->compute_stream);
        if (s1 == CUBLAS_STATUS_SUCCESS && s2 == CUBLAS_STATUS_SUCCESS &&
            cudaEventSynchronize(ctx->tune_stop) == cudaSuccess) {
            float ms = 1e30f;
            if (cudaEventElapsedTime(&ms, ctx->tune_start, ctx->tune_stop) == cudaSuccess && ms < best_ms) {
                best_ms = ms;
                best_idx = i;
            }
        }
    }
    p->algo = p->candidates[best_idx];
    p->autotuned = true;
    g_autotune_winners[gkey] = best_idx;
}

// Pre-warm plan outside CUDA graph capture if desired
int dk_gemm_prewarm(DkCudaContext* ctx, int64_t M, int64_t N, int64_t K, int dtype_code, int has_bias) {
    return get_or_create_plan(ctx, M, N, K, dtype_code, has_bias) ? 0 : -1;
}

// C[M, N] = alpha * (A[M, K] @ B[N, K]^T) + beta * C[M, N] (+ bias[N])
int dk_gemm_float(
    DkCudaContext* ctx,
    const void* A, const void* B, const void* bias, void* C,
    int64_t M, int64_t N, int64_t K,
    int dtype_code, float alpha, float beta
) {
    CachedGemmPlan* p = get_or_create_plan(ctx, M, N, K, dtype_code, bias != nullptr ? 1 : 0);
    if (!p) return -1;
    const LtApi& lt = get_lt_api();
    if (bias != nullptr) {
        lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    if (!p->autotuned) {
        float zero_f = 0.0f;
        maybe_autotune_plan(ctx, p, &alpha, B, A, &zero_f, C, M, N, dtype_code, beta == 0.0f && C != A && C != B);
    }
    cublasStatus_t st = lt.matmul(
        ctx->lt_handle, p->op_desc,
        &alpha, B, p->a_desc, A, p->b_desc,
        &beta, C, p->c_desc, C, p->c_desc,
        &p->algo, ctx->lt_workspace, ctx->lt_workspace_bytes, ctx->compute_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// The plan for `M` rows of the product of `M_plan` rows: that product's algorithm on the
// smaller shape, when the library says it runs there.
static CachedGemmPlan* get_or_create_rows_plan(
    DkCudaContext* ctx,
    int64_t M, int64_t N, int64_t K,
    int dtype_code, int has_bias, int64_t M_plan
) {
    CachedGemmPlan* whole = get_or_create_plan(ctx, M_plan, N, K, dtype_code, has_bias);
    if (!whole) return nullptr;
    const LtApi& lt = get_lt_api();
    if (!lt.algo_check) return nullptr;
    PlanKey key{M, N, K, dtype_code, has_bias, M_plan};
    std::lock_guard<std::mutex> lk(ctx->plans_mu);
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
        return it->second.valid ? &it->second : nullptr;
    }
    CachedGemmPlan plan{};
    plan.key = key;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
    int returned = 0;
    if (query_plan(ctx, key, &plan, heur, &returned)) {
        cublasLtMatmulHeuristicResult_t checked{};
        cublasLtMatmulAlgo_t algo = whole->algo;
        if (lt.algo_check(
                ctx->lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
                &algo, &checked) == CUBLAS_STATUS_SUCCESS &&
            checked.state == CUBLAS_STATUS_SUCCESS && checked.workspaceSize <= ctx->lt_workspace_bytes) {
            plan.algo = algo;
            plan.candidates[0] = algo;
            plan.candidate_ws[0] = checked.workspaceSize;
            plan.num_candidates = 1;
            plan.autotuned = true;
            plan.valid = true;
        } else {
            destroy_plan_descs(&plan);
        }
    }
    auto res = ctx->plans.emplace(key, plan);
    return res.first->second.valid ? &res.first->second : nullptr;
}

// `dk_gemm_float` for `M` rows of the product of `M_plan` rows, run with the algorithm that
// product runs with, so that the rows hold the values it writes for them. Returns -2, having
// written nothing, when that algorithm does not run the smaller shape or algorithms are
// chosen by timing. With a null `C` it computes nothing and only answers.
int dk_gemm_float_rows(
    DkCudaContext* ctx,
    const void* A, const void* B, const void* bias, void* C,
    int64_t M, int64_t N, int64_t K,
    int dtype_code, float alpha, float beta, int64_t M_plan
) {
    if (M == M_plan) {
        if (C == nullptr) return get_or_create_plan(ctx, M, N, K, dtype_code, bias != nullptr ? 1 : 0) ? 0 : -2;
        return dk_gemm_float(ctx, A, B, bias, C, M, N, K, dtype_code, alpha, beta);
    }
    if (M <= 0 || M > M_plan || ctx->autotune_enabled) return -2;
    CachedGemmPlan* p = get_or_create_rows_plan(ctx, M, N, K, dtype_code, bias != nullptr ? 1 : 0, M_plan);
    if (!p) return -2;
    if (C == nullptr) return 0; // the caller only asks whether the rows run this way
    const LtApi& lt = get_lt_api();
    if (bias != nullptr) {
        lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    cublasStatus_t st = lt.matmul(
        ctx->lt_handle, p->op_desc,
        &alpha, B, p->a_desc, A, p->b_desc,
        &beta, C, p->c_desc, C, p->c_desc,
        &p->algo, ctx->lt_workspace, ctx->lt_workspace_bytes, ctx->compute_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// C_i32[M, N] = A_i8[M, K] @ B_i8[N, K]^T
int dk_gemm_s8_s32(
    DkCudaContext* ctx,
    const int8_t* A, const int8_t* B, int32_t* C,
    int64_t M, int64_t N, int64_t K
) {
    CachedGemmPlan* p = get_or_create_plan(ctx, M, N, K, 3, 0);
    if (!p) return -1;
    const LtApi& lt = get_lt_api();
    int32_t alpha = 1;
    int32_t beta = 0;
    if (!p->autotuned) {
        maybe_autotune_plan(ctx, p, &alpha, B, A, &beta, C, M, N, 3, (const void*)C != (const void*)A && (const void*)C != (const void*)B);
    }
    cublasStatus_t st = lt.matmul(
        ctx->lt_handle, p->op_desc,
        &alpha, B, p->a_desc, A, p->b_desc,
        &beta, C, p->c_desc, C, p->c_desc,
        &p->algo, ctx->lt_workspace, ctx->lt_workspace_bytes, ctx->compute_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// C_bf16[M, N] = (A_fp8[M, K] * scale_a) @ (B_fp8[N, K] * scale_b)^T
int dk_gemm_fp8_bf16(
    DkCudaContext* ctx,
    const void* A, const void* B,
    const float* d_scale_a, const float* d_scale_b,
    const void* bias, void* C,
    int64_t M, int64_t N, int64_t K,
    float alpha, float beta
) {
    CachedGemmPlan* p = get_or_create_plan(ctx, M, N, K, 4, bias != nullptr ? 1 : 0);
    if (!p) return -1;
    const LtApi& lt = get_lt_api();
    // Note: in col-major, op A is B_weight (d_scale_b), op B is A_act (d_scale_a)
    lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b, sizeof(d_scale_b));
    lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a));
    if (bias != nullptr) {
        lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    if (!p->autotuned) {
        float zero_f = 0.0f;
        maybe_autotune_plan(ctx, p, &alpha, B, A, &zero_f, C, M, N, 4, beta == 0.0f && C != A && C != B);
    }
    cublasStatus_t st = lt.matmul(
        ctx->lt_handle, p->op_desc,
        &alpha, B, p->a_desc, A, p->b_desc,
        &beta, C, p->c_desc, C, p->c_desc,
        &p->algo, ctx->lt_workspace, ctx->lt_workspace_bytes, ctx->compute_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

// C_bf16[M, N] = MXFP8_VEC32_UE8M0(A_fp8[M, K], scale_a_swiz) @ MXFP8_VEC32_UE8M0(B_fp8[N, K], scale_b_swiz)^T
int dk_gemm_mxfp8_bf16(
    DkCudaContext* ctx,
    const void* A, const void* B,
    const void* d_scale_a_swiz, const void* d_scale_b_swiz,
    const void* bias, void* C,
    int64_t M, int64_t N, int64_t K,
    float alpha, float beta
) {
    CachedGemmPlan* p = get_or_create_plan(ctx, M, N, K, 6, bias != nullptr ? 1 : 0);
    if (!p) return -1;
    const LtApi& lt = get_lt_api();
    // In col-major C_col[N, M] = B_col[K, N]^T @ A_col[K, M]: op A is B_weight, op B is A_act!
    lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_b_swiz, sizeof(d_scale_b_swiz));
    lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a_swiz, sizeof(d_scale_a_swiz));
    if (bias != nullptr) {
        lt.desc_set_attr(p->op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bias, sizeof(bias));
    }
    if (!p->autotuned) {
        float zero_f = 0.0f;
        maybe_autotune_plan(ctx, p, &alpha, B, A, &zero_f, C, M, N, 6, beta == 0.0f && C != A && C != B);
    }
    cublasStatus_t st = lt.matmul(
        ctx->lt_handle, p->op_desc,
        &alpha, B, p->a_desc, A, p->b_desc,
        &beta, C, p->c_desc, C, p->c_desc,
        &p->algo, ctx->lt_workspace, ctx->lt_workspace_bytes, ctx->compute_stream
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : (int)st;
}

} // extern "C"
