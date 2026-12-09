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
#include <dxgi1_4.h>
#else
#include <dlfcn.h>
#include <sys/mman.h>
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <vector>
#include <mutex>

namespace {

struct PlanKey {
    int64_t m;
    int64_t n;
    int64_t k;
    int dtype_code; // 0=f32, 1=f16, 2=bf16, 3=int8_s32, 4=fp8_bf16, 5=bf16_f32
    int has_bias;
    bool operator==(const PlanKey& o) const {
        return m == o.m && n == o.n && k == o.k && dtype_code == o.dtype_code && has_bias == o.has_bias;
    }
};

struct PlanKeyHash {
    size_t operator()(const PlanKey& k) const {
        size_t h = (size_t)k.m * 1315423911ULL;
        h ^= (size_t)k.n * 2654435761ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 2246822519ULL + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= (size_t)(k.dtype_code * 31 + k.has_bias);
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
using NvmlGetByIdxFn = int (*)(unsigned int, void**);
using NvmlGetMemFn = int (*)(void*, NvmlMemInfo*);

static void* load_dyn_symbol(void* lib, const char* sym) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), sym));
#else
    return dlsym(lib, sym);
#endif
}

struct LtApi {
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
    decltype(&cublasLtMatmul) matmul = &cublasLtMatmul;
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
        if (HMODULE h = GetModuleHandleA("cublasLt64_13.dll")) {
            if (try_bind_lt_lib(reinterpret_cast<void*>(h), &api)) return;
        }
        if (HMODULE h = LoadLibraryA("cublasLt64_13.dll")) {
            if (try_bind_lt_lib(reinterpret_cast<void*>(h), &api)) return;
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

struct DkCudaContext {
    int device_ordinal;
    int sm_arch;
    CUdevice cu_dev;
    CUcontext cu_ctx;
    std::vector<CUdevice> peer_devs;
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

    size_t budget_bytes;
    size_t context_overhead_bytes;
    size_t allocated_bytes;
    size_t peak_allocated_bytes;

    void* nvml_lib;
    void* nvml_dev;
    NvmlGetMemFn nvml_get_mem;
    size_t nvml_baseline_used;

#ifdef _WIN32
    IDXGIAdapter3* dxgi_adapter3;
#endif

    std::mutex mu;
    std::unordered_map<PlanKey, CachedGemmPlan, PlanKeyHash> plans;
};

static thread_local CUcontext g_tls_bound_ctx = nullptr;

static inline void bind_ctx(DkCudaContext* ctx) {
    if (ctx && g_tls_bound_ctx != ctx->cu_ctx) {
        cudaSetDevice(ctx->device_ordinal);
        cuCtxSetCurrent(ctx->cu_ctx);
        g_tls_bound_ctx = ctx->cu_ctx;
    }
}

extern "C" {

int dk_vmm_alloc(DkCudaContext* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle);
int dk_vmm_free(DkCudaContext* ctx, void* ptr, size_t mapped_bytes, uint64_t handle);

int dk_cuda_device_count() {
    if (cuInit(0) != CUDA_SUCCESS) return 0;
    int count = 0;
    if (cuDeviceGetCount(&count) != CUDA_SUCCESS || count < 0) return 0;
    return count;
}

void dk_cuda_bind_thread(DkCudaContext* ctx) {
    bind_ctx(ctx);
}

int dk_cuda_device_ordinal(DkCudaContext* ctx) {
    return ctx ? ctx->device_ordinal : 0;
}

int dk_cuda_init_device(int device_ordinal, size_t budget_bytes, DkCudaContext** out_ctx) {
    if (!out_ctx || device_ordinal < 0) return -1;

    // Probe NVML before CUDA context touches the device so baseline_used is exact!
#ifdef _WIN32
    void* nvml_lib = reinterpret_cast<void*>(LoadLibraryA("nvml.dll"));
#else
    void* nvml_lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY | RTLD_LOCAL);
#endif
    void* nvml_dev = nullptr;
    NvmlGetMemFn nvml_get_mem = nullptr;
    size_t nvml_base = 0;
    if (nvml_lib) {
        auto fn_init = reinterpret_cast<NvmlInitFn>(load_dyn_symbol(nvml_lib, "nvmlInit_v2"));
        auto fn_uuid = reinterpret_cast<NvmlGetByUuidFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetHandleByUUID"));
        auto fn_idx = reinterpret_cast<NvmlGetByIdxFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetHandleByIndex_v2"));
        nvml_get_mem = reinterpret_cast<NvmlGetMemFn>(load_dyn_symbol(nvml_lib, "nvmlDeviceGetMemoryInfo"));
        if (fn_init && nvml_get_mem && fn_init() == 0) {
            const char* vis = getenv("CUDA_VISIBLE_DEVICES");
            if (vis && *vis) {
                // Advance to the `device_ordinal`-th comma-separated token in CUDA_VISIBLE_DEVICES
                const char* cur = vis;
                int tok_idx = 0;
                while (*cur && tok_idx < device_ordinal) {
                    const char* c = strchr(cur, ',');
                    if (!c) { cur = nullptr; break; }
                    cur = c + 1;
                    ++tok_idx;
                }
                if (cur && *cur) {
                    const char* comma = strchr(cur, ',');
                    size_t len = comma ? (size_t)(comma - cur) : strlen(cur);
                    char tok_buf[128] = {0};
                    if (len > 0 && len < sizeof(tok_buf)) {
                        memcpy(tok_buf, cur, len);
                        if (strncmp(tok_buf, "GPU-", 4) == 0 && fn_uuid) {
                            fn_uuid(tok_buf, &nvml_dev);
                        } else if (fn_idx) {
                            char* endp = nullptr;
                            long idx_val = strtol(tok_buf, &endp, 10);
                            if (endp && *endp == '\0' && idx_val >= 0) {
                                fn_idx((unsigned int)idx_val, &nvml_dev);
                            }
                        }
                    }
                }
            }
            if (!nvml_dev && fn_idx) {
                fn_idx((unsigned int)device_ordinal, &nvml_dev);
            }
            if (nvml_dev) {
                NvmlMemInfo info{};
                if (nvml_get_mem(nvml_dev, &info) == 0) {
                    nvml_base = (size_t)info.used;
                }
            }
        }
    }

    if (cuInit(0) != CUDA_SUCCESS) return -2;
    int dev_count = 0;
    if (cuDeviceGetCount(&dev_count) != CUDA_SUCCESS || device_ordinal >= dev_count) return -3;
    if (cudaSetDevice(device_ordinal) != cudaSuccess) return -3;
    cudaFree(nullptr); // force primary context initialization on `device_ordinal`

    CUdevice cu_dev = 0;
    CUcontext cu_ctx = nullptr;
    if (cuDeviceGet(&cu_dev, device_ordinal) != CUDA_SUCCESS) return -4;
    if (cuDevicePrimaryCtxRetain(&cu_ctx, cu_dev) != CUDA_SUCCESS || !cu_ctx) return -5;
    cuCtxSetCurrent(cu_ctx);
    g_tls_bound_ctx = cu_ctx;

    auto* ctx = new DkCudaContext();
    ctx->device_ordinal = device_ordinal;
    int cc_maj = 0, cc_min = 0;
    cudaDeviceGetAttribute(&cc_maj, cudaDevAttrComputeCapabilityMajor, device_ordinal);
    cudaDeviceGetAttribute(&cc_min, cudaDevAttrComputeCapabilityMinor, device_ordinal);
    ctx->sm_arch = cc_maj * 10 + cc_min;
    ctx->cu_dev = cu_dev;
    ctx->cu_ctx = cu_ctx;
    ctx->nvml_lib = nvml_lib;
    ctx->nvml_dev = nvml_dev;
    ctx->nvml_get_mem = nvml_get_mem;
    ctx->nvml_baseline_used = nvml_base;
    ctx->lt_workspace = nullptr;
    ctx->lt_workspace_bytes = (budget_bytes >= (4ULL << 30)) ? (64ULL << 20) : (32ULL << 20);
    ctx->lt_workspace_mapped = 0;
    ctx->lt_workspace_handle = 0;
#ifdef _WIN32
    ctx->dxgi_adapter3 = nullptr;
    {
        char cuda_luid[8] = {0};
        unsigned int node_mask = 0;
        if (cuDeviceGetLuid(cuda_luid, &node_mask, cu_dev) == CUDA_SUCCESS) {
            IDXGIFactory1* factory = nullptr;
            if (SUCCEEDED(CreateDXGIFactory1(__uuidof(IDXGIFactory1), reinterpret_cast<void**>(&factory))) && factory) {
                IDXGIAdapter1* adapter1 = nullptr;
                for (UINT idx = 0; factory->EnumAdapters1(idx, &adapter1) != DXGI_ERROR_NOT_FOUND; ++idx) {
                    DXGI_ADAPTER_DESC1 desc{};
                    if (SUCCEEDED(adapter1->GetDesc1(&desc)) && memcmp(&desc.AdapterLuid, cuda_luid, 8) == 0) {
                        adapter1->QueryInterface(__uuidof(IDXGIAdapter3), reinterpret_cast<void**>(&ctx->dxgi_adapter3));
                        adapter1->Release();
                        break;
                    }
                    adapter1->Release();
                }
                factory->Release();
            }
        }
        // Clamp budget_bytes to Windows WDDM Local segment budget minus safety margin so we NEVER spill to Shared GPU Memory!
        if (ctx->dxgi_adapter3) {
            DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
            if (SUCCEEDED(ctx->dxgi_adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info))) {
                size_t wddm_safe = (local_info.Budget > (256ULL << 20)) ? (size_t)(local_info.Budget - (256ULL << 20)) : (size_t)local_info.Budget;
                if (wddm_safe > 0 && wddm_safe < budget_bytes) {
                    budget_bytes = wddm_safe;
                }
            }
        }
    }
#endif

    if (cudaStreamCreateWithFlags(&ctx->compute_stream, cudaStreamNonBlocking) != cudaSuccess) return -6;
    if (cudaStreamCreateWithFlags(&ctx->dma_stream, cudaStreamNonBlocking) != cudaSuccess) return -7;
    if (get_lt_api().create(&ctx->lt_handle) != CUBLAS_STATUS_SUCCESS) return -8;
    ctx->tune_start = nullptr;
    ctx->tune_stop = nullptr;
    const char* dis_tune = getenv("DK_DISABLE_LT_AUTOTUNE");
    ctx->autotune_enabled = !(dis_tune && strcmp(dis_tune, "1") == 0);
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

    size_t cur_nvml = nvml_base;
    if (ctx->nvml_dev && ctx->nvml_get_mem) {
        NvmlMemInfo info{};
        if (ctx->nvml_get_mem(ctx->nvml_dev, &info) == 0) {
            cur_nvml = (size_t)info.used;
        }
    }
    size_t measured_ctx = (cur_nvml > nvml_base) ? (cur_nvml - nvml_base) : (320ULL << 20);
    // Reserve extra cushion for CUDA driver page-tables/module lazy loading under tight VRAM budgets
    // so external NVML delta never creeps above `budget_bytes`.
    size_t driver_cushion = (budget_bytes <= (24ULL << 30)) ? (224ULL << 20) : (64ULL << 20);
    ctx->context_overhead_bytes = measured_ctx + driver_cushion;
    ctx->budget_bytes = budget_bytes;
    ctx->allocated_bytes = ctx->context_overhead_bytes;
    ctx->peak_allocated_bytes = ctx->allocated_bytes;

    if (ctx->allocated_bytes > ctx->budget_bytes) {
        delete ctx;
        return -10;
    }

    // Allocate persistent 32 MiB cuBLASLt workspace via VMM (zero `cudaMalloc` calls in the entire runtime)
    if (dk_vmm_alloc(ctx, ctx->lt_workspace_bytes, &ctx->lt_workspace, &ctx->lt_workspace_mapped, &ctx->lt_workspace_handle) != 0) {
        delete ctx;
        return -9;
    }

    *out_ctx = ctx;
    return 0;
}

int dk_cuda_init(size_t budget_bytes, DkCudaContext** out_ctx) {
    return dk_cuda_init_device(0, budget_bytes, out_ctx);
}

void dk_cuda_destroy(DkCudaContext* ctx) {
    if (!ctx) return;
    bind_ctx(ctx);
    cudaStreamSynchronize(ctx->compute_stream);
    cudaStreamSynchronize(ctx->dma_stream);
    const LtApi& lt = get_lt_api();
    for (auto& kv : ctx->plans) {
        if (kv.second.op_desc) lt.desc_destroy(kv.second.op_desc);
        if (kv.second.a_desc) lt.layout_destroy(kv.second.a_desc);
        if (kv.second.b_desc) lt.layout_destroy(kv.second.b_desc);
        if (kv.second.c_desc) lt.layout_destroy(kv.second.c_desc);
    }
    if (ctx->tune_start) cudaEventDestroy(ctx->tune_start);
    if (ctx->tune_stop) cudaEventDestroy(ctx->tune_stop);
    if (ctx->lt_workspace) {
        dk_vmm_free(ctx, ctx->lt_workspace, ctx->lt_workspace_mapped, ctx->lt_workspace_handle);
    }
    if (ctx->lt_handle) lt.destroy(ctx->lt_handle);
    if (ctx->compute_stream) cudaStreamDestroy(ctx->compute_stream);
    if (ctx->dma_stream) cudaStreamDestroy(ctx->dma_stream);
    if (g_tls_bound_ctx == ctx->cu_ctx) g_tls_bound_ctx = nullptr;
    cuDevicePrimaryCtxRelease(ctx->cu_dev);
#ifdef _WIN32
    if (ctx->dxgi_adapter3) ctx->dxgi_adapter3->Release();
    if (ctx->nvml_lib) FreeLibrary(reinterpret_cast<HMODULE>(ctx->nvml_lib));
#else
    if (ctx->nvml_lib) dlclose(ctx->nvml_lib);
#endif
    delete ctx;
}

size_t dk_cuda_nvml_delta_bytes(DkCudaContext* ctx) {
    if (!ctx || !ctx->nvml_dev || !ctx->nvml_get_mem) return ctx ? ctx->allocated_bytes : 0;
    NvmlMemInfo info{};
    if (ctx->nvml_get_mem(ctx->nvml_dev, &info) != 0) return ctx->allocated_bytes;
    return (info.used > ctx->nvml_baseline_used) ? (size_t)(info.used - ctx->nvml_baseline_used) : 0;
}

size_t dk_cuda_free_hw_bytes(DkCudaContext* ctx) {
    if (!ctx) return 0;
    bind_ctx(ctx);
    size_t free_b = 0;
    size_t total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
        size_t safety = 128ULL << 20;
        return (free_b > safety) ? (free_b - safety) : 0;
    }
    return ctx->budget_bytes;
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
#ifdef _WIN32
    if (ctx->dxgi_adapter3) {
        DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
        DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info{};
        bool ok_l = SUCCEEDED(ctx->dxgi_adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info));
        bool ok_nl = SUCCEEDED(ctx->dxgi_adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_info));
        if (out_local_budget) *out_local_budget = ok_l ? (size_t)local_info.Budget : ctx->budget_bytes;
        if (out_local_usage) *out_local_usage = ok_l ? (size_t)local_info.CurrentUsage : ctx->allocated_bytes;
        if (out_nonlocal_usage) *out_nonlocal_usage = ok_nl ? (size_t)nonlocal_info.CurrentUsage : 0;
        return;
    }
#endif
    if (out_local_budget) *out_local_budget = ctx->budget_bytes;
    if (out_local_usage) *out_local_usage = dk_cuda_nvml_delta_bytes(ctx);
    if (out_nonlocal_usage) *out_nonlocal_usage = 0;
}

size_t dk_cuda_allocated_bytes(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->allocated_bytes;
}

size_t dk_cuda_peak_bytes(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->mu);
    return ctx->peak_allocated_bytes;
}

size_t dk_cuda_budget_bytes(DkCudaContext* ctx) {
    return ctx->budget_bytes;
}

size_t dk_cuda_vmm_granularity(DkCudaContext* ctx) {
    return ctx->vmm_granularity;
}

void dk_cuda_reset_peak(DkCudaContext* ctx) {
    std::lock_guard<std::mutex> lk(ctx->mu);
    ctx->peak_allocated_bytes = ctx->allocated_bytes;
}

void* dk_cuda_compute_stream(DkCudaContext* ctx) { return reinterpret_cast<void*>(ctx->compute_stream); }
void* dk_cuda_dma_stream(DkCudaContext* ctx) { return reinterpret_cast<void*>(ctx->dma_stream); }
void* dk_cuda_lt_workspace(DkCudaContext* ctx, size_t* out_bytes) {
    if (!ctx) {
        if (out_bytes) *out_bytes = 0;
        return nullptr;
    }
    if (out_bytes) *out_bytes = ctx->lt_workspace_bytes;
    return ctx->lt_workspace;
}

int dk_vmm_alloc(DkCudaContext* ctx, size_t req_bytes, void** out_ptr, size_t* out_mapped, uint64_t* out_handle) {
    if (!ctx) return -1;
    bind_ctx(ctx);
    if (req_bytes == 0) req_bytes = 256;
    size_t gran = ctx->vmm_granularity;
    size_t aligned = ((req_bytes + gran - 1) / gran) * gran;

#ifdef _WIN32
    // Guard against dynamic WDDM budget shrink before calling cuMemCreate!
    if (ctx->dxgi_adapter3) {
        DXGI_QUERY_VIDEO_MEMORY_INFO local_info{};
        DXGI_QUERY_VIDEO_MEMORY_INFO nonlocal_info{};
        if (SUCCEEDED(ctx->dxgi_adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &local_info)) &&
            SUCCEEDED(ctx->dxgi_adapter3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &nonlocal_info))) {
            if (nonlocal_info.CurrentUsage > (8ULL << 20) ||
                local_info.CurrentUsage + aligned + (64ULL << 20) > local_info.Budget) {
                return -105; // Prevent Windows WDDM Shared GPU Memory spillover!
            }
        }
    }
#endif

    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (ctx->allocated_bytes + aligned > ctx->budget_bytes) {
            return -100; // Hard VRAM budget exceeded!
        }
        ctx->allocated_bytes += aligned;
        if (ctx->allocated_bytes > ctx->peak_allocated_bytes) {
            ctx->peak_allocated_bytes = ctx->allocated_bytes;
        }
    }

    CUdeviceptr dptr = 0;
    if (cuMemAddressReserve(&dptr, aligned, gran, 0, 0) != CUDA_SUCCESS) {
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->allocated_bytes -= aligned;
        return -101;
    }

    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.id = (int)ctx->cu_dev;

    CUmemGenericAllocationHandle handle = 0;
    if (cuMemCreate(&handle, aligned, &prop, 0) != CUDA_SUCCESS) {
        cuMemAddressFree(dptr, aligned);
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->allocated_bytes -= aligned;
        return -102;
    }

    if (cuMemMap(dptr, aligned, 0, handle, 0) != CUDA_SUCCESS) {
        cuMemRelease(handle);
        cuMemAddressFree(dptr, aligned);
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->allocated_bytes -= aligned;
        return -103;
    }

    std::vector<CUmemAccessDesc> access_list;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        access_list.reserve(1 + ctx->peer_devs.size());
        CUmemAccessDesc self_acc{};
        self_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        self_acc.location.id = (int)ctx->cu_dev;
        self_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_list.push_back(self_acc);
        for (CUdevice pdev : ctx->peer_devs) {
            CUmemAccessDesc p_acc{};
            p_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            p_acc.location.id = (int)pdev;
            p_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            access_list.push_back(p_acc);
        }
    }
    if (cuMemSetAccess(dptr, aligned, access_list.data(), access_list.size()) != CUDA_SUCCESS) {
        // Fallback to owner-only access if a peer topology denied VMM peer mapping
        if (cuMemSetAccess(dptr, aligned, access_list.data(), 1) != CUDA_SUCCESS) {
            cuMemUnmap(dptr, aligned);
            cuMemRelease(handle);
            cuMemAddressFree(dptr, aligned);
            std::lock_guard<std::mutex> lk(ctx->mu);
            ctx->allocated_bytes -= aligned;
            return -104;
        }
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
    cuMemUnmap(dptr, mapped_bytes);
    cuMemRelease((CUmemGenericAllocationHandle)handle);
    cuMemAddressFree(dptr, mapped_bytes);

    std::lock_guard<std::mutex> lk(ctx->mu);
    if (ctx->allocated_bytes >= mapped_bytes) {
        ctx->allocated_bytes -= mapped_bytes;
    }
    return 0;
}

int dk_cuda_enable_p2p_clique(DkCudaContext** ctxs, int num_ctxs, int* out_all_p2p) {
    if (out_all_p2p) *out_all_p2p = (num_ctxs <= 1) ? 1 : 0;
    if (!ctxs || num_ctxs <= 0) return -1;
    if (num_ctxs == 1) return 0;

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
                    peers.push_back(ctxs[j]->cu_dev);
                } else {
                    all_ok = false;
                }
            } else {
                all_ok = false;
            }
        }
        std::lock_guard<std::mutex> lk(ctxs[i]->mu);
        ctxs[i]->peer_devs = peers;
    }
    if (out_all_p2p) *out_all_p2p = all_ok ? 1 : 0;
    return 0;
}

int dk_vmm_grant_peers(DkCudaContext* ctx, void* ptr, size_t mapped_bytes) {
    if (!ctx || !ptr || mapped_bytes == 0) return 0;
    bind_ctx(ctx);
    std::vector<CUmemAccessDesc> access_list;
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (ctx->peer_devs.empty()) return 0;
        access_list.reserve(1 + ctx->peer_devs.size());
        CUmemAccessDesc self_acc{};
        self_acc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        self_acc.location.id = (int)ctx->cu_dev;
        self_acc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        access_list.push_back(self_acc);
        for (CUdevice pdev : ctx->peer_devs) {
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
    bind_ctx(ctx);
    size_t aligned = ((req_bytes > 0 ? req_bytes : 256) + 4095) & ~size_t(4095);
    {
        std::lock_guard<std::mutex> lk(ctx->mu);
        if (ctx->allocated_bytes + aligned > ctx->budget_bytes) {
            return -100;
        }
        ctx->allocated_bytes += aligned;
        if (ctx->allocated_bytes > ctx->peak_allocated_bytes) {
            ctx->peak_allocated_bytes = ctx->allocated_bytes;
        }
    }
    void* dptr = nullptr;
    if (cudaMalloc(&dptr, aligned) != cudaSuccess || !dptr) {
        (void)cudaGetLastError();
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->allocated_bytes -= aligned;
        return -101;
    }
    cudaIpcMemHandle_t h{};
    if (cudaIpcGetMemHandle(&h, dptr) != cudaSuccess) {
        (void)cudaGetLastError();
        cudaFree(dptr);
        std::lock_guard<std::mutex> lk(ctx->mu);
        ctx->allocated_bytes -= aligned;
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
    cudaFree(ptr);
    std::lock_guard<std::mutex> lk(ctx->mu);
    if (ctx->allocated_bytes >= aligned_bytes) {
        ctx->allocated_bytes -= aligned_bytes;
    }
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
    return 0;
}

int dk_host_alloc_pinned(size_t bytes, void** out_ptr) {
    if (cudaHostAlloc(out_ptr, bytes, cudaHostAllocPortable) != cudaSuccess) return -1;
    return 0;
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

int dk_host_register_pinned(void* ptr, size_t mapped_bytes) {
    if (!ptr || mapped_bytes == 0) return -1;
    if (cudaHostRegister(ptr, mapped_bytes, cudaHostRegisterPortable) != cudaSuccess) {
        cudaGetLastError();
        return -1;
    }
    return 0;
}

void dk_host_free_huge(void* ptr, size_t mapped_bytes, int is_registered) {
    if (!ptr || mapped_bytes == 0) return;
    if (is_registered) {
        cudaHostUnregister(ptr);
        cudaGetLastError();
    }
#ifdef _WIN32
    VirtualFree(ptr, 0, MEM_RELEASE);
#else
    munmap(ptr, mapped_bytes);
#endif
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

int dk_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    if (bytes == 0 || dst == src) return 0;
    cudaError_t err = cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream));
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

int dk_graph_launch(DkCudaContext* ctx, void* exec) {
    bind_ctx(ctx);
    return (cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), ctx->compute_stream) == cudaSuccess) ? 0 : -1;
}

void dk_graph_destroy(void* exec) {
    if (exec) cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec));
}

static CachedGemmPlan* get_or_create_plan(
    DkCudaContext* ctx,
    int64_t M, int64_t N, int64_t K,
    int dtype_code, int has_bias
) {
    PlanKey key{M, N, K, dtype_code, has_bias};
    bind_ctx(ctx);
    std::lock_guard<std::mutex> lk(ctx->mu);
    auto it = ctx->plans.find(key);
    if (it != ctx->plans.end()) {
        return it->second.valid ? &it->second : nullptr;
    }

    CachedGemmPlan plan{};
    cudaDataType_t a_type, b_type, c_type, scale_type;
    cublasComputeType_t comp_type;

    if (dtype_code == 0) { // FP32 (exact IEEE-754 23-bit mantissa matching PyTorch FP32)
        a_type = b_type = c_type = scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F_PEDANTIC;
    } else if (dtype_code == 1) { // FP16
        a_type = b_type = c_type = CUDA_R_16F;
        scale_type = CUDA_R_32F;
        comp_type = CUBLAS_COMPUTE_32F;
    } else if (dtype_code == 2) { // BF16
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
    } else {
        return nullptr;
    }

    const LtApi& lt = get_lt_api();
    if (lt.desc_create(&plan.op_desc, comp_type, scale_type) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasOperation_t trans_a = CUBLAS_OP_T; // B_row[N, K] viewed col-major [K, N]^T -> [N, K]
    cublasOperation_t trans_b = CUBLAS_OP_N; // A_row[M, K] viewed col-major [K, M]
    lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a));
    lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b));
    if (dtype_code == 6) {
        cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        if (lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS ||
            lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)) != CUBLAS_STATUS_SUCCESS) {
            lt.desc_destroy(plan.op_desc);
            return nullptr;
        }
        const void* dummy_sc = ctx->lt_workspace;
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    } else if (dtype_code == 4) {
        const void* dummy_sc = ctx->lt_workspace;
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    }

    if (has_bias && dtype_code != 3) {
        cublasLtEpilogue_t epi = CUBLASLT_EPILOGUE_BIAS;
        const void* dummy_b = ctx->lt_workspace;
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epi, sizeof(epi));
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &c_type, sizeof(c_type));
        lt.desc_set_attr(plan.op_desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &dummy_b, sizeof(dummy_b));
    }

    // Column-major C_col[N, M] = (B_col[K, N])^T @ A_col[K, M]
    if (lt.layout_create(&plan.a_desc, a_type, K, N, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (lt.layout_create(&plan.b_desc, b_type, K, M, K) != CUBLAS_STATUS_SUCCESS) return nullptr;
    if (lt.layout_create(&plan.c_desc, c_type, N, M, N) != CUBLAS_STATUS_SUCCESS) return nullptr;

    cublasLtMatmulPreference_t pref = nullptr;
    lt.pref_create(&pref);
    lt.pref_set_attr(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ctx->lt_workspace_bytes, sizeof(ctx->lt_workspace_bytes));

    constexpr int kMaxHeur = 16;
    cublasLtMatmulHeuristicResult_t heur[kMaxHeur]{};
    int returned = 0;
    cublasStatus_t st = lt.get_heuristic(
        ctx->lt_handle, plan.op_desc, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc,
        pref, kMaxHeur, heur, &returned
    );
    lt.pref_destroy(pref);
    int n_valid = 0;
    if (st == CUBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < returned && n_valid < kMaxHeur; ++i) {
            if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= ctx->lt_workspace_bytes) {
                plan.candidates[n_valid] = heur[i].algo;
                plan.candidate_ws[n_valid] = heur[i].workspaceSize;
                ++n_valid;
            }
        }
    }
    if (n_valid == 0) {
        lt.desc_destroy(plan.op_desc);
        lt.layout_destroy(plan.a_desc);
        lt.layout_destroy(plan.b_desc);
        lt.layout_destroy(plan.c_desc);
        return nullptr;
    }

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
    if (dtype_code == 0 || dtype_code == 3 || dtype_code == 5) return 4;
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
