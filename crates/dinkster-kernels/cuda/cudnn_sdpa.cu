// SPDX-License-Identifier: Apache-2.0
// Dynamic zero-header optional cuDNN 9 C-Graph SDPA dispatcher.
// Dynamically loads libcudnn.so.9 / cudnn64_9.dll when present on the host,
// compiles and caches finalized execution plans backed strictly by caller VMM
// workspace memory (zero cudaMalloc), and falls back cleanly when absent.

#include <cuda_runtime.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <glob.h>
#endif

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#ifdef _WIN32
#define DK_CUDNN_API __stdcall
#else
#define DK_CUDNN_API
#endif

using cudnnHandle_t = void*;
using cudnnBackendDescriptor_t = void*;
using cudnnStatus_t = int;

constexpr cudnnStatus_t CUDNN_STATUS_SUCCESS = 0;

// cudnnDataType_t
constexpr int32_t CUDNN_DATA_FLOAT = 0;
constexpr int32_t CUDNN_DATA_HALF = 2;
constexpr int32_t CUDNN_DATA_INT32 = 4;
constexpr int32_t CUDNN_DATA_BFLOAT16 = 9;
constexpr int32_t CUDNN_DATA_BOOLEAN = 11;

// cudnnPointwiseMode_t
constexpr int32_t CUDNN_POINTWISE_ADD = 0;
constexpr int32_t CUDNN_POINTWISE_MUL = 1;
constexpr int32_t CUDNN_POINTWISE_SUB = 9;
constexpr int32_t CUDNN_POINTWISE_EXP = 13;
constexpr int32_t CUDNN_POINTWISE_RECIPROCAL = 22;
constexpr int32_t CUDNN_POINTWISE_CMP_GE = 303;
constexpr int32_t CUDNN_POINTWISE_GEN_INDEX = 501;
constexpr int32_t CUDNN_POINTWISE_BINARY_SELECT = 601;

// cudnnReduceTensorOp_t
constexpr int32_t CUDNN_REDUCE_TENSOR_ADD = 0;
constexpr int32_t CUDNN_REDUCE_TENSOR_MAX = 3;

// cudnnBackendHeurMode_t
constexpr int32_t CUDNN_HEUR_MODE_B = 1;
constexpr int32_t CUDNN_HEUR_MODE_A = 3;

// cudnnBackendAttributeType_t
constexpr int32_t CUDNN_TYPE_HANDLE = 0;
constexpr int32_t CUDNN_TYPE_DATA_TYPE = 1;
constexpr int32_t CUDNN_TYPE_BOOLEAN = 2;
constexpr int32_t CUDNN_TYPE_INT64 = 3;
constexpr int32_t CUDNN_TYPE_VOID_PTR = 6;
constexpr int32_t CUDNN_TYPE_HEUR_MODE = 8;
constexpr int32_t CUDNN_TYPE_POINTWISE_MODE = 14;
constexpr int32_t CUDNN_TYPE_BACKEND_DESCRIPTOR = 15;
constexpr int32_t CUDNN_TYPE_REDUCTION_OPERATOR_TYPE = 18;

// cudnnBackendDescriptorType_t
constexpr int32_t CUDNN_BACKEND_POINTWISE_DESCRIPTOR = 0;
constexpr int32_t CUDNN_BACKEND_ENGINECFG_DESCRIPTOR = 3;
constexpr int32_t CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR = 4;
constexpr int32_t CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR = 5;
constexpr int32_t CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR = 13;
constexpr int32_t CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR = 15;
constexpr int32_t CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR = 16;
constexpr int32_t CUDNN_BACKEND_TENSOR_DESCRIPTOR = 17;
constexpr int32_t CUDNN_BACKEND_MATMUL_DESCRIPTOR = 18;
constexpr int32_t CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR = 19;
constexpr int32_t CUDNN_BACKEND_REDUCTION_DESCRIPTOR = 21;
constexpr int32_t CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR = 22;
constexpr int32_t CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR = 41;

// cudnnBackendAttributeName_t
constexpr int32_t CUDNN_ATTR_POINTWISE_MODE = 0;
constexpr int32_t CUDNN_ATTR_POINTWISE_MATH_PREC = 1;
constexpr int32_t CUDNN_ATTR_POINTWISE_AXIS = 9;

constexpr int32_t CUDNN_ATTR_ENGINEHEUR_MODE = 200;
constexpr int32_t CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH = 201;
constexpr int32_t CUDNN_ATTR_ENGINEHEUR_RESULTS = 202;

constexpr int32_t CUDNN_ATTR_EXECUTION_PLAN_HANDLE = 400;
constexpr int32_t CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG = 401;
constexpr int32_t CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE = 402;

constexpr int32_t CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR = 750;
constexpr int32_t CUDNN_ATTR_OPERATION_POINTWISE_XDESC = 751;
constexpr int32_t CUDNN_ATTR_OPERATION_POINTWISE_BDESC = 752;
constexpr int32_t CUDNN_ATTR_OPERATION_POINTWISE_YDESC = 753;
constexpr int32_t CUDNN_ATTR_OPERATION_POINTWISE_TDESC = 758;

constexpr int32_t CUDNN_ATTR_OPERATIONGRAPH_HANDLE = 800;
constexpr int32_t CUDNN_ATTR_OPERATIONGRAPH_OPS = 801;

constexpr int32_t CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT = 900;
constexpr int32_t CUDNN_ATTR_TENSOR_DATA_TYPE = 901;
constexpr int32_t CUDNN_ATTR_TENSOR_DIMENSIONS = 902;
constexpr int32_t CUDNN_ATTR_TENSOR_STRIDES = 903;
constexpr int32_t CUDNN_ATTR_TENSOR_UNIQUE_ID = 906;
constexpr int32_t CUDNN_ATTR_TENSOR_IS_VIRTUAL = 907;
constexpr int32_t CUDNN_ATTR_TENSOR_IS_BY_VALUE = 908;

constexpr int32_t CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS = 1000;
constexpr int32_t CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS = 1001;
constexpr int32_t CUDNN_ATTR_VARIANT_PACK_WORKSPACE = 1003;

constexpr int32_t CUDNN_ATTR_MATMUL_COMP_TYPE = 1500;
constexpr int32_t CUDNN_ATTR_OPERATION_MATMUL_ADESC = 1520;
constexpr int32_t CUDNN_ATTR_OPERATION_MATMUL_BDESC = 1521;
constexpr int32_t CUDNN_ATTR_OPERATION_MATMUL_CDESC = 1522;
constexpr int32_t CUDNN_ATTR_OPERATION_MATMUL_DESC = 1523;

constexpr int32_t CUDNN_ATTR_REDUCTION_OPERATOR = 1600;
constexpr int32_t CUDNN_ATTR_REDUCTION_COMP_TYPE = 1601;
constexpr int32_t CUDNN_ATTR_OPERATION_REDUCTION_XDESC = 1610;
constexpr int32_t CUDNN_ATTR_OPERATION_REDUCTION_YDESC = 1611;
constexpr int32_t CUDNN_ATTR_OPERATION_REDUCTION_DESC = 1612;

constexpr int32_t CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC = 2800;
constexpr int32_t CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC = 2801;
constexpr int32_t CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC = 2802;
constexpr int32_t CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC = 2803;
constexpr int32_t CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC = 2805;

using FnGetVersion = size_t (DK_CUDNN_API*)();
using FnCreate = cudnnStatus_t (DK_CUDNN_API*)(cudnnHandle_t*);
using FnDestroy = cudnnStatus_t (DK_CUDNN_API*)(cudnnHandle_t);
using FnSetStream = cudnnStatus_t (DK_CUDNN_API*)(cudnnHandle_t, cudaStream_t);
using FnBackendCreate = cudnnStatus_t (DK_CUDNN_API*)(int32_t, cudnnBackendDescriptor_t*);
using FnBackendDestroy = cudnnStatus_t (DK_CUDNN_API*)(cudnnBackendDescriptor_t);
using FnBackendFinalize = cudnnStatus_t (DK_CUDNN_API*)(cudnnBackendDescriptor_t);
using FnBackendSetAttr = cudnnStatus_t (DK_CUDNN_API*)(cudnnBackendDescriptor_t, int32_t, int32_t, int64_t, const void*);
using FnBackendGetAttr = cudnnStatus_t (DK_CUDNN_API*)(cudnnBackendDescriptor_t, int32_t, int32_t, int64_t, int64_t*, void*);
using FnBackendExecute = cudnnStatus_t (DK_CUDNN_API*)(cudnnHandle_t, cudnnBackendDescriptor_t, cudnnBackendDescriptor_t);

struct CudnnApi {
    bool available = false;
    size_t version = 0;
    FnGetVersion get_version = nullptr;
    FnCreate create = nullptr;
    FnDestroy destroy = nullptr;
    FnSetStream set_stream = nullptr;
    FnBackendCreate backend_create = nullptr;
    FnBackendDestroy backend_destroy = nullptr;
    FnBackendFinalize backend_finalize = nullptr;
    FnBackendSetAttr set_attr = nullptr;
    FnBackendGetAttr get_attr = nullptr;
    FnBackendExecute execute = nullptr;
};

static void* load_sym(void* lib, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(reinterpret_cast<HMODULE>(lib), name));
#else
    return dlsym(lib, name);
#endif
}

static bool try_bind_cudnn(void* lib, CudnnApi* out) {
    if (!lib || !out) return false;
    CudnnApi c{};
    c.get_version = reinterpret_cast<FnGetVersion>(load_sym(lib, "cudnnGetVersion"));
    c.create = reinterpret_cast<FnCreate>(load_sym(lib, "cudnnCreate"));
    c.destroy = reinterpret_cast<FnDestroy>(load_sym(lib, "cudnnDestroy"));
    c.set_stream = reinterpret_cast<FnSetStream>(load_sym(lib, "cudnnSetStream"));
    c.backend_create = reinterpret_cast<FnBackendCreate>(load_sym(lib, "cudnnBackendCreateDescriptor"));
    c.backend_destroy = reinterpret_cast<FnBackendDestroy>(load_sym(lib, "cudnnBackendDestroyDescriptor"));
    c.backend_finalize = reinterpret_cast<FnBackendFinalize>(load_sym(lib, "cudnnBackendFinalize"));
    c.set_attr = reinterpret_cast<FnBackendSetAttr>(load_sym(lib, "cudnnBackendSetAttribute"));
    c.get_attr = reinterpret_cast<FnBackendGetAttr>(load_sym(lib, "cudnnBackendGetAttribute"));
    c.execute = reinterpret_cast<FnBackendExecute>(load_sym(lib, "cudnnBackendExecute"));
    if (!c.get_version || !c.create || !c.destroy || !c.set_stream ||
        !c.backend_create || !c.backend_destroy || !c.backend_finalize ||
        !c.set_attr || !c.get_attr || !c.execute) {
        return false;
    }
    c.version = c.get_version();
    if (c.version < 90000) {
        return false;
    }
    c.available = true;
    *out = c;
    return true;
}

static const CudnnApi& get_cudnn_api() {
    static CudnnApi api{};
    static std::once_flag once;
    std::call_once(once, []() {
        const char* dis = std::getenv("DK_DISABLE_CUDNN");
        if (dis && std::strcmp(dis, "1") == 0) {
            return;
        }
        const char* env_lib = std::getenv("DK_CUDNN_LIB");
#ifdef _WIN32
        if (env_lib && *env_lib) {
            if (try_bind_cudnn(reinterpret_cast<void*>(LoadLibraryA(env_lib)), &api)) return;
        }
        for (const char* mod : {"cudnn_graph64_9.dll", "cudnn64_9.dll"}) {
            if (HMODULE h = GetModuleHandleA(mod)) {
                if (try_bind_cudnn(reinterpret_cast<void*>(h), &api)) return;
            }
        }
        for (const char* mod : {"cudnn64_9.dll", "cudnn_graph64_9.dll"}) {
            if (HMODULE h = LoadLibraryA(mod)) {
                if (try_bind_cudnn(reinterpret_cast<void*>(h), &api)) return;
            }
        }
#else
        if (env_lib && *env_lib) {
            if (try_bind_cudnn(dlopen(env_lib, RTLD_LAZY | RTLD_GLOBAL), &api)) return;
        }
        for (const char* loaded : {"libcudnn_graph.so.9", "libcudnn.so.9"}) {
            if (void* h = dlopen(loaded, RTLD_LAZY | RTLD_NOLOAD)) {
                if (try_bind_cudnn(h, &api)) return;
            }
        }
        for (const char* sys_lib : {"libcudnn.so.9", "libcudnn_graph.so.9"}) {
            if (void* h = dlopen(sys_lib, RTLD_LAZY | RTLD_GLOBAL)) {
                if (try_bind_cudnn(h, &api)) return;
            }
        }
        for (const char* env_prefix : {"VIRTUAL_ENV", "CONDA_PREFIX"}) {
            const char* prefix = std::getenv(env_prefix);
            if (!prefix || !*prefix) continue;
            std::string pattern = std::string(prefix) + "/lib/python*/site-packages/nvidia/cudnn/lib/libcudnn.so.9";
            glob_t g{};
            if (glob(pattern.c_str(), 0, nullptr, &g) == 0) {
                for (size_t i = 0; i < g.gl_pathc; ++i) {
                    if (void* h = dlopen(g.gl_pathv[i], RTLD_LAZY | RTLD_GLOBAL)) {
                        if (try_bind_cudnn(h, &api)) {
                            globfree(&g);
                            return;
                        }
                    }
                }
            }
            globfree(&g);
        }
#endif
    });
    return api;
}

struct DescList {
    const CudnnApi* api = nullptr;
    std::vector<cudnnBackendDescriptor_t> list;
    explicit DescList(const CudnnApi* a) : api(a) {}
    ~DescList() {
        if (api && api->backend_destroy) {
            for (auto it = list.rbegin(); it != list.rend(); ++it) {
                if (*it) api->backend_destroy(*it);
            }
        }
    }
    cudnnBackendDescriptor_t create(int32_t type) {
        cudnnBackendDescriptor_t d = nullptr;
        if (api->backend_create(type, &d) != CUDNN_STATUS_SUCCESS || !d) {
            return nullptr;
        }
        list.push_back(d);
        return d;
    }
};

static cudnnBackendDescriptor_t make_tensor_4d(
    const CudnnApi& api,
    DescList& pool,
    int64_t uid,
    int32_t dtype,
    const int64_t dims[4],
    const int64_t strides[4],
    int64_t alignment,
    bool is_virtual,
    bool is_by_value
) {
    auto d = pool.create(CUDNN_BACKEND_TENSOR_DESCRIPTOR);
    if (!d) return nullptr;
    if (api.set_attr(d, CUDNN_ATTR_TENSOR_UNIQUE_ID, CUDNN_TYPE_INT64, 1, &uid) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(d, CUDNN_ATTR_TENSOR_DATA_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &dtype) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(d, CUDNN_ATTR_TENSOR_BYTE_ALIGNMENT, CUDNN_TYPE_INT64, 1, &alignment) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(d, CUDNN_ATTR_TENSOR_DIMENSIONS, CUDNN_TYPE_INT64, 4, dims) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(d, CUDNN_ATTR_TENSOR_STRIDES, CUDNN_TYPE_INT64, 4, strides) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (is_virtual) {
        bool v = true;
        if (api.set_attr(d, CUDNN_ATTR_TENSOR_IS_VIRTUAL, CUDNN_TYPE_BOOLEAN, 1, &v) != CUDNN_STATUS_SUCCESS) return nullptr;
    }
    if (is_by_value) {
        bool bv = true;
        if (api.set_attr(d, CUDNN_ATTR_TENSOR_IS_BY_VALUE, CUDNN_TYPE_BOOLEAN, 1, &bv) != CUDNN_STATUS_SUCCESS) return nullptr;
    }
    if (api.backend_finalize(d) != CUDNN_STATUS_SUCCESS) return nullptr;
    return d;
}

static cudnnBackendDescriptor_t make_matmul_op(
    const CudnnApi& api,
    DescList& pool,
    cudnnBackendDescriptor_t a_desc,
    cudnnBackendDescriptor_t b_desc,
    cudnnBackendDescriptor_t c_desc
) {
    auto mm_desc = pool.create(CUDNN_BACKEND_MATMUL_DESCRIPTOR);
    if (!mm_desc) return nullptr;
    int32_t comp = CUDNN_DATA_FLOAT;
    if (api.set_attr(mm_desc, CUDNN_ATTR_MATMUL_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.backend_finalize(mm_desc) != CUDNN_STATUS_SUCCESS) return nullptr;

    auto op = pool.create(CUDNN_BACKEND_OPERATION_MATMUL_DESCRIPTOR);
    if (!op) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_MATMUL_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &mm_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_MATMUL_ADESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &a_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_MATMUL_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_MATMUL_CDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &c_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.backend_finalize(op) != CUDNN_STATUS_SUCCESS) return nullptr;
    return op;
}

static cudnnBackendDescriptor_t make_pw_op(
    const CudnnApi& api,
    DescList& pool,
    int32_t mode,
    int32_t math_prec,
    int64_t axis_or_neg1,
    cudnnBackendDescriptor_t x_desc,
    cudnnBackendDescriptor_t b_desc,
    cudnnBackendDescriptor_t t_desc,
    cudnnBackendDescriptor_t y_desc
) {
    auto pw = pool.create(CUDNN_BACKEND_POINTWISE_DESCRIPTOR);
    if (!pw) return nullptr;
    if (api.set_attr(pw, CUDNN_ATTR_POINTWISE_MODE, CUDNN_TYPE_POINTWISE_MODE, 1, &mode) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(pw, CUDNN_ATTR_POINTWISE_MATH_PREC, CUDNN_TYPE_DATA_TYPE, 1, &math_prec) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (axis_or_neg1 >= 0) {
        if (api.set_attr(pw, CUDNN_ATTR_POINTWISE_AXIS, CUDNN_TYPE_INT64, 1, &axis_or_neg1) != CUDNN_STATUS_SUCCESS) return nullptr;
    }
    if (api.backend_finalize(pw) != CUDNN_STATUS_SUCCESS) return nullptr;

    auto op = pool.create(CUDNN_BACKEND_OPERATION_POINTWISE_DESCRIPTOR);
    if (!op) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_POINTWISE_PW_DESCRIPTOR, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &pw) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_POINTWISE_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (b_desc) {
        if (api.set_attr(op, CUDNN_ATTR_OPERATION_POINTWISE_BDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &b_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    }
    if (t_desc) {
        if (api.set_attr(op, CUDNN_ATTR_OPERATION_POINTWISE_TDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &t_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    }
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_POINTWISE_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.backend_finalize(op) != CUDNN_STATUS_SUCCESS) return nullptr;
    return op;
}

static cudnnBackendDescriptor_t make_reduce_op(
    const CudnnApi& api,
    DescList& pool,
    int32_t red_mode,
    cudnnBackendDescriptor_t x_desc,
    cudnnBackendDescriptor_t y_desc
) {
    auto rd = pool.create(CUDNN_BACKEND_REDUCTION_DESCRIPTOR);
    if (!rd) return nullptr;
    int32_t comp = CUDNN_DATA_FLOAT;
    if (api.set_attr(rd, CUDNN_ATTR_REDUCTION_OPERATOR, CUDNN_TYPE_REDUCTION_OPERATOR_TYPE, 1, &red_mode) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(rd, CUDNN_ATTR_REDUCTION_COMP_TYPE, CUDNN_TYPE_DATA_TYPE, 1, &comp) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.backend_finalize(rd) != CUDNN_STATUS_SUCCESS) return nullptr;

    auto op = pool.create(CUDNN_BACKEND_OPERATION_REDUCTION_DESCRIPTOR);
    if (!op) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_REDUCTION_DESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &rd) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_REDUCTION_XDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &x_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.set_attr(op, CUDNN_ATTR_OPERATION_REDUCTION_YDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &y_desc) != CUDNN_STATUS_SUCCESS) return nullptr;
    if (api.backend_finalize(op) != CUDNN_STATUS_SUCCESS) return nullptr;
    return op;
}

struct SdpaPlanKey {
    int64_t q_sb, q_ss, q_sh;
    int64_t k_sb, k_ss, k_sh;
    int64_t v_sb, v_ss, v_sh;
    int64_t o_sb, o_ss, o_sh;
    int32_t b, sq, skv, hq, hkv, d;
    int32_t is_bf16;
    int32_t is_causal;

    bool operator==(const SdpaPlanKey& o) const {
        return std::memcmp(this, &o, sizeof(SdpaPlanKey)) == 0;
    }
};

struct SdpaPlanKeyHash {
    size_t operator()(const SdpaPlanKey& k) const {
        const uint64_t* p = reinterpret_cast<const uint64_t*>(&k);
        size_t h = 1469598103934665603ULL;
        constexpr size_t n_words = sizeof(SdpaPlanKey) / sizeof(uint64_t);
        for (size_t i = 0; i < n_words; ++i) {
            h ^= static_cast<size_t>(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }
};

struct CachedSdpaPlan {
    bool supported = false;
    bool has_neg_inf_uid = false;
    bool has_shift_uid = false;
    cudnnBackendDescriptor_t exec_plan = nullptr;
    size_t workspace_bytes = 0;
    float attn_scale = 1.0f;
    float neg_inf = -std::numeric_limits<float>::infinity();
    int32_t causal_shift = 0;
};

static cudnnBackendDescriptor_t finalize_plan_from_opgraph(
    const CudnnApi& api,
    cudnnHandle_t handle,
    cudnnBackendDescriptor_t op_graph,
    size_t max_ws_bytes,
    size_t* out_ws_bytes
) {
    const int32_t modes[2] = {CUDNN_HEUR_MODE_A, CUDNN_HEUR_MODE_B};
    for (int m_idx = 0; m_idx < 2; ++m_idx) {
        DescList heur_pool(&api);
        auto heur = heur_pool.create(CUDNN_BACKEND_ENGINEHEUR_DESCRIPTOR);
        if (!heur) continue;
        int32_t mode = modes[m_idx];
        if (api.set_attr(heur, CUDNN_ATTR_ENGINEHEUR_OPERATION_GRAPH, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &op_graph) != CUDNN_STATUS_SUCCESS) continue;
        if (api.set_attr(heur, CUDNN_ATTR_ENGINEHEUR_MODE, CUDNN_TYPE_HEUR_MODE, 1, &mode) != CUDNN_STATUS_SUCCESS) continue;
        if (api.backend_finalize(heur) != CUDNN_STATUS_SUCCESS) continue;

        constexpr int64_t kMaxCfg = 8;
        cudnnBackendDescriptor_t cfgs[kMaxCfg] = {nullptr};
        for (int64_t i = 0; i < kMaxCfg; ++i) {
            cfgs[i] = heur_pool.create(CUDNN_BACKEND_ENGINECFG_DESCRIPTOR);
            if (!cfgs[i]) break;
        }
        int64_t got = 0;
        if (api.get_attr(heur, CUDNN_ATTR_ENGINEHEUR_RESULTS, CUDNN_TYPE_BACKEND_DESCRIPTOR, kMaxCfg, &got, cfgs) != CUDNN_STATUS_SUCCESS || got <= 0) {
            continue;
        }
        for (int64_t i = 0; i < got; ++i) {
            cudnnBackendDescriptor_t plan = nullptr;
            if (api.backend_create(CUDNN_BACKEND_EXECUTION_PLAN_DESCRIPTOR, &plan) != CUDNN_STATUS_SUCCESS || !plan) {
                continue;
            }
            if (api.set_attr(plan, CUDNN_ATTR_EXECUTION_PLAN_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) != CUDNN_STATUS_SUCCESS ||
                api.set_attr(plan, CUDNN_ATTR_EXECUTION_PLAN_ENGINE_CONFIG, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &cfgs[i]) != CUDNN_STATUS_SUCCESS ||
                api.backend_finalize(plan) != CUDNN_STATUS_SUCCESS) {
                api.backend_destroy(plan);
                continue;
            }
            int64_t ws = 0;
            int64_t elem_cnt = 0;
            if (api.get_attr(plan, CUDNN_ATTR_EXECUTION_PLAN_WORKSPACE_SIZE, CUDNN_TYPE_INT64, 1, &elem_cnt, &ws) != CUDNN_STATUS_SUCCESS || ws < 0) {
                api.backend_destroy(plan);
                continue;
            }
            if (static_cast<size_t>(ws) > max_ws_bytes) {
                api.backend_destroy(plan);
                continue;
            }
            *out_ws_bytes = static_cast<size_t>(ws);
            return plan;
        }
    }
    return nullptr;
}

static CachedSdpaPlan compile_sdpa_plan(
    const CudnnApi& api,
    cudnnHandle_t handle,
    const SdpaPlanKey& key,
    size_t max_ws_bytes
) {
    CachedSdpaPlan res{};
    res.attn_scale = 1.0f / std::sqrt(static_cast<float>(key.d));
    res.neg_inf = -std::numeric_limits<float>::infinity();
    res.causal_shift = key.skv - key.sq;

    const int32_t io_dtype = key.is_bf16 ? CUDNN_DATA_BFLOAT16 : CUDNN_DATA_HALF;
    const int64_t B = key.b;
    const int64_t Hq = key.hq;
    const int64_t Hkv = key.hkv;
    const int64_t Sq = key.sq;
    const int64_t Skv = key.skv;
    const int64_t D = key.d;

    const int64_t q_dims[4] = {B, Hq, Sq, D};
    const int64_t q_st[4] = {key.q_sb, key.q_sh, key.q_ss, 1};
    const int64_t k_dims[4] = {B, Hkv, Skv, D};
    const int64_t k_st[4] = {key.k_sb, key.k_sh, key.k_ss, 1};
    const int64_t kt_dims[4] = {B, Hkv, D, Skv};
    const int64_t kt_st[4] = {key.k_sb, key.k_sh, 1, key.k_ss};
    const int64_t v_dims[4] = {B, Hkv, Skv, D};
    const int64_t v_st[4] = {key.v_sb, key.v_sh, key.v_ss, 1};
    const int64_t o_dims[4] = {B, Hq, Sq, D};
    const int64_t o_st[4] = {key.o_sb, key.o_sh, key.o_ss, 1};
    const int64_t one_dims[4] = {1, 1, 1, 1};
    const int64_t one_st[4] = {1, 1, 1, 1};

    // Path 1: Unified single-descriptor SDPA forward (cuDNN >= 9.13, non-causal).
    if (!key.is_causal && api.version >= 91300) {
        DescList pool(&api);
        auto q_d = make_tensor_4d(api, pool, 1, io_dtype, q_dims, q_st, 16, false, false);
        auto k_d = make_tensor_4d(api, pool, 2, io_dtype, k_dims, k_st, 16, false, false);
        auto v_d = make_tensor_4d(api, pool, 3, io_dtype, v_dims, v_st, 16, false, false);
        auto o_d = make_tensor_4d(api, pool, 4, io_dtype, o_dims, o_st, 16, false, false);
        auto s_d = make_tensor_4d(api, pool, 5, CUDNN_DATA_FLOAT, one_dims, one_st, 4, false, true);
        auto sdpa_op = pool.create(CUDNN_BACKEND_OPERATION_SDPA_FWD_DESCRIPTOR);
        if (q_d && k_d && v_d && o_d && s_d && sdpa_op) {
            if (api.set_attr(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_QDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &q_d) == CUDNN_STATUS_SUCCESS &&
                api.set_attr(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_KDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &k_d) == CUDNN_STATUS_SUCCESS &&
                api.set_attr(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_VDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &v_d) == CUDNN_STATUS_SUCCESS &&
                api.set_attr(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_ODESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &o_d) == CUDNN_STATUS_SUCCESS &&
                api.set_attr(sdpa_op, CUDNN_ATTR_OPERATION_SDPA_FWD_SCALEDESC, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &s_d) == CUDNN_STATUS_SUCCESS &&
                api.backend_finalize(sdpa_op) == CUDNN_STATUS_SUCCESS) {
                auto opg = pool.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
                if (opg &&
                    api.set_attr(opg, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) == CUDNN_STATUS_SUCCESS &&
                    api.set_attr(opg, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, 1, &sdpa_op) == CUDNN_STATUS_SUCCESS &&
                    api.backend_finalize(opg) == CUDNN_STATUS_SUCCESS) {
                    size_t ws = 0;
                    if (auto plan = finalize_plan_from_opgraph(api, handle, opg, max_ws_bytes, &ws)) {
                        res.supported = true;
                        res.exec_plan = plan;
                        res.workspace_bytes = ws;
                        return res;
                    }
                }
            }
        }
    }

    // Path 2: Composite SDPA forward graph (cuDNN 9.0+, supports both causal and non-causal + GQA).
    {
        DescList pool(&api);
        auto q_d = make_tensor_4d(api, pool, 1, io_dtype, q_dims, q_st, 16, false, false);
        auto kt_d = make_tensor_4d(api, pool, 2, io_dtype, kt_dims, kt_st, 16, false, false);
        auto v_d = make_tensor_4d(api, pool, 3, io_dtype, v_dims, v_st, 16, false, false);
        auto o_d = make_tensor_4d(api, pool, 4, io_dtype, o_dims, o_st, 16, false, false);
        auto scale_d = make_tensor_4d(api, pool, 5, CUDNN_DATA_FLOAT, one_dims, one_st, 4, false, true);
        if (!q_d || !kt_d || !v_d || !o_d || !scale_d) return res;

        const int64_t s_dims[4] = {B, Hq, Sq, Skv};
        const int64_t s_st[4] = {Hq * Sq * Skv, Sq * Skv, Skv, 1};
        const int64_t red_dims[4] = {B, Hq, Sq, 1};
        const int64_t red_st[4] = {Hq * Sq, Sq, 1, 1};

        auto s_raw = make_tensor_4d(api, pool, 100, CUDNN_DATA_FLOAT, s_dims, s_st, 16, true, false);
        auto s_scaled = make_tensor_4d(api, pool, 101, CUDNN_DATA_FLOAT, s_dims, s_st, 16, true, false);
        if (!s_raw || !s_scaled) return res;

        std::vector<cudnnBackendDescriptor_t> ops;
        auto op_bmm1 = make_matmul_op(api, pool, q_d, kt_d, s_raw);
        auto op_scale = make_pw_op(api, pool, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, -1, s_raw, scale_d, nullptr, s_scaled);
        if (!op_bmm1 || !op_scale) return res;
        ops.push_back(op_bmm1);
        ops.push_back(op_scale);

        cudnnBackendDescriptor_t s_for_softmax = s_scaled;
        bool used_neg_inf = false;
        bool used_shift = false;

        if (key.is_causal) {
            auto row_idx = make_tensor_4d(api, pool, 102, CUDNN_DATA_INT32, s_dims, s_st, 16, true, false);
            auto col_idx = make_tensor_4d(api, pool, 103, CUDNN_DATA_INT32, s_dims, s_st, 16, true, false);
            auto op_row = make_pw_op(api, pool, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, 2, s_scaled, nullptr, nullptr, row_idx);
            auto op_col = make_pw_op(api, pool, CUDNN_POINTWISE_GEN_INDEX, CUDNN_DATA_INT32, 3, s_scaled, nullptr, nullptr, col_idx);
            if (!row_idx || !col_idx || !op_row || !op_col) return res;
            ops.push_back(op_row);
            ops.push_back(op_col);

            cudnnBackendDescriptor_t lhs_row = row_idx;
            if (res.causal_shift != 0) {
                auto shift_d = make_tensor_4d(api, pool, 7, CUDNN_DATA_INT32, one_dims, one_st, 4, false, true);
                auto row_sh = make_tensor_4d(api, pool, 104, CUDNN_DATA_INT32, s_dims, s_st, 16, true, false);
                auto op_sh = make_pw_op(api, pool, CUDNN_POINTWISE_ADD, CUDNN_DATA_INT32, -1, row_idx, shift_d, nullptr, row_sh);
                if (!shift_d || !row_sh || !op_sh) return res;
                ops.push_back(op_sh);
                lhs_row = row_sh;
                used_shift = true;
            }

            auto pred_d = make_tensor_4d(api, pool, 105, CUDNN_DATA_BOOLEAN, s_dims, s_st, 16, true, false);
            auto neg_inf_d = make_tensor_4d(api, pool, 6, CUDNN_DATA_FLOAT, one_dims, one_st, 4, false, true);
            auto s_masked = make_tensor_4d(api, pool, 106, CUDNN_DATA_FLOAT, s_dims, s_st, 16, true, false);
            auto op_cmp = make_pw_op(api, pool, CUDNN_POINTWISE_CMP_GE, CUDNN_DATA_INT32, -1, lhs_row, col_idx, nullptr, pred_d);
            auto op_sel = make_pw_op(api, pool, CUDNN_POINTWISE_BINARY_SELECT, CUDNN_DATA_FLOAT, -1, s_scaled, neg_inf_d, pred_d, s_masked);
            if (!pred_d || !neg_inf_d || !s_masked || !op_cmp || !op_sel) return res;
            ops.push_back(op_cmp);
            ops.push_back(op_sel);
            s_for_softmax = s_masked;
            used_neg_inf = true;
        }

        auto m_max = make_tensor_4d(api, pool, 110, CUDNN_DATA_FLOAT, red_dims, red_st, 16, true, false);
        auto s_sub = make_tensor_4d(api, pool, 111, CUDNN_DATA_FLOAT, s_dims, s_st, 16, true, false);
        auto p_exp = make_tensor_4d(api, pool, 112, CUDNN_DATA_FLOAT, s_dims, s_st, 16, true, false);
        auto l_sum = make_tensor_4d(api, pool, 113, CUDNN_DATA_FLOAT, red_dims, red_st, 16, true, false);
        auto l_inv = make_tensor_4d(api, pool, 114, CUDNN_DATA_FLOAT, red_dims, red_st, 16, true, false);
        auto p_io = make_tensor_4d(api, pool, 115, io_dtype, s_dims, s_st, 16, true, false);
        if (!m_max || !s_sub || !p_exp || !l_sum || !l_inv || !p_io) return res;

        auto op_max = make_reduce_op(api, pool, CUDNN_REDUCE_TENSOR_MAX, s_for_softmax, m_max);
        auto op_sub = make_pw_op(api, pool, CUDNN_POINTWISE_SUB, CUDNN_DATA_FLOAT, -1, s_for_softmax, m_max, nullptr, s_sub);
        auto op_exp = make_pw_op(api, pool, CUDNN_POINTWISE_EXP, CUDNN_DATA_FLOAT, -1, s_sub, nullptr, nullptr, p_exp);
        auto op_sum = make_reduce_op(api, pool, CUDNN_REDUCE_TENSOR_ADD, p_exp, l_sum);
        auto op_rcp = make_pw_op(api, pool, CUDNN_POINTWISE_RECIPROCAL, CUDNN_DATA_FLOAT, -1, l_sum, nullptr, nullptr, l_inv);
        auto op_mul = make_pw_op(api, pool, CUDNN_POINTWISE_MUL, CUDNN_DATA_FLOAT, -1, p_exp, l_inv, nullptr, p_io);
        auto op_bmm2 = make_matmul_op(api, pool, p_io, v_d, o_d);
        if (!op_max || !op_sub || !op_exp || !op_sum || !op_rcp || !op_mul || !op_bmm2) return res;

        ops.push_back(op_max);
        ops.push_back(op_sub);
        ops.push_back(op_exp);
        ops.push_back(op_sum);
        ops.push_back(op_rcp);
        ops.push_back(op_mul);
        ops.push_back(op_bmm2);

        auto opg = pool.create(CUDNN_BACKEND_OPERATIONGRAPH_DESCRIPTOR);
        if (!opg) return res;
        if (api.set_attr(opg, CUDNN_ATTR_OPERATIONGRAPH_HANDLE, CUDNN_TYPE_HANDLE, 1, &handle) != CUDNN_STATUS_SUCCESS ||
            api.set_attr(opg, CUDNN_ATTR_OPERATIONGRAPH_OPS, CUDNN_TYPE_BACKEND_DESCRIPTOR, static_cast<int64_t>(ops.size()), ops.data()) != CUDNN_STATUS_SUCCESS ||
            api.backend_finalize(opg) != CUDNN_STATUS_SUCCESS) {
            return res;
        }

        size_t ws = 0;
        if (auto plan = finalize_plan_from_opgraph(api, handle, opg, max_ws_bytes, &ws)) {
            res.supported = true;
            res.has_neg_inf_uid = used_neg_inf;
            res.has_shift_uid = used_shift;
            res.exec_plan = plan;
            res.workspace_bytes = ws;
            return res;
        }
    }

    return res;
}

struct PerDeviceCudnnCache {
    std::mutex mu;
    cudnnHandle_t handle = nullptr;
    bool init_failed = false;
    std::unordered_map<SdpaPlanKey, CachedSdpaPlan, SdpaPlanKeyHash> plans;
};

static PerDeviceCudnnCache& device_cache(int dev) {
    static PerDeviceCudnnCache caches[16];
    return caches[dev & 15];
}

// Per-thread VMM workspace registered by dinkster-hal / dinkster-nn (never uses cudaMalloc).
static thread_local void* g_tls_attn_ws_ptr = nullptr;
static thread_local size_t g_tls_attn_ws_cap = 0;

} // namespace

extern "C" {

void dk_set_attention_workspace(void* ptr, size_t cap_bytes) {
    g_tls_attn_ws_ptr = ptr;
    g_tls_attn_ws_cap = cap_bytes;
}

void dk_get_attention_workspace(void** out_ptr, size_t* out_cap_bytes) {
    if (out_ptr) *out_ptr = g_tls_attn_ws_ptr;
    if (out_cap_bytes) *out_cap_bytes = g_tls_attn_ws_cap;
}

void dk_prewarm_cudnn_sdpa() {
    const auto& api = get_cudnn_api();
    if (!api.available) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(nullptr, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    auto& dc = device_cache(dev);
    std::lock_guard<std::mutex> lock(dc.mu);
    if (!dc.handle && !dc.init_failed) {
        if (api.create(&dc.handle) != CUDNN_STATUS_SUCCESS || !dc.handle) {
            dc.init_failed = true;
        }
    }
}

bool dk_has_cudnn_sdpa() {
    return get_cudnn_api().available;
}

size_t dk_cudnn_version() {
    return get_cudnn_api().version;
}

bool dk_cudnn_sdpa_fwd(
    const void* q,
    int64_t q_stride_b,
    int64_t q_stride_s,
    int64_t q_stride_h,
    const void* k,
    int64_t k_stride_b,
    int64_t k_stride_s,
    int64_t k_stride_h,
    const void* v,
    int64_t v_stride_b,
    int64_t v_stride_s,
    int64_t v_stride_h,
    void* out,
    int64_t o_stride_b,
    int64_t o_stride_s,
    int64_t o_stride_h,
    void* explicit_ws,
    size_t explicit_ws_bytes,
    int b,
    int sq,
    int skv,
    int hq,
    int hkv,
    int head_dim,
    int is_bf16,
    int is_causal,
    void* stream
) {
    const auto& api = get_cudnn_api();
    if (!api.available) return false;
    if (b <= 0 || sq <= 0 || skv <= 0 || hq <= 0 || hkv <= 0 || head_dim <= 0) return false;
    if ((hq % hkv) != 0 || (head_dim % 8) != 0 || head_dim > 256) return false;

    // Require 16-byte base pointer alignment for Tensor Core engines.
    const uintptr_t align_mask = reinterpret_cast<uintptr_t>(q)
                               | reinterpret_cast<uintptr_t>(k)
                               | reinterpret_cast<uintptr_t>(v)
                               | reinterpret_cast<uintptr_t>(out);
    if ((align_mask & 15u) != 0u) return false;

    if (b > 32768) {
        constexpr int kMaxBatch = 32768;
        const uint8_t* qb = reinterpret_cast<const uint8_t*>(q);
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(k);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(v);
        uint8_t* ob = reinterpret_cast<uint8_t*>(out);
        for (int b0 = 0; b0 < b; b0 += kMaxBatch) {
            int cb = (b - b0 < kMaxBatch) ? (b - b0) : kMaxBatch;
            if (!dk_cudnn_sdpa_fwd(
                    qb + int64_t(b0) * q_stride_b * 2, q_stride_b, q_stride_s, q_stride_h,
                    kb + int64_t(b0) * k_stride_b * 2, k_stride_b, k_stride_s, k_stride_h,
                    vb + int64_t(b0) * v_stride_b * 2, v_stride_b, v_stride_s, v_stride_h,
                    ob + int64_t(b0) * o_stride_b * 2, o_stride_b, o_stride_s, o_stride_h,
                    explicit_ws, explicit_ws_bytes,
                    cb, sq, skv, hq, hkv, head_dim, is_bf16, is_causal, stream)) {
                return false;
            }
        }
        return true;
    }

    void* ws_ptr = explicit_ws ? explicit_ws : g_tls_attn_ws_ptr;
    size_t ws_cap = explicit_ws ? explicit_ws_bytes : g_tls_attn_ws_cap;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cu_stream, &cap_status) != cudaSuccess) {
        cap_status = cudaStreamCaptureStatusNone;
    }

    SdpaPlanKey key{};
    key.q_sb = q_stride_b; key.q_ss = q_stride_s; key.q_sh = q_stride_h;
    key.k_sb = k_stride_b; key.k_ss = k_stride_s; key.k_sh = k_stride_h;
    key.v_sb = v_stride_b; key.v_ss = v_stride_s; key.v_sh = v_stride_h;
    key.o_sb = o_stride_b; key.o_ss = o_stride_s; key.o_sh = o_stride_h;
    key.b = b; key.sq = sq; key.skv = skv;
    key.hq = hq; key.hkv = hkv; key.d = head_dim;
    key.is_bf16 = is_bf16 ? 1 : 0;
    key.is_causal = is_causal ? 1 : 0;

    auto& dc = device_cache(dev);
    std::lock_guard<std::mutex> lock(dc.mu);
    if (dc.init_failed) return false;
    if (!dc.handle) {
        if (cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (api.create(&dc.handle) != CUDNN_STATUS_SUCCESS || !dc.handle) {
            dc.init_failed = true;
            return false;
        }
    }

    auto it = dc.plans.find(key);
    if (it == dc.plans.end()) {
        // Never compile a brand-new cuDNN execution plan during active CUDA stream capture.
        if (cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        if (api.set_stream(dc.handle, cu_stream) != CUDNN_STATUS_SUCCESS) {
            return false;
        }
        CachedSdpaPlan compiled = compile_sdpa_plan(api, dc.handle, key, ws_cap);
        it = dc.plans.emplace(key, compiled).first;
    }

    CachedSdpaPlan& plan = it->second;
    if (!plan.supported || !plan.exec_plan) return false;
    if (plan.workspace_bytes > ws_cap || (plan.workspace_bytes > 0 && !ws_ptr)) {
        return false;
    }

    if (api.set_stream(dc.handle, cu_stream) != CUDNN_STATUS_SUCCESS) {
        return false;
    }

    DescList vp_pool(&api);
    auto vp = vp_pool.create(CUDNN_BACKEND_VARIANT_PACK_DESCRIPTOR);
    if (!vp) return false;

    int64_t uids[7] = {1, 2, 3, 4, 5, 0, 0};
    void* ptrs[7] = {
        const_cast<void*>(q),
        const_cast<void*>(k),
        const_cast<void*>(v),
        out,
        &plan.attn_scale,
        nullptr,
        nullptr,
    };
    int64_t n_pack = 5;
    if (plan.has_neg_inf_uid) {
        uids[n_pack] = 6;
        ptrs[n_pack] = &plan.neg_inf;
        ++n_pack;
    }
    if (plan.has_shift_uid) {
        uids[n_pack] = 7;
        ptrs[n_pack] = &plan.causal_shift;
        ++n_pack;
    }

    void* ws_arg = (plan.workspace_bytes > 0) ? ws_ptr : nullptr;
    if (api.set_attr(vp, CUDNN_ATTR_VARIANT_PACK_UNIQUE_IDS, CUDNN_TYPE_INT64, n_pack, uids) != CUDNN_STATUS_SUCCESS ||
        api.set_attr(vp, CUDNN_ATTR_VARIANT_PACK_DATA_POINTERS, CUDNN_TYPE_VOID_PTR, n_pack, ptrs) != CUDNN_STATUS_SUCCESS ||
        api.set_attr(vp, CUDNN_ATTR_VARIANT_PACK_WORKSPACE, CUDNN_TYPE_VOID_PTR, 1, &ws_arg) != CUDNN_STATUS_SUCCESS ||
        api.backend_finalize(vp) != CUDNN_STATUS_SUCCESS) {
        return false;
    }

    return api.execute(dc.handle, plan.exec_plan, vp) == CUDNN_STATUS_SUCCESS;
}

} // extern "C"
