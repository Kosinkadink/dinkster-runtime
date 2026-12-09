// The HIP runtime entry points that compiled HIP host code calls, implemented by loading the HIP
// runtime at run time. Nothing in the kernel library links against ROCm, so a machine without it
// still starts; a launch there fails with hipErrorNotInitialized.
//
// Kernel and device-variable registrations made by static constructors are recorded and replayed
// into the runtime when it is first needed. The runtime is opened with the same search order as
// the HAL (crates/dinkster-hal/src/rocm/hip.rs), so both use one loaded instance.
//
// Device queries report compute capability 8.0: the kernels then pick the sm_80 code paths whose
// PTX dk_ptx.h implements.
//
// Compiled with -fvisibility=hidden, so none of these symbols leave the final binary.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace {

struct Dim3 {
    uint32_t x, y, z;
};
typedef int HipError;
typedef void* HipStream;
const HipError kHipSuccess = 0;
const HipError kHipErrorNotInitialized = 3;
const int kAttrComputeCapabilityMajor = 23;
const int kAttrComputeCapabilityMinor = 61;
// Offsets of `major` / `minor` in hipDeviceProp_tR0600.
const size_t kPropMajorOffset = 360;
const size_t kPropMinorOffset = 364;
const int kReportedMajor = 8;
const int kReportedMinor = 0;

struct FatBinary {
    const void* data;
    void** real;
};
struct FunctionReg {
    FatBinary* fat;
    const void* host_function;
    char* device_function;
    const char* device_name;
    unsigned int thread_limit;
    void* tid;
    void* bid;
    Dim3* block_dim;
    Dim3* grid_dim;
    int* w_size;
};
struct VarReg {
    FatBinary* fat;
    void* var;
    char* host_var;
    char* device_var;
    int ext;
    size_t size;
    int constant;
    int global;
};

typedef void** (*FnRegisterFatBinary)(const void*);
typedef void (*FnRegisterFunction)(void**, const void*, char*, const char*, unsigned int, void*, void*, Dim3*, Dim3*,
                                   int*);
typedef void (*FnRegisterVar)(void**, void*, char*, char*, int, size_t, int, int);
typedef HipError (*FnPushCall)(Dim3, Dim3, size_t, HipStream);
typedef HipError (*FnPopCall)(Dim3*, Dim3*, size_t*, HipStream*);
typedef HipError (*FnLaunchKernel)(const void*, Dim3, Dim3, void**, size_t, HipStream);
typedef HipError (*FnGetDevice)(int*);
typedef HipError (*FnStreamIsCapturing)(HipStream, int*);
typedef HipError (*FnGetDeviceProperties)(void*, int);
typedef HipError (*FnFuncSetAttribute)(const void*, int, int);
typedef HipError (*FnDeviceGetAttribute)(int*, int, int);
typedef HipError (*FnMemsetAsync)(void*, int, size_t, HipStream);
typedef HipError (*FnGetLastError)();
typedef const char* (*FnGetErrorString)(HipError);

struct Runtime {
    bool ok = false;
    FnRegisterFatBinary register_fat_binary = nullptr;
    FnRegisterFunction register_function = nullptr;
    FnRegisterVar register_var = nullptr;
    FnPushCall push_call = nullptr;
    FnPopCall pop_call = nullptr;
    FnLaunchKernel launch_kernel = nullptr;
    FnGetDevice get_device = nullptr;
    FnStreamIsCapturing stream_is_capturing = nullptr;
    FnGetDeviceProperties get_device_properties = nullptr;
    FnFuncSetAttribute func_set_attribute = nullptr;
    FnDeviceGetAttribute device_get_attribute = nullptr;
    FnMemsetAsync memset_async = nullptr;
    FnGetLastError get_last_error = nullptr;
    FnGetErrorString get_error_string = nullptr;
};

// Constructed on first use so registrations from other translation units' static constructors
// never see an unconstructed object.
struct Registry {
    std::mutex mu;
    std::vector<FatBinary*> fats;
    std::vector<FunctionReg> functions;
    std::vector<VarReg> vars;
    bool replayed = false;
};
Registry& registry() {
    static Registry* r = new Registry();
    return *r;
}

void* open_library() {
    std::vector<std::string> names;
    if (const char* p = std::getenv("DK_HIP_LIB")) {
        if (*p) names.push_back(p);
    }
#ifdef _WIN32
    names.push_back("amdhip64_7.dll");
    names.push_back("amdhip64_6.dll");
    for (const char* var : {"HIP_PATH", "ROCM_PATH"}) {
        if (const char* root = std::getenv(var)) {
            names.push_back(std::string(root) + "\\bin\\amdhip64_7.dll");
            names.push_back(std::string(root) + "\\bin\\amdhip64_6.dll");
        }
    }
    for (const std::string& n : names) {
        if (HMODULE h = LoadLibraryA(n.c_str())) return (void*)h;
    }
#else
    names.push_back("libamdhip64.so.7");
    names.push_back("libamdhip64.so.6");
    for (const char* var : {"HIP_PATH", "ROCM_PATH"}) {
        if (const char* root = std::getenv(var)) {
            names.push_back(std::string(root) + "/lib/libamdhip64.so.7");
            names.push_back(std::string(root) + "/lib/libamdhip64.so.6");
        }
    }
    names.push_back("/opt/rocm/lib/libamdhip64.so.7");
    names.push_back("/opt/rocm/lib/libamdhip64.so.6");
    for (const std::string& n : names) {
        if (void* h = dlopen(n.c_str(), RTLD_NOW | RTLD_LOCAL)) return h;
    }
#endif
    return nullptr;
}

void* symbol(void* lib, const char* name) {
#ifdef _WIN32
    return (void*)GetProcAddress((HMODULE)lib, name);
#else
    return dlsym(lib, name);
#endif
}

Runtime load_runtime() {
    Runtime rt;
    void* lib = open_library();
    if (!lib) return rt;
#define DK_SYM(field, name)                                         \
    rt.field = reinterpret_cast<decltype(rt.field)>(symbol(lib, name)); \
    if (!rt.field) return Runtime();
    DK_SYM(register_fat_binary, "__hipRegisterFatBinary")
    DK_SYM(register_function, "__hipRegisterFunction")
    DK_SYM(register_var, "__hipRegisterVar")
    DK_SYM(push_call, "__hipPushCallConfiguration")
    DK_SYM(pop_call, "__hipPopCallConfiguration")
    DK_SYM(launch_kernel, "hipLaunchKernel")
    DK_SYM(get_device, "hipGetDevice")
    DK_SYM(stream_is_capturing, "hipStreamIsCapturing")
    DK_SYM(get_device_properties, "hipGetDevicePropertiesR0600")
    DK_SYM(func_set_attribute, "hipFuncSetAttribute")
    DK_SYM(device_get_attribute, "hipDeviceGetAttribute")
    DK_SYM(memset_async, "hipMemsetAsync")
    DK_SYM(get_last_error, "hipGetLastError")
    DK_SYM(get_error_string, "hipGetErrorString")
#undef DK_SYM
    rt.ok = true;
    return rt;
}

void replay(Registry& reg, const Runtime& rt) {
    for (FatBinary* f : reg.fats) {
        if (!f->real) f->real = rt.register_fat_binary(f->data);
    }
    for (const FunctionReg& r : reg.functions) {
        rt.register_function(r.fat->real, r.host_function, r.device_function, r.device_name, r.thread_limit, r.tid,
                             r.bid, r.block_dim, r.grid_dim, r.w_size);
    }
    for (const VarReg& v : reg.vars) {
        rt.register_var(v.fat->real, v.var, v.host_var, v.device_var, v.ext, v.size, v.constant, v.global);
    }
    reg.replayed = true;
}

const Runtime& runtime() {
    static Runtime rt;
    static std::once_flag once;
    std::call_once(once, [] {
        rt = load_runtime();
        if (rt.ok) {
            Registry& reg = registry();
            std::lock_guard<std::mutex> lock(reg.mu);
            replay(reg, rt);
        }
    });
    return rt;
}

}  // namespace

extern "C" {

void** __hipRegisterFatBinary(const void* data) {
    Registry& reg = registry();
    FatBinary* f = new FatBinary{data, nullptr};
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.fats.push_back(f);
    return reinterpret_cast<void**>(f);
}

void __hipRegisterFunction(void** modules, const void* host_function, char* device_function, const char* device_name,
                           unsigned int thread_limit, void* tid, void* bid, Dim3* block_dim, Dim3* grid_dim,
                           int* w_size) {
    Registry& reg = registry();
    FunctionReg r{reinterpret_cast<FatBinary*>(modules), host_function, device_function, device_name, thread_limit,
                  tid, bid, block_dim, grid_dim, w_size};
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.functions.push_back(r);
}

void __hipRegisterVar(void** modules, void* var, char* host_var, char* device_var, int ext, size_t size, int constant,
                      int global) {
    Registry& reg = registry();
    VarReg v{reinterpret_cast<FatBinary*>(modules), var, host_var, device_var, ext, size, constant, global};
    std::lock_guard<std::mutex> lock(reg.mu);
    reg.vars.push_back(v);
}

// The runtime tears its own state down at exit, so code objects are not unregistered here.
void __hipUnregisterFatBinary(void** modules) { (void)modules; }

HipError __hipPushCallConfiguration(Dim3 grid, Dim3 block, size_t shared_mem, HipStream stream) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.push_call(grid, block, shared_mem, stream) : kHipErrorNotInitialized;
}

HipError __hipPopCallConfiguration(Dim3* grid, Dim3* block, size_t* shared_mem, HipStream* stream) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.pop_call(grid, block, shared_mem, stream) : kHipErrorNotInitialized;
}

HipError hipLaunchKernel(const void* function, Dim3 grid, Dim3 block, void** args, size_t shared_mem,
                         HipStream stream) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.launch_kernel(function, grid, block, args, shared_mem, stream) : kHipErrorNotInitialized;
}

HipError hipGetDevice(int* device) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.get_device(device) : kHipErrorNotInitialized;
}

HipError hipStreamIsCapturing(HipStream stream, int* status) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.stream_is_capturing(stream, status) : kHipErrorNotInitialized;
}

HipError hipGetDevicePropertiesR0600(void* prop, int device) {
    const Runtime& rt = runtime();
    if (!rt.ok) return kHipErrorNotInitialized;
    HipError e = rt.get_device_properties(prop, device);
    if (e == kHipSuccess) {
        std::memcpy(static_cast<char*>(prop) + kPropMajorOffset, &kReportedMajor, sizeof(int));
        std::memcpy(static_cast<char*>(prop) + kPropMinorOffset, &kReportedMinor, sizeof(int));
    }
    return e;
}

HipError hipFuncSetAttribute(const void* function, int attr, int value) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.func_set_attribute(function, attr, value) : kHipErrorNotInitialized;
}

HipError hipDeviceGetAttribute(int* value, int attr, int device) {
    const Runtime& rt = runtime();
    if (!rt.ok) return kHipErrorNotInitialized;
    if (attr == kAttrComputeCapabilityMajor || attr == kAttrComputeCapabilityMinor) {
        *value = attr == kAttrComputeCapabilityMajor ? kReportedMajor : kReportedMinor;
        return kHipSuccess;
    }
    return rt.device_get_attribute(value, attr, device);
}

HipError hipMemsetAsync(void* dst, int value, size_t bytes, HipStream stream) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.memset_async(dst, value, bytes, stream) : kHipErrorNotInitialized;
}

HipError hipGetLastError() {
    const Runtime& rt = runtime();
    return rt.ok ? rt.get_last_error() : kHipErrorNotInitialized;
}

const char* hipGetErrorString(HipError error) {
    const Runtime& rt = runtime();
    return rt.ok ? rt.get_error_string(error) : "HIP runtime not loaded";
}

}  // extern "C"
