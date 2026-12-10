//! Run-time binding of the HIP runtime (`libamdhip64.so.7` / `amdhip64_7.dll`).
//!
//! Nothing links against ROCm at build time: the library is opened on first use, so binaries
//! built with `--features rocm` start, test and report `device_count() == 0` on machines
//! without an AMD driver. `DK_HIP_LIB` names an explicit library path to try first.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::sync::OnceLock;

pub type HipError = c_int;
pub type HipStream = *mut c_void;
pub type HipEvent = *mut c_void;
pub type HipGraph = *mut c_void;
pub type HipGraphExec = *mut c_void;

pub const HIP_SUCCESS: HipError = 0;
pub const HIP_ERROR_NO_DEVICE: HipError = 100;
pub const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: HipError = 704;

pub const MEMCPY_H2D: c_int = 1;
pub const MEMCPY_D2H: c_int = 2;
pub const MEMCPY_D2D: c_int = 3;
pub const STREAM_NON_BLOCKING: c_uint = 1;
pub const EVENT_DISABLE_TIMING: c_uint = 2;
pub const HOST_MALLOC_PORTABLE: c_uint = 1;
pub const HOST_MALLOC_MAPPED: c_uint = 2;
pub const HOST_REGISTER_PORTABLE: c_uint = 1;
pub const STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const IPC_MEM_LAZY_ENABLE_PEER_ACCESS: c_uint = 1;

pub const MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub const MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub const MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub const MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;

pub const ATTR_INTEGRATED: c_int = 16;
pub const ATTR_PCI_BUS_ID: c_int = 67;
pub const ATTR_PCI_DEVICE_ID: c_int = 68;
pub const ATTR_WARP_SIZE: c_int = 87;
pub const ATTR_VMM_SUPPORTED: c_int = 89;

/// `hipDeviceProp_tR0600`, read as raw bytes at the offsets fixed by the HIP 6.0+ ABI.
pub const DEVICE_PROP_BYTES: usize = 1472;
pub const PROP_OFF_NAME: usize = 0;
pub const PROP_OFF_LUID: usize = 272;
pub const PROP_OFF_TOTAL_GLOBAL_MEM: usize = 288;
pub const PROP_OFF_GCN_ARCH_NAME: usize = 1160;
pub const PROP_STR_BYTES: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipIpcMemHandle {
    pub reserved: [u8; 64],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipMemLocation {
    pub kind: c_int,
    pub id: c_int,
}

#[repr(C)]
pub struct HipMemAllocationProp {
    pub alloc_type: c_int,
    pub requested_handle_type: c_int,
    pub location: HipMemLocation,
    pub win32_handle_meta_data: *mut c_void,
    pub alloc_flags: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HipMemAccessDesc {
    pub location: HipMemLocation,
    pub flags: c_int,
}

macro_rules! hip_api {
    ($($field:ident = $sym:literal : fn($($arg:ty),*) -> $ret:ty;)*) => {
        /// Entry points resolved from the HIP runtime library.
        pub struct HipApi {
            pub lib_path: String,
            $(pub $field: unsafe extern "C" fn($($arg),*) -> $ret,)*
        }

        impl HipApi {
            unsafe fn bind(lib: *mut c_void, lib_path: String) -> Result<Self, String> {
                Ok(Self {
                    lib_path,
                    $($field: {
                        let p = sys::symbol(lib, concat!($sym, "\0"));
                        if p.is_null() {
                            return Err(format!("missing HIP symbol {}", $sym));
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> $ret>(p)
                    },)*
                })
            }
        }
    };
}

hip_api! {
    init = "hipInit": fn(c_uint) -> HipError;
    get_device_count = "hipGetDeviceCount": fn(*mut c_int) -> HipError;
    get_device = "hipGetDevice": fn(*mut c_int) -> HipError;
    set_device = "hipSetDevice": fn(c_int) -> HipError;
    device_get_attribute = "hipDeviceGetAttribute": fn(*mut c_int, c_int, c_int) -> HipError;
    get_device_properties = "hipGetDevicePropertiesR0600": fn(*mut c_void, c_int) -> HipError;
    device_get_pci_bus_id = "hipDeviceGetPCIBusId": fn(*mut c_char, c_int, c_int) -> HipError;
    get_last_error = "hipGetLastError": fn() -> HipError;
    get_error_string = "hipGetErrorString": fn(HipError) -> *const c_char;
    mem_get_info = "hipMemGetInfo": fn(*mut usize, *mut usize) -> HipError;
    malloc = "hipMalloc": fn(*mut *mut c_void, usize) -> HipError;
    free = "hipFree": fn(*mut c_void) -> HipError;
    host_malloc = "hipHostMalloc": fn(*mut *mut c_void, usize, c_uint) -> HipError;
    host_free = "hipHostFree": fn(*mut c_void) -> HipError;
    host_register = "hipHostRegister": fn(*mut c_void, usize, c_uint) -> HipError;
    host_unregister = "hipHostUnregister": fn(*mut c_void) -> HipError;
    host_get_device_pointer = "hipHostGetDevicePointer": fn(*mut *mut c_void, *mut c_void, c_uint) -> HipError;
    mem_get_allocation_granularity = "hipMemGetAllocationGranularity": fn(*mut usize, *const HipMemAllocationProp, c_int) -> HipError;
    mem_address_reserve = "hipMemAddressReserve": fn(*mut *mut c_void, usize, usize, *mut c_void, u64) -> HipError;
    mem_address_free = "hipMemAddressFree": fn(*mut c_void, usize) -> HipError;
    mem_create = "hipMemCreate": fn(*mut *mut c_void, usize, *const HipMemAllocationProp, u64) -> HipError;
    mem_release = "hipMemRelease": fn(*mut c_void) -> HipError;
    mem_map = "hipMemMap": fn(*mut c_void, usize, usize, *mut c_void, u64) -> HipError;
    mem_unmap = "hipMemUnmap": fn(*mut c_void, usize) -> HipError;
    mem_set_access = "hipMemSetAccess": fn(*mut c_void, usize, *const HipMemAccessDesc, usize) -> HipError;
    memcpy_async = "hipMemcpyAsync": fn(*mut c_void, *const c_void, usize, c_int, HipStream) -> HipError;
    memcpy_2d_async = "hipMemcpy2DAsync": fn(*mut c_void, usize, *const c_void, usize, usize, usize, c_int, HipStream) -> HipError;
    memcpy_peer_async = "hipMemcpyPeerAsync": fn(*mut c_void, c_int, *const c_void, c_int, usize, HipStream) -> HipError;
    memset_async = "hipMemsetAsync": fn(*mut c_void, c_int, usize, HipStream) -> HipError;
    stream_create_with_flags = "hipStreamCreateWithFlags": fn(*mut HipStream, c_uint) -> HipError;
    stream_destroy = "hipStreamDestroy": fn(HipStream) -> HipError;
    stream_synchronize = "hipStreamSynchronize": fn(HipStream) -> HipError;
    stream_wait_event = "hipStreamWaitEvent": fn(HipStream, HipEvent, c_uint) -> HipError;
    event_create_with_flags = "hipEventCreateWithFlags": fn(*mut HipEvent, c_uint) -> HipError;
    event_destroy = "hipEventDestroy": fn(HipEvent) -> HipError;
    event_record = "hipEventRecord": fn(HipEvent, HipStream) -> HipError;
    event_synchronize = "hipEventSynchronize": fn(HipEvent) -> HipError;
    stream_begin_capture = "hipStreamBeginCapture": fn(HipStream, c_int) -> HipError;
    stream_end_capture = "hipStreamEndCapture": fn(HipStream, *mut HipGraph) -> HipError;
    graph_instantiate = "hipGraphInstantiate": fn(*mut HipGraphExec, HipGraph, *mut c_void, *mut c_char, usize) -> HipError;
    graph_launch = "hipGraphLaunch": fn(HipGraphExec, HipStream) -> HipError;
    graph_exec_destroy = "hipGraphExecDestroy": fn(HipGraphExec) -> HipError;
    graph_destroy = "hipGraphDestroy": fn(HipGraph) -> HipError;
    device_can_access_peer = "hipDeviceCanAccessPeer": fn(*mut c_int, c_int, c_int) -> HipError;
    device_enable_peer_access = "hipDeviceEnablePeerAccess": fn(c_int, c_uint) -> HipError;
    ipc_get_mem_handle = "hipIpcGetMemHandle": fn(*mut HipIpcMemHandle, *mut c_void) -> HipError;
    ipc_open_mem_handle = "hipIpcOpenMemHandle": fn(*mut *mut c_void, HipIpcMemHandle, c_uint) -> HipError;
    ipc_close_mem_handle = "hipIpcCloseMemHandle": fn(*mut c_void) -> HipError;
}

impl HipApi {
    /// Human-readable name of a HIP error code.
    pub fn error_string(&self, err: HipError) -> String {
        let p = unsafe { (self.get_error_string)(err) };
        if p.is_null() {
            return format!("hipError {err}");
        }
        unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()
    }

    /// Opens the first loadable candidate and resolves every entry point, or explains why none could be used.
    pub fn load_from(candidates: &[String]) -> Result<Self, String> {
        let mut tried = Vec::with_capacity(candidates.len());
        for path in candidates {
            let lib = unsafe { sys::open(path) };
            if lib.is_null() {
                tried.push(path.clone());
                continue;
            }
            return unsafe { Self::bind(lib, path.clone()) }
                .map_err(|e| format!("{path} is not a usable HIP runtime: {e}"));
        }
        Err(format!("HIP runtime not found (tried {})", tried.join(", ")))
    }
}

/// Candidate HIP runtime library names, most specific first.
pub fn default_candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("DK_HIP_LIB") {
        if !p.trim().is_empty() {
            out.push(p.trim().to_string());
        }
    }
    let (names, sub): (&[&str], &str) = if cfg!(windows) {
        (&["amdhip64_7.dll", "amdhip64_6.dll", "amdhip64.dll"], "bin")
    } else {
        (&["libamdhip64.so.7", "libamdhip64.so.6", "libamdhip64.so"], "lib")
    };
    out.extend(names.iter().map(|n| n.to_string()));
    let mut roots: Vec<String> = ["HIP_PATH", "ROCM_PATH"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter(|r| !r.trim().is_empty())
        .collect();
    if !cfg!(windows) {
        roots.push("/opt/rocm".to_string());
    }
    for root in roots {
        for n in names {
            out.push(
                std::path::Path::new(&root)
                    .join(sub)
                    .join(n)
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    out
}

/// The process-wide HIP runtime, initialized once (`Err` explains why HIP is unavailable).
pub fn api() -> Result<&'static HipApi, &'static str> {
    static API: OnceLock<Result<HipApi, String>> = OnceLock::new();
    API.get_or_init(|| {
        let api = HipApi::load_from(&default_candidates())?;
        let rc = unsafe { (api.init)(0) };
        if rc != HIP_SUCCESS && rc != HIP_ERROR_NO_DEVICE {
            return Err(format!("hipInit failed: {}", api.error_string(rc)));
        }
        Ok(api)
    })
    .as_ref()
    .map_err(|e| e.as_str())
}

/// Platform dynamic-library primitives (`dlopen` / `LoadLibraryA`).
pub mod sys {
    use super::*;

    #[cfg(unix)]
    extern "C" {
        fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }

    /// Opens a shared library by name or path, returning null when it cannot be loaded.
    ///
    /// # Safety
    /// Loading a library runs its initializers.
    pub unsafe fn open(path: &str) -> *mut c_void {
        let Ok(c) = CString::new(path) else {
            return std::ptr::null_mut();
        };
        #[cfg(unix)]
        {
            const RTLD_NOW: c_int = 2;
            dlopen(c.as_ptr(), RTLD_NOW)
        }
        #[cfg(windows)]
        {
            LoadLibraryA(c.as_ptr())
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = c;
            std::ptr::null_mut()
        }
    }

    /// Resolves a NUL-terminated symbol name in `lib`, returning null when absent.
    ///
    /// # Safety
    /// `lib` must be a handle returned by `open`.
    pub unsafe fn symbol(lib: *mut c_void, name_nul: &str) -> *mut c_void {
        let name = name_nul.as_ptr() as *const c_char;
        #[cfg(unix)]
        {
            dlsym(lib, name)
        }
        #[cfg(windows)]
        {
            GetProcAddress(lib, name)
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (lib, name);
            std::ptr::null_mut()
        }
    }
}
