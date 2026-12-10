//! Runtime-loaded Level Zero (`libze_loader.so.1` / `ze_loader.dll`) and Sysman bindings.
//!
//! Only the subset of `ze_api.h` / `zes_api.h` (Level Zero 1.9+) that the XPU HAL uses is
//! declared here. Structure layouts mirror the C headers field for field.

use std::ffi::{c_char, c_void};

pub type Handle = *mut c_void;
pub type ZeResult = u32;

pub const ZE_RESULT_SUCCESS: ZeResult = 0;

pub const ZE_INIT_FLAG_GPU_ONLY: u32 = 1;
pub const ZE_DEVICE_TYPE_GPU: u32 = 1;
pub const ZE_DEVICE_PROPERTY_FLAG_INTEGRATED: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE: u32 = 1;
pub const ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY: u32 = 2;
pub const ZE_COMMAND_QUEUE_FLAG_IN_ORDER: u32 = 2;
pub const ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS: u32 = 2;
pub const ZE_COMMAND_LIST_FLAG_IN_ORDER: u32 = 8;
pub const ZE_EVENT_POOL_FLAG_HOST_VISIBLE: u32 = 1;
pub const ZE_EVENT_SCOPE_FLAG_HOST: u32 = 4;
pub const ZE_MEMORY_TYPE_UNKNOWN: u32 = 0;
pub const ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE: u32 = 1;
pub const ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE: u32 = 1;
pub const ZE_MODULE_FORMAT_NATIVE: u32 = 1;

pub const ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES: u32 = 0x3;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES: u32 = 0x6;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES: u32 = 0x7;
pub const ZE_STRUCTURE_TYPE_CONTEXT_DESC: u32 = 0xd;
pub const ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC: u32 = 0xe;
pub const ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC: u32 = 0xf;
pub const ZE_STRUCTURE_TYPE_EVENT_POOL_DESC: u32 = 0x10;
pub const ZE_STRUCTURE_TYPE_EVENT_DESC: u32 = 0x11;
pub const ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC: u32 = 0x15;
pub const ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC: u32 = 0x16;
pub const ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES: u32 = 0x17;
pub const ZE_STRUCTURE_TYPE_MODULE_DESC: u32 = 0x1b;
pub const ZE_STRUCTURE_TYPE_KERNEL_DESC: u32 = 0x1d;
pub const ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC: u32 = 0x20;
pub const ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES: u32 = 0x10008;
pub const ZE_STRUCTURE_TYPE_DEVICE_LUID_EXT_PROPERTIES: u32 = 0x1000d;
pub const ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT: u32 = 0x1000f;

pub const ZES_STRUCTURE_TYPE_PCI_PROPERTIES: u32 = 0x2;
pub const ZES_STRUCTURE_TYPE_MEM_PROPERTIES: u32 = 0xb;
pub const ZES_STRUCTURE_TYPE_MEM_STATE: u32 = 0x1e;
pub const ZES_MEM_LOC_DEVICE: u32 = 1;

#[repr(C)]
pub struct DeviceProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub device_type: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub flags: u32,
    pub subdevice_id: u32,
    pub core_clock_rate: u32,
    pub max_mem_alloc_size: u64,
    pub max_hardware_contexts: u32,
    pub max_command_queue_priority: u32,
    pub num_threads_per_eu: u32,
    pub physical_eu_simd_width: u32,
    pub num_eus_per_subslice: u32,
    pub num_subslices_per_slice: u32,
    pub num_slices: u32,
    pub timer_resolution: u64,
    pub timestamp_valid_bits: u32,
    pub kernel_timestamp_valid_bits: u32,
    pub uuid: [u8; 16],
    pub name: [c_char; 256],
}

#[repr(C)]
pub struct DeviceLuidExtProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub luid: [u8; 8],
    pub node_mask: u32,
}

#[repr(C)]
pub struct DeviceIpVersionExt {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ip_version: u32,
}

#[repr(C)]
pub struct DeviceMemoryProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_clock_rate: u32,
    pub max_bus_width: u32,
    pub total_size: u64,
    pub name: [c_char; 256],
}

#[repr(C)]
pub struct CommandQueueGroupProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub flags: u32,
    pub max_memory_fill_pattern_size: usize,
    pub num_queues: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct PciAddress {
    pub domain: u32,
    pub bus: u32,
    pub device: u32,
    pub function: u32,
}

#[repr(C)]
pub struct PciExtProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub address: PciAddress,
    pub max_speed_gen: i32,
    pub max_speed_width: i32,
    pub max_bandwidth: i64,
}

#[repr(C)]
pub struct ContextDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct CommandQueueDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub ordinal: u32,
    pub index: u32,
    pub flags: u32,
    pub mode: u32,
    pub priority: u32,
}

#[repr(C)]
pub struct CommandListDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub command_queue_group_ordinal: u32,
    pub flags: u32,
}

#[repr(C)]
pub struct EventPoolDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub count: u32,
}

#[repr(C)]
pub struct EventDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub index: u32,
    pub signal: u32,
    pub wait: u32,
}

#[repr(C)]
pub struct DeviceMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub ordinal: u32,
}

#[repr(C)]
pub struct HostMemAllocDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
}

#[repr(C)]
pub struct MemoryAllocationProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub mem_type: u32,
    pub id: u64,
    pub page_size: u64,
}

#[repr(C)]
pub struct PhysicalMemDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub size: usize,
}

#[repr(C)]
pub struct CopyRegion {
    pub origin_x: u32,
    pub origin_y: u32,
    pub origin_z: u32,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
pub struct ModuleDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub format: u32,
    pub input_size: usize,
    pub input_module: *const u8,
    pub build_flags: *const c_char,
    pub constants: *const c_void,
}

#[repr(C)]
pub struct KernelDesc {
    pub stype: u32,
    pub p_next: *const c_void,
    pub flags: u32,
    pub kernel_name: *const c_char,
}

#[repr(C)]
pub struct GroupCount {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// `ze_ipc_mem_handle_t`: 64 opaque bytes, the same size as `cudaIpcMemHandle_t`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct IpcMemHandle {
    pub data: [u8; 64],
}

#[repr(C)]
pub struct ZesPciProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub address: PciAddress,
    pub max_speed_gen: i32,
    pub max_speed_width: i32,
    pub max_bandwidth: i64,
    pub have_bandwidth_counters: u8,
    pub have_packet_counters: u8,
    pub have_replay_counters: u8,
}

#[repr(C)]
pub struct ZesMemProperties {
    pub stype: u32,
    pub p_next: *mut c_void,
    pub mem_type: u32,
    pub on_subdevice: u8,
    pub subdevice_id: u32,
    pub location: u32,
    pub physical_size: u64,
    pub bus_width: i32,
    pub num_channels: i32,
}

#[repr(C)]
pub struct ZesMemState {
    pub stype: u32,
    pub p_next: *const c_void,
    pub health: u32,
    pub free: u64,
    pub size: u64,
}

/// Dynamically opened shared library that stays loaded for the life of the process.
pub struct Library(Handle);

unsafe impl Send for Library {}
unsafe impl Sync for Library {}

#[cfg(unix)]
mod sys {
    use std::ffi::{c_char, c_int, c_void};
    #[link(name = "dl")]
    extern "C" {
        pub fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
        pub fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    pub const RTLD_NOW: c_int = 2;
}

#[cfg(windows)]
mod sys {
    use std::ffi::{c_char, c_void};
    extern "system" {
        pub fn LoadLibraryA(name: *const c_char) -> *mut c_void;
        pub fn GetProcAddress(module: *mut c_void, name: *const c_char) -> *mut c_void;
    }
}

impl Library {
    /// Opens the first library in `names` (each NUL-terminated) that the OS loader finds.
    pub fn open(names: &[&str]) -> Option<Self> {
        for name in names {
            debug_assert!(name.ends_with('\0'));
            #[cfg(unix)]
            let h = unsafe { sys::dlopen(name.as_ptr() as *const c_char, sys::RTLD_NOW) };
            #[cfg(windows)]
            let h = unsafe { sys::LoadLibraryA(name.as_ptr() as *const c_char) };
            #[cfg(not(any(unix, windows)))]
            let h: Handle = std::ptr::null_mut();
            if !h.is_null() {
                return Some(Self(h));
            }
        }
        None
    }

    /// Resolves a NUL-terminated symbol name.
    pub fn sym(&self, name: &str) -> Option<*mut c_void> {
        debug_assert!(name.ends_with('\0'));
        #[cfg(unix)]
        let p = unsafe { sys::dlsym(self.0, name.as_ptr() as *const c_char) };
        #[cfg(windows)]
        let p = unsafe { sys::GetProcAddress(self.0, name.as_ptr() as *const c_char) };
        #[cfg(not(any(unix, windows)))]
        let p: *mut c_void = std::ptr::null_mut();
        (!p.is_null()).then_some(p)
    }
}

macro_rules! ze_table {
    (
        required { $( $name:ident ( $($arg:ty),* ) ; )* }
        optional { $( $oname:ident ( $($oarg:ty),* ) ; )* }
    ) => {
        /// Level Zero entry points resolved from the loader at runtime.
        #[allow(non_snake_case)]
        pub struct ZeApi {
            _lib: Library,
            $( pub $name: unsafe extern "C" fn($($arg),*) -> ZeResult, )*
            $( pub $oname: Option<unsafe extern "C" fn($($oarg),*) -> ZeResult>, )*
        }

        impl ZeApi {
            /// Resolves every required symbol; returns `None` when the loader is too old.
            pub fn load(lib: Library) -> Option<Self> {
                unsafe {
                    Some(Self {
                        $( $name: std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> ZeResult>(
                            lib.sym(concat!(stringify!($name), "\0"))?,
                        ), )*
                        $( $oname: lib.sym(concat!(stringify!($oname), "\0")).map(|p| {
                            std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($oarg),*) -> ZeResult>(p)
                        }), )*
                        _lib: lib,
                    })
                }
            }
        }
    };
}

ze_table! {
    required {
        zeInit(u32);
        zeDriverGet(*mut u32, *mut Handle);
        zeDeviceGet(Handle, *mut u32, *mut Handle);
        zeDeviceGetProperties(Handle, *mut DeviceProperties);
        zeDeviceGetMemoryProperties(Handle, *mut u32, *mut DeviceMemoryProperties);
        zeDeviceGetCommandQueueGroupProperties(Handle, *mut u32, *mut CommandQueueGroupProperties);
        zeDriverGetExtensionFunctionAddress(Handle, *const c_char, *mut *mut c_void);
        zeContextCreate(Handle, *const ContextDesc, *mut Handle);
        zeContextDestroy(Handle);
        zeCommandListCreateImmediate(Handle, Handle, *const CommandQueueDesc, *mut Handle);
        zeCommandListCreate(Handle, Handle, *const CommandListDesc, *mut Handle);
        zeCommandListClose(Handle);
        zeCommandListDestroy(Handle);
        zeCommandListAppendMemoryCopy(Handle, *mut c_void, *const c_void, usize, Handle, u32, *mut Handle);
        zeCommandListAppendMemoryCopyRegion(
            Handle, *mut c_void, *const CopyRegion, u32, u32, *const c_void, *const CopyRegion, u32, u32, Handle, u32, *mut Handle
        );
        zeCommandListAppendMemoryFill(Handle, *mut c_void, *const c_void, usize, usize, Handle, u32, *mut Handle);
        zeCommandListAppendSignalEvent(Handle, Handle);
        zeCommandListAppendWaitOnEvents(Handle, u32, *mut Handle);
        zeCommandListAppendEventReset(Handle, Handle);
        zeCommandListHostSynchronize(Handle, u64);
        zeCommandQueueCreate(Handle, Handle, *const CommandQueueDesc, *mut Handle);
        zeCommandQueueExecuteCommandLists(Handle, u32, *mut Handle, Handle);
        zeCommandQueueSynchronize(Handle, u64);
        zeCommandQueueDestroy(Handle);
        zeEventPoolCreate(Handle, *const EventPoolDesc, u32, *mut Handle, *mut Handle);
        zeEventPoolDestroy(Handle);
        zeEventCreate(Handle, *const EventDesc, *mut Handle);
        zeEventDestroy(Handle);
        zeEventHostSynchronize(Handle, u64);
        zeEventHostReset(Handle);
        zeMemAllocDevice(Handle, *const DeviceMemAllocDesc, usize, usize, Handle, *mut *mut c_void);
        zeMemAllocHost(Handle, *const HostMemAllocDesc, usize, usize, *mut *mut c_void);
        zeMemFree(Handle, *mut c_void);
        zeMemGetAllocProperties(Handle, *const c_void, *mut MemoryAllocationProperties, *mut Handle);
        zeVirtualMemQueryPageSize(Handle, Handle, usize, *mut usize);
        zeVirtualMemReserve(Handle, *const c_void, usize, *mut *mut c_void);
        zeVirtualMemFree(Handle, *const c_void, usize);
        zePhysicalMemCreate(Handle, Handle, *mut PhysicalMemDesc, *mut Handle);
        zePhysicalMemDestroy(Handle, Handle);
        zeVirtualMemMap(Handle, *const c_void, usize, Handle, usize, u32);
        zeVirtualMemUnmap(Handle, *const c_void, usize);
        zeMemGetIpcHandle(Handle, *const c_void, *mut IpcMemHandle);
        zeMemOpenIpcHandle(Handle, Handle, IpcMemHandle, u32, *mut *mut c_void);
        zeMemCloseIpcHandle(Handle, *const c_void);
        zeModuleCreate(Handle, Handle, *const ModuleDesc, *mut Handle, *mut Handle);
        zeModuleDestroy(Handle);
        zeModuleBuildLogGetString(Handle, *mut usize, *mut c_char);
        zeModuleBuildLogDestroy(Handle);
        zeKernelCreate(Handle, *const KernelDesc, *mut Handle);
        zeKernelDestroy(Handle);
        zeKernelSetGroupSize(Handle, u32, u32, u32);
        zeKernelSetArgumentValue(Handle, u32, usize, *const c_void);
        zeCommandListAppendLaunchKernel(Handle, Handle, *const GroupCount, Handle, u32, *mut Handle);
    }
    optional {
        zeDevicePciGetPropertiesExt(Handle, *mut PciExtProperties);
        zeCommandListImmediateAppendCommandListsExp(Handle, u32, *mut Handle, Handle, u32, *mut Handle);
        zesInit(u32);
        zesDriverGet(*mut u32, *mut Handle);
        zesDeviceGet(Handle, *mut u32, *mut Handle);
        zesDevicePciGetProperties(Handle, *mut ZesPciProperties);
        zesDeviceEnumMemoryModules(Handle, *mut u32, *mut Handle);
        zesMemoryGetProperties(Handle, *mut ZesMemProperties);
        zesMemoryGetState(Handle, *mut ZesMemState);
    }
}

/// Driver extension that lets the copy engines DMA directly from ordinary host pages.
pub type FnImportExternalPointer = unsafe extern "C" fn(Handle, *mut c_void, usize) -> ZeResult;
pub type FnReleaseImportedPointer = unsafe extern "C" fn(Handle, *mut c_void) -> ZeResult;

/// Loader library names tried in order.
#[cfg(windows)]
pub const LOADER_NAMES: &[&str] = &["ze_loader.dll\0"];
#[cfg(not(windows))]
pub const LOADER_NAMES: &[&str] = &["libze_loader.so.1\0", "libze_loader.so\0"];
