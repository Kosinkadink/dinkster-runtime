//! Kernel-mode WDDM `D3DKMT` video-memory segment telemetry for Windows (`gdi32.dll`) and WSL2
//! (`/dev/dxg` through `libdxcore.so`).
//!
//! The Local segment budget and the NonLocal (Shared GPU Memory) usage of the adapter let the
//! allocator refuse an allocation before WDDM pages device memory into system RAM, the same
//! policy `cuda/hal.cu` applies to CUDA devices.

use std::ffi::c_void;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Luid {
    low_part: u32,
    high_part: i32,
}

#[repr(C)]
struct OpenAdapterFromLuid {
    adapter_luid: Luid,
    h_adapter: u32,
}

#[repr(C)]
struct CloseAdapter {
    h_adapter: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AdapterInfo {
    h_adapter: u32,
    adapter_luid: Luid,
    num_of_sources: u32,
    present_move_regions_preferred: u32,
}

#[repr(C)]
struct EnumAdapters2 {
    num_adapters: u32,
    adapters: *mut AdapterInfo,
}

#[repr(C)]
#[derive(Default)]
struct AdapterAddress {
    bus_number: u32,
    device_number: u32,
    function_number: u32,
}

#[repr(C)]
struct QueryAdapterInfo {
    h_adapter: u32,
    kind: u32,
    private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

/// `D3DKMT_QUERYVIDEOMEMORYINFO`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VideoMemoryInfo {
    h_process: *mut c_void,
    h_adapter: u32,
    memory_segment_group: u32,
    pub budget: u64,
    pub current_usage: u64,
    pub current_reservation: u64,
    pub available_for_reservation: u64,
    physical_adapter_index: u32,
}

impl Default for VideoMemoryInfo {
    fn default() -> Self {
        Self {
            h_process: std::ptr::null_mut(),
            h_adapter: 0,
            memory_segment_group: 0,
            budget: 0,
            current_usage: 0,
            current_reservation: 0,
            available_for_reservation: 0,
            physical_adapter_index: 0,
        }
    }
}

const KMTQAITYPE_ADAPTERADDRESS: u32 = 6;

#[cfg(windows)]
macro_rules! kmt_fn {
    ($($arg:ty),*) => { unsafe extern "system" fn($($arg),*) -> i32 };
}
#[cfg(not(windows))]
macro_rules! kmt_fn {
    ($($arg:ty),*) => { unsafe extern "C" fn($($arg),*) -> i32 };
}

type FnOpenFromLuid = kmt_fn!(*mut OpenAdapterFromLuid);
type FnCloseAdapter = kmt_fn!(*const CloseAdapter);
type FnEnumAdapters2 = kmt_fn!(*mut EnumAdapters2);
type FnQueryAdapterInfo = kmt_fn!(*const QueryAdapterInfo);
type FnQueryVideoMemoryInfo = kmt_fn!(*mut VideoMemoryInfo);

/// How the adapter was reached; mirrors `WddmDriverMode` codes (`1` Windows, `2` WSL2).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Windows = 1,
    Wsl2 = 2,
}

struct Api {
    mode: Mode,
    open_from_luid: Option<FnOpenFromLuid>,
    close_adapter: Option<FnCloseAdapter>,
    enum_adapters2: Option<FnEnumAdapters2>,
    query_adapter_info: Option<FnQueryAdapterInfo>,
    query_video_memory_info: FnQueryVideoMemoryInfo,
}

#[cfg(windows)]
mod dl {
    use std::ffi::c_void;
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    pub unsafe fn open() -> *mut c_void {
        LoadLibraryA(b"gdi32.dll\0".as_ptr())
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        GetProcAddress(lib, name.as_ptr())
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
mod dl {
    use std::ffi::c_char;
    use std::ffi::c_void;
    extern "C" {
        fn dlopen(name: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(lib: *mut c_void, name: *const c_char) -> *mut c_void;
        fn access(path: *const c_char, mode: i32) -> i32;
    }
    const RTLD_LAZY: i32 = 1;
    const R_OK: i32 = 4;
    pub unsafe fn open() -> *mut c_void {
        if access(c"/dev/dxg".as_ptr(), R_OK) != 0 {
            return std::ptr::null_mut();
        }
        for p in [c"/usr/lib/wsl/lib/libdxcore.so", c"libdxcore.so"] {
            let h = dlopen(p.as_ptr(), RTLD_LAZY);
            if !h.is_null() {
                return h;
            }
        }
        std::ptr::null_mut()
    }
    pub unsafe fn sym(lib: *mut c_void, name: &[u8]) -> *mut c_void {
        dlsym(lib, name.as_ptr().cast())
    }
}

#[cfg(target_os = "macos")]
mod dl {
    use std::ffi::c_void;
    pub unsafe fn open() -> *mut c_void {
        std::ptr::null_mut()
    }
    pub unsafe fn sym(_lib: *mut c_void, _name: &[u8]) -> *mut c_void {
        std::ptr::null_mut()
    }
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| unsafe {
        if std::env::var("DK_DISABLE_WDDM_PROBE").as_deref() == Ok("1") {
            return None;
        }
        let lib = dl::open();
        if lib.is_null() {
            return None;
        }
        let mode = if cfg!(windows) {
            Mode::Windows
        } else {
            Mode::Wsl2
        };
        let get = |n: &[u8]| {
            let p = dl::sym(lib, n);
            (!p.is_null()).then_some(p)
        };
        let qvmi = get(b"D3DKMTQueryVideoMemoryInfo\0")?;
        let open_from_luid = get(b"D3DKMTOpenAdapterFromLuid\0")
            .map(|p| std::mem::transmute::<*mut c_void, FnOpenFromLuid>(p));
        let enum_adapters2 = get(b"D3DKMTEnumAdapters2\0")
            .map(|p| std::mem::transmute::<*mut c_void, FnEnumAdapters2>(p));
        if open_from_luid.is_none() && enum_adapters2.is_none() {
            return None;
        }
        Some(Api {
            mode,
            open_from_luid,
            close_adapter: get(b"D3DKMTCloseAdapter\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnCloseAdapter>(p)),
            enum_adapters2,
            query_adapter_info: get(b"D3DKMTQueryAdapterInfo\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnQueryAdapterInfo>(p)),
            query_video_memory_info: std::mem::transmute::<*mut c_void, FnQueryVideoMemoryInfo>(
                qvmi,
            ),
        })
    })
    .as_ref()
}

/// An open kernel-mode adapter handle for one Vulkan device.
pub struct Adapter {
    handle: u32,
    pub mode: Mode,
}

/// Local and NonLocal segment snapshot.
#[derive(Clone, Copy, Default)]
pub struct Segments {
    pub local: VideoMemoryInfo,
    pub nonlocal: VideoMemoryInfo,
}

impl Adapter {
    /// Opens the adapter matching the Vulkan device LUID (Windows) or, failing that, the PCI
    /// bus and device numbers (WSL2, where the guest LUID differs from the host LUID).
    pub fn open(luid: Option<[u8; 8]>, pci: Option<(u32, u32, u32, u32)>) -> Option<Self> {
        let w = api()?;
        unsafe {
            if let (Some(open), Some(bytes)) = (w.open_from_luid, luid) {
                let mut oa = OpenAdapterFromLuid {
                    adapter_luid: Luid {
                        low_part: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                        high_part: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                    },
                    h_adapter: 0,
                };
                if open(&mut oa) == 0 && oa.h_adapter != 0 {
                    return Some(Self {
                        handle: oa.h_adapter,
                        mode: w.mode,
                    });
                }
            }
            let (enum2, qai) = (w.enum_adapters2?, w.query_adapter_info?);
            let (_, bus, dev, _) = pci?;
            let mut ea = EnumAdapters2 {
                num_adapters: 0,
                adapters: std::ptr::null_mut(),
            };
            if enum2(&mut ea) != 0 || ea.num_adapters == 0 || ea.num_adapters > 64 {
                return None;
            }
            let mut list = vec![AdapterInfo::default(); ea.num_adapters as usize];
            ea.adapters = list.as_mut_ptr();
            if enum2(&mut ea) != 0 {
                return None;
            }
            let mut winner = None;
            for a in list.iter().take(ea.num_adapters as usize) {
                if a.h_adapter == 0 {
                    continue;
                }
                let mut addr = AdapterAddress::default();
                let q = QueryAdapterInfo {
                    h_adapter: a.h_adapter,
                    kind: KMTQAITYPE_ADAPTERADDRESS,
                    private_driver_data: (&mut addr as *mut AdapterAddress).cast(),
                    private_driver_data_size: std::mem::size_of::<AdapterAddress>() as u32,
                };
                if winner.is_none()
                    && qai(&q) == 0
                    && addr.bus_number == bus
                    && addr.device_number == dev
                {
                    winner = Some(a.h_adapter);
                } else if let Some(close) = w.close_adapter {
                    close(&CloseAdapter {
                        h_adapter: a.h_adapter,
                    });
                }
            }
            winner.map(|handle| Self {
                handle,
                mode: w.mode,
            })
        }
    }

    pub fn query(&self) -> Option<Segments> {
        let w = api()?;
        let mut local = VideoMemoryInfo {
            h_adapter: self.handle,
            memory_segment_group: 0,
            ..Default::default()
        };
        if unsafe { (w.query_video_memory_info)(&mut local) } != 0 {
            return None;
        }
        let mut nonlocal = VideoMemoryInfo {
            h_adapter: self.handle,
            memory_segment_group: 1,
            ..Default::default()
        };
        if unsafe { (w.query_video_memory_info)(&mut nonlocal) } != 0 {
            nonlocal = VideoMemoryInfo::default();
        }
        Some(Segments { local, nonlocal })
    }
}

impl Drop for Adapter {
    fn drop(&mut self) {
        if let Some(close) = api().and_then(|w| w.close_adapter) {
            unsafe {
                close(&CloseAdapter {
                    h_adapter: self.handle,
                })
            };
        }
    }
}

// SAFETY: the adapter handle is a kernel-mode integer handle usable from any thread.
unsafe impl Send for Adapter {}
unsafe impl Sync for Adapter {}
unsafe impl Send for VideoMemoryInfo {}
unsafe impl Sync for VideoMemoryInfo {}
