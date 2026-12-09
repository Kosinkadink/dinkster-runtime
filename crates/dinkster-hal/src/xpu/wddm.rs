//! Kernel-mode WDDM `D3DKMT` video-memory telemetry for Intel GPUs on native Windows
//! (`gdi32.dll`) and WSL2 (`/dev/dxg` through `libdxcore.so`).
//!
//! Mirrors the CUDA HAL probe: the adapter is opened by LUID first and by PCI bus/device
//! second, so Local budget/usage and NonLocal (Shared GPU Memory) usage are read the same way
//! in console, RDP and Session 0 processes.

use super::ze::Library;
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
    b_present_move_regions_preferred: u32,
}

#[repr(C)]
struct EnumAdapters2 {
    num_adapters: u32,
    p_adapters: *mut AdapterInfo,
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
    info_type: u32,
    p_private_driver_data: *mut c_void,
    private_driver_data_size: u32,
}

#[repr(C)]
struct QueryVideoMemoryInfo {
    h_process: *mut c_void,
    h_adapter: u32,
    memory_segment_group: u32,
    budget: u64,
    current_usage: u64,
    current_reservation: u64,
    available_for_reservation: u64,
    physical_adapter_index: u32,
}

const KMTQAITYPE_ADAPTERADDRESS: u32 = 6;

type FnOpenFromLuid = unsafe extern "system" fn(*mut OpenAdapterFromLuid) -> i32;
type FnCloseAdapter = unsafe extern "system" fn(*const CloseAdapter) -> i32;
type FnEnumAdapters2 = unsafe extern "system" fn(*mut EnumAdapters2) -> i32;
type FnQueryAdapterInfo = unsafe extern "system" fn(*const QueryAdapterInfo) -> i32;
type FnQueryVideoMemoryInfo = unsafe extern "system" fn(*mut QueryVideoMemoryInfo) -> i32;

struct Api {
    _lib: Library,
    /// `1` = native Windows `gdi32.dll`, `2` = WSL2 `/dev/dxg` `libdxcore.so`.
    mode: i32,
    open_from_luid: Option<FnOpenFromLuid>,
    close_adapter: Option<FnCloseAdapter>,
    enum_adapters2: Option<FnEnumAdapters2>,
    query_adapter_info: Option<FnQueryAdapterInfo>,
    query_vidmem_info: FnQueryVideoMemoryInfo,
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        if std::env::var("DK_DISABLE_WDDM_PROBE").as_deref() == Ok("1") {
            return None;
        }
        let (lib, mode) = if cfg!(windows) {
            (Library::open(&["gdi32.dll\0"])?, 1)
        } else if std::path::Path::new("/dev/dxg").exists() {
            (
                Library::open(&["/usr/lib/wsl/lib/libdxcore.so\0", "libdxcore.so\0"])?,
                2,
            )
        } else {
            return None;
        };
        unsafe {
            let open_from_luid = lib
                .sym("D3DKMTOpenAdapterFromLuid\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnOpenFromLuid>(p));
            let close_adapter = lib
                .sym("D3DKMTCloseAdapter\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnCloseAdapter>(p));
            let enum_adapters2 = lib
                .sym("D3DKMTEnumAdapters2\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnEnumAdapters2>(p));
            let query_adapter_info = lib
                .sym("D3DKMTQueryAdapterInfo\0")
                .map(|p| std::mem::transmute::<*mut c_void, FnQueryAdapterInfo>(p));
            let query_vidmem_info = std::mem::transmute::<*mut c_void, FnQueryVideoMemoryInfo>(
                lib.sym("D3DKMTQueryVideoMemoryInfo\0")?,
            );
            if open_from_luid.is_none() && enum_adapters2.is_none() {
                return None;
            }
            Some(Api {
                _lib: lib,
                mode,
                open_from_luid,
                close_adapter,
                enum_adapters2,
                query_adapter_info,
                query_vidmem_info,
            })
        }
    })
    .as_ref()
}

/// WDDM driver mode code (`0` none, `1` native Windows, `2` WSL2), matching `WddmDriverMode::from_code`.
pub fn mode() -> i32 {
    api().map(|a| a.mode).unwrap_or(0)
}

/// Local (dedicated VRAM) and NonLocal (Shared GPU Memory) segment budgets and usage.
#[derive(Debug, Clone, Copy, Default)]
pub struct Segments {
    pub local_budget: u64,
    pub local_usage: u64,
    pub nonlocal_budget: u64,
    pub nonlocal_usage: u64,
}

pub fn query_segments(h_adapter: u32) -> Option<Segments> {
    let a = api()?;
    if h_adapter == 0 {
        return None;
    }
    let q = |group: u32| {
        let mut info = QueryVideoMemoryInfo {
            h_process: std::ptr::null_mut(),
            h_adapter,
            memory_segment_group: group,
            budget: 0,
            current_usage: 0,
            current_reservation: 0,
            available_for_reservation: 0,
            physical_adapter_index: 0,
        };
        (unsafe { (a.query_vidmem_info)(&mut info) } == 0)
            .then_some((info.budget, info.current_usage))
    };
    let (local_budget, local_usage) = q(0)?;
    let (nonlocal_budget, nonlocal_usage) = q(1).unwrap_or((0, 0));
    Some(Segments {
        local_budget,
        local_usage,
        nonlocal_budget,
        nonlocal_usage,
    })
}

pub fn close_adapter(h_adapter: u32) {
    if h_adapter == 0 {
        return;
    }
    if let Some(close) = api().and_then(|a| a.close_adapter) {
        let ca = CloseAdapter { h_adapter };
        unsafe { close(&ca) };
    }
}

/// Opens the WDDM adapter for a Level Zero device by LUID, then by PCI bus/device number.
/// Returns `(adapter_handle, mode)` or `(0, 0)` when no adapter matches.
pub fn open_adapter(luid: Option<[u8; 8]>, pci_bus_device: Option<(u32, u32)>) -> (u32, i32) {
    let Some(a) = api() else {
        return (0, 0);
    };
    if let (Some(open), Some(bytes)) = (a.open_from_luid, luid) {
        if bytes.iter().any(|&b| b != 0) {
            let mut oa = OpenAdapterFromLuid {
                adapter_luid: Luid {
                    low_part: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    high_part: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                },
                h_adapter: 0,
            };
            if unsafe { open(&mut oa) } == 0 && oa.h_adapter != 0 {
                return (oa.h_adapter, a.mode);
            }
        }
    }
    // WSL2 guests see per-VM LUIDs, so the PCI bus/device pair is the reliable key there.
    let (Some(enum2), Some(qai), Some((bus, dev))) =
        (a.enum_adapters2, a.query_adapter_info, pci_bus_device)
    else {
        return (0, 0);
    };
    let mut ea = EnumAdapters2 {
        num_adapters: 0,
        p_adapters: std::ptr::null_mut(),
    };
    if unsafe { enum2(&mut ea) } != 0 || ea.num_adapters == 0 || ea.num_adapters > 64 {
        return (0, 0);
    }
    let mut list = vec![AdapterInfo::default(); ea.num_adapters as usize];
    ea.p_adapters = list.as_mut_ptr();
    if unsafe { enum2(&mut ea) } != 0 {
        return (0, 0);
    }
    let mut matched = 0u32;
    for info in list.iter().take(ea.num_adapters as usize) {
        let h = info.h_adapter;
        if h == 0 {
            continue;
        }
        let mut addr = AdapterAddress::default();
        let q = QueryAdapterInfo {
            h_adapter: h,
            info_type: KMTQAITYPE_ADAPTERADDRESS,
            p_private_driver_data: (&mut addr as *mut AdapterAddress).cast(),
            private_driver_data_size: std::mem::size_of::<AdapterAddress>() as u32,
        };
        let is_match =
            unsafe { qai(&q) } == 0 && addr.bus_number == bus && addr.device_number == dev;
        if is_match && matched == 0 {
            matched = h;
        } else {
            close_adapter(h);
        }
    }
    if matched != 0 {
        (matched, a.mode)
    } else {
        (0, 0)
    }
}
