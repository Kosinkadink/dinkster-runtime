//! Kernel-mode WDDM video-memory telemetry (`D3DKMTQueryVideoMemoryInfo`) for Radeon GPUs on
//! Windows (`gdi32.dll`) and WSL2 (`/dev/dxg` + `libdxcore.so`).
//!
//! Querying the kernel-mode adapter bypasses DXGI session enumeration, so Local / NonLocal segment
//! telemetry works the same in console, RDP, Session 0 services and WSL2 guests. Adapters are
//! matched by LUID first and by PCI bus / device second (WSL2 guests see a per-VM LUID).

use super::hip::sys;
use std::ffi::c_void;
use std::sync::OnceLock;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Luid {
    low_part: u32,
    high_part: i32,
}

#[repr(C)]
#[derive(Default)]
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

const KMTQAITYPE_ADAPTERADDRESS: u32 = 6;
const SEGMENT_GROUP_LOCAL: u32 = 0;
const SEGMENT_GROUP_NON_LOCAL: u32 = 1;

/// One `D3DKMT_QUERYVIDEOMEMORYINFO` result for a segment group.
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

type FnOpenFromLuid = unsafe extern "system" fn(*mut OpenAdapterFromLuid) -> i32;
type FnClose = unsafe extern "system" fn(*const CloseAdapter) -> i32;
type FnEnum2 = unsafe extern "system" fn(*mut EnumAdapters2) -> i32;
type FnQueryAdapterInfo = unsafe extern "system" fn(*const QueryAdapterInfo) -> i32;
type FnQueryVidMem = unsafe extern "system" fn(*mut VideoMemoryInfo) -> i32;

struct Api {
    mode: i32,
    open_from_luid: Option<FnOpenFromLuid>,
    close_adapter: Option<FnClose>,
    enum_adapters2: Option<FnEnum2>,
    query_adapter_info: Option<FnQueryAdapterInfo>,
    query_vidmem: FnQueryVidMem,
}

fn api() -> Option<&'static Api> {
    static API: OnceLock<Option<Api>> = OnceLock::new();
    API.get_or_init(|| {
        if std::env::var("DK_DISABLE_WDDM_PROBE").as_deref() == Ok("1") {
            return None;
        }
        let (lib, mode) = open_library()?;
        unsafe {
            let sym = |n: &str| {
                let p = sys::symbol(lib, n);
                (!p.is_null()).then_some(p)
            };
            let query_vidmem = sym("D3DKMTQueryVideoMemoryInfo\0")?;
            let open_from_luid = sym("D3DKMTOpenAdapterFromLuid\0");
            let enum_adapters2 = sym("D3DKMTEnumAdapters2\0");
            if open_from_luid.is_none() && enum_adapters2.is_none() {
                return None;
            }
            Some(Api {
                mode,
                open_from_luid: open_from_luid.map(|p| std::mem::transmute::<*mut c_void, FnOpenFromLuid>(p)),
                close_adapter: sym("D3DKMTCloseAdapter\0").map(|p| std::mem::transmute::<*mut c_void, FnClose>(p)),
                enum_adapters2: enum_adapters2.map(|p| std::mem::transmute::<*mut c_void, FnEnum2>(p)),
                query_adapter_info: sym("D3DKMTQueryAdapterInfo\0")
                    .map(|p| std::mem::transmute::<*mut c_void, FnQueryAdapterInfo>(p)),
                query_vidmem: std::mem::transmute::<*mut c_void, FnQueryVidMem>(query_vidmem),
            })
        }
    })
    .as_ref()
}

fn open_library() -> Option<(*mut c_void, i32)> {
    if cfg!(windows) {
        let h = unsafe { sys::open("gdi32.dll") };
        return (!h.is_null()).then_some((h, 1));
    }
    if !std::path::Path::new("/dev/dxg").exists() {
        return None;
    }
    ["/usr/lib/wsl/lib/libdxcore.so", "libdxcore.so"]
        .iter()
        .map(|p| unsafe { sys::open(p) })
        .find(|h| !h.is_null())
        .map(|h| (h, 2))
}

/// `0` = no WDDM, `1` = native Windows `gdi32.dll`, `2` = WSL2 `/dev/dxg`.
pub fn mode() -> i32 {
    api().map_or(0, |a| a.mode)
}

/// Queries Local and NonLocal segment groups for an open adapter handle.
pub fn query_segments(h_adapter: u32) -> Option<(VideoMemoryInfo, VideoMemoryInfo)> {
    let a = api()?;
    if h_adapter == 0 {
        return None;
    }
    let mut loc = VideoMemoryInfo {
        h_adapter,
        memory_segment_group: SEGMENT_GROUP_LOCAL,
        ..Default::default()
    };
    if unsafe { (a.query_vidmem)(&mut loc) } != 0 {
        return None;
    }
    let mut nonloc = VideoMemoryInfo {
        h_adapter,
        memory_segment_group: SEGMENT_GROUP_NON_LOCAL,
        ..Default::default()
    };
    if unsafe { (a.query_vidmem)(&mut nonloc) } != 0 {
        nonloc = VideoMemoryInfo::default();
    }
    Some((loc, nonloc))
}

pub fn close_adapter(h_adapter: u32) {
    if let Some(close) = api().and_then(|a| a.close_adapter) {
        if h_adapter != 0 {
            let ca = CloseAdapter { h_adapter };
            unsafe { close(&ca) };
        }
    }
}

/// Opens the WDDM adapter for a HIP device by LUID, then by PCI bus / device.
/// Returns `(adapter_handle, mode)` or `None` when no WDDM adapter matches.
pub fn open_adapter(luid: Option<[u8; 8]>, pci_bus: i32, pci_dev: i32) -> Option<(u32, i32)> {
    let a = api()?;
    if let (Some(open), Some(bytes)) = (a.open_from_luid, luid) {
        if bytes != [0u8; 8] {
            let mut oa = OpenAdapterFromLuid {
                adapter_luid: Luid {
                    low_part: u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]),
                    high_part: i32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]),
                },
                h_adapter: 0,
            };
            if unsafe { open(&mut oa) } == 0 && oa.h_adapter != 0 {
                return Some((oa.h_adapter, a.mode));
            }
        }
    }
    let enum2 = a.enum_adapters2?;
    let mut ea = EnumAdapters2 {
        num_adapters: 0,
        adapters: std::ptr::null_mut(),
    };
    if unsafe { enum2(&mut ea) } != 0 || ea.num_adapters == 0 || ea.num_adapters > 64 {
        return None;
    }
    let mut list = vec![AdapterInfo::default(); ea.num_adapters as usize];
    ea.adapters = list.as_mut_ptr();
    if unsafe { enum2(&mut ea) } != 0 {
        return None;
    }
    let mut matched = 0u32;
    let mut fallback_discrete = 0u32;
    for info in list.iter().take(ea.num_adapters as usize) {
        let h = info.h_adapter;
        if h == 0 {
            continue;
        }
        let mut is_match = false;
        if let (Some(qai_fn), true) = (a.query_adapter_info, pci_bus >= 0 && pci_dev >= 0) {
            let mut addr = AdapterAddress::default();
            let qai = QueryAdapterInfo {
                h_adapter: h,
                kind: KMTQAITYPE_ADAPTERADDRESS,
                private_driver_data: (&mut addr as *mut AdapterAddress).cast(),
                private_driver_data_size: std::mem::size_of::<AdapterAddress>() as u32,
            };
            is_match = unsafe { qai_fn(&qai) } == 0
                && addr.bus_number as i32 == pci_bus
                && addr.device_number as i32 == pci_dev;
        }
        if is_match && matched == 0 {
            matched = h;
            continue;
        }
        if fallback_discrete == 0 && pci_bus < 0 {
            if let Some((loc, nonloc)) = query_segments(h) {
                if loc.budget > 0 && nonloc.budget > 0 {
                    fallback_discrete = h;
                    continue;
                }
            }
        }
        close_adapter(h);
    }
    if matched != 0 && fallback_discrete != 0 {
        close_adapter(fallback_discrete);
    }
    let winner = if matched != 0 { matched } else { fallback_discrete };
    (winner != 0).then_some((winner, a.mode))
}

/// Involuntary VRAM -> Shared GPU Memory spill: NonLocal usage above the context baseline,
/// intentional pinned host DMA buffers (2 MiB aligned) and 32 MiB of driver command rings.
pub fn spill_bytes(nonlocal_baseline: usize, raw_nonlocal_usage: u64, pinned_host_bytes: usize) -> usize {
    let pinned_aligned = (pinned_host_bytes + ((2 << 20) - 1)) & !((2usize << 20) - 1);
    let expected = nonlocal_baseline + pinned_aligned + (32 << 20);
    (raw_nonlocal_usage as usize).saturating_sub(expected)
}
