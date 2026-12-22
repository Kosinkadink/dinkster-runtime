use std::ffi::c_void;
use std::mem::{offset_of, size_of};
use std::os::windows::ffi::OsStrExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};
use std::path::Path;

#[repr(C)]
#[derive(Default)]
struct Guid {
    data1: u32,
    data2: u16,
    data3: u16,
    data4: [u8; 8],
}

const DISK_INTERFACE: Guid = Guid {
    data1: 0x53f56307,
    data2: 0xb6bf,
    data3: 0x11d0,
    data4: [0x94, 0xf2, 0x00, 0xa0, 0xc9, 0x1e, 0xfb, 0x8b],
};
const PCI_PROPERTY: Guid = Guid {
    data1: 0x3ab22e31,
    data2: 0x8264,
    data3: 0x4b4e,
    data4: [0x9a, 0xf5, 0xa8, 0xd2, 0xd8, 0xe3, 0x3e, 0x62],
};

#[repr(C)]
#[derive(Default)]
struct DeviceInterface {
    size: u32,
    guid: Guid,
    flags: u32,
    reserved: usize,
}

#[repr(C)]
#[derive(Default)]
struct DeviceInfo {
    size: u32,
    guid: Guid,
    devinst: u32,
    reserved: usize,
}

#[repr(C)]
struct PropertyKey {
    guid: Guid,
    id: u32,
}

#[repr(C)]
struct DiskExtent {
    disk: u32,
    offset: i64,
    length: i64,
}

#[repr(C)]
struct VolumeExtents {
    count: u32,
    extents: [DiskExtent; 1],
}

#[link(name = "kernel32")]
extern "system" {
    fn CreateFileW(
        path: *const u16,
        access: u32,
        share: u32,
        security: *const c_void,
        disposition: u32,
        flags: u32,
        template: RawHandle,
    ) -> RawHandle;
    fn GetFinalPathNameByHandleW(file: RawHandle, path: *mut u16, size: u32, flags: u32) -> u32;
    fn DeviceIoControl(
        file: RawHandle,
        code: u32,
        input: *const c_void,
        input_size: u32,
        output: *mut c_void,
        output_size: u32,
        returned: *mut u32,
        overlapped: *mut c_void,
    ) -> i32;
}

#[link(name = "setupapi")]
extern "system" {
    fn SetupDiGetClassDevsW(
        guid: *const Guid,
        enumerator: *const u16,
        window: RawHandle,
        flags: u32,
    ) -> RawHandle;
    fn SetupDiEnumDeviceInterfaces(
        devices: RawHandle,
        device: *const DeviceInfo,
        guid: *const Guid,
        index: u32,
        interface: *mut DeviceInterface,
    ) -> i32;
    fn SetupDiGetDeviceInterfaceDetailW(
        devices: RawHandle,
        interface: *const DeviceInterface,
        detail: *mut c_void,
        size: u32,
        required: *mut u32,
        device: *mut DeviceInfo,
    ) -> i32;
    fn SetupDiDestroyDeviceInfoList(devices: RawHandle) -> i32;
}

#[link(name = "cfgmgr32")]
extern "system" {
    fn CM_Get_DevNode_PropertyW(
        devinst: u32,
        key: *const PropertyKey,
        kind: *mut u32,
        value: *mut u8,
        size: *mut u32,
        flags: u32,
    ) -> u32;
    fn CM_Get_Parent(parent: *mut u32, devinst: u32, flags: u32) -> u32;
}

const INVALID_HANDLE: RawHandle = -1isize as RawHandle;
const NVME: u32 = 17;

fn open_existing(path: &[u16]) -> Option<OwnedHandle> {
    // Zero desired access permits metadata queries without reading model contents.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            0,
            1 | 2 | 4,
            std::ptr::null(),
            3,
            0,
            std::ptr::null_mut(),
        )
    };
    (handle != INVALID_HANDLE).then(|| unsafe { OwnedHandle::from_raw_handle(handle) })
}

fn wide(path: &Path) -> Option<Vec<u16>> {
    let mut value: Vec<_> = path.as_os_str().encode_wide().collect();
    if value.contains(&0) {
        return None;
    }
    value.push(0);
    Some(value)
}

fn query(file: &OwnedHandle, code: u32, input: &[u32], output: &mut [u32]) -> Option<usize> {
    let mut returned = 0;
    let ok = unsafe {
        DeviceIoControl(
            file.as_raw_handle(),
            code,
            input.as_ptr().cast(),
            std::mem::size_of_val(input) as u32,
            output.as_mut_ptr().cast(),
            std::mem::size_of_val(output) as u32,
            &mut returned,
            std::ptr::null_mut(),
        )
    };
    (ok != 0 && returned as usize <= std::mem::size_of_val(output)).then_some(returned as usize)
}

struct DeviceList(RawHandle);

impl Drop for DeviceList {
    fn drop(&mut self) {
        unsafe { SetupDiDestroyDeviceInfoList(self.0) };
    }
}

fn disk_devinst(number: u32) -> Option<u32> {
    let handle = unsafe {
        SetupDiGetClassDevsW(
            &DISK_INTERFACE,
            std::ptr::null(),
            std::ptr::null_mut(),
            2 | 16,
        )
    };
    if handle == INVALID_HANDLE {
        return None;
    }
    let devices = DeviceList(handle);
    let mut interface = DeviceInterface {
        size: size_of::<DeviceInterface>() as u32,
        ..Default::default()
    };
    for index in 0.. {
        if unsafe {
            SetupDiEnumDeviceInterfaces(
                devices.0,
                std::ptr::null(),
                &DISK_INTERFACE,
                index,
                &mut interface,
            )
        } == 0
        {
            return None;
        }
        let mut required = 0;
        unsafe {
            SetupDiGetDeviceInterfaceDetailW(
                devices.0,
                &interface,
                std::ptr::null_mut(),
                0,
                &mut required,
                std::ptr::null_mut(),
            );
        }
        if required < 8 {
            continue;
        }
        // The variable-length detail needs DWORD alignment; DevicePath starts at byte 4,
        // although Windows requires cbSize=8 on Win64 (6 on Win32).
        let mut detail = vec![0u32; (required as usize).div_ceil(4)];
        detail[0] = if cfg!(target_pointer_width = "64") {
            8
        } else {
            6
        };
        let mut device = DeviceInfo {
            size: size_of::<DeviceInfo>() as u32,
            ..Default::default()
        };
        if unsafe {
            SetupDiGetDeviceInterfaceDetailW(
                devices.0,
                &interface,
                detail.as_mut_ptr().cast(),
                required,
                std::ptr::null_mut(),
                &mut device,
            )
        } == 0
        {
            continue;
        }
        let path = unsafe {
            std::slice::from_raw_parts(
                detail.as_ptr().add(1).cast::<u16>(),
                (required as usize - 4) / 2,
            )
        };
        let Some(end) = path.iter().position(|&c| c == 0) else {
            continue;
        };
        let Some(disk) = open_existing(&path[..=end]) else {
            continue;
        };
        let mut number_info = [0u32; 3];
        if query(&disk, 0x002d1080, &[], &mut number_info).is_some_and(|returned| returned >= 12)
            && number_info[0] == 7
            && number_info[1] == number
        {
            return (device.devinst != 0).then_some(device.devinst);
        }
    }
    None
}

fn pci_property(devinst: u32, id: u32) -> Option<u32> {
    let key = PropertyKey {
        guid: PCI_PROPERTY,
        id,
    };
    let (mut kind, mut value, mut size) = (0, 0u32, 4);
    let status = unsafe {
        CM_Get_DevNode_PropertyW(
            devinst,
            &key,
            &mut kind,
            (&mut value as *mut u32).cast(),
            &mut size,
            0,
        )
    };
    (status == 0 && kind == 7 && size == 4).then_some(value)
}

fn nvme_link(mut devinst: u32) -> Option<(u32, u32)> {
    for _ in 0..16 {
        if pci_property(devinst, 3) == Some(1)
            && pci_property(devinst, 4) == Some(8)
            && pci_property(devinst, 5) == Some(2)
        {
            return Some((pci_property(devinst, 9)?, pci_property(devinst, 10)?));
        }
        let mut parent = 0;
        if unsafe { CM_Get_Parent(&mut parent, devinst, 0) } != 0 {
            return None;
        }
        devinst = parent;
    }
    None
}

fn disk_policy(bus: u32, link: Option<(u32, u32)>) -> Option<bool> {
    match bus {
        NVME => link.map(|pair| matches!(pair, (3, 4) | (4, 4) | (5, 2) | (5, 4))),
        0 | 7 | 8 | 9 | 14 | 15 | 16 | 20 | 21.. => None,
        _ => Some(false),
    }
}

fn physical_disk_fast(number: u32) -> Option<bool> {
    let disk = open_existing(&wide(Path::new(&format!("\\\\.\\PhysicalDrive{number}")))?)?;
    // STORAGE_DEVICE_DESCRIPTOR: BusType at byte 28; RawDeviceProperties at 36.
    let mut descriptor = [0u32; 10];
    if query(&disk, 0x002d1400, &[0, 0, 0], &mut descriptor)? < 36 {
        return None;
    }
    let bus = descriptor[7];
    disk_policy(
        bus,
        if bus == NVME {
            nvme_link(disk_devinst(number)?)
        } else {
            None
        },
    )
}

fn disk_numbers(bytes: &[u8]) -> Option<impl Iterator<Item = u32> + '_> {
    let start = offset_of!(VolumeExtents, extents);
    let stride = size_of::<DiskExtent>();
    if bytes.len() < start {
        return None;
    }
    let count = u32::from_le_bytes(bytes[..4].try_into().ok()?) as usize;
    if count == 0 || count > (bytes.len() - start) / stride {
        return None;
    }
    Some(
        bytes[start..start + count * stride]
            .chunks_exact(stride)
            .map(|extent| u32::from_le_bytes(extent[..4].try_into().unwrap())),
    )
}

fn all_fast(results: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    let mut any = false;
    let mut unknown = false;
    for result in results {
        any = true;
        match result {
            Some(false) => return Some(false),
            None => unknown = true,
            Some(true) => {}
        }
    }
    (any && !unknown).then_some(true)
}

/// Classify actual backing disks by current NVMe PCIe links, not measured throughput.
#[allow(dead_code)]
pub(super) fn fast_storage(path: &Path) -> Option<bool> {
    let file = open_existing(&wide(path)?)?;
    let mut final_path = [0u16; 32768];
    let length = unsafe {
        GetFinalPathNameByHandleW(
            file.as_raw_handle(),
            final_path.as_mut_ptr(),
            final_path.len() as u32,
            1,
        )
    } as usize;
    let prefix: Vec<_> = "\\\\?\\Volume{".encode_utf16().collect();
    if length == 0 || length >= final_path.len() || !final_path[..length].starts_with(&prefix) {
        return None;
    }
    let end = prefix.len()
        + final_path[prefix.len()..length]
            .iter()
            .position(|&c| c == b'}' as u16)?;
    if end + 2 >= 64 {
        return None;
    }
    // A volume device is opened without the trailing slash. Following the original
    // file handle above keeps junctions and other reparse points on their target volume.
    final_path[end + 1] = 0;
    let volume = open_existing(&final_path[..end + 2])?;
    let mut extents = [0u32; 8192];
    let returned = query(&volume, 0x00560000, &[], &mut extents)?;
    let bytes = unsafe { std::slice::from_raw_parts(extents.as_ptr().cast(), returned) };
    all_fast(disk_numbers(bytes)?.map(physical_disk_fast))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_known_nvme_links_qualify() {
        for generation in 1..=6 {
            for width in [0, 1, 2, 4, 8, 16] {
                let expected = [(3, 4), (4, 4), (5, 2), (5, 4)].contains(&(generation, width));
                assert_eq!(disk_policy(NVME, Some((generation, width))), Some(expected));
            }
        }
        assert_eq!(disk_policy(NVME, None), None);
        for bus in [0, 7, 8, 9, 14, 15, 16, 20, 21, u32::MAX] {
            assert_eq!(disk_policy(bus, Some((5, 4))), None);
        }
        for bus in [1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 18, 19] {
            assert_eq!(disk_policy(bus, Some((5, 4))), Some(false));
        }
    }

    #[test]
    fn every_extent_must_be_fast_and_slow_overrides_unknown() {
        assert_eq!(all_fast([]), None);
        assert_eq!(all_fast([Some(true), Some(true)]), Some(true));
        assert_eq!(all_fast([Some(true), None]), None);
        assert_eq!(all_fast([None, Some(false)]), Some(false));
        assert_eq!(all_fast([Some(false), None]), Some(false));
        assert_eq!(all_fast([Some(true), Some(false)]), Some(false));
    }

    #[test]
    fn malformed_extent_queries_remain_unknown() {
        assert!(disk_numbers(&[]).is_none());
        let start = offset_of!(VolumeExtents, extents);
        let stride = size_of::<DiskExtent>();
        let mut bytes = vec![0u8; start + 2 * stride];
        assert!(disk_numbers(&bytes).is_none());
        bytes[..4].copy_from_slice(&2u32.to_le_bytes());
        bytes[start..start + 4].copy_from_slice(&7u32.to_le_bytes());
        bytes[start + stride..start + stride + 4].copy_from_slice(&3u32.to_le_bytes());
        assert_eq!(disk_numbers(&bytes).unwrap().collect::<Vec<_>>(), [7, 3]);
        assert!(disk_numbers(&bytes[..bytes.len() - 1]).is_none());
        bytes[..4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(disk_numbers(&bytes).is_none());
    }

    #[test]
    fn missing_paths_and_non_volume_devices_remain_unknown() {
        let missing = std::env::current_exe()
            .unwrap()
            .join("missing-checkpoint.safetensors");
        assert!(!missing.exists());
        assert_eq!(fast_storage(&missing), None);
        assert_eq!(fast_storage(Path::new("invalid\0path")), None);
        assert_eq!(fast_storage(Path::new("NUL")), None);
    }
}
