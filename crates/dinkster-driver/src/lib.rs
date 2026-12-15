//! Standalone GPU HAL + Kernel fatbin shared library (`libdinkster_driver.so` / `dinkster_driver.dll`).
//!
//! Isolates all `nvcc`-compiled CUDA fatbins and driver wrappers behind a single versioned C-ABI
//! vtable bundle (`dk_driver_get_abi_bundle`) so `dinkster-models`, `dinkster-ffi`, and CLI/test
//! binaries can compile in 100% pure Rust (`--no-default-features`, zero `nvcc` invocations) and
//! execute at native speed against a prebuilt `dinkster-driver` binary.

use dinkster_hal::vtable::{hal_vtable_for, DkDriverAbiBundle, HalDriverVtable, DK_DRIVER_ABI_VERSION};
use dinkster_hal::BackendKind;
use dinkster_kernels::vtable::{kernel_vtable_for, KernelVtable};
use std::ffi::c_void;
use std::sync::OnceLock;

struct SyncBundle(DkDriverAbiBundle);
// SAFETY: `DkDriverAbiBundle` holds immutable `'static` function-pointer vtable addresses.
unsafe impl Send for SyncBundle {}
unsafe impl Sync for SyncBundle {}

static BUNDLE: OnceLock<SyncBundle> = OnceLock::new();

#[no_mangle]
pub extern "C" fn dk_driver_get_abi_bundle() -> *const DkDriverAbiBundle {
    let bundle = BUNDLE.get_or_init(|| {
        let kinds = [
            BackendKind::Cuda,
            BackendKind::Rocm,
            BackendKind::Xpu,
            BackendKind::Metal,
            BackendKind::Vulkan,
            BackendKind::Cpu,
        ];
        let mut hal_vtables = [std::ptr::null(); 6];
        let mut kernel_vtables = [std::ptr::null(); 6];
        for (i, k) in kinds.into_iter().enumerate() {
            hal_vtables[i] = hal_vtable_for(k) as *const HalDriverVtable;
            kernel_vtables[i] = (kernel_vtable_for(k) as *const KernelVtable).cast::<c_void>();
        }
        SyncBundle(DkDriverAbiBundle {
            abi_version: DK_DRIVER_ABI_VERSION,
            hal_vtable_size: std::mem::size_of::<HalDriverVtable>() as u32,
            kernel_vtable_size: std::mem::size_of::<KernelVtable>() as u32,
            reserved: 0,
            hal_vtables,
            kernel_vtables,
        })
    });
    &bundle.0 as *const DkDriverAbiBundle
}
