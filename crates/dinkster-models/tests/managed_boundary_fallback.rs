//! A workspace gives a layout up for the next one only when the device has no room for
//! it. A layout that fails for another reason is the call's error, whatever layouts are
//! left: a smaller layout is no answer to a system that would not map memory the budget
//! allows.
//!
//! The failure is made by lowering the process's address-space limit around one call, so
//! this file holds that one test and shares its process with nothing else.
#![cfg(target_os = "linux")]

use dinkster_hal::{
    BackendKind, ComputeBackend, CudaBackend, DeviceMemoryRefused, ManagedWorkspace,
    WorkspaceLayout,
};
use std::sync::Arc;

const MIB: usize = 1 << 20;
const GIB: usize = 1 << 30;

/// Address space the process has mapped now, as the kernel reports it in kibibytes.
fn mapped_address_space() -> u64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap();
    let size = status
        .lines()
        .find_map(|line| line.strip_prefix("VmSize:"))
        .expect("/proc/self/status has no VmSize");
    let kib: u64 = size
        .trim()
        .strip_suffix("kB")
        .expect("VmSize is not in kB")
        .trim()
        .parse()
        .unwrap();
    kib * 1024
}

/// Runs `call` with room for `room` more bytes of address space and no more.
fn with_address_space_for<T>(room: usize, call: impl FnOnce() -> T) -> T {
    let mut was = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    assert_eq!(unsafe { libc::getrlimit(libc::RLIMIT_AS, &mut was) }, 0);
    let lowered = libc::rlimit {
        rlim_cur: (mapped_address_space() + room as u64) as libc::rlim_t,
        rlim_max: was.rlim_max,
    };
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &lowered) }, 0);
    let result = call();
    assert_eq!(unsafe { libc::setrlimit(libc::RLIMIT_AS, &was) }, 0);
    result
}

#[test]
fn a_layout_the_system_will_not_map_is_the_calls_error_whatever_layouts_are_left() {
    let _device = dinkster_hal::device_test_guard();
    let backend: Arc<CudaBackend> = CudaBackend::open_kind(BackendKind::Cpu, 0, 16 * GIB).unwrap();
    let small = WorkspaceLayout {
        device_bytes: 16 * MIB,
        host_bytes: 0,
    };
    let large = WorkspaceLayout {
        device_bytes: 4 * GIB,
        host_bytes: 0,
    };

    // With room for one more gibibyte of address space the small layout maps, so a
    // workspace that went on to it after the large one failed would be seen to.
    with_address_space_for(GIB, || {
        let mut workspace = ManagedWorkspace::new(&backend);
        let placement = workspace.place(&[small]).unwrap();
        assert_eq!(placement.layout, 0);
        assert_eq!(workspace.mapped_bytes(), 16 * MIB);
    });
    assert_eq!(backend.allocated_vram_bytes(), 0);

    // The budget and the pool both have room for the large layout, so it is asked of
    // the device and not passed over by arithmetic.
    let mut workspace = ManagedWorkspace::new(&backend);
    assert!(workspace.could_fit(large.device_bytes));
    let outcome =
        with_address_space_for(GIB, || workspace.place(&[large, small]).map(|p| p.layout));
    let failed = match outcome {
        Ok(layout) => panic!(
            "the system would not map the first layout and the workspace took layout {layout} \
             instead, holding {} bytes",
            workspace.mapped_bytes()
        ),
        Err(failed) => failed,
    };
    assert!(
        !failed.is::<DeviceMemoryRefused>(),
        "a mapping the system refused within the budget was reported as the device having \
         no room: {failed:#}"
    );
    assert_eq!(workspace.mapped_bytes(), 0);
    assert_eq!(backend.allocated_vram_bytes(), 0);
    let refusals = backend.pool().stats().refused;

    // The device having no room is the other case, and does send the call on: with a
    // budget below the large layout the workspace takes the small one, and no refusal
    // is counted because the work had a layout left.
    let running = ManagedWorkspace::with_bytes(&backend, 4 * GIB).unwrap();
    backend.set_budget_bytes(4 * GIB + 64 * MIB);
    assert!(workspace.could_fit(large.device_bytes));
    let placement = workspace.place(&[large, small]).unwrap();
    assert_eq!(placement.layout, 1);
    assert_eq!(workspace.mapped_bytes(), 16 * MIB);
    assert_eq!(backend.pool().stats().refused, refusals);
    drop((placement, workspace, running));
    assert_eq!(backend.allocated_vram_bytes(), 0);
}
