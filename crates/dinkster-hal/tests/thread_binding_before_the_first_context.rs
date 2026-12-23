//! A thread's binding read before this layer has made its first device context.
//!
//! This file holds one test, so the test runs in a process in which no backend has been
//! opened and the driver has not been initialized when it begins.

use dinkster_hal::{BackendKind, CudaBackend, ThreadBinding};
use std::ffi::c_void;
use std::sync::mpsc::channel;

/// The address of the function called `name`, which ends in a zero byte, in the driver
/// library. The test calls the driver itself, as another library in the process would.
#[cfg(unix)]
fn driver_function(name: &[u8]) -> Option<*mut c_void> {
    use std::os::raw::c_char;
    extern "C" {
        fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }
    const RTLD_NOW: i32 = 2;
    let lib = unsafe { dlopen(b"libcuda.so.1\0".as_ptr() as *const c_char, RTLD_NOW) };
    if lib.is_null() {
        return None;
    }
    let at = unsafe { dlsym(lib, name.as_ptr() as *const c_char) };
    (!at.is_null()).then_some(at)
}

#[cfg(windows)]
fn driver_function(name: &[u8]) -> Option<*mut c_void> {
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryA(name: *const u8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const u8) -> *mut c_void;
    }
    let lib = unsafe { LoadLibraryA(b"nvcuda.dll\0".as_ptr()) };
    if lib.is_null() {
        return None;
    }
    let at = unsafe { GetProcAddress(lib, name.as_ptr()) };
    (!at.is_null()).then_some(at)
}

#[cfg(not(any(unix, windows)))]
fn driver_function(_name: &[u8]) -> Option<*mut c_void> {
    None
}

/// The driver calls the test makes, each returning the driver's status, zero for success.
#[derive(Clone, Copy)]
struct Driver {
    device: unsafe extern "system" fn(*mut i32, i32) -> i32,
    retain_primary: unsafe extern "system" fn(*mut *mut c_void, i32) -> i32,
    release_primary: unsafe extern "system" fn(i32) -> i32,
    set_current: unsafe extern "system" fn(*mut c_void) -> i32,
    current: unsafe extern "system" fn(*mut *mut c_void) -> i32,
}

impl Driver {
    fn find() -> Option<Self> {
        unsafe {
            Some(Self {
                device: std::mem::transmute(driver_function(b"cuDeviceGet\0")?),
                retain_primary: std::mem::transmute(driver_function(b"cuDevicePrimaryCtxRetain\0")?),
                release_primary: std::mem::transmute(driver_function(b"cuDevicePrimaryCtxRelease_v2\0")?),
                set_current: std::mem::transmute(driver_function(b"cuCtxSetCurrent\0")?),
                current: std::mem::transmute(driver_function(b"cuCtxGetCurrent\0")?),
            })
        }
    }

    /// The driver context the calling thread is in, as an address, zero for none, or the
    /// driver's status when it does not say.
    fn context_of_this_thread(&self) -> Result<usize, i32> {
        let mut context = std::ptr::null_mut();
        match unsafe { (self.current)(&mut context) } {
            0 => Ok(context as usize),
            status => Err(status),
        }
    }
}

/// A thread asks for its binding to be kept before any backend exists, another thread then
/// opens the first backend, and the binding is put back after that.
///
/// A thread that was in a context another library made is still in it: what it was in was
/// read from the driver, not taken to be none because this layer had made no context. A
/// thread that was in no context, and was bound to the new backend meanwhile, is in none
/// again. And a thread whose binding was asked for before the driver would say what it was
/// in keeps whatever it is in afterwards: not knowing is not taken for none.
#[test]
fn a_binding_kept_before_the_first_backend_is_put_back_after_it_was_opened() {
    let _device = dinkster_hal::device_test_guard();
    if !dinkster_hal::has_compiled_hal_driver(BackendKind::Cuda) {
        return;
    }
    let Some(driver) = Driver::find() else {
        return;
    };
    // The driver is not initialized yet and does not say what context a thread is in.
    let before_the_driver_says = driver.context_of_this_thread();
    let kept_unread = ThreadBinding::keep();
    if CudaBackend::device_count_for(BackendKind::Cuda) == 0 {
        return;
    }
    assert!(
        before_the_driver_says.is_err(),
        "the driver was to refuse to say what context a thread is in before it is initialized"
    );

    // A thread in no context has its binding kept, and waits for the first backend.
    let (kept_in_none, is_kept) = channel();
    let (opened, first_backend) = channel::<std::sync::Arc<CudaBackend>>();
    let in_none = std::thread::spawn(move || {
        let kept = ThreadBinding::keep();
        let before = driver.context_of_this_thread();
        kept_in_none.send(()).unwrap();
        let be = first_backend.recv().unwrap();
        // As a holder of host memory does with the thread of whoever asked for memory.
        be.bind_thread();
        let bound = driver.context_of_this_thread();
        drop(kept);
        (before, bound, driver.context_of_this_thread())
    });
    is_kept.recv().unwrap();

    // This thread is in a context this layer did not make, as one a library that uses
    // the device's own context puts its threads in.
    let (mut device, mut foreign) = (0i32, std::ptr::null_mut());
    unsafe {
        assert_eq!((driver.device)(&mut device, 0), 0);
        assert_eq!((driver.retain_primary)(&mut foreign, device), 0);
        assert_eq!((driver.set_current)(foreign), 0);
    }
    let foreign = foreign as usize;
    assert!(foreign != 0 && driver.context_of_this_thread() == Ok(foreign));
    let kept = ThreadBinding::keep();

    // Another thread opens the first backend.
    let be = std::thread::spawn(|| CudaBackend::open_kind(BackendKind::Cuda, 0, 1 << 30).unwrap())
        .join()
        .unwrap();

    drop(kept);
    assert_eq!(
        driver.context_of_this_thread(),
        Ok(foreign),
        "a thread lost the context it was in before the first backend was opened"
    );
    drop(kept_unread);
    assert_eq!(
        driver.context_of_this_thread(),
        Ok(foreign),
        "a thread lost its context to a binding the driver had not said anything for"
    );

    opened.send(std::sync::Arc::clone(&be)).unwrap();
    let (before, bound, after) = in_none.join().unwrap();
    assert_eq!(before, Ok(0), "the waiting thread was to be in no context");
    assert!(matches!(bound, Ok(context) if context != 0), "binding the backend put the thread in no context");
    assert_eq!(after, Ok(0), "a thread that was in no context was left in one");

    drop(be);
    unsafe {
        assert_eq!((driver.set_current)(std::ptr::null_mut()), 0);
        assert_eq!((driver.release_primary)(device), 0);
    }
}
