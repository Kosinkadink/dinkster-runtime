//! Kernel runtime shared by the XPU HAL and the XPU kernel library.
//!
//! Both crates include this file by path, so neither depends on the other. It defines the
//! C-layout stream that crosses the seam, compiles OpenCL C programs into device-native
//! binaries through the installed Intel OpenCL driver (matched to the Level Zero device by
//! UUID), loads them as Level Zero modules once per device, and appends kernel launches to the
//! stream's current command list. Nothing here is linked at build time: the OpenCL and Level
//! Zero libraries are opened on first use, so a machine without them gets an error code.

use super::ze::*;
use std::collections::HashMap;
use std::ffi::{c_char, c_void};
use std::sync::atomic::{AtomicPtr, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

// ---------------------------------------------------------------------------------------------
// Stream ABI
// ---------------------------------------------------------------------------------------------

/// `b"DKXPUSTR"` little-endian; guards against foreign pointers passed as streams.
pub const STREAM_MAGIC: u64 = 0x5254_5355_5058_4b44;

/// C-layout stream: launches and copies are appended to `list` while holding `lock`. `list` is
/// the in-order immediate command list, or the regular command list being recorded while the
/// stream captures a graph.
#[repr(C)]
pub struct XpuStream {
    pub magic: u64,
    pub lock: AtomicU32,
    pub queue_ordinal: u32,
    pub context: Handle,
    pub device: Handle,
    pub list: AtomicPtr<c_void>,
    pub immediate: Handle,
}

unsafe impl Send for XpuStream {}
unsafe impl Sync for XpuStream {}

pub struct StreamGuard<'a>(&'a XpuStream);

impl XpuStream {
    pub fn lock(&self) -> StreamGuard<'_> {
        let mut spins = 0u32;
        while self
            .lock
            .compare_exchange_weak(0, 1, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            spins += 1;
            if spins < 64 {
                std::hint::spin_loop();
            } else {
                std::thread::yield_now();
            }
        }
        StreamGuard(self)
    }

    #[inline]
    pub fn current(&self) -> Handle {
        self.list.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_capturing(&self) -> bool {
        self.current() != self.immediate
    }
}

impl Drop for StreamGuard<'_> {
    fn drop(&mut self) {
        self.0.lock.store(0, Ordering::Release);
    }
}

/// Resolves a stream pointer handed across the seam (`None` for null or foreign pointers).
#[inline]
pub unsafe fn stream_ref<'a>(stream: *mut c_void) -> Option<&'a XpuStream> {
    let s = (stream as *const XpuStream).as_ref()?;
    (s.magic == STREAM_MAGIC).then_some(s)
}

// ---------------------------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------------------------

/// Level Zero loader or OpenCL driver missing.
pub const ERR_NO_RUNTIME: i32 = -200;
/// Null or foreign stream pointer.
pub const ERR_BAD_STREAM: i32 = -201;
/// No OpenCL device has the Level Zero device's UUID.
pub const ERR_NO_CL_DEVICE: i32 = -202;
/// The OpenCL C program did not compile (the build log goes to stderr).
pub const ERR_BUILD: i32 = -203;
/// `zeModuleCreate` or `zeKernelCreate` refused the native binary or kernel name.
pub const ERR_MODULE: i32 = -204;
/// `zeCommandListAppendLaunchKernel` or an argument setter failed.
pub const ERR_LAUNCH: i32 = -205;

// ---------------------------------------------------------------------------------------------
// OpenCL compiler
// ---------------------------------------------------------------------------------------------

type ClHandle = *mut c_void;

const CL_DEVICE_TYPE_GPU: u64 = 1 << 2;
const CL_DEVICE_UUID_KHR: u32 = 0x106a;
const CL_PROGRAM_BINARY_SIZES: u32 = 0x1165;
const CL_PROGRAM_BINARIES: u32 = 0x1166;
const CL_PROGRAM_BUILD_LOG: u32 = 0x1183;

#[allow(non_snake_case)]
struct ClApi {
    _lib: Library,
    clGetPlatformIDs: unsafe extern "system" fn(u32, *mut ClHandle, *mut u32) -> i32,
    clGetDeviceIDs: unsafe extern "system" fn(ClHandle, u64, u32, *mut ClHandle, *mut u32) -> i32,
    clGetDeviceInfo:
        unsafe extern "system" fn(ClHandle, u32, usize, *mut c_void, *mut usize) -> i32,
    clCreateContext: unsafe extern "system" fn(
        *const isize,
        u32,
        *const ClHandle,
        *const c_void,
        *mut c_void,
        *mut i32,
    ) -> ClHandle,
    clCreateProgramWithSource: unsafe extern "system" fn(
        ClHandle,
        u32,
        *const *const c_char,
        *const usize,
        *mut i32,
    ) -> ClHandle,
    clBuildProgram: unsafe extern "system" fn(
        ClHandle,
        u32,
        *const ClHandle,
        *const c_char,
        *const c_void,
        *mut c_void,
    ) -> i32,
    clGetProgramBuildInfo:
        unsafe extern "system" fn(ClHandle, ClHandle, u32, usize, *mut c_void, *mut usize) -> i32,
    clGetProgramInfo:
        unsafe extern "system" fn(ClHandle, u32, usize, *mut c_void, *mut usize) -> i32,
    clReleaseProgram: unsafe extern "system" fn(ClHandle) -> i32,
    clReleaseContext: unsafe extern "system" fn(ClHandle) -> i32,
}

unsafe impl Send for ClApi {}
unsafe impl Sync for ClApi {}

#[cfg(windows)]
const OPENCL_NAMES: &[&str] = &["OpenCL.dll\0"];
#[cfg(not(windows))]
const OPENCL_NAMES: &[&str] = &["libOpenCL.so.1\0", "libOpenCL.so\0"];

impl ClApi {
    fn load() -> Option<Self> {
        let lib = Library::open(OPENCL_NAMES)?;
        macro_rules! sym {
            ($name:literal) => {
                std::mem::transmute(lib.sym(concat!($name, "\0"))?)
            };
        }
        unsafe {
            Some(Self {
                clGetPlatformIDs: sym!("clGetPlatformIDs"),
                clGetDeviceIDs: sym!("clGetDeviceIDs"),
                clGetDeviceInfo: sym!("clGetDeviceInfo"),
                clCreateContext: sym!("clCreateContext"),
                clCreateProgramWithSource: sym!("clCreateProgramWithSource"),
                clBuildProgram: sym!("clBuildProgram"),
                clGetProgramBuildInfo: sym!("clGetProgramBuildInfo"),
                clGetProgramInfo: sym!("clGetProgramInfo"),
                clReleaseProgram: sym!("clReleaseProgram"),
                clReleaseContext: sym!("clReleaseContext"),
                _lib: lib,
            })
        }
    }

    /// Finds the OpenCL GPU device whose `CL_DEVICE_UUID_KHR` equals `uuid`.
    unsafe fn device_by_uuid(&self, uuid: &[u8; 16]) -> Option<ClHandle> {
        let mut np = 0u32;
        if (self.clGetPlatformIDs)(0, std::ptr::null_mut(), &mut np) != 0 || np == 0 {
            return None;
        }
        let mut platforms = vec![std::ptr::null_mut(); np as usize];
        if (self.clGetPlatformIDs)(np, platforms.as_mut_ptr(), &mut np) != 0 {
            return None;
        }
        for &p in platforms.iter().take(np as usize) {
            let mut nd = 0u32;
            if (self.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, 0, std::ptr::null_mut(), &mut nd) != 0
                || nd == 0
            {
                continue;
            }
            let mut devs = vec![std::ptr::null_mut(); nd as usize];
            if (self.clGetDeviceIDs)(p, CL_DEVICE_TYPE_GPU, nd, devs.as_mut_ptr(), &mut nd) != 0 {
                continue;
            }
            for &d in devs.iter().take(nd as usize) {
                let mut u = [0u8; 16];
                let rc = (self.clGetDeviceInfo)(
                    d,
                    CL_DEVICE_UUID_KHR,
                    16,
                    u.as_mut_ptr().cast(),
                    std::ptr::null_mut(),
                );
                if rc == 0 && &u == uuid {
                    return Some(d);
                }
            }
        }
        None
    }

    /// Compiles `source` for `device` and returns the device-native binary.
    unsafe fn compile(
        &self,
        device: ClHandle,
        name: &str,
        source: &str,
        options: &str,
    ) -> Result<Vec<u8>, i32> {
        let mut err = 0i32;
        let ctx = (self.clCreateContext)(
            std::ptr::null(),
            1,
            &device,
            std::ptr::null(),
            std::ptr::null_mut(),
            &mut err,
        );
        if ctx.is_null() || err != 0 {
            return Err(ERR_BUILD);
        }
        let src_ptr = source.as_ptr() as *const c_char;
        let src_len = source.len();
        let prog = (self.clCreateProgramWithSource)(ctx, 1, &src_ptr, &src_len, &mut err);
        if prog.is_null() || err != 0 {
            (self.clReleaseContext)(ctx);
            return Err(ERR_BUILD);
        }
        let opts = format!("{options}\0");
        let rc = (self.clBuildProgram)(
            prog,
            1,
            &device,
            opts.as_ptr() as *const c_char,
            std::ptr::null(),
            std::ptr::null_mut(),
        );
        let result = if rc != 0 {
            let mut len = 0usize;
            (self.clGetProgramBuildInfo)(
                prog,
                device,
                CL_PROGRAM_BUILD_LOG,
                0,
                std::ptr::null_mut(),
                &mut len,
            );
            let mut log = vec![0u8; len.max(1)];
            (self.clGetProgramBuildInfo)(
                prog,
                device,
                CL_PROGRAM_BUILD_LOG,
                log.len(),
                log.as_mut_ptr().cast(),
                std::ptr::null_mut(),
            );
            eprintln!(
                "dinkster xpu: OpenCL build of {name} failed ({rc}):\n{}",
                String::from_utf8_lossy(&log).trim_end_matches('\0')
            );
            Err(ERR_BUILD)
        } else {
            let mut size = 0usize;
            (self.clGetProgramInfo)(
                prog,
                CL_PROGRAM_BINARY_SIZES,
                std::mem::size_of::<usize>(),
                (&mut size as *mut usize).cast(),
                std::ptr::null_mut(),
            );
            let mut bin = vec![0u8; size];
            let mut bin_ptr = bin.as_mut_ptr();
            let rc = (self.clGetProgramInfo)(
                prog,
                CL_PROGRAM_BINARIES,
                std::mem::size_of::<*mut u8>(),
                (&mut bin_ptr as *mut *mut u8).cast(),
                std::ptr::null_mut(),
            );
            if rc != 0 || size == 0 {
                Err(ERR_BUILD)
            } else {
                Ok(bin)
            }
        };
        (self.clReleaseProgram)(prog);
        (self.clReleaseContext)(ctx);
        result
    }
}

// ---------------------------------------------------------------------------------------------
// Module cache and launches
// ---------------------------------------------------------------------------------------------

/// An OpenCL C program compiled on first use for each device that launches it.
pub struct Program {
    pub name: &'static str,
    pub source: &'static str,
    pub options: &'static str,
}

struct KernelSlot(Handle);

unsafe impl Send for KernelSlot {}

struct Loaded {
    module: Handle,
    kernels: Mutex<HashMap<&'static str, Arc<Mutex<KernelSlot>>>>,
}

unsafe impl Send for Loaded {}
unsafe impl Sync for Loaded {}

impl Drop for Loaded {
    fn drop(&mut self) {
        if let Some(rt) = runtime() {
            let map = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
            for k in map.values() {
                let kh = k.lock().unwrap_or_else(|e| e.into_inner()).0;
                if !kh.is_null() {
                    unsafe {
                        let _ = (rt.ze.zeKernelDestroy)(kh);
                    }
                }
            }
            drop(map);
            if !self.module.is_null() {
                unsafe {
                    let _ = (rt.ze.zeModuleDestroy)(self.module);
                }
            }
        }
    }
}

struct Runtime {
    ze: ZeApi,
    cl: Option<ClApi>,
    /// Keyed by (context, device, program address). Each kernel handle owns its own argument lock
    /// so launches of distinct kernels inside the same module never serialize on one mutex.
    modules: Mutex<HashMap<(usize, usize, usize), Arc<Loaded>>>,
    /// Cached per-device 16-wide XMX + 256-GRF support query keyed by `ze_device_handle_t`.
    xmx16_by_device: Mutex<HashMap<usize, bool>>,
}

unsafe impl Send for Runtime {}
unsafe impl Sync for Runtime {}

fn runtime() -> Option<&'static Runtime> {
    static RT: OnceLock<Option<Runtime>> = OnceLock::new();
    RT.get_or_init(|| {
        let ze = ZeApi::load(Library::open(LOADER_NAMES)?)?;
        if unsafe { (ze.zeInit)(ZE_INIT_FLAG_GPU_ONLY) } != ZE_RESULT_SUCCESS {
            return None;
        }
        Some(Runtime {
            ze,
            cl: ClApi::load(),
            modules: Mutex::new(HashMap::new()),
            xmx16_by_device: Mutex::new(HashMap::new()),
        })
    })
    .as_ref()
}

/// One kernel argument, passed by value as Level Zero requires.
#[derive(Clone, Copy)]
pub enum Arg {
    Ptr(*const c_void),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    F32(f32),
    /// Work-group local memory of this many bytes.
    Local(usize),
}

impl Arg {
    #[inline]
    pub fn ptr<T>(p: *const T) -> Self {
        Arg::Ptr(p as *const c_void)
    }

    #[inline]
    pub fn ptr_mut<T>(p: *mut T) -> Self {
        Arg::Ptr(p as *const c_void)
    }
}

impl Runtime {
    unsafe fn load(&self, stream: &XpuStream, program: &'static Program) -> Result<Arc<Loaded>, i32> {
        let key = (
            stream.context as usize,
            stream.device as usize,
            program as *const Program as usize,
        );
        if let Some(l) = self
            .modules
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return Ok(l.clone());
        }
        let cl = self.cl.as_ref().ok_or(ERR_NO_RUNTIME)?;
        let mut props: DeviceProperties = std::mem::zeroed();
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        if (self.ze.zeDeviceGetProperties)(stream.device, &mut props) != ZE_RESULT_SUCCESS {
            return Err(ERR_NO_CL_DEVICE);
        }
        let cl_dev = cl.device_by_uuid(&props.uuid).ok_or(ERR_NO_CL_DEVICE)?;
        let bin = cl.compile(cl_dev, program.name, program.source, program.options)?;
        let desc = ModuleDesc {
            stype: ZE_STRUCTURE_TYPE_MODULE_DESC,
            p_next: std::ptr::null(),
            format: ZE_MODULE_FORMAT_NATIVE,
            input_size: bin.len(),
            input_module: bin.as_ptr(),
            build_flags: std::ptr::null(),
            constants: std::ptr::null(),
        };
        let mut module = std::ptr::null_mut();
        let mut log = std::ptr::null_mut();
        let rc =
            (self.ze.zeModuleCreate)(stream.context, stream.device, &desc, &mut module, &mut log);
        if rc != ZE_RESULT_SUCCESS {
            let mut text = String::new();
            if !log.is_null() {
                let mut len = 0usize;
                (self.ze.zeModuleBuildLogGetString)(log, &mut len, std::ptr::null_mut());
                let mut buf = vec![0u8; len.max(1)];
                (self.ze.zeModuleBuildLogGetString)(log, &mut len, buf.as_mut_ptr() as *mut c_char);
                text = String::from_utf8_lossy(&buf)
                    .trim_end_matches('\0')
                    .to_string();
            }
            eprintln!(
                "dinkster xpu: zeModuleCreate for {} failed ({rc:#x}) {text}",
                program.name
            );
        }
        if !log.is_null() {
            (self.ze.zeModuleBuildLogDestroy)(log);
        }
        if rc != ZE_RESULT_SUCCESS {
            return Err(ERR_MODULE);
        }
        let mut map = self.modules.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = map.get(&key) {
            let existing = existing.clone();
            drop(map);
            let _ = (self.ze.zeModuleDestroy)(module);
            return Ok(existing);
        }
        let created = Arc::new(Loaded {
            module,
            kernels: Mutex::new(HashMap::new()),
        });
        map.insert(key, created.clone());
        Ok(created)
    }

    unsafe fn device_supports_xmx16(&self, device: Handle) -> bool {
        let key = device as usize;
        if let Some(&cached) = self
            .xmx16_by_device
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .get(&key)
        {
            return cached;
        }
        let mut ipv = DeviceIpVersionExt {
            stype: ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT,
            p_next: std::ptr::null(),
            ip_version: 0,
        };
        let mut props: DeviceProperties = std::mem::zeroed();
        props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
        props.p_next = (&mut ipv as *mut DeviceIpVersionExt).cast();
        let ok = if (self.ze.zeDeviceGetProperties)(device, &mut props) == ZE_RESULT_SUCCESS {
            super::device::ip_has_xmx16(ipv.ip_version, props.physical_eu_simd_width)
        } else {
            false
        };
        self.xmx16_by_device
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .insert(key, ok);
        ok
    }
}

impl Loaded {
    unsafe fn kernel(&self, ze: &ZeApi, name: &'static str) -> Result<Arc<Mutex<KernelSlot>>, i32> {
        let mut map = self.kernels.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(k) = map.get(name) {
            return Ok(k.clone());
        }
        let cname = format!("{name}\0");
        let desc = KernelDesc {
            stype: ZE_STRUCTURE_TYPE_KERNEL_DESC,
            p_next: std::ptr::null(),
            flags: 0,
            kernel_name: cname.as_ptr() as *const c_char,
        };
        let mut k = std::ptr::null_mut();
        if (ze.zeKernelCreate)(self.module, &desc, &mut k) != ZE_RESULT_SUCCESS {
            eprintln!("dinkster xpu: kernel {name} not found in its program");
            return Err(ERR_MODULE);
        }
        let slot = Arc::new(Mutex::new(KernelSlot(k)));
        map.insert(name, slot.clone());
        Ok(slot)
    }
}

/// Returns whether the stream's device natively supports 16-wide XMX DPAS and 256-GRF mode
/// (Xe-HPC PVC and Xe2 Battlemage / Lunar Lake or newer).
pub unsafe fn stream_supports_xmx16(stream: *mut c_void) -> bool {
    let (Some(rt), Some(s)) = (runtime(), stream_ref(stream)) else {
        return false;
    };
    rt.device_supports_xmx16(s.device)
}

/// Compiles and loads `program` for the stream's device ahead of the first launch.
pub unsafe fn prepare(stream: *mut c_void, program: &'static Program) -> i32 {
    let Some(rt) = runtime() else {
        return ERR_NO_RUNTIME;
    };
    let Some(s) = stream_ref(stream) else {
        return ERR_BAD_STREAM;
    };
    match rt.load(s, program) {
        Ok(_) => 0,
        Err(e) => e,
    }
}

/// Appends `program::kernel` over `groups` work-groups of `local` work-items to the stream.
pub unsafe fn launch(
    stream: *mut c_void,
    program: &'static Program,
    kernel: &'static str,
    groups: [u32; 3],
    local: [u32; 3],
    args: &[Arg],
) -> i32 {
    if groups.iter().any(|&g| g == 0) {
        return 0;
    }
    let Some(rt) = runtime() else {
        return ERR_NO_RUNTIME;
    };
    let Some(s) = stream_ref(stream) else {
        return ERR_BAD_STREAM;
    };
    let loaded = match rt.load(s, program) {
        Ok(l) => l,
        Err(e) => return e,
    };
    let kslot = match loaded.kernel(&rt.ze, kernel) {
        Ok(k) => k,
        Err(e) => return e,
    };
    let kguard = kslot.lock().unwrap_or_else(|e| e.into_inner());
    let k = kguard.0;
    let ze = &rt.ze;
    if (ze.zeKernelSetGroupSize)(k, local[0], local[1], local[2]) != ZE_RESULT_SUCCESS {
        return ERR_LAUNCH;
    }
    for (i, a) in args.iter().enumerate() {
        let i = i as u32;
        let rc = match *a {
            Arg::Ptr(p) => {
                (ze.zeKernelSetArgumentValue)(k, i, 8, (&p as *const *const c_void).cast())
            }
            Arg::I32(v) => (ze.zeKernelSetArgumentValue)(k, i, 4, (&v as *const i32).cast()),
            Arg::U32(v) => (ze.zeKernelSetArgumentValue)(k, i, 4, (&v as *const u32).cast()),
            Arg::I64(v) => (ze.zeKernelSetArgumentValue)(k, i, 8, (&v as *const i64).cast()),
            Arg::U64(v) => (ze.zeKernelSetArgumentValue)(k, i, 8, (&v as *const u64).cast()),
            Arg::F32(v) => (ze.zeKernelSetArgumentValue)(k, i, 4, (&v as *const f32).cast()),
            Arg::Local(n) => (ze.zeKernelSetArgumentValue)(k, i, n, std::ptr::null()),
        };
        if rc != ZE_RESULT_SUCCESS {
            eprintln!("dinkster xpu: argument {i} of {kernel} rejected ({rc:#x})");
            return ERR_LAUNCH;
        }
    }
    let count = GroupCount {
        x: groups[0],
        y: groups[1],
        z: groups[2],
    };
    let _g = s.lock();
    let rc = (ze.zeCommandListAppendLaunchKernel)(
        s.current(),
        k,
        &count,
        std::ptr::null_mut(),
        0,
        std::ptr::null_mut(),
    );
    if rc != ZE_RESULT_SUCCESS {
        eprintln!("dinkster xpu: launch of {kernel} failed ({rc:#x})");
        return ERR_LAUNCH;
    }
    0
}
