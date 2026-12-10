//! Dense GEMM through hipBLASLt, loaded at run time like the HIP runtime.
//!
//! Matches the cuBLASLt contract of `cuda/hal.cu`: row-major
//! `C[M, N] = alpha * A[M, K] @ B[N, K]^T + beta * C (+ bias[N])`, computed as the column-major
//! product `C^T = B @ A^T`. Plans (descriptor, layouts and the first heuristic algorithm) are
//! cached per context and shape, so steady-state calls only enqueue the matmul and stay
//! graph-capturable.

use super::hip::{self, sys, HipStream};
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

type Status = c_int;
const STATUS_SUCCESS: Status = 0;

const R_32F: c_int = 0;
const R_16F: c_int = 2;
const R_8I: c_int = 3;
const R_32I: c_int = 10;
const R_16BF: c_int = 14;
const R_8F_E4M3: c_int = 28;
const COMPUTE_32F: c_int = 2;
const COMPUTE_32I: c_int = 9;
const OP_N: c_int = 111;
const OP_T: c_int = 112;
const DESC_TRANSA: c_int = 0;
const DESC_TRANSB: c_int = 1;
const DESC_EPILOGUE: c_int = 2;
const DESC_BIAS_POINTER: c_int = 3;
const DESC_BIAS_DATA_TYPE: c_int = 4;
const DESC_A_SCALE_POINTER: c_int = 5;
const DESC_B_SCALE_POINTER: c_int = 6;
const EPILOGUE_BIAS: c_int = 4;
const PREF_MAX_WORKSPACE_BYTES: c_int = 1;
const MAX_HEURISTICS: usize = 8;

/// `hipblasLtMatmulHeuristicResult_t`: the algorithm (24 bytes) first, then its workspace size.
#[repr(C)]
#[derive(Clone, Copy)]
struct HeuristicResult {
    algo: [u64; 3],
    workspace_size: usize,
    state: Status,
    waves_count: f32,
    reserved: [c_int; 4],
}

macro_rules! lt_api {
    ($($field:ident = $sym:literal : fn($($arg:ty),*);)*) => {
        struct LtApi {
            $($field: unsafe extern "C" fn($($arg),*) -> Status,)*
        }

        impl LtApi {
            unsafe fn bind(lib: *mut c_void) -> Option<Self> {
                Some(Self {
                    $($field: {
                        let p = sys::symbol(lib, concat!($sym, "\0"));
                        if p.is_null() {
                            return None;
                        }
                        std::mem::transmute::<*mut c_void, unsafe extern "C" fn($($arg),*) -> Status>(p)
                    },)*
                })
            }
        }
    };
}

lt_api! {
    create = "hipblasLtCreate": fn(*mut *mut c_void);
    destroy = "hipblasLtDestroy": fn(*mut c_void);
    desc_create = "hipblasLtMatmulDescCreate": fn(*mut *mut c_void, c_int, c_int);
    desc_destroy = "hipblasLtMatmulDescDestroy": fn(*mut c_void);
    desc_set = "hipblasLtMatmulDescSetAttribute": fn(*mut c_void, c_int, *const c_void, usize);
    layout_create = "hipblasLtMatrixLayoutCreate": fn(*mut *mut c_void, c_int, u64, u64, i64);
    layout_destroy = "hipblasLtMatrixLayoutDestroy": fn(*mut c_void);
    pref_create = "hipblasLtMatmulPreferenceCreate": fn(*mut *mut c_void);
    pref_destroy = "hipblasLtMatmulPreferenceDestroy": fn(*mut c_void);
    pref_set = "hipblasLtMatmulPreferenceSetAttribute": fn(*mut c_void, c_int, *const c_void, usize);
    heuristic = "hipblasLtMatmulAlgoGetHeuristic": fn(*mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, *mut c_void, c_int, *mut HeuristicResult, *mut c_int);
    matmul = "hipblasLtMatmul": fn(*mut c_void, *mut c_void, *const c_void, *const c_void, *mut c_void, *const c_void, *mut c_void, *const c_void, *const c_void, *mut c_void, *mut c_void, *mut c_void, *const [u64; 3], *mut c_void, usize, HipStream);
}

fn candidates() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(p) = std::env::var("DK_HIPBLASLT_LIB") {
        if !p.trim().is_empty() {
            out.push(p.trim().to_string());
        }
    }
    let (names, sub): (&[&str], &str) = if cfg!(windows) {
        (&["hipblaslt.dll", "libhipblaslt.dll"], "bin")
    } else {
        (&["libhipblaslt.so.1", "libhipblaslt.so.0", "libhipblaslt.so"], "lib")
    };
    out.extend(names.iter().map(|n| n.to_string()));
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    // Next to the HIP runtime that was loaded by path.
    if let Ok(a) = hip::api() {
        if let Some(dir) = std::path::Path::new(&a.lib_path).parent().filter(|d| !d.as_os_str().is_empty()) {
            dirs.push(dir.to_path_buf());
        }
    }
    for k in ["HIP_PATH", "ROCM_PATH"] {
        if let Ok(r) = std::env::var(k) {
            if !r.trim().is_empty() {
                dirs.push(std::path::Path::new(r.trim()).join(sub));
            }
        }
    }
    if !cfg!(windows) {
        dirs.push("/opt/rocm/lib".into());
    }
    for d in dirs {
        out.extend(names.iter().map(|n| d.join(n).to_string_lossy().into_owned()));
    }
    out
}

fn lt() -> Option<&'static LtApi> {
    static API: OnceLock<Option<LtApi>> = OnceLock::new();
    API.get_or_init(|| {
        candidates().iter().find_map(|path| {
            let lib = unsafe { sys::open(path) };
            (!lib.is_null()).then(|| unsafe { LtApi::bind(lib) }).flatten()
        })
    })
    .as_ref()
}

struct Plan {
    desc: *mut c_void,
    a: *mut c_void,
    b: *mut c_void,
    c: *mut c_void,
    algo: [u64; 3],
}

/// Per-context hipBLASLt handle and plan cache.
pub(crate) struct Gemm {
    handle: *mut c_void,
    plans: HashMap<(i64, i64, i64, i32, bool), Option<Plan>>,
}

/// Element types `(A/B, C, compute, scale)` for a cuBLASLt-compatible dtype code.
fn types(dtype_code: i32) -> Option<(c_int, c_int, c_int, c_int)> {
    Some(match dtype_code {
        0 => (R_32F, R_32F, COMPUTE_32F, R_32F),
        1 => (R_16F, R_16F, COMPUTE_32F, R_32F),
        2 => (R_16BF, R_16BF, COMPUTE_32F, R_32F),
        3 => (R_8I, R_32I, COMPUTE_32I, R_32I),
        4 => (R_8F_E4M3, R_16BF, COMPUTE_32F, R_32F),
        5 => (R_16BF, R_32F, COMPUTE_32F, R_32F),
        _ => return None,
    })
}

impl Gemm {
    /// Creates a handle on the calling thread's current device.
    pub(crate) fn new() -> Option<Self> {
        let api = lt()?;
        let mut handle = std::ptr::null_mut();
        (unsafe { (api.create)(&mut handle) } == STATUS_SUCCESS && !handle.is_null()).then(|| Self {
            handle,
            plans: HashMap::new(),
        })
    }

    #[allow(clippy::too_many_arguments)]
    unsafe fn build_plan(&self, api: &LtApi, m: i64, n: i64, k: i64, dtype_code: i32, has_bias: bool, ws_bytes: usize) -> Option<Plan> {
        let (ab, c_ty, compute, scale) = types(dtype_code)?;
        let mut desc = std::ptr::null_mut();
        if (api.desc_create)(&mut desc, compute, scale) != STATUS_SUCCESS {
            return None;
        }
        let set = |attr: c_int, v: &c_int| unsafe {
            (api.desc_set)(desc, attr, v as *const c_int as *const c_void, std::mem::size_of::<c_int>())
        };
        set(DESC_TRANSA, &OP_T);
        set(DESC_TRANSB, &OP_N);
        if has_bias && dtype_code != 3 {
            set(DESC_EPILOGUE, &EPILOGUE_BIAS);
            set(DESC_BIAS_DATA_TYPE, &c_ty);
        }
        let (mut a, mut b, mut c) = (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut());
        let mut plan_ok = (api.layout_create)(&mut a, ab, k as u64, n as u64, k) == STATUS_SUCCESS
            && (api.layout_create)(&mut b, ab, k as u64, m as u64, k) == STATUS_SUCCESS
            && (api.layout_create)(&mut c, c_ty, n as u64, m as u64, n) == STATUS_SUCCESS;
        let mut algo = None;
        if plan_ok {
            let mut pref = std::ptr::null_mut();
            (api.pref_create)(&mut pref);
            (api.pref_set)(
                pref,
                PREF_MAX_WORKSPACE_BYTES,
                &ws_bytes as *const usize as *const c_void,
                std::mem::size_of::<usize>(),
            );
            let mut results = [HeuristicResult {
                algo: [0; 3],
                workspace_size: 0,
                state: 0,
                waves_count: 0.0,
                reserved: [0; 4],
            }; MAX_HEURISTICS];
            let mut returned = 0;
            if (api.heuristic)(self.handle, desc, a, b, c, c, pref, MAX_HEURISTICS as c_int, results.as_mut_ptr(), &mut returned)
                == STATUS_SUCCESS
            {
                algo = results[..returned.max(0) as usize]
                    .iter()
                    .find(|r| r.state == STATUS_SUCCESS && r.workspace_size <= ws_bytes)
                    .map(|r| r.algo);
            }
            (api.pref_destroy)(pref);
            plan_ok = algo.is_some();
        }
        if !plan_ok {
            for l in [a, b, c] {
                if !l.is_null() {
                    (api.layout_destroy)(l);
                }
            }
            (api.desc_destroy)(desc);
            return None;
        }
        Some(Plan {
            desc,
            a,
            b,
            c,
            algo: algo.unwrap(),
        })
    }

    /// Builds (or finds) the plan for a shape; `false` when hipBLASLt has no algorithm for it.
    pub(crate) fn prewarm(&mut self, m: i64, n: i64, k: i64, dtype_code: i32, has_bias: bool, ws_bytes: usize) -> bool {
        const MAX_PLANS: usize = 1024;
        let Some(api) = lt() else { return false };
        let key = (m, n, k, dtype_code, has_bias);
        if !self.plans.contains_key(&key) {
            if self.plans.len() >= MAX_PLANS {
                unsafe {
                    for plan in self.plans.values().flatten() {
                        (api.layout_destroy)(plan.a);
                        (api.layout_destroy)(plan.b);
                        (api.layout_destroy)(plan.c);
                        (api.desc_destroy)(plan.desc);
                    }
                }
                self.plans.clear();
            }
            let plan = unsafe { self.build_plan(api, m, n, k, dtype_code, has_bias, ws_bytes) };
            self.plans.insert(key, plan);
        }
        self.plans[&key].is_some()
    }

    /// Enqueues `C = alpha * A @ B^T + beta * C (+ bias)` on `stream`. `alpha` and `beta` point to
    /// values of the scale type (`i32` for dtype 3, `f32` otherwise). Returns 0 or a negative code.
    #[allow(clippy::too_many_arguments)]
    pub(crate) unsafe fn matmul(
        &mut self,
        a_act: *const c_void,
        b_weight: *const c_void,
        bias: *const c_void,
        scales: Option<(*const f32, *const f32)>,
        c_out: *mut c_void,
        m: i64,
        n: i64,
        k: i64,
        dtype_code: i32,
        alpha: *const c_void,
        beta: *const c_void,
        workspace: *mut c_void,
        ws_bytes: usize,
        stream: HipStream,
    ) -> i32 {
        if m <= 0 || n <= 0 || k <= 0 {
            return 0;
        }
        if !self.prewarm(m, n, k, dtype_code, !bias.is_null(), ws_bytes) {
            return -1;
        }
        let api = lt().unwrap();
        let p = self.plans[&(m, n, k, dtype_code, !bias.is_null())].as_ref().unwrap();
        let set_ptr = |attr: c_int, v: *const c_void| unsafe {
            (api.desc_set)(p.desc, attr, &v as *const *const c_void as *const c_void, std::mem::size_of::<*const c_void>())
        };
        if !bias.is_null() {
            set_ptr(DESC_BIAS_POINTER, bias);
        }
        if let Some((scale_act, scale_weight)) = scales {
            // In the column-major product, operand A is the weight and operand B the activation.
            set_ptr(DESC_A_SCALE_POINTER, scale_weight as *const c_void);
            set_ptr(DESC_B_SCALE_POINTER, scale_act as *const c_void);
        }
        let st = (api.matmul)(
            self.handle, p.desc, alpha, b_weight, p.a, a_act, p.b, beta, c_out, p.c, c_out, p.c, &p.algo, workspace,
            ws_bytes, stream,
        );
        if st == STATUS_SUCCESS {
            0
        } else {
            -2
        }
    }
}

impl Drop for Gemm {
    fn drop(&mut self) {
        let Some(api) = lt() else { return };
        unsafe {
            for plan in self.plans.values().flatten() {
                (api.layout_destroy)(plan.a);
                (api.layout_destroy)(plan.b);
                (api.layout_destroy)(plan.c);
                (api.desc_destroy)(plan.desc);
            }
            (api.destroy)(self.handle);
        }
    }
}
