//! Intel XPU implementations of the kernel C ABI for `--no-default-features --features xpu`.
//!
//! Each entry point has the name and signature of its CUDA counterpart in `cuda/`, so
//! `dinkster-nn` and the models call it unchanged. Kernels are OpenCL C programs in this
//! directory, compiled at first use for the stream's device by the shared runtime in
//! `crates/dinkster-hal/xpu/runtime.rs` and appended to the stream's Level Zero command list,
//! which keeps them ordered with HAL copies and recorded during graph capture.
//!
//! The C ABI returns nothing for most entry points, so a launch that cannot be encoded (no
//! Level Zero or OpenCL driver, a foreign stream pointer, a program that does not compile)
//! panics instead of leaving outputs unwritten.

#[allow(dead_code)]
#[path = "../../dinkster-hal/src/xpu/ze.rs"]
mod ze;

#[allow(dead_code)]
#[path = "../../dinkster-hal/xpu/runtime.rs"]
mod runtime;

pub mod attention;
pub mod basic;
pub mod control_window;
pub mod conv_layout;
pub mod elementwise;
pub mod norm_rope;
pub mod quant;

#[cfg(test)]
mod testutil;

use crate::dispatch::{KernelDispatch, KernelTierSupport};
use runtime::{Arg, Program};
use std::ffi::c_void;

/// Build options shared by every program.
pub(crate) const CL_OPTIONS: &str = "-cl-std=CL3.0";

/// Defines a `Program` from `common.cl` followed by the named source file.
macro_rules! program {
    ($name:ident, $file:literal) => {
        static $name: $crate::xpu::runtime::Program = $crate::xpu::runtime::Program {
            name: $file,
            source: concat!(include_str!("common.cl"), "\n", include_str!($file)),
            options: $crate::xpu::CL_OPTIONS,
        };
    };
}
pub(crate) use program;

/// Element codes shared with `common.cl`.
pub(crate) const F32: i32 = 0;
pub(crate) const F16: i32 = 1;
pub(crate) const BF16: i32 = 2;

/// Appends `kernel` over `groups` x `local` work-items, panicking if it cannot be launched.
#[track_caller]
pub(crate) fn run(
    stream: *mut c_void,
    program: &'static Program,
    kernel: &'static str,
    groups: [u32; 3],
    local: [u32; 3],
    args: &[Arg],
) {
    let rc = unsafe { runtime::launch(stream, program, kernel, groups, local, args) };
    if rc != 0 {
        panic!(
            "XPU kernel {kernel} ({}) could not be launched: error {rc}",
            program.name
        );
    }
}

/// Number of `local`-sized groups covering `n` items.
pub(crate) fn groups_for(n: i64, local: u32) -> u32 {
    let g = (n.max(0) as u64).div_ceil(local as u64);
    u32::try_from(g).expect("XPU launch exceeds 2^32 work-groups")
}

/// One work-item per element in 256-item groups.
#[track_caller]
pub(crate) fn run_1d(
    stream: *mut c_void,
    program: &'static Program,
    kernel: &'static str,
    n: i64,
    args: &[Arg],
) {
    if n > 0 {
        run(
            stream,
            program,
            kernel,
            [groups_for(n, 256), 1, 1],
            [256, 1, 1],
            args,
        );
    }
}

/// One 256-item group per row.
#[track_caller]
pub(crate) fn run_rows(
    stream: *mut c_void,
    program: &'static Program,
    kernel: &'static str,
    rows: i64,
    args: &[Arg],
) {
    if rows > 0 {
        let rows = u32::try_from(rows).expect("XPU row launch exceeds 2^32 rows");
        run(stream, program, kernel, [rows, 1, 1], [256, 1, 1], args);
    }
}

unsafe fn xpu_set_ws(ptr: *mut c_void, cap_bytes: usize) {
    crate::dk_set_attention_workspace(ptr, cap_bytes);
}

#[allow(clippy::too_many_arguments)]
unsafe fn xpu_dequant_fp8(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) {
    crate::dk_fp8_dequant_tile(
        w_fp8,
        w_scales,
        w_scale_is_scalar,
        out_tile,
        dtype_code,
        row_offset,
        row_count,
        k,
        stream,
    );
}

#[allow(clippy::too_many_arguments)]
unsafe fn xpu_dequant_gguf(
    raw_blocks: *const u8,
    ggml_type: u32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) -> bool {
    crate::dk_gguf_dequant_tile(
        raw_blocks, ggml_type, out_tile, dtype_code, row_offset, row_count, k, stream,
    )
}

/// Registered ahead of the CPU table in an xpu build.
pub static XPU_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "xpu",
    tiers: KernelTierSupport {
        tier1_functional_complete: false,
        tier2_native_lowbit_matrix: false,
        tier3_block_sparse_spark: false,
    },
    set_attention_workspace: xpu_set_ws,
    flash_attn_bf16_strided: crate::flash_attn_bf16_strided_out_checked,
    flash_attn_f16_strided: crate::flash_attn_f16_strided_out_checked,
    dequant_fp8_tile: xpu_dequant_fp8,
    dequant_gguf_tile: xpu_dequant_gguf,
};
