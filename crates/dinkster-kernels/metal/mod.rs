//! Apple Metal kernel dispatch table.
//!
//! On macOS the `metal` feature links `metal/metal_kernels.m`, which exports the same C entry
//! points as the CUDA kernels, so every `dinkster_kernels::dk_*` call reaches Metal directly.
//! This table registers those entry points with the hardware-neutral `KernelDispatch` registry.

use crate::dispatch::{KernelDispatch, KernelTierSupport};
use std::ffi::c_void;

unsafe fn metal_set_ws(ptr: *mut c_void, cap_bytes: usize) {
    crate::dk_set_attention_workspace(ptr, cap_bytes);
}

#[allow(clippy::too_many_arguments)]
unsafe fn metal_dequant_fp8(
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
unsafe fn metal_dequant_gguf(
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

pub static METAL_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "metal",
    tiers: KernelTierSupport {
        tier1_functional_complete: false,
        tier2_native_lowbit_matrix: false,
        tier3_block_sparse_spark: false,
    },
    set_attention_workspace: metal_set_ws,
    flash_attn_bf16_strided: crate::flash_attn_bf16_strided_out_checked,
    flash_attn_f16_strided: crate::flash_attn_f16_strided_out_checked,
    dequant_fp8_tile: metal_dequant_fp8,
    dequant_gguf_tile: metal_dequant_gguf,
};
