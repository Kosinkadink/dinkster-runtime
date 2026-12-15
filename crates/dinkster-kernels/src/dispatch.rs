//! Hardware-neutral kernel dispatch table (`KernelDispatch`) for multi-backend execution.
//!
//! Each backend (`cuda`, `rocm`, `metal`, `xpu`, `vulkan`) populates a static `KernelDispatch`
//! table and registers it via `register_kernel_dispatch`, enabling model and NN primitives to
//! query backend kernel tier capabilities and invoke strided attention / low-bit / dequant ops
//! without vendor-specific branching in model definitions.

use anyhow::{bail, Result};
use std::ffi::c_void;
use std::sync::{OnceLock, RwLock};

/// Three-tier kernel capability matrix advertised by each backend implementation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KernelTierSupport {
    /// Tier 1: Dense BF16/FP16/FP32 GEMM, streaming FP8/MXFP8/NVFP4/GGUF/INT8 tile dequant,
    /// exact FlashAttention-2, norms, RoPE, activations, Conv/Im2Col, and N-D window gather/scatter.
    pub tier1_functional_complete: bool,
    /// Tier 2: Native hardware matrix-core `W8A8 INT8` GEMM + `CK INT8` attention (and native `FP8` where supported).
    pub tier2_native_lowbit_matrix: bool,
    /// Tier 3: Block-sparse `SOL` and `Spark-Attn` (`Spark-Reblock` + `Spark-Reweight`) attention.
    pub tier3_block_sparse_spark: bool,
}

#[allow(clippy::too_many_arguments)]
pub type FnFlashAttnStridedChecked = unsafe fn(
    q: *const c_void,
    q_stride_b: usize,
    q_stride_s: usize,
    k: *const c_void,
    k_stride_b: usize,
    k_stride_s: usize,
    v: *const c_void,
    v_stride_b: usize,
    v_stride_s: usize,
    out: *mut c_void,
    o_stride_b: usize,
    o_stride_s: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    stream: *mut c_void,
) -> Result<()>;

#[allow(clippy::too_many_arguments)]
pub type FnDequantFp8Tile = unsafe fn(
    w_fp8: *const u8,
    w_scales: *const f32,
    w_scale_is_scalar: i32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
);

#[allow(clippy::too_many_arguments)]
pub type FnDequantGgufTile = unsafe fn(
    raw_blocks: *const u8,
    ggml_type: u32,
    out_tile: *mut c_void,
    dtype_code: i32,
    row_offset: i64,
    row_count: i64,
    k: i64,
    stream: *mut c_void,
) -> bool;

/// Pluggable per-backend kernel dispatch descriptor.
#[derive(Clone, Copy)]
pub struct KernelDispatch {
    pub backend_name: &'static str,
    pub tiers: KernelTierSupport,
    pub set_attention_workspace: unsafe fn(ptr: *mut c_void, cap_bytes: usize),
    pub flash_attn_bf16_strided: FnFlashAttnStridedChecked,
    pub flash_attn_f16_strided: FnFlashAttnStridedChecked,
    pub dequant_fp8_tile: FnDequantFp8Tile,
    pub dequant_gguf_tile: FnDequantGgufTile,
}

#[allow(clippy::too_many_arguments)]
unsafe fn stub_flash_attn_unsupported(
    _q: *const c_void,
    _q_stride_b: usize,
    _q_stride_s: usize,
    _k: *const c_void,
    _k_stride_b: usize,
    _k_stride_s: usize,
    _v: *const c_void,
    _v_stride_b: usize,
    _v_stride_s: usize,
    _out: *mut c_void,
    _o_stride_b: usize,
    _o_stride_s: usize,
    _b: usize,
    _sq: usize,
    _skv: usize,
    _hq: usize,
    _hkv: usize,
    _head_dim: usize,
    _is_causal: bool,
    _stream: *mut c_void,
) -> Result<()> {
    bail!("No GPU kernel dispatch backend is active in this build")
}

unsafe fn stub_set_ws(_ptr: *mut c_void, _cap: usize) {}

#[allow(clippy::too_many_arguments)]
unsafe fn stub_dequant_fp8(
    _w_fp8: *const u8,
    _w_scales: *const f32,
    _w_scale_is_scalar: i32,
    _out_tile: *mut c_void,
    _dtype_code: i32,
    _row_offset: i64,
    _row_count: i64,
    _k: i64,
    _stream: *mut c_void,
) {
}

#[allow(clippy::too_many_arguments)]
unsafe fn stub_dequant_gguf(
    _raw_blocks: *const u8,
    _ggml_type: u32,
    _out_tile: *mut c_void,
    _dtype_code: i32,
    _row_offset: i64,
    _row_count: i64,
    _k: i64,
    _stream: *mut c_void,
) -> bool {
    false
}

pub static CPU_STUB_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "cpu",
    tiers: KernelTierSupport {
        tier1_functional_complete: false,
        tier2_native_lowbit_matrix: false,
        tier3_block_sparse_spark: false,
    },
    set_attention_workspace: stub_set_ws,
    flash_attn_bf16_strided: stub_flash_attn_unsupported,
    flash_attn_f16_strided: stub_flash_attn_unsupported,
    dequant_fp8_tile: stub_dequant_fp8,
    dequant_gguf_tile: stub_dequant_gguf,
};

unsafe fn cuda_set_ws(ptr: *mut c_void, cap_bytes: usize) {
    crate::dk_set_attention_workspace(ptr, cap_bytes);
}

#[allow(clippy::too_many_arguments)]
unsafe fn cuda_dequant_fp8(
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
unsafe fn cuda_dequant_gguf(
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
        raw_blocks,
        ggml_type,
        out_tile,
        dtype_code,
        row_offset,
        row_count,
        k,
        stream,
    )
}

pub static CUDA_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "cuda",
    tiers: KernelTierSupport {
        tier1_functional_complete: cfg!(dk_has_cuda_kernels),
        tier2_native_lowbit_matrix: cfg!(dk_has_cuda_kernels),
        tier3_block_sparse_spark: cfg!(dk_has_cuda_kernels),
    },
    set_attention_workspace: cuda_set_ws,
    flash_attn_bf16_strided: crate::flash_attn_bf16_strided_out_checked,
    flash_attn_f16_strided: crate::flash_attn_f16_strided_out_checked,
    dequant_fp8_tile: cuda_dequant_fp8,
    dequant_gguf_tile: cuda_dequant_gguf,
};

pub static DYNAMIC_CUDA_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "cuda",
    tiers: KernelTierSupport {
        tier1_functional_complete: true,
        tier2_native_lowbit_matrix: true,
        tier3_block_sparse_spark: true,
    },
    set_attention_workspace: cuda_set_ws,
    flash_attn_bf16_strided: crate::flash_attn_bf16_strided_out_checked,
    flash_attn_f16_strided: crate::flash_attn_f16_strided_out_checked,
    dequant_fp8_tile: cuda_dequant_fp8,
    dequant_gguf_tile: cuda_dequant_gguf,
};

/// AMD ROCm / HIP kernel dispatch descriptor.
#[cfg(feature = "rocm")]
pub static ROCM_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "rocm",
    tiers: KernelTierSupport {
        tier1_functional_complete: cfg!(dk_rocm_kernels),
        tier2_native_lowbit_matrix: false,
        tier3_block_sparse_spark: false,
    },
    set_attention_workspace: cuda_set_ws,
    flash_attn_bf16_strided: crate::flash_attn_bf16_strided_out_checked,
    flash_attn_f16_strided: crate::flash_attn_f16_strided_out_checked,
    dequant_fp8_tile: cuda_dequant_fp8,
    dequant_gguf_tile: cuda_dequant_gguf,
};

#[cfg(feature = "vulkan")]
pub static VULKAN_KERNEL_DISPATCH: KernelDispatch = KernelDispatch {
    backend_name: "vulkan",
    tiers: KernelTierSupport {
        tier1_functional_complete: false,
        tier2_native_lowbit_matrix: false,
        tier3_block_sparse_spark: false,
    },
    set_attention_workspace: stub_set_ws,
    flash_attn_bf16_strided: stub_flash_attn_unsupported,
    flash_attn_f16_strided: stub_flash_attn_unsupported,
    dequant_fp8_tile: stub_dequant_fp8,
    dequant_gguf_tile: stub_dequant_gguf,
};

fn registered_dispatches() -> &'static RwLock<Vec<&'static KernelDispatch>> {
    static REG: OnceLock<RwLock<Vec<&'static KernelDispatch>>> = OnceLock::new();
    REG.get_or_init(|| {
        let mut v = Vec::with_capacity(6);
        if cfg!(feature = "cuda") {
            v.push(&CUDA_KERNEL_DISPATCH);
        }
        #[cfg(feature = "rocm")]
        v.push(&ROCM_KERNEL_DISPATCH);
        #[cfg(dk_has_metal_kernels)]
        v.push(&crate::metal::METAL_KERNEL_DISPATCH);
        #[cfg(feature = "xpu")]
        v.push(&crate::xpu::XPU_KERNEL_DISPATCH);
        #[cfg(feature = "vulkan")]
        v.push(&VULKAN_KERNEL_DISPATCH);
        v.push(&CPU_STUB_KERNEL_DISPATCH);
        RwLock::new(v)
    })
}

/// Registers or updates a static `KernelDispatch` table for a compiled backend (`rocm`, `metal`, `xpu`, `vulkan`).
pub fn register_kernel_dispatch(table: &'static KernelDispatch) {
    if let Ok(mut list) = registered_dispatches().write() {
        if let Some(slot) = list
            .iter_mut()
            .find(|d| d.backend_name.eq_ignore_ascii_case(table.backend_name))
        {
            *slot = table;
        } else {
            let insert_pos = list.len().saturating_sub(1);
            list.insert(insert_pos, table);
        }
    }
}

/// Looks up the registered `KernelDispatch` table for `backend_name` (case-insensitive).
pub fn kernel_dispatch_for(backend_name: &str) -> Option<&'static KernelDispatch> {
    if backend_name.trim().eq_ignore_ascii_case("cuda") {
        let _ = crate::vtable::has_loaded_kernel_vtable(dinkster_hal::BackendKind::Cuda);
    }
    let list = registered_dispatches().read().ok()?;
    list.iter()
        .copied()
        .find(|d| d.backend_name.eq_ignore_ascii_case(backend_name.trim()))
}

/// Returns the active thread's `KernelDispatch` table (`DK_BACKEND` override if set).
pub fn default_kernel_dispatch() -> &'static KernelDispatch {
    if let Ok(raw) = std::env::var("DK_BACKEND") {
        let t = raw.trim();
        if !t.is_empty() && !t.eq_ignore_ascii_case("auto") {
            if let Some(found) = kernel_dispatch_for(t) {
                return found;
            }
        }
    }
    let active_kind = dinkster_hal::active_thread_backend_kind();
    if let Some(found) = kernel_dispatch_for(active_kind.as_str()) {
        return found;
    }
    &CPU_STUB_KERNEL_DISPATCH
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kernel_dispatch_lookup_and_registration() {
        assert!(kernel_dispatch_for("cpu").is_some());
        if cfg!(feature = "cuda") {
            let cuda = kernel_dispatch_for("cuda").expect("cuda dispatch registered");
            assert_eq!(cuda.backend_name, "cuda");
            assert_eq!(cuda.tiers.tier1_functional_complete, cfg!(dk_has_cuda_kernels));
        }

        static MOCK_VULKAN_DISPATCH: KernelDispatch = KernelDispatch {
            backend_name: "vulkan",
            tiers: KernelTierSupport {
                tier1_functional_complete: true,
                tier2_native_lowbit_matrix: false,
                tier3_block_sparse_spark: false,
            },
            set_attention_workspace: stub_set_ws,
            flash_attn_bf16_strided: stub_flash_attn_unsupported,
            flash_attn_f16_strided: stub_flash_attn_unsupported,
            dequant_fp8_tile: stub_dequant_fp8,
            dequant_gguf_tile: stub_dequant_gguf,
        };
        register_kernel_dispatch(&MOCK_VULKAN_DISPATCH);
        let vk = kernel_dispatch_for("VULKAN").expect("vulkan dispatch registered");
        assert!(vk.tiers.tier1_functional_complete);
        assert!(!vk.tiers.tier2_native_lowbit_matrix);
    }
}
