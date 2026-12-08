//! Composable Neural Primitives & Compiler/Runtime Passes (`dinkster-nn`):
//! - `BlobBuilder` & `LinearSpec` (unified dense BF16/FP16/FP32 + INT8 ConvRot + Sibling QKV/GateUp fusion + GPU LoRA merge)
//! - `BlockStreamer` (Hardware-policed hybrid VMM residency + double-buffered async DMA + universal `CUgraph` replay)
//! - `ScheduleHoister` (Hoists schedule-only subgraphs like `adaln_proj` out of the denoising loop)
//! - `SequenceTiler` (Auto-tiles pointwise MLPs along sequence length to cap peak activation VRAM)

pub mod adapter_hooks;
pub mod control_slots;
pub mod orchestrator;
pub mod runtime_ext;
pub mod window_plan;

use anyhow::{bail, Result};
use dinkster_hal::{
    multigpu::MultiGpuCommClique, ComputeBackend, CudaBackend, CudaGraph, DType, GpuEvent,
    PinnedHostBuffer, VmmAllocation,
};
use dinkster_kernels::{
    dk_apply_prequant_or_smooth, dk_bf16_gemv_fused, dk_cast_bf16_to_f32, dk_cast_f16_to_bf16,
    dk_cast_f16_to_f32, dk_cast_f32_to_bf16, dk_copy_2d_strided_bf16, dk_dequant_convrot_i8_to_f32,
    dk_fp8_dequant_tile, dk_fp8_gemv_fused_bf16, dk_fp8_quant_act, dk_gated_residual_segmented_bf16,
    dk_gguf_dequant_tile, dk_gguf_gemv_fused_bf16, dk_hadamard_quant_int8_bf16,
    dk_hadamard_quant_int8_f16, dk_int8_dequant_epilogue_bf16, dk_int8_dequant_epilogue_f16,
    dk_int8_gemv_convrot_fused, dk_mgpu_system_barrier, dk_mxfp8_dequant_tile,
    dk_mxfp8_gemv_fused_bf16, dk_nvfp4_dequant_tile, dk_nvfp4_gemm, dk_nvfp4_gemv_fused_bf16,
    dk_nvfp4_quant_act, dk_nvfp4_w4a16_mma_gemm, dk_rotate_quant_f32_to_i8, dk_scaled_residual_f16,
    dk_set_cutlass_workspace, dk_svd_residual_m1_bf16, dk_transpose_to_bf16, dk_transpose_to_f32,
    dk_ulysses_scatter_heads_to_seq_p2p_bf16, dk_ulysses_scatter_seq_to_heads_p2p_bf16,
    dk_uniform_gated_residual_bf16, dk_w4a8_gemv_i8act_bf16, dk_w4a8_mma_gemm,
    dk_w4a8_unpack_i8_tile, flash_attn_bf16_checked, flash_attn_bf16_strided_out_checked,
    launch_cutlass_int8_dequant, launch_cutlass_int8_dequant_residual,
    launch_quantize_int8_rowwise_convrot64_kernel, EpilogueMode, InputAct,
};
use dinkster_safetensors::{
    deterministic_layer_seed, gguf::ggml_type_block_info, swap_nibbles_into,
    unswizzle_nvfp4_block_scales, LoraArchive, LoraPair, QuantSpec, SafetensorsFile,
};
use half::bf16;
use rayon::prelude::*;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

/// Copies `src` into `dst` across CPU memory channels in parallel when >= 2 MiB.
#[inline]
pub fn par_copy_bytes(dst: &mut [u8], src: &[u8]) {
    debug_assert_eq!(dst.len(), src.len());
    const CHUNK: usize = 1 << 20;
    if src.len() >= (2 << 20) {
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        dst.copy_from_slice(src);
    }
}

/// Common trait for writing 256-byte aligned weight/parameter slices into either a `Vec<u8>` (`BlobBuilder`)
/// or directly into a pre-allocated page-locked DMA staging slice (`SliceBlobWriter`, zero heap allocs!).
pub trait BlobSink {
    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]);

    fn push_aligned(&mut self, bytes: &[u8]) -> usize {
        let (off, dst) = self.alloc_aligned_slice(bytes.len());
        par_copy_bytes(dst, bytes);
        off
    }

    fn push_pod<T: bytemuck::Pod>(&mut self, slice: &[T]) -> usize {
        self.push_aligned(bytemuck::cast_slice(slice))
    }
}

/// Zero-allocation writer over a borrowed `&mut [u8]` slice (e.g. a `PinnedHostBuffer` slot).
pub struct SliceBlobWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
}

impl<'a> SliceBlobWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    pub fn len(&self) -> usize {
        let pad = (256 - (self.pos % 256)) % 256;
        self.pos + pad
    }
}

impl<'a> BlobSink for SliceBlobWriter<'a> {
    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]) {
        let pad = (256 - (self.pos % 256)) % 256;
        if pad > 0 {
            self.buf[self.pos..self.pos + pad].fill(0);
            self.pos += pad;
        }
        let off = self.pos;
        assert!(off + len <= self.buf.len(), "SliceBlobWriter overflow: {} > {}", off + len, self.buf.len());
        self.pos += len;
        (off, &mut self.buf[off..off + len])
    }
}

/// Builds a 256-byte aligned contiguous host blob for a transformer block or stage.
pub struct BlobBuilder {
    buf: Vec<u8>,
}

impl BlobSink for BlobBuilder {
    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]) {
        BlobBuilder::alloc_aligned_slice(self, len)
    }
}

impl BlobBuilder {
    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn from_vec(mut buf: Vec<u8>) -> Self {
        buf.clear();
        Self { buf }
    }

    pub fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]) {
        let pad = (256 - (self.buf.len() % 256)) % 256;
        if pad > 0 {
            self.buf.resize(self.buf.len() + pad, 0);
        }
        let off = self.buf.len();
        let cap = self.buf.capacity();
        if off + len <= cap {
            // Fast path when `buf` was pre-allocated & pre-faulted: advance len without double-zeroing!
            unsafe { self.buf.set_len(off + len) };
        } else {
            self.buf.resize(off + len, 0);
        }
        (off, &mut self.buf[off..off + len])
    }

    pub fn push_aligned(&mut self, bytes: &[u8]) -> usize {
        let pad = (256 - (self.buf.len() % 256)) % 256;
        if pad > 0 {
            self.buf.resize(self.buf.len() + pad, 0);
        }
        let off = self.buf.len();
        self.buf.extend_from_slice(bytes);
        off
    }

    pub fn extend_unaligned(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn push_pod<T: bytemuck::Pod>(&mut self, slice: &[T]) -> usize {
        self.push_aligned(bytemuck::cast_slice(slice))
    }

    pub fn len(&self) -> usize {
        let pad = (256 - (self.buf.len() % 256)) % 256;
        self.buf.len() + pad
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn finish_pinned(mut self) -> Result<PinnedHostBuffer> {
        let pad = (256 - (self.buf.len() % 256)) % 256;
        if pad > 0 {
            self.buf.resize(self.buf.len() + pad, 0);
        }
        let mut pinned = PinnedHostBuffer::alloc(self.buf.len())?;
        pinned.as_mut_slice().copy_from_slice(&self.buf);
        Ok(pinned)
    }

    pub fn finish_vec(mut self) -> Vec<u8> {
        let pad = (256 - (self.buf.len() % 256)) % 256;
        if pad > 0 {
            self.buf.resize(self.buf.len() + pad, 0);
        }
        self.buf
    }
}

#[derive(Debug, Clone)]
pub struct SvdResidualSpec {
    pub rank: usize,
    pub down_bf16_off: usize,      // [rank, in_features] BF16
    pub up_bf16_off: usize,        // [out_features, rank] BF16
    pub smooth_off: Option<usize>, // [in_features] BF16/FP16
}

impl SvdResidualSpec {
    pub fn relocate(&mut self, delta: usize) {
        self.down_bf16_off += delta;
        self.up_bf16_off += delta;
        if let Some(s) = &mut self.smooth_off {
            *s += delta;
        }
    }
}

pub const DEFAULT_W4A8_CODEBOOK16: [f32; 16] = [
    -0.980602, -0.794529, -0.638165, -0.500986, -0.377321, -0.263187, -0.155210, -0.050720,
    0.052541, 0.156985, 0.265284, 0.379533, 0.502636, 0.638953, 0.794876, 0.980671,
];

#[derive(Debug, Clone)]
pub struct MixedSiblingPart {
    pub col_offset: usize,
    pub spec: LinearSpec,
}

#[derive(Debug, Clone)]
pub enum LinearEncoding {
    Int8ConvRot {
        group_size: usize,
        w_off: usize,
        scale_off: usize,
        scale_is_scalar: bool,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
    },
    Dense {
        dtype: DType,
        w_off: usize,
        bias_off: Option<usize>,
    },
    Fp8E4M3 {
        w_off: usize,
        w_scale_f32_off: usize,
        w_scale_is_scalar: bool,
        input_scale_f32_off: Option<usize>,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
        full_precision_mm: bool,
        svd: Option<SvdResidualSpec>,
    },
    MxFp8 {
        w_e4m3_off: usize,
        scale_e8m0_off: usize,
        swizzled_scale_off: usize,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
        svd: Option<SvdResidualSpec>,
    },
    NvFp4 {
        w_fp4_off: usize,
        sfb_ue4m3_off: usize,
        w_scale2_f32_off: usize,
        pre_quant_scale_off: Option<usize>,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
        full_precision_mm: bool,
        svd: Option<SvdResidualSpec>,
    },
    W4A8ConvRot {
        group_size: usize,
        convrot_groupsize: usize,
        w_q4_off: usize,
        s_rel_e4m3_off: usize,
        s_channel_f32_off: usize,
        codebook16_f32_off: usize,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
        svd: Option<SvdResidualSpec>,
    },
    Gguf {
        ggml_type: u32,
        w_blocks_off: usize,
        bias_f32_off: Option<usize>,
        bias_out_off: Option<usize>,
    },
    MixedSiblings {
        parts: Vec<MixedSiblingPart>,
    },
}

#[derive(Debug, Clone)]
pub struct LinearSpec {
    pub out_features: usize,
    pub in_features: usize,
    pub encoding: LinearEncoding,
}

impl LinearSpec {
    #[inline]
    pub fn needs_quant_scratch(&self) -> bool {
        match &self.encoding {
            LinearEncoding::Dense {
                dtype: DType::BF16 | DType::F16,
                ..
            } => false,
            // `Dense { dtype: DType::F32 }` inside a 16-bit activation stream uses `c_i32` (`[M, N]` f32)
            // and `act_buf` (`[M, K]` f32) for full IEEE FP32 matmul upcast/downcast!
            _ => true,
        }
    }

    pub fn relocate_offsets(&mut self, delta: usize) {
        match &mut self.encoding {
            LinearEncoding::Int8ConvRot {
                w_off,
                scale_off,
                bias_f32_off,
                bias_out_off,
                ..
            } => {
                *w_off += delta;
                *scale_off += delta;
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
            }
            LinearEncoding::Dense { w_off, bias_off, .. } => {
                *w_off += delta;
                if let Some(b) = bias_off {
                    *b += delta;
                }
            }
            LinearEncoding::Fp8E4M3 {
                w_off,
                w_scale_f32_off,
                input_scale_f32_off,
                bias_f32_off,
                bias_out_off,
                svd,
                ..
            } => {
                *w_off += delta;
                *w_scale_f32_off += delta;
                if let Some(s) = input_scale_f32_off {
                    *s += delta;
                }
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
                if let Some(sv) = svd {
                    sv.relocate(delta);
                }
            }
            LinearEncoding::MxFp8 {
                w_e4m3_off,
                scale_e8m0_off,
                swizzled_scale_off,
                bias_f32_off,
                bias_out_off,
                svd,
            } => {
                *w_e4m3_off += delta;
                *scale_e8m0_off += delta;
                *swizzled_scale_off += delta;
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
                if let Some(sv) = svd {
                    sv.relocate(delta);
                }
            }
            LinearEncoding::NvFp4 {
                w_fp4_off,
                sfb_ue4m3_off,
                w_scale2_f32_off,
                pre_quant_scale_off,
                bias_f32_off,
                bias_out_off,
                svd,
                ..
            } => {
                *w_fp4_off += delta;
                *sfb_ue4m3_off += delta;
                *w_scale2_f32_off += delta;
                if let Some(p) = pre_quant_scale_off {
                    *p += delta;
                }
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
                if let Some(sv) = svd {
                    sv.relocate(delta);
                }
            }
            LinearEncoding::W4A8ConvRot {
                w_q4_off,
                s_rel_e4m3_off,
                s_channel_f32_off,
                codebook16_f32_off,
                bias_f32_off,
                bias_out_off,
                svd,
                ..
            } => {
                *w_q4_off += delta;
                *s_rel_e4m3_off += delta;
                *s_channel_f32_off += delta;
                *codebook16_f32_off += delta;
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
                if let Some(sv) = svd {
                    sv.relocate(delta);
                }
            }
            LinearEncoding::Gguf {
                w_blocks_off,
                bias_f32_off,
                bias_out_off,
                ..
            } => {
                *w_blocks_off += delta;
                if let Some(b) = bias_f32_off {
                    *b += delta;
                }
                if let Some(b) = bias_out_off {
                    *b += delta;
                }
            }
            LinearEncoding::MixedSiblings { parts } => {
                for part in parts {
                    part.spec.relocate_offsets(delta);
                }
            }
        }
    }
}

/// Resolves the execution & storage `DType` for an unquantized linear weight:
/// - In a mixed-precision checkpoint (`st.has_mixed_non_f32_weights()`), any linear weight
///   explicitly stored as `DType::F32` is preserved in full `DType::F32` (`4` bytes/param, IEEE `FP32` GEMM),
///   matching ComfyUI's per-layer `manual_cast` mixed-precision behavior.
/// - All other unquantized layers (or legacy all-`F32` checkpoints) use `compute_dtype` (`BF16`/`F16`/`F32`).
#[inline]
pub fn effective_unquantized_dtype(
    st: &SafetensorsFile,
    src_dt: DType,
    compute_dtype: DType,
) -> DType {
    if src_dt == DType::F32 && st.has_mixed_non_f32_weights() {
        DType::F32
    } else {
        match compute_dtype {
            DType::F32 | DType::F16 | DType::BF16 => compute_dtype,
            _ => DType::BF16,
        }
    }
}

/// Estimates the 256-byte-aligned packed byte footprint of `prefix` inside a `BlobSink`,
/// enabling tight VMM reservation for `NVFP4`, `MXFP8`, `GGUF`, `W4A8`, `FP8`, `INT8`, `BF16`, and mixed `FP32` models!
pub fn estimate_packed_linear_bytes(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
) -> Result<usize> {
    let align = |x: usize| (x + 255) & !255;
    let (n, k) = st.linear_logical_shape(prefix)?;
    let mut total = match st.module_quant_spec(prefix)? {
        QuantSpec::NvFp4 { .. } => {
            let mut b = align(n * (k / 2)) + align(n * (k / 16)) + align(n * 4);
            if st.contains(&format!("{prefix}.pre_quant_scale")) {
                b += align(k * 2);
            }
            b
        }
        QuantSpec::MxFp8 { orig_shape, .. } => {
            if orig_shape.is_some() && (k % 32 != 0) {
                align(n * k * compute_dtype.byte_size())
            } else {
                let kb = (k + 31) / 32;
                let swiz_bytes = (((n + 127) / 128) * 128) * (((kb + 3) / 4) * 4);
                align(n * k) + align(n * kb) + align(swiz_bytes) + 512
            }
        }
        QuantSpec::Gguf { ggml_type } => {
            let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
            if k % blk_elems == 0 {
                align(n * (k / blk_elems) * blk_bytes) + 256
            } else {
                align(n * k * compute_dtype.byte_size())
            }
        }
        QuantSpec::AsymW4A8Int8 { group_size, .. } => {
            align(n * (k / 2)) + align(n * (k / group_size.max(1))) + align(n * 4) + 256
        }
        QuantSpec::Float8E4M3 { .. } => align(n * k) + align(n * 4) + 256,
        QuantSpec::Int8Tensorwise { .. } => align(n * k) + align(n * 4),
        QuantSpec::Unquantized(src_dt) => {
            let eff_dt = effective_unquantized_dtype(st, src_dt, compute_dtype);
            align(n * k * eff_dt.byte_size())
        }
    };
    if st.contains(&format!("{prefix}.bias")) {
        total += align(n * 4) + align(n * 2);
    }
    for dk in ["svd_down", "proj_down", "lora_down"] {
        let key = format!("{prefix}.{dk}");
        if st.contains(&key) {
            let m = st.meta(&key)?;
            let r = if m.shape[0] == k { m.shape[1] } else { m.shape[0] };
            total += align(r * k * 2) + align(n * r * 2) + align(k * 2);
            break;
        }
    }
    Ok(total + 512)
}

fn bf16_vec_from_le_bytes(raw: &[u8]) -> Vec<bf16> {
    raw.chunks_exact(2)
        .map(|c| bf16::from_bits(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

fn read_optional_svd_residual(
    st: &SafetensorsFile,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<Option<SvdResidualSpec>> {
    let (down_key, up_key) = if st.contains(&format!("{prefix}.svd_down")) && st.contains(&format!("{prefix}.svd_up")) {
        (format!("{prefix}.svd_down"), format!("{prefix}.svd_up"))
    } else if st.contains(&format!("{prefix}.proj_down")) && st.contains(&format!("{prefix}.proj_up")) {
        (format!("{prefix}.proj_down"), format!("{prefix}.proj_up"))
    } else if st.contains(&format!("{prefix}.lora_down")) && st.contains(&format!("{prefix}.lora_up")) {
        (format!("{prefix}.lora_down"), format!("{prefix}.lora_up"))
    } else {
        return Ok(None);
    };

    let dm = st.meta(&down_key)?;
    let um = st.meta(&up_key)?;
    if dm.shape.len() != 2 || um.shape.len() != 2 {
        bail!("SVDQuant residual tensors at {prefix} must be 2D");
    }

    // Normalize `down` to `[rank, in_features]` BF16
    let (rank, down_bf16): (usize, Vec<bf16>) = if dm.shape[1] == in_features {
        let r = dm.shape[0];
        let raw = st.read_bf16_bytes(&down_key)?;
        (r, bf16_vec_from_le_bytes(&raw))
    } else if dm.shape[0] == in_features {
        let r = dm.shape[1];
        let fv = st.read_f32_vec(&down_key)?;
        let mut tr = vec![bf16::ZERO; r * in_features];
        for k_i in 0..in_features {
            for r_i in 0..r {
                tr[r_i * in_features + k_i] = bf16::from_f32(fv[k_i * r + r_i]);
            }
        }
        (r, tr)
    } else {
        bail!("SVDQuant down shape {:?} incompatible with in_features={in_features}", dm.shape);
    };

    // Normalize `up` to `[out_features, rank]` BF16
    let up_bf16: Vec<bf16> = if um.shape[0] == out_features && um.shape[1] == rank {
        let raw = st.read_bf16_bytes(&up_key)?;
        bf16_vec_from_le_bytes(&raw)
    } else if um.shape[1] == out_features && um.shape[0] == rank {
        let fv = st.read_f32_vec(&up_key)?;
        let mut tr = vec![bf16::ZERO; out_features * rank];
        for r_i in 0..rank {
            for n_i in 0..out_features {
                tr[n_i * rank + r_i] = bf16::from_f32(fv[r_i * out_features + n_i]);
            }
        }
        tr
    } else {
        bail!("SVDQuant up shape {:?} incompatible with ({out_features}, {rank})", um.shape);
    };

    let down_bf16_off = builder.push_pod(&down_bf16);
    let up_bf16_off = builder.push_pod(&up_bf16);

    let smooth_key = if st.contains(&format!("{prefix}.svd_smooth")) {
        Some(format!("{prefix}.svd_smooth"))
    } else if st.contains(&format!("{prefix}.smooth_factor")) {
        Some(format!("{prefix}.smooth_factor"))
    } else {
        None
    };
    let smooth_off = if let Some(sk) = smooth_key {
        match compute_dtype {
            DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&sk)?)),
            _ => Some(builder.push_aligned(&st.read_bf16_bytes(&sk)?)),
        }
    } else {
        None
    };

    Ok(Some(SvdResidualSpec {
        rank,
        down_bf16_off,
        up_bf16_off,
        smooth_off,
    }))
}

struct LoraPinnedState {
    slots: [PinnedHostBuffer; 2],
    h2d_done: [GpuEvent; 2],
    slot_in_flight: [bool; 2],
    next_parity: usize,
}

/// Reusable GPU scratch + double-buffered pinned host DMA staging for LoRA weight merging at load time.
pub struct GpuLoraMerger {
    backend: Arc<CudaBackend>,
    scratch: VmmAllocation,
    pinned_state: Mutex<LoraPinnedState>,
}

impl GpuLoraMerger {
    pub fn new(backend: &Arc<CudaBackend>, max_scratch_bytes: usize) -> Result<Self> {
        let scratch = VmmAllocation::alloc(backend, max_scratch_bytes)?;
        // Slot 0 (336 MiB) handles both BF16 & INT8 merges; Slot 1 (184 MiB) ping-pongs H2D across all 200 INT8 merges!
        let state = LoraPinnedState {
            slots: [
                PinnedHostBuffer::alloc(336 << 20)?,
                PinnedHostBuffer::alloc(184 << 20)?,
            ],
            h2d_done: [GpuEvent::new()?, GpuEvent::new()?],
            slot_in_flight: [false, false],
            next_parity: 0,
        };
        Ok(Self {
            backend: Arc::clone(backend),
            scratch,
            pinned_state: Mutex::new(state),
        })
    }

    pub fn sync(&self) -> Result<()> {
        self.backend.sync_compute()
    }

    /// Uploads host bytes of any size (`<= 336 MiB`) into `dst_vmm[dst_off..]` via pinned staging on `compute_stream`.
    pub fn upload_small_to_vmm(&self, dst_vmm: &VmmAllocation, dst_off: usize, bytes: &[u8]) -> Result<()> {
        if bytes.is_empty() {
            return Ok(());
        }
        let stream = self.backend.compute_stream();
        let mut st = self.pinned_state.lock().unwrap();
        let parity = if bytes.len() > st.slots[1].as_slice().len() {
            if st.slot_in_flight[0] {
                st.h2d_done[0].synchronize()?;
            }
            0
        } else {
            let p = st.next_parity;
            st.next_parity ^= 1;
            if st.slot_in_flight[p] {
                st.h2d_done[p].synchronize()?;
            }
            p
        };
        par_copy_bytes(&mut st.slots[parity].as_mut_slice()[0..bytes.len()], bytes);
        dst_vmm.copy_from_host_async(dst_off, &st.slots[parity].as_slice()[0..bytes.len()], stream)?;
        st.h2d_done[parity].record(stream)?;
        st.slot_in_flight[parity] = true;
        Ok(())
    }

    /// Merges INT8 ConvRot + LoRA 100% on GPU and writes `(q_i8, w_scale)` DIRECTLY into `dst_vmm` via `d2d_copy_async`
    /// with double-buffered pinned H2D pipelining (zero D2H, zero CPU heap Vec, zero CPU-GPU stall!).
    #[allow(clippy::too_many_arguments)]
    pub fn merge_int8_convrot_to_vmm(
        &self,
        layer_key: &str,
        w_i8: &[u8],
        w_scale: &[f32],
        n: usize,
        k: usize,
        group_size: usize,
        lora: &LoraPair<'_>,
        dst_vmm: &VmmAllocation,
        w_off: usize,
        scale_off: usize,
    ) -> Result<()> {
        let stream = self.backend.compute_stream();
        let align = |x: usize| (x + 255) & !255;

        let sc_bytes: &[u8] = bytemuck::cast_slice(w_scale);
        let a_len = lora.lora_a_bytes.len();
        let b_len = lora.lora_b_bytes.len();

        let off_qi8 = 0usize;
        let off_sc = align(off_qi8 + n * k);
        let off_wf32 = align(off_sc + sc_bytes.len());
        let off_at_f32 = align(off_wf32 + n * k * 4);
        let off_b_f32 = align(off_at_f32 + k * lora.rank * 4);
        let off_tmp_a = align(off_b_f32 + n * lora.rank * 4);
        let off_tmp_b = align(off_tmp_a + a_len + 256);
        let off_sc_out = align(off_tmp_b + b_len + 256);

        let mut st = self.pinned_state.lock().unwrap();
        let parity = st.next_parity;
        st.next_parity ^= 1;
        if st.slot_in_flight[parity] {
            st.h2d_done[parity].synchronize()?;
        }

        let p_w = 0usize;
        let p_sc = align(p_w + w_i8.len());
        let p_a = align(p_sc + sc_bytes.len());
        let p_b = align(p_a + a_len);
        assert!(p_b + b_len <= st.slots[parity].as_slice().len(), "pinned slot too small for INT8 LoRA merge");

        {
            let ps = st.slots[parity].as_mut_slice();
            par_copy_bytes(&mut ps[p_w..p_w + w_i8.len()], w_i8);
            ps[p_sc..p_sc + sc_bytes.len()].copy_from_slice(sc_bytes);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }

        let b_dst_off = if lora.lora_b_dtype == DType::F32 { off_b_f32 } else { off_tmp_b };
        {
            let ps = st.slots[parity].as_slice();
            self.scratch.copy_from_host_async(off_qi8, &ps[p_w..p_w + w_i8.len()], stream)?;
            self.scratch.copy_from_host_async(off_sc, &ps[p_sc..p_sc + sc_bytes.len()], stream)?;
            self.scratch.copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch.copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
        }
        st.h2d_done[parity].record(stream)?;
        st.slot_in_flight[parity] = true;

        unsafe {
            dk_dequant_convrot_i8_to_f32(
                self.scratch.ptr_offset(off_qi8) as *const i8,
                self.scratch.ptr_offset(off_sc) as *const f32,
                i32::from(w_scale.len() == 1),
                self.scratch.ptr_offset(off_wf32) as *mut f32,
                n as i64,
                k as i64,
                group_size as i32,
                stream,
            );

            dk_transpose_to_f32(
                self.scratch.ptr_offset(off_tmp_a),
                self.scratch.ptr_offset(off_at_f32) as *mut f32,
                lora.rank as i64,
                k as i64,
                lora.lora_a_dtype.gemm_code(),
                stream,
            );

            if lora.lora_b_dtype != DType::F32 {
                self.cast_raw_to_f32_on_gpu(off_tmp_b, off_b_f32, lora.lora_b_dtype, n * lora.rank)?;
            }

            self.backend.gemm_float_raw(
                self.scratch.ptr_offset(off_b_f32),
                self.scratch.ptr_offset(off_at_f32),
                std::ptr::null(),
                self.scratch.ptr_offset(off_wf32),
                n,
                k,
                lora.rank,
                DType::F32,
                lora.scale,
                1.0,
            )?;

            let seed = deterministic_layer_seed(layer_key);
            dk_rotate_quant_f32_to_i8(
                self.scratch.ptr_offset(off_wf32) as *const f32,
                self.scratch.ptr_offset(off_qi8) as *mut i8,
                self.scratch.ptr_offset(off_sc_out) as *mut f32,
                n as i64,
                k as i64,
                group_size as i32,
                seed,
                stream,
            );

            dinkster_hal::d2d_copy_async(dst_vmm.ptr_offset(w_off), self.scratch.ptr_offset(off_qi8), n * k, stream)?;
            dinkster_hal::d2d_copy_async(dst_vmm.ptr_offset(scale_off), self.scratch.ptr_offset(off_sc_out), n * 4, stream)?;
        }
        Ok(())
    }

    unsafe fn cast_raw_to_f32_on_gpu(&self, src_off: usize, dst_off: usize, dtype: DType, elem_count: usize) -> Result<()> {
        let stream = self.backend.compute_stream();
        match dtype {
            DType::F32 => {
                if src_off != dst_off {
                    dinkster_hal::d2d_copy_async(
                        self.scratch.ptr_offset(dst_off),
                        self.scratch.ptr_offset(src_off),
                        elem_count * 4,
                        stream,
                    )?;
                }
                Ok(())
            }
            DType::BF16 => {
                dk_cast_bf16_to_f32(
                    self.scratch.ptr_offset(src_off),
                    self.scratch.ptr_offset(dst_off) as *mut f32,
                    elem_count as i64,
                    stream,
                );
                Ok(())
            }
            DType::F16 => {
                dk_cast_f16_to_f32(
                    self.scratch.ptr_offset(src_off),
                    self.scratch.ptr_offset(dst_off) as *mut f32,
                    elem_count as i64,
                    stream,
                );
                Ok(())
            }
            other => bail!("Unsupported LoRA weight dtype: {other:?}"),
        }
    }

    unsafe fn cast_raw_to_bf16_on_gpu(&self, src_off: usize, dst_off: usize, dtype: DType, elem_count: usize) -> Result<()> {
        let stream = self.backend.compute_stream();
        match dtype {
            DType::BF16 => {
                if src_off != dst_off {
                    dinkster_hal::d2d_copy_async(
                        self.scratch.ptr_offset(dst_off),
                        self.scratch.ptr_offset(src_off),
                        elem_count * 2,
                        stream,
                    )?;
                }
                Ok(())
            }
            DType::F32 => {
                dk_cast_f32_to_bf16(
                    self.scratch.ptr_offset(src_off) as *const f32,
                    self.scratch.ptr_offset(dst_off),
                    elem_count as i64,
                    stream,
                );
                Ok(())
            }
            DType::F16 => {
                dk_cast_f16_to_bf16(
                    self.scratch.ptr_offset(src_off),
                    self.scratch.ptr_offset(dst_off),
                    elem_count as i64,
                    stream,
                );
                Ok(())
            }
            other => bail!("Unsupported LoRA weight dtype: {other:?}"),
        }
    }

    /// Merges `W_f32 = dequant_convrot(W_i8, w_scale) + lora.scale * (B_bf16 @ A_bf16)` on Tensor Cores
    /// and writes the quantized INT8 output directly into `dst_q` inside `BlobBuilder` (zero temp Vec!).
    #[allow(clippy::too_many_arguments)]
    pub fn merge_int8_convrot(
        &self,
        layer_key: &str,
        w_i8: &[u8],
        w_scale: &[f32],
        n: usize,
        k: usize,
        group_size: usize,
        lora: &LoraPair<'_>,
        dst_q: &mut [u8],
    ) -> Result<Vec<f32>> {
        let stream = self.backend.compute_stream();
        let align = |x: usize| (x + 255) & !255;

        let sc_bytes: &[u8] = bytemuck::cast_slice(w_scale);
        let a_len = lora.lora_a_bytes.len();
        let b_len = lora.lora_b_bytes.len();

        let off_qi8 = 0usize;
        let off_sc = align(off_qi8 + n * k);
        let off_wf32 = align(off_sc + sc_bytes.len());
        let off_at_f32 = align(off_wf32 + n * k * 4);
        let off_b_f32 = align(off_at_f32 + k * lora.rank * 4);
        let off_tmp_a = align(off_b_f32 + n * lora.rank * 4);
        let off_tmp_b = align(off_tmp_a + a_len + 256);
        let off_sc_out = align(off_tmp_b + b_len + 256);

        let mut st = self.pinned_state.lock().unwrap();
        if st.slot_in_flight[0] {
            st.h2d_done[0].synchronize()?;
        }
        let pinned = &mut st.slots[0];
        let p_w = 0usize;
        let p_sc = align(p_w + w_i8.len());
        let p_a = align(p_sc + sc_bytes.len());
        let p_b = align(p_a + a_len);
        let p_total_in = p_b + b_len;
        assert!(p_total_in <= pinned.as_slice().len(), "pinned_io too small for INT8 LoRA merge");

        {
            let ps = pinned.as_mut_slice();
            par_copy_bytes(&mut ps[p_w..p_w + w_i8.len()], w_i8);
            ps[p_sc..p_sc + sc_bytes.len()].copy_from_slice(sc_bytes);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }

        let b_dst_off = if lora.lora_b_dtype == DType::F32 { off_b_f32 } else { off_tmp_b };
        {
            let ps = pinned.as_slice();
            self.scratch.copy_from_host_async(off_qi8, &ps[p_w..p_w + w_i8.len()], stream)?;
            self.scratch.copy_from_host_async(off_sc, &ps[p_sc..p_sc + sc_bytes.len()], stream)?;
            self.scratch.copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch.copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
        }

        unsafe {
            dk_dequant_convrot_i8_to_f32(
                self.scratch.ptr_offset(off_qi8) as *const i8,
                self.scratch.ptr_offset(off_sc) as *const f32,
                i32::from(w_scale.len() == 1),
                self.scratch.ptr_offset(off_wf32) as *mut f32,
                n as i64,
                k as i64,
                group_size as i32,
                stream,
            );

            dk_transpose_to_f32(
                self.scratch.ptr_offset(off_tmp_a),
                self.scratch.ptr_offset(off_at_f32) as *mut f32,
                lora.rank as i64,
                k as i64,
                lora.lora_a_dtype.gemm_code(),
                stream,
            );

            if lora.lora_b_dtype != DType::F32 {
                self.cast_raw_to_f32_on_gpu(off_tmp_b, off_b_f32, lora.lora_b_dtype, n * lora.rank)?;
            }

            self.backend.gemm_float_raw(
                self.scratch.ptr_offset(off_b_f32),
                self.scratch.ptr_offset(off_at_f32),
                std::ptr::null(),
                self.scratch.ptr_offset(off_wf32),
                n,
                k,
                lora.rank,
                DType::F32,
                lora.scale,
                1.0,
            )?;

            let seed = deterministic_layer_seed(layer_key);
            dk_rotate_quant_f32_to_i8(
                self.scratch.ptr_offset(off_wf32) as *const f32,
                self.scratch.ptr_offset(off_qi8) as *mut i8,
                self.scratch.ptr_offset(off_sc_out) as *mut f32,
                n as i64,
                k as i64,
                group_size as i32,
                seed,
                stream,
            );
        }

        let q_len = n * k;
        let out_sc_bytes = n * 4;
        let p_sc_out = align(q_len);
        {
            let ps = pinned.as_mut_slice();
            self.scratch.copy_to_host_async(off_qi8, &mut ps[0..q_len], stream)?;
            self.scratch.copy_to_host_async(off_sc_out, &mut ps[p_sc_out..p_sc_out + out_sc_bytes], stream)?;
        }
        self.backend.sync_compute()?;

        let mut out_sc = vec![0.0f32; n];
        {
            let ps = pinned.as_slice();
            par_copy_bytes(dst_q, &ps[0..q_len]);
            bytemuck::cast_slice_mut::<f32, u8>(&mut out_sc)
                .copy_from_slice(&ps[p_sc_out..p_sc_out + out_sc_bytes]);
        }
        Ok(out_sc)
    }

    pub fn merge_bf16(
        &self,
        w_bf16: &[u8],
        n: usize,
        k: usize,
        lora: &LoraPair<'_>,
        dst_bf16: &mut [u8],
    ) -> Result<()> {
        let stream = self.backend.compute_stream();
        let align = |x: usize| (x + 255) & !255;

        let a_len = lora.lora_a_bytes.len();
        let b_len = lora.lora_b_bytes.len();

        let off_wbf16 = 0usize;
        let off_wf32 = align(off_wbf16 + n * k * 2);
        let off_at_bf16 = align(off_wf32 + n * k * 4);
        let off_b_bf16 = align(off_at_bf16 + k * lora.rank * 2);
        let off_tmp_a = align(off_b_bf16 + n * lora.rank * 2);
        let off_tmp_b = align(off_tmp_a + a_len + 256);

        let mut st = self.pinned_state.lock().unwrap();
        if st.slot_in_flight[0] {
            st.h2d_done[0].synchronize()?;
        }
        let pinned = &mut st.slots[0];
        let p_w = 0usize;
        let p_a = align(p_w + w_bf16.len());
        let p_b = align(p_a + a_len);
        assert!(p_b + b_len <= pinned.as_slice().len(), "pinned_io too small for BF16 LoRA merge");

        {
            let ps = pinned.as_mut_slice();
            par_copy_bytes(&mut ps[p_w..p_w + w_bf16.len()], w_bf16);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }
        let b_dst_off = if lora.lora_b_dtype == DType::BF16 { off_b_bf16 } else { off_tmp_b };
        {
            let ps = pinned.as_slice();
            self.scratch.copy_from_host_async(off_wbf16, &ps[p_w..p_w + w_bf16.len()], stream)?;
            self.scratch.copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch.copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
        }

        unsafe {
            dk_cast_bf16_to_f32(
                self.scratch.ptr_offset(off_wbf16),
                self.scratch.ptr_offset(off_wf32) as *mut f32,
                (n * k) as i64,
                stream,
            );
            dk_transpose_to_bf16(
                self.scratch.ptr_offset(off_tmp_a),
                self.scratch.ptr_offset(off_at_bf16),
                lora.rank as i64,
                k as i64,
                lora.lora_a_dtype.gemm_code(),
                stream,
            );
            if lora.lora_b_dtype != DType::BF16 {
                self.cast_raw_to_bf16_on_gpu(off_tmp_b, off_b_bf16, lora.lora_b_dtype, n * lora.rank)?;
            }

            self.backend.gemm_bf16_f32_raw(
                self.scratch.ptr_offset(off_b_bf16),
                self.scratch.ptr_offset(off_at_bf16),
                self.scratch.ptr_offset(off_wf32) as *mut f32,
                n,
                k,
                lora.rank,
                lora.scale,
                1.0,
            )?;
            dk_cast_f32_to_bf16(
                self.scratch.ptr_offset(off_wf32) as *const f32,
                self.scratch.ptr_offset(off_wbf16),
                (n * k) as i64,
                stream,
            );
        }

        let out_bytes = n * k * 2;
        self.scratch.copy_to_host_async(off_wbf16, &mut pinned.as_mut_slice()[0..out_bytes], stream)?;
        self.backend.sync_compute()?;

        par_copy_bytes(dst_bf16, &pinned.as_slice()[0..out_bytes]);
        Ok(())
    }

    pub fn merge_bf16_to_vmm(
        &self,
        w_bf16: &[u8],
        n: usize,
        k: usize,
        lora: &LoraPair<'_>,
        dst_vmm: &VmmAllocation,
        dst_off: usize,
    ) -> Result<()> {
        let stream = self.backend.compute_stream();
        let align = |x: usize| (x + 255) & !255;

        let a_len = lora.lora_a_bytes.len();
        let b_len = lora.lora_b_bytes.len();

        let off_wbf16 = 0usize;
        let off_wf32 = align(off_wbf16 + n * k * 2);
        let off_at_f32 = align(off_wf32 + n * k * 4);
        let off_b_f32 = align(off_at_f32 + k * lora.rank * 4);
        let off_tmp_a = align(off_b_f32 + n * lora.rank * 4);
        let off_tmp_b = align(off_tmp_a + a_len + 256);

        let mut st = self.pinned_state.lock().unwrap();
        if st.slot_in_flight[0] {
            st.h2d_done[0].synchronize()?;
        }
        let p_w = 0usize;
        let p_a = align(p_w + w_bf16.len());
        let p_b = align(p_a + a_len);
        assert!(p_b + b_len <= st.slots[0].as_slice().len(), "pinned_io too small for BF16 LoRA merge");

        {
            let ps = st.slots[0].as_mut_slice();
            par_copy_bytes(&mut ps[p_w..p_w + w_bf16.len()], w_bf16);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }
        let b_dst_off = if lora.lora_b_dtype == DType::F32 { off_b_f32 } else { off_tmp_b };
        {
            let ps = st.slots[0].as_slice();
            self.scratch.copy_from_host_async(off_wbf16, &ps[p_w..p_w + w_bf16.len()], stream)?;
            self.scratch.copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch.copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
        }
        st.h2d_done[0].record(stream)?;
        st.slot_in_flight[0] = true;

        unsafe {
            dk_cast_bf16_to_f32(
                self.scratch.ptr_offset(off_wbf16),
                self.scratch.ptr_offset(off_wf32) as *mut f32,
                (n * k) as i64,
                stream,
            );
            dk_transpose_to_f32(
                self.scratch.ptr_offset(off_tmp_a),
                self.scratch.ptr_offset(off_at_f32) as *mut f32,
                lora.rank as i64,
                k as i64,
                lora.lora_a_dtype.gemm_code(),
                stream,
            );
            if lora.lora_b_dtype != DType::F32 {
                self.cast_raw_to_f32_on_gpu(off_tmp_b, off_b_f32, lora.lora_b_dtype, n * lora.rank)?;
            }

            self.backend.gemm_float_raw(
                self.scratch.ptr_offset(off_b_f32),
                self.scratch.ptr_offset(off_at_f32),
                std::ptr::null(),
                self.scratch.ptr_offset(off_wf32),
                n,
                k,
                lora.rank,
                DType::F32,
                lora.scale,
                1.0,
            )?;
            dk_cast_f32_to_bf16(
                self.scratch.ptr_offset(off_wf32) as *const f32,
                dst_vmm.ptr_offset(dst_off),
                (n * k) as i64,
                stream,
            );
        }
        Ok(())
    }
}

fn read_fp8_weight_scale_vec(st: &SafetensorsFile, prefix: &str) -> Result<Vec<f32>> {
    for suffix in ["weight_scale", "scale_weight"] {
        let k = format!("{prefix}.{suffix}");
        if st.contains(&k) {
            let v = st.read_f32_vec(&k)?;
            if !v.is_empty() {
                return Ok(v);
            }
        }
    }
    Ok(vec![1.0f32])
}

fn read_fp8_input_scale_scalar(st: &SafetensorsFile, prefix: &str) -> Result<Option<f32>> {
    for suffix in ["input_scale", "scale_input"] {
        let k = format!("{prefix}.{suffix}");
        if st.contains(&k) {
            let v = st.read_f32_vec(&k)?;
            if !v.is_empty() {
                return Ok(Some(v[0]));
            }
        }
    }
    Ok(None)
}

fn e8m0_u8_to_f32_host(e: u8) -> f32 {
    if e == 255 {
        0.0f32
    } else {
        f32::from_bits((e as u32) << 23)
    }
}

/// Converts unswizzled `[rows, cols]` block scales into `cuBLASLt` `SWIZZLE_32_4_4`
/// (`[RoundUp(rows, 128), RoundUp(cols, 4)]`) layout.
fn swizzle_nvfp4_block_scales(unswizzled: &[u8], rows: usize, cols: usize) -> Vec<u8> {
    let r_tiles = (rows + 127) / 128;
    let c_tiles = (cols + 3) / 4;
    let mut out = vec![0u8; r_tiles * 128 * c_tiles * 4];
    for rt in 0..r_tiles {
        for ct in 0..c_tiles {
            for r32 in 0..4 {
                for r_in in 0..32 {
                    let src_r = rt * 128 + r32 * 32 + r_in;
                    if src_r >= rows {
                        continue;
                    }
                    for c_in in 0..4 {
                        let src_c = ct * 4 + c_in;
                        if src_c < cols {
                            let flat = ((rt * c_tiles + ct) * 512) + r_in * 16 + r32 * 4 + c_in;
                            out[flat] = unswizzled[src_r * cols + src_c];
                        }
                    }
                }
            }
        }
    }
    out
}

/// Packs an INT8 ConvRot or Dense linear layer directly into `dst_vmm` at `block_base_off + *cur_pos`
/// (returning block-relative offsets in `LinearSpec`!).
pub fn pack_linear_to_vmm_at(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
    lora: (&LoraArchive, &GpuLoraMerger),
    dst_vmm: &VmmAllocation,
    block_base_off: usize,
    cur_pos: &mut usize,
) -> Result<LinearSpec> {
    let align256 = |p: usize| (p + 255) & !255;
    let (out_features, in_features) = st.linear_logical_shape(prefix)?;
    let bias_key = format!("{prefix}.bias");
    let has_bias = st.contains(&bias_key);
    let (la, merger) = lora;
    let lora_pair = la.get_pair(prefix)?;

    match st.module_quant_spec(prefix)? {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = read_fp8_weight_scale_vec(st, prefix)?;
            let w_off = align256(*cur_pos);
            *cur_pos = w_off + out_features * in_features;
            let scale_off = align256(*cur_pos);
            let scale_is_scalar = false;
            *cur_pos = scale_off + out_features * 4;
            if let Some(pair) = &lora_pair {
                merger.merge_int8_convrot_to_vmm(
                    prefix,
                    raw_q,
                    &raw_sc,
                    out_features,
                    in_features,
                    convrot_groupsize,
                    pair,
                    dst_vmm,
                    block_base_off + w_off,
                    block_base_off + scale_off,
                )?;
            } else {
                merger.upload_small_to_vmm(dst_vmm, block_base_off + w_off, raw_q)?;
                if raw_sc.len() == 1 {
                    let expanded = vec![raw_sc[0]; out_features];
                    merger.upload_small_to_vmm(dst_vmm, block_base_off + scale_off, bytemuck::cast_slice(&expanded))?;
                } else {
                    merger.upload_small_to_vmm(dst_vmm, block_base_off + scale_off, bytemuck::cast_slice(&raw_sc))?;
                }
            }
            let (bias_f32_off, bias_out_off) = if has_bias {
                let b = st.read_f32_vec(&bias_key)?;
                let boff = align256(*cur_pos);
                *cur_pos = boff + b.len() * 4;
                merger.upload_small_to_vmm(dst_vmm, block_base_off + boff, bytemuck::cast_slice(&b))?;
                let out_boff = match compute_dtype {
                    DType::BF16 => {
                        let bb = st.read_bf16_bytes(&bias_key)?;
                        let o = align256(*cur_pos);
                        *cur_pos = o + bb.len();
                        merger.upload_small_to_vmm(dst_vmm, block_base_off + o, &bb)?;
                        Some(o)
                    }
                    DType::F16 => {
                        let bb = st.read_f16_bytes(&bias_key)?;
                        let o = align256(*cur_pos);
                        *cur_pos = o + bb.len();
                        merger.upload_small_to_vmm(dst_vmm, block_base_off + o, &bb)?;
                        Some(o)
                    }
                    _ => None,
                };
                (Some(boff), out_boff)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        QuantSpec::Unquantized(src_dt)
            if effective_unquantized_dtype(st, src_dt, compute_dtype) == DType::BF16 =>
        {
            let base = st.read_bf16_bytes(&format!("{prefix}.weight"))?;
            let w_off = align256(*cur_pos);
            *cur_pos = w_off + out_features * in_features * 2;
            if let Some(pair) = &lora_pair {
                merger.merge_bf16_to_vmm(&base, out_features, in_features, pair, dst_vmm, block_base_off + w_off)?;
            } else {
                merger.upload_small_to_vmm(dst_vmm, block_base_off + w_off, &base)?;
            }
            let bias_off = if has_bias {
                let bb = st.read_bf16_bytes(&bias_key)?;
                let boff = align256(*cur_pos);
                *cur_pos = boff + bb.len();
                merger.upload_small_to_vmm(dst_vmm, block_base_off + boff, &bb)?;
                Some(boff)
            } else {
                None
            };
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off,
                    bias_off,
                },
            })
        }
        _ => {
            let cap = estimate_packed_linear_bytes(st, prefix, compute_dtype)?;
            let mut tmp = BlobBuilder::with_capacity(cap);
            let mut sp = pack_linear(st, prefix, compute_dtype, Some(lora), &mut tmp)?;
            let bytes = tmp.finish_vec();
            let rel_off = align256(*cur_pos);
            *cur_pos = rel_off + bytes.len();
            merger.upload_small_to_vmm(dst_vmm, block_base_off + rel_off, &bytes)?;
            sp.relocate_offsets(rel_off);
            Ok(sp)
        }
    }
}

/// Packs a linear layer from `.safetensors` (+ optional LoRA merge) into any `BlobSink`.
pub fn pack_linear(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
    lora: Option<(&LoraArchive, &GpuLoraMerger)>,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let (out_features, in_features) = st.linear_logical_shape(prefix)?;
    let bias_key = format!("{prefix}.bias");
    let has_bias = st.contains(&bias_key);

    let lora_pair = if let Some((la, _)) = lora {
        la.get_pair(prefix)?
    } else {
        None
    };

    match st.module_quant_spec(prefix)? {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = read_fp8_weight_scale_vec(st, prefix)?;
            let (w_off, scales) = if let (Some(pair), Some((_, merger))) = (&lora_pair, lora) {
                let (off, dst_q) = builder.alloc_aligned_slice(out_features * in_features);
                let msc = merger.merge_int8_convrot(
                    prefix,
                    raw_q,
                    &raw_sc,
                    out_features,
                    in_features,
                    convrot_groupsize,
                    pair,
                    dst_q,
                )?;
                (off, msc)
            } else {
                // Push directly from zero-copy mmap slice without allocating an intermediate Vec<u8>!
                let (off, dst_q) = builder.alloc_aligned_slice(raw_q.len());
                par_copy_bytes(dst_q, raw_q);
                (off, raw_sc)
            };
            let full_scales: std::borrow::Cow<'_, [f32]> = if scales.len() == 1 {
                std::borrow::Cow::Owned(vec![scales[0]; out_features])
            } else {
                std::borrow::Cow::Borrowed(&scales)
            };
            let scale_off = builder.push_pod(&full_scales);
            let (bias_f32_off, bias_out_off) = if has_bias {
                let b = st.read_f32_vec(&bias_key)?;
                let bf32 = builder.push_pod(&b);
                let bout = match compute_dtype {
                    DType::BF16 => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => None,
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar: false,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        QuantSpec::Unquantized(src_dt) => {
            let target_dt = effective_unquantized_dtype(st, src_dt, compute_dtype);
            let w_off = match target_dt {
                DType::BF16 => {
                    let w_key = format!("{prefix}.weight");
                    if let (Some(pair), Some((_, merger))) = (&lora_pair, lora) {
                        let base = st.read_bf16_bytes(&w_key)?;
                        let (off, dst_bf16) = builder.alloc_aligned_slice(out_features * in_features * 2);
                        merger.merge_bf16(&base, out_features, in_features, pair, dst_bf16)?;
                        off
                    } else {
                        let len = st.bf16_byte_len(&w_key)?;
                        let (off, dst) = builder.alloc_aligned_slice(len);
                        st.write_bf16_into(&w_key, dst)?;
                        off
                    }
                }
                DType::F16 => {
                    let base = st.read_f16_bytes(&format!("{prefix}.weight"))?;
                    let (off, dst) = builder.alloc_aligned_slice(base.len());
                    par_copy_bytes(dst, &base);
                    off
                }
                DType::F32 => {
                    let mut fv = st.read_f32_vec(&format!("{prefix}.weight"))?;
                    if let Some(pair) = &lora_pair {
                        let (a_bf, b_bf) = pair.to_bf16_ab_alpha_folded(false)?;
                        let r = pair.rank;
                        let alpha_over_r = if r > 0 && pair.alpha != 0.0 {
                            pair.alpha / (r as f32)
                        } else {
                            1.0
                        };
                        let sc = pair.scale / alpha_over_r;
                        for n_i in 0..out_features {
                            for r_i in 0..r {
                                let bv = b_bf[n_i * r + r_i].to_f32() * sc;
                                if bv == 0.0 {
                                    continue;
                                }
                                let a_row = &a_bf[r_i * in_features..(r_i + 1) * in_features];
                                let w_row = &mut fv[n_i * in_features..(n_i + 1) * in_features];
                                for k_i in 0..in_features {
                                    w_row[k_i] += bv * a_row[k_i].to_f32();
                                }
                            }
                        }
                    }
                    builder.push_pod(&fv)
                }
                _ => unreachable!(),
            };
            let bias_off = if has_bias {
                match target_dt {
                    DType::BF16 => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    DType::F32 => Some(builder.push_pod(&st.read_f32_vec(&bias_key)?)),
                    _ => unreachable!(),
                }
            } else {
                None
            };
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Dense {
                    dtype: target_dt,
                    w_off,
                    bias_off,
                },
            })
        }
        QuantSpec::Float8E4M3 { full_precision_mm } => {
            let raw_fp8 = st.bytes(&format!("{prefix}.weight"))?;
            let w_off = builder.push_aligned(raw_fp8);
            let w_sc_vec = read_fp8_weight_scale_vec(st, prefix)?;
            let w_scale_is_scalar = w_sc_vec.len() == 1;
            let w_scale_f32_off = builder.push_pod(&w_sc_vec);
            let input_scale_f32_off = read_fp8_input_scale_scalar(st, prefix)?
                .map(|isc| builder.push_pod(&[isc]));
            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            let svd = read_optional_svd_residual(st, prefix, out_features, in_features, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Fp8E4M3 {
                    w_off,
                    w_scale_f32_off,
                    w_scale_is_scalar,
                    input_scale_f32_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm,
                    svd,
                },
            })
        }
        QuantSpec::MxFp8 {
            block_size,
            orig_shape,
            ..
        } => {
            if block_size != 32 {
                bail!("MXFP8 at {prefix} requires block_size=32, got {block_size}");
            }
            let w_meta = st.meta(&format!("{prefix}.weight"))?;
            let stor_rows = w_meta.shape[0];
            let stor_cols = w_meta.shape[1];
            let raw_w = st.bytes(&format!("{prefix}.weight"))?;
            let raw_bs = st.bytes(&format!("{prefix}.weight_scale"))?;
            let stor_k_blks = stor_cols / 32;
            let unsw_full = unswizzle_nvfp4_block_scales(raw_bs, stor_rows, stor_k_blks);

            if orig_shape.is_some() && (in_features % 32 != 0) {
                // Non-multiple-of-32 padded MXFP8 stem/head fallback: exact dequant + crop into Dense
                let mut dense_bf16 = vec![bf16::ZERO; out_features * in_features];
                for r in 0..out_features {
                    for c in 0..in_features {
                        let sc = e8m0_u8_to_f32_host(unsw_full[r * stor_k_blks + (c / 32)]);
                        let val = dinkster_safetensors::fp8_e4m3fn_to_f32(raw_w[r * stor_cols + c]) * sc;
                        dense_bf16[r * in_features + c] = bf16::from_f32(val);
                    }
                }
                let w_off = builder.push_pod(&dense_bf16);
                let bias_off = if has_bias {
                    Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?))
                } else {
                    None
                };
                return Ok(LinearSpec {
                    out_features,
                    in_features,
                    encoding: LinearEncoding::Dense {
                        dtype: DType::BF16,
                        w_off,
                        bias_off,
                    },
                });
            }

            let k_blks = in_features / 32;
            let (w_e4m3_off, scale_e8m0_off, swizzled_scale_off) =
                if stor_rows == out_features && stor_cols == in_features {
                    (
                        builder.push_aligned(raw_w),
                        builder.push_aligned(&unsw_full),
                        builder.push_aligned(raw_bs),
                    )
                } else {
                    let (woff, dst_w) = builder.alloc_aligned_slice(out_features * in_features);
                    for r in 0..out_features {
                        dst_w[r * in_features..(r + 1) * in_features]
                            .copy_from_slice(&raw_w[r * stor_cols..r * stor_cols + in_features]);
                    }
                    let mut cropped_unsw = vec![0u8; out_features * k_blks];
                    for r in 0..out_features {
                        cropped_unsw[r * k_blks..(r + 1) * k_blks]
                            .copy_from_slice(&unsw_full[r * stor_k_blks..r * stor_k_blks + k_blks]);
                    }
                    let swiz_vec = swizzle_nvfp4_block_scales(&cropped_unsw, out_features, k_blks);
                    let soff = builder.push_aligned(&cropped_unsw);
                    let swoff = builder.push_aligned(&swiz_vec);
                    (woff, soff, swoff)
                };
            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            let svd = read_optional_svd_residual(st, prefix, out_features, in_features, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::MxFp8 {
                    w_e4m3_off,
                    scale_e8m0_off,
                    swizzled_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    svd,
                },
            })
        }
        QuantSpec::Gguf { ggml_type } => {
            let (blk_elems, _) = ggml_type_block_info(ggml_type)?;
            let gpu_supported = matches!(ggml_type, 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 20 | 23)
                && (in_features % blk_elems == 0)
                && lora_pair.is_none();
            if !gpu_supported {
                // Static LoRA merge or exotic GGUF type fallback: dequantize on CPU into Dense
                let w_key = format!("{prefix}.weight");
                let w_off = if let (Some(pair), Some((_, merger))) = (&lora_pair, lora) {
                    let base = st.read_bf16_bytes(&w_key)?;
                    let (off, dst_bf16) = builder.alloc_aligned_slice(out_features * in_features * 2);
                    merger.merge_bf16(&base, out_features, in_features, pair, dst_bf16)?;
                    off
                } else {
                    let len = st.bf16_byte_len(&w_key)?;
                    let (off, dst) = builder.alloc_aligned_slice(len);
                    st.write_bf16_into(&w_key, dst)?;
                    off
                };
                let bias_off = if has_bias {
                    Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?))
                } else {
                    None
                };
                return Ok(LinearSpec {
                    out_features,
                    in_features,
                    encoding: LinearEncoding::Dense {
                        dtype: DType::BF16,
                        w_off,
                        bias_off,
                    },
                });
            }
            let raw_blocks = st.bytes(&format!("{prefix}.weight"))?;
            let w_blocks_off = builder.push_aligned(raw_blocks);
            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::Gguf {
                    ggml_type,
                    w_blocks_off,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        QuantSpec::NvFp4 { full_precision_mm } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let (w_fp4_off, dst_q) = builder.alloc_aligned_slice(raw_q.len());
            // Convert ComfyUI `hi_first` -> hardware `lo_first` once at load time!
            swap_nibbles_into(raw_q, dst_q);

            let raw_bs = st.bytes(&format!("{prefix}.weight_scale"))?;
            let unsw_bs = unswizzle_nvfp4_block_scales(raw_bs, out_features, in_features / 16);
            let sfb_ue4m3_off = builder.push_aligned(&unsw_bs);

            let ts2 = st.read_f32_vec(&format!("{prefix}.weight_scale_2"))?[0];
            let w_scale2_vec = vec![ts2; out_features];
            let w_scale2_f32_off = builder.push_pod(&w_scale2_vec);

            let pqs_key = format!("{prefix}.pre_quant_scale");
            let pre_quant_scale_off = if st.contains(&pqs_key) {
                match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&pqs_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&pqs_key)?)),
                }
            } else {
                None
            };

            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };

            let svd = read_optional_svd_residual(st, prefix, out_features, in_features, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::NvFp4 {
                    w_fp4_off,
                    sfb_ue4m3_off,
                    w_scale2_f32_off,
                    pre_quant_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm,
                    svd,
                },
            })
        }
        QuantSpec::AsymW4A8Int8 {
            group_size,
            convrot_groupsize,
            bits,
        } => {
            if bits != 4 {
                bail!("AsymW4A8Int8 currently supports 4-bit weights, got {bits}-bit at {prefix}");
            }
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let w_q4_off = builder.push_aligned(raw_q);
            let raw_s_rel = st.bytes(&format!("{prefix}.weight_s_rel"))?;
            let s_rel_e4m3_off = builder.push_aligned(raw_s_rel);
            let s_chan = st.read_f32_vec(&format!("{prefix}.weight_s_channel"))?;
            let s_channel_f32_off = builder.push_pod(&s_chan);
            let cb_key = format!("{prefix}.weight_codebook");
            let cb_vec = if st.contains(&cb_key) {
                st.read_f32_vec(&cb_key)?
            } else {
                DEFAULT_W4A8_CODEBOOK16.to_vec()
            };
            let codebook16_f32_off = builder.push_pod(&cb_vec);

            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&bias_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?)),
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };

            let svd = read_optional_svd_residual(st, prefix, out_features, in_features, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::W4A8ConvRot {
                    group_size,
                    convrot_groupsize,
                    w_q4_off,
                    s_rel_e4m3_off,
                    s_channel_f32_off,
                    codebook16_f32_off,
                    bias_f32_off,
                    bias_out_off,
                    svd,
                },
            })
        }
    }
}

fn pack_combined_svd_residuals(
    st: &SafetensorsFile,
    prefixes: &[&str],
    in_features: usize,
    total_out: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<Option<SvdResidualSpec>> {
    let any_svd = prefixes.iter().any(|p| {
        st.contains(&format!("{p}.svd_down"))
            || st.contains(&format!("{p}.proj_down"))
            || st.contains(&format!("{p}.lora_down"))
    });
    if !any_svd {
        return Ok(None);
    }

    let mut downs: Vec<(usize, Vec<bf16>)> = Vec::with_capacity(prefixes.len());
    let mut ups: Vec<(usize, usize, Vec<bf16>)> = Vec::with_capacity(prefixes.len());
    let mut total_rank = 0usize;
    let mut first_smooth_key: Option<String> = None;

    for &p in prefixes {
        let (out_n, _) = st.linear_logical_shape(p)?;
        let dk_opt = if st.contains(&format!("{p}.svd_down")) {
            Some((format!("{p}.svd_down"), format!("{p}.svd_up")))
        } else if st.contains(&format!("{p}.proj_down")) {
            Some((format!("{p}.proj_down"), format!("{p}.proj_up")))
        } else if st.contains(&format!("{p}.lora_down")) {
            Some((format!("{p}.lora_down"), format!("{p}.lora_up")))
        } else {
            None
        };
        if first_smooth_key.is_none() {
            if st.contains(&format!("{p}.svd_smooth")) {
                first_smooth_key = Some(format!("{p}.svd_smooth"));
            } else if st.contains(&format!("{p}.smooth_factor")) {
                first_smooth_key = Some(format!("{p}.smooth_factor"));
            }
        }
        if let Some((dk, uk)) = dk_opt {
            let dm = st.meta(&dk)?;
            let (r, d_vec) = if dm.shape[1] == in_features {
                let r = dm.shape[0];
                let raw = st.read_bf16_bytes(&dk)?;
                (r, bf16_vec_from_le_bytes(&raw))
            } else {
                let r = dm.shape[1];
                let fv = st.read_f32_vec(&dk)?;
                let mut tr = vec![bf16::ZERO; r * in_features];
                for ki in 0..in_features {
                    for ri in 0..r {
                        tr[ri * in_features + ki] = bf16::from_f32(fv[ki * r + ri]);
                    }
                }
                (r, tr)
            };
            let um = st.meta(&uk)?;
            let u_vec = if um.shape[0] == out_n && um.shape[1] == r {
                let raw = st.read_bf16_bytes(&uk)?;
                bf16_vec_from_le_bytes(&raw)
            } else {
                let fv = st.read_f32_vec(&uk)?;
                let mut tr = vec![bf16::ZERO; out_n * r];
                for ri in 0..r {
                    for ni in 0..out_n {
                        tr[ni * r + ri] = bf16::from_f32(fv[ri * out_n + ni]);
                    }
                }
                tr
            };
            total_rank += r;
            downs.push((r, d_vec));
            ups.push((out_n, r, u_vec));
        } else {
            downs.push((0, Vec::new()));
            ups.push((out_n, 0, Vec::new()));
        }
    }

    if total_rank == 0 {
        return Ok(None);
    }

    let mut down_cat = Vec::with_capacity(total_rank * in_features);
    for (_, dv) in &downs {
        down_cat.extend_from_slice(dv);
    }
    let mut up_blk = vec![bf16::ZERO; total_out * total_rank];
    let mut row_cursor = 0usize;
    let mut col_cursor = 0usize;
    for (out_n, r, uv) in &ups {
        for ni in 0..*out_n {
            for ri in 0..*r {
                up_blk[(row_cursor + ni) * total_rank + (col_cursor + ri)] = uv[ni * *r + ri];
            }
        }
        row_cursor += *out_n;
        col_cursor += *r;
    }

    let down_bf16_off = builder.push_pod(&down_cat);
    let up_bf16_off = builder.push_pod(&up_blk);
    let smooth_off = if let Some(sk) = first_smooth_key {
        match compute_dtype {
            DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&sk)?)),
            _ => Some(builder.push_aligned(&st.read_bf16_bytes(&sk)?)),
        }
    } else {
        None
    };

    Ok(Some(SvdResidualSpec {
        rank: total_rank,
        down_bf16_off,
        up_bf16_off,
        smooth_off,
    }))
}

/// Automatically concatenates sibling Linears (e.g. `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`)
/// into a single fused `LinearSpec` across `NvFp4`, `MxFp8`, `Gguf`, `AsymW4A8Int8`, `Float8E4M3`, `Int8ConvRot`,
/// `Dense`, OR heterogeneous `MixedSiblings` when siblings use mixed precision or distinct input scales!
pub fn pack_combined_linears<S: BlobSink>(
    st: &SafetensorsFile,
    prefixes: &[&str],
    compute_dtype: DType,
    builder: &mut S,
) -> Result<LinearSpec> {
    assert!(!prefixes.is_empty());
    if prefixes.len() == 1 {
        return pack_linear(st, prefixes[0], compute_dtype, None, builder);
    }
    let first_spec = st.module_quant_spec(prefixes[0])?;
    let (_, in_features) = st.linear_logical_shape(prefixes[0])?;
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));

    let pack_opt_biases = |total_out: usize, builder: &mut S| -> Result<(Option<usize>, Option<usize>)> {
        if !any_bias {
            return Ok((None, None));
        }
        let mut all_bias = Vec::with_capacity(total_out);
        for &p in prefixes {
            let (out_n, _) = st.linear_logical_shape(p)?;
            let bk = format!("{p}.bias");
            if st.contains(&bk) {
                all_bias.extend_from_slice(&st.read_f32_vec(&bk)?);
            } else {
                all_bias.extend(std::iter::repeat(0.0f32).take(out_n));
            }
        }
        let bf32 = builder.push_pod(&all_bias);
        let bout = match compute_dtype {
            DType::F16 => {
                let bb: Vec<half::f16> = all_bias.iter().map(|&x| half::f16::from_f32(x)).collect();
                Some(builder.push_pod(&bb))
            }
            _ => {
                let bb: Vec<bf16> = all_bias.iter().map(|&x| bf16::from_f32(x)).collect();
                Some(builder.push_pod(&bb))
            }
        };
        Ok((Some(bf32), bout))
    };

    let same_pqs = {
        let p0_key = format!("{}.pre_quant_scale", prefixes[0]);
        let p0_has = st.contains(&p0_key);
        prefixes[1..].iter().all(|p| {
            let pk = format!("{p}.pre_quant_scale");
            if st.contains(&pk) != p0_has {
                false
            } else if !p0_has {
                true
            } else {
                st.bytes(&pk).ok() == st.bytes(&p0_key).ok()
            }
        })
    };
    let same_fp8_in_scale = {
        let s0 = read_fp8_input_scale_scalar(st, prefixes[0])?;
        let mut ok = true;
        for &p in &prefixes[1..] {
            let sp = read_fp8_input_scale_scalar(st, p)?;
            let eq = match (s0, sp) {
                (None, None) => true,
                (Some(a), Some(b)) => (a - b).abs() <= 1e-12,
                _ => false,
            };
            if !eq {
                ok = false;
                break;
            }
        }
        ok
    };

    match first_spec {
        QuantSpec::NvFp4 { full_precision_mm }
            if same_pqs
                && prefixes
                    .iter()
                    .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::NvFp4 { .. }))) =>
        {
            let mut total_out = 0usize;
            let mut full_prec = full_precision_mm;
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                total_out += out_n;
                if let QuantSpec::NvFp4 { full_precision_mm: fp } = st.module_quant_spec(p)? {
                    full_prec |= fp;
                }
            }
            let k_half = in_features / 2;
            let k_blks = in_features / 16;
            let w_fp4_off = {
                let (off, dst_w) = builder.alloc_aligned_slice(total_out * k_half);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let raw_q = st.bytes(&format!("{p}.weight"))?;
                    swap_nibbles_into(raw_q, &mut dst_w[cur_row * k_half..(cur_row + out_n) * k_half]);
                    cur_row += out_n;
                }
                off
            };
            let mut all_s2 = Vec::with_capacity(total_out);
            let sfb_ue4m3_off = {
                let (off, dst_sf) = builder.alloc_aligned_slice(total_out * k_blks);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let raw_bs = st.bytes(&format!("{p}.weight_scale"))?;
                    let unsw = unswizzle_nvfp4_block_scales(raw_bs, out_n, k_blks);
                    par_copy_bytes(&mut dst_sf[cur_row * k_blks..(cur_row + out_n) * k_blks], &unsw);
                    let ts2 = st.read_f32_vec(&format!("{p}.weight_scale_2"))?[0];
                    all_s2.extend(std::iter::repeat(ts2).take(out_n));
                    cur_row += out_n;
                }
                off
            };
            let w_scale2_f32_off = builder.push_pod(&all_s2);
            let pqs_key = format!("{}.pre_quant_scale", prefixes[0]);
            let pre_quant_scale_off = if st.contains(&pqs_key) {
                match compute_dtype {
                    DType::F16 => Some(builder.push_aligned(&st.read_f16_bytes(&pqs_key)?)),
                    _ => Some(builder.push_aligned(&st.read_bf16_bytes(&pqs_key)?)),
                }
            } else {
                None
            };
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            let svd = pack_combined_svd_residuals(st, prefixes, in_features, total_out, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::NvFp4 {
                    w_fp4_off,
                    sfb_ue4m3_off,
                    w_scale2_f32_off,
                    pre_quant_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm: full_prec,
                    svd,
                },
            })
        }
        QuantSpec::AsymW4A8Int8 {
            group_size,
            convrot_groupsize,
            bits: 4,
        } if prefixes.iter().all(|p| {
            matches!(
                st.module_quant_spec(p),
                Ok(QuantSpec::AsymW4A8Int8 {
                    group_size: gs,
                    convrot_groupsize: cg,
                    bits: 4
                }) if gs == group_size && cg == convrot_groupsize
            )
        }) =>
        {
            let mut total_out = 0usize;
            for &p in prefixes {
                total_out += st.linear_logical_shape(p)?.0;
            }
            let k_half = in_features / 2;
            let n_groups = in_features / group_size;
            let w_q4_off = {
                let (off, dst_w) = builder.alloc_aligned_slice(total_out * k_half);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    par_copy_bytes(
                        &mut dst_w[cur_row * k_half..(cur_row + out_n) * k_half],
                        st.bytes(&format!("{p}.weight"))?,
                    );
                    cur_row += out_n;
                }
                off
            };
            let mut all_s_chan = Vec::with_capacity(total_out);
            let s_rel_e4m3_off = {
                let (off, dst_sr) = builder.alloc_aligned_slice(total_out * n_groups);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    par_copy_bytes(
                        &mut dst_sr[cur_row * n_groups..(cur_row + out_n) * n_groups],
                        st.bytes(&format!("{p}.weight_s_rel"))?,
                    );
                    all_s_chan.extend_from_slice(&st.read_f32_vec(&format!("{p}.weight_s_channel"))?);
                    cur_row += out_n;
                }
                off
            };
            let s_channel_f32_off = builder.push_pod(&all_s_chan);
            let cb_key = format!("{}.weight_codebook", prefixes[0]);
            let cb_vec = if st.contains(&cb_key) {
                st.read_f32_vec(&cb_key)?
            } else {
                DEFAULT_W4A8_CODEBOOK16.to_vec()
            };
            let codebook16_f32_off = builder.push_pod(&cb_vec);
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            let svd = pack_combined_svd_residuals(st, prefixes, in_features, total_out, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::W4A8ConvRot {
                    group_size,
                    convrot_groupsize,
                    w_q4_off,
                    s_rel_e4m3_off,
                    s_channel_f32_off,
                    codebook16_f32_off,
                    bias_f32_off,
                    bias_out_off,
                    svd,
                },
            })
        }
        QuantSpec::Float8E4M3 { full_precision_mm }
            if same_fp8_in_scale
                && prefixes
                    .iter()
                    .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::Float8E4M3 { .. }))) =>
        {
            let mut total_out = 0usize;
            let mut full_prec = full_precision_mm;
            for &p in prefixes {
                total_out += st.linear_logical_shape(p)?.0;
                if let QuantSpec::Float8E4M3 { full_precision_mm: fp } = st.module_quant_spec(p)? {
                    full_prec |= fp;
                }
            }
            let (w_off, dst_w) = builder.alloc_aligned_slice(total_out * in_features);
            let mut all_sc = Vec::with_capacity(total_out);
            let mut cur_row = 0usize;
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                par_copy_bytes(
                    &mut dst_w[cur_row * in_features..(cur_row + out_n) * in_features],
                    st.bytes(&format!("{p}.weight"))?,
                );
                let sc = read_fp8_weight_scale_vec(st, p)?;
                if sc.len() == 1 {
                    all_sc.extend(std::iter::repeat(sc[0]).take(out_n));
                } else {
                    all_sc.extend_from_slice(&sc);
                }
                cur_row += out_n;
            }
            let first_val = all_sc[0];
            let all_equal = all_sc.iter().all(|&v| (v - first_val).abs() <= 1e-12);
            let (w_scale_f32_off, w_scale_is_scalar) = if all_equal {
                (builder.push_pod(&[first_val]), true)
            } else {
                (builder.push_pod(&all_sc), false)
            };
            let input_scale_f32_off = read_fp8_input_scale_scalar(st, prefixes[0])?
                .map(|isc| builder.push_pod(&[isc]));
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            let svd = pack_combined_svd_residuals(st, prefixes, in_features, total_out, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::Fp8E4M3 {
                    w_off,
                    w_scale_f32_off,
                    w_scale_is_scalar,
                    input_scale_f32_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm: full_prec,
                    svd,
                },
            })
        }
        QuantSpec::MxFp8 {
            block_size: 32,
            orig_shape: None,
            ..
        } if (in_features % 32 == 0)
            && prefixes.iter().all(|p| {
                matches!(
                    st.module_quant_spec(p),
                    Ok(QuantSpec::MxFp8 {
                        block_size: 32,
                        orig_shape: None,
                        ..
                    })
                )
            }) =>
        {
            let mut total_out = 0usize;
            for &p in prefixes {
                total_out += st.linear_logical_shape(p)?.0;
            }
            let k_blks = in_features / 32;
            let w_e4m3_off = {
                let (off, dst_w) = builder.alloc_aligned_slice(total_out * in_features);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    par_copy_bytes(
                        &mut dst_w[cur_row * in_features..(cur_row + out_n) * in_features],
                        st.bytes(&format!("{p}.weight"))?,
                    );
                    cur_row += out_n;
                }
                off
            };
            let mut all_unsw = vec![0u8; total_out * k_blks];
            let mut cur_row = 0usize;
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                let unsw =
                    unswizzle_nvfp4_block_scales(st.bytes(&format!("{p}.weight_scale"))?, out_n, k_blks);
                par_copy_bytes(
                    &mut all_unsw[cur_row * k_blks..(cur_row + out_n) * k_blks],
                    &unsw,
                );
                cur_row += out_n;
            }
            let all_swiz = swizzle_nvfp4_block_scales(&all_unsw, total_out, k_blks);
            let scale_e8m0_off = builder.push_aligned(&all_unsw);
            let swizzled_scale_off = builder.push_aligned(&all_swiz);
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            let svd = pack_combined_svd_residuals(st, prefixes, in_features, total_out, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::MxFp8 {
                    w_e4m3_off,
                    scale_e8m0_off,
                    swizzled_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    svd,
                },
            })
        }
        QuantSpec::Gguf { ggml_type }
            if matches!(ggml_type, 2 | 3 | 6 | 7 | 8 | 10 | 11 | 12 | 13 | 14 | 20 | 23)
                && prefixes.iter().all(|p| {
                    matches!(st.module_quant_spec(p), Ok(QuantSpec::Gguf { ggml_type: gt }) if gt == ggml_type)
                }) =>
        {
            let (blk_elems, blk_bytes) = ggml_type_block_info(ggml_type)?;
            if in_features % blk_elems != 0 {
                bail!("GGUF combined linear in_features={in_features} not divisible by {blk_elems}");
            }
            let row_bytes = (in_features / blk_elems) * blk_bytes;
            let mut total_out = 0usize;
            for &p in prefixes {
                total_out += st.linear_logical_shape(p)?.0;
            }
            let w_blocks_off = {
                let (off, dst_b) = builder.alloc_aligned_slice(total_out * row_bytes);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    par_copy_bytes(
                        &mut dst_b[cur_row * row_bytes..(cur_row + out_n) * row_bytes],
                        st.bytes(&format!("{p}.weight"))?,
                    );
                    cur_row += out_n;
                }
                off
            };
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::Gguf {
                    ggml_type,
                    w_blocks_off,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize }
            if prefixes.iter().all(|p| {
                matches!(
                    st.module_quant_spec(p),
                    Ok(QuantSpec::Int8Tensorwise { convrot_groupsize: cg }) if cg == convrot_groupsize
                )
            }) =>
        {
            let mut total_out = 0usize;
            let mut total_w_bytes = 0usize;
            for &p in prefixes {
                let m = st.meta(&format!("{p}.weight"))?;
                total_out += m.shape[0];
                total_w_bytes += m.shape[0] * in_features;
            }
            let (w_off, dst_w) = builder.alloc_aligned_slice(total_w_bytes);
            let mut all_sc = Vec::with_capacity(total_out);
            let mut all_bias = Vec::new();
            let mut cur_w = 0usize;
            for &p in prefixes {
                let m = st.meta(&format!("{p}.weight"))?;
                let out_n = m.shape[0];
                let w_slice = st.bytes(&format!("{p}.weight"))?;
                par_copy_bytes(&mut dst_w[cur_w..cur_w + w_slice.len()], w_slice);
                cur_w += w_slice.len();
                let w_sc_key = format!("{p}.weight_scale");
                let sc = if st.contains(&w_sc_key) {
                    st.read_f32_vec(&w_sc_key)?
                } else {
                    vec![1.0f32]
                };
                if sc.len() == 1 {
                    all_sc.extend(std::iter::repeat(sc[0]).take(out_n));
                } else {
                    all_sc.extend_from_slice(&sc);
                }
                if any_bias {
                    let bk = format!("{p}.bias");
                    if st.contains(&bk) {
                        all_bias.extend_from_slice(&st.read_f32_vec(&bk)?);
                    } else {
                        all_bias.extend(std::iter::repeat(0.0f32).take(out_n));
                    }
                }
            }
            let scale_off = builder.push_pod(&all_sc);
            let (bias_f32_off, bias_out_off) = if any_bias {
                let bf32 = builder.push_pod(&all_bias);
                let bout = match compute_dtype {
                    DType::BF16 => {
                        let bb: Vec<bf16> = all_bias.iter().map(|&x| bf16::from_f32(x)).collect();
                        Some(builder.push_pod(&bb))
                    }
                    DType::F16 => {
                        let bb: Vec<half::f16> = all_bias.iter().map(|&x| half::f16::from_f32(x)).collect();
                        Some(builder.push_pod(&bb))
                    }
                    _ => None,
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar: false,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        QuantSpec::Unquantized(first_src_dt)
            if prefixes.iter().all(|p| {
                matches!(
                    st.module_quant_spec(p),
                    Ok(QuantSpec::Unquantized(dt))
                        if effective_unquantized_dtype(st, dt, compute_dtype)
                            == effective_unquantized_dtype(st, first_src_dt, compute_dtype)
                )
            }) =>
        {
            let target_dt = effective_unquantized_dtype(st, first_src_dt, compute_dtype);
            let elem_sz = target_dt.byte_size();
            let mut total_out = 0usize;
            for &p in prefixes {
                total_out += st.meta(&format!("{p}.weight"))?.shape[0];
            }
            let (w_off, dst_w) = builder.alloc_aligned_slice(total_out * in_features * elem_sz);
            let mut cur_w = 0usize;
            let mut all_b = Vec::new();
            for &p in prefixes {
                let m = st.meta(&format!("{p}.weight"))?;
                let out_n = m.shape[0];
                match target_dt {
                    DType::BF16 => {
                        let w_key = format!("{p}.weight");
                        let len = st.bf16_byte_len(&w_key)?;
                        st.write_bf16_into(&w_key, &mut dst_w[cur_w..cur_w + len])?;
                        cur_w += len;
                    }
                    DType::F16 => {
                        let wb = st.read_f16_bytes(&format!("{p}.weight"))?;
                        par_copy_bytes(&mut dst_w[cur_w..cur_w + wb.len()], &wb);
                        cur_w += wb.len();
                    }
                    DType::F32 => {
                        let fv = st.read_f32_vec(&format!("{p}.weight"))?;
                        let wb: &[u8] = bytemuck::cast_slice(&fv);
                        par_copy_bytes(&mut dst_w[cur_w..cur_w + wb.len()], wb);
                        cur_w += wb.len();
                    }
                    _ => unreachable!(),
                }
                if any_bias {
                    let bk = format!("{p}.bias");
                    if st.contains(&bk) {
                        match target_dt {
                            DType::BF16 => all_b.extend_from_slice(&st.read_bf16_bytes(&bk)?),
                            DType::F16 => all_b.extend_from_slice(&st.read_f16_bytes(&bk)?),
                            DType::F32 => all_b.extend_from_slice(bytemuck::cast_slice(&st.read_f32_vec(&bk)?)),
                            _ => unreachable!(),
                        }
                    } else {
                        all_b.resize(all_b.len() + out_n * elem_sz, 0);
                    }
                }
            }
            let bias_off = if any_bias {
                Some(builder.push_aligned(&all_b))
            } else {
                None
            };
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::Dense {
                    dtype: target_dt,
                    w_off,
                    bias_off,
                },
            })
        }
        _ => {
            // Heterogeneous siblings (e.g. `fp8mixed`, `nvfp4-mixed`, `Q4_K` + `Q6_K` GGUF, or distinct `input_scale`s):
            // keep each sibling in its native compact encoding and scatter columns on execution!
            let mut parts = Vec::with_capacity(prefixes.len());
            let mut col_offset = 0usize;
            for &p in prefixes {
                let spec = pack_linear(st, p, compute_dtype, None, builder)?;
                if spec.in_features != in_features {
                    bail!(
                        "pack_combined_linears `{p}`: in_features={} != expected {in_features}",
                        spec.in_features
                    );
                }
                let out_n = spec.out_features;
                parts.push(MixedSiblingPart { col_offset, spec });
                col_offset += out_n;
            }
            Ok(LinearSpec {
                out_features: col_offset,
                in_features,
                encoding: LinearEncoding::MixedSiblings { parts },
            })
        }
    }
}

/// Column-sharded (`out_features / world_size` per sibling) variant of `pack_combined_linears`
/// for Multi-GPU Tensor Parallelism (`TP=2/4`), slicing each sibling (`q_proj`, `k_proj`, `v_proj`
/// or `gate_proj`, `up_proj`) into rank `rank`'s contiguous head/channel slice before fusing!
pub fn pack_combined_linears_col_sharded(
    st: &SafetensorsFile,
    prefixes: &[&str],
    rank: usize,
    world_size: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    if world_size <= 1 {
        return pack_combined_linears(st, prefixes, compute_dtype, builder);
    }
    assert!(!prefixes.is_empty() && rank < world_size);
    let first_spec = st.module_quant_spec(prefixes[0])?;
    let (_, in_features) = st.linear_logical_shape(prefixes[0])?;
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));

    let same_pqs = {
        let p0_key = format!("{}.pre_quant_scale", prefixes[0]);
        let p0_has = st.contains(&p0_key);
        prefixes[1..].iter().all(|p| {
            let pk = format!("{p}.pre_quant_scale");
            if st.contains(&pk) != p0_has {
                false
            } else if !p0_has {
                true
            } else {
                st.bytes(&pk).ok() == st.bytes(&p0_key).ok()
            }
        })
    };

    match first_spec {
        QuantSpec::NvFp4 { full_precision_mm }
            if same_pqs
                && prefixes
                    .iter()
                    .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::NvFp4 { .. }))) =>
        {
            let mut total_local_out = 0usize;
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                if out_n % world_size != 0 {
                    bail!("TP column shard: `{p}` out_features={out_n} not divisible by world_size={world_size}");
                }
                total_local_out += out_n / world_size;
            }
            let k_half = in_features / 2;
            let k_blks = in_features / 16;
            let w_fp4_off = {
                let (off, dst_w) = builder.alloc_aligned_slice(total_local_out * k_half);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let local_n = out_n / world_size;
                    let row_start = rank * local_n;
                    let raw_q = &st.bytes(&format!("{p}.weight"))?[row_start * k_half..(row_start + local_n) * k_half];
                    swap_nibbles_into(raw_q, &mut dst_w[cur_row * k_half..(cur_row + local_n) * k_half]);
                    cur_row += local_n;
                }
                off
            };
            let mut all_s2 = Vec::with_capacity(total_local_out);
            let mut all_bias = Vec::new();
            let sfb_ue4m3_off = {
                let (off, dst_sf) = builder.alloc_aligned_slice(total_local_out * k_blks);
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let local_n = out_n / world_size;
                    let row_start = rank * local_n;
                    let unsw = unswizzle_nvfp4_block_scales(st.bytes(&format!("{p}.weight_scale"))?, out_n, k_blks);
                    par_copy_bytes(
                        &mut dst_sf[cur_row * k_blks..(cur_row + local_n) * k_blks],
                        &unsw[row_start * k_blks..(row_start + local_n) * k_blks],
                    );
                    let ts2 = st.read_f32_vec(&format!("{p}.weight_scale_2"))?[0];
                    all_s2.extend(std::iter::repeat(ts2).take(local_n));
                    if any_bias {
                        let bk = format!("{p}.bias");
                        if st.contains(&bk) {
                            let bv = st.read_f32_vec(&bk)?;
                            all_bias.extend_from_slice(&bv[row_start..row_start + local_n]);
                        } else {
                            all_bias.extend(std::iter::repeat(0.0f32).take(local_n));
                        }
                    }
                    cur_row += local_n;
                }
                off
            };
            let w_scale2_f32_off = builder.push_pod(&all_s2);
            let pqs_key = format!("{}.pre_quant_scale", prefixes[0]);
            let pre_quant_scale_off = if st.contains(&pqs_key) {
                Some(builder.push_aligned(&st.read_bf16_bytes(&pqs_key)?))
            } else {
                None
            };
            let (bias_f32_off, bias_out_off) = if any_bias {
                let bf32 = builder.push_pod(&all_bias);
                let bb: Vec<bf16> = all_bias.iter().map(|&x| bf16::from_f32(x)).collect();
                (Some(bf32), Some(builder.push_pod(&bb)))
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features: total_local_out,
                in_features,
                encoding: LinearEncoding::NvFp4 {
                    w_fp4_off,
                    sfb_ue4m3_off,
                    w_scale2_f32_off,
                    pre_quant_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm,
                    svd: None,
                },
            })
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let mut total_local_out = 0usize;
            for &p in prefixes {
                let out_n = st.meta(&format!("{p}.weight"))?.shape[0];
                if out_n % world_size != 0 {
                    bail!("TP column shard: `{p}` out_features={out_n} not divisible by world_size={world_size}");
                }
                total_local_out += out_n / world_size;
            }
            let (w_off, dst_w) = builder.alloc_aligned_slice(total_local_out * in_features);
            let mut all_sc = Vec::with_capacity(total_local_out);
            let mut all_bias = Vec::new();
            let mut cur_w = 0usize;

            for &p in prefixes {
                let out_n = st.meta(&format!("{p}.weight"))?.shape[0];
                let local_n = out_n / world_size;
                let row_start = rank * local_n;
                let byte_start = row_start * in_features;
                let byte_len = local_n * in_features;
                let w_slice = &st.bytes(&format!("{p}.weight"))?[byte_start..byte_start + byte_len];
                par_copy_bytes(&mut dst_w[cur_w..cur_w + byte_len], w_slice);
                cur_w += byte_len;

                let w_sc_key = format!("{p}.weight_scale");
                let sc = if st.contains(&w_sc_key) {
                    st.read_f32_vec(&w_sc_key)?
                } else {
                    vec![1.0f32]
                };
                if sc.len() == 1 {
                    all_sc.extend(std::iter::repeat(sc[0]).take(local_n));
                } else {
                    all_sc.extend_from_slice(&sc[row_start..row_start + local_n]);
                }
                if any_bias {
                    let bk = format!("{p}.bias");
                    if st.contains(&bk) {
                        let bvec = st.read_f32_vec(&bk)?;
                        all_bias.extend_from_slice(&bvec[row_start..row_start + local_n]);
                    } else {
                        all_bias.extend(std::iter::repeat(0.0f32).take(local_n));
                    }
                }
            }
            let scale_off = builder.push_pod(&all_sc);
            let (bias_f32_off, bias_out_off) = if any_bias {
                let bf32 = builder.push_pod(&all_bias);
                let bout = if compute_dtype == DType::BF16 {
                    let bb: Vec<bf16> = all_bias.iter().map(|&x| bf16::from_f32(x)).collect();
                    Some(builder.push_pod(&bb))
                } else {
                    None
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features: total_local_out,
                in_features,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar: false,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        _ => {
            let mut total_local_out = 0usize;
            for &p in prefixes {
                let out_n = st.meta(&format!("{p}.weight"))?.shape[0];
                if out_n % world_size != 0 {
                    bail!("TP column shard: `{p}` out_features={out_n} not divisible by world_size={world_size}");
                }
                total_local_out += out_n / world_size;
            }
            let (w_off, dst_w) = builder.alloc_aligned_slice(total_local_out * in_features * 2);
            let mut cur_w = 0usize;
            let mut all_b = Vec::new();
            for &p in prefixes {
                let out_n = st.meta(&format!("{p}.weight"))?.shape[0];
                let local_n = out_n / world_size;
                let row_start = rank * local_n;
                let full_bf16 = st.read_bf16_bytes(&format!("{p}.weight"))?;
                let byte_start = row_start * in_features * 2;
                let byte_len = local_n * in_features * 2;
                par_copy_bytes(&mut dst_w[cur_w..cur_w + byte_len], &full_bf16[byte_start..byte_start + byte_len]);
                cur_w += byte_len;
                if any_bias {
                    let bk = format!("{p}.bias");
                    if st.contains(&bk) {
                        let bb = st.read_bf16_bytes(&bk)?;
                        all_b.extend_from_slice(&bb[row_start * 2..(row_start + local_n) * 2]);
                    } else {
                        all_b.resize(all_b.len() + local_n * 2, 0);
                    }
                }
            }
            let bias_off = if any_bias {
                Some(builder.push_aligned(&all_b))
            } else {
                None
            };
            Ok(LinearSpec {
                out_features: total_local_out,
                in_features,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off,
                    bias_off,
                },
            })
        }
    }
}

/// Row-sharded (`in_features / world_size`) linear packer for Multi-GPU Tensor Parallelism (`o_proj`, `down_proj`).
/// Preserves bias ONLY on `rank == 0` so post-GEMM `AllReduce` sum matches the single-GPU result identically!
pub fn pack_linear_row_sharded(
    st: &SafetensorsFile,
    prefix: &str,
    rank: usize,
    world_size: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    if world_size <= 1 {
        return pack_linear(st, prefix, compute_dtype, None, builder);
    }
    assert!(rank < world_size);
    let (out_features, in_features) = st.linear_logical_shape(prefix)?;
    if in_features % world_size != 0 {
        bail!("TP row shard: `{prefix}` in_features={in_features} not divisible by world_size={world_size}");
    }
    let local_k = in_features / world_size;
    let k_start = rank * local_k;
    let bias_key = format!("{prefix}.bias");
    let has_bias = rank == 0 && st.contains(&bias_key);

    match st.module_quant_spec(prefix)? {
        QuantSpec::NvFp4 { full_precision_mm } => {
            if local_k % 64 != 0 {
                bail!("TP row shard: `{prefix}` NVFP4 local_k={local_k} must be divisible by 64");
            }
            let full_k_half = in_features / 2;
            let local_k_half = local_k / 2;
            let k_start_half = k_start / 2;
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let (w_fp4_off, dst_q) = builder.alloc_aligned_slice(out_features * local_k_half);
            dst_q
                .par_chunks_mut(local_k_half)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * full_k_half + k_start_half;
                    for (o, &b) in dst_row.iter_mut().zip(&raw_q[src_off..src_off + local_k_half]) {
                        *o = (b << 4) | (b >> 4);
                    }
                });

            let full_k_blks = in_features / 16;
            let local_k_blks = local_k / 16;
            let k_start_blks = k_start / 16;
            let unsw = unswizzle_nvfp4_block_scales(st.bytes(&format!("{prefix}.weight_scale"))?, out_features, full_k_blks);
            let (sfb_ue4m3_off, dst_sf) = builder.alloc_aligned_slice(out_features * local_k_blks);
            dst_sf
                .par_chunks_mut(local_k_blks)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * full_k_blks + k_start_blks;
                    dst_row.copy_from_slice(&unsw[src_off..src_off + local_k_blks]);
                });

            let ts2 = st.read_f32_vec(&format!("{prefix}.weight_scale_2"))?[0];
            let w_scale2_f32_off = builder.push_pod(&vec![ts2; out_features]);

            let pqs_key = format!("{prefix}.pre_quant_scale");
            let pre_quant_scale_off = if st.contains(&pqs_key) {
                let pqs_bf = st.read_bf16_bytes(&pqs_key)?;
                Some(builder.push_aligned(&pqs_bf[k_start * 2..(k_start + local_k) * 2]))
            } else {
                None
            };

            let (bias_f32_off, bias_out_off) = if has_bias {
                let bf32 = builder.push_pod(&st.read_f32_vec(&bias_key)?);
                let bout = Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?));
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features,
                in_features: local_k,
                encoding: LinearEncoding::NvFp4 {
                    w_fp4_off,
                    sfb_ue4m3_off,
                    w_scale2_f32_off,
                    pre_quant_scale_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm,
                    svd: None,
                },
            })
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            if convrot_groupsize > 0 && local_k % convrot_groupsize != 0 {
                bail!(
                    "TP row shard: `{prefix}` local_k={local_k} not divisible by convrot_groupsize={convrot_groupsize}"
                );
            }
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let (w_off, dst_q) = builder.alloc_aligned_slice(out_features * local_k);
            dst_q
                .par_chunks_mut(local_k)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * in_features + k_start;
                    dst_row.copy_from_slice(&raw_q[src_off..src_off + local_k]);
                });
            let raw_sc = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
            let full_scales: std::borrow::Cow<'_, [f32]> = if raw_sc.len() == 1 {
                std::borrow::Cow::Owned(vec![raw_sc[0]; out_features])
            } else {
                std::borrow::Cow::Borrowed(&raw_sc)
            };
            let scale_off = builder.push_pod(&full_scales);
            let (bias_f32_off, bias_out_off) = if has_bias {
                let b = st.read_f32_vec(&bias_key)?;
                let bf32 = builder.push_pod(&b);
                let bout = if compute_dtype == DType::BF16 {
                    Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?))
                } else {
                    None
                };
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features,
                in_features: local_k,
                encoding: LinearEncoding::Int8ConvRot {
                    group_size: convrot_groupsize,
                    w_off,
                    scale_off,
                    scale_is_scalar: false,
                    bias_f32_off,
                    bias_out_off,
                },
            })
        }
        _ => {
            let full_bf16 = st.read_bf16_bytes(&format!("{prefix}.weight"))?;
            let (w_off, dst_bf16) = builder.alloc_aligned_slice(out_features * local_k * 2);
            let row_b = local_k * 2;
            let full_row_b = in_features * 2;
            let k_start_b = k_start * 2;
            dst_bf16
                .par_chunks_mut(row_b)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * full_row_b + k_start_b;
                    dst_row.copy_from_slice(&full_bf16[src_off..src_off + row_b]);
                });
            let bias_off = if has_bias {
                Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?))
            } else {
                None
            };
            Ok(LinearSpec {
                out_features,
                in_features: local_k,
                encoding: LinearEncoding::Dense {
                    dtype: DType::BF16,
                    w_off,
                    bias_off,
                },
            })
        }
    }
}

/// Shared P2P `AllToAll` context for `CUgraph`-capturable Ulysses Sequence Parallelism (`2..=8` GPUs).
/// Partitioned across `MultiGpuCommClique::large_ptrs_dev()` (`[Q | K | V | Out]`).
pub struct UlyssesAttentionContext {
    pub rank: usize,
    pub world_size: usize,
    pub peer_q_ptrs: Vec<*mut c_void>,
    pub peer_k_ptrs: Vec<*mut c_void>,
    pub peer_v_ptrs: Vec<*mut c_void>,
    pub peer_out_ptrs: Vec<*mut c_void>,
    pub local_attn_scratch: *mut c_void,
    pub bar_seq: *mut u64,
    pub bar_ready: *mut u64,
    pub quarter_cap_bytes: usize,
}

unsafe impl Send for UlyssesAttentionContext {}
unsafe impl Sync for UlyssesAttentionContext {}

impl UlyssesAttentionContext {
    pub fn from_clique(
        clique: &MultiGpuCommClique,
        rank: usize,
        local_attn_scratch: *mut c_void,
    ) -> Self {
        let world_size = clique.world_size();
        let quarter = (clique.large_cap_bytes() / 4) & !255;
        let bases = clique.large_ptrs_dev();
        let mut peer_q_ptrs = Vec::with_capacity(world_size);
        let mut peer_k_ptrs = Vec::with_capacity(world_size);
        let mut peer_v_ptrs = Vec::with_capacity(world_size);
        let mut peer_out_ptrs = Vec::with_capacity(world_size);
        for &p in bases {
            unsafe {
                let u = p as *mut u8;
                peer_q_ptrs.push(u as *mut c_void);
                peer_k_ptrs.push(u.add(quarter) as *mut c_void);
                peer_v_ptrs.push(u.add(2 * quarter) as *mut c_void);
                peer_out_ptrs.push(u.add(3 * quarter) as *mut c_void);
            }
        }
        let (bar_seq, bar_ready) = clique.barrier_ptrs(rank);
        Self {
            rank,
            world_size,
            peer_q_ptrs,
            peer_k_ptrs,
            peer_v_ptrs,
            peer_out_ptrs,
            local_attn_scratch,
            bar_seq,
            bar_ready,
            quarter_cap_bytes: quarter,
        }
    }
}

/// Shared model-agnostic BF16 FlashAttention-2 executor with transparent P2P `Ulysses` `AllToAll`
/// sequence parallelism (`[B, S_local, H, D] -> [B, S_total, H/P, D] -> CuTe FA2 -> [B, S_local, H, D]`).
/// When `ulysses` is `None` (or `world_size <= 1`), dispatches directly to `flash_attn_bf16_strided_out_checked` (`0` overhead).
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_attention_bf16_strided_out(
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
    ulysses: Option<&UlyssesAttentionContext>,
    stream: *mut c_void,
) -> Result<()> {
    let Some(uc) = ulysses.filter(|c| c.world_size > 1) else {
        return flash_attn_bf16_strided_out_checked(
            q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s,
            out, o_stride_b, o_stride_s, b, sq, skv, hq, hkv, head_dim, is_causal, stream,
        );
    };

    let p = uc.world_size;
    if sq != skv || hq % p != 0 || hkv % p != 0 {
        bail!(
            "Ulysses attention requires sq ({sq}) == skv ({skv}) and hq ({hq}), hkv ({hkv}) divisible by world_size ({p})"
        );
    }
    let hq_local = hq / p;
    let hkv_local = hkv / p;
    let s_global = sq * p;
    let dq_local = hq_local * head_dim;
    let dkv_local = hkv_local * head_dim;
    let need_bytes = b * s_global * dq_local.max(dkv_local) * 2;
    if need_bytes > uc.quarter_cap_bytes {
        bail!(
            "Ulysses P2P buffer too small: need {:.2} MiB, quarter_cap={:.2} MiB",
            need_bytes as f64 / 1048576.0,
            uc.quarter_cap_bytes as f64 / 1048576.0
        );
    }

    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        q,
        q_stride_b as i64,
        q_stride_s as i64,
        uc.peer_q_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        sq as i32,
        hq_local as i32,
        head_dim as i32,
        stream,
    );
    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        k,
        k_stride_b as i64,
        k_stride_s as i64,
        uc.peer_k_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        skv as i32,
        hkv_local as i32,
        head_dim as i32,
        stream,
    );
    dk_ulysses_scatter_seq_to_heads_p2p_bf16(
        v,
        v_stride_b as i64,
        v_stride_s as i64,
        uc.peer_v_ptrs.as_ptr(),
        uc.rank as i32,
        p as i32,
        b as i32,
        skv as i32,
        hkv_local as i32,
        head_dim as i32,
        stream,
    );
    dk_mgpu_system_barrier(uc.bar_seq, uc.bar_ready, uc.rank as i32, p as i32, stream);

    flash_attn_bf16_checked(
        uc.peer_q_ptrs[uc.rank] as *const c_void,
        s_global * dq_local,
        dq_local,
        uc.peer_k_ptrs[uc.rank] as *const c_void,
        s_global * dkv_local,
        dkv_local,
        uc.peer_v_ptrs[uc.rank] as *const c_void,
        s_global * dkv_local,
        dkv_local,
        uc.local_attn_scratch,
        b,
        s_global,
        s_global,
        hq_local,
        hkv_local,
        head_dim,
        is_causal,
        stream,
    )?;

    let d_full = hq * head_dim;
    dk_ulysses_scatter_heads_to_seq_p2p_bf16(
        uc.local_attn_scratch as *const c_void,
        uc.peer_out_ptrs.as_ptr(),
        (sq * d_full) as i64,
        d_full as i64,
        uc.rank as i32,
        p as i32,
        b as i32,
        sq as i32,
        hq_local as i32,
        head_dim as i32,
        stream,
    );
    dk_mgpu_system_barrier(uc.bar_seq, uc.bar_ready, uc.rank as i32, p as i32, stream);

    let my_out = uc.peer_out_ptrs[uc.rank];
    if out != my_out {
        dk_copy_2d_strided_bf16(
            my_out as *const c_void,
            (sq * d_full) as i64,
            d_full as i64,
            out,
            o_stride_b as i64,
            o_stride_s as i64,
            b as i32,
            sq as i32,
            d_full as i32,
            stream,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_attention_bf16(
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
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_causal: bool,
    ulysses: Option<&UlyssesAttentionContext>,
    stream: *mut c_void,
) -> Result<()> {
    let o_stride_s = hq * head_dim;
    let o_stride_b = sq * o_stride_s;
    exec_attention_bf16_strided_out(
        q, q_stride_b, q_stride_s, k, k_stride_b, k_stride_s, v, v_stride_b, v_stride_s,
        out, o_stride_b, o_stride_s, b, sq, skv, hq, hkv, head_dim, is_causal, ulysses, stream,
    )
}

/// Scratch workspace required by `exec_linear` when running INT8 or unfused input activations.
pub struct LinearScratch {
    pub q_act_i8: *mut i8,       // [max_M, max_K]
    pub row_scales: *mut f32,    // [max_M]
    pub c_i32: *mut i32,         // [max_M, max_N]
    pub act_buf: *mut c_void,    // [max_M, max_K] for dense fallback input_act
}

/// Pre-warms cached cuBLASLt plans for `spec` at batch/row count `m` outside CUDA Graph capture.
pub fn prewarm_linear(backend: &CudaBackend, spec: &LinearSpec, m: usize) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    match &spec.encoding {
        LinearEncoding::Int8ConvRot { .. } | LinearEncoding::W4A8ConvRot { .. } => {
            backend.prewarm_gemm(m, spec.out_features, spec.in_features, 3, false)
        }
        LinearEncoding::Dense { dtype, bias_off, .. } => {
            backend.prewarm_gemm(m, spec.out_features, spec.in_features, dtype.gemm_code(), bias_off.is_some())
        }
        LinearEncoding::Fp8E4M3 {
            w_scale_is_scalar,
            bias_out_off,
            full_precision_mm,
            svd,
            ..
        } => {
            if *w_scale_is_scalar && !*full_precision_mm {
                let _ = backend.prewarm_gemm(m, spec.out_features, spec.in_features, 4, bias_out_off.is_some());
            } else {
                let _ = backend.prewarm_gemm(m, spec.out_features, spec.in_features, DType::BF16.gemm_code(), bias_out_off.is_some());
            }
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(m, sv.rank, spec.in_features, DType::BF16.gemm_code(), false);
                let _ = backend.prewarm_gemm(m, spec.out_features, sv.rank, DType::BF16.gemm_code(), false);
            }
            Ok(())
        }
        LinearEncoding::MxFp8 { bias_out_off, svd, .. } => {
            if m >= 32 && m % 32 == 0 && spec.in_features % 32 == 0 && spec.out_features % 8 == 0 {
                if backend
                    .prewarm_gemm(m, spec.out_features, spec.in_features, 6, bias_out_off.is_some())
                    .is_ok()
                {
                    if let Some(sv) = svd {
                        let _ = backend.prewarm_gemm(m, sv.rank, spec.in_features, DType::BF16.gemm_code(), false);
                        let _ = backend.prewarm_gemm(m, spec.out_features, sv.rank, DType::BF16.gemm_code(), false);
                    }
                    return Ok(());
                }
            }
            let max_tile_bytes = 24usize << 20;
            let tile_n = ((max_tile_bytes / (spec.in_features * 2).max(1)).max(64)).min(spec.out_features);
            let _ = backend.prewarm_gemm(m, tile_n, spec.in_features, DType::BF16.gemm_code(), bias_out_off.is_some());
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(m, sv.rank, spec.in_features, DType::BF16.gemm_code(), false);
                let _ = backend.prewarm_gemm(m, spec.out_features, sv.rank, DType::BF16.gemm_code(), false);
            }
            Ok(())
        }
        LinearEncoding::Gguf { bias_out_off, .. } => {
            if spec.out_features * spec.in_features * 2 <= (36usize << 20) {
                let _ = backend.prewarm_gemm(m, spec.out_features, spec.in_features, DType::BF16.gemm_code(), bias_out_off.is_some());
            } else {
                let max_tile_bytes = 24usize << 20;
                let tile_n = (((max_tile_bytes / (spec.in_features * 2).max(1)) & !15).max(64)).min(spec.out_features);
                let _ = backend.prewarm_gemm(m, tile_n, spec.in_features, DType::BF16.gemm_code(), bias_out_off.is_some());
            }
            Ok(())
        }
        LinearEncoding::MixedSiblings { parts } => {
            for part in parts {
                prewarm_linear(backend, &part.spec, m)?;
            }
            Ok(())
        }
        LinearEncoding::NvFp4 { svd, .. } => {
            if let Some(sv) = svd {
                let _ = backend.prewarm_gemm(m, sv.rank, spec.in_features, DType::BF16.gemm_code(), false);
                let _ = backend.prewarm_gemm(m, spec.out_features, sv.rank, DType::BF16.gemm_code(), false);
            }
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn eval_dense_input_act_into(
    x: *const c_void,
    m: usize,
    k: usize,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    dst_buf: *mut c_void,
    stream: *mut c_void,
) -> Result<(*const c_void, usize)> {
    let elem_sz = act_dtype.byte_size();
    match input_act {
        InputAct::None => Ok((x, 0)),
        InputAct::SwiGlu => {
            match act_dtype {
                DType::BF16 => dinkster_kernels::dk_swiglu_bf16(x, dst_buf, m as i64, k as i64, stream),
                DType::F16 => dinkster_kernels::dk_swiglu_f16(x, dst_buf, m as i64, k as i64, stream),
                _ => bail!("SwiGLU requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
        InputAct::GeluTanh => {
            match act_dtype {
                DType::BF16 => dinkster_kernels::dk_gelu_tanh_bf16(x, dst_buf, (m * k) as i64, stream),
                DType::F16 => dinkster_kernels::dk_gelu_tanh_f16(x, dst_buf, (m * k) as i64, stream),
                _ => bail!("GeluTanh requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
        InputAct::RmsNorm => {
            match act_dtype {
                DType::BF16 => dinkster_kernels::dk_rms_norm_bf16(x, rms_w_ptr, dst_buf, m as i64, k as i64, rms_eps, 0, stream),
                DType::F16 => dinkster_kernels::dk_rms_norm_f16(x, rms_w_ptr, dst_buf, m as i64, k as i64, rms_eps, 0, stream),
                _ => bail!("RMSNorm requires BF16 or FP16"),
            }
            Ok((dst_buf as *const c_void, (m * k * elem_sz + 255) & !255))
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn apply_post_gemm_epilogue(
    epi_src: *const c_void,
    m: usize,
    n: usize,
    act_dtype: DType,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void,
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    stream: *mut c_void,
) -> Result<()> {
    let elem_sz = act_dtype.byte_size();
    match epilogue {
        EpilogueMode::None => {
            if out as *const c_void != epi_src {
                dinkster_hal::d2d_copy_async(out, epi_src, m * n * elem_sz, stream)?;
            }
            Ok(())
        }
        EpilogueMode::AddResidual => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            match act_dtype {
                DType::BF16 => dinkster_kernels::dk_add_inplace_bf16(out, epi_src, (m * n) as i64, stream),
                DType::F16 => dinkster_kernels::dk_add_inplace_f16(out, epi_src, (m * n) as i64, stream),
                DType::F32 => dinkster_kernels::dk_add_inplace_f32(out as *mut f32, epi_src as *const f32, (m * n) as i64, stream),
                _ => bail!("Unsupported epilogue dtype {act_dtype:?}"),
            }
            Ok(())
        }
        EpilogueMode::SegmentedGate => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_gated_residual_segmented_bf16(out, epi_src, gate_or_scale, seg_ids, m as i64, n as i64, stream);
            Ok(())
        }
        EpilogueMode::UniformGateBf16 => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_uniform_gated_residual_bf16(out, epi_src, gate_or_scale as *const c_void, m as i64, n as i64, stream);
            Ok(())
        }
        EpilogueMode::ChannelScale => {
            if out != residual_in_out {
                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * elem_sz, stream)?;
            }
            dk_scaled_residual_f16(out, epi_src, gate_or_scale, m as i64, n as i64, stream);
            Ok(())
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn accumulate_svd_residual_gemm(
    backend: &CudaBackend,
    svd: &SvdResidualSpec,
    base_u8: *const u8,
    x_act: *const c_void,
    m: usize,
    n: usize,
    k: usize,
    act_dtype: DType,
    mid_scratch: *mut c_void,
    y_inout: *mut c_void,
) -> Result<()> {
    if act_dtype != DType::BF16 {
        bail!("SVDQuant residual GEMM requires BF16 activations, got {act_dtype:?}");
    }
    let down_ptr = base_u8.add(svd.down_bf16_off) as *const c_void;
    let up_ptr = base_u8.add(svd.up_bf16_off) as *const c_void;
    backend.gemm_float_raw(
        x_act,
        down_ptr,
        std::ptr::null(),
        mid_scratch,
        m,
        svd.rank,
        k,
        DType::BF16,
        1.0,
        0.0,
    )?;
    backend.gemm_float_raw(
        mid_scratch as *const c_void,
        up_ptr,
        std::ptr::null(),
        y_inout,
        m,
        n,
        svd.rank,
        DType::BF16,
        1.0,
        1.0,
    )
}

/// Pre-warms both cuBLASLt plans AND dynamic shared-memory kernel attributes (`convrot64`, CUTLASS `int8_dequant`)
/// outside CUDA Graph capture so step 0 captures 100% of blocks without `cudaFuncSetAttribute` mid-capture.
#[allow(clippy::too_many_arguments)]
pub unsafe fn prewarm_linear_exec(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    dummy_x: *const c_void,
    m: usize,
    act_dtype: DType,
    input_act: InputAct,
    dummy_rms_w: *const c_void,
    dummy_out: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    prewarm_linear(backend, spec, m)?;
    exec_linear(
        backend,
        spec,
        blob_gpu_base,
        dummy_x,
        m,
        act_dtype,
        input_act,
        dummy_rms_w,
        1e-6,
        EpilogueMode::None,
        std::ptr::null_mut(),
        std::ptr::null(),
        std::ptr::null(),
        dummy_out,
        scratch,
    )
}

/// Executes any `LinearSpec` (INT8 ConvRot OR Dense BF16/FP16/FP32) with fused input activation
/// (`None`, `SwiGlu`, `RmsNorm`) and fused residual epilogue (`None`, `SegmentedGate`, `ChannelScale`, `AddResidual`).
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x: *const c_void,
    m: usize,
    act_dtype: DType,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    epilogue: EpilogueMode,
    residual_in_out: *mut c_void, // read when epilogue != None, written if out == residual_in_out
    gate_or_scale: *const f32,
    seg_ids: *const i32,
    out: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    let base_u8 = blob_gpu_base as *const u8;

    if m == 1
        && act_dtype == DType::BF16
        && (k & 7) == 0
        && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
        && matches!(
            &spec.encoding,
            LinearEncoding::Dense {
                dtype: DType::BF16,
                ..
            }
        )
    {
        let res_ptr = if epilogue == EpilogueMode::AddResidual {
            residual_in_out
        } else {
            std::ptr::null_mut()
        };
        return exec_linear_gemv_m1(
            backend,
            spec,
            blob_gpu_base,
            x,
            input_act,
            rms_w_ptr,
            rms_eps,
            res_ptr,
            out,
            scratch,
        );
    }

    match &spec.encoding {
        LinearEncoding::Int8ConvRot {
            group_size,
            w_off,
            scale_off,
            scale_is_scalar,
            bias_f32_off,
            bias_out_off,
        } => {
            if *group_size == 256 && k % 256 == 0 && k <= 16384 && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                let ck_act = match input_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                launch_quantize_int8_rowwise_convrot64_kernel(
                    x,
                    scratch.q_act_i8 as *mut c_void,
                    scratch.row_scales as *mut c_void,
                    m as i64,
                    k as i64,
                    256,
                    act_dtype.gemm_code(),
                    false,
                    ck_act,
                    0,
                    rms_w_ptr,
                    rms_eps,
                    stream,
                );
            } else {
                match act_dtype {
                    DType::BF16 => {
                        dk_hadamard_quant_int8_bf16(
                            x,
                            rms_w_ptr,
                            scratch.q_act_i8,
                            scratch.row_scales,
                            m as i64,
                            k as i64,
                            *group_size as i32,
                            input_act as i32,
                            rms_eps,
                            stream,
                        );
                    }
                    DType::F16 => {
                        dk_hadamard_quant_int8_f16(
                            x,
                            rms_w_ptr,
                            scratch.q_act_i8,
                            scratch.row_scales,
                            m as i64,
                            k as i64,
                            *group_size as i32,
                            input_act as i32,
                            rms_eps,
                            stream,
                        );
                    }
                    other => bail!("Int8ConvRot unsupported activation dtype {other:?}"),
                }
            }

            let w_i8_ptr = base_u8.add(*w_off) as *const c_void;
            let w_sc_ptr = base_u8.add(*scale_off) as *const f32;

            // Fast path: CUTLASS Fused INT8 Dequant GEMM (zero 703 MiB int32 DRAM write/read!)
            if !*scale_is_scalar && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                dk_set_cutlass_workspace(scratch.c_i32 as *mut c_void, 32 << 20);
                let out_code = act_dtype.gemm_code();
                let bias_out_ptr = bias_out_off
                    .map(|o| base_u8.add(o) as *const c_void)
                    .unwrap_or(std::ptr::null());

                match epilogue {
                    EpilogueMode::None => {
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            out,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            return Ok(());
                        }
                    }
                    EpilogueMode::SegmentedGate if act_dtype == DType::BF16 => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * 2, stream)?;
                            }
                            dk_gated_residual_segmented_bf16(
                                out,
                                epi_tmp,
                                gate_or_scale,
                                seg_ids,
                                m as i64,
                                n as i64,
                                stream,
                            );
                            return Ok(());
                        }
                    }
                    EpilogueMode::ChannelScale if act_dtype == DType::F16 => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * 2, stream)?;
                            }
                            dk_scaled_residual_f16(out, epi_tmp, gate_or_scale, m as i64, n as i64, stream);
                            return Ok(());
                        }
                    }
                    EpilogueMode::UniformGateBf16 if act_dtype == DType::BF16 => {
                        if launch_cutlass_int8_dequant_residual(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            gate_or_scale as *const c_void,
                            residual_in_out as *const c_void,
                            out,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            return Ok(());
                        }
                    }
                    EpilogueMode::AddResidual => {
                        let epi_tmp = scratch.act_buf;
                        if launch_cutlass_int8_dequant(
                            scratch.q_act_i8 as *const c_void,
                            w_i8_ptr,
                            scratch.row_scales as *const c_void,
                            w_sc_ptr as *const c_void,
                            bias_out_ptr,
                            epi_tmp,
                            m as i64,
                            n as i64,
                            k as i64,
                            out_code,
                            stream,
                        ) {
                            if out != residual_in_out {
                                dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * 2, stream)?;
                            }
                            match act_dtype {
                                DType::BF16 => dinkster_kernels::dk_add_inplace_bf16(out, epi_tmp, (m * n) as i64, stream),
                                DType::F16 => dinkster_kernels::dk_add_inplace_f16(out, epi_tmp, (m * n) as i64, stream),
                                _ => unreachable!(),
                            }
                            return Ok(());
                        }
                    }
                    _ => {}
                }
            }

            backend.gemm_s8_s32_raw(
                scratch.q_act_i8,
                w_i8_ptr as *const i8,
                scratch.c_i32,
                m,
                n,
                k,
            )?;

            let bias_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());

            match act_dtype {
                DType::BF16 => {
                    dk_int8_dequant_epilogue_bf16(
                        scratch.c_i32,
                        scratch.row_scales,
                        w_sc_ptr,
                        i32::from(*scale_is_scalar),
                        bias_ptr,
                        residual_in_out as *const c_void,
                        gate_or_scale,
                        seg_ids,
                        out,
                        m as i64,
                        n as i64,
                        epilogue as i32,
                        stream,
                    );
                }
                DType::F16 => {
                    dk_int8_dequant_epilogue_f16(
                        scratch.c_i32,
                        scratch.row_scales,
                        w_sc_ptr,
                        i32::from(*scale_is_scalar),
                        bias_ptr,
                        residual_in_out as *const c_void,
                        gate_or_scale,
                        seg_ids,
                        out,
                        m as i64,
                        n as i64,
                        epilogue as i32,
                        stream,
                    );
                }
                _ => unreachable!(),
            }
            Ok(())
        }
        LinearEncoding::Dense { dtype, w_off, bias_off } => {
            let w_ptr = base_u8.add(*w_off) as *const c_void;
            let b_ptr = bias_off.map(|o| base_u8.add(o) as *const c_void).unwrap_or(std::ptr::null());

            // Mixed-precision per-layer `FP32` compute inside a 16-bit (`BF16`/`FP16`) activation stream
            // (ComfyUI `manual_cast` mixed-precision semantics: upcast input -> IEEE `FP32` GEMM + `FP32` bias -> downcast output):
            if *dtype == DType::F32 && act_dtype != DType::F32 {
                let (x_act, act_used) = eval_dense_input_act_into(
                    x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
                )?;
                let x_f32_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut f32;
                match act_dtype {
                    DType::BF16 => dinkster_kernels::dk_cast_bf16_to_f32(x_act, x_f32_buf, (m * k) as i64, stream),
                    DType::F16 => dinkster_kernels::dk_cast_f16_to_f32(x_act, x_f32_buf, (m * k) as i64, stream),
                    _ => bail!("Unsupported activation dtype {act_dtype:?} for mixed FP32 linear"),
                }
                let y_f32_buf = scratch.c_i32 as *mut c_void;
                backend.gemm_float_raw(
                    x_f32_buf as *const c_void,
                    w_ptr,
                    b_ptr,
                    y_f32_buf,
                    m,
                    n,
                    k,
                    DType::F32,
                    1.0,
                    0.0,
                )?;
                let epi_dst = if epilogue == EpilogueMode::None {
                    out
                } else {
                    scratch.act_buf
                };
                match act_dtype {
                    DType::BF16 => dinkster_kernels::dk_cast_f32_to_bf16(
                        y_f32_buf as *const f32,
                        epi_dst,
                        (m * n) as i64,
                        stream,
                    ),
                    DType::F16 => dinkster_kernels::dk_cast_f32_to_f16(
                        y_f32_buf as *const f32,
                        epi_dst,
                        (m * n) as i64,
                        stream,
                    ),
                    _ => unreachable!(),
                }
                return apply_post_gemm_epilogue(
                    epi_dst as *const c_void,
                    m,
                    n,
                    act_dtype,
                    epilogue,
                    residual_in_out,
                    gate_or_scale,
                    seg_ids,
                    out,
                    stream,
                );
            }

            let x_eff = match input_act {
                InputAct::None => x,
                InputAct::SwiGlu => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_swiglu_bf16(x, scratch.act_buf, m as i64, k as i64, stream),
                        DType::F16 => dinkster_kernels::dk_swiglu_f16(x, scratch.act_buf, m as i64, k as i64, stream),
                        _ => bail!("SwiGLU dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
                InputAct::GeluTanh => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_gelu_tanh_bf16(x, scratch.act_buf, (m * k) as i64, stream),
                        DType::F16 => dinkster_kernels::dk_gelu_tanh_f16(x, scratch.act_buf, (m * k) as i64, stream),
                        _ => bail!("GeluTanh dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
                InputAct::RmsNorm => {
                    match *dtype {
                        DType::BF16 => dinkster_kernels::dk_rms_norm_bf16(x, rms_w_ptr, scratch.act_buf, m as i64, k as i64, rms_eps, 0, stream),
                        DType::F16 => dinkster_kernels::dk_rms_norm_f16(x, rms_w_ptr, scratch.act_buf, m as i64, k as i64, rms_eps, 0, stream),
                        _ => bail!("RMSNorm dense requires BF16 or FP16"),
                    }
                    scratch.act_buf as *const c_void
                }
            };

            let epi_tmp = if input_act == InputAct::None {
                scratch.act_buf
            } else {
                let off = (m * k * dtype.byte_size() + 255) & !255;
                (scratch.act_buf as *mut u8).add(off) as *mut c_void
            };

            match epilogue {
                EpilogueMode::None => {
                    backend.gemm_float_raw(x_eff, w_ptr, b_ptr, out, m, n, k, *dtype, 1.0, 0.0)
                }
                EpilogueMode::AddResidual => {
                    if out == residual_in_out && b_ptr.is_null() {
                        backend.gemm_float_raw(x_eff, w_ptr, std::ptr::null(), out, m, n, k, *dtype, 1.0, 1.0)
                    } else {
                        backend.gemm_float_raw(x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 1.0, 0.0)?;
                        if out != residual_in_out {
                            dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * dtype.byte_size(), stream)?;
                        }
                        match *dtype {
                            DType::BF16 => dinkster_kernels::dk_add_inplace_bf16(out, epi_tmp, (m * n) as i64, stream),
                            DType::F16 => dinkster_kernels::dk_add_inplace_f16(out, epi_tmp, (m * n) as i64, stream),
                            DType::F32 => dinkster_kernels::dk_add_inplace_f32(out as *mut f32, epi_tmp as *const f32, (m * n) as i64, stream),
                            _ => unreachable!(),
                        }
                        Ok(())
                    }
                }
                EpilogueMode::SegmentedGate => {
                    backend.gemm_float_raw(x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 1.0, 0.0)?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * dtype.byte_size(), stream)?;
                    }
                    dk_gated_residual_segmented_bf16(out, epi_tmp, gate_or_scale, seg_ids, m as i64, n as i64, stream);
                    Ok(())
                }
                EpilogueMode::UniformGateBf16 => {
                    backend.gemm_float_raw(x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 1.0, 0.0)?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * dtype.byte_size(), stream)?;
                    }
                    dk_uniform_gated_residual_bf16(out, epi_tmp, gate_or_scale as *const c_void, m as i64, n as i64, stream);
                    Ok(())
                }
                EpilogueMode::ChannelScale => {
                    backend.gemm_float_raw(x_eff, w_ptr, b_ptr, epi_tmp, m, n, k, *dtype, 1.0, 0.0)?;
                    if out != residual_in_out {
                        dinkster_hal::d2d_copy_async(out, residual_in_out, m * n * dtype.byte_size(), stream)?;
                    }
                    dk_scaled_residual_f16(out, epi_tmp, gate_or_scale, m as i64, n as i64, stream);
                    Ok(())
                }
            }
        }
        LinearEncoding::Fp8E4M3 {
            w_off,
            w_scale_f32_off,
            w_scale_is_scalar,
            input_scale_f32_off,
            bias_out_off,
            full_precision_mm,
            svd,
            ..
        } => {
            let w_ptr = base_u8.add(*w_off);
            let w_sc_ptr = base_u8.add(*w_scale_f32_off) as *const f32;
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            if svd.is_none() && !*full_precision_mm && *w_scale_is_scalar && act_dtype == DType::BF16 {
                let ck_act = match input_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                let d_in_sc = input_scale_f32_off
                    .map(|o| base_u8.add(o) as *const f32)
                    .unwrap_or(std::ptr::null());
                dk_fp8_quant_act(
                    x,
                    act_dtype.gemm_code(),
                    ck_act,
                    rms_w_ptr,
                    rms_eps,
                    d_in_sc,
                    scratch.act_buf,
                    scratch.q_act_i8 as *mut u8,
                    scratch.row_scales,
                    m as i64,
                    k as i64,
                    stream,
                );
                let d_scale_a = if !d_in_sc.is_null() {
                    d_in_sc
                } else {
                    scratch.row_scales as *const f32
                };
                let gemm_dst = if epilogue == EpilogueMode::None { out } else { scratch.act_buf };
                if backend
                    .gemm_fp8_bf16_raw(
                        scratch.q_act_i8 as *const c_void,
                        w_ptr as *const c_void,
                        d_scale_a,
                        w_sc_ptr,
                        b_out_ptr,
                        gemm_dst,
                        m,
                        n,
                        k,
                        1.0,
                        0.0,
                    )
                    .is_ok()
                {
                    return apply_post_gemm_epilogue(
                        gemm_dst as *const c_void,
                        m,
                        n,
                        act_dtype,
                        epilogue,
                        residual_in_out,
                        gate_or_scale,
                        seg_ids,
                        out,
                        stream,
                    );
                }
            }

            // L2-tiled FP8 -> BF16/FP16 dequant + cuBLASLt (+ optional SVD residual)
            let (x_for_svd, mut act_used) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let x_eff = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };
            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
            };
            let max_tile_bytes = 24usize << 20;
            let tile_n = ((max_tile_bytes / (k * elem_sz).max(1)).max(64)).min(n);
            if tile_n == n {
                dk_fp8_dequant_tile(
                    w_ptr,
                    w_sc_ptr,
                    i32::from(*w_scale_is_scalar),
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                );
                backend.gemm_float_raw(
                    x_eff,
                    scratch.c_i32 as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m,
                    n,
                    k,
                    act_dtype,
                    1.0,
                    0.0,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    dk_fp8_dequant_tile(
                        w_ptr,
                        w_sc_ptr,
                        i32::from(*w_scale_is_scalar),
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    );
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    backend.gemm_float_raw(
                        x_eff, tile_w_buf as *const c_void, b_tile, tile_out_buf, m, rn, k, act_dtype, 1.0, 0.0,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }
            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend,
                    sv,
                    base_u8,
                    x_for_svd,
                    m,
                    n,
                    k,
                    act_dtype,
                    scratch.c_i32 as *mut c_void,
                    epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
            )
        }
        LinearEncoding::MxFp8 {
            w_e4m3_off,
            scale_e8m0_off,
            swizzled_scale_off,
            bias_out_off,
            svd,
            ..
        } => {
            if m == 1
                && act_dtype == DType::BF16
                && svd.is_none()
                && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
            {
                let res_ptr = if epilogue == EpilogueMode::AddResidual {
                    residual_in_out
                } else {
                    std::ptr::null_mut()
                };
                return exec_linear_gemv_m1(
                    backend, spec, blob_gpu_base, x, input_act, rms_w_ptr, rms_eps, res_ptr, out, scratch,
                );
            }
            let w_ptr = base_u8.add(*w_e4m3_off);
            let sc_ptr = base_u8.add(*scale_e8m0_off);
            let swiz_sc_ptr = base_u8.add(*swizzled_scale_off);
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let elem_sz = act_dtype.byte_size();
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Ultra-fast path on Blackwell (`sm_120+`) when no SVD residual is attached:
            // fuse `None` / `GeluTanh` directly into vectorized `dk_mxfp8_quantize_act_swizzled`
            // (eliminating the full `[M, K]` BF16 DRAM round-trip on `ffn.2`!) and run hardware `VEC32_UE8M0` GEMM!
            if svd.is_none()
                && smooth_ptr.is_null()
                && act_dtype == DType::BF16
                && matches!(input_act, InputAct::None | InputAct::GeluTanh)
                && m >= 32
                && (m & 31) == 0
                && (k & 31) == 0
                && (n & 7) == 0
            {
                let kb = k >> 5;
                let sc_rows = ((m + 127) >> 7) << 7;
                let sc_cols = ((kb + 3) >> 2) << 2;
                if sc_rows != m {
                    dinkster_hal::memset_async(
                        scratch.c_i32 as *mut c_void,
                        0,
                        sc_rows * sc_cols,
                        stream,
                    )?;
                }
                let fused_act = if input_act == InputAct::GeluTanh { 1 } else { 0 };
                dinkster_kernels::dk_mxfp8_quantize_act_swizzled(
                    x,
                    act_dtype.gemm_code(),
                    fused_act,
                    scratch.q_act_i8 as *mut u8,
                    scratch.c_i32 as *mut u8,
                    m as i64,
                    k as i64,
                    stream,
                );
                let epi_dst = if epilogue == EpilogueMode::None {
                    out
                } else {
                    scratch.act_buf
                };
                if backend
                    .gemm_mxfp8_bf16_raw(
                        scratch.q_act_i8 as *const c_void,
                        w_ptr as *const c_void,
                        scratch.c_i32 as *const c_void,
                        swiz_sc_ptr as *const c_void,
                        b_out_ptr,
                        epi_dst,
                        m,
                        n,
                        k,
                        1.0,
                        0.0,
                    )
                    .is_ok()
                {
                    return apply_post_gemm_epilogue(
                        epi_dst as *const c_void,
                        m,
                        n,
                        act_dtype,
                        epilogue,
                        residual_in_out,
                        gate_or_scale,
                        seg_ids,
                        out,
                        stream,
                    );
                }
            }

            let (x_for_svd, mut act_used) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let x_eff = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };
            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
            };

            // Fast path on Blackwell (`sm_120+`) for pre-evaluated input activations (`SwiGlu` / `RmsNorm` / `SVD`):
            let mut ran_hw_mxfp8 = false;
            if act_dtype == DType::BF16 && m >= 32 && (m & 31) == 0 && (k & 31) == 0 && (n & 7) == 0 {
                let kb = k >> 5;
                let sc_rows = ((m + 127) >> 7) << 7;
                let sc_cols = ((kb + 3) >> 2) << 2;
                if sc_rows != m {
                    dinkster_hal::memset_async(scratch.c_i32 as *mut c_void, 0, sc_rows * sc_cols, stream)?;
                }
                dinkster_kernels::dk_mxfp8_quantize_act_swizzled(
                    x_eff,
                    act_dtype.gemm_code(),
                    0,
                    scratch.q_act_i8 as *mut u8,
                    scratch.c_i32 as *mut u8,
                    m as i64,
                    k as i64,
                    stream,
                );
                if backend
                    .gemm_mxfp8_bf16_raw(
                        scratch.q_act_i8 as *const c_void,
                        w_ptr as *const c_void,
                        scratch.c_i32 as *const c_void,
                        swiz_sc_ptr as *const c_void,
                        b_out_ptr,
                        epi_dst,
                        m,
                        n,
                        k,
                        1.0,
                        0.0,
                    )
                    .is_ok()
                {
                    ran_hw_mxfp8 = true;
                }
            }

            if !ran_hw_mxfp8 {
                let max_tile_bytes = 24usize << 20;
                let tile_n = (((max_tile_bytes / (k * elem_sz).max(1)) & !15).max(64)).min(n);
                if tile_n == n {
                    dk_mxfp8_dequant_tile(
                        w_ptr,
                        sc_ptr,
                        scratch.c_i32 as *mut c_void,
                        act_dtype.gemm_code(),
                        0,
                        n as i64,
                        k as i64,
                        stream,
                    );
                    backend.gemm_float_raw(
                        x_eff, scratch.c_i32 as *const c_void, b_out_ptr, epi_dst, m, n, k, act_dtype, 1.0, 0.0,
                    )?;
                } else {
                    let tile_w_buf = scratch.c_i32 as *mut c_void;
                    let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                    let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                    let mut r0 = 0usize;
                    while r0 < n {
                        let rn = (n - r0).min(tile_n);
                        dk_mxfp8_dequant_tile(
                            w_ptr, sc_ptr, tile_w_buf, act_dtype.gemm_code(), r0 as i64, rn as i64, k as i64, stream,
                        );
                        let b_tile = if b_out_ptr.is_null() {
                            std::ptr::null()
                        } else {
                            (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                        };
                        backend.gemm_float_raw(
                            x_eff, tile_w_buf as *const c_void, b_tile, tile_out_buf, m, rn, k, act_dtype, 1.0, 0.0,
                        )?;
                        dk_copy_2d_strided_bf16(
                            tile_out_buf as *const c_void,
                            (m * rn) as i64,
                            rn as i64,
                            (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                            (m * n) as i64,
                            n as i64,
                            1,
                            m as i32,
                            rn as i32,
                            stream,
                        );
                        r0 += rn;
                    }
                }
            }
            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend, sv, base_u8, x_for_svd, m, n, k, act_dtype, scratch.c_i32 as *mut c_void, epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
            )
        }
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_out_off,
            ..
        } => {
            if m == 1
                && act_dtype == DType::BF16
                && (epilogue == EpilogueMode::None || epilogue == EpilogueMode::AddResidual)
            {
                let res_ptr = if epilogue == EpilogueMode::AddResidual {
                    residual_in_out
                } else {
                    std::ptr::null_mut()
                };
                return exec_linear_gemv_m1(
                    backend, spec, blob_gpu_base, x, input_act, rms_w_ptr, rms_eps, res_ptr, out, scratch,
                );
            }
            let w_ptr = base_u8.add(*w_blocks_off);
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let (x_eff, act_used) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
            };
            let max_tile_bytes = 24usize << 20;
            let single_shot = n * k * elem_sz <= (36usize << 20);
            let tile_n = if single_shot {
                n
            } else {
                (((max_tile_bytes / (k * elem_sz).max(1)) & !15).max(64)).min(n)
            };
            if tile_n == n {
                if !dk_gguf_dequant_tile(
                    w_ptr,
                    *ggml_type,
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                ) {
                    bail!("dk_gguf_dequant_tile failed for ggml_type={ggml_type}, N={n}, K={k}");
                }
                backend.gemm_float_raw(
                    x_eff, scratch.c_i32 as *const c_void, b_out_ptr, epi_dst, m, n, k, act_dtype, 1.0, 0.0,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    if !dk_gguf_dequant_tile(
                        w_ptr,
                        *ggml_type,
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    ) {
                        bail!("dk_gguf_dequant_tile failed for ggml_type={ggml_type}, r0={r0}, rn={rn}, K={k}");
                    }
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    backend.gemm_float_raw(
                        x_eff, tile_w_buf as *const c_void, b_tile, tile_out_buf, m, rn, k, act_dtype, 1.0, 0.0,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
            )
        }
        LinearEncoding::MixedSiblings { parts } => {
            if act_dtype != DType::BF16 && act_dtype != DType::F16 {
                bail!("MixedSiblings requires 16-bit BF16/FP16 activations, got {act_dtype:?}");
            }
            let (x_eff, act_used) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let align = |v: usize| (v + 255) & !255;
            let mut sub_off = act_used;
            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                let ptr = (scratch.act_buf as *mut u8).add(sub_off) as *mut c_void;
                sub_off += align(m * n * elem_sz);
                ptr
            };
            for part in parts {
                let part_n = part.spec.out_features;
                let part_out = (scratch.act_buf as *mut u8).add(sub_off) as *mut c_void;
                let child_act = (scratch.act_buf as *mut u8).add(sub_off + align(m * part_n * elem_sz)) as *mut c_void;
                let child_scratch = LinearScratch {
                    q_act_i8: scratch.q_act_i8,
                    row_scales: scratch.row_scales,
                    c_i32: scratch.c_i32,
                    act_buf: child_act,
                };
                exec_linear(
                    backend,
                    &part.spec,
                    blob_gpu_base,
                    x_eff,
                    m,
                    act_dtype,
                    InputAct::None,
                    std::ptr::null(),
                    rms_eps,
                    EpilogueMode::None,
                    std::ptr::null_mut(),
                    std::ptr::null(),
                    std::ptr::null(),
                    part_out,
                    &child_scratch,
                )?;
                dk_copy_2d_strided_bf16(
                    part_out as *const c_void,
                    (m * part_n) as i64,
                    part_n as i64,
                    (epi_dst as *mut u8).add(part.col_offset * elem_sz) as *mut c_void,
                    (m * n) as i64,
                    n as i64,
                    1,
                    m as i32,
                    part_n as i32,
                    stream,
                );
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
            )
        }
        LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            pre_quant_scale_off,
            bias_f32_off,
            bias_out_off,
            full_precision_mm,
            svd,
        } => {
            let w_fp4_ptr = base_u8.add(*w_fp4_off);
            let sfb_ptr = base_u8.add(*sfb_ue4m3_off);
            let w_s2_ptr = base_u8.add(*w_scale2_f32_off) as *const f32;
            let pqs_ptr = pre_quant_scale_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let b_f32_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Fast path: Native Blackwell sm_120a NVFP4 x NVFP4 Tensor Core GEMM!
            if !*full_precision_mm && (k & 63) == 0 && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                let ck_act = match input_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                let m_pad = (m + 63) & !63;
                let align = |v: usize| (v + 255) & !255;
                let q_bytes = align(m_pad * (k / 2));
                let sfa_bytes = align(m_pad * (k / 16));
                // For m < 256 use c_i32 (>= 32 MiB); for m >= 256 use q_act_i8 (0.57 * m_pad * k < m * k)!
                let pack_base = if m < 256 {
                    scratch.c_i32 as *mut u8
                } else {
                    scratch.q_act_i8 as *mut u8
                };
                let q_fp4_act = pack_base;
                let sfa_act = pack_base.add(q_bytes);
                let act_s2 = pack_base.add(q_bytes + sfa_bytes) as *mut f32;

                let x_act_save = if svd.is_some() {
                    scratch.act_buf
                } else {
                    std::ptr::null_mut()
                };

                dk_nvfp4_quant_act(
                    x,
                    act_dtype.gemm_code(),
                    ck_act,
                    rms_w_ptr,
                    rms_eps,
                    pqs_ptr,
                    smooth_ptr,
                    x_act_save,
                    q_fp4_act,
                    sfa_act,
                    act_s2,
                    m as i64,
                    m_pad as i64,
                    k as i64,
                    stream,
                );

                if let Some(sv) = svd {
                    let elem_sz = act_dtype.byte_size();
                    let epi_dst = if epilogue == EpilogueMode::None {
                        out
                    } else {
                        let off = align(m * k * elem_sz);
                        (scratch.act_buf as *mut u8).add(off) as *mut c_void
                    };
                    if dk_nvfp4_gemm(
                        q_fp4_act,
                        w_fp4_ptr,
                        sfa_act,
                        sfb_ptr,
                        act_s2,
                        w_s2_ptr,
                        b_f32_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        epi_dst,
                        act_dtype.gemm_code(),
                        m as i64,
                        m_pad as i64,
                        n as i64,
                        k as i64,
                        EpilogueMode::None as i32,
                        stream,
                    ) {
                        accumulate_svd_residual_gemm(
                            backend,
                            sv,
                            base_u8,
                            x_act_save as *const c_void,
                            m,
                            n,
                            k,
                            act_dtype,
                            scratch.c_i32 as *mut c_void,
                            epi_dst,
                        )?;
                        return apply_post_gemm_epilogue(
                            epi_dst as *const c_void,
                            m,
                            n,
                            act_dtype,
                            epilogue,
                            residual_in_out,
                            gate_or_scale,
                            seg_ids,
                            out,
                            stream,
                        );
                    }
                } else if dk_nvfp4_gemm(
                    q_fp4_act,
                    w_fp4_ptr,
                    sfa_act,
                    sfb_ptr,
                    act_s2,
                    w_s2_ptr,
                    b_f32_ptr,
                    residual_in_out as *const c_void,
                    gate_or_scale,
                    seg_ids,
                    out,
                    act_dtype.gemm_code(),
                    m as i64,
                    m_pad as i64,
                    n as i64,
                    k as i64,
                    epilogue as i32,
                    stream,
                ) {
                    return Ok(());
                }
            }

            // Weight-only AWQ (`full_precision_mm == true`) or pre-Blackwell L2-tiled dequant + cuBLASLt GEMM!
            let (x_raw_act, mut act_used) = eval_dense_input_act_into(
                x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
            )?;
            let elem_sz = act_dtype.byte_size();
            let x_for_svd = if !pqs_ptr.is_null() {
                let pqs_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_raw_act,
                    pqs_ptr,
                    std::ptr::null(),
                    pqs_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                pqs_buf as *const c_void
            } else {
                x_raw_act
            };
            let x_for_main = if !smooth_ptr.is_null() {
                let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                act_used += (m * k * elem_sz + 255) & !255;
                dk_apply_prequant_or_smooth(
                    x_for_svd,
                    std::ptr::null(),
                    smooth_ptr,
                    sm_buf,
                    act_dtype.gemm_code(),
                    m as i64,
                    k as i64,
                    stream,
                );
                sm_buf as *const c_void
            } else {
                x_for_svd
            };

            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
            };

            // Fast W4A16 Tensor-Core MMA (`M <= 64`): reads 4-bit weights ONCE directly from HBM (`0` global BF16 tile writes)!
            let ran_w4a16 = if m <= 64 && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                dk_nvfp4_w4a16_mma_gemm(
                    x_for_main,
                    w_fp4_ptr,
                    sfb_ptr,
                    w_s2_ptr,
                    b_f32_ptr,
                    epi_dst,
                    act_dtype.gemm_code(),
                    m as i64,
                    n as i64,
                    k as i64,
                    stream,
                )
            } else {
                false
            };

            let max_tile_bytes = 24usize << 20;
            let tile_n = (((max_tile_bytes / (k * elem_sz).max(1)) & !15).max(64)).min(n);
            if ran_w4a16 {
                // Handled directly by fused W4A16 MMA!
            } else if tile_n == n {
                dk_nvfp4_dequant_tile(
                    w_fp4_ptr,
                    sfb_ptr,
                    w_s2_ptr,
                    scratch.c_i32 as *mut c_void,
                    act_dtype.gemm_code(),
                    0,
                    n as i64,
                    k as i64,
                    stream,
                );
                backend.gemm_float_raw(
                    x_for_main,
                    scratch.c_i32 as *const c_void,
                    b_out_ptr,
                    epi_dst,
                    m,
                    n,
                    k,
                    act_dtype,
                    1.0,
                    0.0,
                )?;
            } else {
                let tile_w_buf = scratch.c_i32 as *mut c_void;
                let tile_out_off = (tile_n * k * elem_sz + 255) & !255;
                let tile_out_buf = (scratch.c_i32 as *mut u8).add(tile_out_off) as *mut c_void;
                let mut r0 = 0usize;
                while r0 < n {
                    let rn = (n - r0).min(tile_n);
                    dk_nvfp4_dequant_tile(
                        w_fp4_ptr,
                        sfb_ptr,
                        w_s2_ptr,
                        tile_w_buf,
                        act_dtype.gemm_code(),
                        r0 as i64,
                        rn as i64,
                        k as i64,
                        stream,
                    );
                    let b_tile = if b_out_ptr.is_null() {
                        std::ptr::null()
                    } else {
                        (b_out_ptr as *const u8).add(r0 * elem_sz) as *const c_void
                    };
                    backend.gemm_float_raw(
                        x_for_main, tile_w_buf as *const c_void, b_tile, tile_out_buf, m, rn, k, act_dtype, 1.0, 0.0,
                    )?;
                    dk_copy_2d_strided_bf16(
                        tile_out_buf as *const c_void,
                        (m * rn) as i64,
                        rn as i64,
                        (epi_dst as *mut u8).add(r0 * elem_sz) as *mut c_void,
                        (m * n) as i64,
                        n as i64,
                        1,
                        m as i32,
                        rn as i32,
                        stream,
                    );
                    r0 += rn;
                }
            }

            if let Some(sv) = svd {
                accumulate_svd_residual_gemm(
                    backend,
                    sv,
                    base_u8,
                    x_for_svd,
                    m,
                    n,
                    k,
                    act_dtype,
                    scratch.c_i32 as *mut c_void,
                    epi_dst,
                )?;
            }
            apply_post_gemm_epilogue(
                epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
            )
        }
        LinearEncoding::W4A8ConvRot {
            group_size,
            convrot_groupsize,
            w_q4_off,
            s_rel_e4m3_off,
            s_channel_f32_off,
            codebook16_f32_off,
            bias_f32_off,
            bias_out_off,
            svd,
        } => {
            let mut act_used = 0usize;
            let elem_sz = act_dtype.byte_size();
            let (x_for_convrot, convrot_act, x_for_svd) = if let Some(sv) = svd {
                let (xa, used) = eval_dense_input_act_into(
                    x, m, k, act_dtype, input_act, rms_w_ptr, rms_eps, scratch.act_buf, stream,
                )?;
                act_used = used;
                if let Some(sm_off) = sv.smooth_off {
                    let sm_buf = (scratch.act_buf as *mut u8).add(act_used) as *mut c_void;
                    act_used += (m * k * elem_sz + 255) & !255;
                    dk_apply_prequant_or_smooth(
                        xa,
                        std::ptr::null(),
                        base_u8.add(sm_off) as *const c_void,
                        sm_buf,
                        act_dtype.gemm_code(),
                        m as i64,
                        k as i64,
                        stream,
                    );
                    (sm_buf as *const c_void, InputAct::None, xa)
                } else {
                    (xa, InputAct::None, xa)
                }
            } else {
                (x, input_act, std::ptr::null())
            };

            if *convrot_groupsize == 256 && k % 256 == 0 && k <= 16384 && (act_dtype == DType::BF16 || act_dtype == DType::F16) {
                let ck_act = match convrot_act {
                    InputAct::None => 0,
                    InputAct::GeluTanh => 1,
                    InputAct::SwiGlu => 2,
                    InputAct::RmsNorm => 3,
                };
                launch_quantize_int8_rowwise_convrot64_kernel(
                    x_for_convrot,
                    scratch.q_act_i8 as *mut c_void,
                    scratch.row_scales as *mut c_void,
                    m as i64,
                    k as i64,
                    256,
                    act_dtype.gemm_code(),
                    false,
                    ck_act,
                    0,
                    rms_w_ptr,
                    rms_eps,
                    stream,
                );
            } else {
                match act_dtype {
                    DType::BF16 => dk_hadamard_quant_int8_bf16(
                        x_for_convrot, rms_w_ptr, scratch.q_act_i8, scratch.row_scales,
                        m as i64, k as i64, *convrot_groupsize as i32, convrot_act as i32, rms_eps, stream,
                    ),
                    DType::F16 => dk_hadamard_quant_int8_f16(
                        x_for_convrot, rms_w_ptr, scratch.q_act_i8, scratch.row_scales,
                        m as i64, k as i64, *convrot_groupsize as i32, convrot_act as i32, rms_eps, stream,
                    ),
                    other => bail!("W4A8ConvRot unsupported activation dtype {other:?}"),
                }
            }

            let w_q4_ptr = base_u8.add(*w_q4_off);
            let s_rel_ptr = base_u8.add(*s_rel_e4m3_off);
            let s_chan_ptr = base_u8.add(*s_channel_f32_off) as *const f32;
            let cb_ptr = base_u8.add(*codebook16_f32_off) as *const f32;
            let b_f32_ptr = bias_f32_off
                .map(|o| base_u8.add(o) as *const f32)
                .unwrap_or(std::ptr::null());
            let b_out_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());

            // Fast path 1 (M <= 128 or large N*K): on-the-fly W4 -> smem INT8 + m16n8k32.s32.s8.s8.s32 Tensor Core MMA!
            if (m <= 128 || n * k > (24 << 20)) && *group_size == 16 && (k & 31) == 0 {
                if let Some(sv) = svd {
                    let epi_dst = if epilogue == EpilogueMode::None {
                        out
                    } else {
                        (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
                    };
                    if dk_w4a8_mma_gemm(
                        scratch.q_act_i8,
                        scratch.row_scales,
                        w_q4_ptr,
                        s_rel_ptr,
                        s_chan_ptr,
                        cb_ptr,
                        b_f32_ptr,
                        std::ptr::null(),
                        std::ptr::null(),
                        std::ptr::null(),
                        epi_dst,
                        act_dtype.gemm_code(),
                        m as i64,
                        n as i64,
                        k as i64,
                        *group_size as i32,
                        EpilogueMode::None as i32,
                        stream,
                    ) {
                        accumulate_svd_residual_gemm(
                            backend, sv, base_u8, x_for_svd, m, n, k, act_dtype, scratch.c_i32 as *mut c_void, epi_dst,
                        )?;
                        return apply_post_gemm_epilogue(
                            epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
                        );
                    }
                } else if dk_w4a8_mma_gemm(
                    scratch.q_act_i8,
                    scratch.row_scales,
                    w_q4_ptr,
                    s_rel_ptr,
                    s_chan_ptr,
                    cb_ptr,
                    b_f32_ptr,
                    residual_in_out as *const c_void,
                    gate_or_scale,
                    seg_ids,
                    out,
                    act_dtype.gemm_code(),
                    m as i64,
                    n as i64,
                    k as i64,
                    *group_size as i32,
                    epilogue as i32,
                    stream,
                ) {
                    return Ok(());
                }
            }

            // Fast path 2 (M > 128, N*K <= 24 MiB): unpack W4 -> L2-resident INT8 + CUTLASS INT8 Tensor Core GEMM!
            let unpack_i8_ptr = scratch.c_i32 as *mut i8;
            let cutlass_ws_ptr = (scratch.c_i32 as *mut u8).add((n * k + 255) & !255) as *mut c_void;
            dk_w4a8_unpack_i8_tile(
                w_q4_ptr,
                s_rel_ptr,
                cb_ptr,
                unpack_i8_ptr,
                0,
                n as i64,
                k as i64,
                *group_size as i32,
                stream,
            );
            dk_set_cutlass_workspace(cutlass_ws_ptr, 8 << 20);
            let epi_dst = if epilogue == EpilogueMode::None {
                out
            } else {
                (scratch.act_buf as *mut u8).add(act_used) as *mut c_void
            };
            if launch_cutlass_int8_dequant(
                scratch.q_act_i8 as *const c_void,
                unpack_i8_ptr as *const c_void,
                scratch.row_scales as *const c_void,
                s_chan_ptr as *const c_void,
                b_out_ptr,
                epi_dst,
                m as i64,
                n as i64,
                k as i64,
                act_dtype.gemm_code(),
                stream,
            ) {
                if let Some(sv) = svd {
                    accumulate_svd_residual_gemm(
                        backend, sv, base_u8, x_for_svd, m, n, k, act_dtype, cutlass_ws_ptr, epi_dst,
                    )?;
                }
                return apply_post_gemm_epilogue(
                    epi_dst as *const c_void, m, n, act_dtype, epilogue, residual_in_out, gate_or_scale, seg_ids, out, stream,
                );
            }

            bail!("W4A8ConvRot execution failed for M={m}, N={n}, K={k}, group_size={group_size}")
        }
    }
}

/// Bandwidth-optimal fused `M = 1` GEMV dispatcher for autoregressive LLM token decode (`CUgraph`-capturable!).
/// Fuses `InputAct::{None, SwiGlu, RmsNorm, GeluTanh}` + `BF16` (`dk_bf16_gemv_fused`) or `INT8 ConvRot`
/// (`dk_int8_gemv_convrot_fused`) + optional `AddResidual` into ONE single kernel launch!
#[allow(clippy::too_many_arguments)]
pub unsafe fn exec_linear_gemv_m1(
    backend: &CudaBackend,
    spec: &LinearSpec,
    blob_gpu_base: *const c_void,
    x_bf16: *const c_void,
    input_act: InputAct,
    rms_w_ptr: *const c_void,
    rms_eps: f32,
    residual_bf16: *mut c_void, // pass non-null for `out = residual + linear(x)`
    out_bf16: *mut c_void,
    scratch: &LinearScratch,
) -> Result<()> {
    let stream = backend.compute_stream();
    let n = spec.out_features;
    let k = spec.in_features;
    let base_u8 = blob_gpu_base as *const u8;

    match &spec.encoding {
        LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            bias_off,
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_bf16_gemv_fused(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off) as *const c_void,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::Int8ConvRot {
            group_size,
            w_off,
            scale_off,
            scale_is_scalar,
            bias_out_off,
            ..
        } if *group_size == 256 && k % 256 == 0 => {
            let ck_act = match input_act {
                InputAct::None => 0,
                InputAct::GeluTanh => 1,
                InputAct::SwiGlu => 2,
                InputAct::RmsNorm => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let scale_cnt = if *scale_is_scalar { 1i64 } else { n as i64 };
            if dk_int8_gemv_convrot_fused(
                x_bf16,
                DType::BF16.gemm_code(),
                ck_act,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off) as *const c_void,
                base_u8.add(*scale_off) as *const c_void,
                b_ptr,
                bias_out_off.is_some(),
                out_bf16,
                DType::BF16.gemm_code(),
                n as i64,
                k as i64,
                scale_cnt,
                residual_bf16 as *const c_void,
                stream,
            ) {
                return Ok(());
            }
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend,
                spec,
                blob_gpu_base,
                x_bf16,
                1,
                DType::BF16,
                input_act,
                rms_w_ptr,
                rms_eps,
                epi,
                residual_bf16,
                std::ptr::null(),
                std::ptr::null(),
                out_bf16,
                scratch,
            )
        }
        LinearEncoding::NvFp4 {
            w_fp4_off,
            sfb_ue4m3_off,
            w_scale2_f32_off,
            pre_quant_scale_off,
            bias_out_off,
            svd,
            ..
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let pqs_ptr = pre_quant_scale_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let smooth_ptr = svd
                .as_ref()
                .and_then(|sv| sv.smooth_off)
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            let x_act_save = if svd.is_some() {
                scratch.act_buf
            } else {
                std::ptr::null_mut()
            };
            dk_nvfp4_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                pqs_ptr,
                smooth_ptr,
                x_act_save,
                base_u8.add(*w_fp4_off),
                base_u8.add(*sfb_ue4m3_off),
                base_u8.add(*w_scale2_f32_off) as *const f32,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            if let Some(sv) = svd {
                dk_svd_residual_m1_bf16(
                    x_act_save as *const c_void,
                    base_u8.add(sv.down_bf16_off) as *const c_void,
                    base_u8.add(sv.up_bf16_off) as *const c_void,
                    scratch.row_scales,
                    out_bf16,
                    n as i32,
                    k as i32,
                    sv.rank as i32,
                    stream,
                );
            }
            Ok(())
        }
        LinearEncoding::Fp8E4M3 {
            w_off,
            w_scale_f32_off,
            w_scale_is_scalar,
            bias_out_off,
            svd: None,
            ..
        } => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_fp8_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_off),
                base_u8.add(*w_scale_f32_off) as *const f32,
                i32::from(*w_scale_is_scalar),
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::MxFp8 {
            w_e4m3_off,
            scale_e8m0_off,
            bias_out_off,
            svd: None,
            ..
        } if k * 2 <= 96 * 1024 => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_mxfp8_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_e4m3_off),
                base_u8.add(*scale_e8m0_off),
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            );
            Ok(())
        }
        LinearEncoding::Gguf {
            ggml_type,
            w_blocks_off,
            bias_out_off,
            ..
        } if k * 2 <= 96 * 1024 => {
            let act_mode = match input_act {
                InputAct::None => 0,
                InputAct::SwiGlu => 1,
                InputAct::RmsNorm => 2,
                InputAct::GeluTanh => 3,
            };
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            if dk_gguf_gemv_fused_bf16(
                x_bf16,
                rms_w_ptr,
                rms_eps,
                base_u8.add(*w_blocks_off),
                *ggml_type,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                act_mode,
                stream,
            ) {
                return Ok(());
            }
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend, spec, blob_gpu_base, x_bf16, 1, DType::BF16, input_act, rms_w_ptr, rms_eps,
                epi, residual_bf16, std::ptr::null(), std::ptr::null(), out_bf16, scratch,
            )
        }
        LinearEncoding::W4A8ConvRot {
            group_size,
            convrot_groupsize,
            w_q4_off,
            s_rel_e4m3_off,
            s_channel_f32_off,
            codebook16_f32_off,
            bias_out_off,
            svd,
            ..
        } if *convrot_groupsize == 256 && k % 256 == 0 && svd.is_none() => {
            let ck_act = match input_act {
                InputAct::None => 0,
                InputAct::GeluTanh => 1,
                InputAct::SwiGlu => 2,
                InputAct::RmsNorm => 3,
            };
            launch_quantize_int8_rowwise_convrot64_kernel(
                x_bf16,
                scratch.q_act_i8 as *mut c_void,
                scratch.row_scales as *mut c_void,
                1,
                k as i64,
                256,
                DType::BF16.gemm_code(),
                false,
                ck_act,
                0,
                rms_w_ptr,
                rms_eps,
                stream,
            );
            let b_ptr = bias_out_off
                .map(|o| base_u8.add(o) as *const c_void)
                .unwrap_or(std::ptr::null());
            dk_w4a8_gemv_i8act_bf16(
                scratch.q_act_i8,
                scratch.row_scales,
                base_u8.add(*w_q4_off),
                base_u8.add(*s_rel_e4m3_off),
                base_u8.add(*s_channel_f32_off) as *const f32,
                base_u8.add(*codebook16_f32_off) as *const f32,
                b_ptr,
                residual_bf16 as *const c_void,
                out_bf16,
                n as i32,
                k as i32,
                *group_size as i32,
                stream,
            );
            Ok(())
        }
        _ => {
            let epi = if residual_bf16.is_null() {
                EpilogueMode::None
            } else {
                EpilogueMode::AddResidual
            };
            exec_linear(
                backend,
                spec,
                blob_gpu_base,
                x_bf16,
                1,
                DType::BF16,
                input_act,
                rms_w_ptr,
                rms_eps,
                epi,
                residual_bf16,
                std::ptr::null(),
                std::ptr::null(),
                out_bf16,
                scratch,
            )
        }
    }
}

enum ResidentStorage {
    Arena {
        arena: Option<VmmAllocation>,
        arena_count: usize,
        stride: usize,
        extra: Vec<VmmAllocation>,
    },
    VarArena {
        arena: Option<VmmAllocation>,
        offsets: Vec<usize>,
    },
    Blocks(Vec<VmmAllocation>),
}

impl ResidentStorage {
    #[inline]
    fn block_ptr(&self, i: usize) -> *const c_void {
        match self {
            ResidentStorage::Arena {
                arena,
                arena_count,
                stride,
                extra,
            } => {
                if i < *arena_count {
                    arena.as_ref().unwrap().ptr_offset(i * *stride) as *const c_void
                } else {
                    extra[i - *arena_count].as_ptr()
                }
            }
            ResidentStorage::VarArena { arena, offsets } => {
                arena.as_ref().unwrap().ptr_offset(offsets[i]) as *const c_void
            }
            ResidentStorage::Blocks(v) => v[i].as_ptr(),
        }
    }
}

const MAX_GRAPH_BUCKETS: usize = 8;
const PREFIX_GRAPH_CHUNK_BLOCKS: usize = 8;

struct GraphBucket {
    sig: u64,
    last_used: u64,
    resident_prefix_chunks: Option<(usize, Vec<CudaGraph>)>,
    resident_prefix_failed: bool,
    graphs: Vec<Option<CudaGraph>>,
}

impl GraphBucket {
    fn new(sig: u64, tick: u64, num_blocks: usize) -> Self {
        let mut graphs = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            graphs.push(None);
        }
        Self {
            sig,
            last_used: tick,
            resident_prefix_chunks: None,
            resident_prefix_failed: false,
            graphs,
        }
    }
}

fn available_host_ram_bytes() -> usize {
    if std::env::var("DK_DISABLE_PINNED_OFFLOAD").as_deref() == Ok("1") {
        return 0;
    }
    if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
        for line in txt.lines() {
            if let Some(rest) = line.strip_prefix("MemAvailable:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<usize>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

/// Hybrid VMM-Resident + Multi-Slot Async DMA Block Streamer with Zero-Copy Pinned Offload Arena,
/// Multi-Bucket `CUgraph` Replay, and Window-Fused Multimodal Context Window Streaming (`run_windows`).
pub struct BlockStreamer {
    backend: Arc<CudaBackend>,
    num_blocks: usize,
    num_resident: usize,
    resident_storage: ResidentStorage,
    stream_slots: Vec<VmmAllocation>,
    host_slots: Option<[PinnedHostBuffer; 2]>,
    offloaded_pinned: Option<(PinnedHostBuffer, Vec<(usize, usize)>)>,
    offloaded_blobs: Vec<Vec<u8>>, // fallback when host RAM is too tight for `offloaded_pinned`
    /// Full `0..num_blocks` 2 MiB hugepage pinned host mirror populated on first `park_to_pinned_host()`,
    /// enabling `< 0.2 ms` subsequent `cuMemUnmap` parks and zero-disk PCIe DMA `resume_from_pinned_host()`.
    parked_mirror: Option<(PinnedHostBuffer, Vec<(usize, usize)>, bool)>,
    dma_done: [GpuEvent; 3],
    compute_done: [GpuEvent; 3],
    graph_buckets: Vec<GraphBucket>,
    graph_tick: u64,
}

impl BlockStreamer {
    /// Streams resident blocks `0..num_resident` directly from `.safetensors` mmap into `ping_pong` -> GPU VMM
    /// (0 heap `Vec<u8>` allocations for resident blocks!) and packs offloaded blocks `num_resident..num_blocks`
    /// directly into a contiguous `PinnedHostBuffer` when host RAM permits!
    pub fn build_streaming<Spec, PackPinned, PackVec>(
        backend: &Arc<CudaBackend>,
        num_blocks: usize,
        block_cap_bytes: usize,
        headroom_bytes: usize,
        pack_into_pinned: PackPinned,
        pack_offloaded_vec: PackVec,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
        PackVec: Fn(usize) -> Result<(Spec, Vec<u8>)> + Sync,
    {
        let caps = vec![block_cap_bytes; num_blocks];
        Self::build_streaming_with_caps(
            backend,
            &caps,
            headroom_bytes,
            pack_into_pinned,
            pack_offloaded_vec,
        )
    }

    /// Heterogeneous-block variant of `build_streaming` (e.g. `Flux` MMDiT DoubleStream + SingleStream blocks),
    /// packing resident blocks tightly into one contiguous `VmmAllocation` arena and respecting both
    /// `vram_budget_bytes()` and real-time `free_hardware_vram_bytes()` when co-resident with PyTorch!
    pub fn build_streaming_with_caps<Spec, PackPinned, PackVec>(
        backend: &Arc<CudaBackend>,
        block_caps_bytes: &[usize],
        headroom_bytes: usize,
        pack_into_pinned: PackPinned,
        pack_offloaded_vec: PackVec,
    ) -> Result<(Vec<Spec>, Self)>
    where
        Spec: Send,
        PackPinned: Fn(usize, &mut SliceBlobWriter<'_>) -> Result<Spec> + Sync,
        PackVec: Fn(usize) -> Result<(Spec, Vec<u8>)> + Sync,
    {
        let num_blocks = block_caps_bytes.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = block_caps_bytes.iter().map(|&c| align_vmm(c)).collect();
        let total_all_aligned: usize = aligned_caps.iter().sum();

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let hw_avail = backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
        let avail = budget_avail.min(hw_avail);

        let (num_resident, num_slots, slot_aligned) = if total_all_aligned <= avail {
            (num_blocks, 0usize, 0usize)
        } else {
            let mut suffix_max = vec![gran; num_blocks + 1];
            for i in (0..num_blocks).rev() {
                suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
            }
            if avail < 2 * suffix_max[0] {
                bail!(
                    "VRAM budget too tight even for 2 block staging slots: avail={:.2} MiB, need={:.2} MiB",
                    avail as f64 / 1048576.0,
                    (2 * suffix_max[0]) as f64 / 1048576.0
                );
            }
            let mut prefix_sum = 0usize;
            let mut best_res = 0usize;
            let mut best_res_prefix = 0usize;
            for r in 0..num_blocks {
                prefix_sum += aligned_caps[r];
                let tail_slot = suffix_max[r + 1];
                if r + 1 < num_blocks && prefix_sum + 2 * tail_slot <= avail {
                    best_res = r + 1;
                    best_res_prefix = prefix_sum;
                }
            }
            let s_align = suffix_max[best_res];
            let rem_after_res = avail.saturating_sub(best_res_prefix);
            let k_slots = if num_blocks - best_res >= 3 && rem_after_res >= 3 * s_align {
                3usize
            } else {
                2usize
            };
            (best_res, k_slots, s_align)
        };

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(backend, slot_aligned)?);
        }

        let max_raw_cap = block_caps_bytes.iter().copied().max().unwrap_or(4096).max(4096);
        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_raw_cap)?,
            PinnedHostBuffer::alloc(max_raw_cap)?,
        ];

        let mut offsets = Vec::with_capacity(num_resident);
        let mut arena_bytes = 0usize;
        for &ac in &aligned_caps[..num_resident] {
            offsets.push(arena_bytes);
            arena_bytes += ac;
        }

        let dma_stream = backend.dma_stream();
        let mut specs = Vec::with_capacity(num_blocks);
        // Single contiguous VMM arena for all `num_resident` blocks (1 cuMemCreate/cuMemMap/cuMemUnmap instead of 56!)
        let arena = if num_resident > 0 {
            Some(VmmAllocation::alloc(backend, arena_bytes)?)
        } else {
            None
        };

        for idx in 0..num_resident {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            let cap_i = block_caps_bytes[idx];
            let (sp, written_len) = {
                let mut sw = SliceBlobWriter::new(&mut ping_pong[p].as_mut_slice()[..cap_i]);
                let sp = pack_into_pinned(idx, &mut sw)?;
                (sp, sw.len())
            };
            arena
                .as_ref()
                .unwrap()
                .copy_from_host_async(offsets[idx], &ping_pong[p].as_slice()[..written_len], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            specs.push(sp);
        }

        let mut offloaded_pinned = None;
        let mut offloaded_blobs = Vec::new();
        let mut need_host_slots = false;

        if num_resident < num_blocks {
            // Precompute strictly disjoint 256-byte-aligned `[off_i .. off_i + cap_i]` slices
            // so all Rayon worker threads can fault 2 MiB HugePages and pack weights concurrently
            // while `dma_stream` finishes transferring the tail resident blocks!
            let mut slice_layout = Vec::with_capacity(num_blocks - num_resident);
            let mut total_offload_cap = 0usize;
            for &c in &block_caps_bytes[num_resident..] {
                let cap_i = (c + 255) & !255;
                slice_layout.push((total_offload_cap, cap_i));
                total_offload_cap += cap_i;
            }
            let host_avail = available_host_ram_bytes();
            let huge_opt = if total_offload_cap > 0 && host_avail >= total_offload_cap + (8 << 30) {
                PinnedHostBuffer::alloc_huge_unpinned(total_offload_cap).ok()
            } else {
                None
            };

            if let Some(mut pbuf) = huge_opt {
                let base_addr = pbuf.as_mut_ptr() as usize;
                let packed_tail: Vec<(Spec, usize, usize)> = slice_layout
                    .into_par_iter()
                    .enumerate()
                    .map(|(rel_i, (off_i, cap_i))| {
                        let idx = num_resident + rel_i;
                        let dst = unsafe { std::slice::from_raw_parts_mut((base_addr + off_i) as *mut u8, cap_i) };
                        let mut sw = SliceBlobWriter::new(dst);
                        let sp = pack_into_pinned(idx, &mut sw)?;
                        Ok((sp, off_i, sw.len()))
                    })
                    .collect::<Result<Vec<_>>>()?;

                if pbuf.register_cuda().is_ok() {
                    backend.sync_dma()?;
                    drop(ping_pong);
                    let mut spans = Vec::with_capacity(packed_tail.len());
                    for (sp, off_i, wlen) in packed_tail {
                        specs.push(sp);
                        spans.push((off_i, wlen));
                    }
                    offloaded_pinned = Some((pbuf, spans));
                    return Ok((
                        specs,
                        Self {
                            backend: Arc::clone(backend),
                            num_blocks,
                            num_resident,
                            resident_storage: ResidentStorage::VarArena { arena, offsets },
                            stream_slots,
                            host_slots: None,
                            offloaded_pinned,
                            offloaded_blobs,
                            parked_mirror: None,
                            dma_done,
                            compute_done,
                            graph_buckets: Vec::new(),
                            graph_tick: 0,
                        },
                    ));
                } else {
                    // Fallback if OS RLIMIT_MEMLOCK / driver refuses huge cudaHostRegister:
                    // salvage the already-packed slices without re-reading `.safetensors`!
                    need_host_slots = true;
                    let src_all = pbuf.as_slice();
                    offloaded_blobs.reserve(packed_tail.len());
                    for (sp, off_i, wlen) in packed_tail {
                        specs.push(sp);
                        offloaded_blobs.push(src_all[off_i..off_i + wlen].to_vec());
                    }
                    drop(pbuf);
                }
            } else {
                need_host_slots = true;
                let tail: Vec<(Spec, Vec<u8>)> = (num_resident..num_blocks)
                    .into_par_iter()
                    .map(&pack_offloaded_vec)
                    .collect::<Result<Vec<_>>>()?;
                offloaded_blobs.reserve(tail.len());
                for (sp, bl) in tail {
                    specs.push(sp);
                    offloaded_blobs.push(bl);
                }
            }
        }
        backend.sync_dma()?;

        let host_slots = if need_host_slots {
            Some(ping_pong)
        } else {
            drop(ping_pong);
            None
        };

        Ok((
            specs,
            Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident,
                resident_storage: ResidentStorage::VarArena { arena, offsets },
                stream_slots,
                host_slots,
                offloaded_pinned,
                offloaded_blobs,
                parked_mirror: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
            },
        ))
    }

    /// Builds `BlockStreamer` from a single contiguous `resident_arena` (populated GPU-to-GPU!) plus `tail_blobs`.
    pub fn from_arena_and_tail(
        backend: &Arc<CudaBackend>,
        arena: Option<VmmAllocation>,
        arena_count: usize,
        arena_stride: usize,
        mut tail_blobs: Vec<Vec<u8>>,
        max_block_raw_len: usize,
        headroom_bytes: usize,
    ) -> Result<Self> {
        let num_blocks = arena_count + tail_blobs.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let max_block_aligned = align_vmm(max_block_raw_len);

        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];

        if tail_blobs.is_empty() {
            return Ok(Self {
                backend: Arc::clone(backend),
                num_blocks,
                num_resident: num_blocks,
                resident_storage: ResidentStorage::Arena {
                    arena,
                    arena_count,
                    stride: arena_stride,
                    extra: Vec::new(),
                },
                stream_slots: Vec::new(),
                host_slots: None,
                offloaded_pinned: None,
                offloaded_blobs: Vec::new(),
                parked_mirror: None,
                dma_done,
                compute_done,
                graph_buckets: Vec::new(),
                graph_tick: 0,
            });
        }

        let stream_slots = vec![
            VmmAllocation::alloc(backend, max_block_aligned)?,
            VmmAllocation::alloc(backend, max_block_aligned)?,
        ];
        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_block_raw_len)?,
            PinnedHostBuffer::alloc(max_block_raw_len)?,
        ];

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let mut rem = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let mut promote_cnt = 0usize;
        for b in &tail_blobs {
            let sz = align_vmm(b.len());
            if sz <= rem {
                rem -= sz;
                promote_cnt += 1;
            } else {
                break;
            }
        }

        let dma_stream = backend.dma_stream();
        let mut extra = Vec::with_capacity(promote_cnt);
        for (idx, blob) in tail_blobs.drain(0..promote_cnt).enumerate() {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            par_copy_bytes(&mut ping_pong[p].as_mut_slice()[..blob.len()], &blob);
            let vmm = VmmAllocation::alloc(backend, blob.len())?;
            vmm.copy_from_host_async(0, &ping_pong[p].as_slice()[..blob.len()], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            extra.push(vmm);
        }
        backend.sync_dma()?;

        let num_resident = arena_count + extra.len();
        let (final_stream_slots, final_host_slots) = if tail_blobs.is_empty() {
            (Vec::new(), None)
        } else {
            (stream_slots, Some(ping_pong))
        };

        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::Arena {
                arena,
                arena_count,
                stride: arena_stride,
                extra,
            },
            stream_slots: final_stream_slots,
            host_slots: final_host_slots,
            offloaded_pinned: None,
            offloaded_blobs: tail_blobs,
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
        })
    }

    /// Plans optimal VMM residency vs double-buffered streaming within `backend.vram_budget_bytes()`,
    /// reserving `headroom_bytes` for activations/scratch that are allocated alongside or after the streamer.
    pub fn build(
        backend: &Arc<CudaBackend>,
        mut host_blobs: Vec<Vec<u8>>,
        headroom_bytes: usize,
    ) -> Result<Self> {
        let num_blocks = host_blobs.len();
        let gran = backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;

        let max_raw_len = host_blobs.iter().map(|b| b.len()).max().unwrap_or(256);
        let max_block_aligned = host_blobs.iter().map(|b| align_vmm(b.len())).max().unwrap_or(gran);
        let total_all_aligned: usize = host_blobs.iter().map(|b| align_vmm(b.len())).sum();

        let used_now = backend.allocated_vram_bytes();
        let budget = backend.vram_budget_bytes();
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let hw_avail = backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
        let avail = budget_avail.min(hw_avail);

        let (num_resident, need_slots) = if total_all_aligned <= avail {
            (num_blocks, false)
        } else {
            let two_slots = 2 * max_block_aligned;
            if avail < two_slots {
                bail!(
                    "VRAM budget too tight even for 2 block staging slots: avail={:.2} MiB, need={:.2} MiB",
                    avail as f64 / 1048576.0,
                    two_slots as f64 / 1048576.0
                );
            }
            let mut rem = avail - two_slots;
            let mut res_cnt = 0usize;
            for b in &host_blobs {
                let sz = align_vmm(b.len());
                if sz <= rem {
                    rem -= sz;
                    res_cnt += 1;
                } else {
                    break;
                }
            }
            (res_cnt, true)
        };

        let stream_slots = if need_slots {
            vec![
                VmmAllocation::alloc(backend, max_block_aligned)?,
                VmmAllocation::alloc(backend, max_block_aligned)?,
            ]
        } else {
            Vec::new()
        };

        let dma_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];
        let compute_done = [GpuEvent::new()?, GpuEvent::new()?, GpuEvent::new()?];

        let mut ping_pong = [
            PinnedHostBuffer::alloc(max_raw_len)?,
            PinnedHostBuffer::alloc(max_raw_len)?,
        ];

        let dma_stream = backend.dma_stream();
        let mut resident_vmm = Vec::with_capacity(num_resident);
        for (idx, blob) in host_blobs.drain(0..num_resident).enumerate() {
            let p = idx % 2;
            if idx >= 2 {
                dma_done[p].synchronize()?;
            }
            par_copy_bytes(&mut ping_pong[p].as_mut_slice()[..blob.len()], &blob);
            let vmm = VmmAllocation::alloc(backend, blob.len())?;
            vmm.copy_from_host_async(0, &ping_pong[p].as_slice()[..blob.len()], dma_stream)?;
            dma_done[p].record(dma_stream)?;
            resident_vmm.push(vmm);
        }
        backend.sync_dma()?;

        let host_slots = if need_slots {
            Some(ping_pong)
        } else {
            drop(ping_pong);
            None
        };

        Ok(Self {
            backend: Arc::clone(backend),
            num_blocks,
            num_resident,
            resident_storage: ResidentStorage::Blocks(resident_vmm),
            stream_slots,
            host_slots,
            offloaded_pinned: None,
            offloaded_blobs: host_blobs,
            parked_mirror: None,
            dma_done,
            compute_done,
            graph_buckets: Vec::new(),
            graph_tick: 0,
        })
    }

    pub fn num_resident(&self) -> usize {
        self.num_resident
    }

    pub fn num_blocks(&self) -> usize {
        self.num_blocks
    }

    #[inline]
    pub fn is_parked(&self) -> bool {
        self.parked_mirror.as_ref().map(|m| m.2).unwrap_or(false)
    }

    pub fn mapped_vmm_bytes(&self) -> usize {
        let res_bytes = match &self.resident_storage {
            ResidentStorage::Arena { arena, extra, .. } => {
                arena.as_ref().map(|a| a.mapped_bytes()).unwrap_or(0)
                    + extra.iter().map(|v| v.mapped_bytes()).sum::<usize>()
            }
            ResidentStorage::VarArena { arena, .. } => {
                arena.as_ref().map(|a| a.mapped_bytes()).unwrap_or(0)
            }
            ResidentStorage::Blocks(v) => v.iter().map(|b| b.mapped_bytes()).sum(),
        };
        let slot_bytes: usize = self.stream_slots.iter().map(|s| s.mapped_bytes()).sum();
        res_bytes + slot_bytes
    }

    #[inline]
    fn pinned_tail(&self) -> Option<(&PinnedHostBuffer, &[(usize, usize)])> {
        if let Some((pbuf, spans)) = &self.offloaded_pinned {
            Some((pbuf, spans.as_slice()))
        } else if let Some((pbuf, all_spans, is_parked)) = &self.parked_mirror {
            if !*is_parked && self.num_resident < all_spans.len() {
                Some((pbuf, &all_spans[self.num_resident..]))
            } else {
                None
            }
        } else {
            None
        }
    }

    pub fn block_caps_bytes(&self) -> Vec<usize> {
        if let Some((_, all_spans, _)) = &self.parked_mirror {
            return all_spans.iter().map(|&(_, l)| l).collect();
        }
        let mut lens = Vec::with_capacity(self.num_blocks);
        for i in 0..self.num_resident {
            let l = match &self.resident_storage {
                ResidentStorage::Blocks(v) => v[i].len_bytes(),
                ResidentStorage::Arena {
                    arena_count,
                    stride,
                    extra,
                    ..
                } => {
                    if i < *arena_count {
                        *stride
                    } else {
                        extra[i - *arena_count].len_bytes()
                    }
                }
                ResidentStorage::VarArena { arena, offsets } => {
                    let tot = arena.as_ref().map(|a| a.len_bytes()).unwrap_or(0);
                    let end = if i + 1 < offsets.len() {
                        offsets[i + 1]
                    } else {
                        tot
                    };
                    end.saturating_sub(offsets[i])
                }
            };
            lens.push(l);
        }
        for s_idx in 0..(self.num_blocks - self.num_resident) {
            let l = if let Some((_, spans)) = &self.offloaded_pinned {
                spans[s_idx].1
            } else {
                self.offloaded_blobs[s_idx].len()
            };
            lens.push(l);
        }
        lens
    }

    /// Parks 100% of GPU VMM blocks & staging slots (`cuMemUnmap` + `cuMemRelease` -> `0` bytes fragmentation)
    /// into a persistent 2 MiB `MADV_HUGEPAGE` + `cudaHostRegister` host mirror.
    /// Subsequent calls after the first park require `0` D2H PCIe copies (`< 0.2 ms` pure VMM unmap!).
    pub fn park_to_pinned_host(&mut self) -> Result<usize> {
        if self.is_parked() {
            return Ok(0);
        }
        let freed_bytes = self.mapped_vmm_bytes();
        self.backend.sync_all()?;
        self.invalidate_graphs();

        if let Some((_, _, is_p)) = &mut self.parked_mirror {
            self.resident_storage = ResidentStorage::Blocks(Vec::new());
            self.num_resident = 0;
            self.stream_slots.clear();
            self.host_slots = None;
            self.offloaded_pinned = None;
            self.offloaded_blobs.clear();
            *is_p = true;
            return Ok(freed_bytes);
        }

        let lens = self.block_caps_bytes();

        let mut all_spans = Vec::with_capacity(self.num_blocks);
        let mut total_cap = 0usize;
        for &l in &lens {
            all_spans.push((total_cap, l));
            total_cap += (l + 255) & !255;
        }

        let mut pbuf = PinnedHostBuffer::alloc_huge_unpinned(total_cap.max(4096))?;
        let base_addr = pbuf.as_mut_ptr() as usize;

        // Fault 2 MiB hugepages in parallel across all CPU cores (and copy any host tail blocks at the same time!).
        let num_res = self.num_resident;
        let res_byte_end = if num_res < all_spans.len() {
            all_spans[num_res].0
        } else {
            total_cap
        };
        if res_byte_end > 0 {
            let page_step = 4096usize;
            let n_pages = (res_byte_end + page_step - 1) / page_step;
            (0..n_pages).into_par_iter().for_each(|pi| {
                let off = pi * page_step;
                unsafe { std::ptr::write_volatile((base_addr + off) as *mut u8, 0) };
            });
        }
        if num_res < self.num_blocks {
            if let Some((old_pbuf, old_spans)) = &self.offloaded_pinned {
                let src_base = old_pbuf.as_slice().as_ptr() as usize;
                (0..(self.num_blocks - num_res)).into_par_iter().for_each(|s_idx| {
                    let (dst_off, len) = all_spans[num_res + s_idx];
                    let (src_off, _) = old_spans[s_idx];
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            (src_base + src_off) as *const u8,
                            (base_addr + dst_off) as *mut u8,
                            len,
                        );
                    }
                });
            } else {
                let blobs = &self.offloaded_blobs;
                (0..(self.num_blocks - num_res)).into_par_iter().for_each(|s_idx| {
                    let (dst_off, len) = all_spans[num_res + s_idx];
                    let src = &blobs[s_idx];
                    unsafe {
                        std::ptr::copy_nonoverlapping(src.as_ptr(), (base_addr + dst_off) as *mut u8, len);
                    }
                });
            }
        }
        pbuf.register_cuda()?;

        let dma_stream = self.backend.dma_stream();
        for i in 0..num_res {
            let (dst_off, len) = all_spans[i];
            let dst_slice = unsafe { std::slice::from_raw_parts_mut((base_addr + dst_off) as *mut u8, len) };
            match &self.resident_storage {
                ResidentStorage::Blocks(v) => v[i].copy_to_host_async(0, dst_slice, dma_stream)?,
                ResidentStorage::Arena {
                    arena,
                    arena_count,
                    stride,
                    extra,
                } => {
                    if i < *arena_count {
                        arena.as_ref().unwrap().copy_to_host_async(i * *stride, dst_slice, dma_stream)?;
                    } else {
                        extra[i - *arena_count].copy_to_host_async(0, dst_slice, dma_stream)?;
                    }
                }
                ResidentStorage::VarArena { arena, offsets } => {
                    arena.as_ref().unwrap().copy_to_host_async(offsets[i], dst_slice, dma_stream)?;
                }
            }
        }
        self.backend.sync_dma()?;

        self.resident_storage = ResidentStorage::Blocks(Vec::new());
        self.num_resident = 0;
        self.stream_slots.clear();
        self.host_slots = None;
        self.offloaded_pinned = None;
        self.offloaded_blobs.clear();
        self.parked_mirror = Some((pbuf, all_spans, true));
        Ok(freed_bytes)
    }

    /// Resumes a `park_to_pinned_host` streamer back onto GPU VMM at full PCIe DMA bandwidth (`0` disk I/O),
    /// dynamically adapting `num_resident` and 2/3-slot lookahead to current available VRAM!
    pub fn resume_from_pinned_host(&mut self, headroom_bytes: usize) -> Result<usize> {
        let Some((pbuf, all_spans, is_parked)) = &mut self.parked_mirror else {
            return Ok(0);
        };
        if !*is_parked {
            return Ok(0);
        }

        let gran = self.backend.vmm_granularity();
        let align_vmm = |b: usize| ((b.max(256) + gran - 1) / gran) * gran;
        let aligned_caps: Vec<usize> = all_spans.iter().map(|&(_, l)| align_vmm(l)).collect();
        let total_all_aligned: usize = aligned_caps.iter().sum();

        let used_now = self.backend.allocated_vram_bytes();
        let budget = self.backend.vram_budget_bytes();
        let budget_avail = budget.saturating_sub(used_now).saturating_sub(headroom_bytes);
        let hw_avail = self.backend.free_hardware_vram_bytes().saturating_sub(headroom_bytes);
        let avail = budget_avail.min(hw_avail);

        let (new_res, num_slots, slot_aligned) = if total_all_aligned <= avail {
            (self.num_blocks, 0usize, 0usize)
        } else {
            let mut suffix_max = vec![gran; self.num_blocks + 1];
            for i in (0..self.num_blocks).rev() {
                suffix_max[i] = aligned_caps[i].max(suffix_max[i + 1]);
            }
            if avail < 2 * suffix_max[0] {
                bail!(
                    "resume_from_pinned_host: VRAM budget too tight for 2 staging slots (avail={:.2} MiB, need={:.2} MiB)",
                    avail as f64 / 1048576.0,
                    (2 * suffix_max[0]) as f64 / 1048576.0
                );
            }
            let mut prefix_sum = 0usize;
            let mut best_res = 0usize;
            let mut best_res_prefix = 0usize;
            for r in 0..self.num_blocks {
                prefix_sum += aligned_caps[r];
                let tail_slot = suffix_max[r + 1];
                if r + 1 < self.num_blocks && prefix_sum + 2 * tail_slot <= avail {
                    best_res = r + 1;
                    best_res_prefix = prefix_sum;
                }
            }
            let s_align = suffix_max[best_res];
            let rem_after_res = avail.saturating_sub(best_res_prefix);
            let k_slots = if self.num_blocks - best_res >= 3 && rem_after_res >= 3 * s_align {
                3usize
            } else {
                2usize
            };
            (best_res, k_slots, s_align)
        };

        let mut stream_slots = Vec::with_capacity(num_slots);
        for _ in 0..num_slots {
            stream_slots.push(VmmAllocation::alloc(&self.backend, slot_aligned)?);
        }

        let mut offsets = Vec::with_capacity(new_res);
        let mut arena_bytes = 0usize;
        for &ac in &aligned_caps[..new_res] {
            offsets.push(arena_bytes);
            arena_bytes += ac;
        }
        let arena = if new_res > 0 {
            Some(VmmAllocation::alloc(&self.backend, arena_bytes)?)
        } else {
            None
        };

        let dma_stream = self.backend.dma_stream();
        let src_slice = pbuf.as_slice();
        if let Some(ar) = &arena {
            for i in 0..new_res {
                let (off_i, len_i) = all_spans[i];
                ar.copy_from_host_async(offsets[i], &src_slice[off_i..off_i + len_i], dma_stream)?;
            }
            self.backend.sync_dma()?;
        }

        *is_parked = false;
        self.num_resident = new_res;
        self.resident_storage = ResidentStorage::VarArena { arena, offsets };
        self.stream_slots = stream_slots;
        self.host_slots = None;
        Ok(self.mapped_vmm_bytes())
    }

    /// When all `num_blocks` reside in VMM (`num_resident == num_blocks`), returns their fixed VMM
    /// device pointers so whole-model execution (e.g. 36-layer autoregressive LLM decode) can be
    /// captured into ONE single `CudaGraph`!
    pub fn all_resident_ptrs(&self) -> Option<Vec<*const c_void>> {
        if self.num_resident == self.num_blocks {
            Some((0..self.num_blocks).map(|i| self.resident_storage.block_ptr(i)).collect())
        } else {
            None
        }
    }

    /// Returns block `block_idx`'s fixed VMM device pointer if it resides in `0..num_resident`.
    #[inline]
    pub fn resident_block_ptr(&self, block_idx: usize) -> Option<*const c_void> {
        if block_idx < self.num_resident {
            Some(self.resident_storage.block_ptr(block_idx))
        } else {
            None
        }
    }

    /// Returns any mapped GPU block/slot pointer (`>= max_block_aligned` bytes) for prewarming kernels.
    pub fn any_block_or_slot_ptr(&self) -> Option<*const c_void> {
        if self.num_resident > 0 {
            Some(self.resident_storage.block_ptr(0))
        } else {
            self.stream_slots.first().map(|s| s.as_ptr())
        }
    }

    /// Windows WDDM Anti-Spillover Governor: if another desktop app shrinks our WDDM `Local` budget or causes
    /// `NonLocal` (Shared GPU Memory) spillover mid-run, demotes resident `VmmAllocation` blocks back to host
    /// `offloaded_blobs` and unmaps physical VRAM (`cuMemUnmap` + `cuMemRelease`) before PCIe thrashing occurs!
    pub fn govern_wddm_spillover(&mut self, headroom_bytes: usize) -> Result<usize> {
        let pressure = self.backend.query_wddm_pressure();
        if !pressure.is_pressured(headroom_bytes) || self.num_resident == 0 {
            return Ok(0);
        }
        self.backend.sync_all()?;
        self.invalidate_graphs();

        if let Some((pbuf, spans)) = self.offloaded_pinned.take() {
            let mut tail = Vec::with_capacity(spans.len());
            for (off, len) in spans {
                tail.push(pbuf.as_slice()[off..off + len].to_vec());
            }
            self.offloaded_blobs = tail;
        }

        let mut demoted = 0usize;
        match &mut self.resident_storage {
            ResidentStorage::Blocks(blocks) => {
                let max_raw = blocks.iter().map(|v| v.len_bytes()).max().unwrap_or(256);
                let max_aligned = blocks.iter().map(|v| v.mapped_bytes()).max().unwrap_or(2 << 20);
                if self.stream_slots.is_empty() {
                    // Demote at least 2 blocks first so we have VRAM room for the 2 streaming slots!
                    let mut rescued = Vec::new();
                    while let Some(vmm) = blocks.pop() {
                        let host_copy = vmm.download_vec::<u8>(0, vmm.len_bytes())?;
                        drop(vmm);
                        self.num_resident -= 1;
                        demoted += 1;
                        rescued.push(host_copy);
                        if rescued.len() >= 2 && !self.backend.query_wddm_pressure().is_pressured(headroom_bytes + 2 * max_aligned) {
                            break;
                        }
                    }
                    rescued.reverse();
                    rescued.append(&mut self.offloaded_blobs);
                    self.offloaded_blobs = rescued;
                    self.stream_slots = vec![
                        VmmAllocation::alloc(&self.backend, max_aligned)?,
                        VmmAllocation::alloc(&self.backend, max_aligned)?,
                    ];
                    self.host_slots = Some([
                        PinnedHostBuffer::alloc(max_raw)?,
                        PinnedHostBuffer::alloc(max_raw)?,
                    ]);
                } else {
                    let mut rescued = Vec::new();
                    while self.backend.query_wddm_pressure().is_pressured(headroom_bytes) {
                        let Some(vmm) = blocks.pop() else { break; };
                        let host_copy = vmm.download_vec::<u8>(0, vmm.len_bytes())?;
                        drop(vmm);
                        self.num_resident -= 1;
                        demoted += 1;
                        rescued.push(host_copy);
                    }
                    rescued.reverse();
                    rescued.append(&mut self.offloaded_blobs);
                    self.offloaded_blobs = rescued;
                    if self.host_slots.is_none() {
                        self.host_slots = Some([
                            PinnedHostBuffer::alloc(max_raw)?,
                            PinnedHostBuffer::alloc(max_raw)?,
                        ]);
                    }
                }
            }
            ResidentStorage::Arena {
                arena,
                arena_count,
                stride,
                extra,
            } => {
                // First demote individual `extra` blocks; if still pressured, demote the contiguous `arena`.
                let mut rescued = Vec::new();
                while self.backend.query_wddm_pressure().is_pressured(headroom_bytes) {
                    if let Some(vmm) = extra.pop() {
                        let host_copy = vmm.download_vec::<u8>(0, vmm.len_bytes())?;
                        drop(vmm);
                        self.num_resident -= 1;
                        demoted += 1;
                        rescued.push(host_copy);
                    } else if let Some(ar) = arena.take() {
                        for idx in (0..*arena_count).rev() {
                            let host_copy = ar.download_vec::<u8>(idx * *stride, *stride)?;
                            rescued.push(host_copy);
                            demoted += 1;
                        }
                        drop(ar);
                        *arena_count = 0;
                        self.num_resident = 0;
                        break;
                    } else {
                        break;
                    }
                }
                if !rescued.is_empty() {
                    rescued.reverse();
                    let max_len = rescued.iter().map(|b| b.len()).max().unwrap_or(*stride);
                    rescued.append(&mut self.offloaded_blobs);
                    self.offloaded_blobs = rescued;
                    if self.stream_slots.is_empty() {
                        self.stream_slots = vec![
                            VmmAllocation::alloc(&self.backend, *stride)?,
                            VmmAllocation::alloc(&self.backend, *stride)?,
                        ];
                    }
                    if self.host_slots.is_none() {
                        self.host_slots = Some([
                            PinnedHostBuffer::alloc(max_len)?,
                            PinnedHostBuffer::alloc(max_len)?,
                        ]);
                    }
                }
            }
            ResidentStorage::VarArena { arena, offsets } => {
                if let Some(ar) = arena.take() {
                    let total_ar = ar.len_bytes();
                    let mut rescued = Vec::with_capacity(offsets.len());
                    for idx in (0..offsets.len()).rev() {
                        let start = offsets[idx];
                        let end = if idx + 1 < offsets.len() {
                            offsets[idx + 1]
                        } else {
                            total_ar
                        };
                        let sz = end.saturating_sub(start);
                        let host_copy = ar.download_vec::<u8>(start, sz)?;
                        rescued.push(host_copy);
                        demoted += 1;
                    }
                    drop(ar);
                    offsets.clear();
                    self.num_resident = 0;
                    if !rescued.is_empty() {
                        rescued.reverse();
                        rescued.append(&mut self.offloaded_blobs);
                        let max_len = rescued.iter().map(|b| b.len()).max().unwrap_or(2 << 20);
                        self.offloaded_blobs = rescued;
                        let need_grow = self.stream_slots.is_empty() || self.stream_slots[0].mapped_bytes() < max_len;
                        if need_grow {
                            self.stream_slots.clear();
                            self.host_slots = None;
                            self.stream_slots = vec![
                                VmmAllocation::alloc(&self.backend, max_len)?,
                                VmmAllocation::alloc(&self.backend, max_len)?,
                            ];
                            self.host_slots = Some([
                                PinnedHostBuffer::alloc(max_len)?,
                                PinnedHostBuffer::alloc(max_len)?,
                            ]);
                        } else if self.host_slots.is_none() {
                            self.host_slots = Some([
                                PinnedHostBuffer::alloc(max_len)?,
                                PinnedHostBuffer::alloc(max_len)?,
                            ]);
                        }
                    }
                }
            }
        }
        Ok(demoted)
    }

    pub fn invalidate_graphs(&mut self) {
        self.graph_buckets.clear();
        self.graph_tick = 0;
    }

    pub fn cached_graph_bucket_count(&self) -> usize {
        self.graph_buckets.len()
    }

    fn ensure_graph_bucket(&mut self, sig: u64) -> usize {
        self.graph_tick = self.graph_tick.wrapping_add(1);
        let tick = self.graph_tick;
        if let Some(pos) = self.graph_buckets.iter().position(|b| b.sig == sig) {
            self.graph_buckets[pos].last_used = tick;
            return pos;
        }
        if self.graph_buckets.len() >= MAX_GRAPH_BUCKETS {
            let lru_pos = self
                .graph_buckets
                .iter()
                .enumerate()
                .min_by_key(|(_, b)| b.last_used)
                .map(|(idx, _)| idx)
                .unwrap_or(0);
            self.graph_buckets[lru_pos] = GraphBucket::new(sig, tick, self.num_blocks);
            return lru_pos;
        }
        let pos = self.graph_buckets.len();
        self.graph_buckets.push(GraphBucket::new(sig, tick, self.num_blocks));
        pos
    }

    #[inline]
    fn exec_block_maybe_graphed<F>(
        backend: &CudaBackend,
        graph_buckets: &mut [GraphBucket],
        bucket_idx: Option<usize>,
        block_idx: usize,
        ptr: *const c_void,
        run_block: &mut F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        backend.check_cancelled()?;
        if let Some(b_idx) = bucket_idx {
            if let Some(g) = &graph_buckets[b_idx].graphs[block_idx] {
                backend.launch_graph(g)?;
            } else {
                backend.begin_graph_capture()?;
                let run_res = run_block(block_idx, ptr, backend);
                let cap_res = backend.end_graph_capture();
                run_res?;
                match cap_res {
                    Ok(g) => {
                        graph_buckets[b_idx].graphs[block_idx] = Some(g);
                        let g_ref = graph_buckets[b_idx].graphs[block_idx].as_ref().unwrap();
                        backend.launch_graph(g_ref)?;
                    }
                    Err(_) => {
                        backend.check_cancelled()?;
                        run_block(block_idx, ptr, backend)?;
                    }
                }
            }
        } else {
            run_block(block_idx, ptr, backend)?;
        }
        Ok(())
    }

    /// Executes all `0..num_blocks` in order, overlapping `dma_stream` lookahead into `slot[0..1]`
    /// with resident block execution `0..num_resident` AND replaying multi-bucket `CudaGraph`s!
    pub fn run_all<F>(
        &mut self,
        graph_sig: Option<u64>,
        mut run_block: F,
    ) -> Result<()>
    where
        F: FnMut(usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        if self.is_parked() {
            bail!("BlockStreamer is currently parked on host; call resume_from_pinned_host before run_all");
        }
        self.backend.check_cancelled()?;
        if cfg!(windows) {
            let _ = self.govern_wddm_spillover(32 << 20)?;
        }
        let bucket_idx = graph_sig.map(|sig| self.ensure_graph_bucket(sig));

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - self.num_resident;
        let k_slots = self.stream_slots.len();

        // Kick off async H2D prefetch for first `k_slots` (2 or 3) streamed blocks IMMEDIATELY so they transfer
        // concurrently while blocks `0..num_resident` compute on Tensor Cores!
        if k_slots > 0 && num_streamed > 0 {
            if let Some((pbuf, spans)) = self.pinned_tail() {
                for prefetch_idx in 0..num_streamed.min(k_slots) {
                    let (off, len) = spans[prefetch_idx];
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &pbuf.as_slice()[off..off + len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            } else if let Some(h_slots) = &mut self.host_slots {
                for prefetch_idx in 0..num_streamed.min(2) {
                    let src = &self.offloaded_blobs[prefetch_idx];
                    par_copy_bytes(&mut h_slots[prefetch_idx].as_mut_slice()[..src.len()], src);
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &h_slots[prefetch_idx].as_slice()[..src.len()],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            }
        }

        // 1. Resident blocks `0..num_resident`: capture & replay as chunked 8-block `CudaGraph`s
        //    so cross-block SM tail warps overlap continuously with `< 15 us` total launch overhead,
        //    staying well within CUDA 12.9 TMA descriptor limits on 48-layer dual-stream AV models
        //    while enabling sub-step `check_cancelled()` responsiveness every 8 blocks!
        if self.num_resident > 0 {
            let mut ran_whole_prefix = false;
            if let Some(b_idx) = bucket_idx {
                if let Some((cap_n, ref chunks)) = self.graph_buckets[b_idx].resident_prefix_chunks {
                    if cap_n == self.num_resident {
                        for cg in chunks {
                            self.backend.launch_graph(cg)?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        self.graph_buckets[b_idx].resident_prefix_chunks = None;
                    }
                }
                if !ran_whole_prefix && !self.graph_buckets[b_idx].resident_prefix_failed {
                    let n_chunks = self.num_resident.div_ceil(PREFIX_GRAPH_CHUNK_BLOCKS);
                    let mut captured_chunks = Vec::with_capacity(n_chunks);
                    let mut chunk_failed_at: Option<usize> = None;
                    for ci in 0..n_chunks {
                        let c0 = ci * PREFIX_GRAPH_CHUNK_BLOCKS;
                        let c1 = (c0 + PREFIX_GRAPH_CHUNK_BLOCKS).min(self.num_resident);
                        self.backend.begin_graph_capture()?;
                        let mut run_res = Ok(());
                        for i in c0..c1 {
                            let ptr = self.resident_storage.block_ptr(i);
                            if let Err(e) = run_block(i, ptr, &self.backend) {
                                run_res = Err(e);
                                break;
                            }
                        }
                        let cap_res = self.backend.end_graph_capture();
                        run_res?;
                        match cap_res {
                            Ok(g) => {
                                captured_chunks.push(g);
                                let g_ref = captured_chunks.last().unwrap();
                                self.backend.launch_graph(g_ref)?;
                            }
                            Err(_) => {
                                chunk_failed_at = Some(c0);
                                break;
                            }
                        }
                    }
                    if let Some(rem_start) = chunk_failed_at {
                        self.graph_buckets[b_idx].resident_prefix_failed = true;
                        for i in rem_start..self.num_resident {
                            let ptr = self.resident_storage.block_ptr(i);
                            Self::exec_block_maybe_graphed(
                                &self.backend,
                                &mut self.graph_buckets,
                                bucket_idx,
                                i,
                                ptr,
                                &mut run_block,
                            )?;
                        }
                        ran_whole_prefix = true;
                    } else {
                        self.graph_buckets[b_idx].resident_prefix_chunks =
                            Some((self.num_resident, captured_chunks));
                        ran_whole_prefix = true;
                    }
                }
            }
            if !ran_whole_prefix {
                for i in 0..self.num_resident {
                    let ptr = self.resident_storage.block_ptr(i);
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                }
            }
        }

        // 2. Multi-slot async DMA streamed blocks `num_resident..num_blocks`
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (pbuf.as_slice().as_ptr(), pbuf.as_slice().len(), spans.to_vec())
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                // Zero-CPU-copy & zero-CPU-sync hardware PCIe DMA fast path!
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
                    let slot_i = s_idx % k_slots;
                    let ptr = self.stream_slots[slot_i].as_ptr();

                    self.dma_done[slot_i].wait_on(compute_stream)?;
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                    self.compute_done[slot_i].record(compute_stream)?;

                    if s_idx + k_slots < num_streamed {
                        let (off, len) = spans[s_idx + k_slots];
                        self.compute_done[slot_i].wait_on(dma_stream)?;
                        self.stream_slots[slot_i].copy_from_host_async(
                            0,
                            &p_slice[off..off + len],
                            dma_stream,
                        )?;
                        self.dma_done[slot_i].record(dma_stream)?;
                    }
                }
            } else if let Some(h_slots) = &mut self.host_slots {
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
                    let parity = s_idx % 2;
                    let ptr = self.stream_slots[parity].as_ptr();

                    self.dma_done[parity].wait_on(compute_stream)?;
                    Self::exec_block_maybe_graphed(
                        &self.backend,
                        &mut self.graph_buckets,
                        bucket_idx,
                        i,
                        ptr,
                        &mut run_block,
                    )?;
                    self.compute_done[parity].record(compute_stream)?;

                    if s_idx + 2 < num_streamed {
                        self.dma_done[parity].synchronize()?;
                        let next_src = &self.offloaded_blobs[s_idx + 2];
                        par_copy_bytes(&mut h_slots[parity].as_mut_slice()[..next_src.len()], next_src);

                        self.compute_done[parity].wait_on(dma_stream)?;
                        self.stream_slots[parity].copy_from_host_async(
                            0,
                            &h_slots[parity].as_slice()[..next_src.len()],
                            dma_stream,
                        )?;
                        self.dma_done[parity].record(dma_stream)?;
                    }
                }
            }
        }

        Ok(())
    }

    /// Window-Fused Multimodal Context Window Execution (`run_windows`):
    /// Evaluates `K = window_sigs.len()` active context windows in a SINGLE `0..num_blocks` pass!
    /// Each offloaded block `num_resident..num_blocks` is DMA-transferred over PCIe ONCE per step
    /// instead of `K` times per step, while multi-bucket `CUgraph`s replay per `(window, shape)`!
    pub fn run_windows<F>(
        &mut self,
        window_sigs: &[Option<u64>],
        mut run_block_for_window: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize, *const c_void, &CudaBackend) -> Result<()>,
    {
        if self.is_parked() {
            bail!("BlockStreamer is currently parked on host; call resume_from_pinned_host before run_windows");
        }
        self.backend.check_cancelled()?;
        if window_sigs.is_empty() {
            return Ok(());
        }
        if window_sigs.len() == 1 {
            return self.run_all(window_sigs[0], |bi, ptr, be| run_block_for_window(0, bi, ptr, be));
        }

        if cfg!(windows) {
            let _ = self.govern_wddm_spillover(32 << 20)?;
        }

        let bucket_indices: Vec<Option<usize>> = window_sigs
            .iter()
            .map(|opt| opt.map(|sig| self.ensure_graph_bucket(sig)))
            .collect();

        let dma_stream = self.backend.dma_stream();
        let compute_stream = self.backend.compute_stream();
        let num_streamed = self.num_blocks - self.num_resident;
        let k_slots = self.stream_slots.len();

        if k_slots > 0 && num_streamed > 0 {
            if let Some((pbuf, spans)) = self.pinned_tail() {
                for prefetch_idx in 0..num_streamed.min(k_slots) {
                    let (off, len) = spans[prefetch_idx];
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &pbuf.as_slice()[off..off + len],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            } else if let Some(h_slots) = &mut self.host_slots {
                for prefetch_idx in 0..num_streamed.min(2) {
                    let src = &self.offloaded_blobs[prefetch_idx];
                    par_copy_bytes(&mut h_slots[prefetch_idx].as_mut_slice()[..src.len()], src);
                    self.stream_slots[prefetch_idx].copy_from_host_async(
                        0,
                        &h_slots[prefetch_idx].as_slice()[..src.len()],
                        dma_stream,
                    )?;
                    self.dma_done[prefetch_idx].record(dma_stream)?;
                }
            }
        }

        // 1. Resident blocks `0..num_resident` across all `K` windows
        for i in 0..self.num_resident {
            let ptr = self.resident_storage.block_ptr(i);
            for (w, &b_idx) in bucket_indices.iter().enumerate() {
                let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
                Self::exec_block_maybe_graphed(
                    &self.backend,
                    &mut self.graph_buckets,
                    b_idx,
                    i,
                    ptr,
                    &mut cb,
                )?;
            }
        }

        // 2. Streamed blocks `num_resident..num_blocks`: 1 PCIe transfer -> `K` window evaluations!
        if k_slots > 0 && num_streamed > 0 {
            let pinned_tail_spans: Option<(*const u8, usize, Vec<(usize, usize)>)> =
                self.pinned_tail().map(|(pbuf, spans)| {
                    (pbuf.as_slice().as_ptr(), pbuf.as_slice().len(), spans.to_vec())
                });
            if let Some((p_ptr, p_len, spans)) = pinned_tail_spans {
                let p_slice = unsafe { std::slice::from_raw_parts(p_ptr, p_len) };
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
                    let slot_i = s_idx % k_slots;
                    let ptr = self.stream_slots[slot_i].as_ptr();

                    self.dma_done[slot_i].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
                        Self::exec_block_maybe_graphed(
                            &self.backend,
                            &mut self.graph_buckets,
                            b_idx,
                            i,
                            ptr,
                            &mut cb,
                        )?;
                    }
                    self.compute_done[slot_i].record(compute_stream)?;

                    if s_idx + k_slots < num_streamed {
                        let (off, len) = spans[s_idx + k_slots];
                        self.compute_done[slot_i].wait_on(dma_stream)?;
                        self.stream_slots[slot_i].copy_from_host_async(
                            0,
                            &p_slice[off..off + len],
                            dma_stream,
                        )?;
                        self.dma_done[slot_i].record(dma_stream)?;
                    }
                }
            } else if let Some(h_slots) = &mut self.host_slots {
                for s_idx in 0..num_streamed {
                    let i = self.num_resident + s_idx;
                    let parity = s_idx % 2;
                    let ptr = self.stream_slots[parity].as_ptr();

                    self.dma_done[parity].wait_on(compute_stream)?;
                    for (w, &b_idx) in bucket_indices.iter().enumerate() {
                        let mut cb = |bi: usize, p: *const c_void, be: &CudaBackend| run_block_for_window(w, bi, p, be);
                        Self::exec_block_maybe_graphed(
                            &self.backend,
                            &mut self.graph_buckets,
                            b_idx,
                            i,
                            ptr,
                            &mut cb,
                        )?;
                    }
                    self.compute_done[parity].record(compute_stream)?;

                    if s_idx + 2 < num_streamed {
                        self.dma_done[parity].synchronize()?;
                        let next_src = &self.offloaded_blobs[s_idx + 2];
                        par_copy_bytes(&mut h_slots[parity].as_mut_slice()[..next_src.len()], next_src);

                        self.compute_done[parity].wait_on(dma_stream)?;
                        self.stream_slots[parity].copy_from_host_async(
                            0,
                            &h_slots[parity].as_slice()[..next_src.len()],
                            dma_stream,
                        )?;
                        self.dma_done[parity].record(dma_stream)?;
                    }
                }
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod quant_seams_tests {
    use super::*;
    use dinkster_safetensors::SafetensorsFile;

    fn cos_sim(a: &[f32], b: &[f32]) -> f64 {
        assert_eq!(a.len(), b.len());
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            let (xf, yf) = (x as f64, y as f64);
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        dot / (na.sqrt() * nb.sqrt()).max(1e-12)
    }

    fn write_safetensors(path: &std::path::Path, entries: &[(&str, &str, &[usize], &[u8])]) {
        let mut hdr = String::from("{");
        let mut off = 0usize;
        for (idx, (name, dt, shape, raw)) in entries.iter().enumerate() {
            if idx > 0 {
                hdr.push(',');
            }
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            let end = off + raw.len();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dt}\",\"shape\":[{}],\"data_offsets\":[{off},{end}]}}",
                shape_s.join(",")
            ));
            off = end;
        }
        hdr.push('}');
        let mut hdr_bytes = hdr.into_bytes();
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let mut file_bytes = Vec::with_capacity(8 + hdr_bytes.len() + off);
        file_bytes.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&hdr_bytes);
        for (_, _, _, raw) in entries {
            file_bytes.extend_from_slice(raw);
        }
        std::fs::write(path, file_bytes).unwrap();
    }

    fn write_gguf_v3(path: &std::path::Path, tensors: &[(&str, u32, &[u64], &[u8])]) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes()); // n_kv = 0

        let mut data_blob = Vec::new();
        for (name, ggml_type, ne_gguf, raw) in tensors {
            while data_blob.len() % 32 != 0 {
                data_blob.push(0);
            }
            let rel_off = data_blob.len() as u64;
            data_blob.extend_from_slice(raw);

            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(&(ne_gguf.len() as u32).to_le_bytes());
            for &d in *ne_gguf {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ggml_type.to_le_bytes());
            out.extend_from_slice(&rel_off.to_le_bytes());
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        out.extend_from_slice(&data_blob);
        std::fs::write(path, out).unwrap();
    }

    fn run_spec_m(
        be: &Arc<CudaBackend>,
        spec: &LinearSpec,
        weights_vmm: &VmmAllocation,
        x_bf16: &[bf16],
        m: usize,
        k: usize,
    ) -> Vec<f32> {
        let n = spec.out_features;
        let x_vmm = VmmAllocation::alloc(be, (m * k * 2).max(256)).unwrap();
        let y_vmm = VmmAllocation::alloc(be, (m * n * 2).max(256)).unwrap();
        let ws_vmm = VmmAllocation::alloc(be, 64 << 20).unwrap();
        x_vmm
            .copy_from_host_async(0, bytemuck::cast_slice(x_bf16), be.compute_stream())
            .unwrap();
        let ws_base = ws_vmm.as_ptr() as *mut u8;
        let scratch = unsafe {
            LinearScratch {
                q_act_i8: ws_base as *mut i8,
                row_scales: ws_base.add(1 << 20) as *mut f32,
                c_i32: ws_base.add(2 << 20) as *mut i32,
                act_buf: ws_base.add(50 << 20) as *mut c_void,
            }
        };
        prewarm_linear(be, spec, m).unwrap();
        unsafe {
            exec_linear(
                be,
                spec,
                weights_vmm.as_ptr(),
                x_vmm.as_ptr(),
                m,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                y_vmm.ptr_offset(0),
                &scratch,
            )
            .unwrap();
        }
        be.sync_compute().unwrap();
        let y_bf16 = y_vmm.download_vec::<bf16>(0, m * n).unwrap();
        y_bf16.into_iter().map(|v| v.to_f32()).collect()
    }

    #[test]
    fn test_mxfp8_fp8svd_gguf_and_mixed_siblings_gpu_parity() {
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let dir = std::env::temp_dir().join(format!("dk_nn_seams_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. MXFP8 (N=128, K=256) + FP8+SVD (.scale_weight + .svd_up + .svd_down)
        let (n, k, r) = (128usize, 256usize, 8usize);
        // Use exact FP8 E4M3 encodings: 0x38 = 1.0, 0x30 = 0.5, 0xB8 = -1.0, 0x40 = 2.0
        let fp8_lut: [(u8, f32); 4] = [(0x38, 1.0), (0x30, 0.5), (0xB8, -1.0), (0x40, 2.0)];
        let mut w_fp8 = vec![0u8; n * k];
        let mut w_f32_unscaled = vec![0.0f32; n * k];
        for i in 0..(n * k) {
            let (code, val) = fp8_lut[(i * 7 + 3) & 3];
            w_fp8[i] = code;
            w_f32_unscaled[i] = val;
        }
        // Unswizzled E8M0 scales [128, 8] -> swizzle into SWIZZLE_32_4_4 [128, 8]
        let kb = k / 32; // 8
        let mut e8m0_unswiz = vec![127u8; n * kb];
        for row in 0..n {
            for col in 0..kb {
                // exponents 125..=129 -> 0.25 .. 4.0
                e8m0_unswiz[row * kb + col] = 125 + ((row + col) % 5) as u8;
            }
        }
        // Inverse of unswizzle_nvfp4_block_scales for 128 x 8 (1 row tile of 128, 2 col tiles of 4)
        let mut e8m0_swiz = vec![0u8; 128 * 8];
        for r32 in 0..4 {
            for r_in in 0..32 {
                let dst_r = r32 * 32 + r_in;
                for ct in 0..2 {
                    for c_in in 0..4 {
                        let dst_c = ct * 4 + c_in;
                        let flat = (ct * 512) + r_in * 16 + r32 * 4 + c_in;
                        e8m0_swiz[flat] = e8m0_unswiz[dst_r * kb + dst_c];
                    }
                }
            }
        }
        let mxfp8_qjson = br#"{"format":"mxfp8"}"#;
        let svd_up_bf: Vec<bf16> = (0..(n * r))
            .map(|i| bf16::from_f32(((i % 11) as f32 - 5.0) * 0.05))
            .collect();
        let svd_dn_bf: Vec<bf16> = (0..(r * k))
            .map(|i| bf16::from_f32(((i % 13) as f32 - 6.0) * 0.05))
            .collect();
        let fp8_scale = [0.25f32];

        let st_path = dir.join("mxfp8_and_svd.safetensors");
        write_safetensors(
            &st_path,
            &[
                ("mx.weight", "F8_E4M3", &[n, k], &w_fp8),
                ("mx.weight_scale", "U8", &[128, 8], &e8m0_swiz),
                ("mx.comfy_quant", "U8", &[mxfp8_qjson.len()], mxfp8_qjson),
                ("fp8svd.weight", "F8_E4M3", &[n, k], &w_fp8),
                (
                    "fp8svd.scale_weight",
                    "F32",
                    &[1],
                    bytemuck::cast_slice(&fp8_scale),
                ),
                (
                    "fp8svd.svd_up",
                    "BF16",
                    &[n, r],
                    bytemuck::cast_slice(&svd_up_bf),
                ),
                (
                    "fp8svd.svd_down",
                    "BF16",
                    &[r, k],
                    bytemuck::cast_slice(&svd_dn_bf),
                ),
            ],
        );

        let st = SafetensorsFile::open(&st_path).unwrap();
        let mut builder = BlobBuilder::with_capacity(0);
        let mx_spec = pack_linear(&st, "mx", DType::BF16, None, &mut builder).unwrap();
        let svd_spec = pack_linear(&st, "fp8svd", DType::BF16, None, &mut builder).unwrap();
        assert!(matches!(mx_spec.encoding, LinearEncoding::MxFp8 { .. }));
        assert!(matches!(
            svd_spec.encoding,
            LinearEncoding::Fp8E4M3 { svd: Some(_), .. }
        ));
        let blob = builder.finish_vec();
        let vmm = VmmAllocation::alloc(&be, blob.len().max(256)).unwrap();
        vmm.copy_from_host_async(0, &blob, be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();

        for &m in &[1usize, 16usize, 32usize] {
            let x_bf: Vec<bf16> = (0..(m * k))
                .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.125))
                .collect();
            let y_mx = run_spec_m(&be, &mx_spec, &vmm, &x_bf, m, k);
            let mut ref_mx = vec![0.0f32; m * n];
            for mi in 0..m {
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        let e = e8m0_unswiz[ni * kb + (ki / 32)];
                        let sc = f32::from_bits((e as u32) << 23);
                        acc += x_bf[mi * k + ki].to_f32() * (w_f32_unscaled[ni * k + ki] * sc);
                    }
                    ref_mx[mi * n + ni] = acc;
                }
            }
            assert!(
                cos_sim(&y_mx, &ref_mx) > 0.9999,
                "MXFP8 M={m} cos={}",
                cos_sim(&y_mx, &ref_mx)
            );

            let y_svd = run_spec_m(&be, &svd_spec, &vmm, &x_bf, m, k);
            let mut ref_svd = vec![0.0f32; m * n];
            for mi in 0..m {
                let mut mid = vec![0.0f32; r];
                for ri in 0..r {
                    let mut s = 0.0f32;
                    for ki in 0..k {
                        s += x_bf[mi * k + ki].to_f32() * svd_dn_bf[ri * k + ki].to_f32();
                    }
                    mid[ri] = s;
                }
                for ni in 0..n {
                    let mut acc = 0.0f32;
                    for ki in 0..k {
                        acc += x_bf[mi * k + ki].to_f32() * (w_f32_unscaled[ni * k + ki] * 0.25);
                    }
                    for ri in 0..r {
                        acc += mid[ri] * svd_up_bf[ni * r + ri].to_f32();
                    }
                    ref_svd[mi * n + ni] = acc;
                }
            }
            assert!(
                cos_sim(&y_svd, &ref_svd) > 0.9999,
                "FP8+SVD M={m} cos={}",
                cos_sim(&y_svd, &ref_svd)
            );
        }

        // 2. GGUF v3 Q8_0 + Q4_0 + BF16 combined via MixedSiblings (`pack_combined_linears`)!
        let n_sub = 64usize;
        let k_gg = 256usize;
        // Build Q8_0 [n_sub, k_gg]: 34 bytes per 32-elem block (f16 scale + 32 i8)
        let n_blk32 = (n_sub * k_gg) / 32;
        let mut q8_raw = Vec::with_capacity(n_blk32 * 34);
        let mut q8_ref_w = vec![0.0f32; n_sub * k_gg];
        for b_idx in 0..n_blk32 {
            let d_f16 = half::f16::from_f32(0.03125);
            q8_raw.extend_from_slice(&d_f16.to_bits().to_le_bytes());
            for j in 0..32 {
                let q = (((b_idx * 13 + j * 5) % 61) as i32 - 30) as i8;
                q8_raw.push(q as u8);
                q8_ref_w[b_idx * 32 + j] = d_f16.to_f32() * (q as f32);
            }
        }
        // Build Q4_0 [n_sub, k_gg]: 18 bytes per 32-elem block (f16 scale + 16 packed nibbles, low=0..15, high=16..31, offset -8)
        let mut q4_raw = Vec::with_capacity(n_blk32 * 18);
        let mut q4_ref_w = vec![0.0f32; n_sub * k_gg];
        for b_idx in 0..n_blk32 {
            let d_f16 = half::f16::from_f32(0.125);
            q4_raw.extend_from_slice(&d_f16.to_bits().to_le_bytes());
            for j in 0..16 {
                let lo = ((b_idx + j) % 16) as u8;
                let hi = ((b_idx * 3 + j * 7) % 16) as u8;
                q4_raw.push(lo | (hi << 4));
                q4_ref_w[b_idx * 32 + j] = d_f16.to_f32() * ((lo as i32 - 8) as f32);
                q4_ref_w[b_idx * 32 + 16 + j] = d_f16.to_f32() * ((hi as i32 - 8) as f32);
            }
        }
        // BF16 sibling [n_sub, k_gg] (GGUF type 30 = BF16)
        let bf_w: Vec<bf16> = (0..(n_sub * k_gg))
            .map(|i| bf16::from_f32(((i % 19) as f32 - 9.0) * 0.0625))
            .collect();

        let gguf_path = dir.join("mixed_siblings.gguf");
        // Note GGUF dimension order is reversed `[K, N]`!
        write_gguf_v3(
            &gguf_path,
            &[
                ("q.weight", 8, &[k_gg as u64, n_sub as u64], &q8_raw),
                ("k.weight", 2, &[k_gg as u64, n_sub as u64], &q4_raw),
                (
                    "v.weight",
                    30,
                    &[k_gg as u64, n_sub as u64],
                    bytemuck::cast_slice(&bf_w),
                ),
            ],
        );
        let gg_st = SafetensorsFile::open(&gguf_path).unwrap();
        let mut gg_builder = BlobBuilder::with_capacity(0);
        let q8_spec = pack_linear(&gg_st, "q", DType::BF16, None, &mut gg_builder).unwrap();
        let comb_spec =
            pack_combined_linears(&gg_st, &["q", "k", "v"], DType::BF16, &mut gg_builder)
                .unwrap();
        assert!(matches!(q8_spec.encoding, LinearEncoding::Gguf { .. }));
        assert!(matches!(
            comb_spec.encoding,
            LinearEncoding::MixedSiblings { .. }
        ));
        // Compact storage verification: MixedSiblings blob is way smaller than 3 * n_sub * k_gg * 2 BF16 bytes!
        let gg_blob = gg_builder.finish_vec();
        let gg_vmm = VmmAllocation::alloc(&be, gg_blob.len().max(256)).unwrap();
        gg_vmm
            .copy_from_host_async(0, &gg_blob, be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();

        for &m in &[1usize, 16usize, 32usize] {
            let x_bf: Vec<bf16> = (0..(m * k_gg))
                .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.1))
                .collect();
            let y_comb = run_spec_m(&be, &comb_spec, &gg_vmm, &x_bf, m, k_gg);
            let n_tot = 3 * n_sub;
            let mut ref_comb = vec![0.0f32; m * n_tot];
            for mi in 0..m {
                for ni in 0..n_sub {
                    let (mut aq, mut ak, mut av) = (0.0f32, 0.0f32, 0.0f32);
                    for ki in 0..k_gg {
                        let xv = x_bf[mi * k_gg + ki].to_f32();
                        aq += xv * q8_ref_w[ni * k_gg + ki];
                        ak += xv * q4_ref_w[ni * k_gg + ki];
                        av += xv * bf_w[ni * k_gg + ki].to_f32();
                    }
                    ref_comb[mi * n_tot + ni] = aq;
                    ref_comb[mi * n_tot + n_sub + ni] = ak;
                    ref_comb[mi * n_tot + 2 * n_sub + ni] = av;
                }
            }
            assert!(
                cos_sim(&y_comb, &ref_comb) > 0.9999,
                "GGUF MixedSiblings M={m} cos={}",
                cos_sim(&y_comb, &ref_comb)
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_per_layer_fp32_compute_and_dynamic_gguf_q2k_q3k_iq4nl_iq4xs_mix() {
        if CudaBackend::device_count() == 0 {
            return;
        }
        let be = CudaBackend::new(2 << 30).unwrap();
        let dir =
            std::env::temp_dir().join(format!("dk_nn_v13_mixed_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Per-layer FP32 compute inside a mixed checkpoint:
        //    W_f32[0, 0] = 1.0 + 2^-13 (1.0001220703125), W_f32[0, 1] = -1.0.
        //    In BF16 (7-bit mantissa, 1 ULP at 1.0 = 2^-7 = 0.0078125), 1.0 + 2^-13 rounds to 1.0,
        //    so (1.0 + 2^-13)*1.0 + (-1.0)*1.0 collapses to 0.0 if downcast to BF16!
        //    With true IEEE FP32 GEMM compute, y[0] == +2^-13 (~0.00012207, representable in BF16 output!).
        let (n, k) = (64usize, 256usize);
        let delta = 1.0f32 / 8192.0f32; // 2^-13 = 0.0001220703125
        let mut w_f32 = vec![0.0f32; n * k];
        w_f32[0] = 1.0f32 + delta;
        w_f32[1] = -1.0f32;
        for row in 1..n {
            w_f32[row * k] = 1.0f32 + (row as f32) * delta;
            w_f32[row * k + 1] = -1.0f32;
        }
        let w_bf16: Vec<bf16> = (0..(n * k))
            .map(|i| bf16::from_f32(((i % 17) as f32 - 8.0) * 0.0625))
            .collect();
        let w_fp8 = vec![0x38u8; n * k]; // 1.0 in E4M3
        let s_fp8 = [0.5f32];

        let mixed_st_path = dir.join("mixed_fp32_bf16_fp8.safetensors");
        write_safetensors(
            &mixed_st_path,
            &[
                ("f32_lin.weight", "F32", &[n, k], bytemuck::cast_slice(&w_f32)),
                ("bf16_lin.weight", "BF16", &[n, k], bytemuck::cast_slice(&w_bf16)),
                ("fp8_lin.weight", "F8_E4M3", &[n, k], &w_fp8),
                (
                    "fp8_lin.weight_scale",
                    "F32",
                    &[1],
                    bytemuck::cast_slice(&s_fp8),
                ),
            ],
        );

        let mixed_st = SafetensorsFile::open(&mixed_st_path).unwrap();
        assert!(mixed_st.has_mixed_non_f32_weights());
        let mut builder = BlobBuilder::with_capacity(0);
        let f32_spec =
            pack_linear(&mixed_st, "f32_lin", DType::BF16, None, &mut builder).unwrap();
        assert!(
            matches!(
                f32_spec.encoding,
                LinearEncoding::Dense {
                    dtype: DType::F32,
                    ..
                }
            ),
            "expected F32 Dense encoding in mixed checkpoint, got {:?}",
            f32_spec.encoding
        );
        assert!(f32_spec.needs_quant_scratch());
        let comb_mixed_spec = pack_combined_linears(
            &mixed_st,
            &["f32_lin", "bf16_lin", "fp8_lin"],
            DType::BF16,
            &mut builder,
        )
        .unwrap();
        assert!(matches!(
            comb_mixed_spec.encoding,
            LinearEncoding::MixedSiblings { .. }
        ));
        let blob = builder.finish_vec();
        let vmm = VmmAllocation::alloc(&be, blob.len().max(256)).unwrap();
        vmm.copy_from_host_async(0, &blob, be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();

        for &m in &[1usize, 32usize] {
            let mut x_bf = vec![bf16::from_f32(1.0); m * k];
            for mi in 0..m {
                for ki in 2..k {
                    x_bf[mi * k + ki] = bf16::from_f32(0.0);
                }
            }
            let y_f32 = run_spec_m(&be, &f32_spec, &vmm, &x_bf, m, k);
            assert!(
                (y_f32[0] - delta).abs() < 1e-6,
                "FP32 mantissa cancellation test failed at M={m}: got {}, expected {}",
                y_f32[0],
                delta
            );
            let y_comb = run_spec_m(&be, &comb_mixed_spec, &vmm, &x_bf, m, k);
            assert!(
                (y_comb[0] - delta).abs() < 1e-6,
                "MixedSiblings FP32 mantissa test failed at M={m}: got {}, expected {}",
                y_comb[0],
                delta
            );
        }

        // Also verify legacy all-F32 checkpoint keeps BF16 Tensor Core downcast:
        let pure_f32_path = dir.join("pure_f32_legacy.safetensors");
        write_safetensors(
            &pure_f32_path,
            &[("lin.weight", "F32", &[n, k], bytemuck::cast_slice(&w_f32))],
        );
        let pure_st = SafetensorsFile::open(&pure_f32_path).unwrap();
        assert!(!pure_st.has_mixed_non_f32_weights());
        let mut pure_b = BlobBuilder::with_capacity(0);
        let pure_spec = pack_linear(&pure_st, "lin", DType::BF16, None, &mut pure_b).unwrap();
        assert!(matches!(
            pure_spec.encoding,
            LinearEncoding::Dense {
                dtype: DType::BF16,
                ..
            }
        ));

        // 2. Unsloth Dynamic 2.0-style GGUF mixing F32 (0), Q2_K (10), Q3_K (11), IQ4_NL (20), IQ4_XS (23)
        let n_blk256 = (n * k) / 256;
        let n_blk32 = (n * k) / 32;
        let d_pos = half::f16::from_f32(0.0625).to_bits().to_le_bytes();
        let dmin_pos = half::f16::from_f32(0.03125).to_bits().to_le_bytes();

        // Q2_K: 84 bytes per 256 elems
        let mut q2k_raw = Vec::with_capacity(n_blk256 * 84);
        for b in 0..n_blk256 {
            for s in 0..16 {
                let sc = ((b + s) % 15 + 1) as u8;
                let mn = ((b * 3 + s * 5) % 12) as u8;
                q2k_raw.push(sc | (mn << 4));
            }
            for q in 0..64 {
                q2k_raw.push(((b * 7 + q * 13) & 0xFF) as u8);
            }
            q2k_raw.extend_from_slice(&d_pos);
            q2k_raw.extend_from_slice(&dmin_pos);
        }

        // Q3_K: 110 bytes per 256 elems
        let mut q3k_raw = Vec::with_capacity(n_blk256 * 110);
        for b in 0..n_blk256 {
            for h in 0..32 {
                q3k_raw.push(((b * 11 + h * 17) & 0xFF) as u8);
            }
            for q in 0..64 {
                q3k_raw.push(((b * 5 + q * 19) & 0xFF) as u8);
            }
            for s in 0..12 {
                q3k_raw.push(((b * 3 + s * 23) & 0xFF) as u8);
            }
            q3k_raw.extend_from_slice(&d_pos);
        }

        // IQ4_NL: 18 bytes per 32 elems
        let mut iq4nl_raw = Vec::with_capacity(n_blk32 * 18);
        for b in 0..n_blk32 {
            iq4nl_raw.extend_from_slice(&d_pos);
            for j in 0..16 {
                let lo = ((b + j * 3) & 0x0F) as u8;
                let hi = ((b * 5 + j * 7) & 0x0F) as u8;
                iq4nl_raw.push(lo | (hi << 4));
            }
        }

        // IQ4_XS: 136 bytes per 256 elems
        let mut iq4xs_raw = Vec::with_capacity(n_blk256 * 136);
        for b in 0..n_blk256 {
            iq4xs_raw.extend_from_slice(&d_pos);
            let sh: u16 = ((b * 0x1357) & 0xFFFF) as u16;
            iq4xs_raw.extend_from_slice(&sh.to_le_bytes());
            for sl in 0..4 {
                iq4xs_raw.push(((b * 9 + sl * 29) & 0xFF) as u8);
            }
            for q in 0..128 {
                iq4xs_raw.push(((b * 13 + q * 31) & 0xFF) as u8);
            }
        }

        let w_gg_f32: Vec<f32> = (0..(n * k))
            .map(|i| ((i % 29) as f32 - 14.0) * 0.03125 + delta)
            .collect();

        let dyn_gguf_path = dir.join("unsloth_dynamic_mix.gguf");
        write_gguf_v3(
            &dyn_gguf_path,
            &[
                (
                    "f32.weight",
                    0,
                    &[k as u64, n as u64],
                    bytemuck::cast_slice(&w_gg_f32),
                ),
                ("q2k.weight", 10, &[k as u64, n as u64], &q2k_raw),
                ("q3k.weight", 11, &[k as u64, n as u64], &q3k_raw),
                ("iq4nl.weight", 20, &[k as u64, n as u64], &iq4nl_raw),
                ("iq4xs.weight", 23, &[k as u64, n as u64], &iq4xs_raw),
            ],
        );

        let ref_q2k =
            dinkster_safetensors::gguf::dequantize_gguf_to_f32(10, &q2k_raw, n * k).unwrap();
        let ref_q3k =
            dinkster_safetensors::gguf::dequantize_gguf_to_f32(11, &q3k_raw, n * k).unwrap();
        let ref_iq4nl =
            dinkster_safetensors::gguf::dequantize_gguf_to_f32(20, &iq4nl_raw, n * k).unwrap();
        let ref_iq4xs =
            dinkster_safetensors::gguf::dequantize_gguf_to_f32(23, &iq4xs_raw, n * k).unwrap();

        let dyn_st = SafetensorsFile::open(&dyn_gguf_path).unwrap();
        assert!(dyn_st.has_mixed_non_f32_weights());
        let mut dyn_b = BlobBuilder::with_capacity(0);
        let s_f32 = pack_linear(&dyn_st, "f32", DType::BF16, None, &mut dyn_b).unwrap();
        let s_q2k = pack_linear(&dyn_st, "q2k", DType::BF16, None, &mut dyn_b).unwrap();
        let s_q3k = pack_linear(&dyn_st, "q3k", DType::BF16, None, &mut dyn_b).unwrap();
        let s_iq4nl = pack_linear(&dyn_st, "iq4nl", DType::BF16, None, &mut dyn_b).unwrap();
        let s_iq4xs = pack_linear(&dyn_st, "iq4xs", DType::BF16, None, &mut dyn_b).unwrap();
        let s_comb = pack_combined_linears(
            &dyn_st,
            &["f32", "q2k", "q3k", "iq4nl", "iq4xs"],
            DType::BF16,
            &mut dyn_b,
        )
        .unwrap();
        assert!(matches!(
            s_f32.encoding,
            LinearEncoding::Dense {
                dtype: DType::F32,
                ..
            }
        ));
        assert!(matches!(s_comb.encoding, LinearEncoding::MixedSiblings { .. }));

        let dyn_blob = dyn_b.finish_vec();
        let dyn_vmm = VmmAllocation::alloc(&be, dyn_blob.len().max(256)).unwrap();
        dyn_vmm
            .copy_from_host_async(0, &dyn_blob, be.compute_stream())
            .unwrap();
        be.sync_compute().unwrap();

        let cases: [(&str, &LinearSpec, &[f32]); 5] = [
            ("f32", &s_f32, &w_gg_f32),
            ("q2k", &s_q2k, &ref_q2k),
            ("q3k", &s_q3k, &ref_q3k),
            ("iq4nl", &s_iq4nl, &ref_iq4nl),
            ("iq4xs", &s_iq4xs, &ref_iq4xs),
        ];

        for &m in &[1usize, 16usize, 32usize] {
            let x_bf: Vec<bf16> = (0..(m * k))
                .map(|i| bf16::from_f32(((i % 23) as f32 - 11.0) * 0.08))
                .collect();
            for (tag, spec, w_ref) in cases {
                let y = run_spec_m(&be, spec, &dyn_vmm, &x_bf, m, k);
                let mut ref_y = vec![0.0f32; m * n];
                for mi in 0..m {
                    for ni in 0..n {
                        let mut acc = 0.0f32;
                        for ki in 0..k {
                            acc += x_bf[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                        }
                        ref_y[mi * n + ni] = acc;
                    }
                }
                let cs = cos_sim(&y, &ref_y);
                assert!(
                    cs > 0.9999,
                    "Dynamic GGUF {tag} M={m} cos={cs} < 0.9999"
                );
            }
            // Verify 5-way MixedSiblings (F32 + Q2_K + Q3_K + IQ4_NL + IQ4_XS):
            let y_all = run_spec_m(&be, &s_comb, &dyn_vmm, &x_bf, m, k);
            let n_tot = 5 * n;
            let mut ref_all = vec![0.0f32; m * n_tot];
            for mi in 0..m {
                for (ci, (_, _, w_ref)) in cases.iter().enumerate() {
                    for ni in 0..n {
                        let mut acc = 0.0f32;
                        for ki in 0..k {
                            acc += x_bf[mi * k + ki].to_f32() * w_ref[ni * k + ki];
                        }
                        ref_all[mi * n_tot + ci * n + ni] = acc;
                    }
                }
            }
            let cs_all = cos_sim(&y_all, &ref_all);
            assert!(
                cs_all > 0.9999,
                "Dynamic GGUF 5-way MixedSiblings M={m} cos={cs_all} < 0.9999"
            );
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}
