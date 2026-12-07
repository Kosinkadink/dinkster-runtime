//! Composable Neural Primitives & Compiler/Runtime Passes (`dinkster-nn`):
//! - `BlobBuilder` & `LinearSpec` (unified dense BF16/FP16/FP32 + INT8 ConvRot + Sibling QKV/GateUp fusion + GPU LoRA merge)
//! - `BlockStreamer` (Hardware-policed hybrid VMM residency + double-buffered async DMA + universal `CUgraph` replay)
//! - `ScheduleHoister` (Hoists schedule-only subgraphs like `adaln_proj` out of the denoising loop)
//! - `SequenceTiler` (Auto-tiles pointwise MLPs along sequence length to cap peak activation VRAM)

pub mod adapter_hooks;
pub mod orchestrator;
pub mod runtime_ext;
pub mod window_plan;

use anyhow::{bail, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, CudaGraph, DType, GpuEvent, PinnedHostBuffer, VmmAllocation};
use dinkster_kernels::{
    dk_bf16_gemv_fused, dk_cast_bf16_to_f32, dk_cast_f16_to_bf16, dk_cast_f16_to_f32,
    dk_cast_f32_to_bf16, dk_dequant_convrot_i8_to_f32, dk_gated_residual_segmented_bf16,
    dk_hadamard_quant_int8_bf16, dk_hadamard_quant_int8_f16, dk_int8_dequant_epilogue_bf16,
    dk_int8_dequant_epilogue_f16, dk_int8_gemv_convrot_fused, dk_rotate_quant_f32_to_i8,
    dk_scaled_residual_f16, dk_set_cutlass_workspace, dk_transpose_to_bf16, dk_transpose_to_f32,
    dk_uniform_gated_residual_bf16, launch_cutlass_int8_dequant,
    launch_cutlass_int8_dequant_residual, launch_quantize_int8_rowwise_convrot64_kernel,
    EpilogueMode, InputAct,
};
use dinkster_safetensors::{deterministic_layer_seed, LoraArchive, LoraPair, QuantSpec, SafetensorsFile};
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
}

#[derive(Debug, Clone)]
pub struct LinearSpec {
    pub out_features: usize,
    pub in_features: usize,
    pub encoding: LinearEncoding,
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
    let w_meta = st.meta(&format!("{prefix}.weight"))?;
    let out_features = w_meta.shape[0];
    let in_features = w_meta.shape[1];
    let bias_key = format!("{prefix}.bias");
    let has_bias = st.contains(&bias_key);
    let (la, merger) = lora;
    let lora_pair = la.get_pair(prefix)?;

    match st.module_quant_spec(prefix)? {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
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
        QuantSpec::Unquantized(_) if compute_dtype == DType::BF16 => {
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
            let mut tmp = BlobBuilder::with_capacity(out_features * in_features * 2 + 4096);
            let mut sp = pack_linear(st, prefix, compute_dtype, Some(lora), &mut tmp)?;
            let bytes = tmp.finish_vec();
            let rel_off = align256(*cur_pos);
            *cur_pos = rel_off + bytes.len();
            merger.upload_small_to_vmm(dst_vmm, block_base_off + rel_off, &bytes)?;
            if let LinearEncoding::Dense { w_off, bias_off, .. } = &mut sp.encoding {
                *w_off += rel_off;
                if let Some(bo) = bias_off {
                    *bo += rel_off;
                }
            }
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
    let w_meta = st.meta(&format!("{prefix}.weight"))?;
    let out_features = w_meta.shape[0];
    let in_features = w_meta.shape[1];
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
            let raw_sc = st.read_f32_vec(&format!("{prefix}.weight_scale"))?;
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
        QuantSpec::Unquantized(_src_dt) => {
            let target_dt = match compute_dtype {
                DType::F32 | DType::F16 | DType::BF16 => compute_dtype,
                _ => DType::BF16,
            };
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
                    let fv = st.read_f32_vec(&format!("{prefix}.weight"))?;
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
        QuantSpec::Float8E4M3 { .. } => {
            // Transcode FP8 weight * weight_scale cleanly to BF16/Int8ConvRot if needed
            let raw_fp8 = st.bytes(&format!("{prefix}.weight"))?;
            let w_scale = st.read_f32_vec(&format!("{prefix}.weight_scale"))?[0];
            let mut bf = Vec::with_capacity(raw_fp8.len());
            for &byte in raw_fp8 {
                bf.push(bf16::from_f32(fp8_e4m3_to_f32(byte) * w_scale));
            }
            let w_off = builder.push_pod(&bf);
            let bias_off = if has_bias {
                Some(builder.push_aligned(&st.read_bf16_bytes(&bias_key)?))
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
    }
}

/// Automatically concatenates sibling Linears (e.g. `[q_proj, k_proj, v_proj]` or `[gate_proj, up_proj]`)
/// into a single fused `LinearSpec` across BOTH `Int8ConvRot` and `Dense` dtypes!
pub fn pack_combined_linears(
    st: &SafetensorsFile,
    prefixes: &[&str],
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    assert!(!prefixes.is_empty());
    let first_spec = st.module_quant_spec(prefixes[0])?;
    let in_features = st.meta(&format!("{}.weight", prefixes[0]))?.shape[1];
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));

    match first_spec {
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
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
                let sc = st.read_f32_vec(&format!("{p}.weight_scale"))?;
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
        _ => {
            let elem_sz = compute_dtype.byte_size();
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
                match compute_dtype {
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
                        match compute_dtype {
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
                    dtype: compute_dtype,
                    w_off,
                    bias_off,
                },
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
    let in_features = st.meta(&format!("{}.weight", prefixes[0]))?.shape[1];
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));

    match first_spec {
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

                let sc = st.read_f32_vec(&format!("{p}.weight_scale"))?;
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
    let w_meta = st.meta(&format!("{prefix}.weight"))?;
    let out_features = w_meta.shape[0];
    let in_features = w_meta.shape[1];
    if in_features % world_size != 0 {
        bail!("TP row shard: `{prefix}` in_features={in_features} not divisible by world_size={world_size}");
    }
    let local_k = in_features / world_size;
    let k_start = rank * local_k;
    let bias_key = format!("{prefix}.bias");
    let has_bias = rank == 0 && st.contains(&bias_key);

    match st.module_quant_spec(prefix)? {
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

fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as f32;
    if exp == 0 {
        sign * (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 15 && (b & 0x07) == 7 {
        0.0
    } else {
        sign * (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    }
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
        LinearEncoding::Int8ConvRot { .. } => {
            backend.prewarm_gemm(m, spec.out_features, spec.in_features, 3, false)
        }
        LinearEncoding::Dense { dtype, bias_off, .. } => {
            backend.prewarm_gemm(m, spec.out_features, spec.in_features, dtype.gemm_code(), bias_off.is_some())
        }
    }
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

            let w_ptr = base_u8.add(*w_off) as *const c_void;
            let b_ptr = bias_off.map(|o| base_u8.add(o) as *const c_void).unwrap_or(std::ptr::null());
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

struct GraphBucket {
    sig: u64,
    last_used: u64,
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
                        backend.launch_graph(&g)?;
                        graph_buckets[b_idx].graphs[block_idx] = Some(g);
                    }
                    Err(_) => {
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

        // 1. Resident blocks `0..num_resident`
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
