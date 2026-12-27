//! Composable Neural Primitives & Compiler/Runtime Passes (`dinkster-nn`):
//! - `BlobBuilder` & `LinearSpec` (unified dense BF16/FP16/FP32 + INT8 ConvRot + Sibling QKV/GateUp fusion + GPU LoRA merge)
//! - `BlockStreamer` (Hardware-policed hybrid VMM residency + double-buffered async DMA + universal `CUgraph` replay)
//! - `ScheduleHoister` (Hoists schedule-only subgraphs like `adaln_proj` out of the denoising loop)
//! - `SequenceTiler` (Auto-tiles pointwise MLPs along sequence length to cap peak activation VRAM)

pub mod adapter_hooks;
pub mod block_graph;
pub mod control_slots;
pub mod exec_ctx;
pub mod orchestrator;
pub mod runtime_ext;
pub mod computed_store;
pub mod shared_host;
pub mod static_lora;
pub mod window_plan;
pub use exec_ctx::ExecutionContext;

use anyhow::{bail, Result};
use dinkster_hal::{
    multigpu::MultiGpuCommClique, ComputeBackend, CudaBackend, CudaGraph, DType, GpuEvent,
    PinnedHostBuffer, VmmAllocation,
};
pub use dinkster_kernels::{
    current_attention_block_index, current_attention_sink_hint, current_attention_step_context,
    current_effective_attention_graph_tag, current_effective_attention_policy,
    current_step_may_use_cudnn, default_attention_policy, prewarm_attention_kernels,
    set_default_attention_policy, AttentionBlockGuard, AttentionOptions, AttentionPrecisionPolicy,
    AttentionSinkHintGuard, AttentionStepContext, AttentionStepGuard,
};
use dinkster_kernels::{
    dk_apply_prequant_or_smooth, dk_bf16_gemv_fused, dk_cast_bf16_to_f32, dk_cast_f16_to_bf16,
    dk_cast_f16_to_f32, dk_cast_f32_to_bf16, dk_copy_2d_strided_bf16, dk_dequant_convrot_i8_to_f32,
    dk_fp8_dequant_tile, dk_fp8_gemv_fused_bf16, dk_fp8_quant_act,
    dk_gated_residual_segmented_bf16, dk_gemv_fused_f32, dk_gguf_dequant_tile,
    dk_gguf_gemv_fused_bf16, dk_gguf_gemv_fused_f32,
    dk_hadamard_quant_int8_bf16, dk_hadamard_quant_int8_f16, dk_int8_dequant_epilogue_bf16,
    dk_int8_dequant_epilogue_f16, dk_int8_gemv_convrot_fused, dk_mgpu_system_barrier,
    dk_mxfp8_dequant_tile, dk_mxfp8_gemv_fused_bf16, dk_nvfp4_dequant_tile, dk_nvfp4_gemm,
    dk_nvfp4_gemv_fused_bf16, dk_nvfp4_quant_act, dk_nvfp4_w4a16_mma_gemm,
    dk_rotate_quant_f32_to_i8, dk_scaled_residual_f16, dk_set_attention_workspace,
    dk_set_cutlass_workspace, dk_svd_residual_m1_bf16, dk_transpose_to_bf16, dk_transpose_to_f32,
    dk_ulysses_scatter_heads_to_seq_p2p_bf16, dk_ulysses_scatter_seq_to_heads_p2p_bf16,
    dk_uniform_gated_residual_bf16, dk_w4a8_gemv_i8act_bf16, dk_w4a8_mma_gemm,
    dk_w4a8_unpack_i8_tile, flash_attn_bf16_checked, flash_attn_bf16_strided_out_checked,
    launch_cutlass_int8_dequant, launch_cutlass_int8_dequant_residual,
    launch_quantize_int8_rowwise_convrot64_kernel, EpilogueMode, InputAct,
};
pub use dinkster_safetensors::read_file_ahead;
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
/// A copy made while a `GpuLoraMerger` holds its lock. Merges are called from thread-pool
/// workers; a parallel copy here would let the worker pick up another block's merge while
/// it waits, and lock the same mutex again.
fn copy_bytes_under_lock(dst: &mut [u8], src: &[u8]) {
    dst.copy_from_slice(src);
}

pub fn par_copy_bytes(dst: &mut [u8], src: &[u8]) {
    par_copy_bytes_of(dst, src, false)
}

/// `par_copy_bytes`. With `reread`, `src` is of a weight file that is read again for these
/// bytes, no copy of them being kept: they come through the system's file cache, which
/// holds them for the next read.
fn par_copy_bytes_of(dst: &mut [u8], src: &[u8], reread: bool) {
    debug_assert_eq!(dst.len(), src.len());
    const CHUNK: usize = 1 << 20;
    // Bytes of a weight file's mapping that are not in memory yet come straight from the
    // disk, and stay out of the file cache, unless they are read from the file again.
    let read = if reread {
        dinkster_safetensors::read_mapped_bytes_cached(dst, src)
    } else {
        dinkster_safetensors::read_mapped_bytes_direct(dst, src)
    };
    if read {
        return;
    }
    if src.len() >= (2 << 20) {
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .for_each(|(d, s)| d.copy_from_slice(s));
    } else {
        dst.copy_from_slice(src);
    }
}

/// Common trait for writing 256-byte aligned weight/parameter slices into either a `Vec<u8>` (`BlobBuilder`)
/// or directly into a pre-allocated page-locked DMA staging slice (`SliceBlobWriter`, zero heap allocs).
pub trait BlobSink {
    /// Reserves `len` bytes at the next aligned offset and returns the offset and the bytes
    /// to fill. A sink that keeps only part of the blob (`WindowBlobSink`) returns an empty
    /// slice for bytes it does not keep; the caller then skips producing them.
    ///
    /// A `SliceBlobWriter` over part of a blob cannot tell that its caller would skip, and
    /// has every reservation made here filled. `push_aligned`, `push_made` and
    /// `push_filled` let it leave unread what it does not keep.
    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]);

    /// The offset the next `alloc_aligned_slice` returns.
    fn next_offset(&self) -> usize;

    /// Says that bytes `start..end` were written for one operation, whose executor announces
    /// them with `weights_in_use` before it reads them. A sink whose blob goes into a weight
    /// arena keeps the ranges; the arena may then hold those bytes off the device until they
    /// are announced.
    fn note_op(&mut self, _start: usize, _end: usize) {}

    /// `note_op` for an operation whose executor can read its weight matrix a few rows at
    /// a time (`weights_at_once`), so that less of it than the whole need fit the device.
    fn note_row_tiled_op(&mut self, start: usize, end: usize) {
        self.note_op(start, end)
    }

    /// Records unique `(out_features, in_features, scratch_flags)` metadata from `pack_linear`
    /// so `WeightArena` and `BlockStreamer` size `kernel_workspace` and `row_tile_scratch`
    /// automatically before a pass or graph capture without manual per-model probing loops.
    fn note_linear_scratch_shape(&mut self, _out_features: u32, _in_features: u32, _flags: u8) {}

    /// The addresses of the file mapping this sink's pack is known to read from
    /// (`SliceBlobWriter::reads_from`); empty for a sink told of none. Bytes pushed from
    /// there (`push_aligned`, `push_joined`) are the file's to such a sink: a pack that
    /// leaves them out does not read them, and a block read again from its file keeps no
    /// host copy of them. Bytes written into a reservation count as produced by the pack,
    /// whatever they are.
    fn file_mapping(&self) -> std::ops::Range<usize> {
        0..0
    }

    fn push_aligned(&mut self, bytes: &[u8]) -> usize {
        let (off, dst) = self.alloc_aligned_slice(bytes.len());
        if !dst.is_empty() {
            par_copy_bytes(dst, bytes);
        }
        off
    }

    fn push_pod<T: bytemuck::Pod>(&mut self, slice: &[T]) -> usize {
        self.push_aligned(bytemuck::cast_slice(slice))
    }

    /// Reserves `len` bytes and, when the sink keeps them, fills them with what `make`
    /// returns, which is `len` bytes. Returns their offset. For bytes that cost a read to
    /// produce.
    fn push_made<B: AsRef<[u8]>>(
        &mut self,
        len: usize,
        make: impl FnOnce() -> anyhow::Result<B>,
    ) -> anyhow::Result<usize> {
        let (off, dst) = self.alloc_aligned_slice(len);
        if !dst.is_empty() {
            dst.copy_from_slice(make()?.as_ref());
        }
        Ok(off)
    }

    /// Reserves `len` bytes for `parts` laid end to end, which fill them, and copies each
    /// part as `push_aligned` would. Returns the offset of the first. For siblings stored
    /// apart in a file and packed as one weight.
    fn push_joined(&mut self, len: usize, parts: &[&[u8]]) -> usize {
        let (off, dst) = self.alloc_aligned_slice(len);
        if !dst.is_empty() {
            copy_joined(dst, 0, len, parts, false);
        }
        off
    }

    /// Reserves `len` bytes and, when the sink keeps them, has `fill` write all of them in
    /// place. Returns their offset. For bytes transformed straight into the blob, which a
    /// sink that keeps only part of it can then leave unread.
    fn push_filled(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> anyhow::Result<()>,
    ) -> anyhow::Result<usize> {
        let (off, dst) = self.alloc_aligned_slice(len);
        if !dst.is_empty() {
            fill(dst)?;
        }
        Ok(off)
    }
}

/// The tensors `keys` as `st` holds them, when `sink` packs from the mapping of `st`
/// (`BlobSink::file_mapping`) and every one of them lies there. A pack pushes such bytes
/// from the file when they are what it packs. None otherwise, and for no keys.
fn in_file_of<'a>(
    sink: &impl BlobSink,
    st: &'a SafetensorsFile,
    keys: &[String],
) -> Result<Option<Vec<&'a [u8]>>> {
    let mapped = st.mapped_addresses();
    if keys.is_empty() || mapped.is_empty() || sink.file_mapping() != mapped {
        return Ok(None);
    }
    let stored = keys.iter().map(|key| st.bytes(key)).collect::<Result<Vec<_>>>()?;
    let lies_there = |raw: &&[u8]| {
        let at = raw.as_ptr() as usize;
        mapped.start <= at && at + raw.len() <= mapped.end
    };
    Ok(stored.iter().all(lies_there).then_some(stored))
}

/// Copies into `dst` the bytes from `at` on of `parts` laid end to end, which are `len`
/// bytes together. `reread` as for `par_copy_bytes_of`.
fn copy_joined(dst: &mut [u8], at: usize, len: usize, parts: &[&[u8]], reread: bool) {
    let end = at + dst.len();
    let mut start = 0usize;
    for part in parts {
        let (from, to) = (start.max(at), (start + part.len()).min(end));
        if from < to {
            par_copy_bytes_of(&mut dst[from - at..to - at], &part[from - start..to - start], reread);
        }
        start += part.len();
    }
    assert_eq!(start, len, "the parts joined in one reservation do not fill it");
}

/// Whether `r` lies within one of `ranges`, which are in address order and neither touch
/// nor overlap.
pub(crate) fn range_is_covered(ranges: &[std::ops::Range<usize>], r: &std::ops::Range<usize>) -> bool {
    if r.start >= r.end {
        return true;
    }
    let at = ranges.partition_point(|have| have.end <= r.start);
    ranges.get(at).is_some_and(|have| have.start <= r.start && r.end <= have.end)
}

/// `r` without what `ranges` hold of its start and of its end. Empty when they hold all
/// of it.
fn range_lacking(ranges: &[std::ops::Range<usize>], mut r: std::ops::Range<usize>) -> std::ops::Range<usize> {
    if r.start >= r.end {
        return r;
    }
    let at = ranges.partition_point(|have| have.end <= r.start);
    if let Some(have) = ranges.get(at).filter(|have| have.start <= r.start) {
        r.start = have.end.min(r.end);
    }
    let at = ranges.partition_point(|have| have.end < r.end);
    if let Some(have) = ranges.get(at).filter(|have| have.start < r.end) {
        r.end = have.start.max(r.start);
    }
    r
}

/// Adds `r` to `ranges`, keeping them in address order with none touching or overlapping.
pub(crate) fn add_range(ranges: &mut Vec<std::ops::Range<usize>>, r: std::ops::Range<usize>) {
    if r.start >= r.end {
        return;
    }
    let first = ranges.partition_point(|have| have.end < r.start);
    let last = ranges.partition_point(|have| have.start <= r.end);
    if first == last {
        ranges.insert(first, r);
        return;
    }
    let merged = r.start.min(ranges[first].start)..r.end.max(ranges[last - 1].end);
    ranges.drain(first + 1..last);
    ranges[first] = merged;
}

/// The part of a blob a `SliceBlobWriter` produces when its buffer holds only bytes
/// `base..base + buf.len()` of the blob and only `want` has to be valid afterwards.
///
/// The unit is one reservation: bytes pushed as they are in the file are copied for just
/// the part that is kept, and bytes that a pack function computes are computed whole or
/// not at all.
struct BlobPart {
    base: usize,
    want: std::ops::Range<usize>,
    /// Ranges of the blob the buffer already holds.
    have: Vec<std::ops::Range<usize>>,
    /// Ranges of the blob this pack wrote into the buffer.
    made: Vec<std::ops::Range<usize>>,
    /// Holds a reservation that does not lie in the buffer while its caller fills it.
    scratch: Vec<u8>,
    /// Bytes of `scratch` counted in `HostRamPool`.
    scratch_charged: usize,
    /// Where the reservation in `scratch` starts in the blob, until what the buffer holds
    /// of it is copied there.
    spilled: Option<usize>,
    /// Bytes the pack function produced that this pack left out: reservations taken with
    /// `alloc_aligned_slice` that held nothing wanted, and what was not kept of bytes
    /// pushed from outside the file the pack reads.
    unasked: usize,
    /// Set for a pack that only lays the blob out (`SliceBlobWriter::for_layout`): what
    /// it leaves unread and unmade, while what the pack function produces all the same is
    /// kept in the buffer.
    left: Option<LeftOut>,
}

/// What a pack that only laid its blob out left of it. With the bytes the pack function
/// produced unasked, these are the whole blob.
#[derive(Default)]
pub(crate) struct LeftOut {
    /// Ranges of the blob pushed straight from the file the pack reads, each with where
    /// it starts in the file.
    pub(crate) in_file: Vec<(std::ops::Range<usize>, usize)>,
    /// Reservations whose bytes the pack function makes only when they are wanted.
    pub(crate) unmade: Vec<std::ops::Range<usize>>,
}

impl BlobPart {
    /// Makes `scratch` `len` zeroed bytes.
    fn size_scratch(&mut self, len: usize) {
        self.scratch.clear();
        self.scratch.resize(len, 0);
        let grown = self.scratch.capacity().saturating_sub(self.scratch_charged);
        dinkster_hal::HostRamPool::global().note_alloc(grown);
        self.scratch_charged += grown;
    }
}

impl Drop for BlobPart {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(self.scratch_charged);
    }
}

/// What a pack over part of a blob did, from `SliceBlobWriter::finish_part`.
pub(crate) struct PartPacked {
    /// The length of the whole blob.
    pub(crate) len: usize,
    /// The ranges of the blob written into the buffer.
    pub(crate) wrote: Vec<std::ops::Range<usize>>,
    /// Bytes the pack function produced that this pack left out: it reserved them with
    /// `alloc_aligned_slice`, which cannot skip them, or made them before it pushed them.
    /// Each further pack of another part of the same blob produces them again.
    pub(crate) unasked: usize,
    /// What the pack reserved.
    pub(crate) trace: PackTrace,
    /// What a pack started with `for_layout` left unread and unmade; empty otherwise.
    pub(crate) left: LeftOut,
}

/// What a pack reserved in its blob, and which of those bytes it pushed straight from a
/// file that is read again instead of being copied to stay. With the bytes it produced,
/// this packs the blob again without the pack function. Empty for a pack of anything
/// else (`SliceBlobWriter::reads_from`), which records nothing.
#[derive(Default)]
pub(crate) struct PackTrace {
    /// Every reservation, in order.
    pub(crate) reserved: Vec<std::ops::Range<usize>>,
    /// The ranges of the blob that are in the file as they are in the blob, in order, each
    /// with the file offset of its first byte.
    pub(crate) in_file: Vec<(std::ops::Range<usize>, usize)>,
    /// The system's cache of that file, which need not hold what a host copy of the
    /// blob holds to stay.
    pub(crate) file: dinkster_safetensors::FileCachePages,
}

impl PackTrace {
    /// Each reservation, in order, as the parts that fill it: a range of the blob, with
    /// its file offset when the file holds it and nothing when the pack produced it.
    pub(crate) fn parts(&self) -> Vec<Vec<(std::ops::Range<usize>, Option<usize>)>> {
        let mut in_file = self.in_file.iter().peekable();
        self.reserved
            .iter()
            .map(|reserved| {
                let mut parts = Vec::new();
                let mut at = reserved.start;
                while let Some((r, file_off)) =
                    in_file.next_if(|(r, _)| reserved.start <= r.start && r.end <= reserved.end)
                {
                    if at < r.start {
                        parts.push((at..r.start, None));
                    }
                    parts.push((r.clone(), Some(*file_off)));
                    at = r.end;
                }
                if at < reserved.end {
                    parts.push((at..reserved.end, None));
                }
                parts
            })
            .collect()
    }

    /// The ranges of the blob the pack produced, in order.
    pub(crate) fn produced(&self) -> Vec<std::ops::Range<usize>> {
        let parts = self.parts().into_iter().flatten();
        parts.filter(|(_, file_off)| file_off.is_none()).map(|(r, _)| r).collect()
    }
}

/// Lays a blob out as `BlobBuilder` does and keeps only its bytes from `start` on, as many as
/// `window` holds. Packing code run against one writes a part of a blob that is never held
/// whole, and with an empty window measures the blob. A window starts and ends where an
/// allocation does.
pub struct WindowBlobSink<'a> {
    window: &'a mut [u8],
    start: usize,
    pos: usize,
}

impl<'a> WindowBlobSink<'a> {
    pub fn new(window: &'a mut [u8], start: usize) -> Self {
        Self {
            window,
            start,
            pos: 0,
        }
    }

    /// A sink that keeps nothing.
    pub fn measure() -> Self {
        Self::new(&mut [], 0)
    }

    /// Bytes laid out so far.
    pub fn len(&self) -> usize {
        self.pos
    }

    pub fn is_empty(&self) -> bool {
        self.pos == 0
    }
}

impl BlobSink for WindowBlobSink<'_> {
    fn next_offset(&self) -> usize {
        self.pos.next_multiple_of(256)
    }

    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]) {
        let off = self.next_offset();
        self.pos = off + len;
        let end = self.start + self.window.len();
        if off >= end || off + len <= self.start {
            return (off, &mut []);
        }
        assert!(
            off >= self.start && off + len <= end,
            "blob allocation {off}..{} crosses the window {}..{end}",
            off + len,
            self.start
        );
        (
            off,
            &mut self.window[off - self.start..off - self.start + len],
        )
    }
}

/// Zero-allocation writer over a borrowed `&mut [u8]` slice (e.g. a `PinnedHostBuffer` slot).
pub struct SliceBlobWriter<'a> {
    buf: &'a mut [u8],
    pos: usize,
    sent: usize,
    ready: Option<std::sync::mpsc::Sender<&'a [u8]>>,
    /// Start, end, and whether the executor reads the weight in row tiles.
    ops: Vec<(usize, usize, bool)>,
    /// Deduplicated `(out_features, in_features, flags)` shapes packed into this block.
    linear_shapes: Vec<(u32, u32, u8)>,
    /// Set when `buf` holds only part of the blob.
    part: Option<BlobPart>,
    /// Addresses of the mapping the pack reads from. Bytes pushed from it are in the file
    /// as they are in the blob, and a partial pack reads them only where it copies them;
    /// bytes pushed from anywhere else were produced for the push.
    mapped: std::ops::Range<usize>,
    /// The file is one whose bytes are read from it again instead of being kept: what is
    /// pushed from it is recorded as the file's.
    read_again: bool,
    /// No host copy stays of what this pack pushes from the file, which is read again
    /// for it: those bytes are read through the system's file cache.
    reread: bool,
    trace: PackTrace,
}

impl<'a> SliceBlobWriter<'a> {
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            pos: 0,
            sent: 0,
            ready: None,
            ops: Vec::new(),
            linear_shapes: Vec::new(),
            part: None,
            mapped: 0..0,
            read_again: false,
            reread: false,
            trace: PackTrace::default(),
        }
    }

    /// A writer over `buf`, which holds bytes `base..base + buf.len()` of the blob and has
    /// the ranges `have` of it already. A pack function run against it lays out the whole
    /// blob and produces the bytes of `want` that `have` lacks: what it pushes straight
    /// from a file is read for those bytes only, and a reservation it computes is computed
    /// when it holds any of them. `want` lies in the buffer. End with `finish_part`.
    pub(crate) fn for_part(
        buf: &'a mut [u8],
        base: usize,
        want: std::ops::Range<usize>,
        have: Vec<std::ops::Range<usize>>,
    ) -> Self {
        assert!(
            want.start >= want.end || (base <= want.start && want.end <= base + buf.len()),
            "bytes {want:?} of a blob are wanted in a buffer that holds {base}..{}",
            base + buf.len()
        );
        let mut writer = Self::new(buf);
        writer.part = Some(BlobPart {
            base,
            want,
            have,
            made: Vec::new(),
            scratch: Vec::new(),
            scratch_charged: 0,
            spilled: None,
            unasked: 0,
            left: None,
        });
        writer
    }

    /// A writer over `buf`, which can hold the whole blob, for a pack of which nothing is
    /// wanted yet. The pack function lays the blob out: what it pushes straight from a
    /// file is not read, and a reservation it computes when asked is not computed. Bytes
    /// it produces all the same, by filling a reservation itself or by making them before
    /// it pushes them, are kept in `buf`, so that a blob wanted whole after all is
    /// completed from what `finish_part` reports as left without producing them again.
    pub(crate) fn for_layout(buf: &'a mut [u8]) -> Self {
        let mut writer = Self::for_part(buf, 0, 0..0, Vec::new());
        writer.part.as_mut().unwrap().left = Some(LeftOut::default());
        writer
    }

    /// Says that the pack function reads from a file mapped at the addresses `mapped`, so
    /// that what it pushes from there costs nothing where a partial pack leaves it out.
    /// With `read_again`, the file is one to read again instead of keeping its bytes on
    /// the host (`shared_host::is_read_again`), and what is pushed from it is recorded as
    /// the file's.
    pub(crate) fn reads_from(&mut self, mapped: std::ops::Range<usize>, read_again: bool) {
        if read_again {
            self.trace.file = dinkster_safetensors::FileCachePages::at(mapped.start);
        }
        self.mapped = mapped;
        self.read_again = read_again;
    }

    /// Says whether the block this pack fills stays in its file, no host copy of it being
    /// kept: the file is then read again for what the pack pushes from it, and the pack
    /// reads those bytes through the system's file cache, which holds them for the next
    /// read. Bytes of a block whose host copy stays are read past the cache, which would
    /// hold them a second time.
    pub(crate) fn stays_in_file(&mut self, stays: bool) {
        self.reread = stays;
    }

    /// Ends a pack started with `for_part`.
    pub(crate) fn finish_part(mut self) -> PartPacked {
        self.part_settle();
        let len = self.len();
        self.part_zero(self.pos..len);
        let mut part = self.part.take().expect("finish_part ends a pack started with for_part");
        PartPacked {
            len,
            wrote: std::mem::take(&mut part.made),
            unasked: part.unasked,
            trace: self.take_trace(),
            left: part.left.take().unwrap_or_default(),
        }
    }

    /// What the pack has reserved so far.
    pub(crate) fn take_trace(&mut self) -> PackTrace {
        std::mem::take(&mut self.trace)
    }

    /// The file offset of `bytes` when they lie in the file the pack reads. Bytes that do
    /// not were produced for the push that passes them.
    fn file_offset(&self, bytes: &[u8]) -> Option<usize> {
        let at = bytes.as_ptr() as usize;
        (!bytes.is_empty() && self.mapped.start <= at && at + bytes.len() <= self.mapped.end)
            .then(|| at - self.mapped.start)
    }

    /// Records a reservation of `len` bytes at blob offset `off`. Only a pack of a file
    /// that is read again is laid out a second time from what it reserved; no other pack
    /// records anything.
    fn note_reserved(&mut self, off: usize, len: usize) {
        if self.read_again {
            self.trace.reserved.push(off..off + len);
        }
    }

    /// Records which of `parts`, laid end to end from blob offset `off`, are in the file.
    /// Returns whether any was produced instead.
    fn note_pushed(&mut self, off: usize, parts: &[&[u8]]) -> bool {
        let (mut at, mut produced) = (off, false);
        for bytes in parts {
            match self.file_offset(bytes) {
                Some(file_off) if self.read_again => {
                    self.trace.in_file.push((at..at + bytes.len(), file_off))
                }
                Some(_) => {}
                None => produced |= !bytes.is_empty(),
            }
            at += bytes.len();
        }
        produced
    }

    /// The bytes of blob range `r` that the buffer of a partial pack holds.
    fn part_held(&self, r: &std::ops::Range<usize>) -> Option<std::ops::Range<usize>> {
        let base = self.part.as_ref()?.base;
        let held = r.start.max(base)..r.end.min(base + self.buf.len());
        (held.start < held.end).then_some(held)
    }

    /// Zeroes what the buffer holds of the padding `r`.
    fn part_zero(&mut self, r: std::ops::Range<usize>) {
        if let Some(held) = self.part_held(&r) {
            let part = self.part.as_mut().unwrap();
            self.buf[held.start - part.base..held.end - part.base].fill(0);
            add_range(&mut part.made, held);
        }
    }

    /// Copies what the buffer holds of blob range `r` out of `src`, whose first byte is
    /// byte `off` of the blob.
    fn part_copy(&mut self, off: usize, src: &[u8], r: std::ops::Range<usize>) {
        if let Some(held) = self.part_held(&r) {
            let reread = self.reread;
            let part = self.part.as_mut().unwrap();
            par_copy_bytes_of(
                &mut self.buf[held.start - part.base..held.end - part.base],
                &src[held.start - off..held.end - off],
                reread,
            );
            add_range(&mut part.made, held);
        }
    }

    /// For a pack that only lays the blob out: records which of `parts`, laid end to end
    /// from blob offset `off`, stay in the file, and keeps the others, which were made
    /// for the push.
    fn part_leave(&mut self, off: usize, parts: &[&[u8]]) {
        if self.part.as_ref().is_none_or(|part| part.left.is_none()) {
            return;
        }
        let mut at = off;
        for bytes in parts {
            let r = at..at + bytes.len();
            match self.file_offset(bytes) {
                Some(file_off) => {
                    let left = self.part.as_mut().unwrap().left.as_mut().unwrap();
                    left.in_file.push((r, file_off));
                }
                None => self.part_copy(at, bytes, r),
            }
            at += bytes.len();
        }
    }

    /// For a pack that only lays the blob out: records a reservation of `len` bytes at
    /// blob offset `off` that was not made.
    fn part_unmade(&mut self, off: usize, len: usize) {
        if let Some(left) = self.part.as_mut().and_then(|part| part.left.as_mut()) {
            if len > 0 {
                left.unmade.push(off..off + len);
            }
        }
    }

    /// Moves the buffer's share of the reservation its caller filled in `scratch`.
    fn part_settle(&mut self) {
        let Some(part) = self.part.as_mut() else {
            return;
        };
        let Some(off) = part.spilled.take() else {
            return;
        };
        let scratch = std::mem::take(&mut part.scratch);
        self.part_copy(off, &scratch, off..off + scratch.len());
        self.part.as_mut().unwrap().scratch = scratch;
    }

    /// Lays out the next `len` bytes of a partial pack. Returns their offset and, when
    /// some of them are wanted and not yet held, which.
    fn part_advance(&mut self, len: usize) -> (usize, Option<std::ops::Range<usize>>) {
        self.part_settle();
        let off = self.len();
        self.part_zero(self.pos..off);
        self.pos = off + len;
        self.note_reserved(off, len);
        let part = self.part.as_ref().unwrap();
        let need = off.max(part.want.start)..(off + len).min(part.want.end);
        let need = range_lacking(&part.have, need);
        (off, (need.start < need.end).then_some(need))
    }

    /// Where blob bytes `off..off + len` lie in the buffer of a partial pack, when all of
    /// them do.
    fn part_in_place(&self, off: usize, len: usize) -> Option<std::ops::Range<usize>> {
        let base = self.part.as_ref()?.base;
        (base <= off && off + len <= base + self.buf.len()).then(|| off - base..off - base + len)
    }

    fn publish(&mut self) {
        if let Some(ready) = &self.ready {
            let (done, rest) = std::mem::take(&mut self.buf).split_at_mut(self.pos - self.sent);
            self.buf = rest;
            self.sent = self.pos;
            let _ = ready.send(done);
        }
    }

    /// The ranges `note_op` was given.
    pub(crate) fn take_ops(&mut self) -> Vec<(usize, usize, bool)> {
        std::mem::take(&mut self.ops)
    }

    pub(crate) fn take_linear_shapes(&mut self) -> Vec<(u32, u32, u8)> {
        std::mem::take(&mut self.linear_shapes)
    }

    pub fn len(&self) -> usize {
        let pad = (256 - (self.pos % 256)) % 256;
        self.pos + pad
    }
}

impl<'a> BlobSink for SliceBlobWriter<'a> {
    fn next_offset(&self) -> usize {
        self.len()
    }

    fn note_op(&mut self, start: usize, end: usize) {
        if start < end {
            self.ops.push((start, end, false));
        }
    }

    fn note_row_tiled_op(&mut self, start: usize, end: usize) {
        if start < end {
            self.ops.push((start, end, true));
        }
    }

    fn note_linear_scratch_shape(&mut self, out_features: u32, in_features: u32, flags: u8) {
        if flags == 0 {
            return;
        }
        let key = (out_features, in_features, flags);
        if !self.linear_shapes.contains(&key) {
            self.linear_shapes.push(key);
        }
    }

    fn file_mapping(&self) -> std::ops::Range<usize> {
        self.mapped.clone()
    }

    fn push_aligned(&mut self, bytes: &[u8]) -> usize {
        if self.part.is_none() {
            let reread = self.reread;
            let (off, dst) = self.alloc_aligned_slice(bytes.len());
            if !dst.is_empty() {
                par_copy_bytes_of(dst, bytes, reread);
            }
            self.note_pushed(off, &[bytes]);
            return off;
        }
        let (off, need) = self.part_advance(bytes.len());
        let kept = need.as_ref().map_or(0, |need| need.len());
        if let Some(need) = need {
            self.part_copy(off, bytes, need);
        }
        if self.note_pushed(off, &[bytes]) {
            self.part.as_mut().unwrap().unasked += bytes.len() - kept;
        }
        self.part_leave(off, &[bytes]);
        off
    }

    fn push_joined(&mut self, len: usize, parts: &[&[u8]]) -> usize {
        if self.part.is_none() {
            let reread = self.reread;
            let (off, dst) = self.alloc_aligned_slice(len);
            if !dst.is_empty() {
                copy_joined(dst, 0, len, parts, reread);
            }
            self.note_pushed(off, parts);
            return off;
        }
        let (off, need) = self.part_advance(len);
        let kept = need.as_ref().map_or(0, |need| need.len());
        if let Some(held) = need.and_then(|need| self.part_held(&need)) {
            let reread = self.reread;
            let part = self.part.as_mut().unwrap();
            copy_joined(
                &mut self.buf[held.start - part.base..held.end - part.base],
                held.start - off,
                len,
                parts,
                reread,
            );
            add_range(&mut part.made, held);
        }
        if self.note_pushed(off, parts) {
            self.part.as_mut().unwrap().unasked += len - kept;
        }
        self.part_leave(off, parts);
        off
    }

    fn push_made<B: AsRef<[u8]>>(
        &mut self,
        len: usize,
        make: impl FnOnce() -> Result<B>,
    ) -> Result<usize> {
        if self.part.is_none() {
            let (off, dst) = self.alloc_aligned_slice(len);
            if !dst.is_empty() {
                dst.copy_from_slice(make()?.as_ref());
            }
            return Ok(off);
        }
        let (off, need) = self.part_advance(len);
        if need.is_some() {
            let made = make()?;
            let made = made.as_ref();
            if made.len() != len {
                bail!("{} bytes were made for a reservation of {len}", made.len());
            }
            self.part_copy(off, made, off..off + len);
        } else {
            self.part_unmade(off, len);
        }
        Ok(off)
    }

    fn push_filled(
        &mut self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<usize> {
        if self.part.is_none() {
            let (off, dst) = self.alloc_aligned_slice(len);
            if !dst.is_empty() {
                fill(dst)?;
            }
            return Ok(off);
        }
        let (off, need) = self.part_advance(len);
        if need.is_none() {
            self.part_unmade(off, len);
            return Ok(off);
        }
        if let Some(at) = self.part_in_place(off, len) {
            fill(&mut self.buf[at])?;
            add_range(&mut self.part.as_mut().unwrap().made, off..off + len);
        } else {
            let part = self.part.as_mut().unwrap();
            part.size_scratch(len);
            let mut scratch = std::mem::take(&mut part.scratch);
            let filled = fill(&mut scratch);
            if filled.is_ok() {
                self.part_copy(off, &scratch, off..off + len);
            }
            self.part.as_mut().unwrap().scratch = scratch;
            filled?;
        }
        Ok(off)
    }

    fn alloc_aligned_slice(&mut self, len: usize) -> (usize, &mut [u8]) {
        if self.part.is_some() {
            // The caller writes every byte it reserves here, so all of them get memory.
            let (off, need) = self.part_advance(len);
            if need.is_none() {
                self.part.as_mut().unwrap().unasked += len;
            }
            if let Some(at) = self.part_in_place(off, len) {
                add_range(&mut self.part.as_mut().unwrap().made, off..off + len);
                return (off, &mut self.buf[at]);
            }
            let part = self.part.as_mut().unwrap();
            part.size_scratch(len);
            part.spilled = Some(off);
            return (off, &mut part.scratch);
        }
        let pad = (256 - (self.pos % 256)) % 256;
        if pad > 0 {
            self.buf[self.pos - self.sent..self.pos - self.sent + pad].fill(0);
            self.pos += pad;
        }
        // The previous tensor's mutable borrow ends at the next allocation.
        if self.ready.is_some() && self.pos - self.sent >= 32 << 20 {
            self.publish();
        }
        let off = self.pos;
        assert!(
            off + len <= self.sent + self.buf.len(),
            "SliceBlobWriter overflow: {} > {}",
            off + len,
            self.sent + self.buf.len()
        );
        self.pos += len;
        self.note_reserved(off, len);
        (off, &mut self.buf[off - self.sent..self.pos - self.sent])
    }
}

/// The device thread drains immutable prefixes while the packer fills the rest of
/// the same granted block. Returns the blob's length and what the pack reserved.
fn pack_and_upload(
    buf: &mut [u8],
    pack: impl FnOnce(&mut SliceBlobWriter<'_>) -> Result<()> + Send,
    mut upload: impl FnMut(&[u8]) -> Result<()>,
) -> Result<(usize, PackTrace)> {
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::channel();
        let producer = scope.spawn(move || {
            let mut writer = SliceBlobWriter::new(buf);
            writer.ready = Some(tx);
            pack(&mut writer)?;
            let len = writer.len();
            writer.pos = len;
            if len > writer.sent {
                writer.publish();
            }
            Ok((len, writer.take_trace()))
        });
        for bytes in rx {
            upload(bytes)?;
        }
        producer.join().map_err(|_| anyhow::anyhow!("weight packer panicked"))?
    })
}

#[test]
fn upload_can_start_before_the_next_tensor_is_filled() -> Result<()> {
    let boundary = 32 << 20;
    let mut buf = vec![0; boundary + 512];
    let base = buf.as_ptr() as usize;
    let (tx, rx) = std::sync::mpsc::channel();
    let mut at = 0;
    let (len, _) = pack_and_upload(
        &mut buf,
        move |writer| {
            writer.alloc_aligned_slice(boundary - 1).1.fill(7);
            let (off, tail) = writer.alloc_aligned_slice(3);
            assert_eq!(off, boundary);
            rx.recv_timeout(std::time::Duration::from_secs(5))?;
            tail.copy_from_slice(&[1, 2, 3]);
            Ok(())
        },
        |bytes| {
            assert_eq!(bytes.as_ptr() as usize, base + at);
            if at == 0 {
                assert_eq!(bytes.len(), boundary);
                assert_eq!(&bytes[boundary - 2..], &[7, 0]);
                tx.send(())?;
            } else {
                assert_eq!(&bytes[..3], &[1, 2, 3]);
            }
            at += bytes.len();
            Ok(())
        },
    )?;
    assert_eq!(len, boundary + 256);
    assert_eq!(at, len);
    Ok(())
}

/// A pack run for part of a blob leaves that part as a whole pack would, at reservation
/// edges, inside reservations and inside padding, whether its buffer holds the whole blob
/// or only that part. It copies file bytes for the part alone, computes a reservation
/// only when the part holds some of it, and reports every byte it wrote.
#[test]
fn a_partial_pack_matches_a_whole_one_and_produces_only_what_its_range_holds() -> Result<()> {
    use std::cell::Cell;

    // A pack of part of a blob counts its scratch in the process's host pool, which other
    // tests measure.
    let _device = dinkster_hal::device_test_guard();
    let bytes = |len: usize, salt: u8| -> Vec<u8> {
        (0..len).map(|j| ((j * 7 + j / 251) as u8 ^ salt) | 1).collect()
    };
    // Reservations of every kind, none a multiple of the alignment long. `file` stands
    // for a mapping; `read` is pushed from outside it, as a tensor converted first is.
    let file = [bytes(1000, 0x11), bytes(200, 0x33), bytes(333, 0x66)].concat();
    let mapped = file.as_ptr() as usize..file.as_ptr() as usize + file.len();
    let (file_a, joined) = (&file[..1000], [&file[1000..1200], &file[1200..1200], &file[1200..]]);
    let (made, filled, direct, read) =
        (bytes(700, 0x22), bytes(900, 0x44), bytes(300, 0x88), bytes(500, 0x55));
    let (made_at, filled_at) = (1024..1724, 1792..2692);
    let (makes, fills) = (Cell::new(0), Cell::new(0));
    let pack = |sw: &mut SliceBlobWriter<'_>| -> Result<()> {
        assert_eq!(sw.push_aligned(file_a), 0);
        let off = sw.push_made(made.len(), || {
            makes.set(makes.get() + 1);
            Ok(made.clone())
        })?;
        assert_eq!(off, made_at.start);
        let off = sw.push_filled(filled.len(), |dst| {
            fills.set(fills.get() + 1);
            dst.copy_from_slice(&filled);
            Ok(())
        })?;
        assert_eq!(off, filled_at.start);
        sw.alloc_aligned_slice(direct.len()).1.copy_from_slice(&direct);
        assert_eq!(sw.push_aligned(&read), 3328);
        assert_eq!(sw.push_joined(533, &joined), 3840);
        Ok(())
    };
    let mut whole = vec![0u8; 4608];
    let mut sw = SliceBlobWriter::new(&mut whole);
    pack(&mut sw)?;
    let whole_len = sw.len();
    drop(sw);
    assert_eq!(whole_len, whole.len());
    let file_ranges = [0..1000, 3328..3828, 3840..4373];

    let mut cuts = vec![0, 1, whole.len() - 1, whole.len()];
    for edge in [1000, 1024, 1724, 1792, 2692, 2816, 3116, 3328, 3828, 3840, 4040, 4373] {
        cuts.extend([edge - 1, edge, edge + 1]);
    }
    cuts.sort_unstable();
    const STALE: u8 = 0;
    for (n, &from) in cuts.iter().enumerate() {
        for &to in &cuts[n + 1..] {
            let overlaps = |r: &std::ops::Range<usize>| r.start < to && from < r.end;
            for base in [0, from] {
                let mut buf = vec![STALE; if base == 0 { whole.len() } else { to - from }];
                makes.set(0);
                fills.set(0);
                let mut sw = SliceBlobWriter::for_part(&mut buf, base, from..to, Vec::new());
                sw.reads_from(mapped.clone(), false);
                pack(&mut sw)?;
                let PartPacked { len, wrote, unasked, .. } = sw.finish_part();
                let case = format!("bytes {from}..{to} in a buffer that starts at {base}");
                assert_eq!(len, whole.len(), "{case}");
                assert!(range_is_covered(&wrote, &(from..to)), "{case}: wrote {wrote:?}");
                assert_eq!(buf[from - base..to - base], whole[from..to], "{case}");
                assert_eq!(makes.get(), overlaps(&made_at) as usize, "{case}");
                assert_eq!(fills.get(), overlaps(&filled_at) as usize, "{case}");
                // What nobody asked for and was produced all the same: the reservation
                // filled directly when none of it is wanted, and what is left out of `read`.
                let direct_unasked = if overlaps(&(2816..3116)) { 0 } else { direct.len() };
                let read_kept = to.min(3828).saturating_sub(from.max(3328));
                assert_eq!(unasked, direct_unasked + read.len() - read_kept, "{case}");
                // Every source byte is odd, so a byte still even was not written.
                for at in base..base + buf.len() {
                    let reported = wrote.iter().any(|r| r.contains(&at));
                    let file_byte = file_ranges.iter().any(|r| r.contains(&at));
                    if !reported || (file_byte && !(from..to).contains(&at)) {
                        assert_eq!(buf[at - base], STALE, "{case}: byte {at}");
                    }
                }
            }
        }
    }

    // A second pack into the same buffer adds what the first left out, once.
    for &cut in &cuts[1..cuts.len() - 1] {
        let mut buf = vec![STALE; whole.len()];
        makes.set(0);
        fills.set(0);
        let mut sw = SliceBlobWriter::for_part(&mut buf, 0, 0..cut, Vec::new());
        pack(&mut sw)?;
        let mut held = sw.finish_part().wrote;
        let mut sw = SliceBlobWriter::for_part(&mut buf, 0, cut..whole.len(), held.clone());
        pack(&mut sw)?;
        for r in sw.finish_part().wrote {
            add_range(&mut held, r);
        }
        assert_eq!(held, [0..whole.len()], "split at {cut}");
        assert_eq!(buf, whole, "split at {cut}");
        assert_eq!((makes.get(), fills.get()), (1, 1), "split at {cut}");
    }

    // A pack that only lays the blob out reads nothing from the file and makes nothing
    // that is made when asked. It keeps what the pack function produced all the same and
    // says what it left, from which the blob is completed without producing that again.
    let mut buf = vec![STALE; whole.len()];
    makes.set(0);
    fills.set(0);
    let mut sw = SliceBlobWriter::for_layout(&mut buf);
    sw.reads_from(mapped.clone(), false);
    pack(&mut sw)?;
    let PartPacked { len, wrote, unasked, left, .. } = sw.finish_part();
    assert_eq!(len, whole.len());
    assert_eq!((makes.get(), fills.get()), (0, 0));
    assert_eq!(unasked, direct.len() + read.len());
    assert_eq!(left.in_file, [(0..1000, 0), (3840..4040, 1000), (4040..4373, 1200)]);
    assert_eq!(left.unmade, [made_at.clone(), filled_at.clone()]);
    for produced in [2816..3116, 3328..3828] {
        assert!(range_is_covered(&wrote, &produced), "wrote {wrote:?}");
        assert_eq!(buf[produced.clone()], whole[produced]);
    }
    for (r, _) in &left.in_file {
        assert!(buf[r.clone()].iter().all(|&b| b == STALE), "bytes {r:?} were read");
    }
    let mut held = wrote;
    for (r, file_off) in &left.in_file {
        buf[r.clone()].copy_from_slice(&file[*file_off..*file_off + r.len()]);
        add_range(&mut held, r.clone());
    }
    let mut sw = SliceBlobWriter::for_part(&mut buf, 0, 0..len, held.clone());
    sw.reads_from(mapped.clone(), false);
    pack(&mut sw)?;
    for r in sw.finish_part().wrote {
        add_range(&mut held, r);
    }
    assert_eq!(held, [0..whole.len()]);
    assert_eq!(buf, whole);
    assert_eq!((makes.get(), fills.get()), (1, 1));
    Ok(())
}

/// The linear packers pack any part of a block as they pack the whole of it, and leave
/// what a part does not hold unproduced, for every weight format with siblings packed as
/// one weight and for a layer packed alone.
#[test]
fn linear_packers_pack_a_part_of_a_block_without_producing_the_rest() -> Result<()> {
    use dinkster_safetensors::{write_raw_safetensors, RawSafetensorEntry};

    // A partial pack counts its scratch in the host pool, whose totals other tests read.
    let _device = dinkster_hal::device_test_guard();

    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut noise = |n: usize| -> Vec<u8> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (seed >> 33) as u8
            })
            .collect()
    };
    let floats = |n: usize, first: f32| -> Vec<u8> {
        (0..n).flat_map(|j| (first + j as f32 / 1024.0).to_le_bytes()).collect()
    };
    let k = 256usize;
    // Tensors of one layer with `o` outputs, by suffix, for each format.
    type Layer = Vec<(&'static str, &'static str, Vec<usize>, Vec<u8>)>;
    let mut layers: Vec<(&str, Vec<Layer>)> = Vec::new();
    let outs = [128usize, 128, 256];
    let mut add = |name: &'static str, make: &mut dyn FnMut(usize) -> Layer| {
        layers.push((name, outs.iter().map(|&o| make(o)).collect()));
    };
    add("int8", &mut |o| vec![
        ("weight", "I8", vec![o, k], noise(o * k)),
        ("weight_scale", "F32", vec![o, 1], floats(o, 0.0625)),
        ("bias", "BF16", vec![o], noise(o * 2)),
    ]);
    add("fp8", &mut |o| vec![
        ("weight", "F8_E4M3", vec![o, k], noise(o * k)),
        ("weight_scale", "F32", vec![o, 1], floats(o, 0.125)),
        ("bias", "BF16", vec![o], noise(o * 2)),
    ]);
    add("mxfp8", &mut |o| vec![
        ("weight", "F8_E4M3", vec![o, k], noise(o * k)),
        ("weight_scale", "U8", vec![o / 128 * 2, 512], noise(o / 128 * 2 * 512)),
    ]);
    add("nvfp4", &mut |o| vec![
        ("weight", "U8", vec![o, k / 2], noise(o * k / 2)),
        ("weight_scale", "U8", vec![o / 128 * 4 * 512], noise(o / 128 * 4 * 512)),
        ("weight_scale_2", "F32", vec![1], floats(1, 0.5)),
        ("bias", "BF16", vec![o], noise(o * 2)),
    ]);
    add("w4a8", &mut |o| vec![
        ("weight", "U8", vec![o, k / 2], noise(o * k / 2)),
        ("weight_s_rel", "U8", vec![o, k / 16], noise(o * k / 16)),
        ("weight_s_channel", "F32", vec![o], floats(o, 0.25)),
    ]);
    for (name, bits) in [("w6a8", 6), ("w3a8", 3), ("w5a8", 5)] {
        add(name, &mut |o| {
            let cfg = format!(r#"{{"format":"{name}_int8","group_size":32,"convrot":true}}"#);
            let width = 512 * bits / 8;
            let mut layer = vec![
                ("comfy_quant", "U8", vec![cfg.len()], cfg.into_bytes()),
                ("weight", "I8", vec![o, width], noise(o * width)),
                ("weight_s_rel", "F8_E4M3", vec![o, 16], noise(o * 16)),
                ("weight_s_channel", "F32", vec![o], floats(o, 0.25)),
                ("bias", "F32", vec![o], floats(o, -0.75)),
            ];
            if bits == 3 {
                layer.push(("weight_codebook", "F32", vec![8], floats(8, -0.5)));
            }
            layer
        });
    }
    add("bf16", &mut |o| vec![
        ("weight", "BF16", vec![o, k], noise(o * k * 2)),
        ("bias", "BF16", vec![o], noise(o * 2)),
    ]);
    // Weights that are converted to be packed as BF16 or as F16, and siblings of which
    // one is.
    let halves = |n: usize, first: f32| -> Vec<u8> {
        (0..n).flat_map(|j| half::f16::from_f32(first + j as f32 / 1024.0).to_le_bytes()).collect()
    };
    add("f32", &mut |o| vec![
        ("weight", "F32", vec![o, k], floats(o * k, -7.25)),
        ("bias", "F32", vec![o], floats(o, 0.75)),
    ]);
    add("f16", &mut |o| vec![
        ("weight", "F16", vec![o, k], halves(o * k, -3.5)),
        ("bias", "F16", vec![o], halves(o, 0.375)),
    ]);
    let mut sibling = 0;
    add("bf16 with an f16 sibling", &mut |o| {
        sibling += 1;
        if sibling == 2 {
            vec![("weight", "F16", vec![o, k], halves(o * k, 1.5))]
        } else {
            vec![("weight", "BF16", vec![o, k], noise(o * k * 2))]
        }
    });
    // A weight as the BF16 or F16 it is packed as, converted without the packers.
    let converted = |to: DType, dtype: &str, data: &[u8]| -> Vec<u8> {
        let values: Vec<f32> = match dtype {
            "BF16" => data.chunks_exact(2).map(|c| bf16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            "F16" => data.chunks_exact(2).map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32()).collect(),
            "F32" => data.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            other => unreachable!("{other} is not packed as {to:?}"),
        };
        match (to, dtype) {
            (DType::BF16, "BF16") | (DType::F16, "F16") => data.to_vec(),
            (DType::BF16, _) => values.iter().flat_map(|&v| bf16::from_f32(v).to_le_bytes()).collect(),
            (DType::F16, _) => values.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect(),
            other => unreachable!("{other:?}"),
        }
    };
    let stored_as = |to: DType| if to == DType::BF16 { "BF16" } else { "F16" };

    let dir = std::env::temp_dir().join(format!("dk_partial_pack_test_{}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    for (format, siblings) in &layers {
        let named: Vec<(String, &'static str, &[usize], &[u8])> = ["q", "k", "v"]
            .iter()
            .zip(siblings)
            .flat_map(|(layer, tensors)| {
                tensors.iter().map(move |(suffix, dtype, shape, data)| {
                    (format!("{layer}.{suffix}"), *dtype, shape.as_slice(), data.as_slice())
                })
            })
            .collect();
        let mut entries: Vec<RawSafetensorEntry<'_>> = named
            .iter()
            .map(|(name, dtype, shape, data)| RawSafetensorEntry { name, dtype, shape, data })
            .collect();
        let path = dir.join(format!("{format}.safetensors"));
        write_raw_safetensors(&path, &[], &entries)?;
        if *format == "w3a8" {
            let fitted = floats(8, -1.25);
            entries.iter_mut().find(|e| e.name == "v.weight_codebook").unwrap().data = &fitted;
            let mixed = dir.join("fitted.safetensors");
            write_raw_safetensors(&mixed, &[], &entries)?;
            let st = SafetensorsFile::open(&mixed)?;
            let mut blob = BlobBuilder::with_capacity(0);
            let spec = pack_combined_linears_col_sharded(&st, &["q", "v"], 1, 2, DType::BF16, &mut blob)?;
            let LinearEncoding::MixedSiblings { parts } = spec.encoding else {
                panic!("distinct W3 tables shared one lookup");
            };
            let bytes = blob.finish_vec();
            for (part, name) in parts.iter().zip(["q", "v"]) {
                let LinearEncoding::W4A8ConvRot { codebook_f32_off: Some(off), .. } = part.spec.encoding else {
                    panic!("missing W3 table");
                };
                assert_eq!(&bytes[off..off + 32], st.bytes(&format!("{name}.weight_codebook"))?);
            }
            drop(st);
            std::fs::remove_file(mixed)?;
        }
        let st = SafetensorsFile::open(&path)?;
        let smallest_weight = named
            .iter()
            .filter(|(name, ..)| name.ends_with(".weight"))
            .map(|(.., data)| data.len())
            .min()
            .unwrap();
        // The weights of a format that is packed as one dense weight, as the file holds
        // them. Such a format is packed as BF16 and as F16.
        let dense: Vec<(&str, &[u8])> = named
            .iter()
            .filter(|(name, dtype, ..)| name.ends_with(".weight") && ["BF16", "F16", "F32"].contains(dtype))
            .map(|(_, dtype, _, data)| (*dtype, *data))
            .collect();
        let is_dense = dense.len() == 3;
        for compute in if is_dense { vec![DType::BF16, DType::F16] } else { vec![DType::BF16] } {
            let format = format!("{format} as {compute:?}");
            let pack = |sw: &mut SliceBlobWriter<'_>| -> Result<[LinearSpec; 2]> {
                Ok([
                    pack_combined_linears(&st, &["q", "k", "v"], compute, sw)?,
                    pack_linear(&st, "v", compute, None, sw)?,
                ])
            };
            let mut whole = vec![0u8; 1 << 20];
            let mut sw = SliceBlobWriter::new(&mut whole);
            sw.reads_from(st.mapped_addresses(), true);
            let specs = pack(&mut sw)?;
            let (len, ops, trace) = (sw.len(), sw.take_ops(), sw.take_trace());
            drop(sw);
            assert_eq!(ops.len(), 2, "{format}: siblings pack as one operation");
            // What the pack says the file holds is in the file at the offset it gives.
            let mut in_file = Vec::new();
            for (r, file_off) in &trace.in_file {
                assert!(
                    st.mapped_range(*file_off..*file_off + r.len()) == Some(&whole[r.clone()]),
                    "{format}: bytes {r:?} are not the file's from {file_off}"
                );
                add_range(&mut in_file, r.clone());
            }
            // A weight packed as BF16 or F16 is the file's weights converted, end to end.
            // It is the file's own, and no copy of it is kept, only when the file holds
            // every one of them as the type it is packed as.
            if is_dense {
                let stored: Vec<(&str, Vec<u8>)> =
                    dense.iter().map(|(dtype, data)| (*dtype, converted(compute, dtype, data))).collect();
                let own = |dtype: &str| dtype == stored_as(compute);
                // The pack produced every reservation less what the file holds, and a
                // block the device holds keeps that much on the host: the weights that
                // were converted, the siblings' biases, which are laid end to end, and
                // the bias of the layer packed alone unless the file holds it so.
                let bias_of = |layer: &str| named.iter().find(|(name, ..)| *name == format!("{layer}.bias"));
                let mut expected_produced = 0usize;
                for (spec, siblings) in specs.iter().zip([&stored[..], &stored[2..]]) {
                    let LinearEncoding::Dense { dtype, w_off, .. } = spec.encoding else {
                        panic!("{format}: not packed as one dense weight");
                    };
                    assert_eq!(dtype, compute, "{format}");
                    let expected = siblings.iter().flat_map(|(_, bytes)| bytes.iter().copied()).collect::<Vec<u8>>();
                    let at = w_off..w_off + expected.len();
                    assert!(whole[at.clone()] == expected[..], "{format}: weight at {w_off} packed wrong");
                    let is_stored = siblings.iter().all(|(dtype, _)| own(dtype));
                    assert_eq!(range_is_covered(&in_file, &at), is_stored, "{format}: weight at {w_off}");
                    if !is_stored {
                        expected_produced += expected.len();
                    }
                }
                if bias_of("q").is_some() {
                    expected_produced += outs.iter().sum::<usize>() * 2;
                }
                if let Some((_, dtype, shape, _)) = bias_of("v") {
                    if !own(dtype) {
                        expected_produced += shape[0] * 2;
                    }
                }
                let produced: usize = trace.produced().iter().map(|r| r.len()).sum();
                assert_eq!(produced, expected_produced, "{format}: bytes the pack produced");
            }
            let mut parts: Vec<std::ops::Range<usize>> = ops.iter().map(|op| op.0..op.1).collect();
            parts.extend([0..len / 3, len / 3..len, ops[0].1 - 3000..ops[0].1 + 3000]);
            for part in parts {
                let mut buf = vec![0u8; part.len()];
                let mut sw = SliceBlobWriter::for_part(&mut buf, part.start, part.clone(), Vec::new());
                sw.reads_from(st.mapped_addresses(), false);
                pack(&mut sw)?;
                let packed = sw.finish_part();
                assert_eq!(packed.len, len, "{format} {part:?}");
                assert!(buf == whole[part.clone()], "{format}: bytes {part:?} differ from the whole pack");
                // Tables of scales and biases are produced for every part; no weight is.
                assert!(packed.unasked < smallest_weight, "{format} {part:?}: {} bytes", packed.unasked);
                // A writer told of no file has a dense weight written into it, and leaves
                // out as much.
                if is_dense {
                    let mut sw = SliceBlobWriter::for_part(&mut buf, part.start, part.clone(), Vec::new());
                    pack(&mut sw)?;
                    let unasked = sw.finish_part().unasked;
                    assert!(buf == whole[part.clone()], "{format}: bytes {part:?} differ without a file");
                    assert!(unasked < smallest_weight, "{format} {part:?}: {unasked} bytes without a file");
                }
            }
            // A tensor parallel rank packs its rows of each sibling: one run of each
            // weight's bytes, which are the file's own when the file holds the weight as
            // it is packed. Such a pack is BF16, and packs these formats.
            let by_rows = ["int8", "fp8", "bf16", "f32", "f16", "w6a8", "w3a8", "w5a8"].iter().any(|name| format.starts_with(name));
            for rank in 0..if by_rows && compute == DType::BF16 { 2 } else { 0 } {
                if let LinearEncoding::W4A8ConvRot { bits, .. } = specs[1].encoding {
                    let mut blob = BlobBuilder::with_capacity(0);
                    let part = pack_linear_row_sharded(&st, "v", rank, 2, compute, &mut blob)?;
                    let LinearEncoding::W4A8ConvRot { w_q4_off, s_rel_e4m3_off, bias_f32_off, .. } = part.encoding else {
                        panic!("{format} input split did not retain the packed weight");
                    };
                    assert_eq!(bias_f32_off.is_some(), rank == 0);
                    let low = if bits == 3 { 64 } else { 128 };
                    let high = if bits == 6 { 64 } else { 32 };
                    let stride = low + high;
                    let bytes = blob.finish_vec();
                    for (i, row) in st.bytes("v.weight")?.chunks_exact(2 * stride).enumerate() {
                        let at = w_q4_off + i * stride;
                        let upper = 2 * low + rank * high;
                        assert_eq!(&bytes[at..at + low], &row[rank * low..(rank + 1) * low]);
                        assert_eq!(&bytes[at + low..at + stride], &row[upper..upper + high]);
                        let scale = s_rel_e4m3_off + i * 8;
                        let src = i * 16 + rank * 8;
                        assert_eq!(&bytes[scale..scale + 8], &st.bytes("v.weight_s_rel")?[src..src + 8]);
                    }
                }
                let pack = |sw: &mut SliceBlobWriter<'_>| {
                    pack_combined_linears_col_sharded(&st, &["q", "k", "v"], rank, 2, compute, sw)
                };
                let mut whole = vec![0u8; 1 << 20];
                let mut sw = SliceBlobWriter::new(&mut whole);
                sw.reads_from(st.mapped_addresses(), true);
                let spec = pack(&mut sw)?;
                let (len, trace) = (sw.len(), sw.take_trace());
                drop(sw);
                let (w_off, packed_as) = match spec.encoding {
                    LinearEncoding::Dense { dtype: DType::BF16, w_off, .. } => (w_off, "BF16"),
                    LinearEncoding::Fp8E4M3 { w_off, .. } => (w_off, "F8_E4M3"),
                    LinearEncoding::Int8ConvRot { w_off, .. } => (w_off, "I8"),
                    LinearEncoding::W4A8ConvRot { w_q4_off, .. } => (w_q4_off, "I8"),
                    _ => panic!("{format}: rank {rank} packed as another kind of weight"),
                };
                let weights: Vec<(&str, &[u8])> = named
                    .iter()
                    .filter(|(name, ..)| name.ends_with(".weight"))
                    .map(|(_, dtype, _, data)| (*dtype, *data))
                    .collect();
                let expected: Vec<u8> = weights
                    .iter()
                    .flat_map(|(dtype, data)| {
                        let bytes = if is_dense { converted(compute, dtype, data) } else { data.to_vec() };
                        let rows = bytes.len() / 2;
                        bytes[rank * rows..(rank + 1) * rows].to_vec()
                    })
                    .collect();
                let at = w_off..w_off + expected.len();
                assert!(whole[at.clone()] == expected[..], "{format}: rank {rank} packed wrong");
                let mut in_file = Vec::new();
                for (r, file_off) in &trace.in_file {
                    assert!(
                        st.mapped_range(*file_off..*file_off + r.len()) == Some(&whole[r.clone()]),
                        "{format}: rank {rank} bytes {r:?} are not the file's from {file_off}"
                    );
                    add_range(&mut in_file, r.clone());
                }
                let is_stored = weights.iter().all(|(dtype, _)| *dtype == packed_as);
                assert_eq!(range_is_covered(&in_file, &at), is_stored, "{format}: rank {rank}");
                for part in [0..len / 3, len / 3..len] {
                    let mut buf = vec![0u8; part.len()];
                    let mut sw = SliceBlobWriter::for_part(&mut buf, part.start, part.clone(), Vec::new());
                    sw.reads_from(st.mapped_addresses(), false);
                    pack(&mut sw)?;
                    assert_eq!(sw.finish_part().len, len, "{format} rank {rank} {part:?}");
                    assert!(buf == whole[part.clone()], "{format}: rank {rank} bytes {part:?} differ");
                }
            }
        }
        drop(st);
        std::fs::remove_file(&path)?;
    }
    std::fs::remove_dir(&dir)?;
    Ok(())
}

/// Builds a 256-byte aligned contiguous host blob for a transformer block or stage.
pub struct BlobBuilder {
    buf: Vec<u8>,
}

impl BlobSink for BlobBuilder {
    fn next_offset(&self) -> usize {
        self.len()
    }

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

mod tela;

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
    TelaW4A8 {
        group_size: usize,
        w_q4_off: usize,
        scales_off: usize,
        bias_off: Option<usize>,
        svd: SvdResidualSpec,
    },
    W4A8ConvRot {
        bits: usize,
        group_size: usize,
        convrot_groupsize: usize,
        w_q4_off: usize,
        s_rel_e4m3_off: usize,
        s_channel_f32_off: usize,
        codebook_f32_off: Option<usize>,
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
    /// Multiplies FP8 weights as BF16 without rounding the activations to FP8, as ComfyUI
    /// does unless its FP8 matrix option is on.
    pub fn multiply_fp8_at_full_precision(&mut self) {
        match &mut self.encoding {
            LinearEncoding::Fp8E4M3 { full_precision_mm, .. } => *full_precision_mm = true,
            LinearEncoding::MixedSiblings { parts } => parts
                .iter_mut()
                .for_each(|part| part.spec.multiply_fp8_at_full_precision()),
            _ => {}
        }
    }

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

    /// Whether `exec_linear` can run this spec a few output rows at a time when its weight
    /// matrix is larger than the device memory left for weights.
    pub fn reads_weight_in_row_tiles(&self) -> bool {
        match &self.encoding {
            LinearEncoding::Int8ConvRot {
                scale_is_scalar, ..
            } => !*scale_is_scalar,
            LinearEncoding::Dense { dtype, .. } => matches!(dtype, DType::BF16 | DType::F16),
            _ => false,
        }
    }

    /// Offset of the weight matrix, the address `exec_linear` announces this operation by.
    /// `None` for a spec made of parts, each of which has its own.
    pub fn weight_offset(&self) -> Option<usize> {
        match &self.encoding {
            LinearEncoding::Int8ConvRot { w_off, .. }
            | LinearEncoding::Dense { w_off, .. }
            | LinearEncoding::Fp8E4M3 { w_off, .. } => Some(*w_off),
            LinearEncoding::MxFp8 { w_e4m3_off, .. } => Some(*w_e4m3_off),
            LinearEncoding::NvFp4 { w_fp4_off, .. } => Some(*w_fp4_off),
            LinearEncoding::TelaW4A8 { w_q4_off, .. }
            | LinearEncoding::W4A8ConvRot { w_q4_off, .. } => Some(*w_q4_off),
            LinearEncoding::Gguf { w_blocks_off, .. } => Some(*w_blocks_off),
            LinearEncoding::MixedSiblings { .. } => None,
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
            LinearEncoding::Dense {
                w_off, bias_off, ..
            } => {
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
            LinearEncoding::TelaW4A8 { w_q4_off, scales_off, bias_off, svd, .. } => {
                *w_q4_off += delta;
                *scales_off += delta;
                if let Some(b) = bias_off {
                    *b += delta;
                }
                svd.relocate(delta);
            }
            LinearEncoding::W4A8ConvRot {
                w_q4_off,
                s_rel_e4m3_off,
                s_channel_f32_off,
                codebook_f32_off,
                bias_f32_off,
                bias_out_off,
                svd,
                ..
            } => {
                *w_q4_off += delta;
                *s_rel_e4m3_off += delta;
                *s_channel_f32_off += delta;
                if let Some(cb) = codebook_f32_off {
                    *cb += delta;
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
            if gguf_blocks_run_in_place(ggml_type) && k % blk_elems == 0 {
                align(n * (k / blk_elems) * blk_bytes) + 256
            } else {
                align(n * k * compute_dtype.byte_size())
            }
        }
        QuantSpec::TelaW4A8 { group_size, .. } => align(n * (k / 2)) + align(n * (k / group_size) * 2),
        QuantSpec::AsymW4A8Int8 { group_size, bits, .. } => {
            align(n * (k * bits / 8)) + align(n * (k / group_size)) + align(n * 4)
                + if bits <= 4 { 256 } else { 0 }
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
            let r = if m.shape[0] == k {
                m.shape[1]
            } else {
                m.shape[0]
            };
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
    let (down_key, up_key) =
        if st.contains(&format!("{prefix}.svd_down")) && st.contains(&format!("{prefix}.svd_up")) {
            (format!("{prefix}.svd_down"), format!("{prefix}.svd_up"))
        } else if st.contains(&format!("{prefix}.proj_down"))
            && st.contains(&format!("{prefix}.proj_up"))
        {
            (format!("{prefix}.proj_down"), format!("{prefix}.proj_up"))
        } else if st.contains(&format!("{prefix}.lora_down"))
            && st.contains(&format!("{prefix}.lora_up"))
        {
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
        bail!(
            "SVDQuant down shape {:?} incompatible with in_features={in_features}",
            dm.shape
        );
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
        bail!(
            "SVDQuant up shape {:?} incompatible with ({out_features}, {rank})",
            um.shape
        );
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
        let scratch =
            VmmAllocation::alloc_for(backend, max_scratch_bytes, dinkster_hal::PoolUse::Workspace)?;
        // Slot 0 (336 MiB) handles both BF16 & INT8 merges; Slot 1 (184 MiB) ping-pongs H2D across all 200 INT8 merges!
        let state = LoraPinnedState {
            slots: [
                PinnedHostBuffer::alloc(336 << 20)?,
                PinnedHostBuffer::alloc(184 << 20)?,
            ],
            h2d_done: [GpuEvent::new_on(backend)?, GpuEvent::new_on(backend)?],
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
    pub fn upload_small_to_vmm(
        &self,
        dst_vmm: &VmmAllocation,
        dst_off: usize,
        bytes: &[u8],
    ) -> Result<()> {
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
        copy_bytes_under_lock(&mut st.slots[parity].as_mut_slice()[0..bytes.len()], bytes);
        dst_vmm.copy_from_host_async(
            dst_off,
            &st.slots[parity].as_slice()[0..bytes.len()],
            stream,
        )?;
        st.h2d_done[parity].record(stream)?;
        st.slot_in_flight[parity] = true;
        Ok(())
    }

    /// Merges INT8 ConvRot + LoRA 100% on GPU and writes `(q_i8, w_scale)` DIRECTLY into `dst_vmm` via `d2d_copy_async`
    /// with double-buffered pinned H2D pipelining (zero D2H, zero CPU heap Vec, zero CPU-GPU stall).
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
        assert!(
            p_b + b_len <= st.slots[parity].as_slice().len(),
            "pinned slot too small for INT8 LoRA merge"
        );

        {
            let ps = st.slots[parity].as_mut_slice();
            copy_bytes_under_lock(&mut ps[p_w..p_w + w_i8.len()], w_i8);
            ps[p_sc..p_sc + sc_bytes.len()].copy_from_slice(sc_bytes);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }

        let b_dst_off = if lora.lora_b_dtype == DType::F32 {
            off_b_f32
        } else {
            off_tmp_b
        };
        {
            let ps = st.slots[parity].as_slice();
            self.scratch
                .copy_from_host_async(off_qi8, &ps[p_w..p_w + w_i8.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_sc, &ps[p_sc..p_sc + sc_bytes.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch
                .copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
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
                self.cast_raw_to_f32_on_gpu(
                    off_tmp_b,
                    off_b_f32,
                    lora.lora_b_dtype,
                    n * lora.rank,
                )?;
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

            dinkster_hal::d2d_copy_async(
                dst_vmm.ptr_offset(w_off),
                self.scratch.ptr_offset(off_qi8),
                n * k,
                stream,
            )?;
            dinkster_hal::d2d_copy_async(
                dst_vmm.ptr_offset(scale_off),
                self.scratch.ptr_offset(off_sc_out),
                n * 4,
                stream,
            )?;
        }
        Ok(())
    }

    unsafe fn cast_raw_to_f32_on_gpu(
        &self,
        src_off: usize,
        dst_off: usize,
        dtype: DType,
        elem_count: usize,
    ) -> Result<()> {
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

    unsafe fn cast_raw_to_bf16_on_gpu(
        &self,
        src_off: usize,
        dst_off: usize,
        dtype: DType,
        elem_count: usize,
    ) -> Result<()> {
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
    /// and writes INT8 output directly into `dst_q`. An empty destination requests only scales.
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
        assert!(
            p_total_in <= pinned.as_slice().len(),
            "pinned_io too small for INT8 LoRA merge"
        );

        {
            let ps = pinned.as_mut_slice();
            copy_bytes_under_lock(&mut ps[p_w..p_w + w_i8.len()], w_i8);
            ps[p_sc..p_sc + sc_bytes.len()].copy_from_slice(sc_bytes);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }

        let b_dst_off = if lora.lora_b_dtype == DType::F32 {
            off_b_f32
        } else {
            off_tmp_b
        };
        {
            let ps = pinned.as_slice();
            self.scratch
                .copy_from_host_async(off_qi8, &ps[p_w..p_w + w_i8.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_sc, &ps[p_sc..p_sc + sc_bytes.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch
                .copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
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
                self.cast_raw_to_f32_on_gpu(
                    off_tmp_b,
                    off_b_f32,
                    lora.lora_b_dtype,
                    n * lora.rank,
                )?;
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
            if !dst_q.is_empty() {
                self.scratch
                    .copy_to_host_async(off_qi8, &mut ps[0..q_len], stream)?;
            }
            self.scratch.copy_to_host_async(
                off_sc_out,
                &mut ps[p_sc_out..p_sc_out + out_sc_bytes],
                stream,
            )?;
        }
        self.backend.sync_compute()?;

        let mut out_sc = vec![0.0f32; n];
        {
            let ps = pinned.as_slice();
            if !dst_q.is_empty() {
                copy_bytes_under_lock(dst_q, &ps[0..q_len]);
            }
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
        assert!(
            p_b + b_len <= pinned.as_slice().len(),
            "pinned_io too small for BF16 LoRA merge"
        );

        {
            let ps = pinned.as_mut_slice();
            copy_bytes_under_lock(&mut ps[p_w..p_w + w_bf16.len()], w_bf16);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }
        let b_dst_off = if lora.lora_b_dtype == DType::BF16 {
            off_b_bf16
        } else {
            off_tmp_b
        };
        {
            let ps = pinned.as_slice();
            self.scratch
                .copy_from_host_async(off_wbf16, &ps[p_w..p_w + w_bf16.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch
                .copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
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
                self.cast_raw_to_bf16_on_gpu(
                    off_tmp_b,
                    off_b_bf16,
                    lora.lora_b_dtype,
                    n * lora.rank,
                )?;
            }

            self.backend.gemm_bf16_f32_raw(
                self.scratch.ptr_offset(off_b_bf16),
                self.scratch.ptr_offset(off_at_bf16),
                std::ptr::null(),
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
        self.scratch.copy_to_host_async(
            off_wbf16,
            &mut pinned.as_mut_slice()[0..out_bytes],
            stream,
        )?;
        self.backend.sync_compute()?;

        copy_bytes_under_lock(dst_bf16, &pinned.as_slice()[0..out_bytes]);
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
        assert!(
            p_b + b_len <= st.slots[0].as_slice().len(),
            "pinned_io too small for BF16 LoRA merge"
        );

        {
            let ps = st.slots[0].as_mut_slice();
            copy_bytes_under_lock(&mut ps[p_w..p_w + w_bf16.len()], w_bf16);
            ps[p_a..p_a + a_len].copy_from_slice(lora.lora_a_bytes);
            ps[p_b..p_b + b_len].copy_from_slice(lora.lora_b_bytes);
        }
        let b_dst_off = if lora.lora_b_dtype == DType::F32 {
            off_b_f32
        } else {
            off_tmp_b
        };
        {
            let ps = st.slots[0].as_slice();
            self.scratch
                .copy_from_host_async(off_wbf16, &ps[p_w..p_w + w_bf16.len()], stream)?;
            self.scratch
                .copy_from_host_async(off_tmp_a, &ps[p_a..p_a + a_len], stream)?;
            self.scratch
                .copy_from_host_async(b_dst_off, &ps[p_b..p_b + b_len], stream)?;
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
                self.cast_raw_to_f32_on_gpu(
                    off_tmp_b,
                    off_b_f32,
                    lora.lora_b_dtype,
                    n * lora.rank,
                )?;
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

pub(crate) fn read_fp8_weight_scale_vec(st: &SafetensorsFile, prefix: &str) -> Result<Vec<f32>> {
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

/// Whether the checkpoint has a linear layer that rounds its activations to FP8 on one
/// scale for all the rows of a call: FP8 weights with one weight scale, no stored input
/// scale and no residual, which `exec_linear` multiplies as FP8 with the largest
/// activation among the rows as the scale. Called with fewer rows, such a layer rounds
/// on another grid, so ranks that each hold a share of a sequence do not compute what
/// one rank computes for all of it. Read from the header alone: a layer an engine
/// chooses to multiply at full precision counts as well.
pub fn rounds_activations_by_call(st: &SafetensorsFile) -> Result<bool> {
    for name in st.tensor_names() {
        let Some(module) = name.strip_suffix(".weight") else { continue };
        let weight = st.meta(name)?;
        if weight.dtype != DType::F8E4M3 || weight.shape.len() != 2 {
            continue;
        }
        let has = |suffix: &str| st.contains(&format!("{module}.{suffix}"));
        let multiplied_as_fp8 = matches!(
            st.module_quant_spec(module)?,
            QuantSpec::Float8E4M3 { full_precision_mm: false }
        );
        let one_weight_scale = ["weight_scale", "scale_weight"]
            .iter()
            .filter_map(|suffix| st.meta(&format!("{module}.{suffix}")).ok())
            .all(|scale| scale.shape.iter().product::<usize>() <= 1);
        let residual = [("svd_down", "svd_up"), ("proj_down", "proj_up"), ("lora_down", "lora_up")]
            .iter()
            .any(|(down, up)| has(down) && has(up));
        let stored_scale = has("input_scale") || has("scale_input");
        if multiplied_as_fp8 && one_weight_scale && !residual && !stored_scale {
            return Ok(true);
        }
    }
    Ok(false)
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
/// (returning block-relative offsets in `LinearSpec`).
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
                    merger.upload_small_to_vmm(
                        dst_vmm,
                        block_base_off + scale_off,
                        bytemuck::cast_slice(&expanded),
                    )?;
                } else {
                    merger.upload_small_to_vmm(
                        dst_vmm,
                        block_base_off + scale_off,
                        bytemuck::cast_slice(&raw_sc),
                    )?;
                }
            }
            let (bias_f32_off, bias_out_off) = if has_bias {
                let b = st.read_f32_vec(&bias_key)?;
                let boff = align256(*cur_pos);
                *cur_pos = boff + b.len() * 4;
                merger.upload_small_to_vmm(
                    dst_vmm,
                    block_base_off + boff,
                    bytemuck::cast_slice(&b),
                )?;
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
                merger.merge_bf16_to_vmm(
                    &base,
                    out_features,
                    in_features,
                    pair,
                    dst_vmm,
                    block_base_off + w_off,
                )?;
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
/// Whether a linear layer of `ggml_type` is multiplied from its GGUF blocks on the backend
/// this thread is bound to. The CUDA and CPU backends decode every quantized type; the others
/// lack the codebook types (IQ1, IQ2 and IQ3), and a layer in one of those is stored dense.
fn gguf_blocks_run_in_place(ggml_type: u32) -> bool {
    use dinkster_safetensors::gguf::{
        GGML_TYPE_IQ1_M, GGML_TYPE_IQ1_S, GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS,
    };
    match ggml_type {
        GGML_TYPE_IQ1_M | GGML_TYPE_IQ1_S | GGML_TYPE_IQ2_S | GGML_TYPE_IQ2_XS | GGML_TYPE_IQ2_XXS
        | GGML_TYPE_IQ3_S | GGML_TYPE_IQ3_XXS => matches!(
            dinkster_hal::active_thread_backend_kind(),
            dinkster_hal::BackendKind::Cuda | dinkster_hal::BackendKind::Cpu
        ),
        other => dinkster_safetensors::gguf::is_quantized_ggml_type(other),
    }
}

pub fn pack_linear(
    st: &SafetensorsFile,
    prefix: &str,
    compute_dtype: DType,
    lora: Option<(&LoraArchive, &GpuLoraMerger)>,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let start = builder.next_offset();
    let spec = pack_linear_pieces(st, prefix, compute_dtype, lora, builder)?;
    note_linear_op(builder, start, &spec);
    Ok(spec)
}

/// Marks what was packed from `start` as the operation `spec` runs, so that a weight arena
/// can read it on its own. `exec_linear` announces a spec by its weight; a spec without one
/// is never streamed by operation.
fn note_linear_op(builder: &mut impl BlobSink, start: usize, spec: &LinearSpec) {
    record_spec_scratch_shapes(builder, spec);
    if spec.weight_offset().is_some() {
        if spec.reads_weight_in_row_tiles() {
            builder.note_row_tiled_op(start, builder.next_offset());
        } else {
            builder.note_op(start, builder.next_offset());
        }
    }
}

fn record_spec_scratch_shapes(builder: &mut impl BlobSink, spec: &LinearSpec) {
    if let LinearEncoding::MixedSiblings { parts } = &spec.encoding {
        for p in parts {
            record_spec_scratch_shapes(builder, &p.spec);
        }
        return;
    }
    let mut flags = 0u8;
    if matches!(spec.encoding, LinearEncoding::Int8ConvRot { .. }) {
        flags |= 1;
    }
    let has_f32_beta_bias = match &spec.encoding {
        LinearEncoding::Dense { bias_off, .. } => bias_off.is_some(),
        LinearEncoding::Fp8E4M3 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::MxFp8 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::NvFp4 {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::W4A8ConvRot {
            bias_f32_off,
            bias_out_off,
            ..
        }
        | LinearEncoding::Gguf {
            bias_f32_off,
            bias_out_off,
            ..
        } => bias_f32_off.is_some() || bias_out_off.is_some(),
        _ => false,
    };
    if has_f32_beta_bias {
        flags |= 2;
    }
    if spec.reads_weight_in_row_tiles() {
        flags |= 4;
    }
    if flags != 0 {
        builder.note_linear_scratch_shape(
            spec.out_features.min(u32::MAX as usize) as u32,
            spec.in_features.min(u32::MAX as usize) as u32,
            flags,
        );
    }
}

fn pack_grouped_codebook(st: &SafetensorsFile, prefix: &str, bits: usize, builder: &mut impl BlobSink) -> Result<Option<usize>> {
    if bits > 4 {
        return Ok(None);
    }
    let key = format!("{prefix}.weight_codebook");
    let levels = if st.contains(&key) {
        st.read_f32_vec(&key)?
    } else {
        DEFAULT_W4A8_CODEBOOK16.to_vec()
    };
    Ok(Some(builder.push_pod(&levels)))
}

fn pack_linear_pieces(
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
        QuantSpec::TelaW4A8 { .. } => tela::pack(
            st, prefix, &[0..out_features], 0..in_features,
            lora_pair.as_ref().zip(lora.map(|(archive, _)| archive.strength())), builder,
        ),
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let raw_sc = read_fp8_weight_scale_vec(st, prefix)?;
            let (w_off, scale_off) = if let (Some(pair), Some((_, merger))) = (&lora_pair, lora) {
                // The merge produces both tensors. A layout probe reserves both without
                // running the GPU or copying its output into an empty destination.
                let merge = |dst: &mut [u8]| {
                    merger.merge_int8_convrot(
                        prefix, raw_q, &raw_sc, out_features, in_features, convrot_groupsize, pair, dst,
                    )
                };
                let len = out_features * in_features;
                let mut scales = None;
                let off = builder.push_filled(len, |dst| {
                    scales = Some(merge(dst)?);
                    Ok(())
                })?;
                let scale_off = builder.push_filled(out_features * 4, |dst| {
                    let scales = match scales {
                        Some(scales) => scales,
                        // A partial write can request just the scales.
                        None => merge(&mut [])?,
                    };
                    dst.copy_from_slice(bytemuck::cast_slice(&scales));
                    Ok(())
                })?;
                (off, scale_off)
            } else {
                // Push directly from zero-copy mmap slice without allocating an intermediate Vec<u8>.
                let off = builder.push_aligned(raw_q);
                let scale_off = if raw_sc.len() == 1 {
                    builder.push_pod(&vec![raw_sc[0]; out_features])
                } else {
                    builder.push_pod(&raw_sc)
                };
                (off, scale_off)
            };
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
                        builder.push_filled(out_features * in_features * 2, |dst_bf16| {
                            let base = st.read_bf16_bytes(&w_key)?;
                            merger.merge_bf16(&base, out_features, in_features, pair, dst_bf16)
                        })?
                    } else {
                        // A weight the file holds as BF16 is packed as it is stored and
                        // pushed from the file; any other is converted into its
                        // reservation.
                        let stored = if src_dt == DType::BF16 {
                            in_file_of(&*builder, st, std::slice::from_ref(&w_key))?
                        } else {
                            None
                        };
                        match stored {
                            Some(raw) => builder.push_aligned(raw[0]),
                            None => {
                                let len = st.bf16_byte_len(&w_key)?;
                                builder.push_filled(len, |dst| st.write_bf16_into(&w_key, dst))?
                            }
                        }
                    }
                }
                DType::F16 => {
                    let w_key = format!("{prefix}.weight");
                    let len = st.meta(&w_key)?.numel() * 2;
                    // As for BF16: a weight the file holds as F16 is pushed from the file,
                    // and any other is converted.
                    let stored = if src_dt == DType::F16 {
                        in_file_of(&*builder, st, std::slice::from_ref(&w_key))?
                            .filter(|raw| raw[0].len() == len)
                    } else {
                        None
                    };
                    match stored {
                        Some(raw) => builder.push_aligned(raw[0]),
                        None => builder.push_made(len, || st.read_f16_bytes(&w_key))?,
                    }
                }
                DType::F32 => {
                    let w_key = format!("{prefix}.weight");
                    builder.push_filled(st.meta(&w_key)?.numel() * 4, |dst| {
                        let mut fv = st.read_f32_vec(&w_key)?;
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
                        par_copy_bytes(dst, bytemuck::cast_slice(&fv));
                        Ok(())
                    })?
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
            let input_scale_f32_off =
                read_fp8_input_scale_scalar(st, prefix)?.map(|isc| builder.push_pod(&[isc]));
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
            let svd = read_optional_svd_residual(
                st,
                prefix,
                out_features,
                in_features,
                compute_dtype,
                builder,
            )?;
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
                        let val =
                            dinkster_safetensors::fp8_e4m3fn_to_f32(raw_w[r * stor_cols + c]) * sc;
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
                    let woff = builder.push_filled(out_features * in_features, |dst_w| {
                        for (r, row) in dst_w.chunks_exact_mut(in_features).enumerate() {
                            row.copy_from_slice(&raw_w[r * stor_cols..r * stor_cols + in_features]);
                        }
                        Ok(())
                    })?;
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
            let svd = read_optional_svd_residual(
                st,
                prefix,
                out_features,
                in_features,
                compute_dtype,
                builder,
            )?;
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
            let gpu_supported = gguf_blocks_run_in_place(ggml_type)
                && (in_features % blk_elems == 0)
                && lora_pair.is_none();
            if !gpu_supported {
                // Static LoRA merge or exotic GGUF type fallback: dequantize on CPU into Dense
                let w_key = format!("{prefix}.weight");
                let w_off = if let (Some(pair), Some((_, merger))) = (&lora_pair, lora) {
                    builder.push_filled(out_features * in_features * 2, |dst_bf16| {
                        let base = st.read_bf16_bytes(&w_key)?;
                        merger.merge_bf16(&base, out_features, in_features, pair, dst_bf16)
                    })?
                } else {
                    let len = st.bf16_byte_len(&w_key)?;
                    builder.push_filled(len, |dst| st.write_bf16_into(&w_key, dst))?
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
            let w_fp4_off = builder.push_filled(raw_q.len(), |dst_q| {
                // ComfyUI stores the high nibble first; hardware reads the low nibble first.
                swap_nibbles_into(raw_q, dst_q);
                Ok(())
            })?;

            let raw_bs = st.bytes(&format!("{prefix}.weight_scale"))?;
            let sfb_ue4m3_off = builder.push_made(out_features * (in_features / 16), || {
                Ok(unswizzle_nvfp4_block_scales(raw_bs, out_features, in_features / 16))
            })?;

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

            let svd = read_optional_svd_residual(
                st,
                prefix,
                out_features,
                in_features,
                compute_dtype,
                builder,
            )?;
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
            let raw_q = st.bytes(&format!("{prefix}.weight"))?;
            let w_q4_off = builder.push_aligned(raw_q);
            let raw_s_rel = st.bytes(&format!("{prefix}.weight_s_rel"))?;
            let s_rel_e4m3_off = builder.push_aligned(raw_s_rel);
            let s_chan = st.read_f32_vec(&format!("{prefix}.weight_s_channel"))?;
            let s_channel_f32_off = builder.push_pod(&s_chan);
            let codebook_f32_off = pack_grouped_codebook(st, prefix, bits, builder)?;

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

            let svd = read_optional_svd_residual(
                st,
                prefix,
                out_features,
                in_features,
                compute_dtype,
                builder,
            )?;
            Ok(LinearSpec {
                out_features,
                in_features,
                encoding: LinearEncoding::W4A8ConvRot {
                    bits,
                    group_size,
                    convrot_groupsize,
                    w_q4_off,
                    s_rel_e4m3_off,
                    s_channel_f32_off,
                    codebook_f32_off,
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
    let start = builder.next_offset();
    let spec = pack_combined_linear_pieces(st, prefixes, compute_dtype, builder)?;
    note_linear_op(builder, start, &spec);
    Ok(spec)
}

fn grouped_siblings_match(st: &SafetensorsFile, prefixes: &[&str], first: &QuantSpec) -> Result<bool> {
    let QuantSpec::AsymW4A8Int8 { bits, group_size, convrot_groupsize } = *first else {
        return Ok(false);
    };
    let table = |p: &str| st.read_f32_vec(&format!("{p}.weight_codebook"));
    for &p in &prefixes[1..] {
        if !matches!(st.module_quant_spec(p)?, QuantSpec::AsymW4A8Int8 {
            bits: b, group_size: g, convrot_groupsize: r
        } if (b, g, r) == (bits, group_size, convrot_groupsize))
            || (bits == 3 && table(p)? != table(prefixes[0])?)
        {
            return Ok(false);
        }
    }
    Ok(true)
}

fn pack_mixed_siblings(
    prefixes: &[&str],
    in_features: usize,
    mut pack: impl FnMut(&str) -> Result<LinearSpec>,
) -> Result<LinearSpec> {
    let mut parts = Vec::with_capacity(prefixes.len());
    let mut col_offset = 0usize;
    for &p in prefixes {
        let spec = pack(p)?;
        if spec.in_features != in_features {
            bail!("pack_combined_linears `{p}`: in_features={} != expected {in_features}", spec.in_features);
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

fn pack_combined_linear_pieces<S: BlobSink>(
    st: &SafetensorsFile,
    prefixes: &[&str],
    compute_dtype: DType,
    builder: &mut S,
) -> Result<LinearSpec> {
    let first_spec = st.module_quant_spec(prefixes[0])?;
    let (_, in_features) = st.linear_logical_shape(prefixes[0])?;
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));

    let pack_opt_biases = |total_out: usize,
                           builder: &mut S|
     -> Result<(Option<usize>, Option<usize>)> {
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

    // The siblings' tensors of one name as they are in the file, in order.
    let sibling_bytes = |suffix: &str| -> Result<Vec<&[u8]>> {
        prefixes.iter().map(|p| st.bytes(&format!("{p}.{suffix}"))).collect()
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
            let w_fp4_off = builder.push_filled(total_out * k_half, |dst_w| {
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let raw_q = st.bytes(&format!("{p}.weight"))?;
                    swap_nibbles_into(raw_q, &mut dst_w[cur_row * k_half..(cur_row + out_n) * k_half]);
                    cur_row += out_n;
                }
                Ok(())
            })?;
            let sfb_ue4m3_off = builder.push_filled(total_out * k_blks, |dst_sf| {
                let mut cur_row = 0usize;
                for &p in prefixes {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let raw_bs = st.bytes(&format!("{p}.weight_scale"))?;
                    let unsw = unswizzle_nvfp4_block_scales(raw_bs, out_n, k_blks);
                    par_copy_bytes(&mut dst_sf[cur_row * k_blks..(cur_row + out_n) * k_blks], &unsw);
                    cur_row += out_n;
                }
                Ok(())
            })?;
            let mut all_s2 = Vec::with_capacity(total_out);
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                let ts2 = st.read_f32_vec(&format!("{p}.weight_scale_2"))?[0];
                all_s2.extend(std::iter::repeat(ts2).take(out_n));
            }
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
            bits,
        } if grouped_siblings_match(st, prefixes, &first_spec)? =>
        {
            let mut total_out = 0usize;
            for &p in prefixes {
                let (rows, cols) = st.linear_logical_shape(p)?;
                if cols != in_features {
                    bail!("Grouped sibling {p} has {cols} inputs, expected {in_features}");
                }
                total_out += rows;
            }
            let row_bytes = in_features * bits / 8;
            let n_groups = in_features / group_size;
            let w_q4_off = builder.push_joined(total_out * row_bytes, &sibling_bytes("weight")?);
            let s_rel_e4m3_off =
                builder.push_joined(total_out * n_groups, &sibling_bytes("weight_s_rel")?);
            let mut all_s_chan = Vec::with_capacity(total_out);
            for &p in prefixes {
                all_s_chan.extend_from_slice(&st.read_f32_vec(&format!("{p}.weight_s_channel"))?);
            }
            let s_channel_f32_off = builder.push_pod(&all_s_chan);
            let codebook_f32_off = pack_grouped_codebook(st, prefixes[0], bits, builder)?;
            let (bias_f32_off, bias_out_off) = pack_opt_biases(total_out, builder)?;
            let svd = pack_combined_svd_residuals(st, prefixes, in_features, total_out, compute_dtype, builder)?;
            Ok(LinearSpec {
                out_features: total_out,
                in_features,
                encoding: LinearEncoding::W4A8ConvRot {
                    bits,
                    group_size,
                    convrot_groupsize,
                    w_q4_off,
                    s_rel_e4m3_off,
                    s_channel_f32_off,
                    codebook_f32_off,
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
            let w_off = builder.push_joined(total_out * in_features, &sibling_bytes("weight")?);
            let mut all_sc = Vec::with_capacity(total_out);
            for &p in prefixes {
                let (out_n, _) = st.linear_logical_shape(p)?;
                let sc = read_fp8_weight_scale_vec(st, p)?;
                if sc.len() == 1 {
                    all_sc.extend(std::iter::repeat(sc[0]).take(out_n));
                } else {
                    all_sc.extend_from_slice(&sc);
                }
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
            let w_e4m3_off =
                builder.push_joined(total_out * in_features, &sibling_bytes("weight")?);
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
            if gguf_blocks_run_in_place(ggml_type)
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
            let w_blocks_off =
                builder.push_joined(total_out * row_bytes, &sibling_bytes("weight")?);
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
            let w_off = builder.push_joined(total_w_bytes, &sibling_bytes("weight")?);
            let mut all_sc = Vec::with_capacity(total_out);
            let mut all_bias = Vec::new();
            for &p in prefixes {
                let m = st.meta(&format!("{p}.weight"))?;
                let out_n = m.shape[0];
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
            let w_len = total_out * in_features * elem_sz;
            // Siblings the file holds as the BF16 or F16 they are packed as, every one, are
            // pushed from the file, end to end. With one that is converted, each is
            // written into the reservation.
            let all_stored = matches!(target_dt, DType::BF16 | DType::F16)
                && prefixes.iter().all(|p| {
                    matches!(st.module_quant_spec(p), Ok(QuantSpec::Unquantized(dt)) if dt == target_dt)
                });
            let stored = if all_stored {
                let keys: Vec<String> = prefixes.iter().map(|p| format!("{p}.weight")).collect();
                in_file_of(&*builder, st, &keys)?
                    .filter(|parts| parts.iter().map(|raw| raw.len()).sum::<usize>() == w_len)
            } else {
                None
            };
            let convert = |dst_w: &mut [u8]| -> Result<()> {
                let mut cur_w = 0usize;
                for &p in prefixes {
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
                }
                Ok(())
            };
            let w_off = match stored {
                Some(parts) => builder.push_joined(w_len, &parts),
                None => builder.push_filled(w_len, convert)?,
            };
            let mut all_b = Vec::new();
            for &p in prefixes {
                let m = st.meta(&format!("{p}.weight"))?;
                let out_n = m.shape[0];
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
        _ => pack_mixed_siblings(prefixes, in_features, |p| {
            pack_linear(st, p, compute_dtype, None, builder)
        }),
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
    let start = builder.next_offset();
    let spec =
        pack_combined_linears_col_sharded_pieces(st, prefixes, &[], rank, world_size, compute_dtype, builder)?;
    note_linear_op(builder, start, &spec);
    Ok(spec)
}

/// Rank `rank`'s rows of each of `weights`, whose rows divide evenly among `world_size`
/// ranks: one run of each weight's bytes.
fn rank_rows<'a>(weights: &[&'a [u8]], rank: usize, world_size: usize) -> Vec<&'a [u8]> {
    let rows = |w: &&'a [u8]| {
        let local = w.len() / world_size;
        &w[rank * local..(rank + 1) * local]
    };
    weights.iter().map(rows).collect()
}

// An output split takes whole rows. An input split takes the same column range
// from both bit planes and the matching scale groups, without expanding the codes.
fn pack_grouped_shard(
    st: &SafetensorsFile,
    prefixes: &[&str],
    rank: usize,
    world_size: usize,
    split_inputs: bool,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    let first = prefixes[0];
    let QuantSpec::AsymW4A8Int8 { bits, group_size, convrot_groupsize } = st.module_quant_spec(first)? else {
        bail!("Cannot combine mixed grouped shards at {first}");
    };
    let (_, k) = st.linear_logical_shape(first)?;
    let local_k = if split_inputs { k / world_size } else { k };
    let alignment = if bits == 6 { 32 } else { 64 };
    if local_k % alignment != 0 || local_k % group_size != 0 || local_k % convrot_groupsize != 0 {
        bail!("W{bits}A8 input shard at {first} splits a plane, scale or rotation group");
    }
    let mut weights = Vec::new();
    let mut scales = Vec::new();
    let mut channels = Vec::new();
    let mut biases = Vec::new();
    let has_bias = (!split_inputs || rank == 0) && prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));
    for &p in prefixes {
        let (n, cols) = st.linear_logical_shape(p)?;
        if cols != k || (!split_inputs && n % world_size != 0)
            || ["svd_down", "proj_down", "lora_down"].iter().any(|key| st.contains(&format!("{p}.{key}")))
        {
            bail!("Incompatible grouped tensor shard at {p}");
        }
        let rows = if split_inputs { 0..n } else { rank * (n / world_size)..(rank + 1) * (n / world_size) };
        channels.extend_from_slice(&st.read_f32_vec(&format!("{p}.weight_s_channel"))?[rows.clone()]);
        if has_bias {
            let key = format!("{p}.bias");
            if st.contains(&key) {
                biases.extend_from_slice(&st.read_f32_vec(&key)?[rows]);
            } else {
                biases.resize(channels.len(), 0.0);
            }
        }
        weights.push(st.bytes(&format!("{p}.weight"))?);
        scales.push(st.bytes(&format!("{p}.weight_s_rel"))?);
    }
    let n = channels.len();
    let row = local_k * bits / 8;
    let groups = local_k / group_size;
    let (w_q4_off, s_rel_e4m3_off) = if split_inputs {
        let low = local_k * (if bits == 3 { 2 } else { 4 }) / 8;
        let high = row - low;
        let upper = world_size * low + rank * high;
        let weight = builder.push_filled(n * row, |dst| {
            for (out, src) in dst.chunks_exact_mut(row).zip(weights[0].chunks_exact(row * world_size)) {
                out[..low].copy_from_slice(&src[rank * low..(rank + 1) * low]);
                out[low..].copy_from_slice(&src[upper..upper + high]);
            }
            Ok(())
        })?;
        let scale = builder.push_filled(n * groups, |dst| {
            for (out, src) in dst.chunks_exact_mut(groups).zip(scales[0].chunks_exact(groups * world_size)) {
                out.copy_from_slice(&src[rank * groups..(rank + 1) * groups]);
            }
            Ok(())
        })?;
        (weight, scale)
    } else {
        (builder.push_joined(n * row, &rank_rows(&weights, rank, world_size)),
         builder.push_joined(n * groups, &rank_rows(&scales, rank, world_size)))
    };
    Ok(LinearSpec {
        out_features: n,
        in_features: local_k,
        encoding: LinearEncoding::W4A8ConvRot {
            bits, group_size, convrot_groupsize, w_q4_off, s_rel_e4m3_off,
            s_channel_f32_off: builder.push_pod(&channels),
            codebook_f32_off: pack_grouped_codebook(st, first, bits, builder)?,
            bias_f32_off: has_bias.then(|| builder.push_pod(&biases)),
            bias_out_off: None,
            svd: None,
        },
    })
}

fn pack_combined_linears_col_sharded_pieces(
    st: &SafetensorsFile,
    prefixes: &[&str],
    fused_widths: &[usize],
    rank: usize,
    world_size: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
    use anyhow::Context;

    if prefixes.is_empty() || rank >= world_size {
        bail!("Invalid projection shard {rank} of {world_size}");
    }
    let first_spec = st.module_quant_spec(prefixes[0])?;
    let (_, in_features) = st.linear_logical_shape(prefixes[0])?;
    let mixed_tela = prefixes.len() > 1 && prefixes.iter().any(|p| st.contains(&format!("{p}.q_weight")));
    if mixed_tela || !fused_widths.is_empty() {
        // The dense fallback converts storage values, not block scales or residuals.
        for &p in prefixes {
            match st.module_quant_spec(p)? {
                QuantSpec::TelaW4A8 { .. } => continue,
                QuantSpec::AsymW4A8Int8 { bits: 3 | 5 | 6, .. } if fused_widths.is_empty() => {}
                QuantSpec::Unquantized(_) | QuantSpec::Int8Tensorwise { .. }
                | QuantSpec::Float8E4M3 { .. } | QuantSpec::NvFp4 { .. } => {}
                other => bail!("Unsupported column-sharded projection {p}: {other:?}"),
            }
            if ["svd_down", "proj_down", "lora_down"].iter().any(|key| st.contains(&format!("{p}.{key}"))) {
                bail!("Unsupported column-sharded correction at {p}");
            }
        }
    }
    // A Tela projection has its own smoothing and correction, even when its
    // siblings share a different encoding. Pack each with its own metadata.
    if mixed_tela {
        return pack_mixed_siblings(prefixes, in_features, |p| {
            pack_combined_linears_col_sharded(st, &[p], rank, world_size, compute_dtype, builder)
        });
    }
    // Each sibling contributes its own rank-local run, including when all
    // siblings occupy a single stored matrix. Scales and biases follow it.
    let mut runs = Vec::new();
    let mut total_local_out = 0;
    for &p in prefixes {
        let (out_n, k) = st.linear_logical_shape(p)?;
        let widths = if fused_widths.is_empty() { std::slice::from_ref(&out_n) } else { fused_widths };
        if k != in_features || widths.iter().sum::<usize>() != out_n {
            bail!("Incompatible projection shape at {p}");
        }
        let mut offset = 0;
        for &width in widths {
            if width % world_size != 0 {
                bail!("TP column shard: `{p}` width={width} not divisible by world_size={world_size}");
            }
            let local = width / world_size;
            runs.push((p, offset + rank * local, local));
            total_local_out += local;
            offset += width;
        }
    }
    let any_bias = prefixes.iter().any(|p| st.contains(&format!("{p}.bias")));
    let sibling_weights = |stride: usize| -> Result<Vec<&[u8]>> {
        runs.iter().map(|&(p, start, len)| {
            let w = st.bytes(&format!("{p}.weight"))?;
            w.get(start * stride..(start + len) * stride).with_context(|| format!("Short weight at {p}"))
        }).collect()
    };
    if prefixes.iter().any(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::AsymW4A8Int8 { bits: 3 | 5 | 6, .. }))) {
        if grouped_siblings_match(st, prefixes, &first_spec)? {
            return pack_grouped_shard(st, prefixes, rank, world_size, false, builder);
        }
        // Independently fitted W3 tables cannot share the fused kernel's single lookup table.
        return pack_mixed_siblings(prefixes, in_features, |p| {
            if !matches!(st.module_quant_spec(p)?, QuantSpec::AsymW4A8Int8 { bits: 3 | 5 | 6, .. }) {
                bail!("Incompatible grouped tensor shard at {p}");
            }
            let start = builder.next_offset();
            let spec = pack_grouped_shard(st, &[p], rank, world_size, false, builder)?;
            note_linear_op(builder, start, &spec);
            Ok(spec)
        });
    }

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
        QuantSpec::TelaW4A8 { .. } => {
            let rows: Vec<_> = runs.iter().map(|&(_, start, len)| start..start + len).collect();
            tela::pack(st, prefixes[0], &rows, 0..in_features, None, builder)
        }
        QuantSpec::NvFp4 { full_precision_mm }
            if same_pqs
                && prefixes
                    .iter()
                    .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::NvFp4 { .. }))) =>
        {
            let k_half = in_features / 2;
            let k_blks = in_features / 16;
            let w_fp4_off = {
                let (off, dst_w) = builder.alloc_aligned_slice(total_local_out * k_half);
                let mut cur_row = 0usize;
                for &(p, row_start, local_n) in &runs {
                    let raw_q = &st.bytes(&format!("{p}.weight"))?
                        [row_start * k_half..(row_start + local_n) * k_half];
                    swap_nibbles_into(
                        raw_q,
                        &mut dst_w[cur_row * k_half..(cur_row + local_n) * k_half],
                    );
                    cur_row += local_n;
                }
                off
            };
            let mut all_s2 = Vec::with_capacity(total_local_out);
            let mut all_bias = Vec::new();
            let sfb_ue4m3_off = {
                let (off, dst_sf) = builder.alloc_aligned_slice(total_local_out * k_blks);
                let mut cur_row = 0usize;
                for &(p, row_start, local_n) in &runs {
                    let (out_n, _) = st.linear_logical_shape(p)?;
                    let unsw = unswizzle_nvfp4_block_scales(
                        st.bytes(&format!("{p}.weight_scale"))?,
                        out_n,
                        k_blks,
                    );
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
        QuantSpec::Float8E4M3 { full_precision_mm }
            if prefixes
                .iter()
                .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::Float8E4M3 { .. }))) =>
        {
            let mut full_prec = full_precision_mm;
            for &p in prefixes {
                if let QuantSpec::Float8E4M3 { full_precision_mm: fp } = st.module_quant_spec(p)? {
                    full_prec |= fp;
                }
            }
            let w_off = builder.push_joined(
                total_local_out * in_features,
                &sibling_weights(in_features)?,
            );
            let mut all_sc = Vec::with_capacity(total_local_out);
            let mut all_bias = Vec::new();
            for &(p, row_start, local_n) in &runs {
                let sc = read_fp8_weight_scale_vec(st, p)?;
                if sc.len() == 1 {
                    all_sc.extend(std::iter::repeat(sc[0]).take(local_n));
                } else {
                    all_sc.extend_from_slice(&sc[row_start..row_start + local_n]);
                }
                if any_bias {
                    let bk = format!("{p}.bias");
                    if st.contains(&bk) {
                        let bv = st.read_f32_vec(&bk)?;
                        all_bias.extend_from_slice(&bv[row_start..row_start + local_n]);
                    } else {
                        all_bias.extend(std::iter::repeat(0.0f32).take(local_n));
                    }
                }
            }
            let first_val = all_sc[0];
            let all_equal = all_sc.iter().all(|&v| (v - first_val).abs() <= 1e-12);
            let (w_scale_f32_off, w_scale_is_scalar) = if all_equal {
                (builder.push_pod(&[first_val]), true)
            } else {
                (builder.push_pod(&all_sc), false)
            };
            let input_scale_f32_off =
                read_fp8_input_scale_scalar(st, prefixes[0])?.map(|isc| builder.push_pod(&[isc]));
            let (bias_f32_off, bias_out_off) = if any_bias {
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
                (Some(bf32), bout)
            } else {
                (None, None)
            };
            Ok(LinearSpec {
                out_features: total_local_out,
                in_features,
                encoding: LinearEncoding::Fp8E4M3 {
                    w_off,
                    w_scale_f32_off,
                    w_scale_is_scalar,
                    input_scale_f32_off,
                    bias_f32_off,
                    bias_out_off,
                    full_precision_mm: full_prec,
                    svd: None,
                },
            })
        }
        QuantSpec::Int8Tensorwise { convrot_groupsize } => {
            let w_off = builder.push_joined(
                total_local_out * in_features,
                &sibling_weights(in_features)?,
            );
            let mut all_sc = Vec::with_capacity(total_local_out);
            let mut all_bias = Vec::new();

            for &(p, row_start, local_n) in &runs {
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
            // Siblings the file holds as BF16, every one, are pushed from the file: a
            // rank's rows of each are one run of its bytes. With one that is converted,
            // each is written into the reservation.
            let all_stored = prefixes
                .iter()
                .all(|p| matches!(st.module_quant_spec(p), Ok(QuantSpec::Unquantized(DType::BF16))));
            let w_off = if all_stored {
                builder.push_joined(
                    total_local_out * in_features * 2,
                    &sibling_weights(in_features * 2)?,
                )
            } else {
                let (w_off, dst_w) = builder.alloc_aligned_slice(total_local_out * in_features * 2);
                let mut cur_w = 0usize;
                for &(p, start, len) in &runs {
                    let full_bf16 = st.read_bf16_bytes(&format!("{p}.weight"))?;
                    let rows = full_bf16.get(start * in_features * 2..(start + len) * in_features * 2)
                        .with_context(|| format!("Short weight at {p}"))?;
                    par_copy_bytes(&mut dst_w[cur_w..cur_w + rows.len()], rows);
                    cur_w += rows.len();
                }
                w_off
            };
            let mut all_b = Vec::new();
            for &(p, row_start, local_n) in &runs {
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
    let start = builder.next_offset();
    let spec =
        pack_linear_row_sharded_pieces(st, prefix, rank, world_size, compute_dtype, builder)?;
    note_linear_op(builder, start, &spec);
    Ok(spec)
}

fn pack_linear_row_sharded_pieces(
    st: &SafetensorsFile,
    prefix: &str,
    rank: usize,
    world_size: usize,
    compute_dtype: DType,
    builder: &mut impl BlobSink,
) -> Result<LinearSpec> {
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
        QuantSpec::TelaW4A8 { .. } => tela::pack(
            st, prefix, &[0..out_features], k_start..k_start + local_k, None, builder,
        ),
        QuantSpec::AsymW4A8Int8 { bits: 3 | 5 | 6, .. } => {
            pack_grouped_shard(st, &[prefix], rank, world_size, true, builder)
        }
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
                    for (o, &b) in dst_row
                        .iter_mut()
                        .zip(&raw_q[src_off..src_off + local_k_half])
                    {
                        *o = (b << 4) | (b >> 4);
                    }
                });

            let full_k_blks = in_features / 16;
            let local_k_blks = local_k / 16;
            let k_start_blks = k_start / 16;
            let unsw = unswizzle_nvfp4_block_scales(
                st.bytes(&format!("{prefix}.weight_scale"))?,
                out_features,
                full_k_blks,
            );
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
        QuantSpec::Float8E4M3 { full_precision_mm } => {
            if local_k % 16 != 0 {
                bail!("TP row shard: `{prefix}` FP8 local_k={local_k} must be divisible by 16");
            }
            let raw_fp8 = st.bytes(&format!("{prefix}.weight"))?;
            let (w_off, dst_fp8) = builder.alloc_aligned_slice(out_features * local_k);
            dst_fp8
                .par_chunks_mut(local_k)
                .enumerate()
                .for_each(|(row, dst_row)| {
                    let src_off = row * in_features + k_start;
                    dst_row.copy_from_slice(&raw_fp8[src_off..src_off + local_k]);
                });
            let w_sc_vec = read_fp8_weight_scale_vec(st, prefix)?;
            let w_scale_is_scalar = w_sc_vec.len() == 1;
            let w_scale_f32_off = builder.push_pod(&w_sc_vec);
            let input_scale_f32_off =
                read_fp8_input_scale_scalar(st, prefix)?.map(|isc| builder.push_pod(&[isc]));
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
                in_features: local_k,
                encoding: LinearEncoding::Fp8E4M3 {
                    w_off,
                    w_scale_f32_off,
                    w_scale_is_scalar,
                    input_scale_f32_off,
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

/// The state of `backend`'s device memory pool, with the bytes kernels allocated outside it.
pub fn pool_stats(backend: &CudaBackend) -> dinkster_hal::PoolStats {
    dinkster_hal::pool::set_kernel_fallback_probe(
        dinkster_kernels::cutlass_fallback_workspace_bytes,
    );
    backend.pool().stats()
}

pub mod block_pipeline;
pub mod linear_exec;
pub mod multigpu_primitives;
mod resident_weights;
pub mod streamer;
mod weight_arena;
pub use weight_arena::{
    finish_weight_row_tiles_on_arrival, merge_weight_row_tile_on_arrival, weight_bytes_in_use,
    weights_at_once, weights_in_use,
};

pub use block_pipeline::*;
pub use linear_exec::*;
pub use multigpu_primitives::*;
pub use resident_weights::{PinnedWeights, ResidentWeights};
pub use shared_host::clear_shared_checkpoint_registry;
pub use streamer::*;

#[cfg(test)]
mod quant_seams_tests;
