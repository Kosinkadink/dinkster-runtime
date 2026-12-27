//! Static LoRA weight merging for the weight arena.
//!
//! Default LoRA execution in `dinkster-runtime` is low-rank bypass (`AdapterHookRuntime`).
//! When static LoRA merging is opted into for unscheduled `ModelPatcher` patches, two storage
//! modes are supported on `WeightArena`:
//!
//! 1. `StaticLoraStorageMode::OnArrival` (ComfyUI's dynamic-VRAM way, `resolve_cast_module_with_vbar`
//!    in `comfy/ops.py`): unmerged packed weights stay in `WeightArena`'s host copy alongside
//!    pre-converted BF16 LoRA factors in host memory. Resident blocks are merged once when
//!    placed on the device; streamed blocks (or streamed operations under `OpPaging`) are
//!    merged in place on the GPU each time they arrive from the unmerged host copy. Evicted
//!    base weights and adapter factors can be read again from their respective files.
//! 2. `StaticLoraStorageMode::MergedHost`: merges into `WeightArena`'s host copy (and any
//!    resident device slices) and frees the converted LoRA factors immediately after merging so
//!    streaming pays zero per-step merge cost. Changing or removing LoRAs re-reads only the
//!    affected linear weights from the checkpoint `SafetensorsFile`. A merged block can be
//!    given back when host memory runs short like any other: the checkpoint path and the hooks
//!    are kept, and before the model next runs the block is read from the checkpoint and
//!    merged again.

use crate::adapter_hooks::{open_lora_sources, AdapterHookSpec, OpenedLoraSource};
use crate::shared_host::{AccountedHostBuffer, DiskSourceStamp, NEXT_SHARED_HOST_ID};
use crate::{par_copy_bytes, read_fp8_weight_scale_vec, LinearEncoding, LinearSpec};
use anyhow::{bail, Context, Result};
use dinkster_hal::{
    CudaBackend, DType, HostRamPool, HostRamReclaimer, ManagedWorkspace, PinnedHostBuffer,
};
use dinkster_kernels::{dk_add_inplace_bf16, dk_dequant_convrot_i8_to_bf16, dk_rotate_quant_bf16_to_i8, dk_scale_bf16};
use dinkster_safetensors::{
    deterministic_layer_seed, release_open_file_pages, LoraPair,
    QuantSpec, SafetensorsFile,
};
use half::{bf16, f16};
use rayon::prelude::*;
use std::collections::{BTreeSet, HashSet};
use std::ffi::c_void;
use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// Keep the base and adapter product in separate BF16 tiles until addition, as in DynamicVRAM.
const MERGE_ROW_CHUNK: usize = 2048;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticLoraStorageMode {
    OnArrival,
    MergedHost,
}

impl StaticLoraStorageMode {
    pub fn from_name(name: &str) -> Result<Option<Self>> {
        match name.trim() {
            "" | "bypass" | "none" | "off" => Ok(None),
            "on_arrival" | "comfy" | "arrival" => Ok(Some(Self::OnArrival)),
            "merged_host" | "host" => Ok(Some(Self::MergedHost)),
            other => bail!(
                "unknown static LoRA merge mode '{other}' (expected 'bypass', 'on_arrival', or 'merged_host')"
            ),
        }
    }
}

/// Describes one packed linear layer inside a `WeightArena` block eligible for static LoRA merge.
#[derive(Debug, Clone)]
pub struct StaticLoraLayerSite {
    pub block_idx: usize,
    pub checkpoint_prefix: String,
    pub spec: LinearSpec,
}

impl StaticLoraLayerSite {
    /// `(span_start, span_end)` of all bytes this layer's merge modifies inside its block.
    pub fn modified_span(&self) -> Option<(usize, usize)> {
        let n = self.spec.out_features;
        let k = self.spec.in_features;
        match self.spec.encoding {
            LinearEncoding::Int8ConvRot {
                w_off, scale_off, ..
            } => {
                let w_end = w_off + n * k;
                let sc_end = scale_off + n * 4;
                Some((w_off.min(scale_off), w_end.max(sc_end)))
            }
            LinearEncoding::Dense {
                dtype: DType::BF16,
                w_off,
                ..
            } => Some((w_off, w_off + n * k * 2)),
            _ => None,
        }
    }
}

/// Converts `pair.lora_a` (`[rank, k]`) into row-major `a_t_bf16` (`[k, rank]`, `down^T` in BF16
/// without folding `alpha / rank`) and `pair.lora_b` (`[n, rank]`) into row-major `b_bf16`
/// (`[n, rank]`, `up` in BF16).
fn extract_unfolded_bf16_b_and_at(pair: &LoraPair<'_>, dst_b: &mut [u8], dst_at: &mut [u8]) -> Result<()> {
    let r = pair.rank;
    let n = pair.out_features;
    let k = pair.in_features;
    if dst_b.len() < n * r * 2 || dst_at.len() < k * r * 2 {
        bail!("LoRA factor destination slice too small");
    }
    let b_bf16: &mut [bf16] = bytemuck::cast_slice_mut(&mut dst_b[..n * r * 2]);
    pair.write_bf16_b_strided_into(b_bf16, r, 0)?;

    let at_bf16: &mut [bf16] = bytemuck::cast_slice_mut(&mut dst_at[..k * r * 2]);
    match pair.lora_a_dtype {
        DType::BF16 => {
            let src: &[bf16] = bytemuck::cast_slice(&pair.lora_a_bytes[..r * k * 2]);
            for rr in 0..r {
                let src_row = &src[rr * k..(rr + 1) * k];
                for col in 0..k {
                    at_bf16[col * r + rr] = src_row[col];
                }
            }
        }
        DType::F16 => {
            let src: &[f16] = bytemuck::cast_slice(&pair.lora_a_bytes[..r * k * 2]);
            for rr in 0..r {
                let src_row = &src[rr * k..(rr + 1) * k];
                for col in 0..k {
                    at_bf16[col * r + rr] = bf16::from_f32(src_row[col].to_f32());
                }
            }
        }
        DType::F32 => {
            let src: &[f32] = bytemuck::cast_slice(&pair.lora_a_bytes[..r * k * 4]);
            for rr in 0..r {
                let src_row = &src[rr * k..(rr + 1) * k];
                for col in 0..k {
                    at_bf16[col * r + rr] = bf16::from_f32(src_row[col]);
                }
            }
        }
        other => bail!("Unsupported LoRA A dtype {other:?}"),
    }
    Ok(())
}

#[derive(Debug, Clone)]
pub(crate) struct FactorSlice {
    /// Which of the plan's LoRAs the pair comes from.
    pub hook: usize,
    pub rank: usize,
    pub scale: f32,
    pub b_off: usize,
    pub at_off: usize,
}

#[derive(Debug, Clone)]
pub(crate) struct ActiveOnArrivalSite {
    pub site_idx: usize,
    pub checkpoint_prefix: String,
    pub spec: LinearSpec,
    pub span_start: usize,
    pub span_end: usize,
    pub factors: Vec<FactorSlice>,
}

/// The LoRAs something was made from, and the size and modification time of their files then.
#[derive(Clone)]
pub(crate) struct LoraSource {
    pub(crate) hooks: Vec<AdapterHookSpec>,
    files: Vec<DiskSourceStamp>,
}

impl LoraSource {
    fn paths(hooks: &[AdapterHookSpec]) -> impl Iterator<Item = &std::path::PathBuf> {
        hooks.iter().flat_map(|h| match &h.file_pairs {
            Some(pairs) => pairs.files(),
            None => std::slice::from_ref(&h.path),
        })
    }

    /// Fails when a LoRA file cannot be found.
    pub(crate) fn capture(hooks: &[AdapterHookSpec]) -> Result<Self> {
        let files = Self::paths(hooks)
            .map(|path| DiskSourceStamp::capture(path))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            hooks: hooks.to_vec(),
            files,
        })
    }

    /// Check the paths we will reopen, including links that may now point elsewhere.
    pub(crate) fn verify(&self) -> Result<()> {
        for (path, stamp) in Self::paths(&self.hooks).zip(&self.files) {
            if std::fs::canonicalize(path)? != stamp.canonical_path {
                anyhow::bail!("LoRA path '{}' changed on disk; reload the model", path.display());
            }
            stamp.verify()?;
        }
        Ok(())
    }
}

/// The host copy of an `OnArrivalPlan`'s LoRA factors, which the device copy is made from.
/// It is kept while host memory allows. `HostRamPool` counts it and takes it when host
/// memory is short, and the plan builds it again from the LoRA files at its next upload.
pub(crate) struct HostFactors {
    id: usize,
    last_tick: AtomicU64,
    admission_holds: AtomicUsize,
    /// Locked for as long as an upload reads the copy, so the pool never takes it mid-copy.
    buf: Mutex<Option<Arc<AccountedHostBuffer>>>,
}

impl HostFactors {
    fn new(buf: PinnedHostBuffer) -> Arc<Self> {
        let pool = HostRamPool::global();
        let this = Arc::new(Self {
            id: NEXT_SHARED_HOST_ID.fetch_add(1, Ordering::Relaxed),
            last_tick: AtomicU64::new(pool.next_tick()),
            admission_holds: AtomicUsize::new(0),
            buf: Mutex::new(Some(AccountedHostBuffer::new(buf))),
        });
        let as_reclaimer: Arc<dyn HostRamReclaimer> = this.clone();
        pool.register_holder(Arc::downgrade(&as_reclaimer));
        this
    }
}

impl dinkster_hal::HostWeightOwner for HostFactors {
    fn admission_holds(&self) -> &AtomicUsize {
        &self.admission_holds
    }
}

impl HostRamReclaimer for HostFactors {
    fn host_holder_id(&self) -> usize {
        self.id
    }

    fn last_used_tick(&self) -> u64 {
        self.last_tick.load(Ordering::Relaxed)
    }

    fn is_active_in_dma(&self) -> bool {
        self.buf.try_lock().is_err()
    }

    fn can_evict_to_disk(&self) -> bool {
        true
    }

    fn held_host_bytes(&self) -> usize {
        // An upload may itself request reclamation. Never wait for its buffer.
        match self.buf.try_lock().as_deref() {
            Ok(Some(buf)) => buf.accounted_bytes(),
            _ => 0,
        }
    }

    fn registered_pinned_bytes(&self) -> usize {
        match self.buf.try_lock().as_deref() {
            Ok(Some(buf)) if buf.is_registered() => buf.accounted_bytes(),
            _ => 0,
        }
    }

    fn unregister_pinned_bytes(&self, target_bytes: usize) -> usize {
        match self.buf.try_lock().as_deref() {
            Ok(Some(buf)) if target_bytes > 0 && buf.is_registered() => buf.inner().unregister_shared(),
            _ => 0,
        }
    }

    fn evict_host_to_disk(&self, target_bytes: usize) -> usize {
        if target_bytes == 0 {
            return 0;
        }
        let Ok(mut held) = self.buf.try_lock() else {
            return 0;
        };
        if self.admission_holds.load(Ordering::Acquire) != 0 {
            return 0;
        }
        held.take().map_or(0, |buf| buf.accounted_bytes())
    }
}

/// Builds the host copy of the factors of `sites_by_block`: each pair read from its LoRA and
/// written at the offsets its `FactorSlice` names, as BF16 `B` and `A^T`.
fn build_host_factors(
    backend: &CudaBackend,
    sources: &[OpenedLoraSource],
    sites_by_block: &[Vec<ActiveOnArrivalSite>],
    bytes: usize,
) -> Result<PinnedHostBuffer> {
    struct Job<'a> {
        pair: LoraPair<'a>,
        b_off: usize,
        b_len: usize,
        at_off: usize,
        at_len: usize,
    }
    let mut jobs: Vec<Job<'_>> = Vec::new();
    for site in sites_by_block.iter().flatten() {
        let (n, k) = (site.spec.out_features, site.spec.in_features);
        for f in &site.factors {
            let pair = sources[f.hook]
                .get_pair(&site.checkpoint_prefix)?
                .filter(|p| p.rank == f.rank && p.out_features == n && p.in_features == k)
                .with_context(|| {
                    format!("a LoRA no longer holds the pair it gave for '{}'", site.checkpoint_prefix)
                })?;
            jobs.push(Job {
                pair,
                b_off: f.b_off,
                b_len: n * f.rank * 2,
                at_off: f.at_off,
                at_len: k * f.rank * 2,
            });
        }
    }
    let mut pinned = PinnedHostBuffer::alloc_huge_unpinned(bytes)?;
    let base_addr = pinned.as_mut_slice().as_mut_ptr() as usize;
    jobs.par_iter().try_for_each(|job| -> Result<()> {
        unsafe {
            let dst_b = std::slice::from_raw_parts_mut((base_addr + job.b_off) as *mut u8, job.b_len);
            let dst_at = std::slice::from_raw_parts_mut((base_addr + job.at_off) as *mut u8, job.at_len);
            extract_unfolded_bf16_b_and_at(&job.pair, dst_b, dst_at)
        }
    })?;
    backend.bind_thread();
    pinned.try_register_cuda();
    Ok(pinned)
}

pub(crate) struct OnArrivalPlan {
    host: Arc<HostFactors>,
    /// The LoRAs the factors come from, to build the host copy again.
    source: LoraSource,
    pub factors_bytes_len: usize,
    pub dev_factors_uploaded: bool,
    pub sites_by_block: Vec<Vec<ActiveOnArrivalSite>>,
    /// Indexed by `site_idx`: whether the resident device copy currently holds merged bytes.
    pub resident_merged: Vec<bool>,
    /// Indexed by `site_idx`: last `OpPaging` page generation merged for this site.
    pub op_merged_gen: Vec<u64>,
    pub max_scratch_bytes: usize,
}

impl OnArrivalPlan {
    /// Copies the factors to `dev` and waits for the copy, so the host copy is free to be
    /// given back at any time afterwards. Builds the host copy again from the LoRA files
    /// when it was given back.
    pub(crate) fn upload_factors(&mut self, backend: &CudaBackend, dev: &ManagedWorkspace) -> Result<()> {
        let pool = HostRamPool::global();
        let mut held = self.host.buf.lock().unwrap();
        if held.is_none() {
            self.source
                .verify()
                .context("a LoRA file changed since its factors were read for the merge on arrival")?;
            pool.ensure_host_ram_budget(self.factors_bytes_len, self.host.id);
            let began = std::time::Instant::now();
            let (sources, opened_files) = open_lora_sources(&self.source.hooks)?;
            let buf = build_host_factors(backend, &sources, &self.sites_by_block, self.factors_bytes_len)?;
            drop(sources);
            if opened_files {
                release_open_file_pages();
            }
            if std::env::var("DK_ARENA_TRACE").as_deref() == Ok("1") {
                eprintln!(
                    "[lora] read {} MiB of factors from the LoRA files again in {:.0} ms",
                    self.factors_bytes_len >> 20,
                    began.elapsed().as_secs_f64() * 1e3
                );
            }
            pool.note_reload(buf.host_mapped_bytes());
            *held = Some(AccountedHostBuffer::new(buf));
        }
        self.host.last_tick.store(pool.next_tick(), Ordering::Relaxed);
        let buf = held.as_ref().expect("the host copy was just made");
        dev.copy_from_host_async(
            0,
            &buf.as_slice()[..self.factors_bytes_len],
            backend.compute_stream(),
        )?;
        backend.sync_compute()?;
        self.dev_factors_uploaded = true;
        Ok(())
    }
}

fn merge_buffer_bytes(rows: usize, k: usize) -> usize {
    2 * (rows.min(MERGE_ROW_CHUNK) * k * size_of::<bf16>()).next_multiple_of(256)
}

/// Merges LoRA factors in place on rows `row_start .. row_start + row_count` of
/// `(block_dev_ptr + w_off, + scale_off)` (or `custom_i8_scales_ptr` when row-tiling an INT8 op
/// through a small `OpPaging` ring). `dev_factors` holds the pre-uploaded BF16 `(B, A^T)` slices.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn merge_rows_in_place_on_gpu(
    backend: &CudaBackend,
    ws: &mut ManagedWorkspace,
    dev_factors: &ManagedWorkspace,
    block_dev_ptr: *mut u8,
    checkpoint_prefix: &str,
    spec: &LinearSpec,
    row_start: usize,
    row_count: usize,
    custom_i8_scales_ptr: Option<*mut f32>,
    factors: &[FactorSlice],
    _stream: *mut c_void,
) -> Result<()> {
    if factors.is_empty() || row_count == 0 {
        return Ok(());
    }
    let stream = backend.compute_stream();
    let k = spec.in_features;

    match spec.encoding {
        LinearEncoding::Int8ConvRot {
            group_size,
            w_off,
            scale_off,
            ..
        } => {
            let chunk_cap = row_count.min(MERGE_ROW_CHUNK);
            let bytes = merge_buffer_bytes(row_count, k);
            ws.fit(bytes)?;
            let weights = ws.ptr_offset(0);
            let delta = ws.ptr_offset(bytes / 2);

            let base_seed = deterministic_layer_seed(checkpoint_prefix);
            let end_row = row_start + row_count;
            let mut r0 = row_start;
            while r0 < end_row {
                let rows = (end_row - r0).min(chunk_cap);
                let w_ptr = block_dev_ptr.add(w_off + r0 * k);
                let sc_ptr = match custom_i8_scales_ptr {
                    Some(p) => p.add(r0 - row_start),
                    None => block_dev_ptr.add(scale_off + r0 * 4) as *mut f32,
                };
                dk_dequant_convrot_i8_to_bf16(
                    w_ptr as *const i8,
                    sc_ptr as *const f32,
                    0,
                    weights,
                    rows as i64,
                    k as i64,
                    group_size as i32,
                    stream,
                );

                for f in factors {
                    if f.scale == 0.0 {
                        continue;
                    }
                    let b_dev = dev_factors.ptr_offset(f.b_off + r0 * f.rank * 2);
                    let at_dev = dev_factors.ptr_offset(f.at_off);
                    backend.gemm_float_raw(
                        b_dev,
                        at_dev,
                        std::ptr::null(),
                        delta,
                        rows,
                        k,
                        f.rank,
                        DType::BF16,
                        1.0,
                        0.0,
                    )?;
                    let elements = (rows * k) as i64;
                    if f.scale != 1.0 {
                        dk_scale_bf16(delta, f.scale, elements, stream);
                    }
                    dk_add_inplace_bf16(weights, delta, elements, stream);
                }

                let chunk_seed = if base_seed == 0 {
                    0
                } else {
                    base_seed.wrapping_add((r0 * k) as u64)
                };
                dk_rotate_quant_bf16_to_i8(
                    weights,
                    w_ptr as *mut i8,
                    sc_ptr,
                    rows as i64,
                    k as i64,
                    group_size as i32,
                    chunk_seed,
                    stream,
                );
                r0 += rows;
            }
        }
        LinearEncoding::Dense {
            dtype: DType::BF16,
            w_off,
            ..
        } => {
            let w_ptr = block_dev_ptr.add(w_off + row_start * k * 2) as *mut c_void;
            for f in factors {
                if f.scale == 0.0 {
                    continue;
                }
                let b_dev = dev_factors.ptr_offset(f.b_off + row_start * f.rank * 2);
                let at_dev = dev_factors.ptr_offset(f.at_off);
                backend.gemm_float_raw(
                    b_dev,
                    at_dev,
                    std::ptr::null(),
                    w_ptr,
                    row_count,
                    k,
                    f.rank,
                    DType::BF16,
                    f.scale,
                    1.0,
                )?;
            }
        }
        _ => {}
    }
    Ok(())
}

/// Ensures `dev_factors` is active, sized to `oa.factors_bytes_len`, and populated on the GPU.
/// When pre-sized by `ensure_on_arrival_scratch_unlocked`, this is a zero-driver-call no-op.
pub(crate) fn ensure_dev_factors_ready(
    backend: &CudaBackend,
    dev_factors: &mut ManagedWorkspace,
    oa: &mut OnArrivalPlan,
) -> Result<()> {
    if oa.factors_bytes_len == 0 {
        return Ok(());
    }
    let was_active = dev_factors.take_active();
    let moved = dev_factors.fit(oa.factors_bytes_len)?;
    if !was_active || moved || !oa.dev_factors_uploaded {
        oa.upload_factors(backend, dev_factors)?;
    }
    Ok(())
}

/// Whole-site wrapper around `merge_rows_in_place_on_gpu`.
#[allow(clippy::too_many_arguments)]
pub(crate) unsafe fn merge_site_in_place_on_gpu(
    backend: &CudaBackend,
    ws: &mut ManagedWorkspace,
    dev_factors: &ManagedWorkspace,
    block_dev_ptr: *mut u8,
    checkpoint_prefix: &str,
    spec: &LinearSpec,
    factors: &[FactorSlice],
    stream: *mut c_void,
) -> Result<()> {
    merge_rows_in_place_on_gpu(
        backend,
        ws,
        dev_factors,
        block_dev_ptr,
        checkpoint_prefix,
        spec,
        0,
        spec.out_features,
        None,
        factors,
        stream,
    )
}

/// The checkpoint and the LoRA files a `MergedHost` merge was made from.
#[derive(Clone)]
pub(crate) struct MergedHostSource {
    pub(crate) ckpt: std::path::PathBuf,
    pub(crate) loras: LoraSource,
}

impl MergedHostSource {
    /// Fails when a LoRA file cannot be found.
    pub(crate) fn capture(ckpt: &Path, hooks: &[AdapterHookSpec]) -> Result<Self> {
        Ok(Self {
            ckpt: ckpt.to_path_buf(),
            loras: LoraSource::capture(hooks)?,
        })
    }

    /// Fails when a LoRA file changed since the merge: blocks that kept the merge would no
    /// longer match blocks merged again.
    pub(crate) fn verify(&self) -> Result<()> {
        self.loras
            .verify()
            .context("a LoRA file changed since it was merged into weights that were given back")
    }
}

/// Controller owned by `WeightArena` to manage `OnArrival` and `MergedHost` static LoRA states.
pub(crate) struct StaticLoraArenaController {
    backend: Arc<CudaBackend>,
    num_blocks: usize,
    sites: Vec<StaticLoraLayerSite>,
    on_arrival: Option<OnArrivalPlan>,
    merged_host_dirty: HashSet<usize>,
    /// What the `MergedHost` merge in the arena was made from, to make it again in a block
    /// that was given back.
    merged_host_source: Option<MergedHostSource>,
    // A failed write must restore the last successful adapter before any pass can run.
    pub(crate) restore_pending: bool,
    pub(crate) ws: ManagedWorkspace,
    pub(crate) dev_factors: ManagedWorkspace,
}

impl StaticLoraArenaController {
    pub(crate) fn new(
        backend: &Arc<CudaBackend>,
        num_blocks: usize,
        sites: Vec<StaticLoraLayerSite>,
    ) -> Self {
        Self {
            backend: Arc::clone(backend),
            num_blocks,
            sites,
            on_arrival: None,
            merged_host_dirty: HashSet::new(),
            merged_host_source: None,
            restore_pending: false,
            ws: ManagedWorkspace::new(backend),
            dev_factors: ManagedWorkspace::new(backend),
        }
    }

    pub(crate) fn has_on_arrival(&self) -> bool {
        self.on_arrival.is_some()
    }

    pub(crate) fn arrival_modules(&self) -> HashSet<String> {
        self.on_arrival.iter().flat_map(|plan| plan.sites_by_block.iter().flatten())
            .map(|site| site.checkpoint_prefix.clone()).collect()
    }

    pub(crate) fn factor_owner(&self) -> Option<Arc<dyn dinkster_hal::HostWeightOwner>> {
        Some(self.on_arrival.as_ref()?.host.clone())
    }

    pub(crate) fn has_merged_host_dirty(&self) -> bool {
        !self.merged_host_dirty.is_empty()
    }

    /// Whether an adapter is merged into the weights, on the device as they arrive or on
    /// the host, or a merge that failed is still to be undone. Sites alone merge nothing.
    pub(crate) fn merges_adapters(&self) -> bool {
        self.on_arrival.is_some()
            || !self.merged_host_dirty.is_empty()
            || self.merged_host_source.is_some()
            || self.restore_pending
    }

    pub(crate) fn merged_host_source(&self) -> Option<&MergedHostSource> {
        self.merged_host_source.as_ref()
    }

    pub(crate) fn clear_on_arrival(&mut self) -> Option<OnArrivalPlan> {
        self.ws.leave_idle();
        self.dev_factors.leave_idle();
        self.on_arrival.take()
    }

    /// Lets the LoRA factors on the device and the merge scratch go to whoever asks for
    /// device memory. For an arena that holds no weights on the device.
    pub(crate) fn leave_idle(&mut self) {
        self.ws.leave_idle();
        self.dev_factors.leave_idle();
    }

    /// Gives the LoRA factors on the device and the merge scratch back now; returns the
    /// bytes freed.
    pub(crate) fn release_scratch(&mut self) -> usize {
        self.ws.release().unwrap_or(0) + self.dev_factors.release().unwrap_or(0)
    }

    pub(crate) fn on_arrival_plan_mut(
        &mut self,
    ) -> Option<(
        &CudaBackend,
        &mut ManagedWorkspace,
        &mut ManagedWorkspace,
        &mut OnArrivalPlan,
    )> {
        let be = &*self.backend;
        let ws = &mut self.ws;
        let df = &mut self.dev_factors;
        self.on_arrival.as_mut().map(|p| (be, ws, df, p))
    }

    pub(crate) fn sites_for_block_matching_weight_off(
        &self,
        block_idx: usize,
        weight_off: usize,
    ) -> Option<&ActiveOnArrivalSite> {
        let oa = self.on_arrival.as_ref()?;
        oa.sites_by_block
            .get(block_idx)?
            .iter()
            .find(|s| s.spec.weight_offset() == Some(weight_off))
    }

    /// Compiles `hooks` into a compact `OnArrivalPlan` (or `None` when `hooks` matches zero sites).
    pub(crate) fn compile_on_arrival(&self, hooks: &[AdapterHookSpec]) -> Result<(Option<OnArrivalPlan>, usize)> {
        if hooks.is_empty() || self.sites.is_empty() {
            return Ok((None, 0));
        }
        // The files are noted before they are read, so a file that changes while it is read
        // is caught when the factors are read again.
        let source = LoraSource::capture(hooks)?;
        let (sources, opened_files) = open_lora_sources(hooks)?;
        let align = |v: usize| (v + 255) & !255;

        let mut total_bytes = 0usize;
        let mut active_sites_by_block: Vec<Vec<ActiveOnArrivalSite>> =
            (0..self.num_blocks).map(|_| Vec::new()).collect();
        let mut matched_sites = 0usize;
        let mut max_scratch = 0usize;

        for (site_idx, site) in self.sites.iter().enumerate() {
            let Some((span_start, span_end)) = site.modified_span() else {
                continue;
            };
            let n = site.spec.out_features;
            let k = site.spec.in_features;
            let mut factors = Vec::new();
            for (hook, (src, h)) in sources.iter().zip(hooks.iter()).enumerate() {
                if h.strength_model == 0.0 {
                    continue;
                }
                if let Some(pair) = src.get_pair(&site.checkpoint_prefix)? {
                    if pair.in_features == k && pair.out_features == n && pair.rank > 0 {
                        let scale = h.strength_model * pair.scale;
                        if scale == 0.0 {
                            continue;
                        }
                        let b_len = n * pair.rank * 2;
                        let at_len = k * pair.rank * 2;
                        let b_off = total_bytes;
                        total_bytes = align(b_off + b_len);
                        let at_off = total_bytes;
                        total_bytes = align(at_off + at_len);
                        factors.push(FactorSlice {
                            hook,
                            rank: pair.rank,
                            scale,
                            b_off,
                            at_off,
                        });
                    }
                }
            }
            if !factors.is_empty() {
                matched_sites += 1;
                if matches!(site.spec.encoding, LinearEncoding::Int8ConvRot { .. }) {
                    max_scratch = max_scratch.max(merge_buffer_bytes(n, k));
                }
                active_sites_by_block[site.block_idx].push(ActiveOnArrivalSite {
                    site_idx,
                    checkpoint_prefix: site.checkpoint_prefix.clone(),
                    spec: site.spec.clone(),
                    span_start,
                    span_end,
                    factors,
                });
            }
        }

        if matched_sites == 0 {
            if opened_files {
                release_open_file_pages();
            }
            return Ok((None, 0));
        }

        let factors_bytes_len = total_bytes.max(4096);
        HostRamPool::global().ensure_host_ram_budget(factors_bytes_len, usize::MAX);
        let pinned = build_host_factors(&self.backend, &sources, &active_sites_by_block, factors_bytes_len)?;
        drop(sources);
        if opened_files {
            release_open_file_pages();
        }

        Ok((
            Some(OnArrivalPlan {
                host: HostFactors::new(pinned),
                source,
                factors_bytes_len,
                dev_factors_uploaded: false,
                sites_by_block: active_sites_by_block,
                resident_merged: vec![false; self.sites.len()],
                op_merged_gen: vec![0; self.sites.len()],
                max_scratch_bytes: max_scratch,
            }),
            matched_sites,
        ))
    }

    pub(crate) fn install_on_arrival(&mut self, plan: Option<OnArrivalPlan>) {
        self.on_arrival = plan;
    }

    /// Write each matrix and its scales before reusing the transfer buffer. Only the
    /// source and the indices needed to undo a partial write survive a failed merge.
    pub(crate) fn write_merged_host(
        &mut self,
        source: MergedHostSource,
        only_blocks: Option<&HashSet<usize>>,
        mut write: impl FnMut(&[(usize, usize, &[u8])], bool) -> Result<()>,
    ) -> Result<usize> {
        self.backend.bind_thread();
        let (mut plan_opt, matched) = self.compile_on_arrival(&source.loras.hooks)?;
        let mut new_dirty = HashSet::new();
        let mut site_factors: Vec<Option<Vec<FactorSlice>>> = vec![None; self.sites.len()];
        let stream = self.backend.compute_stream();
        if let Some(plan) = plan_opt.as_mut() {
            self.dev_factors.fit(plan.factors_bytes_len)?;
            plan.upload_factors(&self.backend, &self.dev_factors)?;
            for blk_sites in &plan.sites_by_block {
                for s in blk_sites {
                    new_dirty.insert(s.site_idx);
                    site_factors[s.site_idx] = Some(s.factors.clone());
                }
            }
        }

        let to_touch: BTreeSet<usize> = self.merged_host_dirty
            .union(&new_dirty)
            .copied()
            .filter(|&s| only_blocks.map_or(true, |b| b.contains(&self.sites[s].block_idx)))
            .collect();
        if to_touch.is_empty() {
            self.dev_factors.release()?;
            return Ok(0);
        }

        let st = SafetensorsFile::open(&source.ckpt)?;
        let mut dev_stage = ManagedWorkspace::new(&self.backend);
        let mut host_io: Option<PinnedHostBuffer> = None;

        for site_idx in to_touch {
            let site = &self.sites[site_idx];
            let prefix = &site.checkpoint_prefix;
            let n = site.spec.out_features;
            let k = site.spec.in_features;
            let mut commit = |updates: &[(usize, usize, &[u8])]| {
                if self.merged_host_source.is_none() {
                    self.merged_host_source = Some(MergedHostSource::capture(&source.ckpt, &[])?);
                }
                self.merged_host_dirty.insert(site_idx);
                self.restore_pending = true;
                write(updates, !new_dirty.is_empty())
            };

            match (st.module_quant_spec(prefix)?, &site.spec.encoding) {
                (
                    QuantSpec::Int8Tensorwise { .. },
                    LinearEncoding::Int8ConvRot {
                        w_off, scale_off, ..
                    },
                ) => {
                    let raw_q = st.bytes(&format!("{prefix}.weight"))?;
                    let raw_sc = read_fp8_weight_scale_vec(&st, prefix)?;
                    let full_sc: Vec<f32> = if raw_sc.len() == 1 {
                        vec![raw_sc[0]; n]
                    } else {
                        raw_sc
                    };

                    if let Some(ref factors) = site_factors[site_idx] {
                        let w_len = n * k;
                        let sc_len = n * 4;
                        let align = |v: usize| (v + 255) & !255;
                        let total_io = align(w_len) + align(sc_len);
                        if host_io.as_ref().map_or(true, |b| b.as_slice().len() < total_io) {
                            host_io = Some(PinnedHostBuffer::alloc(total_io.max(1 << 20))?);
                        }
                        let io_buf = host_io.as_mut().unwrap();
                        par_copy_bytes(&mut io_buf.as_mut_slice()[..w_len], raw_q);
                        io_buf.as_mut_slice()[align(w_len)..align(w_len) + sc_len]
                            .copy_from_slice(bytemuck::cast_slice(&full_sc));

                        dev_stage.fit(total_io)?;
                        dev_stage.copy_from_host_async(0, &io_buf.as_slice()[..total_io], stream)?;

                        let mut local_spec = site.spec.clone();
                        if let LinearEncoding::Int8ConvRot {
                            w_off: lw,
                            scale_off: lsc,
                            ..
                        } = &mut local_spec.encoding
                        {
                            *lw = 0;
                            *lsc = align(w_len);
                        }
                        unsafe {
                            merge_site_in_place_on_gpu(
                                &self.backend,
                                &mut self.ws,
                                &self.dev_factors,
                                dev_stage.as_ptr() as *mut u8,
                                prefix,
                                &local_spec,
                                factors,
                                stream,
                            )?;
                        }
                        dev_stage.copy_to_host_async(0, &mut io_buf.as_mut_slice()[..total_io], stream)?;
                        self.backend.sync_compute()?;

                        let data = io_buf.as_slice();
                        commit(&[
                            (site.block_idx, *w_off, &data[..w_len]),
                            (site.block_idx, *scale_off, &data[align(w_len)..align(w_len) + sc_len]),
                        ])?;
                    } else {
                        commit(&[
                            (site.block_idx, *w_off, raw_q),
                            (site.block_idx, *scale_off, bytemuck::cast_slice(&full_sc)),
                        ])?;
                    }
                }
                (
                    QuantSpec::Unquantized(_),
                    LinearEncoding::Dense {
                        dtype: DType::BF16,
                        w_off,
                        ..
                    },
                ) => {
                    let w_key = format!("{prefix}.weight");
                    let w_len = n * k * 2;
                    let mut w_out = vec![0u8; w_len];
                    st.write_bf16_into(&w_key, &mut w_out)?;

                    if let Some(ref factors) = site_factors[site_idx] {
                        if host_io.as_ref().map_or(true, |b| b.as_slice().len() < w_len) {
                            host_io = Some(PinnedHostBuffer::alloc(w_len.max(1 << 20))?);
                        }
                        let io_buf = host_io.as_mut().unwrap();
                        par_copy_bytes(&mut io_buf.as_mut_slice()[..w_len], &w_out);
                        dev_stage.fit(w_len)?;
                        dev_stage.copy_from_host_async(0, &io_buf.as_slice()[..w_len], stream)?;

                        let mut local_spec = site.spec.clone();
                        if let LinearEncoding::Dense { w_off: lw, .. } = &mut local_spec.encoding {
                            *lw = 0;
                        }
                        unsafe {
                            merge_site_in_place_on_gpu(
                                &self.backend,
                                &mut self.ws,
                                &self.dev_factors,
                                dev_stage.as_ptr() as *mut u8,
                                prefix,
                                &local_spec,
                                factors,
                                stream,
                            )?;
                        }
                        dev_stage.copy_to_host_async(0, &mut io_buf.as_mut_slice()[..w_len], stream)?;
                        self.backend.sync_compute()?;
                        par_copy_bytes(&mut w_out, &io_buf.as_slice()[..w_len]);
                    }
                    commit(&[(site.block_idx, *w_off, &w_out)])?;
                }
                _ => bail!("checkpoint encoding no longer matches LoRA site {prefix}"),
            }
        }

        drop(site_factors);
        drop(plan_opt);
        drop(host_io);
        dev_stage.release()?;
        self.dev_factors.release()?;
        self.ws.release()?;
        drop(st);
        release_open_file_pages();

        self.merged_host_source = (!new_dirty.is_empty()).then_some(source);
        self.merged_host_dirty = new_dirty;
        self.restore_pending = false;
        Ok(matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adapter_hooks::{FileLoraPairEntry, FileLoraPairs, FileTensorSlice};

    #[test]
    fn admission_protects_only_live_adapter_storage() -> Result<()> {
        // The factors count in the process's host pool, which other tests cap and measure.
        let _device = dinkster_hal::device_test_guard();
        let buf = PinnedHostBuffer::alloc_huge_unpinned(8192)?;
        let bytes = buf.host_mapped_bytes();
        let owner: Arc<dyn dinkster_hal::HostWeightOwner> = HostFactors::new(buf);
        let mut hold = dinkster_hal::HostWeightHold::default();
        assert_eq!(hold.protect(&owner), bytes);
        assert_eq!(owner.evict_host_to_disk(bytes), 0);
        drop(hold);
        assert_eq!(owner.evict_host_to_disk(bytes), bytes);
        assert_eq!(dinkster_hal::HostWeightHold::default().protect(&owner), 0);
        Ok(())
    }

    /// What a `MergedHost` merge was made from is kept for a LoRA given by path and for one
    /// given as byte ranges of files, and a change to any of those files is caught.
    #[test]
    fn a_merge_is_made_again_from_the_lora_files_unless_one_changed() {
        let dir = std::env::temp_dir().join(format!("dk_merged_host_source_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let ckpt = dir.join("model.safetensors");
        let (by_path, sliced) = (dir.join("by_path.safetensors"), dir.join("sliced.safetensors"));
        for file in [&ckpt, &by_path, &sliced] {
            std::fs::write(file, [0u8; 64]).unwrap();
        }
        let slice = |offset: u64| FileTensorSlice {
            file: 0,
            offset,
            len: 8,
            dtype: DType::F32,
            shape: vec![1, 2],
        };
        let pairs = FileLoraPairs::new(
            vec![sliced.clone()],
            vec![(
                "blocks.0.mlp.fc1".to_string(),
                FileLoraPairEntry {
                    lora_a: slice(0),
                    lora_b: slice(8),
                    alpha: None,
                },
            )],
        )
        .unwrap();
        let from_files = [
            AdapterHookSpec::new_bypass(by_path.clone(), 1.0),
            AdapterHookSpec::new_file_pairs(Arc::new(pairs), 0.5),
        ];

        let source = MergedHostSource::capture(&ckpt, &from_files).expect("both LoRAs come from files");
        source.verify().unwrap();
        std::fs::write(&sliced, [0u8; 65]).unwrap();
        assert!(source.verify().is_err(), "the file behind the byte ranges changed");

        std::fs::remove_file(&by_path).unwrap();
        assert!(MergedHostSource::capture(&ckpt, &from_files).is_err(), "a LoRA file is gone");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
