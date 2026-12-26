//! C-ABI Bridge (`libdinkster_ffi.so` / `dinkster_ffi.dll`) for `python/dinkster_runtime`.
//.
//! Enables unmodified `dinkster-inference` and `dinkster-nodes` workflows (`CFGGuider`, `KSampler`,
//! `EasyCache`, `LazyCache`, `BlockSparseAttention`, `ContextWindowsManual`, `MiniMaxH3ImageToVideo`,
//! `MiniMaxH3AddGuide`, `MiniMaxH3ReferenceToVideo`, and `LTXAVModel`) to execute directly on
//! `dinkster-runtime` across any Python 3.10+ interpreter via zero-dependency `ctypes`.

mod block_graph;
mod flux;
mod host_admission;
pub mod managed;
mod sampling;

use anyhow::{bail, ensure, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, GpuEvent};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    flux::{FluxConditioning, FluxEngine, FluxMultiGpuEngine},
    host_demand::WeightSpec,
    managed::AtRest,
    llm::{LlmLoadOptions, LlmParallelMode, LlmSamplingParams, Qwen3LlmWorkgroup},
    ltx2::{preprocess_ltx2_text_embeds, Ltx2AvModel},
    minimax_h3::{
        refine_minimax_h3_text_embeds, refine_minimax_h3_text_embeds_with_hooks, H3Conditioning,
        H3Keyframe, H3RefBlock, H3RefKind, MiniMaxH3Model,
    },
    minimax_audio_vae::MiniMaxAudioVaeDecoder,
    minimax_video_vae::{decode_minimax_image_vae, DecodedShape, MiniMaxVideoVaeDecoder},
    minimax_video_vae_encode::MiniMaxVideoVaeFrameEncoder,
    nextdit::NextDiTEngine,
    qwen3_vl::{Qwen3VlEncoder, Qwen3VlPrefixCache, VisionSpan},
    qwen3_vl_vision::Qwen3VlVisionTower,
    qwen_image::QwenImageEngine,
    text_encoders::{ClipTextEngine, T5EncoderEngine},
    unet::{
        AnimateDiffConfig, AnimateDiffContextOptions, AnimateDiffFuseMethod, AnimateDiffSchedule,
        ConvUNetEngine,
    },
    unified::{
        DiffusionConditioning, DiffusionFamilyKind, DiffusionTensorShape, StepInput,
        UniversalMultiGpuEngine,
    },
    wan::WanEngine,
    wan_vae::WanVaeEngine,
};
use dinkster_nn::{
    adapter_hooks::{
        AdapterHookSpec, ConditioningScope, FileLoraPairEntry, FileLoraPairs, FileTensorSlice,
        HookKeyframe, HookKeyframeGroup,
    },
    orchestrator::ParkableStage,
    runtime_ext::{
        AttentionConfig, ContextFuseKind, ContextScheduleKind, ContextWindowConfig,
        DenseAttentionKind, SinkConditioning, SolSparseConfig,
    },
    window_plan::{SequentialWarmupConfig, WindowPlanLayer},
};
use dinkster_samplers::multigpu::MultiGpuDiffusionMode;
use managed::Keep;
use serde::Deserialize;
use std::cell::RefCell;
use std::ffi::{c_void, CStr, CString};
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::Arc;

thread_local! {
    static LAST_ERR: RefCell<CString> = RefCell::new(CString::new("").unwrap());
}

fn set_err(e: &anyhow::Error) {
    let msg = format!("{e:#}").replace('\0', " ");
    if let Ok(cs) = CString::new(msg) {
        LAST_ERR.with(|cell| *cell.borrow_mut() = cs);
    }
}

unsafe fn cstr_to_str<'a>(p: *const c_char) -> Result<&'a str> {
    if p.is_null() {
        bail!("Null C string pointer");
    }
    Ok(CStr::from_ptr(p).to_str()?)
}

pub struct DkBackendHandle {
    pub backend: Arc<CudaBackend>,
}

/// The backend behind a handle, for a load that carries no grant. The load claims the
/// backend: managed execution cannot be given it afterwards. It is refused on a backend
/// managed execution already has, and on every backend while a managed call is open in
/// the process: the load then has to run under the call's grant (`managed`).
unsafe fn ungranted_backend<'a>(handle: *const DkBackendHandle) -> Result<&'a Arc<CudaBackend>> {
    let backend = &handle.as_ref().context("Null DkBackendHandle")?.backend;
    if !backend.claim_ungranted() {
        if backend.is_managed() {
            bail!(
                "Device {} is under managed execution: this load carries no grant",
                backend.device_ordinal()
            );
        }
        bail!("{NO_GRANT_IN_A_MANAGED_CALL}");
    }
    Ok(backend)
}

const NO_GRANT_IN_A_MANAGED_CALL: &str =
    "This process is under managed execution while a managed call is open: this load carries no grant";

/// What an export that carries no grant and is handed no backend to claim would start.
#[derive(Clone, Copy)]
pub(crate) enum Ungranted {
    /// A load that opens backends of its own, or reads weights onto an engine that was
    /// loaded without a grant.
    Load,
    /// New work on an engine that was loaded without a grant: a pass, an encode, a
    /// decode, a generation, or bringing its weights back to the device.
    Call,
}

/// Refuses `starts` while a managed call is open in the process: what it would take, no
/// grant counted. An export asks here before it opens a backend, reads a file or touches
/// its engine. Work that was running when the managed call opened goes on, and freeing
/// an engine and reading its sizes are never refused. Parking an engine is not asked
/// about here: it only gives memory back, and weights it would have to copy to the
/// host stay on the device, whole, until the call has closed
/// (`dinkster_nn::UncountedHostCopy`).
pub(crate) fn ensure_no_managed_call(starts: Ungranted) -> Result<()> {
    let refusal = match starts {
        Ungranted::Load => NO_GRANT_IN_A_MANAGED_CALL,
        Ungranted::Call => managed::NO_GRANT_FOR_A_CALL_IN_A_MANAGED_CALL,
    };
    ensure!(!dinkster_hal::managed_call_open(), "{refusal}");
    Ok(())
}

unsafe fn backends_of(
    handles: *const *const DkBackendHandle,
    count: usize,
    backend: unsafe fn(*const DkBackendHandle) -> Result<&'static Arc<CudaBackend>>,
) -> Result<Vec<Arc<CudaBackend>>> {
    if handles.is_null() || count == 0 {
        bail!("Expected at least one backend");
    }
    std::slice::from_raw_parts(handles, count)
        .iter()
        .map(|&handle| Ok(Arc::clone(backend(handle)?)))
        .collect()
}

unsafe fn assigned_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
) -> Result<Vec<Arc<CudaBackend>>> {
    backends_of(handles, count, ungranted_backend)
}

pub struct DkH3EngineHandle {
    pub engine: MiniMaxH3Model,
}

pub struct DkLtx2EngineHandle {
    pub engine: Ltx2AvModel,
}

pub struct DkLlmEngineHandle {
    pub engine: Qwen3LlmWorkgroup,
}

pub struct DkUnetEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: ConvUNetEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

/// What a loaded AutoencoderKL says of its shapes, read once when it loads so that
/// asking needs no call on it.
pub(crate) struct KlShape {
    pub(crate) z_channels: usize,
    pub(crate) out_channels: usize,
    pub(crate) spatial_scale: usize,
    pub(crate) patchified_latents: bool,
}

pub struct DkVaeEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
    pub(crate) shape: KlShape,
    pub(crate) execution: managed::Execution<AutoencoderKlEngine>,
}

pub struct DkFluxEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: FluxEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

pub struct DkWanEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: WanEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

unsafe fn sync_stream_in(
    backend: &CudaBackend,
    ev: &GpuEvent,
    caller_stream: *mut c_void,
) -> Result<()> {
    let stream = backend.compute_stream();
    if !caller_stream.is_null() && caller_stream != stream {
        ev.record(caller_stream)?;
        ev.wait_on(stream)?;
    }
    Ok(())
}

unsafe fn sync_stream_out(
    backend: &CudaBackend,
    ev: &GpuEvent,
    caller_stream: *mut c_void,
) -> Result<()> {
    let stream = backend.compute_stream();
    if !caller_stream.is_null() && caller_stream != stream {
        ev.record(stream)?;
        ev.wait_on(caller_stream)?;
    } else if caller_stream.is_null() {
        backend.sync_compute()?;
    }
    Ok(())
}

fn dtype_from_ffi_code(code: i32) -> Result<DType> {
    match code {
        0 => Ok(DType::F32),
        1 => Ok(DType::F16),
        2 => Ok(DType::BF16),
        other => bail!("Unsupported FFI dtype_code {other} (expected 0=F32, 1=F16, 2=BF16)"),
    }
}

#[derive(Deserialize, Default)]
struct FfiKeyframeDesc {
    resolved_frame_index: f64,
    #[serde(default = "neg_one")]
    video_buf: isize,
    #[serde(default)]
    vt: usize,
    #[serde(default)]
    lat_h: usize,
    #[serde(default)]
    lat_w: usize,
    #[serde(default = "neg_one")]
    audio_buf: isize,
    #[serde(default)]
    rt: usize,
}

#[derive(Deserialize)]
struct FfiRefDesc {
    kind: String,
    #[serde(default = "neg_one")]
    video_buf: isize,
    #[serde(default)]
    latent_t: usize,
    #[serde(default)]
    latent_h: usize,
    #[serde(default)]
    latent_w: usize,
    #[serde(default = "neg_one")]
    audio_buf: isize,
    #[serde(default)]
    ref_audio_t: usize,
}

fn neg_one() -> isize {
    -1
}

fn default_vis_aug() -> f32 {
    0.999
}

fn default_aud_aug() -> f32 {
    1.0
}

#[derive(Deserialize)]
struct FfiCondMeta {
    #[serde(default = "default_vis_aug")]
    visual_cond_noise_aug: f32,
    #[serde(default = "default_aud_aug")]
    audio_cond_noise_aug: f32,
    #[serde(default)]
    seed: u64,
    #[serde(default)]
    keyframes: Vec<FfiKeyframeDesc>,
    #[serde(default)]
    refs: Vec<FfiRefDesc>,
    #[serde(default = "neg_one")]
    denoise_mask_buf: isize,
    #[serde(default)]
    denoise_mask_h: usize,
    #[serde(default)]
    denoise_mask_w: usize,
    #[serde(default = "neg_one")]
    audio_denoise_mask_buf: isize,
}

#[derive(Deserialize, Default)]
struct FfiAttnMeta {
    #[serde(default)]
    dense: String, // "flash" | "ck_int8"
    #[serde(default)]
    use_sol: bool,
    #[serde(default = "default_one_f32")]
    sol_tau: f32,
    #[serde(default)]
    sol_topk: f32,
    #[serde(default)]
    sol_start: f32,
    #[serde(default = "default_one_f32")]
    sol_end: f32,
    #[serde(default = "default_min_tok")]
    sol_min_tokens: usize,
    #[serde(default)]
    sol_dense_blocks: String,
    #[serde(default = "default_sink_mode")]
    sol_sink_mode: String,
}

fn default_one_f32() -> f32 {
    1.0
}

fn default_min_tok() -> usize {
    1024
}

fn default_sink_mode() -> String {
    "exact_kv_and_rows".to_string()
}

impl FfiAttnMeta {
    fn to_config(&self) -> Result<AttentionConfig> {
        let dense = match self.dense.as_str() {
            "" | "flash" | "sdpa" => DenseAttentionKind::FlashBf16,
            "ck_int8" | "comfy_kitchen_int8" => DenseAttentionKind::ComfyKitchenInt8,
            other => bail!("Unknown FFI dense attention mode '{other}'"),
        };
        let sol_sparse = if self.use_sol {
            let sink_conditioning = match self.sol_sink_mode.as_str() {
                "off" | "none" => SinkConditioning::Off,
                "exact_kv" | "kv" => SinkConditioning::ExactKv,
                _ => SinkConditioning::ExactKvAndRows,
            };
            Some(SolSparseConfig {
                tau: self.sol_tau,
                topk_ratio: self.sol_topk,
                start_percent: self.sol_start,
                end_percent: self.sol_end,
                min_tokens: self.sol_min_tokens.max(64),
                dense_blocks: SolSparseConfig::parse_dense_blocks(&self.sol_dense_blocks),
                sink_conditioning,
                extra_tokens: 0,
                tail_mode: 1,
            })
        } else {
            None
        };
        Ok(AttentionConfig { dense, sol_sparse })
    }
}

#[derive(Deserialize)]
struct FfiWindowMeta {
    schedule: String,
    fuse_method: String,
    context_length: usize,
    context_overlap: usize,
    #[serde(default)]
    freenoise: bool,
    #[serde(default = "default_stride")]
    context_stride: usize,
    #[serde(default)]
    closed_loop: bool,
    #[serde(default = "default_true")]
    causal_window_fix: bool,
}

fn default_stride() -> usize {
    1
}

fn default_true() -> bool {
    true
}

impl FfiWindowMeta {
    fn to_config(&self) -> Result<ContextWindowConfig> {
        Ok(ContextWindowConfig {
            schedule: ContextScheduleKind::from_name(&self.schedule)?,
            fuse_method: ContextFuseKind::from_name(&self.fuse_method)?,
            context_length: self.context_length,
            context_overlap: self.context_overlap,
            context_stride: self.context_stride.max(1),
            closed_loop: self.closed_loop,
            causal_window_fix: self.causal_window_fix,
        })
    }
}

fn default_one_usize() -> usize {
    1
}

fn default_pyramid_str() -> String {
    "pyramid".to_string()
}

#[derive(Deserialize)]
struct FfiHookKeyframeDesc {
    #[serde(default = "default_one_f32")]
    strength: f32,
    #[serde(default)]
    start_percent: f32,
    #[serde(default)]
    start_t: Option<f32>,
    #[serde(default = "default_one_usize")]
    guarantee_steps: usize,
}

fn parse_lora_dtype_name(s: &str) -> Result<DType> {
    match s {
        "BF16" | "bfloat16" => Ok(DType::BF16),
        "F16" | "float16" => Ok(DType::F16),
        "F32" | "float32" => Ok(DType::F32),
        other => bail!("Unsupported LoRA pair dtype '{other}'"),
    }
}

/// One low-rank pair the caller matched to `module`: its factors are the byte ranges
/// `a_offset..+a_len` and `b_offset..+b_len` of `file`. The runtime reads them from the file,
/// at the merge and again whenever weights it gave back are merged again, so a pair always
/// names the file it comes from.
#[derive(Deserialize)]
struct FfiLoraPairDesc {
    module: String,
    #[serde(default)]
    file: Option<String>,
    #[serde(default)]
    a_offset: Option<u64>,
    #[serde(default)]
    b_offset: Option<u64>,
    a_len: usize,
    a_dtype: String,
    a_shape: Vec<usize>,
    b_len: usize,
    b_dtype: String,
    b_shape: Vec<usize>,
    #[serde(default)]
    alpha: Option<f32>,
}

/// The pairs as byte ranges of files. Fails for a pair that does not name its file.
fn file_lora_pairs(pairs: &[FfiLoraPairDesc]) -> Result<FileLoraPairs> {
    let mut files: Vec<PathBuf> = Vec::new();
    let mut entries = Vec::with_capacity(pairs.len());
    for p in pairs {
        let (Some(file), Some(a_offset), Some(b_offset)) = (&p.file, p.a_offset, p.b_offset) else {
            bail!(
                "LoRA pair '{}' does not name the file and byte offsets of its factors; \
                 a LoRA is read from the file it comes from",
                p.module
            );
        };
        let path = PathBuf::from(file);
        let file = match files.iter().position(|f| *f == path) {
            Some(at) => at,
            None => {
                files.push(path);
                files.len() - 1
            }
        };
        entries.push((
            p.module.clone(),
            FileLoraPairEntry {
                lora_a: FileTensorSlice {
                    file,
                    offset: a_offset,
                    len: p.a_len,
                    dtype: parse_lora_dtype_name(&p.a_dtype)?,
                    shape: p.a_shape.clone(),
                },
                lora_b: FileTensorSlice {
                    file,
                    offset: b_offset,
                    len: p.b_len,
                    dtype: parse_lora_dtype_name(&p.b_dtype)?,
                    shape: p.b_shape.clone(),
                },
                alpha: p.alpha,
            },
        ));
    }
    FileLoraPairs::new(files, entries)
}

#[derive(Deserialize)]
struct FfiAdapterHookDesc {
    #[serde(default)]
    path: String,
    #[serde(default)]
    pairs: Vec<FfiLoraPairDesc>,
    #[serde(default = "default_one_f32")]
    strength_model: f32,
    #[serde(default)]
    scope_bitmask: Option<u64>,
    #[serde(default)]
    keyframes: Vec<FfiHookKeyframeDesc>,
    #[serde(default = "default_true")]
    force_bypass: bool,
}

fn parse_ffi_adapter_hooks(json_cstr: *const c_char) -> Result<Vec<AdapterHookSpec>> {
    let js = unsafe { cstr_to_str(json_cstr)? };
    if js.trim().is_empty() {
        return Ok(Vec::new());
    }
    let raw: Vec<FfiAdapterHookDesc> =
        serde_json::from_str(js).context("Invalid adapter hooks JSON")?;
    let mut out = Vec::with_capacity(raw.len());
    for d in raw {
        let mut kfg = HookKeyframeGroup::new();
        for k in d.keyframes {
            let mut hk = HookKeyframe::new(k.strength, k.start_percent, k.guarantee_steps);
            if let Some(st) = k.start_t {
                hk.start_t = st;
            }
            kfg.add(hk);
        }
        let scope = match d.scope_bitmask {
            None => ConditioningScope::AllConditioning,
            Some(mask) => ConditioningScope::LaneBitmask(mask),
        };
        let base_spec = if !d.pairs.is_empty() {
            AdapterHookSpec::new_file_pairs(std::sync::Arc::new(file_lora_pairs(&d.pairs)?), d.strength_model)
        } else {
            AdapterHookSpec::new_bypass(PathBuf::from(d.path), d.strength_model)
        };
        let mut spec = base_spec.with_keyframes(kfg).with_scope(scope);
        spec.force_bypass = d.force_bypass;
        out.push(spec);
    }
    Ok(out)
}

#[derive(Deserialize, Default)]
struct FfiWindowPlanSpec {
    #[serde(default)]
    temporal: Option<FfiWindowMeta>,
    #[serde(default)]
    sequential_steps: usize,
    #[serde(default)]
    sequential_carry: usize,
    #[serde(default)]
    retain_indices: Vec<usize>,
    #[serde(default)]
    tile_h: usize,
    #[serde(default)]
    tile_w: usize,
    #[serde(default)]
    overlap_h: usize,
    #[serde(default)]
    overlap_w: usize,
    #[serde(default)]
    wrap_h: bool,
    #[serde(default)]
    wrap_w: bool,
    #[serde(default = "default_pyramid_str")]
    spatial_fuse_method: String,
}

fn parse_ffi_window_plan(json_cstr: *const c_char) -> Result<Vec<WindowPlanLayer>> {
    window_layers(parse_window_spec(json_cstr)?)
}

fn parse_window_spec(json_cstr: *const c_char) -> Result<FfiWindowPlanSpec> {
    let js = unsafe { cstr_to_str(json_cstr)? };
    if js.trim().is_empty() {
        return Ok(FfiWindowPlanSpec::default());
    }
    serde_json::from_str(js).context("Invalid window plan JSON")
}

fn window_layers(spec: FfiWindowPlanSpec) -> Result<Vec<WindowPlanLayer>> {
    let mut layers = Vec::new();
    if let Some(ref tm) = spec.temporal {
        layers.push(WindowPlanLayer::Temporal {
            config: tm.to_config()?,
            warmup: SequentialWarmupConfig {
                sequential_steps: spec.sequential_steps,
                sequential_carry: spec.sequential_carry,
                ..Default::default()
            },
            retain_indices: spec.retain_indices,
        });
    }
    if spec.tile_h > 0 || spec.tile_w > 0 {
        layers.push(WindowPlanLayer::Spatial2D {
            tile_h: spec.tile_h,
            tile_w: spec.tile_w,
            overlap_h: spec.overlap_h,
            overlap_w: spec.overlap_w,
            wrap_h: spec.wrap_h,
            wrap_w: spec.wrap_w,
            fuse_method: ContextFuseKind::from_name(&spec.spatial_fuse_method)?,
        });
    }
    Ok(layers)
}

unsafe fn read_buf_opt(
    idx: isize,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
) -> Result<Option<Vec<f32>>> {
    if idx < 0 {
        return Ok(None);
    }
    let u = idx as usize;
    if u >= num_bufs || buf_ptrs.is_null() || buf_lens.is_null() {
        bail!("FFI tensor buffer index {u} out of bounds (num_bufs={num_bufs})");
    }
    let p = *buf_ptrs.add(u);
    let len = *buf_lens.add(u);
    if len == 0 {
        return Ok(Some(Vec::new()));
    }
    if p.is_null() {
        bail!("Null FFI tensor pointer at buffer index {u}");
    }
    Ok(Some(std::slice::from_raw_parts(p, len).to_vec()))
}

#[no_mangle]
pub extern "C" fn dk_last_error_message() -> *const c_char {
    LAST_ERR.with(|cell| cell.borrow().as_ptr())
}

#[no_mangle]
pub extern "C" fn dk_backend_create(budget_bytes: usize) -> *mut DkBackendHandle {
    let _span = dinkster_hal::span_trace::call("dk_backend_create");
    match CudaBackend::new(budget_bytes) {
        Ok(backend) => Box::into_raw(Box::new(DkBackendHandle { backend })),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_destroy(h: *mut DkBackendHandle) {
    let _span = dinkster_hal::span_trace::call("dk_backend_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// The UUID identifies the CUDA device across workers; zero denotes CPU RAM.
/// Pool IDs and revision are process-local. Held counts follow `PoolUse` order; spares are
/// additional physical memory, not a subset of those counts.
#[repr(C)]
pub struct DkPoolResidency {
    device_uuid: [u8; 16],
    revision: u64,
    host_pool: u64,
    host_bytes: u64,
    device_pool: u64,
    held: [u64; 6],
    spare_bytes: u64,
    shared_context_bytes: u64,
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_pool_residency(
    h: *const DkBackendHandle,
    out: *mut DkPoolResidency,
    size: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_backend_pool_residency");
    if h.is_null() || out.is_null() || size != std::mem::size_of::<DkPoolResidency>() {
        return -1;
    }
    let be = &(*h).backend;
    let device_uuid = match be.device_uuid() {
        Some(uuid) => uuid,
        None if be.computes_in_host_memory() => [0; 16],
        None => return -2,
    };
    let snap = be.pool().residency();
    out.write(DkPoolResidency {
        device_uuid,
        revision: snap.revision,
        host_pool: snap.host_pool,
        host_bytes: snap.host_bytes as u64,
        device_pool: snap.device_pool,
        held: snap.held.map(|n| n as u64),
        spare_bytes: snap.spare_bytes as u64,
        shared_context_bytes: be.shared_context_bytes() as u64,
    });
    0
}

/// Writes the state of the backend's device memory pool to `out`, up to `cap` values, and
/// returns how many there are: bytes held for weights, the weight ring, workspaces, the
/// library workspace, exportable memory, and unclassified allocations; spare bytes; peak
/// bytes; driver memory calls; refused requests; bytes reclaimed; bytes kernels allocated
/// outside the pool; bytes the backend can take now without anything giving way; and bytes
/// the backend's own context counts as allocated, which include what the context itself takes.
#[no_mangle]
pub unsafe extern "C" fn dk_backend_pool_stats(
    h: *const DkBackendHandle,
    out: *mut u64,
    cap: usize,
) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_backend_pool_stats");
    if h.is_null() {
        return 0;
    }
    let backend = &(*h).backend;
    let stats = dinkster_nn::pool_stats(backend);
    let mut values: Vec<u64> = stats.held.iter().map(|&b| b as u64).collect();
    values.extend([
        stats.spare_bytes as u64,
        stats.peak_bytes as u64,
        stats.driver_calls,
        stats.refused,
        stats.reclaimed_bytes,
        stats.kernel_fallback_bytes,
        backend.free_device_bytes() as u64,
        backend.allocated_vram_bytes() as u64,
    ]);
    if !out.is_null() {
        for (i, v) in values.iter().take(cap).enumerate() {
            *out.add(i) = *v;
        }
    }
    values.len()
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_memory_telemetry(
    h: *const DkBackendHandle,
    out: *mut u64,
    cap: usize,
) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_backend_memory_telemetry");
    if h.is_null() {
        return 0;
    }
    let tel = (*h).backend.memory_telemetry();
    let mode_code: u64 = match tel.wddm_mode {
        dinkster_hal::WddmDriverMode::None => 0,
        dinkster_hal::WddmDriverMode::WindowsD3dkmt => 1,
        dinkster_hal::WddmDriverMode::Wsl2DxgD3dkmt => 2,
    };
    let values = [
        mode_code,
        u64::from(tel.is_integrated),
        u64::from(tel.is_tcc),
        tel.local_budget_bytes as u64,
        tel.local_usage_bytes as u64,
        tel.nonlocal_budget_bytes as u64,
        tel.nonlocal_spill_bytes as u64,
        tel.free_hardware_vram_bytes as u64,
        tel.pinned_host_bytes as u64,
        tel.pinned_quota_bytes as u64,
        tel.process_vram_bytes.map_or(u64::MAX, |bytes| bytes as u64),
    ];
    if out.is_null() || cap == 0 {
        return values.len();
    }
    // Older bindings require the returned count to match their shorter buffer.
    let written = values.len().min(cap);
    std::ptr::copy_nonoverlapping(values.as_ptr(), out, written);
    written
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_peak_vram_bytes(h: *const DkBackendHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).backend.peak_vram_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_allocated_vram_bytes(h: *const DkBackendHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).backend.allocated_vram_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_hardware_delta_bytes(h: *const DkBackendHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).backend.hardware_used_delta_bytes()
}

/// Resize an idle backend, including its execution lanes. A failed shrink
/// restores the previous limit; released pages remain available to the host.
#[no_mangle]
pub unsafe extern "C" fn dk_backend_resize_budget(h: *const DkBackendHandle, bytes: usize) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_backend_resize_budget");
    if h.is_null() || bytes == 0 {
        return 0;
    }
    resize_budget(&(*h).backend, bytes)
}

/// Sets `be`'s total byte limit while it is idle and returns the limit, or `0` and the
/// limit it had when what it holds does not fit.
fn resize_budget(be: &CudaBackend, bytes: usize) -> usize {
    let previous = be.vram_budget_bytes();
    be.require_host_grants();
    be.set_budget_bytes(bytes);
    let limit = be.vram_budget_bytes();
    let excess = be.allocated_vram_bytes().saturating_sub(limit);
    if excess > 0 {
        be.reclaim_physical_vram(excess);
    }
    if limit > bytes || be.allocated_vram_bytes() > limit {
        be.set_budget_bytes(previous);
        return 0;
    }
    limit
}

/// Call while idle. Returns net bytes returned to the driver by this call,
/// excluding pages retained for reuse. Idle models may be parked.
#[no_mangle]
pub unsafe extern "C" fn dk_backend_reclaim_vram(h: *const DkBackendHandle, bytes: usize) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_backend_reclaim_vram");
    if h.is_null() {
        return 0;
    }
    (*h).backend.reclaim_physical_vram(bytes)
}

/// Sets the function the backend calls when an allocation is refused while a model runs:
/// it frees about the given bytes of device memory the calling application holds and returns
/// the bytes freed. It is called on the thread that made the allocation. Null removes it.
#[no_mangle]
pub unsafe extern "C" fn dk_backend_set_host_reclaimer(
    h: *const DkBackendHandle,
    reclaim: Option<extern "C" fn(usize) -> usize>,
) {
    if h.is_null() {
        return;
    }
    (*h).backend.set_host_reclaimer(
        reclaim.map(|f| std::sync::Arc::new(move |bytes| f(bytes)) as dinkster_hal::HostReclaimer),
    );
}

/// Starts reading the weight file at `path` into the system's file cache and returns at once.
/// Call it as soon as the file is known, so that the disk works while the caller does what
/// comes before the engine is created.
#[no_mangle]
pub unsafe extern "C" fn dk_read_file_ahead(path: *const c_char) {
    let _span = dinkster_hal::span_trace::call("dk_read_file_ahead");
    if let Ok(p) = cstr_to_str(path) {
        dinkster_nn::read_file_ahead(std::path::Path::new(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_reset_peak_stats(h: *const DkBackendHandle) {
    if !h.is_null() {
        (*h).backend.reset_peak_stats();
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    lora_path_or_null: *const c_char,
    lora_strength: f32,
    init_cap_s_len: usize,
    init_max_embed_rows: usize,
    init_max_t_slots: usize,
    attn_json: *const c_char,
    prehoist_ts_ptr: *const f32,
    prehoist_ts_len: usize,
    extra_vmm_headroom_bytes: usize,
) -> *mut DkH3EngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_h3_engine_create");
    let res = (|| -> Result<DkH3EngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = ungranted_backend(backend_h)?;
        let ckpt = cstr_to_str(ckpt_path)?;
        let lora_opt = if lora_path_or_null.is_null() {
            None
        } else {
            let s = cstr_to_str(lora_path_or_null)?;
            if s.is_empty() {
                None
            } else {
                Some(Path::new(s))
            }
        };
        let attn_meta: FfiAttnMeta = if attn_json.is_null() {
            FfiAttnMeta::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                FfiAttnMeta::default()
            } else {
                serde_json::from_str(js).context("Invalid attn_json")?
            }
        };
        let attn_cfg = attn_meta.to_config()?;
        let prehoist = if !prehoist_ts_ptr.is_null() && prehoist_ts_len > 0 {
            Some(std::slice::from_raw_parts(prehoist_ts_ptr, prehoist_ts_len))
        } else {
            None
        };
        let engine = MiniMaxH3Model::load(
            backend,
            ckpt,
            lora_opt,
            lora_strength,
            init_cap_s_len,
            init_max_embed_rows,
            init_max_t_slots,
            &attn_cfg,
            prehoist,
            extra_vmm_headroom_bytes,
        )?;
        Ok(DkH3EngineHandle { engine })
    })();

    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_engine_destroy(h: *mut DkH3EngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_h3_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_engine_num_resident(h: *const DkH3EngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_prehoist_sigmas(
    h: *mut DkH3EngineHandle,
    ts_ptr: *const f32,
    ts_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_prehoist_sigmas");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkH3EngineHandle");
        }
        if ts_ptr.is_null() || ts_len == 0 {
            return Ok(());
        }
        let sigmas = std::slice::from_raw_parts(ts_ptr, ts_len);
        (*h).engine.prehoist_sigmas(sigmas)
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text(
    h: *const DkH3EngineHandle,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_refine_text");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text");
        }
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let refined = (*h).engine.refine_text_embeds(qwen, text_len)?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text_standalone(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    lora_path_or_null: *const c_char,
    lora_strength: f32,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_refine_text_standalone");
    let res = (|| -> Result<()> {
        if backend_h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text_standalone");
        }
        let ckpt = Path::new(cstr_to_str(ckpt_path)?);
        let lora_opt = if lora_path_or_null.is_null() {
            None
        } else {
            let s = cstr_to_str(lora_path_or_null)?;
            if s.is_empty() {
                None
            } else {
                Some(Path::new(s))
            }
        };
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let refined = refine_minimax_h3_text_embeds(
            ungranted_backend(backend_h)?,
            ckpt,
            lora_opt,
            lora_strength,
            qwen,
            text_len,
        )?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text_with_hooks(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    hooks_json_or_null: *const c_char,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_refine_text_with_hooks");
    let res = (|| -> Result<()> {
        if backend_h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text_with_hooks");
        }
        let ckpt = Path::new(cstr_to_str(ckpt_path)?);
        let hooks = if hooks_json_or_null.is_null() {
            Vec::new()
        } else {
            parse_ffi_adapter_hooks(hooks_json_or_null)?
        };
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let refined = refine_minimax_h3_text_embeds_with_hooks(
            ungranted_backend(backend_h)?,
            ckpt,
            hooks,
            qwen,
            text_len,
        )?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_forward_velocity(
    h: *mut DkH3EngineHandle,
    refined_bf16_ptr: *const u8,
    refined_bytes_len: usize,
    token_tags_ptr: *const i64,
    text_len: usize,
    video_x_ptr: *const f32,
    audio_carried_ptr: *const f32,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    sigma: f32,
    step_idx: usize,
    cond_json: *const c_char,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
    attn_json: *const c_char,
    window_json_or_null: *const c_char,
    out_vel_v_ptr: *mut f32,
    out_vel_a_ptr: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_forward_velocity");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || refined_bf16_ptr.is_null()
            || token_tags_ptr.is_null()
            || video_x_ptr.is_null()
            || out_vel_v_ptr.is_null()
        {
            bail!("Null pointer passed to dk_h3_forward_velocity");
        }
        let refined = std::slice::from_raw_parts(refined_bf16_ptr, refined_bytes_len);
        let tags = std::slice::from_raw_parts(token_tags_ptr, text_len);
        let v_len = 24 * vid_t * orig_h * orig_w;
        let a_len = 64 * aud_t;
        let video_x = std::slice::from_raw_parts(video_x_ptr, v_len);
        let audio_carried = if aud_t > 0 && !audio_carried_ptr.is_null() {
            std::slice::from_raw_parts(audio_carried_ptr, a_len)
        } else {
            &[]
        };

        let cond = if cond_json.is_null() {
            H3Conditioning::default()
        } else {
            let cs = cstr_to_str(cond_json)?;
            if cs.is_empty() {
                H3Conditioning::default()
            } else {
                let cm: FfiCondMeta = serde_json::from_str(cs).context("Invalid cond_json")?;
                let mut keyframes = Vec::with_capacity(cm.keyframes.len());
                for kd in cm.keyframes {
                    keyframes.push(H3Keyframe {
                        resolved_frame_index: kd.resolved_frame_index,
                        video_latent: read_buf_opt(kd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        vt: kd.vt,
                        lat_h: kd.lat_h,
                        lat_w: kd.lat_w,
                        audio_latent: read_buf_opt(kd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        rt: kd.rt,
                    });
                }
                let mut refs = Vec::with_capacity(cm.refs.len());
                for rd in cm.refs {
                    refs.push(H3RefBlock {
                        kind: H3RefKind::from_name(&rd.kind)?,
                        video_latent: read_buf_opt(rd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        latent_t: rd.latent_t,
                        latent_h: rd.latent_h,
                        latent_w: rd.latent_w,
                        audio_latent: read_buf_opt(rd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        ref_audio_t: rd.ref_audio_t,
                        keep_token_indices: None,
                        sparse_prune_ratio: None,
                    });
                }
                H3Conditioning {
                    keyframes,
                    refs,
                    visual_cond_noise_aug: cm.visual_cond_noise_aug,
                    audio_cond_noise_aug: cm.audio_cond_noise_aug,
                    seed: cm.seed,
                    denoise_mask: read_buf_opt(cm.denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                    denoise_mask_h: cm.denoise_mask_h,
                    denoise_mask_w: cm.denoise_mask_w,
                    audio_denoise_mask: read_buf_opt(
                        cm.audio_denoise_mask_buf,
                        buf_ptrs,
                        buf_lens,
                        num_bufs,
                    )?,
                    spatial_tile_view: None,
                }
            }
        };

        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };

        let (vel_v, vel_a) = if !window_json_or_null.is_null() {
            let ws_str = cstr_to_str(window_json_or_null)?;
            if !ws_str.is_empty() {
                let wm: FfiWindowMeta =
                    serde_json::from_str(ws_str).context("Invalid window_json")?;
                let cw_cfg = wm.to_config()?;
                (*h).engine.forward_windowed_velocity(
                    refined,
                    tags,
                    video_x,
                    audio_carried,
                    vid_t,
                    orig_h,
                    orig_w,
                    aud_t,
                    sigma,
                    step_idx,
                    &cond,
                    &cw_cfg,
                    &attn_cfg,
                )?
            } else {
                (*h).engine.forward_raw_velocity(
                    refined,
                    tags,
                    video_x,
                    audio_carried,
                    vid_t,
                    orig_h,
                    orig_w,
                    aud_t,
                    sigma,
                    &cond,
                    &attn_cfg,
                )?
            }
        } else {
            (*h).engine.forward_raw_velocity(
                refined,
                tags,
                video_x,
                audio_carried,
                vid_t,
                orig_h,
                orig_w,
                aud_t,
                sigma,
                &cond,
                &attn_cfg,
            )?
        };

        std::ptr::copy_nonoverlapping(vel_v.as_ptr(), out_vel_v_ptr, vel_v.len());
        if aud_t > 0 && !out_vel_a_ptr.is_null() {
            std::ptr::copy_nonoverlapping(vel_a.as_ptr(), out_vel_a_ptr, vel_a.len());
        }
        Ok(())
    })();
    if !h.is_null() {
        (*h).engine.leave_workspace_idle();
    }

    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_forward_velocity_device(
    h: *mut DkH3EngineHandle,
    refined_bf16_ptr: *const u8,
    refined_bytes_len: usize,
    token_tags_ptr: *const i64,
    text_len: usize,
    vx_dev_ptr: *const c_void,
    ax_dev_ptr: *const c_void,
    in_dtype_code: i32,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    sigma: f32,
    cond_json: *const c_char,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
    attn_json: *const c_char,
    out_vel_v_dev_ptr: *mut c_void,
    out_vel_a_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_forward_velocity_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || refined_bf16_ptr.is_null()
            || token_tags_ptr.is_null()
            || vx_dev_ptr.is_null()
            || out_vel_v_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_h3_forward_velocity_device");
        }
        let refined = std::slice::from_raw_parts(refined_bf16_ptr, refined_bytes_len);
        let tags = std::slice::from_raw_parts(token_tags_ptr, text_len);
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;

        let cond = if cond_json.is_null() {
            H3Conditioning::default()
        } else {
            let cs = cstr_to_str(cond_json)?;
            if cs.is_empty() {
                H3Conditioning::default()
            } else {
                let cm: FfiCondMeta = serde_json::from_str(cs).context("Invalid cond_json")?;
                let mut keyframes = Vec::with_capacity(cm.keyframes.len());
                for kd in cm.keyframes {
                    keyframes.push(H3Keyframe {
                        resolved_frame_index: kd.resolved_frame_index,
                        video_latent: read_buf_opt(kd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        vt: kd.vt,
                        lat_h: kd.lat_h,
                        lat_w: kd.lat_w,
                        audio_latent: read_buf_opt(kd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        rt: kd.rt,
                    });
                }
                let mut refs = Vec::with_capacity(cm.refs.len());
                for rd in cm.refs {
                    refs.push(H3RefBlock {
                        kind: H3RefKind::from_name(&rd.kind)?,
                        video_latent: read_buf_opt(rd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        latent_t: rd.latent_t,
                        latent_h: rd.latent_h,
                        latent_w: rd.latent_w,
                        audio_latent: read_buf_opt(rd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        ref_audio_t: rd.ref_audio_t,
                        keep_token_indices: None,
                        sparse_prune_ratio: None,
                    });
                }
                H3Conditioning {
                    keyframes,
                    refs,
                    visual_cond_noise_aug: cm.visual_cond_noise_aug,
                    audio_cond_noise_aug: cm.audio_cond_noise_aug,
                    seed: cm.seed,
                    denoise_mask: read_buf_opt(cm.denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                    denoise_mask_h: cm.denoise_mask_h,
                    denoise_mask_w: cm.denoise_mask_w,
                    audio_denoise_mask: read_buf_opt(
                        cm.audio_denoise_mask_buf,
                        buf_ptrs,
                        buf_lens,
                        num_bufs,
                    )?,
                    spatial_tile_view: None,
                }
            }
        };

        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };

        (*h).engine.forward_raw_velocity_device(
            refined,
            tags,
            vx_dev_ptr,
            ax_dev_ptr,
            in_dt,
            out_vel_v_dev_ptr,
            out_vel_a_dev_ptr,
            out_dt,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            sigma,
            &cond,
            &attn_cfg,
            cuda_stream,
        )
    })();
    if !h.is_null() {
        (*h).engine.leave_workspace_idle();
    }

    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    init_v_tok: usize,
    init_a_tok: usize,
    init_ctx_tok: usize,
    attn_json: *const c_char,
) -> *mut DkLtx2EngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_engine_create");
    let res = (|| -> Result<DkLtx2EngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = ungranted_backend(backend_h)?;
        let ckpt = cstr_to_str(ckpt_path)?;
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        let engine = Ltx2AvModel::load(
            backend,
            ckpt,
            init_v_tok,
            init_a_tok,
            init_ctx_tok,
            &attn_cfg,
        )?;
        Ok(DkLtx2EngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_destroy(h: *mut DkLtx2EngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_mapped_vmm_bytes(h: *const DkLtx2EngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.mapped_vmm_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_is_parked(h: *const DkLtx2EngineHandle) -> i32 {
    if h.is_null() {
        return 0;
    }
    i32::from(ParkableStage::is_parked(&(*h).engine))
}

/// Moves the engine's weights and workspace off the device and reports the bytes freed.
#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_park_to_host(
    h: *mut DkLtx2EngineHandle,
    out_freed: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_park_to_host");
    if h.is_null() {
        return -1;
    }
    match ParkableStage::park_to_host(&mut (*h).engine) {
        Ok(freed) => {
            if !out_freed.is_null() {
                *out_freed = freed;
            }
            0
        }
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Maps a parked engine again, leaving `headroom_bytes` of device memory free.
#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_resume_on_gpu(
    h: *mut DkLtx2EngineHandle,
    headroom_bytes: usize,
    out_mapped: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_resume_on_gpu");
    if let Err(e) = ensure_no_managed_call(Ungranted::Call) {
        set_err(&e);
        return -1;
    }
    if h.is_null() {
        return -1;
    }
    match ParkableStage::resume_on_gpu(&mut (*h).engine, headroom_bytes) {
        Ok(mapped) => {
            if !out_mapped.is_null() {
                *out_mapped = mapped;
            }
            0
        }
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_engine_num_resident(h: *const DkLtx2EngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_prehoist_sigmas(
    h: *mut DkLtx2EngineHandle,
    sigmas_ptr: *const f32,
    sigmas_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_prehoist_sigmas");
    if let Err(e) = ensure_no_managed_call(Ungranted::Call) {
        set_err(&e);
        return -1;
    }
    if h.is_null() || sigmas_ptr.is_null() || sigmas_len == 0 {
        return 0;
    }
    let sigmas = std::slice::from_raw_parts(sigmas_ptr, sigmas_len);
    (*h).engine.prehoist_sigmas(sigmas);
    0
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_preprocess_text(
    h: *const DkLtx2EngineHandle,
    raw_ctx_f32_ptr: *const f32,
    t_in: usize,
    out_v_bf16_u8: *mut u8,
    out_a_bf16_u8: *mut u8,
    out_s_conn: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_preprocess_text");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || raw_ctx_f32_ptr.is_null()
            || out_v_bf16_u8.is_null()
            || out_a_bf16_u8.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_preprocess_text");
        }
        let raw = std::slice::from_raw_parts(raw_ctx_f32_ptr, t_in * 6144);
        let (vb, ab, s_conn) = (*h).engine.preprocess_text(raw, t_in)?;
        std::ptr::copy_nonoverlapping(vb.as_ptr(), out_v_bf16_u8, vb.len());
        std::ptr::copy_nonoverlapping(ab.as_ptr(), out_a_bf16_u8, ab.len());
        if !out_s_conn.is_null() {
            *out_s_conn = s_conn;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ltx2_preprocess_text_standalone(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    raw_ctx_f32_ptr: *const f32,
    t_in: usize,
    out_v_bf16_u8: *mut u8,
    out_a_bf16_u8: *mut u8,
    out_s_conn: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_preprocess_text_standalone");
    let res = (|| -> Result<()> {
        if backend_h.is_null()
            || raw_ctx_f32_ptr.is_null()
            || out_v_bf16_u8.is_null()
            || out_a_bf16_u8.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_preprocess_text_standalone");
        }
        let ckpt = Path::new(cstr_to_str(ckpt_path)?);
        let raw = std::slice::from_raw_parts(raw_ctx_f32_ptr, t_in * 6144);
        let (vb, ab, s_conn) = preprocess_ltx2_text_embeds(ungranted_backend(backend_h)?, ckpt, raw, t_in)?;
        std::ptr::copy_nonoverlapping(vb.as_ptr(), out_v_bf16_u8, vb.len());
        std::ptr::copy_nonoverlapping(ab.as_ptr(), out_a_bf16_u8, ab.len());
        if !out_s_conn.is_null() {
            *out_s_conn = s_conn;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_ltx2_forward_velocity(
    h: *mut DkLtx2EngineHandle,
    v_ctx_bf16_ptr: *const u8,
    a_ctx_bf16_ptr: *const u8,
    ctx_tok: usize,
    vx_f32_ptr: *const f32,
    ax_f32_ptr: *const f32,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    v_sigma: f32,
    a_sigma: f32,
    frame_rate: f32,
    attn_json: *const c_char,
    out_vel_v_ptr: *mut f32,
    out_vel_a_ptr: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_forward_velocity");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || v_ctx_bf16_ptr.is_null()
            || vx_f32_ptr.is_null()
            || out_vel_v_ptr.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_forward_velocity");
        }
        let v_ctx = std::slice::from_raw_parts(v_ctx_bf16_ptr, ctx_tok * 4096 * 2);
        let a_ctx = if !a_ctx_bf16_ptr.is_null() {
            std::slice::from_raw_parts(a_ctx_bf16_ptr, ctx_tok * 2048 * 2)
        } else {
            &[]
        };
        let vx = std::slice::from_raw_parts(vx_f32_ptr, 128 * vid_f * vid_h * vid_w);
        let ax = if aud_t > 0 && !ax_f32_ptr.is_null() {
            std::slice::from_raw_parts(ax_f32_ptr, 128 * aud_t)
        } else {
            &[]
        };
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        let (vv, va) = (*h).engine.forward_velocity(
            v_ctx, a_ctx, ctx_tok, vx, ax, vid_f, vid_h, vid_w, aud_t, v_sigma, a_sigma,
            frame_rate, &attn_cfg,
        )?;
        std::ptr::copy_nonoverlapping(vv.as_ptr(), out_vel_v_ptr, vv.len());
        if aud_t > 0 && !out_vel_a_ptr.is_null() {
            std::ptr::copy_nonoverlapping(va.as_ptr(), out_vel_a_ptr, va.len());
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_ltx2_forward_velocity_device(
    h: *mut DkLtx2EngineHandle,
    v_ctx_bf16_ptr: *const u8,
    a_ctx_bf16_ptr: *const u8,
    ctx_tok: usize,
    vx_dev_ptr: *const c_void,
    ax_dev_ptr: *const c_void,
    in_dtype_code: i32,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    v_sigma: f32,
    a_sigma: f32,
    frame_rate: f32,
    attn_json: *const c_char,
    out_vel_v_dev_ptr: *mut c_void,
    out_vel_a_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_forward_velocity_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || v_ctx_bf16_ptr.is_null()
            || vx_dev_ptr.is_null()
            || out_vel_v_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_forward_velocity_device");
        }
        let v_ctx = std::slice::from_raw_parts(v_ctx_bf16_ptr, ctx_tok * 4096 * 2);
        let a_ctx = if !a_ctx_bf16_ptr.is_null() {
            std::slice::from_raw_parts(a_ctx_bf16_ptr, ctx_tok * 2048 * 2)
        } else {
            &[]
        };
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        (*h).engine.forward_velocity_device(
            v_ctx,
            a_ctx,
            ctx_tok,
            vx_dev_ptr,
            ax_dev_ptr,
            in_dt,
            out_vel_v_dev_ptr,
            out_vel_a_dev_ptr,
            out_dt,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            frame_rate,
            &attn_cfg,
            cuda_stream,
        )
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Evaluates `num_lanes` samples that share geometry and sigmas in one pass over the blocks.
/// Each pointer argument that the single-sample call takes once is an array of `num_lanes`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_ltx2_forward_velocity_device_lanes(
    h: *mut DkLtx2EngineHandle,
    num_lanes: usize,
    v_ctx_bf16_ptrs: *const *const u8,
    a_ctx_bf16_ptrs: *const *const u8,
    ctx_tok: usize,
    vx_dev_ptrs: *const *const c_void,
    ax_dev_ptrs: *const *const c_void,
    in_dtype_code: i32,
    vid_f: usize,
    vid_h: usize,
    vid_w: usize,
    aud_t: usize,
    v_sigma: f32,
    a_sigma: f32,
    frame_rate: f32,
    attn_json: *const c_char,
    out_vel_v_dev_ptrs: *const *mut c_void,
    out_vel_a_dev_ptrs: *const *mut c_void,
    out_dtype_code: i32,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ltx2_forward_velocity_device_lanes");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || num_lanes == 0
            || v_ctx_bf16_ptrs.is_null()
            || a_ctx_bf16_ptrs.is_null()
            || vx_dev_ptrs.is_null()
            || ax_dev_ptrs.is_null()
            || out_vel_v_dev_ptrs.is_null()
            || out_vel_a_dev_ptrs.is_null()
        {
            bail!("Null pointer passed to dk_ltx2_forward_velocity_device_lanes");
        }
        let mut lanes = Vec::with_capacity(num_lanes);
        for i in 0..num_lanes {
            let v_ctx_ptr = *v_ctx_bf16_ptrs.add(i);
            let a_ctx_ptr = *a_ctx_bf16_ptrs.add(i);
            let vx_dev = *vx_dev_ptrs.add(i);
            let out_vx_dev = *out_vel_v_dev_ptrs.add(i);
            if v_ctx_ptr.is_null() || vx_dev.is_null() || out_vx_dev.is_null() {
                bail!("Null lane pointer passed to dk_ltx2_forward_velocity_device_lanes");
            }
            lanes.push(dinkster_models::ltx2::Ltx2Lane {
                v_ctx_bf16: std::slice::from_raw_parts(v_ctx_ptr, ctx_tok * 4096 * 2),
                a_ctx_bf16: if a_ctx_ptr.is_null() {
                    &[]
                } else {
                    std::slice::from_raw_parts(a_ctx_ptr, ctx_tok * 2048 * 2)
                },
                vx_dev,
                ax_dev: *ax_dev_ptrs.add(i),
                out_vx_dev,
                out_ax_dev: *out_vel_a_dev_ptrs.add(i),
            });
        }
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };
        (*h).engine.forward_velocity_device_lanes(
            &lanes,
            ctx_tok,
            in_dt,
            out_dt,
            vid_f,
            vid_h,
            vid_w,
            aud_t,
            v_sigma,
            a_sigma,
            frame_rate,
            &attn_cfg,
            cuda_stream,
        )
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

unsafe fn llm_mode(count: usize, mode: *const c_char) -> Result<LlmParallelMode> {
    match (count, mode.is_null()) {
        (0, _) => bail!("generation requires at least one backend"),
        (1, true) => Ok(LlmParallelMode::PipelineParallel),
        (1, false) => bail!("parallel generation requires at least two backends"),
        (_, true) => bail!("multiple backends require a parallel mode (tp or pp)"),
        (_, false) => LlmParallelMode::parse(cstr_to_str(mode)?),
    }
}

// Capture weak references at construction so planning never borrows a running engine.
pub struct DkWeightOwners(Vec<std::sync::Weak<dyn dinkster_hal::HostWeightOwner>>);

/// Weak references to `owners`, for the caller to keep.
fn weight_owners(owners: Vec<Arc<dyn dinkster_hal::HostWeightOwner>>) -> *mut DkWeightOwners {
    Box::into_raw(Box::new(DkWeightOwners(owners.iter().map(Arc::downgrade).collect())))
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_weight_owners(h: &mut DkDiffusionHandle) -> *mut DkWeightOwners {
    Box::into_raw(Box::new(DkWeightOwners(
        h.execution.resting().host_weight_owners().iter().map(Arc::downgrade).collect(),
    )))
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_mapped_bytes(
    h: &mut DkDiffusionHandle,
    bytes: *mut usize,
    count: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_diffusion_mapped_bytes");
    let mut engine = h.execution.resting();
    if bytes.is_null() || count != engine.world_size() {
        return -1;
    }
    match engine.mapped_bytes_by_rank(std::slice::from_raw_parts_mut(bytes, count)) {
        Ok(()) => 0,
        Err(error) => {
            set_err(&error);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_park_rank(h: &mut DkDiffusionHandle, rank: usize) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_diffusion_park_rank");
    h.execution.resting().park_rank(rank).unwrap_or_else(|error| {
        set_err(&error);
        usize::MAX
    })
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_mapped_vmm_bytes(h: &DkQwen3VlEncoderHandle) -> usize {
    h.execution.at_rest().mapped_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_diffusion_factor_owners(h: &mut DkDiffusionHandle, rank: usize) -> *mut DkWeightOwners {
    let _span = dinkster_hal::span_trace::call("dk_diffusion_factor_owners");
    match h.execution.resting().factor_owner(rank) {
        Ok(owner) => Box::into_raw(Box::new(DkWeightOwners(
            owner.iter().map(Arc::downgrade).collect(),
        ))),
        Err(error) => {
            set_err(&error);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_weight_owners(h: &DkQwen3VlEncoderHandle) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_vision_owners(h: &DkQwen3VlEncoderHandle) -> *mut DkWeightOwners {
    h.execution.at_rest().part_weight_owners().map_or(std::ptr::null_mut(), weight_owners)
}

#[no_mangle]
pub unsafe extern "C" fn dk_weight_owners_destroy(h: *mut DkWeightOwners) {
    drop(Box::from_raw(h));
}

/// Attribute shared backing to its first live group without pinning it for admission.
#[no_mangle]
pub unsafe extern "C" fn dk_host_weight_bytes_by_group(
    owners: *const *const DkWeightOwners, count: usize, bytes: *mut usize,
) {
    let mut seen = std::collections::HashSet::new();
    for (index, &group) in std::slice::from_raw_parts(owners, count).iter().enumerate() {
        *bytes.add(index) = (*group).0.iter()
            .filter_map(std::sync::Weak::upgrade)
            .filter(|owner| seen.insert(Arc::as_ptr(owner).cast::<()>()))
            .map(|owner| owner.held_host_bytes())
            .sum();
    }
}

#[test]
fn host_snapshot_counts_shared_checkpoint_once_and_drops_expired_factors() {
    // An admission beside this test has the pool look at every holder, which keeps the
    // holder alive for that moment.
    let _device = dinkster_hal::device_test_guard();
    fn weights(bytes: usize) -> Arc<dyn dinkster_hal::HostWeightOwner> {
        let host = dinkster_nn::shared_host::SharedHostWeights::new(&[bytes]);
        let buffer = dinkster_hal::PinnedHostBuffer::alloc_huge_unpinned(bytes).unwrap();
        host.set_host_block(0, bytes, buffer);
        host
    }
    let base = weights(4 << 20);
    let factors = weights(2 << 20);
    let first = DkWeightOwners(vec![Arc::downgrade(&base)]);
    let second = DkWeightOwners(vec![Arc::downgrade(&base), Arc::downgrade(&factors)]);
    let groups = [&first as *const _, &second as *const _];
    let snapshot = || {
        let mut sizes = [0; 2];
        unsafe { dk_host_weight_bytes_by_group(groups.as_ptr(), groups.len(), sizes.as_mut_ptr()) };
        sizes
    };
    assert_eq!(snapshot(), [4 << 20, 2 << 20]);
    drop(factors);
    assert_eq!(snapshot(), [4 << 20, 0]);
}

/// Writes a JSON capacity estimate without opening a backend. The input and output
/// ranks follow the caller's device order. A CPU rank's scratch is included in host_bytes.
#[no_mangle]
pub unsafe extern "C" fn dk_llm_estimate_generation(
    checkpoint: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    mode: *const c_char,
    cpu: bool,
    granularities: *const usize,
    count: usize,
    output: *mut u8,
    capacity: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_llm_estimate_generation");
    let result = (|| -> Result<()> {
        let mode = llm_mode(count, mode)?;
        if granularities.is_null() || count > dinkster_hal::multigpu::MAX_WORKGROUP_RANKS || output.is_null() {
            bail!("invalid generation estimate buffers or device count");
        }
        if max_seq_len == 0 || max_prefill_len == 0 || max_seq_len > i32::MAX as usize {
            bail!("invalid generation limits");
        }
        let estimate = dinkster_models::llm::estimate_generation(
            Path::new(cstr_to_str(checkpoint)?),
            &LlmLoadOptions { max_seq_len, max_prefill_len, ..Default::default() },
            mode,
            std::slice::from_raw_parts(granularities, count),
            cpu,
        )?;
        let bytes = serde_json::to_vec(&estimate)?;
        if bytes.len() >= capacity { bail!("generation estimate output buffer too small"); }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), output, bytes.len());
        *output.add(bytes.len()) = 0;
        Ok(())
    })();
    match result {
        Ok(()) => 0,
        Err(e) => { set_err(&e); -1 }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    rope_theta_override: f32,
) -> *mut DkLlmEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_llm_engine_create");
    dk_llm_engine_create_on_backends(
        &backend_h,
        1,
        std::ptr::null(),
        ckpt_path,
        max_seq_len,
        max_prefill_len,
        rope_theta_override,
    )
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_create_on_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
    mode: *const c_char,
    ckpt_path: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
    rope_theta_override: f32,
) -> *mut DkLlmEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_llm_engine_create_on_backends");
    let res = (|| -> Result<DkLlmEngineHandle> {
        let backends = assigned_backends(handles, count)?;
        let mode = llm_mode(count, mode)?;
        let ckpt = cstr_to_str(ckpt_path)?;
        let opts = LlmLoadOptions {
            max_seq_len: max_seq_len.max(256),
            max_prefill_len: max_prefill_len.max(64),
            rope_theta_override: if rope_theta_override > 0.0 {
                Some(rope_theta_override)
            } else {
                None
            },
            rms_norm_eps_override: None,
        };
        let engine = Qwen3LlmWorkgroup::load_on_backends(backends, mode, Path::new(ckpt), &opts)?;
        Ok(DkLlmEngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_resident_ram_bytes(h: *const DkLlmEngineHandle) -> usize {
    h.as_ref().map_or(0, |handle| handle.engine.resident_ram_bytes())
}

#[no_mangle]
pub unsafe extern "C" fn dk_llm_engine_destroy(h: *mut DkLlmEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_llm_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_llm_generate(
    h: *mut DkLlmEngineHandle,
    prompt_ids_ptr: *const i32,
    prompt_len: usize,
    max_new_tokens: usize,
    do_sample: i32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_gen_ids_ptr: *mut i32,
    out_metrics_f64_8: *mut f64, // [load_s, prefill_ms, decode_ms, prefill_tok_s, decode_tok_s, ms_per_tok, eff_gb_s, whole_graph_flag]
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_llm_generate");
    if let Err(e) = ensure_no_managed_call(Ungranted::Call) {
        set_err(&e);
        return -1;
    }
    dk_llm_generate_with_penalties(
        h, prompt_ids_ptr, prompt_len, max_new_tokens, do_sample, temperature, top_k, top_p,
        seed, out_gen_ids_ptr, out_metrics_f64_8, 0.0, 1.0, 0.0,
    )
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_llm_generate_with_penalties(
    h: *mut DkLlmEngineHandle,
    prompt_ids_ptr: *const i32,
    prompt_len: usize,
    max_new_tokens: usize,
    do_sample: i32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_gen_ids_ptr: *mut i32,
    out_metrics_f64_8: *mut f64,
    min_p: f32,
    repetition_penalty: f32,
    presence_penalty: f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_llm_generate_with_penalties");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || prompt_ids_ptr.is_null() || out_gen_ids_ptr.is_null() {
            bail!("Null pointer passed to dk_llm_generate");
        }
        let prompt = std::slice::from_raw_parts(prompt_ids_ptr, prompt_len);
        let sp = LlmSamplingParams {
            max_new_tokens,
            do_sample: do_sample != 0,
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            presence_penalty,
            seed,
            stop_tokens: Vec::new(),
            truncate_at_eos: false,
        };
        let r = (*h).engine.generate(prompt, &sp)?;
        std::ptr::copy_nonoverlapping(
            r.generated_ids.as_ptr(),
            out_gen_ids_ptr,
            r.generated_ids.len(),
        );
        if !out_metrics_f64_8.is_null() {
            let m = [
                r.load_s,
                r.prefill_ms,
                r.decode_ms,
                r.prefill_tok_per_s,
                r.decode_tok_per_s,
                r.decode_ms_per_tok,
                r.effective_gb_per_s,
                if r.whole_model_cuda_graph { 1.0 } else { 0.0 },
            ];
            std::ptr::copy_nonoverlapping(m.as_ptr(), out_metrics_f64_8, 8);
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// ConvUNet (`SD1.5`, `SD2.x`, `SDXL`, `SDXL-Refiner`) + Native `AnimateDiff`
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn dk_unet_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkUnetEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_unet_engine_create");
    let res = (|| -> Result<DkUnetEngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(backend_h)?);
        let ckpt = cstr_to_str(ckpt_path)?;
        let engine = ConvUNetEngine::load(&backend, ckpt)?;
        Ok(DkUnetEngineHandle {
            backend,
            engine,
            ext_in_ev: GpuEvent::new()?,
            ext_out_ev: GpuEvent::new()?,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_unet_engine_destroy(h: *mut DkUnetEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_unet_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_unet_reset_step_state(h: *mut DkUnetEngineHandle) {
    if !h.is_null() {
        (*h).engine.reset_step_state();
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_unet_detach_animatediff(h: *mut DkUnetEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_unet_detach_animatediff");
    if !h.is_null() {
        (*h).engine.detach_animatediff();
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_unet_attach_animatediff(
    h: *mut DkUnetEngineHandle,
    mm_path: *const c_char,
    video_frames: usize,
    effect_multival: f32,
    scale_multival: f32,
    context_length: usize,
    context_stride: usize,
    context_overlap: usize,
    schedule_str: *const c_char,
    fuse_str: *const c_char,
    closed_loop: i32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_unet_attach_animatediff");
    let res = (|| -> Result<()> {
        // The motion module loads onto the UNet's backend without a grant.
        ensure_no_managed_call(Ungranted::Load)?;
        if h.is_null() {
            bail!("Null DkUnetEngineHandle");
        }
        let mm = cstr_to_str(mm_path)?;
        let context_options = if context_length > 0 {
            let sched_s = if schedule_str.is_null() {
                "uniform_standard"
            } else {
                cstr_to_str(schedule_str)?
            };
            let fuse_s = if fuse_str.is_null() {
                "pyramid"
            } else {
                cstr_to_str(fuse_str)?
            };
            let schedule = match sched_s {
                "uniform_looped" | "looped_uniform" => AnimateDiffSchedule::UniformLooped,
                "static_standard" | "standard_static" => AnimateDiffSchedule::StaticStandard,
                "batched" => AnimateDiffSchedule::Batched,
                _ => AnimateDiffSchedule::UniformStandard,
            };
            let fuse_method = match fuse_s {
                "flat" => AnimateDiffFuseMethod::Flat,
                "overlap-linear" | "overlap_linear" | "linear" => {
                    AnimateDiffFuseMethod::OverlapLinear
                }
                _ => AnimateDiffFuseMethod::Pyramid,
            };
            Some(AnimateDiffContextOptions {
                context_length,
                context_stride: context_stride.max(1),
                context_overlap,
                schedule,
                fuse_method,
                closed_loop: closed_loop != 0,
            })
        } else {
            None
        };
        let cfg = AnimateDiffConfig {
            video_frames: video_frames.max(1),
            effect_multival,
            scale_multival,
            context_options,
        };
        (*h).engine.attach_animatediff(mm, cfg)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_unet_forward_device(
    h: *mut DkUnetEngineHandle,
    x_dev_ptr: *const c_void,
    in_dtype_code: i32,
    timesteps_ptr: *const f32,
    timesteps_len: usize,
    ctx_bf16_dev_ptr: *const c_void,
    b_ctx: usize,
    l_ctx: usize,
    ctx_fp: u64,
    y_adm_bf16_dev_ptr: *const c_void,
    out_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    n: usize,
    h_in: usize,
    w_in: usize,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_unet_forward_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || x_dev_ptr.is_null()
            || timesteps_ptr.is_null()
            || timesteps_len == 0
            || ctx_bf16_dev_ptr.is_null()
            || out_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_unet_forward_device");
        }
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let ts = std::slice::from_raw_parts(timesteps_ptr, timesteps_len);
        let handle = &mut *h;

        sync_stream_in(&handle.backend, &handle.ext_in_ev, cuda_stream)?;
        handle.engine.forward_device(
            x_dev_ptr,
            in_dt,
            ts,
            ctx_bf16_dev_ptr,
            b_ctx,
            l_ctx,
            ctx_fp,
            y_adm_bf16_dev_ptr,
            out_dev_ptr,
            out_dt,
            n,
            h_in,
            w_in,
        )?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, cuda_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// AutoencoderKL 2D VAE (`SD1.5`, `SDXL`, `Flux.1`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn dk_vae_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkVaeEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_vae_engine_create");
    into_handle(
        ungranted_backend(backend_h)
            .and_then(|backend| load_vae(backend, cstr_to_str(ckpt_path)?, Keep::Ungranted)),
    )
}

fn load_vae(backend: &Arc<CudaBackend>, ckpt: &str, keep: Keep) -> Result<DkVaeEngineHandle> {
    let engine = AutoencoderKlEngine::load(backend, ckpt)?;
    Ok(DkVaeEngineHandle {
        backend: Arc::clone(backend),
        ext_in_ev: GpuEvent::new()?,
        ext_out_ev: GpuEvent::new()?,
        shape: KlShape {
            z_channels: engine.z_channels(),
            out_channels: engine.out_channels(),
            spatial_scale: engine.external_spatial_scale(),
            patchified_latents: engine.has_patchified_bn(),
        },
        execution: keep.hold(engine),
    })
}

/// Boxes a loaded handle for the caller, or records the error and returns null.
fn into_handle<T>(loaded: Result<T>) -> *mut T {
    match loaded {
        Ok(handle) => Box::into_raw(Box::new(handle)),
        Err(error) => {
            set_err(&error);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_vae_engine_destroy(h: *mut DkVaeEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_vae_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_vae_z_channels(h: *const DkVaeEngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).shape.z_channels
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_vae_decode_device(
    h: *mut DkVaeEngineHandle,
    z_dev_ptr: *const c_void,
    z_dtype_code: i32,
    out_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    n: usize,
    h_lat: usize,
    w_lat: usize,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_vae_decode_device");
    let res = (|| -> Result<()> {
        if h.is_null() || z_dev_ptr.is_null() || out_dev_ptr.is_null() {
            bail!("Null pointer passed to dk_vae_decode_device");
        }
        let z_dt = dtype_from_ffi_code(z_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let handle = &mut *h;
        let (_running, engine) =
            handle.execution.run_within(|path| WeightSpec::AutoencoderKlDecoder {
                path,
                latent: [n, h_lat, w_lat],
            })?;

        sync_stream_in(&handle.backend, &handle.ext_in_ev, cuda_stream)?;
        engine.decode_device(z_dev_ptr, z_dt, out_dev_ptr, out_dt, n, h_lat, w_lat)?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, cuda_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_vae_encode_host_f32(
    h: *mut DkVaeEngineHandle,
    img_nchw_ptr: *const f32,
    n: usize,
    h_img: usize,
    w_img: usize,
    out_lat_ptr: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_vae_encode_host_f32");
    let res = (|| -> Result<()> {
        if h.is_null() || img_nchw_ptr.is_null() || out_lat_ptr.is_null() {
            bail!("Null pointer passed to dk_vae_encode_host_f32");
        }
        let engine = (*h).execution.run_ungranted_for(
            "This VAE was declared as a decoder, which a managed call cannot encode with",
        )?;
        let img = std::slice::from_raw_parts(img_nchw_ptr, n * 3 * h_img * w_img);
        let lat = engine.encode_nchw_f32(img, n, h_img, w_img)?;
        std::ptr::copy_nonoverlapping(lat.as_ptr(), out_lat_ptr, lat.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// Flux MMDiT (`Flux.1-dev`, `Flux.1-schnell`, `Flux.2-Klein`)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn dk_flux_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkFluxEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_flux_engine_create");
    let res = (|| -> Result<DkFluxEngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(backend_h)?);
        let ckpt = cstr_to_str(ckpt_path)?;
        let engine = FluxEngine::load(&backend, ckpt)?;
        Ok(DkFluxEngineHandle {
            backend,
            engine,
            ext_in_ev: GpuEvent::new()?,
            ext_out_ev: GpuEvent::new()?,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_flux_engine_destroy(h: *mut DkFluxEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_flux_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_flux_engine_num_resident(h: *const DkFluxEngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_flux_forward_device(
    h: *mut DkFluxEngineHandle,
    x_dev_ptr: *const c_void,
    in_dtype_code: i32,
    timesteps_ptr: *const f32,
    timesteps_len: usize,
    ctx_bf16_dev_ptr: *const c_void,
    s_txt: usize,
    y_bf16_dev_ptr: *const c_void,
    guidance_ptr: *const f32,
    guidance_len: usize,
    out_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    b: usize,
    h_orig: usize,
    w_orig: usize,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_forward_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || x_dev_ptr.is_null()
            || timesteps_ptr.is_null()
            || timesteps_len == 0
            || ctx_bf16_dev_ptr.is_null()
            || out_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_flux_forward_device");
        }
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let ts = std::slice::from_raw_parts(timesteps_ptr, timesteps_len);
        let g_opt = if !guidance_ptr.is_null() && guidance_len > 0 {
            Some(std::slice::from_raw_parts(guidance_ptr, guidance_len))
        } else {
            None
        };
        let handle = &mut *h;

        sync_stream_in(&handle.backend, &handle.ext_in_ev, cuda_stream)?;
        handle.engine.forward_device(
            x_dev_ptr,
            in_dt,
            ts,
            ctx_bf16_dev_ptr,
            s_txt,
            y_bf16_dev_ptr,
            g_opt,
            out_dev_ptr,
            out_dt,
            b,
            h_orig,
            w_orig,
        )?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, cuda_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// Wan 2.1 / 2.2 Cross-Attn DiT (`1.3B`, `5B TI2V`, `14B` T2V & I2V)
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn dk_wan_engine_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkWanEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_wan_engine_create");
    let res = (|| -> Result<DkWanEngineHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(backend_h)?);
        let ckpt = cstr_to_str(ckpt_path)?;
        let engine = WanEngine::load(&backend, ckpt)?;
        Ok(DkWanEngineHandle {
            backend,
            engine,
            ext_in_ev: GpuEvent::new()?,
            ext_out_ev: GpuEvent::new()?,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_engine_destroy(h: *mut DkWanEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_wan_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_engine_num_resident(h: *const DkWanEngineHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).engine.num_resident_blocks()
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_wan_forward_device(
    h: *mut DkWanEngineHandle,
    x_dev_ptr: *const c_void,
    in_dtype_code: i32,
    timesteps_ptr: *const f32,
    timesteps_len: usize,
    ctx_bf16_dev_ptr: *const c_void,
    b_ctx: usize,
    s_txt: usize,
    ctx_fp: u64,
    clip_fea_bf16_dev_ptr: *const c_void,
    s_clip: usize,
    out_dev_ptr: *mut c_void,
    out_dtype_code: i32,
    b: usize,
    f_orig: usize,
    h_orig: usize,
    w_orig: usize,
    cuda_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_forward_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || x_dev_ptr.is_null()
            || timesteps_ptr.is_null()
            || timesteps_len == 0
            || ctx_bf16_dev_ptr.is_null()
            || out_dev_ptr.is_null()
        {
            bail!("Null pointer passed to dk_wan_forward_device");
        }
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let ts = std::slice::from_raw_parts(timesteps_ptr, timesteps_len);
        let handle = &mut *h;

        sync_stream_in(&handle.backend, &handle.ext_in_ev, cuda_stream)?;
        handle.engine.forward_device(
            x_dev_ptr,
            in_dt,
            ts,
            ctx_bf16_dev_ptr,
            b_ctx,
            s_txt,
            ctx_fp,
            clip_fea_bf16_dev_ptr,
            s_clip,
            out_dev_ptr,
            out_dt,
            b,
            f_orig,
            h_orig,
            w_orig,
        )?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, cuda_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// Unified Zero-Recalc Scheduled Adapter Hooks, N-D Window Plans & Stage Parking
// ============================================================================

macro_rules! impl_common_hooks_and_park_ffi {
    (
        $handle_ty:ty,
        $fn_attach:ident,
        $fn_clear:ident,
        $fn_reset:ident,
        $fn_update_step:ident,
        $fn_set_explicit:ident,
        $fn_mapped_bytes:ident,
        $fn_is_parked:ident,
        $fn_park:ident,
        $fn_resume:ident
    ) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_attach(
            h: *mut $handle_ty,
            hooks_json: *const c_char,
            out_matched_sites: *mut usize,
        ) -> i32 {
            let res = (|| -> Result<()> {
                // The adapters load onto the engine's backend without a grant.
                ensure_no_managed_call(Ungranted::Load)?;
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let specs = parse_ffi_adapter_hooks(hooks_json)?;
                let matched = (*h).engine.attach_adapter_hooks(specs)?;
                if !out_matched_sites.is_null() {
                    *out_matched_sites = matched;
                }
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_clear(h: *mut $handle_ty) {
            if !h.is_null() {
                (*h).engine.clear_adapter_hooks();
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_reset(h: *mut $handle_ty) {
            if !h.is_null() {
                (*h).engine.reset_hook_schedules();
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_update_step(
            h: *mut $handle_ty,
            curr_sigma: f32,
            max_sigma: f32,
            b_lanes: usize,
            lane_mults_ptr: *const f32,
            lane_mults_len: usize,
            out_bitmask: *mut u64,
        ) -> i32 {
            let res = (|| -> Result<()> {
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let ov = if !lane_mults_ptr.is_null() && lane_mults_len > 0 {
                    Some(std::slice::from_raw_parts(lane_mults_ptr, lane_mults_len))
                } else {
                    None
                };
                let mask = (*h)
                    .engine
                    .update_hook_step_scales(curr_sigma, max_sigma, b_lanes, ov)?;
                if !out_bitmask.is_null() {
                    *out_bitmask = mask;
                }
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_set_explicit(
            h: *mut $handle_ty,
            strengths_ptr: *const f32,
            strengths_len: usize,
            b_lanes: usize,
            lane_mults_ptr: *const f32,
            lane_mults_len: usize,
            out_bitmask: *mut u64,
        ) -> i32 {
            let res = (|| -> Result<()> {
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let strengths = if !strengths_ptr.is_null() && strengths_len > 0 {
                    std::slice::from_raw_parts(strengths_ptr, strengths_len)
                } else {
                    &[]
                };
                let ov = if !lane_mults_ptr.is_null() && lane_mults_len > 0 {
                    Some(std::slice::from_raw_parts(lane_mults_ptr, lane_mults_len))
                } else {
                    None
                };
                let mask = (*h)
                    .engine
                    .set_explicit_hook_strengths(strengths, b_lanes, ov)?;
                if !out_bitmask.is_null() {
                    *out_bitmask = mask;
                }
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_mapped_bytes(h: *const $handle_ty) -> usize {
            if h.is_null() {
                return 0;
            }
            (*h).engine.mapped_vmm_bytes()
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_is_parked(h: *const $handle_ty) -> i32 {
            if h.is_null() {
                return 0;
            }
            i32::from((*h).engine.is_parked())
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_park(h: *mut $handle_ty, out_freed_bytes: *mut usize) -> i32 {
            let res = (|| -> Result<()> {
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let freed = (*h).engine.park_to_host()?;
                if !out_freed_bytes.is_null() {
                    *out_freed_bytes = freed;
                }
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_resume(
            h: *mut $handle_ty,
            headroom_bytes: usize,
            out_mapped_bytes: *mut usize,
        ) -> i32 {
            let res = (|| -> Result<()> {
                ensure_no_managed_call(Ungranted::Call)?;
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
                if !out_mapped_bytes.is_null() {
                    *out_mapped_bytes = mapped;
                }
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }
    };
}

macro_rules! impl_window_plan_ffi {
    ($handle_ty:ty, $fn_set_plan:ident, $fn_clear_plan:ident) => {
        #[no_mangle]
        pub unsafe extern "C" fn $fn_set_plan(h: *mut $handle_ty, plan_json: *const c_char) -> i32 {
            let res = (|| -> Result<()> {
                if h.is_null() {
                    bail!("Null engine handle");
                }
                let layers = parse_ffi_window_plan(plan_json)?;
                (*h).engine.set_window_plan_layers(layers);
                Ok(())
            })();
            match res {
                Ok(()) => 0,
                Err(e) => {
                    set_err(&e);
                    -1
                }
            }
        }

        #[no_mangle]
        pub unsafe extern "C" fn $fn_clear_plan(h: *mut $handle_ty) {
            if !h.is_null() {
                (*h).engine.clear_window_plan();
            }
        }
    };
}

impl_common_hooks_and_park_ffi!(
    DkH3EngineHandle,
    dk_h3_attach_adapter_hooks,
    dk_h3_clear_adapter_hooks,
    dk_h3_reset_hook_schedules,
    dk_h3_update_hook_step_scales,
    dk_h3_set_explicit_hook_strengths,
    dk_h3_mapped_vmm_bytes,
    dk_h3_is_parked,
    dk_h3_park_to_host,
    dk_h3_resume_on_gpu
);

#[no_mangle]
pub unsafe extern "C" fn dk_h3_set_static_lora_merge(
    h: *mut DkH3EngineHandle,
    mode_cstr: *const c_char,
    hooks_json: *const c_char,
    out_matched_sites: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_set_static_lora_merge");
    let res = (|| -> Result<()> {
        // The adapters load onto the engine's backend without a grant.
        ensure_no_managed_call(Ungranted::Load)?;
        if h.is_null() {
            bail!("Null engine handle");
        }
        let mode_str = cstr_to_str(mode_cstr)?;
        let mode = dinkster_nn::static_lora::StaticLoraStorageMode::from_name(mode_str)?;
        let specs = parse_ffi_adapter_hooks(hooks_json)?;
        let matched = (*h).engine.set_static_lora_merge(mode, specs)?;
        if !out_matched_sites.is_null() {
            *out_matched_sites = matched;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_clear_static_lora_merge(h: *mut DkH3EngineHandle) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_clear_static_lora_merge");
    let res = (|| -> Result<()> {
        // The engine reads its weights back from its checkpoint, without a grant.
        ensure_no_managed_call(Ungranted::Load)?;
        if h.is_null() {
            bail!("Null engine handle");
        }
        (*h).engine.clear_static_lora_merge()
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

impl_common_hooks_and_park_ffi!(
    DkUnetEngineHandle,
    dk_unet_attach_adapter_hooks,
    dk_unet_clear_adapter_hooks,
    dk_unet_reset_hook_schedules,
    dk_unet_update_hook_step_scales,
    dk_unet_set_explicit_hook_strengths,
    dk_unet_mapped_vmm_bytes,
    dk_unet_is_parked,
    dk_unet_park_to_host,
    dk_unet_resume_on_gpu
);
impl_window_plan_ffi!(
    DkUnetEngineHandle,
    dk_unet_set_window_plan,
    dk_unet_clear_window_plan
);

impl_common_hooks_and_park_ffi!(
    DkFluxEngineHandle,
    dk_flux_attach_adapter_hooks,
    dk_flux_clear_adapter_hooks,
    dk_flux_reset_hook_schedules,
    dk_flux_update_hook_step_scales,
    dk_flux_set_explicit_hook_strengths,
    dk_flux_mapped_vmm_bytes,
    dk_flux_is_parked,
    dk_flux_park_to_host,
    dk_flux_resume_on_gpu
);
impl_window_plan_ffi!(
    DkFluxEngineHandle,
    dk_flux_set_window_plan,
    dk_flux_clear_window_plan
);

impl_common_hooks_and_park_ffi!(
    DkWanEngineHandle,
    dk_wan_attach_adapter_hooks,
    dk_wan_clear_adapter_hooks,
    dk_wan_reset_hook_schedules,
    dk_wan_update_hook_step_scales,
    dk_wan_set_explicit_hook_strengths,
    dk_wan_mapped_vmm_bytes,
    dk_wan_is_parked,
    dk_wan_park_to_host,
    dk_wan_resume_on_gpu
);
impl_window_plan_ffi!(
    DkWanEngineHandle,
    dk_wan_set_window_plan,
    dk_wan_clear_window_plan
);

// ============================================================================
// Multi-GPU C-ABI Entry Points (`dk_device_count`, `dk_mgpu_{llm,flux,wan}_*`)
// ============================================================================

pub struct DkMgpuLlmHandle {
    pub engine: Qwen3LlmWorkgroup,
}

pub struct DkMgpuFluxHandle {
    pub engine: FluxMultiGpuEngine,
    pub window_layers: Vec<WindowPlanLayer>,
}

/// A diffusion engine and the window plan of its next forward. The engine is kept in
/// `execution`, which lends it to a call the handle's kind allows and to no other.
pub struct DkDiffusionHandle {
    pub window_layers: Vec<WindowPlanLayer>,
    pub(crate) execution: managed::Execution<UniversalMultiGpuEngine>,
}

pub type DkMgpuWanHandle = DkDiffusionHandle;

#[no_mangle]
pub extern "C" fn dk_cuda_visible_device_count() -> usize {
    CudaBackend::device_count()
}

#[no_mangle]
pub extern "C" fn dk_idle_context_bytes(ordinal: i32) -> usize {
    CudaBackend::idle_context_bytes(ordinal)
}

#[no_mangle]
pub extern "C" fn dk_last_process_vram_bytes(ordinal: i32) -> usize {
    CudaBackend::last_process_vram_bytes(ordinal).unwrap_or(usize::MAX)
}

#[no_mangle]
pub unsafe extern "C" fn dk_backend_create_on_device(
    device_ordinal: usize,
    budget_bytes: usize,
) -> *mut DkBackendHandle {
    let _span = dinkster_hal::span_trace::call("dk_backend_create_on_device");
    match CudaBackend::new_on_device(device_ordinal, budget_bytes) {
        Ok(backend) => Box::into_raw(Box::new(DkBackendHandle { backend })),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_llm_engine_create(
    num_gpus: usize,
    per_gpu_budget_bytes: usize,
    mode_cstr: *const c_char,
    ckpt_path: *const c_char,
    max_seq_len: usize,
    max_prefill_len: usize,
) -> *mut DkMgpuLlmHandle {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_llm_engine_create");
    let res = (|| -> Result<DkMgpuLlmHandle> {
        ensure_no_managed_call(Ungranted::Load)?;
        let mode_s = if mode_cstr.is_null() {
            "tp"
        } else {
            cstr_to_str(mode_cstr)?
        };
        let path_s = cstr_to_str(ckpt_path)?;
        let opts = LlmLoadOptions {
            max_seq_len: max_seq_len.max(256),
            max_prefill_len: max_prefill_len.max(64),
            ..Default::default()
        };
        let engine = Qwen3LlmWorkgroup::load(
            num_gpus,
            per_gpu_budget_bytes,
            LlmParallelMode::parse(mode_s)?,
            path_s,
            &opts,
        )?;
        Ok(DkMgpuLlmHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_llm_engine_destroy(h: *mut DkMgpuLlmHandle) {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_llm_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_llm_generate(
    h: *mut DkMgpuLlmHandle,
    prompt_ids_ptr: *const i32,
    prompt_len: usize,
    max_new_tokens: usize,
    do_sample: i32,
    temperature: f32,
    top_k: usize,
    top_p: f32,
    seed: u64,
    out_ids_ptr: *mut i32,
    out_gen_len: *mut usize,
    out_metrics_f64: *mut f64, // [6]: [prefill_ms, decode_ms, total_ms, prefill_tps, decode_tps, eff_gbps]
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_llm_generate");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || prompt_ids_ptr.is_null() || out_ids_ptr.is_null() {
            bail!("Null pointer in dk_mgpu_llm_generate");
        }
        let prompt = std::slice::from_raw_parts(prompt_ids_ptr, prompt_len);
        let samp = LlmSamplingParams {
            max_new_tokens,
            do_sample: do_sample != 0,
            temperature,
            top_k,
            top_p,
            seed,
            stop_tokens: Vec::new(),
            truncate_at_eos: false,
            ..Default::default()
        };
        let r = (*h).engine.generate(prompt, &samp)?;
        let copy_n = r.generated_ids.len().min(max_new_tokens);
        std::ptr::copy_nonoverlapping(r.generated_ids.as_ptr(), out_ids_ptr, copy_n);
        if !out_gen_len.is_null() {
            *out_gen_len = copy_n;
        }
        if !out_metrics_f64.is_null() {
            let m = std::slice::from_raw_parts_mut(out_metrics_f64, 6);
            m[0] = r.prefill_ms;
            m[1] = r.decode_ms;
            m[2] = r.total_gen_ms;
            m[3] = r.prefill_tok_per_s;
            m[4] = r.decode_tok_per_s;
            m[5] = r.effective_gb_per_s;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_flux_engine_create(
    num_gpus: usize,
    per_gpu_budget_bytes: usize,
    ckpt_path: *const c_char,
) -> *mut DkMgpuFluxHandle {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_flux_engine_create");
    flux_handle(ensure_no_managed_call(Ungranted::Load).and_then(|()| {
        FluxMultiGpuEngine::load(num_gpus, per_gpu_budget_bytes, cstr_to_str(ckpt_path)?)
    }))
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_flux_engine_create_on_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
    ckpt_path: *const c_char,
) -> *mut DkMgpuFluxHandle {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_flux_engine_create_on_backends");
    flux_handle(assigned_backends(handles, count).and_then(|backends| {
        FluxMultiGpuEngine::load_on_backends(backends, cstr_to_str(ckpt_path)?)
    }))
}

fn flux_handle(result: Result<FluxMultiGpuEngine>) -> *mut DkMgpuFluxHandle {
    match result {
        Ok(engine) => Box::into_raw(Box::new(DkMgpuFluxHandle {
            engine,
            window_layers: Vec::new(),
        })),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_flux_engine_destroy(h: *mut DkMgpuFluxHandle) {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_flux_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_flux_set_window_plan(
    h: *mut DkMgpuFluxHandle,
    plan_json: *const c_char,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_flux_set_window_plan");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null Flux multi-GPU handle");
        }
        (*h).window_layers = parse_ffi_window_plan(plan_json)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_flux_forward_f32(
    h: *mut DkMgpuFluxHandle,
    mode_cstr: *const c_char,
    x_ptr: *const f32,
    x_len: usize,
    timestep: f32,
    step_idx: usize,
    pos_ctx_ptr: *const f32,
    pos_ctx_len: usize,
    pos_s_txt: usize,
    pos_y_ptr: *const f32,
    pos_y_len: usize,
    guidance_val: f32,
    has_guidance: i32,
    neg_ctx_ptr: *const f32,
    neg_ctx_len: usize,
    neg_s_txt: usize,
    neg_y_ptr: *const f32,
    neg_y_len: usize,
    cfg_scale: f32,
    b: usize,
    h_orig: usize,
    w_orig: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_flux_forward_f32");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || x_ptr.is_null() || pos_ctx_ptr.is_null() || out_ptr.is_null() {
            bail!("Null pointer in dk_mgpu_flux_forward_f32");
        }
        let mode_s = if mode_cstr.is_null() {
            "auto"
        } else {
            cstr_to_str(mode_cstr)?
        };
        let x = std::slice::from_raw_parts(x_ptr, x_len);
        let p_ctx = std::slice::from_raw_parts(pos_ctx_ptr, pos_ctx_len);
        let p_y = if !pos_y_ptr.is_null() && pos_y_len > 0 {
            Some(std::slice::from_raw_parts(pos_y_ptr, pos_y_len))
        } else {
            None
        };
        let g_opt = if has_guidance != 0 {
            Some(guidance_val)
        } else {
            None
        };
        let pos_cond = FluxConditioning::from_f32(p_ctx, pos_s_txt, p_y, g_opt);
        let neg_cond = if !neg_ctx_ptr.is_null() && neg_ctx_len > 0 {
            let n_ctx = std::slice::from_raw_parts(neg_ctx_ptr, neg_ctx_len);
            let n_y = if !neg_y_ptr.is_null() && neg_y_len > 0 {
                Some(std::slice::from_raw_parts(neg_y_ptr, neg_y_len))
            } else {
                None
            };
            Some(FluxConditioning::from_f32(n_ctx, neg_s_txt, n_y, g_opt))
        } else {
            None
        };

        let out = (*h).engine.forward_step_f32(
            MultiGpuDiffusionMode::parse(mode_s)?,
            x,
            timestep,
            step_idx,
            &pos_cond,
            neg_cond.as_ref(),
            cfg_scale,
            &(*h).window_layers,
            b,
            h_orig,
            w_orig,
        )?;
        if out.len() != out_len {
            bail!(
                "dk_mgpu_flux_forward_f32 output len {} != expected {out_len}",
                out.len()
            );
        }
        std::ptr::copy_nonoverlapping(out.as_ptr(), out_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_wan_engine_create(
    num_gpus: usize,
    per_gpu_budget_bytes: usize,
    ckpt_path: *const c_char,
) -> *mut DkMgpuWanHandle {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_wan_engine_create");
    wan_handle(ensure_no_managed_call(Ungranted::Load).and_then(|()| {
        UniversalMultiGpuEngine::spawn(num_gpus, per_gpu_budget_bytes, cstr_to_str(ckpt_path)?)
    }))
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_wan_engine_create_on_backends(
    handles: *const *const DkBackendHandle,
    count: usize,
    ckpt_path: *const c_char,
) -> *mut DkMgpuWanHandle {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_wan_engine_create_on_backends");
    wan_handle(assigned_backends(handles, count).and_then(|backends| {
        UniversalMultiGpuEngine::spawn_on_backends(backends, cstr_to_str(ckpt_path)?)
    }))
}

fn wan_handle(result: Result<UniversalMultiGpuEngine>) -> *mut DkMgpuWanHandle {
    diffusion_handle(result, DiffusionFamilyKind::Wan)
}

fn diffusion_handle(
    result: Result<UniversalMultiGpuEngine>,
    family: DiffusionFamilyKind,
) -> *mut DkDiffusionHandle {
    let res = result.and_then(|engine| {
        if engine.family_kind() != family {
            bail!("Expected a {family:?} checkpoint");
        }
        Ok(DkDiffusionHandle {
            window_layers: Vec::new(),
            execution: managed::Execution::ungranted(engine),
        })
    });
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_wan_engine_destroy(h: *mut DkMgpuWanHandle) {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_wan_engine_destroy");
    dk_mgpu_diffusion_engine_destroy(h);
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_diffusion_engine_destroy(h: *mut DkDiffusionHandle) {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_diffusion_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_wan_set_window_plan(
    h: *mut DkMgpuWanHandle,
    plan_json: *const c_char,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_wan_set_window_plan");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null Wan multi-GPU handle");
        }
        (*h).window_layers = parse_ffi_window_plan(plan_json)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_mgpu_wan_forward_f32(
    h: *mut DkMgpuWanHandle,
    mode_cstr: *const c_char,
    x_ptr: *const f32,
    x_len: usize,
    timestep: f32,
    step_idx: usize,
    pos_ctx_ptr: *const f32,
    pos_ctx_len: usize,
    pos_s_txt: usize,
    neg_ctx_ptr: *const f32,
    neg_ctx_len: usize,
    neg_s_txt: usize,
    cfg_scale: f32,
    b: usize,
    f_orig: usize,
    h_orig: usize,
    w_orig: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_mgpu_wan_forward_f32");
    let res = (|| -> Result<()> {
        // The handle lends its engine to a call that carries no grant, and asks once
        // whether such a call may start, before any other argument is read. With no
        // handle the call is asked about here.
        let engine = match h.as_mut() {
            Some(handle) => &*handle.execution.run_ungranted()?,
            None => {
                ensure_no_managed_call(Ungranted::Call)?;
                bail!("Null pointer in dk_mgpu_wan_forward_f32");
            }
        };
        if x_ptr.is_null() || pos_ctx_ptr.is_null() || out_ptr.is_null() {
            bail!("Null pointer in dk_mgpu_wan_forward_f32");
        }
        let mode_s = if mode_cstr.is_null() {
            "auto"
        } else {
            cstr_to_str(mode_cstr)?
        };
        let x = std::slice::from_raw_parts(x_ptr, x_len);
        let p_ctx = std::slice::from_raw_parts(pos_ctx_ptr, pos_ctx_len);
        let mode = MultiGpuDiffusionMode::parse(mode_s)?;
        // Keep each prompt's BF16 projection shapes stable. Combining rows changes
        // rounding through the transformer, even with identical text in both lanes.
        let shape = DiffusionTensorShape {
            b: 1,
            c: engine.in_channels(),
            f: f_orig,
            h: h_orig,
            w: w_orig,
        };
        let expected = [b, shape.c, shape.f, shape.h, shape.w]
            .into_iter()
            .try_fold(1usize, usize::checked_mul);
        if x_len == 0
            || expected != Some(x_len)
            || out_len != x_len
            || shape.c != engine.out_channels()
        {
            bail!("Wan multi-GPU forward requires a latent matching the input and output channels");
        }
        let conditioning = |ctx: &[f32], tokens: usize| -> Result<Vec<DiffusionConditioning>> {
            let width = engine.context_dim();
            let rows = tokens
                .checked_mul(width)
                .context("Wan context size overflow")?;
            let batch = ctx.len().checked_div(rows).context("Empty Wan context")?;
            if (batch != 1 && batch != b) || ctx.len() != batch * rows {
                bail!("Expected one Wan context or one per batch item, each [{tokens}, {width}]");
            }
            Ok(ctx
                .chunks_exact(rows)
                .map(|item| DiffusionConditioning::new(item.to_vec(), 1, tokens, width))
                .collect())
        };
        let pos_cond = conditioning(p_ctx, pos_s_txt)?;
        let neg_cond = if !neg_ctx_ptr.is_null() && neg_ctx_len > 0 {
            let n_ctx = std::slice::from_raw_parts(neg_ctx_ptr, neg_ctx_len);
            Some(conditioning(n_ctx, neg_s_txt)?)
        } else {
            None
        };
        for (i, item) in x.chunks_exact(shape.numel()).enumerate() {
            let out = engine.eval_step_f32(
                mode,
                item,
                shape,
                timestep,
                StepInput::RawTimestep,
                step_idx,
                &pos_cond[i % pos_cond.len()],
                neg_cond.as_ref().map(|neg| &neg[i % neg.len()]),
                cfg_scale,
                &(*h).window_layers,
            )?;
            if out.len() != item.len() {
                bail!("Wan output length does not match the input latent");
            }
            std::ptr::copy_nonoverlapping(out.as_ptr(), out_ptr.add(i * item.len()), item.len());
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// Low-Bit Quantization, Sparse Attention, & 2D Image VAE C-ABI Entry Points
// ============================================================================

#[no_mangle]
pub unsafe extern "C" fn dk_flux_set_pv_skip_eps(
    h: *mut DkFluxEngineHandle,
    enable: i32,
    eps: f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_set_pv_skip_eps");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkFluxEngineHandle");
        }
        (*h).engine
            .set_pv_skip_eps(if enable != 0 { Some(eps) } else { None })?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_flux_read_pv_skip_stats(
    h: *const DkFluxEngineHandle,
    out_skipped: *mut u64,
    out_total: *mut u64,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_flux_read_pv_skip_stats");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkFluxEngineHandle");
        }
        let (sk, tot) = (*h).engine.read_pv_skip_stats()?;
        if !out_skipped.is_null() {
            *out_skipped = sk;
        }
        if !out_total.is_null() {
            *out_total = tot;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_set_pv_skip_eps(
    h: *mut DkWanEngineHandle,
    enable: i32,
    eps: f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_set_pv_skip_eps");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkWanEngineHandle");
        }
        (*h).engine
            .set_pv_skip_eps(if enable != 0 { Some(eps) } else { None })?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_read_pv_skip_stats(
    h: *const DkWanEngineHandle,
    out_skipped: *mut u64,
    out_total: *mut u64,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_read_pv_skip_stats");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkWanEngineHandle");
        }
        let (sk, tot) = (*h).engine.read_pv_skip_stats()?;
        if !out_skipped.is_null() {
            *out_skipped = sk;
        }
        if !out_total.is_null() {
            *out_total = tot;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_image_vae_decode_f32(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    latent_chw_ptr: *const f32,
    latent_len: usize,
    lat_h: usize,
    lat_w: usize,
    out_rgb_hwc_ptr: *mut f32,
    out_rgb_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_image_vae_decode_f32");
    let res = (|| -> Result<()> {
        if backend_h.is_null() || latent_chw_ptr.is_null() || out_rgb_hwc_ptr.is_null() {
            bail!("Null pointer in dk_minimax_image_vae_decode_f32");
        }
        let ckpt = cstr_to_str(ckpt_path)?;
        let lat = std::slice::from_raw_parts(latent_chw_ptr, latent_len);
        let dec = decode_minimax_image_vae(ungranted_backend(backend_h)?, ckpt, lat, lat_h, lat_w)?;
        if dec.frames.len() != out_rgb_len {
            bail!(
                "dk_minimax_image_vae_decode_f32 output len {} != expected {out_rgb_len}",
                dec.frames.len()
            );
        }
        std::ptr::copy_nonoverlapping(dec.frames.as_ptr(), out_rgb_hwc_ptr, out_rgb_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// A Qwen3-VL encoder with its vision tower.
pub(crate) struct Qwen3Vl {
    engine: Qwen3VlEncoder,
    /// Loaded by the first prompt with images.
    vision: Option<Qwen3VlVisionTower>,
}

impl AtRest for Qwen3Vl {
    fn mapped_bytes(&self) -> usize {
        self.engine.mapped_vmm_bytes()
            + self.vision.as_ref().map_or(0, Qwen3VlVisionTower::mapped_vmm_bytes)
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        self.engine.host_weight_owners()
    }

    fn part_weight_owners(&self) -> Option<Vec<Arc<dyn dinkster_hal::HostWeightOwner>>> {
        self.vision.as_ref().map(Qwen3VlVisionTower::host_weight_owners)
    }

    fn is_parked(&self) -> bool {
        self.engine.is_parked() && self.vision.as_ref().map_or(true, ParkableStage::is_parked)
    }

    fn park(&mut self) -> Result<usize> {
        let mut freed = self.engine.park_to_host()?;
        if let Some(tower) = &mut self.vision {
            freed += tower.park_to_host()?;
        }
        Ok(freed)
    }
}

pub struct DkQwen3VlEncoderHandle {
    backend: Arc<CudaBackend>,
    ckpt: String,
    hidden_size: usize,
    pub(crate) execution: managed::Execution<Qwen3Vl>,
}

pub struct DkQwen3VlPrefixHandle {
    pub cache: Qwen3VlPrefixCache,
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkQwen3VlEncoderHandle {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_create");
    into_handle(
        ungranted_backend(backend_h)
            .and_then(|backend| load_qwen3vl(backend, cstr_to_str(ckpt_path)?, Keep::Ungranted)),
    )
}

fn load_qwen3vl(
    backend: &Arc<CudaBackend>,
    ckpt: &str,
    keep: Keep,
) -> Result<DkQwen3VlEncoderHandle> {
    let engine = Qwen3VlEncoder::load(backend, ckpt)?;
    Ok(DkQwen3VlEncoderHandle {
        backend: Arc::clone(backend),
        ckpt: ckpt.to_string(),
        hidden_size: engine.arch().hidden_size,
        execution: keep.hold(Qwen3Vl { engine, vision: None }),
    })
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_destroy(h: *mut DkQwen3VlEncoderHandle) {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_hidden_size(h: *const DkQwen3VlEncoderHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).hidden_size
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_encode(
    h: *mut DkQwen3VlEncoderHandle,
    token_ids_ptr: *const i64,
    modality_tags_ptr: *const i64,
    seq_len: usize,
    out_hidden_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_encode");
    let res = (|| -> Result<()> {
        if h.is_null()
            || token_ids_ptr.is_null()
            || modality_tags_ptr.is_null()
            || out_hidden_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_qwen3vl_encoder_encode");
        }
        let ids = std::slice::from_raw_parts(token_ids_ptr, seq_len);
        let tags = std::slice::from_raw_parts(modality_tags_ptr, seq_len);
        let (_running, model) = (*h).execution.run()?;
        let enc = model.engine.encode(ids, tags)?;
        if enc.hidden_states.len() != out_len {
            bail!(
                "dk_qwen3vl_encoder_encode output len {} != expected {out_len}",
                enc.hidden_states.len()
            );
        }
        std::ptr::copy_nonoverlapping(enc.hidden_states.as_ptr(), out_hidden_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Encodes a prompt with `num_images` images or frame pairs. Image `i` stands at tokens
/// `image_index[i]..` and has `grid_h[i]` by `grid_w[i]` patches; `patches` holds every
/// image's `[grid_h * grid_w, 1536]` normalized patch values one after another, in the
/// processor's order. The vision tower runs each image and the encoder reads the result.
#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_encode_images(
    h: *mut DkQwen3VlEncoderHandle,
    token_ids_ptr: *const i64,
    modality_tags_ptr: *const i64,
    seq_len: usize,
    num_images: usize,
    image_index_ptr: *const usize,
    grid_h_ptr: *const usize,
    grid_w_ptr: *const usize,
    patches_ptr: *const f32,
    patches_len: usize,
    out_hidden_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_encode_images");
    let res = (|| -> Result<()> {
        if h.is_null()
            || token_ids_ptr.is_null()
            || modality_tags_ptr.is_null()
            || image_index_ptr.is_null()
            || grid_h_ptr.is_null()
            || grid_w_ptr.is_null()
            || patches_ptr.is_null()
            || out_hidden_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_qwen3vl_encoder_encode_images");
        }
        let handle = &mut *h;
        let (_running, model) =
            handle.execution.run_vision_tower(&handle.ckpt, &handle.backend)?;
        let ids = std::slice::from_raw_parts(token_ids_ptr, seq_len);
        let tags = std::slice::from_raw_parts(modality_tags_ptr, seq_len);
        let index = std::slice::from_raw_parts(image_index_ptr, num_images);
        let grid_h = std::slice::from_raw_parts(grid_h_ptr, num_images);
        let grid_w = std::slice::from_raw_parts(grid_w_ptr, num_images);
        let patches = std::slice::from_raw_parts(patches_ptr, patches_len);
        if model.vision.is_none() {
            model.vision = Qwen3VlVisionTower::load(&handle.backend, &handle.ckpt)?;
        }
        let Some(tower) = model.vision.as_mut() else {
            bail!("{} has no vision tower, so it cannot encode a prompt with images", handle.ckpt);
        };
        let mut spans = Vec::with_capacity(num_images);
        let mut at = 0usize;
        for i in 0..num_images {
            let len = grid_h[i] * grid_w[i] * 1536;
            if at + len > patches.len() {
                bail!("dk_qwen3vl_encoder_encode_images was given fewer patch values than its grids need");
            }
            let out = tower.encode(&patches[at..at + len], grid_h[i], grid_w[i])?;
            at += len;
            spans.push(VisionSpan {
                index: index[i],
                rows: grid_h[i] / 2,
                cols: grid_w[i] / 2,
                merged: out.merged,
                deepstack: out.deepstack,
            });
        }
        if at != patches.len() {
            bail!("dk_qwen3vl_encoder_encode_images was given more patch values than its grids need");
        }
        let enc = model.engine.encode_with_vision(ids, tags, &spans)?;
        if enc.hidden_states.len() != out_len {
            bail!(
                "dk_qwen3vl_encoder_encode_images output len {} != expected {out_len}",
                enc.hidden_states.len()
            );
        }
        std::ptr::copy_nonoverlapping(enc.hidden_states.as_ptr(), out_hidden_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_cache_prefix(
    h: *mut DkQwen3VlEncoderHandle,
    prefix_ids_ptr: *const i64,
    prefix_tags_ptr: *const i64,
    prefix_len: usize,
) -> *mut DkQwen3VlPrefixHandle {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_cache_prefix");
    let res = (|| -> Result<DkQwen3VlPrefixHandle> {
        if h.is_null() || prefix_ids_ptr.is_null() || prefix_tags_ptr.is_null() {
            bail!("Null pointer in dk_qwen3vl_encoder_cache_prefix");
        }
        let ids = std::slice::from_raw_parts(prefix_ids_ptr, prefix_len);
        let tags = std::slice::from_raw_parts(prefix_tags_ptr, prefix_len);
        let (_running, model) = (*h).execution.run()?;
        let cache = model.engine.cache_prefix(ids, tags)?;
        Ok(DkQwen3VlPrefixHandle { cache })
    })();
    match res {
        Ok(p) => Box::into_raw(Box::new(p)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_prefix_destroy(p: *mut DkQwen3VlPrefixHandle) {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_prefix_destroy");
    if !p.is_null() {
        drop(Box::from_raw(p));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_encode_with_prefix(
    h: *mut DkQwen3VlEncoderHandle,
    prefix_h: *const DkQwen3VlPrefixHandle,
    suffix_ids_ptr: *const i64,
    suffix_tags_ptr: *const i64,
    suffix_len: usize,
    out_hidden_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_encode_with_prefix");
    let res = (|| -> Result<()> {
        if h.is_null()
            || prefix_h.is_null()
            || suffix_ids_ptr.is_null()
            || suffix_tags_ptr.is_null()
            || out_hidden_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_qwen3vl_encoder_encode_with_prefix");
        }
        let ids = std::slice::from_raw_parts(suffix_ids_ptr, suffix_len);
        let tags = std::slice::from_raw_parts(suffix_tags_ptr, suffix_len);
        let (_running, model) = (*h).execution.run()?;
        let enc = model.engine.encode_with_prefix(&(*prefix_h).cache, ids, tags)?;
        if enc.hidden_states.len() != out_len {
            bail!(
                "dk_qwen3vl_encoder_encode_with_prefix output len {} != expected {out_len}",
                enc.hidden_states.len()
            );
        }
        std::ptr::copy_nonoverlapping(enc.hidden_states.as_ptr(), out_hidden_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_park_to_host(
    h: *mut DkQwen3VlEncoderHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkQwen3VlEncoderHandle");
        }
        let freed = (*h).execution.at_rest_mut().park()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_resume_on_gpu(
    h: *mut DkQwen3VlEncoderHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_resume_on_gpu");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkQwen3VlEncoderHandle");
        }
        // Returning weights to the device takes model memory, so it needs the grant.
        let (_running, model) = (*h).execution.run()?;
        let mapped = model.engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// MiniMax-H3 audio VAE decoder C-ABI
// ============================================================================

pub struct DkMiniMaxAudioVaeHandle {
    pub(crate) execution: managed::Execution<MiniMaxAudioVaeDecoder>,
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_audio_weight_owners(h: &DkMiniMaxAudioVaeHandle) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkMiniMaxAudioVaeHandle {
    let _span = dinkster_hal::span_trace::call("dk_minimax_audio_vae_create");
    into_handle(
        ungranted_backend(backend_h)
            .and_then(|backend| load_audio_vae(backend, cstr_to_str(ckpt_path)?, Keep::Ungranted)),
    )
}

fn load_audio_vae(
    backend: &Arc<CudaBackend>,
    ckpt: &str,
    keep: Keep,
) -> Result<DkMiniMaxAudioVaeHandle> {
    let decoder = MiniMaxAudioVaeDecoder::load(backend, ckpt)?;
    Ok(DkMiniMaxAudioVaeHandle { execution: keep.hold(decoder) })
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_destroy(h: *mut DkMiniMaxAudioVaeHandle) {
    let _span = dinkster_hal::span_trace::call("dk_minimax_audio_vae_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Decodes a latent `[1, 32, 2, t_aud]` into `out_waveform_f32_ptr`, `[1, 800 * t_aud, 2]`.
#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_decode_f32(
    h: *mut DkMiniMaxAudioVaeHandle,
    latent_f32_ptr: *const f32,
    latent_len: usize,
    t_aud: usize,
    out_waveform_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_audio_vae_decode_f32");
    let res = (|| -> Result<()> {
        if h.is_null() || latent_f32_ptr.is_null() || out_waveform_f32_ptr.is_null() {
            bail!("Null pointer in dk_minimax_audio_vae_decode_f32");
        }
        if latent_len != 32 * 2 * t_aud {
            bail!("dk_minimax_audio_vae_decode_f32 latent len {latent_len} != 64 * {t_aud}");
        }
        let latent = std::slice::from_raw_parts(latent_f32_ptr, latent_len);
        let (_running, decoder) = (*h)
            .execution
            .run_within(|path| WeightSpec::H3AudioDecoder { path, steps: t_aud })?;
        let dec = decoder.decode(latent, t_aud)?;
        if dec.waveform.len() != out_len {
            bail!(
                "dk_minimax_audio_vae_decode_f32 output len {} != expected {out_len}",
                dec.waveform.len()
            );
        }
        std::ptr::copy_nonoverlapping(dec.waveform.as_ptr(), out_waveform_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_mapped_vmm_bytes(h: *const DkMiniMaxAudioVaeHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).execution.at_rest().mapped_bytes()
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_is_parked(h: *const DkMiniMaxAudioVaeHandle) -> i32 {
    if h.is_null() {
        return 0;
    }
    i32::from((*h).execution.at_rest().is_parked())
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_park_to_host(
    h: *mut DkMiniMaxAudioVaeHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_audio_vae_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkMiniMaxAudioVaeHandle");
        }
        let freed = (*h).execution.at_rest_mut().park()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// MiniMax-H3 video VAE decoder C-ABI
// ============================================================================

/// The decoder and the frame encoder of one MiniMax H3 video VAE checkpoint: the one
/// its load asked for, and the frame encoder once a call has encoded with it.
pub(crate) struct H3VideoVae {
    decoder: Option<MiniMaxVideoVaeDecoder>,
    encoder: Option<MiniMaxVideoVaeFrameEncoder>,
}

impl AtRest for H3VideoVae {
    fn mapped_bytes(&self) -> usize {
        self.decoder.as_ref().map_or(0, MiniMaxVideoVaeDecoder::mapped_vmm_bytes)
            + self.encoder.as_ref().map_or(0, MiniMaxVideoVaeFrameEncoder::mapped_vmm_bytes)
    }

    fn host_weight_owners(&self) -> Vec<Arc<dyn dinkster_hal::HostWeightOwner>> {
        let encoder = self.encoder.iter().flat_map(|encoder| encoder.host_weight_owners());
        encoder
            .chain(self.decoder.iter().flat_map(|decoder| decoder.host_weight_owners()))
            .collect()
    }

    fn is_parked(&self) -> bool {
        self.decoder.as_ref().map_or(true, MiniMaxVideoVaeDecoder::is_parked)
            && self.encoder.as_ref().map_or(true, MiniMaxVideoVaeFrameEncoder::is_parked)
    }

    fn park(&mut self) -> Result<usize> {
        let mut freed = 0;
        if let Some(decoder) = &mut self.decoder {
            freed += decoder.park_to_host()?;
        }
        if let Some(encoder) = &mut self.encoder {
            freed += encoder.park_to_host()?;
        }
        Ok(freed)
    }
}

pub struct DkMiniMaxVideoVaeHandle {
    backend: Arc<CudaBackend>,
    ckpt: String,
    /// How the decoder shapes what it decodes, on a handle that has one.
    decoded: Option<DecodedShape>,
    pub(crate) execution: managed::Execution<H3VideoVae>,
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_frame_weight_owners(h: &DkMiniMaxVideoVaeHandle) -> *mut DkWeightOwners {
    weight_owners(h.execution.at_rest().host_weight_owners())
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_frame_encoder_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkMiniMaxVideoVaeHandle {
    let _span = dinkster_hal::span_trace::call("dk_h3_frame_encoder_create");
    video_vae_handle(backend_h, ckpt_path, true)
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_create(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkMiniMaxVideoVaeHandle {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_create");
    video_vae_handle(backend_h, ckpt_path, false)
}

unsafe fn video_vae_handle(
    backend_h: *const DkBackendHandle,
    ckpt_path: *const c_char,
    encode_only: bool,
) -> *mut DkMiniMaxVideoVaeHandle {
    into_handle(
        ungranted_backend(backend_h)
            .and_then(|backend| {
                load_video_vae(backend, cstr_to_str(ckpt_path)?, encode_only, Keep::Ungranted)
            }),
    )
}

fn load_video_vae(
    backend: &Arc<CudaBackend>,
    ckpt: &str,
    encode_only: bool,
    keep: Keep,
) -> Result<DkMiniMaxVideoVaeHandle> {
    let decoder =
        (!encode_only).then(|| MiniMaxVideoVaeDecoder::load(backend, ckpt)).transpose()?;
    let encoder =
        encode_only.then(|| MiniMaxVideoVaeFrameEncoder::load(backend, ckpt)).transpose()?;
    Ok(DkMiniMaxVideoVaeHandle {
        backend: Arc::clone(backend),
        ckpt: ckpt.to_string(),
        decoded: decoder.as_ref().map(MiniMaxVideoVaeDecoder::decoded_shape),
        execution: keep.hold(H3VideoVae { decoder, encoder }),
    })
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_destroy(h: *mut DkMiniMaxVideoVaeHandle) {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Writes the shape of the decode of a latent `[1, 24, t_lat, h_lat, w_lat]` to
/// `out_shape5`: `[1, frames, height, width, 3]`.
#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_output_shape(
    h: *const DkMiniMaxVideoVaeHandle,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    out_shape5: *mut usize,
) -> i32 {
    if h.is_null() || out_shape5.is_null() {
        return -1;
    }
    let Some(decoded) = (*h).decoded else { return -1 };
    let shape = decoded.of(t_lat, h_lat, w_lat);
    std::ptr::copy_nonoverlapping(shape.as_ptr(), out_shape5, 5);
    0
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_decode_f32(
    h: *mut DkMiniMaxVideoVaeHandle,
    latent_f32_ptr: *const f32,
    latent_len: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    out_frames_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_decode_f32");
    let res = (|| -> Result<()> {
        if h.is_null() || latent_f32_ptr.is_null() || out_frames_f32_ptr.is_null() {
            bail!("Null pointer in dk_minimax_video_vae_decode_f32");
        }
        let latent = std::slice::from_raw_parts(latent_f32_ptr, latent_len);
        let out_slice = std::slice::from_raw_parts_mut(out_frames_f32_ptr, out_len);
        let (_running, model) = (*h).execution.run_within(|path| WeightSpec::H3VideoDecoder {
            path,
            latent: [t_lat, h_lat, w_lat],
        })?;
        model.decoder.as_mut().context("Frame encoder cannot decode video")?
            .decode_into(latent, t_lat, h_lat, w_lat, out_slice)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_mapped_vmm_bytes(h: *const DkMiniMaxVideoVaeHandle) -> usize {
    if h.is_null() {
        return 0;
    }
    (*h).execution.at_rest().mapped_bytes()
}

/// Encodes one frame `[3, height, width]` with values in `[-1, 1]` to its normalized latent
/// `[24, height / 16, width / 16]`, as a keyframe is encoded.
#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_encode_frame_f32(
    h: *mut DkMiniMaxVideoVaeHandle,
    pixels_ptr: *const f32,
    height: usize,
    width: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_encode_frame_f32");
    dk_minimax_video_vae_encode_f32(h, pixels_ptr, 1, height, width, out_ptr, out_len)
}

/// Encodes contiguous `[frames,3,height,width]` pixels in `[-1,1]`.
#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_encode_f32(
    h: *mut DkMiniMaxVideoVaeHandle,
    pixels_ptr: *const f32,
    frames: usize,
    height: usize,
    width: usize,
    out_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_encode_f32");
    let res = (|| -> Result<()> {
        if h.is_null() || pixels_ptr.is_null() || out_ptr.is_null() {
            bail!("Null pointer in dk_minimax_video_vae_encode_f32");
        }
        let handle = &mut *h;
        let (_running, model) =
            handle.execution.run_frame_encoder(&handle.ckpt, &handle.backend)?;
        if model.encoder.is_none() {
            model.encoder =
                Some(MiniMaxVideoVaeFrameEncoder::load(&handle.backend, &handle.ckpt)?);
        }
        let encoder = model.encoder.as_mut().unwrap();
        let len = frames.checked_mul(3).and_then(|n| n.checked_mul(height))
            .and_then(|n| n.checked_mul(width)).filter(|&n| n <= isize::MAX as usize / 4)
            .context("Invalid MiniMax video dimensions")?;
        let pixels = std::slice::from_raw_parts(pixels_ptr, len);
        let latent = encoder.encode_video(pixels, frames, height, width)?;
        if latent.len() != out_len {
            bail!(
                "dk_minimax_video_vae_encode_f32 output len {} != expected {out_len}",
                latent.len()
            );
        }
        std::ptr::copy_nonoverlapping(latent.as_ptr(), out_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_is_parked(h: *const DkMiniMaxVideoVaeHandle) -> i32 {
    if h.is_null() {
        return 0;
    }
    i32::from((*h).execution.at_rest().is_parked())
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_park_to_host(
    h: *mut DkMiniMaxVideoVaeHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkMiniMaxVideoVaeHandle");
        }
        let freed = (*h).execution.at_rest_mut().park()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

// ============================================================================
// NextDiT (`Z-Image`, `Lumina2`, `OmniGen2`), `Qwen-Image`, `WanVAE`, `CLIP-L/G`, `T5`/`UMT5` C-ABI
// ============================================================================

pub struct DkNextDiTEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: NextDiTEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

pub struct DkQwenImageEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: QwenImageEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

pub struct DkWanVaeEngineHandle {
    pub backend: Arc<CudaBackend>,
    pub engine: WanVaeEngine,
    pub ext_in_ev: GpuEvent,
    pub ext_out_ev: GpuEvent,
}

pub struct DkClipTextEngineHandle {
    pub engine: ClipTextEngine,
}

pub struct DkT5EncoderEngineHandle {
    pub engine: T5EncoderEngine,
}

#[no_mangle]
pub unsafe extern "C" fn dk_nextdit_engine_create(
    bh: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkNextDiTEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_nextdit_engine_create");
    let res = (|| -> Result<DkNextDiTEngineHandle> {
        if bh.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(bh)?);
        let engine = NextDiTEngine::load(&backend, cstr_to_str(ckpt_path)?)?;
        let ext_in_ev = GpuEvent::new_on(&backend)?;
        let ext_out_ev = GpuEvent::new_on(&backend)?;
        Ok(DkNextDiTEngineHandle {
            backend,
            engine,
            ext_in_ev,
            ext_out_ev,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_nextdit_engine_destroy(h: *mut DkNextDiTEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_nextdit_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_nextdit_forward_device(
    h: *mut DkNextDiTEngineHandle,
    x_dev: *const c_void,
    b: usize,
    c: usize,
    lat_h: usize,
    lat_w: usize,
    x_dtype_code: i32,
    timesteps_ptr: *const f32,
    timesteps_len: usize,
    ctx_bf16_dev: *const c_void,
    b_ctx: usize,
    s_cap: usize,
    out_dev: *mut c_void,
    out_dtype_code: i32,
    caller_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_nextdit_forward_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || x_dev.is_null()
            || timesteps_ptr.is_null()
            || ctx_bf16_dev.is_null()
            || out_dev.is_null()
        {
            bail!("Null pointer in dk_nextdit_forward_device");
        }
        let handle = &mut *h;
        let x_dt = dtype_from_ffi_code(x_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let ts = std::slice::from_raw_parts(timesteps_ptr, timesteps_len);
        sync_stream_in(&handle.backend, &handle.ext_in_ev, caller_stream)?;
        handle.engine.forward_device(
            x_dev,
            b,
            c,
            lat_h,
            lat_w,
            x_dt,
            ts,
            ctx_bf16_dev,
            b_ctx,
            s_cap,
            out_dev,
            out_dt,
        )?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, caller_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_nextdit_park_to_host(
    h: *mut DkNextDiTEngineHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_nextdit_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkNextDiTEngineHandle");
        }
        let freed = (*h).engine.park_to_host()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_nextdit_resume_on_gpu(
    h: *mut DkNextDiTEngineHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_nextdit_resume_on_gpu");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkNextDiTEngineHandle");
        }
        let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_engine_create(
    bh: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkQwenImageEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_qwen_image_engine_create");
    let res = (|| -> Result<DkQwenImageEngineHandle> {
        if bh.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(bh)?);
        let engine = QwenImageEngine::load(&backend, cstr_to_str(ckpt_path)?)?;
        let ext_in_ev = GpuEvent::new_on(&backend)?;
        let ext_out_ev = GpuEvent::new_on(&backend)?;
        Ok(DkQwenImageEngineHandle {
            backend,
            engine,
            ext_in_ev,
            ext_out_ev,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_engine_destroy(h: *mut DkQwenImageEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_qwen_image_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_forward_device(
    h: *mut DkQwenImageEngineHandle,
    x_dev: *const c_void,
    x_dtype_code: i32,
    timesteps_ptr: *const f32,
    timesteps_len: usize,
    ctx_bf16_dev: *const c_void,
    s_txt: usize,
    out_dev: *mut c_void,
    out_dtype_code: i32,
    b: usize,
    lat_h: usize,
    lat_w: usize,
    caller_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen_image_forward_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || x_dev.is_null()
            || timesteps_ptr.is_null()
            || ctx_bf16_dev.is_null()
            || out_dev.is_null()
        {
            bail!("Null pointer in dk_qwen_image_forward_device");
        }
        let handle = &mut *h;
        let x_dt = dtype_from_ffi_code(x_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        let ts = std::slice::from_raw_parts(timesteps_ptr, timesteps_len);
        sync_stream_in(&handle.backend, &handle.ext_in_ev, caller_stream)?;
        handle.engine.forward_device(
            x_dev,
            x_dt,
            ts,
            ctx_bf16_dev,
            s_txt,
            out_dev,
            out_dt,
            b,
            lat_h,
            lat_w,
        )?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, caller_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_park_to_host(
    h: *mut DkQwenImageEngineHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen_image_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkQwenImageEngineHandle");
        }
        let freed = (*h).engine.park_to_host()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen_image_resume_on_gpu(
    h: *mut DkQwenImageEngineHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen_image_resume_on_gpu");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkQwenImageEngineHandle");
        }
        let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_engine_create(
    bh: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkWanVaeEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_engine_create");
    let res = (|| -> Result<DkWanVaeEngineHandle> {
        if bh.is_null() {
            bail!("Null DkBackendHandle");
        }
        let backend = Arc::clone(ungranted_backend(bh)?);
        let engine = WanVaeEngine::load(&backend, cstr_to_str(ckpt_path)?)?;
        let ext_in_ev = GpuEvent::new_on(&backend)?;
        let ext_out_ev = GpuEvent::new_on(&backend)?;
        Ok(DkWanVaeEngineHandle {
            backend,
            engine,
            ext_in_ev,
            ext_out_ev,
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_engine_destroy(h: *mut DkWanVaeEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_z_dim(h: *const DkWanVaeEngineHandle) -> usize {
    if h.is_null() {
        0
    } else {
        (*h).engine.z_dim()
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_patch_size(h: *const DkWanVaeEngineHandle) -> usize {
    if h.is_null() {
        0
    } else {
        (*h).engine.patch_size()
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_decode_device(
    h: *mut DkWanVaeEngineHandle,
    z_dev: *const c_void,
    in_dtype_code: i32,
    out_dev: *mut c_void,
    out_dtype_code: i32,
    b: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    caller_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_decode_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || z_dev.is_null() || out_dev.is_null() {
            bail!("Null pointer in dk_wan_vae_decode_device");
        }
        let handle = &mut *h;
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        sync_stream_in(&handle.backend, &handle.ext_in_ev, caller_stream)?;
        handle
            .engine
            .decode_device(z_dev, in_dt, out_dev, out_dt, b, t_lat, h_lat, w_lat)?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, caller_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_encode_device(
    h: *mut DkWanVaeEngineHandle,
    x_dev: *const c_void,
    in_dtype_code: i32,
    out_mu_dev: *mut c_void,
    out_dtype_code: i32,
    b: usize,
    t_vid: usize,
    h_vid: usize,
    w_vid: usize,
    caller_stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_encode_device");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || x_dev.is_null() || out_mu_dev.is_null() {
            bail!("Null pointer in dk_wan_vae_encode_device");
        }
        let handle = &mut *h;
        let in_dt = dtype_from_ffi_code(in_dtype_code)?;
        let out_dt = dtype_from_ffi_code(out_dtype_code)?;
        sync_stream_in(&handle.backend, &handle.ext_in_ev, caller_stream)?;
        handle
            .engine
            .encode_device(x_dev, in_dt, out_mu_dev, out_dt, b, t_vid, h_vid, w_vid)?;
        sync_stream_out(&handle.backend, &handle.ext_out_ev, caller_stream)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_park_to_host(
    h: *mut DkWanVaeEngineHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkWanVaeEngineHandle");
        }
        let freed = (*h).engine.park_to_host()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_wan_vae_resume_on_gpu(
    h: *mut DkWanVaeEngineHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_wan_vae_resume_on_gpu");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkWanVaeEngineHandle");
        }
        let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_engine_create(
    bh: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkClipTextEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_clip_text_engine_create");
    let res = (|| -> Result<DkClipTextEngineHandle> {
        if bh.is_null() {
            bail!("Null DkBackendHandle");
        }
        let engine = ClipTextEngine::load(ungranted_backend(bh)?, cstr_to_str(ckpt_path)?)?;
        Ok(DkClipTextEngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_engine_destroy(h: *mut DkClipTextEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_clip_text_engine_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_hidden_size(h: *const DkClipTextEngineHandle) -> usize {
    if h.is_null() {
        0
    } else {
        (*h).engine.hidden_size()
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_has_projection(h: *const DkClipTextEngineHandle) -> i32 {
    if h.is_null() {
        0
    } else {
        i32::from((*h).engine.has_text_projection())
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_encode_ids(
    h: *mut DkClipTextEngineHandle,
    token_ids_ptr: *const u32,
    batch_size: usize,
    seq_len: usize,
    out_final_f32: *mut f32,
    out_penult_f32: *mut f32,
    out_pooled_f32: *mut f32,
    out_proj_pooled_f32: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_clip_text_encode_ids");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || token_ids_ptr.is_null() {
            bail!("Null pointer in dk_clip_text_encode_ids");
        }
        let ids = std::slice::from_raw_parts(token_ids_ptr, batch_size * seq_len);
        let out = (*h).engine.encode_ids(ids, batch_size, seq_len)?;
        if !out_final_f32.is_null() {
            std::ptr::copy_nonoverlapping(
                out.final_hidden_f32.as_ptr(),
                out_final_f32,
                out.final_hidden_f32.len(),
            );
        }
        if !out_penult_f32.is_null() {
            std::ptr::copy_nonoverlapping(
                out.penultimate_hidden_f32.as_ptr(),
                out_penult_f32,
                out.penultimate_hidden_f32.len(),
            );
        }
        if !out_pooled_f32.is_null() {
            std::ptr::copy_nonoverlapping(
                out.pooled_f32.as_ptr(),
                out_pooled_f32,
                out.pooled_f32.len(),
            );
        }
        if !out_proj_pooled_f32.is_null() {
            if let Some(ref pp) = out.projected_pooled_f32 {
                std::ptr::copy_nonoverlapping(pp.as_ptr(), out_proj_pooled_f32, pp.len());
            }
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_park_to_host(
    h: *mut DkClipTextEngineHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_clip_text_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkClipTextEngineHandle");
        }
        let freed = (*h).engine.park_to_host()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_clip_text_resume_on_gpu(
    h: *mut DkClipTextEngineHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_clip_text_resume_on_gpu");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkClipTextEngineHandle");
        }
        let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_create(
    bh: *const DkBackendHandle,
    ckpt_path: *const c_char,
) -> *mut DkT5EncoderEngineHandle {
    let _span = dinkster_hal::span_trace::call("dk_t5_encoder_create");
    let res = (|| -> Result<DkT5EncoderEngineHandle> {
        if bh.is_null() {
            bail!("Null DkBackendHandle");
        }
        let engine = T5EncoderEngine::open(ungranted_backend(bh)?, cstr_to_str(ckpt_path)?)?;
        Ok(DkT5EncoderEngineHandle { engine })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_destroy(h: *mut DkT5EncoderEngineHandle) {
    let _span = dinkster_hal::span_trace::call("dk_t5_encoder_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_hidden_size(h: *const DkT5EncoderEngineHandle) -> usize {
    if h.is_null() {
        0
    } else {
        (*h).engine.hidden_size()
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_is_umt5(h: *const DkT5EncoderEngineHandle) -> i32 {
    if h.is_null() {
        0
    } else {
        i32::from((*h).engine.is_umt5())
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_encode_ids(
    h: *mut DkT5EncoderEngineHandle,
    token_ids_ptr: *const u32,
    batch_size: usize,
    seq_len: usize,
    out_hidden_f32: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_t5_encoder_encode_ids");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || token_ids_ptr.is_null() || out_hidden_f32.is_null() {
            bail!("Null pointer in dk_t5_encoder_encode_ids");
        }
        let ids = std::slice::from_raw_parts(token_ids_ptr, batch_size * seq_len);
        let out = (*h).engine.encode_ids(ids, batch_size, seq_len)?;
        std::ptr::copy_nonoverlapping(
            out.hidden_states_f32.as_ptr(),
            out_hidden_f32,
            out.hidden_states_f32.len(),
        );
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_park_to_host(
    h: *mut DkT5EncoderEngineHandle,
    out_freed_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_t5_encoder_park_to_host");
    let res = (|| -> Result<()> {
        if h.is_null() {
            bail!("Null DkT5EncoderEngineHandle");
        }
        let freed = (*h).engine.park_to_host()?;
        if !out_freed_bytes.is_null() {
            *out_freed_bytes = freed;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_t5_encoder_resume_on_gpu(
    h: *mut DkT5EncoderEngineHandle,
    headroom_bytes: usize,
    out_mapped_bytes: *mut usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_t5_encoder_resume_on_gpu");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() {
            bail!("Null DkT5EncoderEngineHandle");
        }
        let mapped = (*h).engine.resume_on_gpu(headroom_bytes)?;
        if !out_mapped_bytes.is_null() {
            *out_mapped_bytes = mapped;
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ffi_attention_capabilities(
    out_has_cudnn: *mut i32,
    out_cudnn_version: *mut usize,
    out_has_sage3_nvfp4: *mut i32,
) {
    let _span = dinkster_hal::span_trace::call("dk_ffi_attention_capabilities");
    if !out_has_cudnn.is_null() {
        *out_has_cudnn = i32::from(dinkster_kernels::dk_has_cudnn_sdpa());
    }
    if !out_cudnn_version.is_null() {
        *out_cudnn_version = dinkster_kernels::dk_cudnn_version();
    }
    if !out_has_sage3_nvfp4.is_null() {
        *out_has_sage3_nvfp4 = i32::from(dinkster_kernels::dk_has_sage3_nvfp4());
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_ffi_attention_prewarm(
    workspace_ptr: *mut c_void,
    workspace_bytes: usize,
) {
    let _span = dinkster_hal::span_trace::call("dk_ffi_attention_prewarm");
    dinkster_kernels::dk_set_attention_workspace(workspace_ptr, workspace_bytes);
    dinkster_kernels::dk_prewarm_fa_tma_ws();
    dinkster_kernels::dk_prewarm_sage3_nvfp4();
    dinkster_kernels::dk_prewarm_cudnn_sdpa();
}

#[no_mangle]
pub unsafe extern "C" fn dk_ffi_attention_fwd(
    policy_name: *const c_char,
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
    workspace_ptr: *mut c_void,
    workspace_bytes: usize,
    b: usize,
    sq: usize,
    skv: usize,
    hq: usize,
    hkv: usize,
    head_dim: usize,
    is_bf16: i32,
    is_causal: i32,
    step_idx: usize,
    total_steps: usize,
    stream: *mut c_void,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_ffi_attention_fwd");
    let res = (|| -> Result<()> {
        let p_str = if policy_name.is_null() {
            "auto_exact"
        } else {
            cstr_to_str(policy_name)?
        };
        let mut opts = match p_str {
            "spark_noreblock_top25" => {
                let mut o = dinkster_nn::AttentionOptions::from_preset_name("spark_top25")?;
                o.spark_reblock = false;
                o
            }
            "spark_noreweight_top25" => {
                let mut o = dinkster_nn::AttentionOptions::from_preset_name("spark_top25")?;
                o.spark_reweight = false;
                o
            }
            other => dinkster_nn::AttentionOptions::from_preset_name(other)?,
        };
        if matches!(
            opts.policy,
            dinkster_nn::AttentionPrecisionPolicy::CkInt8
                | dinkster_nn::AttentionPrecisionPolicy::SolSparse
                | dinkster_nn::AttentionPrecisionPolicy::SparkSparse
        ) && opts.min_tokens == 0
        {
            opts.min_tokens = 128;
        }
        dinkster_kernels::dk_set_attention_workspace(workspace_ptr, workspace_bytes);
        let _guard =
            dinkster_nn::AttentionStepGuard::with_options(opts, step_idx, total_steps.max(1));
        if is_bf16 != 0 {
            dinkster_kernels::flash_attn_bf16_strided_out_checked(
                q,
                q_stride_b,
                q_stride_s,
                k,
                k_stride_b,
                k_stride_s,
                v,
                v_stride_b,
                v_stride_s,
                out,
                o_stride_b,
                o_stride_s,
                b,
                sq,
                skv,
                hq,
                hkv,
                head_dim,
                is_causal != 0,
                stream,
            )
        } else {
            dinkster_kernels::flash_attn_f16_strided_out_checked(
                q,
                q_stride_b,
                q_stride_s,
                k,
                k_stride_b,
                k_stride_s,
                v,
                v_stride_b,
                v_stride_s,
                out,
                o_stride_b,
                o_stride_s,
                b,
                sq,
                skv,
                hq,
                hkv,
                head_dim,
                is_causal != 0,
                stream,
            )
        }
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

/// Generates initial sampling noise into `out_f32` (`shape_ptr[0..ndim]`), defaulting to
/// ComfyUI-identical CPU PyTorch MT19937 + Box-Muller (`"comfy_cpu_torch"`) when `mode_cstr`
/// is null or empty, with `"gpu_philox"` available as an explicit opt-in mode.
#[no_mangle]
pub unsafe extern "C" fn dk_prepare_seed_noise_f32(
    shape_ptr: *const usize,
    ndim: usize,
    seed: u64,
    mode_cstr: *const c_char,
    batch_inds_ptr: *const i64,
    batch_inds_len: usize,
    out_f32: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_prepare_seed_noise_f32");
    let res = (|| -> Result<()> {
        if shape_ptr.is_null() || out_f32.is_null() || ndim == 0 {
            bail!("dk_prepare_seed_noise_f32 received null pointer or zero rank");
        }
        let shape = std::slice::from_raw_parts(shape_ptr, ndim);
        let mode_opt = if mode_cstr.is_null() {
            None
        } else {
            Some(cstr_to_str(mode_cstr)?)
        };
        let mode = dinkster_samplers::SeedNoiseMode::from_str_opt(mode_opt)?;
        let batch_inds = if !batch_inds_ptr.is_null() && batch_inds_len > 0 {
            Some(std::slice::from_raw_parts(batch_inds_ptr, batch_inds_len))
        } else {
            None
        };
        let noise = dinkster_samplers::prepare_seed_noise_f32(shape, seed, mode, batch_inds)?;
        std::slice::from_raw_parts_mut(out_f32, noise.len()).copy_from_slice(&noise);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_host_ram_pool_set_cap_bytes(cap_bytes: usize) {
    let pool = dinkster_hal::HostRamPool::global();
    pool.set_explicit_cap_bytes((cap_bytes > 0).then_some(cap_bytes));
}

/// Sets how much host memory the pool leaves available to the rest of the system; `0` returns
/// to the platform's own floor. An application that drops its caches when available memory
/// falls under a threshold passes that threshold.
#[no_mangle]
pub extern "C" fn dk_host_ram_pool_set_headroom_bytes(headroom_bytes: usize) {
    dinkster_hal::HostRamPool::global()
        .set_headroom_bytes((headroom_bytes > 0).then_some(headroom_bytes));
}

/// Says that a model of about `bytes` is about to load, before the application makes room
/// for it. Weights parked until that load starts are kept on the host only while they fit
/// beside it. The next load takes the announcement over; `0` withdraws it.
#[no_mangle]
pub extern "C" fn dk_host_ram_pool_announce_load_bytes(bytes: usize) {
    dinkster_hal::HostRamPool::global().announce_load_bytes(bytes);
}

/// Gives `bytes` of host memory back to the system from weights that are not in use and can
/// be read from their checkpoint again. Returns the bytes freed.
#[no_mangle]
pub extern "C" fn dk_host_ram_pool_release(bytes: usize) -> usize {
    let _span = dinkster_hal::span_trace::call("dk_host_ram_pool_release");
    dinkster_hal::HostRamPool::global().release(bytes)
}

#[no_mangle]
pub unsafe extern "C" fn dk_host_ram_pool_set_high_ram(enabled: i32) {
    dinkster_hal::HostRamPool::global().set_high_ram(enabled != 0);
}

#[no_mangle]
pub unsafe extern "C" fn dk_host_ram_pool_reset_stats() {
    dinkster_hal::HostRamPool::global().reset_stats();
}

/// Reports the physical VRAM bytes currently reserved inside this OS process by a co-resident
/// runtime (such as PyTorch's caching allocator via `torch.cuda.memory_reserved(ordinal)`) on
/// `device_ordinal`. Including these bytes in `dinkster-runtime`'s process-wide own-usage ledger
/// prevents D3DKMT / NVML pressure polling from misattributing in-process PyTorch tensors to
/// external OS applications.
#[no_mangle]
pub extern "C" fn dk_report_inproc_external_vram_bytes(device_ordinal: i32, bytes: usize) {
    dinkster_hal::report_inproc_external_vram_bytes(device_ordinal, bytes);
}

/// Flushes any pending asynchronous host-RAM `cudaHostUnregister` / virtual-memory decommits so
/// host-RAM assertions see settled physical counters immediately.
#[no_mangle]
pub extern "C" fn dk_flush_async_host_decommits() {
    let _span = dinkster_hal::span_trace::call("dk_flush_async_host_decommits");
    dinkster_hal::flush_async_host_decommits();
}

/// Writes the `usize` fields of `HostRamPoolStats`, 11 of them, or up to 15 when `len` allows:
/// `[0]=held_host_bytes, [1]=peak_held_host_bytes, [2]=explicit_cap_bytes, [3]=high_ram(0|1),`
/// `[4]=os_total_ram_bytes, [5]=os_avail_ram_bytes, [6]=tier1_unregistered_bytes,`
/// `[7]=tier2_evicted_bytes, [8]=tier2_reloaded_bytes, [9]=tier2_eviction_events,`
/// `[10]=tier2_reload_events, [11]=headroom_bytes, [12]=required_host_bytes,`
/// `[13]=paged_out_host_bytes, [14]=os_commit_avail_bytes` (`usize::MAX` where the system
/// sets no commit limit).
#[no_mangle]
pub unsafe extern "C" fn dk_host_ram_pool_stats(out_stats: *mut usize, len: usize) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_host_ram_pool_stats");
    if out_stats.is_null() || len < 11 {
        return -1;
    }
    let st = dinkster_hal::HostRamPool::global().stats();
    let dst = std::slice::from_raw_parts_mut(out_stats, 11);
    dst[0] = st.held_host_bytes;
    dst[1] = st.peak_held_host_bytes;
    dst[2] = st.explicit_cap_bytes;
    dst[3] = usize::from(st.high_ram);
    dst[4] = st.os_total_ram_bytes;
    dst[5] = st.os_avail_ram_bytes;
    dst[6] = st.tier1_unregistered_bytes;
    dst[7] = st.tier2_evicted_bytes;
    dst[8] = st.tier2_reloaded_bytes;
    dst[9] = st.tier2_eviction_events;
    dst[10] = st.tier2_reload_events;
    if len >= 12 {
        *out_stats.add(11) = st.headroom_bytes;
    }
    if len >= 13 {
        *out_stats.add(12) = st.required_host_bytes;
    }
    if len >= 14 {
        *out_stats.add(13) = st.paged_out_host_bytes;
    }
    if len >= 15 {
        *out_stats.add(14) = st.os_commit_avail_bytes;
    }
    0
}

// ============================================================================
// Per-Workflow ExecutionContext C-ABI (Concurrent Multi-Workflow Execution)
// ============================================================================

pub struct DkExecutionContextHandle {
    pub backend: Arc<CudaBackend>,
    pub ctx: std::sync::Mutex<dinkster_nn::ExecutionContext>,
}

/// Creates a new independent `ExecutionContext` lane on the same GPU as `backend_h`, sharing its
/// `PhysicalVmmPool` and unified device budget ledger while owning dedicated CUDA streams,
/// `cublasLt` handle/workspace, `ManagedWorkspace`, `CudaGraph` cache, and cancellation flag.
#[no_mangle]
pub unsafe extern "C" fn dk_execution_context_create(
    backend_h: *const DkBackendHandle,
) -> *mut DkExecutionContextHandle {
    let _span = dinkster_hal::span_trace::call("dk_execution_context_create");
    let res = (|| -> Result<DkExecutionContextHandle> {
        if backend_h.is_null() {
            bail!("Null DkBackendHandle in dk_execution_context_create");
        }
        let ctx = dinkster_nn::ExecutionContext::new_lane(&(*backend_h).backend)?;
        let backend = Arc::clone(ctx.backend());
        Ok(DkExecutionContextHandle {
            backend,
            ctx: std::sync::Mutex::new(ctx),
        })
    })();
    match res {
        Ok(h) => Box::into_raw(Box::new(h)),
        Err(e) => {
            set_err(&e);
            std::ptr::null_mut()
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_execution_context_destroy(h: *mut DkExecutionContextHandle) {
    let _span = dinkster_hal::span_trace::call("dk_execution_context_destroy");
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Lock-free per-workflow cancellation: trips cancellation on `h` only without blocking on `h.ctx`
/// or disturbing sibling workflows sharing the same GPU and model weights.
#[no_mangle]
pub unsafe extern "C" fn dk_execution_context_cancel(h: *const DkExecutionContextHandle) {
    if !h.is_null() {
        (*h).backend.trip_cancel();
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_execution_context_clear_cancel(h: *const DkExecutionContextHandle) {
    if !h.is_null() {
        (*h).backend.clear_cancel();
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_qwen3vl_encoder_encode_with_ctx(
    h: *const DkQwen3VlEncoderHandle,
    ctx_h: *const DkExecutionContextHandle,
    token_ids_ptr: *const i64,
    modality_tags_ptr: *const i64,
    seq_len: usize,
    out_hidden_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_qwen3vl_encoder_encode_with_ctx");
    let res = (|| -> Result<()> {
        if h.is_null()
            || ctx_h.is_null()
            || token_ids_ptr.is_null()
            || modality_tags_ptr.is_null()
            || out_hidden_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_qwen3vl_encoder_encode_with_ctx");
        }
        let ids = std::slice::from_raw_parts(token_ids_ptr, seq_len);
        let tags = std::slice::from_raw_parts(modality_tags_ptr, seq_len);
        let mut ctx = (*ctx_h).ctx.lock().unwrap();
        let (_running, model) = (*h).execution.run_shared()?;
        let enc = model.engine.encode_with_context(&mut ctx, ids, tags)?;
        if enc.hidden_states.len() != out_len {
            bail!(
                "dk_qwen3vl_encoder_encode_with_ctx output len {} != expected {out_len}",
                enc.hidden_states.len()
            );
        }
        std::ptr::copy_nonoverlapping(enc.hidden_states.as_ptr(), out_hidden_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_h3_refine_text_with_ctx(
    h: *const DkH3EngineHandle,
    ctx_h: *const DkExecutionContextHandle,
    qwen_f32_ptr: *const f32,
    text_len: usize,
    out_bf16_u8_ptr: *mut u8,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_refine_text_with_ctx");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null() || ctx_h.is_null() || qwen_f32_ptr.is_null() || out_bf16_u8_ptr.is_null() {
            bail!("Null pointer passed to dk_h3_refine_text_with_ctx");
        }
        let qwen = std::slice::from_raw_parts(qwen_f32_ptr, text_len * 5120);
        let ctx = (*ctx_h).ctx.lock().unwrap();
        let refined = (*h)
            .engine
            .refine_text_embeds_with_context(&ctx, qwen, text_len)?;
        std::ptr::copy_nonoverlapping(refined.as_ptr(), out_bf16_u8_ptr, refined.len());
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn dk_h3_forward_velocity_with_ctx(
    h: *const DkH3EngineHandle,
    ctx_h: *const DkExecutionContextHandle,
    refined_bf16_ptr: *const u8,
    refined_bytes_len: usize,
    token_tags_ptr: *const i64,
    text_len: usize,
    video_x_ptr: *const f32,
    audio_carried_ptr: *const f32,
    vid_t: usize,
    orig_h: usize,
    orig_w: usize,
    aud_t: usize,
    sigma: f32,
    cond_json: *const c_char,
    buf_ptrs: *const *const f32,
    buf_lens: *const usize,
    num_bufs: usize,
    attn_json: *const c_char,
    out_vel_v_ptr: *mut f32,
    out_vel_a_ptr: *mut f32,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_h3_forward_velocity_with_ctx");
    let res = (|| -> Result<()> {
        ensure_no_managed_call(Ungranted::Call)?;
        if h.is_null()
            || ctx_h.is_null()
            || refined_bf16_ptr.is_null()
            || token_tags_ptr.is_null()
            || video_x_ptr.is_null()
            || out_vel_v_ptr.is_null()
        {
            bail!("Null pointer passed to dk_h3_forward_velocity_with_ctx");
        }
        let refined = std::slice::from_raw_parts(refined_bf16_ptr, refined_bytes_len);
        let tags = std::slice::from_raw_parts(token_tags_ptr, text_len);
        let v_len = 24 * vid_t * orig_h * orig_w;
        let a_len = 64 * aud_t;
        let video_x = std::slice::from_raw_parts(video_x_ptr, v_len);
        let audio_carried = if aud_t > 0 && !audio_carried_ptr.is_null() {
            std::slice::from_raw_parts(audio_carried_ptr, a_len)
        } else {
            &[]
        };

        let cond = if cond_json.is_null() {
            H3Conditioning::default()
        } else {
            let cs = cstr_to_str(cond_json)?;
            if cs.is_empty() {
                H3Conditioning::default()
            } else {
                let cm: FfiCondMeta = serde_json::from_str(cs).context("Invalid cond_json")?;
                let mut keyframes = Vec::with_capacity(cm.keyframes.len());
                for kd in cm.keyframes {
                    keyframes.push(H3Keyframe {
                        resolved_frame_index: kd.resolved_frame_index,
                        video_latent: read_buf_opt(kd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        vt: kd.vt,
                        lat_h: kd.lat_h,
                        lat_w: kd.lat_w,
                        audio_latent: read_buf_opt(kd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        rt: kd.rt,
                    });
                }
                let mut refs = Vec::with_capacity(cm.refs.len());
                for rd in cm.refs {
                    refs.push(H3RefBlock {
                        kind: H3RefKind::from_name(&rd.kind)?,
                        video_latent: read_buf_opt(rd.video_buf, buf_ptrs, buf_lens, num_bufs)?,
                        latent_t: rd.latent_t,
                        latent_h: rd.latent_h,
                        latent_w: rd.latent_w,
                        audio_latent: read_buf_opt(rd.audio_buf, buf_ptrs, buf_lens, num_bufs)?,
                        ref_audio_t: rd.ref_audio_t,
                        keep_token_indices: None,
                        sparse_prune_ratio: None,
                    });
                }
                H3Conditioning {
                    keyframes,
                    refs,
                    visual_cond_noise_aug: cm.visual_cond_noise_aug,
                    audio_cond_noise_aug: cm.audio_cond_noise_aug,
                    seed: cm.seed,
                    denoise_mask: read_buf_opt(cm.denoise_mask_buf, buf_ptrs, buf_lens, num_bufs)?,
                    denoise_mask_h: cm.denoise_mask_h,
                    denoise_mask_w: cm.denoise_mask_w,
                    audio_denoise_mask: read_buf_opt(
                        cm.audio_denoise_mask_buf,
                        buf_ptrs,
                        buf_lens,
                        num_bufs,
                    )?,
                    spatial_tile_view: None,
                }
            }
        };

        let attn_cfg = if attn_json.is_null() {
            AttentionConfig::default()
        } else {
            let js = cstr_to_str(attn_json)?;
            if js.is_empty() {
                AttentionConfig::default()
            } else {
                serde_json::from_str::<FfiAttnMeta>(js)?.to_config()?
            }
        };

        let mut ctx = (*ctx_h).ctx.lock().unwrap();
        let (vel_v, vel_a) = (*h).engine.forward_raw_velocity_with_context(
            &mut ctx,
            refined,
            tags,
            video_x,
            audio_carried,
            vid_t,
            orig_h,
            orig_w,
            aud_t,
            sigma,
            &cond,
            &attn_cfg,
        )?;
        std::ptr::copy_nonoverlapping(vel_v.as_ptr(), out_vel_v_ptr, vel_v.len());
        if aud_t > 0 && !out_vel_a_ptr.is_null() {
            std::ptr::copy_nonoverlapping(vel_a.as_ptr(), out_vel_a_ptr, vel_a.len());
        }
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_audio_vae_decode_f32_with_ctx(
    h: *const DkMiniMaxAudioVaeHandle,
    ctx_h: *const DkExecutionContextHandle,
    latent_f32_ptr: *const f32,
    latent_len: usize,
    t_aud: usize,
    out_waveform_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_audio_vae_decode_f32_with_ctx");
    let res = (|| -> Result<()> {
        if h.is_null()
            || ctx_h.is_null()
            || latent_f32_ptr.is_null()
            || out_waveform_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_minimax_audio_vae_decode_f32_with_ctx");
        }
        if latent_len != 32 * 2 * t_aud {
            bail!(
                "dk_minimax_audio_vae_decode_f32_with_ctx latent len {latent_len} != 64 * {t_aud}"
            );
        }
        let latent = std::slice::from_raw_parts(latent_f32_ptr, latent_len);
        let mut ctx = (*ctx_h).ctx.lock().unwrap();
        let (_running, decoder) = (*h)
            .execution
            .run_shared_within(|path| WeightSpec::H3AudioDecoder { path, steps: t_aud })?;
        let dec = decoder.decode_with_context(&mut ctx, latent, t_aud)?;
        if dec.waveform.len() != out_len {
            bail!(
                "dk_minimax_audio_vae_decode_f32_with_ctx output len {} != expected {out_len}",
                dec.waveform.len()
            );
        }
        std::ptr::copy_nonoverlapping(dec.waveform.as_ptr(), out_waveform_f32_ptr, out_len);
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}

#[no_mangle]
pub unsafe extern "C" fn dk_minimax_video_vae_decode_f32_with_ctx(
    h: *const DkMiniMaxVideoVaeHandle,
    ctx_h: *const DkExecutionContextHandle,
    latent_f32_ptr: *const f32,
    latent_len: usize,
    t_lat: usize,
    h_lat: usize,
    w_lat: usize,
    out_frames_f32_ptr: *mut f32,
    out_len: usize,
) -> i32 {
    let _span = dinkster_hal::span_trace::call("dk_minimax_video_vae_decode_f32_with_ctx");
    let res = (|| -> Result<()> {
        if h.is_null()
            || ctx_h.is_null()
            || latent_f32_ptr.is_null()
            || out_frames_f32_ptr.is_null()
        {
            bail!("Null pointer in dk_minimax_video_vae_decode_f32_with_ctx");
        }
        let latent = std::slice::from_raw_parts(latent_f32_ptr, latent_len);
        let out_slice = std::slice::from_raw_parts_mut(out_frames_f32_ptr, out_len);
        let mut ctx = (*ctx_h).ctx.lock().unwrap();
        let (_running, model) = (*h).execution.run_shared_within(|path| WeightSpec::H3VideoDecoder {
            path,
            latent: [t_lat, h_lat, w_lat],
        })?;
        model.decoder.as_ref().context("Frame encoder cannot decode video")?
            .decode_into_with_context(&mut ctx, latent, t_lat, h_lat, w_lat, out_slice)?;
        Ok(())
    })();
    match res {
        Ok(()) => 0,
        Err(e) => {
            set_err(&e);
            -1
        }
    }
}
