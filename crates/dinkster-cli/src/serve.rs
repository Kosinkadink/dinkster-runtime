//! Persistent Inference Daemon (`dinkster-cli serve`) for `dinkster-runtime`.
//!
//! Provides a lightweight, typed binary framing protocol (`DKSV` v1) over Unix domain sockets
//! (`--unix-socket`) or TCP loopback (`--bind`) with:
//! - `< 5 ms` cold-boot to a bound, ready listening socket (`--ready-file` atomic readiness handshake).
//! - Multi-stream binary tensor payloads (`comfy.LATENT.video` + `comfy.LATENT.audio`, `comfy.IMAGE`,
//!   `comfy.CONDITIONING`) without base64 or JSON float serialization overhead.
//! - Content-addressed asset digest engine caching (`canonical_path` + `size` + `mtime` + header prefix).
//! - Automatic `ParkableStage` multi-stage GPU VMM residency (`park_to_host` / `resume_on_gpu` with `0`
//!   inactive-stage VRAM fragmentation).
//! - Persistent `Qwen3-VL` prefix KV cache (`Qwen3VlPrefixCache`) across daemon requests so repeated
//!   system/template prompts execute incremental continuation in `< 90 ms`.

use anyhow::{bail, Context, Result};
use clap::Args;
use dinkster_hal::{
    is_cancelled_error, CancelScope, CancelToken, ComputeBackend, CudaBackend, CudaIpcScope, DType,
    VmmAllocation,
};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    dit_control::MiniMaxH3FunControlEngine,
    flux::FluxEngine,
    minimax_h3::{H3Conditioning, H3Keyframe, H3RefBlock, H3RefKind, MiniMaxH3ControlHook, MiniMaxH3Model},
    minimax_video_vae::decode_minimax_image_vae,
    nextdit::NextDiTEngine,
    qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder, Qwen3VlPrefixCache},
    qwen_image::QwenImageEngine,
    text_encoders::{ClipTextEngine, ClipTokenizer, T5EncoderEngine, T5FastTokenizer},
    unet::ConvUNetEngine,
    unified::{
        load_any_diffusion_model_from_archive, sample_diffusion_gang_borrowed_f32,
        sample_diffusion_model_dual_f32, ControlSlotSpec, DiffusionConditioning,
        DiffusionFamilyKind, DiffusionModel, DiffusionTensorShape, H3UnifiedCondExt,
        Ltx2UnifiedCondExt, UniversalMultiGpuEngine,
    },
    vision_encoders::{mask_volume_from_opt, VisionEncoderEngine},
    wan::WanEngine,
    wan_vae::WanVaeEngine,
};
use dinkster_nn::{
    adapter_hooks::{AdapterHookSpec, ConditioningScope, HookInterpolation},
    control_slots::{
        ControlLatentKeyframeGroup, ControlScheduleDeviceTable, ControlSlotEnvelope,
        ControlTimestepKeyframe, ControlTimestepKeyframeGroup, ControlWeightCurve, ControlWeights,
    },
    orchestrator::ParkableStage,
    runtime_ext::{
        AttentionConfig, ContextFuseKind, ContextScheduleKind, ContextWindowConfig,
        DenseAttentionKind,
    },
    window_plan::{SequentialWarmupConfig, WindowPlanLayer},
};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    multigpu::MultiGpuDiffusionMode, CFGGuider, DifferentialDiffusionConfig, SamplerKind,
    SamplerProgressEvent, SchedulerKind, SdeOptions,
};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::File;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
#[cfg(unix)]
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, RwLock};
use std::time::{Instant, UNIX_EPOCH};

pub const DKSV_MAGIC: [u8; 4] = *b"DKSV";
pub const DKSV_VERSION: u32 = 1;
const MAX_HEADER_BYTES: usize = 16 * 1024 * 1024;
const MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024 * 1024;
const DEFAULT_HEADROOM_BYTES: usize = 256 << 20;
const MAX_PREFIX_CACHE_ENTRIES: usize = 16;

#[derive(Args, Clone, Debug)]
pub struct ServeArgs {
    /// Unix domain socket path to listen on (e.g. `/tmp/dinkster.sock`).
    #[arg(long)]
    pub unix_socket: Option<PathBuf>,
    /// TCP `host:port` address to listen on (e.g. `127.0.0.1:17890` or `127.0.0.1:0`).
    #[arg(long)]
    pub bind: Option<String>,
    /// Hard GPU VMM budget in GiB managed per GPU `CudaBackend`.
    #[arg(long, default_value_t = 24.0)]
    pub budget_gib: f64,
    /// Optional comma-separated list of allowed CUDA device ordinals (e.g. `0,1` or `1,2` or `auto`).
    #[arg(long)]
    pub devices: Option<String>,
    /// Optional path to atomically write JSON readiness metadata once the socket is bound.
    #[arg(long)]
    pub ready_file: Option<PathBuf>,
    /// Optional path to `tokenizer.json` for `Qwen3-VL` text encoding.
    #[arg(long)]
    pub qwen_tokenizer_path: Option<PathBuf>,
    /// Initialize CUDA primary context eagerly before accepting connections (default: lazy on first GPU op for `< 5 ms` socket readiness).
    #[arg(long)]
    pub eager_cuda_init: bool,
}

fn default_stream_name() -> String {
    "default".to_string()
}

fn is_zero_usize(v: &usize) -> bool {
    *v == 0
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WireTensorDesc {
    pub name: String,
    #[serde(default = "default_stream_name")]
    pub stream: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    #[serde(default)]
    pub byte_offset: usize,
    #[serde(default)]
    pub byte_len: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cuda_ipc_handle_hex: Option<String>,
    #[serde(default, skip_serializing_if = "is_zero_usize")]
    pub ipc_offset_bytes: usize,
}

#[derive(Clone, Debug, Default)]
pub struct PayloadBuilder {
    pub tensors: Vec<WireTensorDesc>,
    pub data: Vec<u8>,
}

impl PayloadBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    fn align8(&mut self) {
        let rem = self.data.len() & 7;
        if rem != 0 {
            self.data.resize(self.data.len() + (8 - rem), 0);
        }
    }

    pub fn push_raw(
        &mut self,
        name: impl Into<String>,
        stream: impl Into<String>,
        dtype: impl Into<String>,
        shape: Vec<usize>,
        bytes: &[u8],
    ) {
        self.align8();
        let byte_offset = self.data.len();
        self.data.extend_from_slice(bytes);
        self.tensors.push(WireTensorDesc {
            name: name.into(),
            stream: stream.into(),
            dtype: dtype.into(),
            shape,
            byte_offset,
            byte_len: bytes.len(),
            cuda_ipc_handle_hex: None,
            ipc_offset_bytes: 0,
        });
    }

    pub fn push_f32(
        &mut self,
        name: impl Into<String>,
        stream: impl Into<String>,
        shape: Vec<usize>,
        vals: &[f32],
    ) {
        self.push_raw(name, stream, "f32", shape, bytemuck::cast_slice(vals));
    }

    pub fn push_i64(
        &mut self,
        name: impl Into<String>,
        stream: impl Into<String>,
        shape: Vec<usize>,
        vals: &[i64],
    ) {
        self.push_raw(name, stream, "i64", shape, bytemuck::cast_slice(vals));
    }

    pub fn push_u32(
        &mut self,
        name: impl Into<String>,
        stream: impl Into<String>,
        shape: Vec<usize>,
        vals: &[u32],
    ) {
        self.push_raw(name, stream, "u32", shape, bytemuck::cast_slice(vals));
    }
}

pub struct PayloadView<'a> {
    tensors: &'a [WireTensorDesc],
    data: &'a [u8],
}

impl<'a> PayloadView<'a> {
    pub fn new(tensors: &'a [WireTensorDesc], data: &'a [u8]) -> Result<Self> {
        for t in tensors {
            let end = t
                .byte_offset
                .checked_add(t.byte_len)
                .context("WireTensorDesc byte range overflow")?;
            if end > data.len() {
                bail!(
                    "WireTensorDesc '{}' range [{}..{}] exceeds payload length {}",
                    t.name,
                    t.byte_offset,
                    end,
                    data.len()
                );
            }
        }
        Ok(Self { tensors, data })
    }

    pub fn find(&self, name: &str) -> Option<(&'a WireTensorDesc, &'a [u8])> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .map(|t| (t, &self.data[t.byte_offset..t.byte_offset + t.byte_len]))
    }

    pub fn find_desc(&self, name: &str) -> Option<&'a WireTensorDesc> {
        self.tensors.iter().find(|t| t.name == name)
    }

    pub fn require_f32_or_ipc(
        &self,
        name: &str,
        ipc: Option<(&Arc<CudaBackend>, &mut CudaIpcScope)>,
    ) -> Result<(Vec<usize>, Vec<f32>)> {
        let (desc, bytes) = self
            .find(name)
            .with_context(|| format!("Missing required tensor '{name}' in request payload"))?;
        if let Some(ref hex) = desc.cuda_ipc_handle_hex {
            let (be, scope) = ipc.with_context(|| {
                format!("Tensor '{name}' uses CUDA IPC but no CUDA backend is active")
            })?;
            let elem_bytes = wire_dtype_byte_size(&desc.dtype)?;
            let n_elems: usize = desc.shape.iter().copied().product();
            let mut raw = vec![0u8; n_elems * elem_bytes];
            let dptr = scope.open_hex_offset_ptr(hex, desc.ipc_offset_bytes)?;
            unsafe {
                be.d2h_copy_sync(&mut raw, dptr as *const std::ffi::c_void)?;
            }
            return decode_bytes_to_f32(desc, &raw).map(|v| (desc.shape.clone(), v));
        }
        decode_bytes_to_f32(desc, bytes).map(|v| (desc.shape.clone(), v))
    }

    pub fn optional_f32_or_ipc(
        &self,
        name: &str,
        ipc: Option<(&Arc<CudaBackend>, &mut CudaIpcScope)>,
    ) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let Some((desc, bytes)) = self.find(name) else {
            return Ok(None);
        };
        if let Some(ref hex) = desc.cuda_ipc_handle_hex {
            let (be, scope) = ipc.with_context(|| {
                format!("Tensor '{name}' uses CUDA IPC but no CUDA backend is active")
            })?;
            let elem_bytes = wire_dtype_byte_size(&desc.dtype)?;
            let n_elems: usize = desc.shape.iter().copied().product();
            let mut raw = vec![0u8; n_elems * elem_bytes];
            let dptr = scope.open_hex_offset_ptr(hex, desc.ipc_offset_bytes)?;
            unsafe {
                be.d2h_copy_sync(&mut raw, dptr as *const std::ffi::c_void)?;
            }
            return Ok(Some((desc.shape.clone(), decode_bytes_to_f32(desc, &raw)?)));
        }
        Ok(Some((desc.shape.clone(), decode_bytes_to_f32(desc, bytes)?)))
    }

    pub fn find_by_stream(&self, stream: &str) -> Option<(&'a WireTensorDesc, &'a [u8])> {
        self.tensors
            .iter()
            .find(|t| t.stream == stream)
            .map(|t| (t, &self.data[t.byte_offset..t.byte_offset + t.byte_len]))
    }

    pub fn require_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (desc, bytes) = self
            .find(name)
            .with_context(|| format!("Missing required tensor '{name}' in request payload"))?;
        decode_bytes_to_f32(desc, bytes).map(|v| (desc.shape.clone(), v))
    }

    pub fn optional_f32(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<f32>)>> {
        let Some((desc, bytes)) = self.find(name) else {
            return Ok(None);
        };
        Ok(Some((desc.shape.clone(), decode_bytes_to_f32(desc, bytes)?)))
    }

    pub fn optional_u32(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<u32>)>> {
        let Some((desc, bytes)) = self.find(name) else {
            return Ok(None);
        };
        if desc.dtype != "u32" {
            bail!("Expected dtype 'u32' for tensor '{name}', got '{}'", desc.dtype);
        }
        if bytes.len() % 4 != 0 {
            bail!("Invalid byte length {} for u32 tensor '{name}'", bytes.len());
        }
        let mut out = vec![0u32; bytes.len() / 4];
        for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        Ok(Some((desc.shape.clone(), out)))
    }

    pub fn optional_i64(&self, name: &str) -> Result<Option<(Vec<usize>, Vec<i64>)>> {
        let Some((desc, bytes)) = self.find(name) else {
            return Ok(None);
        };
        if desc.dtype != "i64" {
            bail!("Expected dtype 'i64' for tensor '{name}', got '{}'", desc.dtype);
        }
        if bytes.len() % 8 != 0 {
            bail!("Invalid byte length {} for i64 tensor '{name}'", bytes.len());
        }
        let mut out = vec![0i64; bytes.len() / 8];
        for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(8)) {
            *dst = i64::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
            ]);
        }
        Ok(Some((desc.shape.clone(), out)))
    }
}

fn wire_dtype_byte_size(dt: &str) -> Result<usize> {
    match dt {
        "f32" | "u32" => Ok(4),
        "bf16" | "f16" => Ok(2),
        "i64" => Ok(8),
        "u8" => Ok(1),
        other => bail!("Unsupported WireTensorDesc dtype '{other}'"),
    }
}

fn wire_dtype_to_hal(dt: &str) -> Result<DType> {
    match dt {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        other => bail!("Unsupported GPU floating dtype '{other}' (expected f32, bf16, or f16)"),
    }
}

fn encode_f32_to_wire_bytes(vals: &[f32], dt: &str) -> Result<Vec<u8>> {
    match dt {
        "f32" => Ok(bytemuck::cast_slice(vals).to_vec()),
        "bf16" => {
            let bf: Vec<bf16> = vals.iter().map(|&v| bf16::from_f32(v)).collect();
            Ok(bytemuck::cast_slice(&bf).to_vec())
        }
        "f16" => {
            let fp: Vec<f16> = vals.iter().map(|&v| f16::from_f32(v)).collect();
            Ok(bytemuck::cast_slice(&fp).to_vec())
        }
        other => bail!("Unsupported output floating dtype '{other}'"),
    }
}

fn parse_adapter_hooks_json(val: &Value) -> Result<Vec<AdapterHookSpec>> {
    let arr = val
        .as_array()
        .context("'adapter_hooks' must be a JSON array of hook objects")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let p = item
            .get("path")
            .or_else(|| item.get("lora_path"))
            .or_else(|| item.get("ckpt_path"))
            .and_then(|v| v.as_str())
            .context("Each adapter_hooks entry requires 'path' (or 'lora_path' / 'ckpt_path')")?;
        let strength = item
            .get("strength_model")
            .or_else(|| item.get("strength"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let force_bypass = item
            .get("force_bypass")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let mut spec = AdapterHookSpec::new_bypass(p, strength);
        spec.force_bypass = force_bypass;
        out.push(spec);
    }
    Ok(out)
}

fn parse_hook_interp_opt(s: Option<&str>) -> Result<Option<HookInterpolation>> {
    match s {
        None | Some("step") | Some("constant") => Ok(None),
        Some("linear") => Ok(Some(HookInterpolation::Linear)),
        Some("ease_in") | Some("ease-in") => Ok(Some(HookInterpolation::EaseIn)),
        Some("ease_out") | Some("ease-out") => Ok(Some(HookInterpolation::EaseOut)),
        Some("ease_in_out") | Some("ease-in-out") | Some("cosine") => {
            Ok(Some(HookInterpolation::EaseInOut))
        }
        Some(other) => bail!("Unsupported keyframe interpolation '{other}'"),
    }
}

fn parse_control_weights_json(val: &Value) -> Result<ControlWeights> {
    let mut w = ControlWeights::default();
    if let Some(um) = val.get("uncond_multiplier").and_then(|v| v.as_f64()) {
        w.uncond_multiplier = um as f32;
    }
    if let Some(sm) = val.get("stream_multipliers").and_then(|v| v.as_array()) {
        if sm.len() == 2 {
            let m0 = sm[0].as_f64().unwrap_or(1.0) as f32;
            let m1 = sm[1].as_f64().unwrap_or(1.0) as f32;
            w.stream_multipliers = Some([m0, m1]);
        }
    }
    let curve_str = val
        .get("curve")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Some(bw_arr) = val.get("block_weights").and_then(|v| v.as_array()) {
        let mut bw = Vec::with_capacity(bw_arr.len());
        for x in bw_arr {
            bw.push(x.as_f64().context("Non-numeric entry in 'block_weights'")? as f32);
        }
        w.curve = ControlWeightCurve::CustomBlocks(bw);
    } else if curve_str == "soft"
        || curve_str == "scaled_soft"
        || curve_str == "soft_universal"
        || val.get("soft_weights").and_then(|v| v.as_bool()).unwrap_or(false)
        || val.get("base_multiplier").is_some()
    {
        let base_multiplier = val
            .get("base_multiplier")
            .or_else(|| val.get("soft_base_multiplier"))
            .and_then(|v| v.as_f64())
            .unwrap_or(0.825) as f32;
        let flip_weights = val
            .get("flip_weights")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        w.curve = ControlWeightCurve::ScaledSoftUniversal {
            base_multiplier,
            flip_weights,
        };
    }
    Ok(w)
}

fn parse_latent_keyframes_json(val: &Value) -> Result<ControlLatentKeyframeGroup> {
    let default_strength = val
        .get("default_strength")
        .and_then(|v| v.as_f64())
        .unwrap_or(1.0) as f32;
    let mut index_strengths = BTreeMap::new();
    if let Some(obj) = val.get("index_strengths").and_then(|v| v.as_object()) {
        for (k, v) in obj {
            let idx: i32 = k
                .parse()
                .with_context(|| format!("Invalid signed integer frame index '{k}' in latent_keyframes"))?;
            let s = v
                .as_f64()
                .context("Non-numeric strength in latent_keyframes.index_strengths")?
                as f32;
            index_strengths.insert(idx, s);
        }
    } else if let Some(arr) = val.as_array() {
        for pair in arr {
            if let Some(pa) = pair.as_array() {
                if pa.len() == 2 {
                    let idx = pa[0].as_i64().context("Non-integer index in latent_keyframes")? as i32;
                    let s = pa[1].as_f64().context("Non-numeric strength in latent_keyframes")? as f32;
                    index_strengths.insert(idx, s);
                }
            } else if let Some(po) = pair.as_object() {
                let idx = po
                    .get("index")
                    .or_else(|| po.get("batch_index"))
                    .and_then(|v| v.as_i64())
                    .context("Missing 'index' in latent_keyframes entry")? as i32;
                let s = po
                    .get("strength")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                index_strengths.insert(idx, s);
            }
        }
    }
    Ok(ControlLatentKeyframeGroup {
        index_strengths,
        default_strength,
    })
}

fn parse_control_envelope_json(
    item: &Value,
    weight_mask_opt: Option<(Vec<usize>, Vec<f32>)>,
) -> Result<ControlSlotEnvelope> {
    let mut env = ControlSlotEnvelope::default();
    if let Some(s) = item.get("strength").and_then(|v| v.as_f64()) {
        env.strength = s as f32;
    }
    if let Some(sp) = item.get("start_percent").and_then(|v| v.as_f64()) {
        env.start_percent = sp as f32;
    }
    if let Some(ep) = item.get("end_percent").and_then(|v| v.as_f64()) {
        env.end_percent = ep as f32;
    }
    if let Some(mask_bits) = item.get("lane_bitmask").and_then(|v| v.as_u64()) {
        env.scope = ConditioningScope::LaneBitmask(mask_bits);
    } else if let Some(sc_str) = item.get("scope").and_then(|v| v.as_str()) {
        env.scope = match sc_str.to_ascii_lowercase().as_str() {
            "all" | "all_conditioning" | "both" => ConditioningScope::AllConditioning,
            "positive_only" | "positive" | "cond_only" | "cond" => {
                ConditioningScope::LaneBitmask(0b01)
            }
            "negative_only" | "negative" | "uncond_only" | "uncond" => {
                ConditioningScope::LaneBitmask(0b10)
            }
            other => bail!("Unsupported control_slot scope '{other}'"),
        };
    } else if let Some(apply_uc) = item.get("apply_to_uncond").and_then(|v| v.as_bool()) {
        if !apply_uc {
            env.scope = ConditioningScope::LaneBitmask(0b01);
        }
    }

    if let Some(wv) = item.get("weights") {
        env.weights = parse_control_weights_json(wv)?;
    } else {
        env.weights = parse_control_weights_json(item)?;
    }

    if let Some(lk_val) = item.get("latent_keyframes") {
        env.latent_keyframes = Some(parse_latent_keyframes_json(lk_val)?);
    }

    if let Some(tk_arr) = item.get("timestep_keyframes").and_then(|v| v.as_array()) {
        let mut kfs = Vec::with_capacity(tk_arr.len());
        for kf in tk_arr {
            let start_percent = kf
                .get("start_percent")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let strength = kf
                .get("strength")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let interpolation =
                parse_hook_interp_opt(kf.get("interpolation").and_then(|v| v.as_str()))?;
            let control_weights = match kf.get("weights") {
                Some(wv) if !wv.is_null() => Some(parse_control_weights_json(wv)?),
                _ => None,
            };
            let latent_keyframes = match kf.get("latent_keyframes") {
                Some(lv) if !lv.is_null() => Some(parse_latent_keyframes_json(lv)?),
                _ => None,
            };
            kfs.push(ControlTimestepKeyframe {
                start_percent,
                strength,
                interpolation,
                control_weights,
                latent_keyframes,
            });
        }
        env.timestep_keyframes = Some(ControlTimestepKeyframeGroup::from_keyframes(kfs));
    }

    if let Some(mut mv) = mask_volume_from_opt(&weight_mask_opt)? {
        if item.get("soft_mask_min").is_some() || item.get("soft_mask_max").is_some() {
            let mn = item
                .get("soft_mask_min")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32;
            let mx = item
                .get("soft_mask_max")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32;
            let lock_01 = item
                .get("soft_mask_lock_01")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            mv.remap_soft_universal(mn, mx, lock_01);
        }
        env.weight_mask = Some(mv);
    }

    Ok(env)
}

fn parse_control_slots_from_request(
    val: &Value,
    pview: &PayloadView<'_>,
    be: &Arc<CudaBackend>,
    ipc_scope: &mut CudaIpcScope,
) -> Result<Vec<ControlSlotSpec>> {
    let arr = val
        .as_array()
        .context("'control_slots' must be a JSON array of slot objects")?;
    let mut out = Vec::with_capacity(arr.len());
    for (i, item) in arr.iter().enumerate() {
        let wm_name = item
            .get("weight_mask_tensor")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("control_slot_{i}_weight_mask"));
        let wm_opt = pview.optional_f32_or_ipc(&wm_name, Some((be, ipc_scope)))?;
        let envelope = parse_control_envelope_json(item, wm_opt)?;

        let hint_name = item
            .get("hint_tensor")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("control_slot_{i}_hint"));
        let (hint_shape, hint_f32) =
            match pview.optional_f32_or_ipc(&hint_name, Some((be, ipc_scope)))? {
                Some((sh, vec)) => (sh, Some(Arc::new(vec))),
                None => (Vec::new(), None),
            };

        let uc_name = item
            .get("uncond_hint_tensor")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("control_slot_{i}_uncond_hint"));
        let (uncond_hint_shape, uncond_hint_f32) =
            match pview.optional_f32_or_ipc(&uc_name, Some((be, ipc_scope)))? {
                Some((sh, vec)) => (sh, Some(Arc::new(vec))),
                None => (Vec::new(), None),
            };

        let inp_name = item
            .get("inpaint_tensor")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("control_slot_{i}_inpaint"));
        let (inpaint_shape, inpaint_f32) =
            match pview.optional_f32_or_ipc(&inp_name, Some((be, ipc_scope)))? {
                Some((sh, vec)) => (sh, Some(Arc::new(vec))),
                None => (Vec::new(), None),
            };

        let mask_name = item
            .get("mask_tensor")
            .and_then(|v| v.as_str())
            .map(str::to_string)
            .unwrap_or_else(|| format!("control_slot_{i}_mask"));
        let (mask_shape, mask_f32) =
            match pview.optional_f32_or_ipc(&mask_name, Some((be, ipc_scope)))? {
                Some((sh, vec)) => (sh, Some(Arc::new(vec))),
                None => (Vec::new(), None),
            };

        out.push(ControlSlotSpec {
            ckpt_path: item
                .get("ckpt_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            vision_ckpt_path: item
                .get("vision_ckpt_path")
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(PathBuf::from),
            kind_override: item
                .get("kind")
                .or_else(|| item.get("kind_override"))
                .and_then(|v| v.as_str())
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            envelope,
            hint_f32,
            hint_shape,
            uncond_hint_f32,
            uncond_hint_shape,
            inpaint_f32,
            inpaint_shape,
            mask_f32,
            mask_shape,
            union_control_type: item
                .get("union_control_type")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            zero_noisy_x: item
                .get("zero_noisy_x")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            apply_process_in: item
                .get("apply_process_in")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            inpaint_mask_is_regen: item
                .get("inpaint_mask_is_regen")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
            concat_mask_index: item
                .get("concat_mask_index")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            start_pixel_frames: item
                .get("start_pixel_frames")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            end_pixel_frames: item
                .get("end_pixel_frames")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as usize,
            i2v_whole_latent_frame_mask: item
                .get("i2v_whole_latent_frame_mask")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            ref_mode: item
                .get("ref_mode")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            style_fidelity: item
                .get("style_fidelity")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.5) as f32,
            attn_strength: item
                .get("attn_strength")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            adain_strength: item
                .get("adain_strength")
                .and_then(|v| v.as_f64())
                .unwrap_or(1.0) as f32,
            seed: item.get("seed").and_then(|v| v.as_u64()).unwrap_or(0),
        });
    }
    Ok(out)
}

fn parse_fuse_kind(s: Option<&str>) -> Result<ContextFuseKind> {
    match s.unwrap_or("pyramid") {
        "pyramid" | "linear" => Ok(ContextFuseKind::Pyramid),
        "flat" | "uniform" => Ok(ContextFuseKind::Flat),
        "overlap_linear" | " relative" | "overlap-linear" => Ok(ContextFuseKind::OverlapLinear),
        other => bail!("Unsupported window fuse method '{other}'"),
    }
}

fn parse_window_layers_json(val: &Value) -> Result<Vec<WindowPlanLayer>> {
    let arr = val
        .as_array()
        .context("'window_layers' must be a JSON array of layer objects")?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let kind = item
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("spatial_2d");
        match kind {
            "spatial_2d" | "spatial" | "multidiffusion" => {
                let tile_h = item
                    .get("tile_h")
                    .and_then(|v| v.as_u64())
                    .context("spatial_2d window layer requires 'tile_h'")?
                    as usize;
                let tile_w = item
                    .get("tile_w")
                    .and_then(|v| v.as_u64())
                    .context("spatial_2d window layer requires 'tile_w'")?
                    as usize;
                let overlap_h = item
                    .get("overlap_h")
                    .and_then(|v| v.as_u64())
                    .unwrap_or((tile_h / 4) as u64) as usize;
                let overlap_w = item
                    .get("overlap_w")
                    .and_then(|v| v.as_u64())
                    .unwrap_or((tile_w / 4) as u64) as usize;
                let wrap_h = item.get("wrap_h").and_then(|v| v.as_bool()).unwrap_or(false);
                let wrap_w = item.get("wrap_w").and_then(|v| v.as_bool()).unwrap_or(false);
                let fuse_method = parse_fuse_kind(item.get("fuse").and_then(|v| v.as_str()))?;
                out.push(WindowPlanLayer::Spatial2D {
                    tile_h,
                    tile_w,
                    overlap_h,
                    overlap_w,
                    wrap_h,
                    wrap_w,
                    fuse_method,
                });
            }
            "temporal" | "context_windows" => {
                let context_length = item
                    .get("context_length")
                    .and_then(|v| v.as_u64())
                    .context("temporal window layer requires 'context_length'")?
                    as usize;
                let context_overlap = item
                    .get("context_overlap")
                    .and_then(|v| v.as_u64())
                    .unwrap_or((context_length / 4) as u64)
                    as usize;
                let context_stride = item
                    .get("context_stride")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize;
                let closed_loop = item
                    .get("closed_loop")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let causal_window_fix = item
                    .get("causal_window_fix")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let schedule = match item
                    .get("schedule")
                    .and_then(|v| v.as_str())
                    .unwrap_or("standard_static")
                {
                    "standard_static" | "static" => ContextScheduleKind::StandardStatic,
                    "standard_uniform" | "uniform" => ContextScheduleKind::StandardUniform,
                    "looped_uniform" => ContextScheduleKind::LoopedUniform,
                    "batched" => ContextScheduleKind::Batched,
                    other => bail!("Unsupported temporal context schedule '{other}'"),
                };
                let fuse_method = parse_fuse_kind(item.get("fuse").and_then(|v| v.as_str()))?;
                let sequential_steps = item
                    .get("sequential_steps")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let sequential_carry = item
                    .get("sequential_carry")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
                let parse_usize_vec = |field: &str| -> Vec<usize> {
                    item.get(field)
                        .and_then(|v| v.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.as_u64().map(|n| n as usize))
                                .collect()
                        })
                        .unwrap_or_default()
                };
                let keystone_indices = parse_usize_vec("keystone_indices");
                let capstone_indices = parse_usize_vec("capstone_indices");
                let retain_indices = parse_usize_vec("retain_indices");
                let late_lock_start_percent = item
                    .get("late_lock_start_percent")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0) as f32;
                let late_lock_end_percent = item
                    .get("late_lock_end_percent")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(1.0) as f32;
                let context_noise_aug_range = item
                    .get("context_noise_aug_range")
                    .and_then(|v| v.as_array())
                    .and_then(|a| {
                        if a.len() == 2 {
                            Some((a[0].as_f64()? as f32, a[1].as_f64()? as f32))
                        } else {
                            None
                        }
                    });
                out.push(WindowPlanLayer::Temporal {
                    config: ContextWindowConfig {
                        schedule,
                        fuse_method,
                        context_length,
                        context_overlap,
                        context_stride,
                        closed_loop,
                        causal_window_fix,
                    },
                    warmup: SequentialWarmupConfig {
                        sequential_steps,
                        sequential_carry,
                        keystone_indices,
                        capstone_indices,
                        late_lock_start_percent,
                        late_lock_end_percent,
                        context_noise_aug_range,
                    },
                    retain_indices,
                });
            }
            other => bail!("Unsupported window_layers entry kind '{other}'"),
        }
    }
    Ok(out)
}

fn parse_sampler_kind_str(s: &str) -> Result<SamplerKind> {
    let norm = s.trim().replace('-', "_");
    SamplerKind::from_name(&norm)
}

fn parse_mgpu_mode_str(s: &str) -> Result<MultiGpuDiffusionMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(MultiGpuDiffusionMode::Auto),
        "guidance" | "cfg" => Ok(MultiGpuDiffusionMode::Guidance),
        "window" | "multidiffusion" | "context_windows" => Ok(MultiGpuDiffusionMode::Window),
        other => bail!("Unsupported mgpu_mode '{other}' (expected auto, guidance, or window)"),
    }
}

fn parse_attn_cfg(req: &Value) -> AttentionConfig {
    let dense_str = req
        .get("attn_mode")
        .or_else(|| req.get("attention_mode"))
        .and_then(|v| v.as_str())
        .unwrap_or("flash_bf16");
    let dense = match dense_str.to_ascii_lowercase().as_str() {
        "comfy_kitchen_int8" | "ck_int8" | "int8" | "sage_int8" => {
            DenseAttentionKind::ComfyKitchenInt8
        }
        _ => DenseAttentionKind::FlashBf16,
    };
    AttentionConfig {
        dense,
        sol_sparse: None,
    }
}

fn build_diffusion_cond_from_view(
    req: &Value,
    pview: &PayloadView<'_>,
    be: &Arc<CudaBackend>,
    ipc_scope: &mut CudaIpcScope,
    ctx_name: &str,
    pooled_name: &str,
) -> Result<Option<DiffusionConditioning>> {
    let Some((ctx_shape, ctx_f32)) = pview.optional_f32_or_ipc(ctx_name, Some((be, ipc_scope)))?
    else {
        return Ok(None);
    };
    let (b_ctx, s_txt, txt_dim) = match ctx_shape.as_slice() {
        &[b, s, d] => (b, s, d),
        &[s, d] => (1, s, d),
        other => bail!(
            "Conditioning '{ctx_name}' expected 2D [S, D] or 3D [B, S, D], got {:?}",
            other
        ),
    };
    let mut cond = DiffusionConditioning::new(ctx_f32, b_ctx, s_txt, txt_dim);
    if let Some((_, p_f32)) = pview.optional_f32_or_ipc(pooled_name, Some((be, ipc_scope)))? {
        cond = cond.with_pooled(p_f32);
    } else if pooled_name == "pooled" {
        if let Some((_, y_f32)) = pview.optional_f32_or_ipc("y", Some((be, ipc_scope)))? {
            cond = cond.with_pooled(y_f32);
        }
    }
    if let Some((cf_shape, cf_f32)) =
        pview.optional_f32_or_ipc("clip_fea", Some((be, ipc_scope)))?
    {
        let s_clip = if cf_shape.len() == 3 {
            cf_shape[1]
        } else {
            cf_shape[0]
        };
        cond = cond.with_clip_fea(cf_f32, s_clip);
    }
    if let Some(g) = req.get("guidance").and_then(|v| v.as_f64()) {
        cond = cond.with_guidance(g as f32);
    } else if let Some((_, g_vec)) =
        pview.optional_f32_or_ipc("guidance", Some((be, ipc_scope)))?
    {
        if let Some(&g0) = g_vec.first() {
            cond = cond.with_guidance(g0);
        }
    }
    if let Some((_, vc_f32)) =
        pview.optional_f32_or_ipc("vace_context", Some((be, ipc_scope)))?
    {
        let vs = req
            .get("vace_strength")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or_else(|| {
                pview
                    .optional_f32("vace_scale")
                    .ok()
                    .flatten()
                    .and_then(|(_, s)| s.first().copied())
            })
            .unwrap_or(1.0);
        cond = cond.with_vace(vc_f32, vs);
    }

    // Optional `MiniMax-H3` (`AV` + `H3-Image` + `CodecOPSD` sparse refs + keyframes) unified extension:
    let is_neg_prefix = ctx_name.starts_with("neg_");
    let tags_tensor_name = if is_neg_prefix { "neg_tags" } else { "tags" };
    let has_h3_fields = req.get("h3").is_some()
        || req.get("h3_refs").is_some()
        || req.get("h3_keyframes").is_some()
        || pview.find_desc(tags_tensor_name).is_some()
        || pview.find_desc("ref_0_video").is_some()
        || pview.find_desc("keyframe_0_video").is_some();
    if has_h3_fields {
        let mut h3_ext = H3UnifiedCondExt {
            attn: parse_attn_cfg(req),
            ..Default::default()
        };
        if let Some((_, tags_vec)) = pview.optional_i64(tags_tensor_name)? {
            h3_ext.token_tags = Some(Arc::new(tags_vec));
        }
        let h3_obj = req.get("h3").unwrap_or(req);
        if let Some(va) = h3_obj.get("visual_cond_noise_aug").and_then(|v| v.as_f64()) {
            h3_ext.h3_cond.visual_cond_noise_aug = va as f32;
        }
        if let Some(aa) = h3_obj.get("audio_cond_noise_aug").and_then(|v| v.as_f64()) {
            h3_ext.h3_cond.audio_cond_noise_aug = aa as f32;
        }
        if let Some(sd) = h3_obj.get("seed").and_then(|v| v.as_u64()) {
            h3_ext.h3_cond.seed = sd;
        }
        if let Some((dm_sh, dm_vec)) =
            pview.optional_f32_or_ipc("h3_denoise_mask", Some((be, ipc_scope)))?
        {
            if dm_sh.len() == 3 {
                h3_ext.h3_cond.denoise_mask_h = dm_sh[1];
                h3_ext.h3_cond.denoise_mask_w = dm_sh[2];
                h3_ext.h3_cond.denoise_mask = Some(dm_vec);
            }
        }
        if let Some((_, adm_vec)) =
            pview.optional_f32_or_ipc("h3_audio_denoise_mask", Some((be, ipc_scope)))?
        {
            h3_ext.h3_cond.audio_denoise_mask = Some(adm_vec);
        }
        if let Some(refs_arr) = req
            .get("h3_refs")
            .or_else(|| h3_obj.get("refs"))
            .and_then(|v| v.as_array())
        {
            for (ri, ritem) in refs_arr.iter().enumerate() {
                let kind = H3RefKind::from_name(
                    ritem
                        .get("kind")
                        .and_then(|v| v.as_str())
                        .unwrap_or("video"),
                )?;
                let v_name = ritem
                    .get("video_tensor")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("ref_{ri}_video"));
                let a_name = ritem
                    .get("audio_tensor")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("ref_{ri}_audio"));
                let (v_opt, lt, lh, lw) =
                    match pview.optional_f32_or_ipc(&v_name, Some((be, ipc_scope)))? {
                        Some((sh, vec)) => {
                            let (t, h, w) = match sh.as_slice() {
                                &[1, 24, t, h, w] | &[24, t, h, w, _] if sh.len() == 5 => (t, h, w),
                                &[24, t, h, w] => (t, h, w),
                                &[1, 24, h, w] => (1, h, w),
                                &[24, h, w] => (1, h, w),
                                other => bail!(
                                    "MiniMax-H3 ref '{v_name}' expected [24, T, H, W] or [1, 24, T, H, W], got {:?}",
                                    other
                                ),
                            };
                            (Some(vec), t, h, w)
                        }
                        None => (None, 1, 0, 0),
                    };
                let (a_opt, rt) = match pview.optional_f32_or_ipc(&a_name, Some((be, ipc_scope)))? {
                    Some((sh, vec)) => {
                        let t = *sh.last().unwrap_or(&0);
                        (Some(vec), t)
                    }
                    None => (None, 0),
                };
                let sparse_prune_ratio = ritem
                    .get("sparse_prune_ratio")
                    .or_else(|| ritem.get("codec_opsd_prune_ratio"))
                    .and_then(|v| v.as_f64())
                    .map(|v| v as f32);
                let keep_token_indices = ritem
                    .get("keep_token_indices")
                    .and_then(|v| v.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|x| x.as_u64().map(|n| n as usize))
                            .collect::<Vec<usize>>()
                    });
                h3_ext.h3_cond.refs.push(H3RefBlock {
                    kind,
                    video_latent: v_opt,
                    latent_t: lt,
                    latent_h: lh,
                    latent_w: lw,
                    audio_latent: a_opt,
                    ref_audio_t: rt,
                    keep_token_indices,
                    sparse_prune_ratio,
                });
            }
        }
        if let Some(kfs_arr) = req
            .get("h3_keyframes")
            .or_else(|| h3_obj.get("keyframes"))
            .and_then(|v| v.as_array())
        {
            for (ki, kitem) in kfs_arr.iter().enumerate() {
                let resolved_frame_index = kitem
                    .get("resolved_frame_index")
                    .or_else(|| kitem.get("frame_index"))
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.0);
                let v_name = kitem
                    .get("video_tensor")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("keyframe_{ki}_video"));
                let a_name = kitem
                    .get("audio_tensor")
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
                    .unwrap_or_else(|| format!("keyframe_{ki}_audio"));
                let (v_opt, vt, lh, lw) =
                    match pview.optional_f32_or_ipc(&v_name, Some((be, ipc_scope)))? {
                        Some((sh, vec)) => {
                            let (t, h, w) = match sh.as_slice() {
                                &[1, 24, t, h, w] => (t, h, w),
                                &[24, t, h, w] => (t, h, w),
                                &[1, 24, h, w] => (1, h, w),
                                &[24, h, w] => (1, h, w),
                                other => bail!(
                                    "MiniMax-H3 keyframe '{v_name}' expected [24, T, H, W], got {:?}",
                                    other
                                ),
                            };
                            (Some(vec), t, h, w)
                        }
                        None => (None, 0, 0, 0),
                    };
                let (a_opt, rt) = match pview.optional_f32_or_ipc(&a_name, Some((be, ipc_scope)))? {
                    Some((sh, vec)) => (Some(vec), *sh.last().unwrap_or(&0)),
                    None => (None, 0),
                };
                h3_ext.h3_cond.keyframes.push(H3Keyframe {
                    resolved_frame_index,
                    video_latent: v_opt,
                    vt,
                    lat_h: lh,
                    lat_w: lw,
                    audio_latent: a_opt,
                    rt,
                });
            }
        }
        cond = cond.with_h3_ext(h3_ext);
    }

    if req.get("ltx2").is_some()
        || req.get("frame_rate").is_some()
        || req.get("ctx_is_already_processed").is_some()
    {
        let lobj = req.get("ltx2").unwrap_or(req);
        let ltx_ext = Ltx2UnifiedCondExt {
            ctx_is_already_processed: lobj
                .get("ctx_is_already_processed")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
            frame_rate: lobj
                .get("frame_rate")
                .and_then(|v| v.as_f64())
                .unwrap_or(25.0) as f32,
            attn: parse_attn_cfg(req),
        };
        cond = cond.with_ltx2_ext(ltx_ext);
    }

    Ok(Some(cond))
}

fn decode_bytes_to_f32(desc: &WireTensorDesc, bytes: &[u8]) -> Result<Vec<f32>> {
    let expected_elems: usize = desc.shape.iter().copied().product();
    match desc.dtype.as_str() {
        "f32" => {
            if bytes.len() != expected_elems * 4 {
                bail!(
                    "Tensor '{}' f32 byte_len {} != shape {:?} * 4",
                    desc.name,
                    bytes.len(),
                    desc.shape
                );
            }
            let mut out = vec![0.0f32; expected_elems];
            for (dst, chunk) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            }
            Ok(out)
        }
        "bf16" => {
            if bytes.len() != expected_elems * 2 {
                bail!(
                    "Tensor '{}' bf16 byte_len {} != shape {:?} * 2",
                    desc.name,
                    bytes.len(),
                    desc.shape
                );
            }
            let mut out = Vec::with_capacity(expected_elems);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(bf16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        "f16" => {
            if bytes.len() != expected_elems * 2 {
                bail!(
                    "Tensor '{}' f16 byte_len {} != shape {:?} * 2",
                    desc.name,
                    bytes.len(),
                    desc.shape
                );
            }
            let mut out = Vec::with_capacity(expected_elems);
            for chunk in bytes.chunks_exact(2) {
                let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                out.push(f16::from_bits(bits).to_f32());
            }
            Ok(out)
        }
        other => bail!(
            "Unsupported floating dtype '{}' for tensor '{}'",
            other,
            desc.name
        ),
    }
}

/// Reads a single `DKSV` v1 frame from `reader`. Returns `Ok(None)` on clean EOF at frame boundary.
pub fn read_wire_frame<R: Read>(reader: &mut R) -> Result<Option<(Value, Vec<u8>)>> {
    let mut first = [0u8; 1];
    match reader.read(&mut first) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e).context("Failed reading DKSV frame start"),
    }
    let mut preamble = [0u8; 20];
    preamble[0] = first[0];
    reader
        .read_exact(&mut preamble[1..])
        .context("Truncated DKSV 20-byte preamble")?;
    if preamble[0..4] != DKSV_MAGIC {
        bail!("Invalid DKSV magic: {:?}", &preamble[0..4]);
    }
    let version = u32::from_le_bytes([preamble[4], preamble[5], preamble[6], preamble[7]]);
    if version != DKSV_VERSION {
        bail!("Unsupported DKSV protocol version {version} (expected {DKSV_VERSION})");
    }
    let header_len =
        u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]) as usize;
    let payload_len = u64::from_le_bytes([
        preamble[12],
        preamble[13],
        preamble[14],
        preamble[15],
        preamble[16],
        preamble[17],
        preamble[18],
        preamble[19],
    ]) as usize;

    if header_len > MAX_HEADER_BYTES {
        bail!("DKSV header_len {header_len} exceeds limit {MAX_HEADER_BYTES}");
    }
    if payload_len > MAX_PAYLOAD_BYTES {
        bail!("DKSV payload_len {payload_len} exceeds limit {MAX_PAYLOAD_BYTES}");
    }

    let mut header_bytes = vec![0u8; header_len];
    reader
        .read_exact(&mut header_bytes)
        .context("Truncated DKSV JSON header")?;
    let header: Value =
        serde_json::from_slice(&header_bytes).context("Invalid UTF-8 JSON in DKSV header")?;

    let mut payload = vec![0u8; payload_len];
    if payload_len > 0 {
        reader
            .read_exact(&mut payload)
            .context("Truncated DKSV binary tensor payload")?;
    }
    Ok(Some((header, payload)))
}

/// Writes a single `DKSV` v1 frame to `writer` and flushes.
pub fn write_wire_frame<W: Write>(
    writer: &mut W,
    mut header: Value,
    payload: &PayloadBuilder,
) -> Result<()> {
    if let Some(obj) = header.as_object_mut() {
        obj.insert("tensors".to_string(), serde_json::to_value(&payload.tensors)?);
    }
    let header_bytes = serde_json::to_vec(&header)?;
    if header_bytes.len() > MAX_HEADER_BYTES {
        bail!(
            "Response header size {} exceeds {MAX_HEADER_BYTES}",
            header_bytes.len()
        );
    }
    let mut preamble = [0u8; 20];
    preamble[0..4].copy_from_slice(&DKSV_MAGIC);
    preamble[4..8].copy_from_slice(&DKSV_VERSION.to_le_bytes());
    preamble[8..12].copy_from_slice(&(header_bytes.len() as u32).to_le_bytes());
    preamble[12..20].copy_from_slice(&(payload.data.len() as u64).to_le_bytes());

    writer.write_all(&preamble)?;
    writer.write_all(&header_bytes)?;
    if !payload.data.is_empty() {
        writer.write_all(&payload.data)?;
    }
    writer.flush()?;
    Ok(())
}

/// Computes a fast deterministic 64-bit content+metadata digest for an on-disk model asset.
pub fn compute_asset_digest(path: &Path) -> Result<(PathBuf, String)> {
    let canon = std::fs::canonicalize(path)
        .with_context(|| format!("Failed to resolve model path {}", path.display()))?;
    let meta = std::fs::metadata(&canon)?;
    let size = meta.len();
    let (mtime_sec, mtime_nsec) = match meta.modified() {
        Ok(st) => match st.duration_since(UNIX_EPOCH) {
            Ok(d) => (d.as_secs(), d.subsec_nanos()),
            Err(_) => (0, 0),
        },
        Err(_) => (0, 0),
    };

    let mut head_buf = [0u8; 4096];
    let mut f = File::open(&canon)?;
    let n_read = f.read(&mut head_buf)?;

    let mut h = 0xcbf29ce484222325u64;
    let mix = |acc: &mut u64, bytes: &[u8]| {
        for &b in bytes {
            *acc ^= b as u64;
            *acc = acc.wrapping_mul(0x100000001b3);
        }
    };
    mix(&mut h, canon.to_string_lossy().as_bytes());
    mix(&mut h, &size.to_le_bytes());
    mix(&mut h, &mtime_sec.to_le_bytes());
    mix(&mut h, &mtime_nsec.to_le_bytes());
    mix(&mut h, &head_buf[..n_read]);
    // Murmur3 64-bit finalizer
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;

    Ok((canon, format!("{h:016x}")))
}

fn hash_token_prefix(ids: &[i64], tags: &[i64]) -> u64 {
    let mut h = 0xcbf29ce484222325u64 ^ ((ids.len() as u64) << 32) ^ (tags.len() as u64);
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    for &tg in tags {
        for b in tg.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

struct CachedStage<E> {
    path: PathBuf,
    digest: String,
    engine: E,
}

struct PrefixKvEntry {
    key_hash: u64,
    prefix_ids: Vec<i64>,
    prefix_tags: Vec<i64>,
    cache: Qwen3VlPrefixCache,
}

struct CachedQwen3Vl {
    path: PathBuf,
    digest: String,
    engine: Qwen3VlEncoder,
    prefixes: VecDeque<PrefixKvEntry>,
}

#[derive(Default)]
struct SharedArchiveRegistry {
    archives: Mutex<BTreeMap<String, Arc<SafetensorsFile>>>,
}

impl SharedArchiveRegistry {
    fn open_or_get(&self, path: &Path, digest: &str) -> Result<Arc<SafetensorsFile>> {
        if let Some(found) = self.archives.lock().unwrap().get(digest).cloned() {
            return Ok(found);
        }
        let opened = Arc::new(
            SafetensorsFile::open(path)
                .with_context(|| format!("Failed to open weight archive {}", path.display()))?,
        );
        let mut map = self.archives.lock().unwrap();
        Ok(map.entry(digest.to_string()).or_insert(opened).clone())
    }

    fn remove(&self, digest: &str) -> bool {
        self.archives.lock().unwrap().remove(digest).is_some()
    }

    fn clear(&self) -> usize {
        let mut map = self.archives.lock().unwrap();
        let n = map.len();
        map.clear();
        n
    }

    fn len(&self) -> usize {
        self.archives.lock().unwrap().len()
    }
}

struct DaemonState {
    device_ordinal: usize,
    started_at: Instant,
    budget_bytes: usize,
    soft_budget_bytes: usize,
    baseline_context_vmm_bytes: usize,
    qwen_tokenizer_override: Option<PathBuf>,
    shared_archives: Arc<SharedArchiveRegistry>,
    lru_clock: u64,
    lru_ticks: BTreeMap<(String, String), u64>,
    backend: Option<Arc<CudaBackend>>,
    clip_tok: Option<ClipTokenizer>,
    t5_tok: Option<T5FastTokenizer>,
    minimax_tok: Option<MiniMaxTokenizer>,
    clip_engines: BTreeMap<String, CachedStage<ClipTextEngine>>,
    t5_engines: BTreeMap<String, CachedStage<T5EncoderEngine>>,
    qwen3vl_engines: BTreeMap<String, CachedQwen3Vl>,
    unet_engines: BTreeMap<String, CachedStage<ConvUNetEngine>>,
    flux_engines: BTreeMap<String, CachedStage<FluxEngine>>,
    nextdit_engines: BTreeMap<String, CachedStage<NextDiTEngine>>,
    qwen_image_engines: BTreeMap<String, CachedStage<QwenImageEngine>>,
    wan_engines: BTreeMap<String, CachedStage<WanEngine>>,
    h3_engines: BTreeMap<String, CachedStage<MiniMaxH3Model>>,
    vae2d_engines: BTreeMap<String, CachedStage<AutoencoderKlEngine>>,
    wan_vae_engines: BTreeMap<String, CachedStage<WanVaeEngine>>,
    vision_engines: BTreeMap<String, CachedStage<VisionEncoderEngine>>,
    h3_fun_control_engines: BTreeMap<String, CachedStage<MiniMaxH3FunControlEngine>>,
    h3_refined_text_cache: BTreeMap<(String, u64), Vec<u8>>,
    unified_diffusion_engines: BTreeMap<String, CachedStage<Box<dyn DiffusionModel>>>,
    mgpu_diffusion_engines: BTreeMap<String, CachedStage<UniversalMultiGpuEngine>>,
}

impl DaemonState {
    fn new(budget_gib: f64, qwen_tokenizer_override: Option<PathBuf>) -> Self {
        Self::new_on_device(
            0,
            budget_gib,
            qwen_tokenizer_override,
            Arc::new(SharedArchiveRegistry::default()),
        )
    }

    fn new_on_device(
        device_ordinal: usize,
        budget_gib: f64,
        qwen_tokenizer_override: Option<PathBuf>,
        shared_archives: Arc<SharedArchiveRegistry>,
    ) -> Self {
        let budget_bytes = (budget_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
        Self {
            device_ordinal,
            started_at: Instant::now(),
            budget_bytes,
            soft_budget_bytes: budget_bytes,
            baseline_context_vmm_bytes: 0,
            qwen_tokenizer_override,
            shared_archives,
            lru_clock: 0,
            lru_ticks: BTreeMap::new(),
            backend: None,
            clip_tok: None,
            t5_tok: None,
            minimax_tok: None,
            clip_engines: BTreeMap::new(),
            t5_engines: BTreeMap::new(),
            qwen3vl_engines: BTreeMap::new(),
            unet_engines: BTreeMap::new(),
            flux_engines: BTreeMap::new(),
            nextdit_engines: BTreeMap::new(),
            qwen_image_engines: BTreeMap::new(),
            wan_engines: BTreeMap::new(),
            h3_engines: BTreeMap::new(),
            vae2d_engines: BTreeMap::new(),
            wan_vae_engines: BTreeMap::new(),
            vision_engines: BTreeMap::new(),
            h3_fun_control_engines: BTreeMap::new(),
            h3_refined_text_cache: BTreeMap::new(),
            unified_diffusion_engines: BTreeMap::new(),
            mgpu_diffusion_engines: BTreeMap::new(),
        }
    }

    fn ensure_backend(&mut self) -> Result<Arc<CudaBackend>> {
        if let Some(ref be) = self.backend {
            be.bind_thread();
            return Ok(Arc::clone(be));
        }
        let be = CudaBackend::new_on_device(self.device_ordinal, self.budget_bytes)?;
        be.bind_thread();
        self.baseline_context_vmm_bytes = be.allocated_vram_bytes();
        self.backend = Some(Arc::clone(&be));
        Ok(be)
    }

    fn allocated_vmm_bytes(&self) -> usize {
        self.backend
            .as_ref()
            .map(|b| b.allocated_vram_bytes())
            .unwrap_or(0)
    }

    fn model_vmm_bytes(&self) -> usize {
        self.allocated_vmm_bytes()
            .saturating_sub(self.baseline_context_vmm_bytes)
    }

    fn ensure_clip_tokenizer(&mut self) -> Result<&ClipTokenizer> {
        if self.clip_tok.is_none() {
            self.clip_tok = Some(ClipTokenizer::auto_discover()?);
        }
        Ok(self.clip_tok.as_ref().unwrap())
    }

    fn ensure_t5_tokenizer(&mut self) -> Result<&T5FastTokenizer> {
        if self.t5_tok.is_none() {
            self.t5_tok = Some(T5FastTokenizer::auto_discover()?);
        }
        Ok(self.t5_tok.as_ref().unwrap())
    }

    fn ensure_minimax_tokenizer(&mut self) -> Result<&MiniMaxTokenizer> {
        if self.minimax_tok.is_none() {
            let candidates: Vec<PathBuf> = if let Some(ref p) = self.qwen_tokenizer_override {
                vec![p.clone()]
            } else {
                let mut v = Vec::new();
                if let Ok(td) = std::env::var("DK_TOKENIZER_DIR") {
                    v.push(PathBuf::from(td).join("tokenizer.json"));
                }
                v.push(PathBuf::from("assets/tokenizer/tokenizer.json"));
                if let Ok(exe) = std::env::current_exe() {
                    if let Some(dir) = exe.parent() {
                        v.push(dir.join("assets/tokenizer/tokenizer.json"));
                        v.push(dir.join("../assets/tokenizer/tokenizer.json"));
                        v.push(dir.join("../../assets/tokenizer/tokenizer.json"));
                    }
                }
                v
            };
            let found = candidates
                .iter()
                .find(|p| p.exists())
                .with_context(|| {
                    format!(
                        "Could not locate Qwen3-VL tokenizer.json (searched {:?})",
                        candidates
                    )
                })?;
            self.minimax_tok = Some(MiniMaxTokenizer::from_file(found)?);
        }
        Ok(self.minimax_tok.as_ref().unwrap())
    }

    /// Unconditionally parks every resident stage except `(keep_kind, keep_digest)` to 2 MiB hugepage host RAM.
    fn force_park_other_stages(&mut self, keep_kind: &str, keep_digest: &str) -> Result<usize> {
        let mut freed = 0usize;
        for (d, s) in self.clip_engines.iter_mut() {
            if !(keep_kind == "clip" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.t5_engines.iter_mut() {
            if !(keep_kind == "t5" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.qwen3vl_engines.iter_mut() {
            if !(keep_kind == "qwen3_vl" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.unet_engines.iter_mut() {
            if !(keep_kind == "unet" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.flux_engines.iter_mut() {
            if !(keep_kind == "flux" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.nextdit_engines.iter_mut() {
            if !(keep_kind == "nextdit" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.qwen_image_engines.iter_mut() {
            if !(keep_kind == "qwen_image" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.wan_engines.iter_mut() {
            if !(keep_kind == "wan" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.h3_engines.iter_mut() {
            if !(keep_kind == "minimax_h3" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.vae2d_engines.iter_mut() {
            if !(keep_kind == "vae_2d" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.wan_vae_engines.iter_mut() {
            if !(keep_kind == "wan_vae" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.vision_engines.iter_mut() {
            if !(keep_kind == "vision" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (_, s) in self.h3_fun_control_engines.iter_mut() {
            if keep_kind != "minimax_h3" && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        for (d, s) in self.unified_diffusion_engines.iter_mut() {
            if !(keep_kind == "unified_diffusion" && d == keep_digest) && !s.engine.is_parked() {
                freed += s.engine.park_to_host()?;
            }
        }
        Ok(freed)
    }

    fn is_stage_hot(&self, kind: &str, digest: &str) -> bool {
        match kind {
            "clip" => self.clip_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "t5" => self.t5_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "qwen3_vl" => self.qwen3vl_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "unet" => self.unet_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "flux" => self.flux_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "nextdit" => self.nextdit_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "qwen_image" => self.qwen_image_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "wan" => self.wan_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "minimax_h3" => self.h3_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "vae_2d" => self.vae2d_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "wan_vae" => self.wan_vae_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "vision" => self.vision_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            "unified_diffusion" => self.unified_diffusion_engines.get(digest).map(|s| !s.engine.is_parked()).unwrap_or(false),
            _ => false,
        }
    }

    fn list_hot_stages(&self) -> Vec<(String, String, u64)> {
        let mut out = Vec::new();
        let mut push_if_hot = |k: &str, d: &str, parked: bool| {
            if !parked {
                let tick = self
                    .lru_ticks
                    .get(&(k.to_string(), d.to_string()))
                    .copied()
                    .unwrap_or(0);
                out.push((k.to_string(), d.to_string(), tick));
            }
        };
        for (d, s) in &self.clip_engines { push_if_hot("clip", d, s.engine.is_parked()); }
        for (d, s) in &self.t5_engines { push_if_hot("t5", d, s.engine.is_parked()); }
        for (d, s) in &self.qwen3vl_engines { push_if_hot("qwen3_vl", d, s.engine.is_parked()); }
        for (d, s) in &self.unet_engines { push_if_hot("unet", d, s.engine.is_parked()); }
        for (d, s) in &self.flux_engines { push_if_hot("flux", d, s.engine.is_parked()); }
        for (d, s) in &self.nextdit_engines { push_if_hot("nextdit", d, s.engine.is_parked()); }
        for (d, s) in &self.qwen_image_engines { push_if_hot("qwen_image", d, s.engine.is_parked()); }
        for (d, s) in &self.wan_engines { push_if_hot("wan", d, s.engine.is_parked()); }
        for (d, s) in &self.h3_engines { push_if_hot("minimax_h3", d, s.engine.is_parked()); }
        for (d, s) in &self.vae2d_engines { push_if_hot("vae_2d", d, s.engine.is_parked()); }
        for (d, s) in &self.wan_vae_engines { push_if_hot("wan_vae", d, s.engine.is_parked()); }
        for (d, s) in &self.vision_engines { push_if_hot("vision", d, s.engine.is_parked()); }
        for (d, s) in &self.h3_fun_control_engines { push_if_hot("minimax_h3_fun_control", d, s.engine.is_parked()); }
        for (d, s) in &self.unified_diffusion_engines { push_if_hot("unified_diffusion", d, s.engine.is_parked()); }
        out.sort_by_key(|x| x.2);
        out
    }

    fn park_single_stage(&mut self, kind: &str, digest: &str) -> Result<usize> {
        match kind {
            "clip" => if let Some(s) = self.clip_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "t5" => if let Some(s) = self.t5_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "qwen3_vl" => if let Some(s) = self.qwen3vl_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "unet" => if let Some(s) = self.unet_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "flux" => if let Some(s) = self.flux_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "nextdit" => if let Some(s) = self.nextdit_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "qwen_image" => if let Some(s) = self.qwen_image_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "wan" => if let Some(s) = self.wan_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "minimax_h3" => if let Some(s) = self.h3_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "vae_2d" => if let Some(s) = self.vae2d_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "wan_vae" => if let Some(s) = self.wan_vae_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "vision" => if let Some(s) = self.vision_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "minimax_h3_fun_control" => if let Some(s) = self.h3_fun_control_engines.get_mut(digest) { return s.engine.park_to_host(); },
            "unified_diffusion" => if let Some(s) = self.unified_diffusion_engines.get_mut(digest) { return s.engine.park_to_host(); },
            _ => {}
        }
        Ok(0)
    }

    /// Budget-aware LRU VMM residency (`park_lru_until_fits`):
    /// Keeps co-resident models mapped in VRAM simultaneously whenever they fit inside `soft_budget_bytes`
    /// (`0.0 ms` multi-workflow model switching!), parking ONLY the oldest LRU idle stages to 2 MiB hugepage
    /// mirrors when free VMM headroom is needed!
    fn park_other_stages(&mut self, keep_kind: &str, keep_digest: &str) -> Result<usize> {
        if keep_kind.is_empty() {
            return self.force_park_other_stages("", "");
        }
        self.park_lru_for_stage(keep_kind, keep_digest, None)
    }

    fn park_lru_for_stage(
        &mut self,
        keep_kind: &str,
        keep_digest: &str,
        ckpt_path_hint: Option<&Path>,
    ) -> Result<usize> {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        self.lru_ticks
            .insert((keep_kind.to_string(), keep_digest.to_string()), self.lru_clock);

        let already_hot = self.is_stage_hot(keep_kind, keep_digest);
        let mut freed = 0usize;
        if already_hot {
            if self.allocated_vmm_bytes() <= self.soft_budget_bytes {
                return Ok(0);
            }
            for (k, d, _) in self.list_hot_stages() {
                if k == keep_kind && d == keep_digest {
                    continue;
                }
                if self.allocated_vmm_bytes() <= self.soft_budget_bytes {
                    break;
                }
                freed += self.park_single_stage(&k, &d)?;
            }
            return Ok(freed);
        }

        let est_file_bytes = ckpt_path_hint
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len() as usize)
            .unwrap_or(4 << 30);
        // Reserve estimated model weight + workspace headroom within `soft_budget_bytes`:
        let needed = est_file_bytes
            .saturating_add(DEFAULT_HEADROOM_BYTES * 3)
            .min(self.soft_budget_bytes);
        for (k, d, _) in self.list_hot_stages() {
            if k == keep_kind && d == keep_digest {
                continue;
            }
            if keep_kind == "minimax_h3" && k == "minimax_h3_fun_control" {
                continue;
            }
            let free_soft = self
                .soft_budget_bytes
                .saturating_sub(self.allocated_vmm_bytes());
            if free_soft >= needed {
                break;
            }
            freed += self.park_single_stage(&k, &d)?;
        }
        Ok(freed)
    }

    /// Loads or resumes `unified_diffusion_engines[digest]` using `SharedArchiveRegistry` + budget-aware LRU
    /// residency, with automatic fallback parking if activation scratch exceeds conservative file-size estimation.
    fn ensure_unified_diffusion_loaded(
        &mut self,
        canon: &Path,
        digest: &str,
    ) -> Result<(bool, usize)> {
        let be = self.ensure_backend()?;
        let mut freed = self.park_lru_for_stage("unified_diffusion", digest, Some(canon))?;
        let cache_hit = self.unified_diffusion_engines.contains_key(digest);
        if !cache_hit {
            let st_arc = self.shared_archives.open_or_get(canon, digest)?;
            let model = match load_any_diffusion_model_from_archive(&be, &st_arc) {
                Ok(m) => m,
                Err(_first_err) => {
                    let extra = self.force_park_other_stages("unified_diffusion", digest)?;
                    if extra > 0 {
                        freed += extra;
                        load_any_diffusion_model_from_archive(&be, &st_arc)?
                    } else {
                        return Err(_first_err);
                    }
                }
            };
            self.unified_diffusion_engines.insert(
                digest.to_string(),
                CachedStage {
                    path: canon.to_path_buf(),
                    digest: digest.to_string(),
                    engine: model,
                },
            );
        } else if self
            .unified_diffusion_engines
            .get(digest)
            .map(|s| s.engine.is_parked())
            .unwrap_or(false)
        {
            let resume_res = self
                .unified_diffusion_engines
                .get_mut(digest)
                .unwrap()
                .engine
                .resume_on_gpu(DEFAULT_HEADROOM_BYTES);
            if let Err(first_err) = resume_res {
                let extra = self.force_park_other_stages("unified_diffusion", digest)?;
                if extra > 0 {
                    freed += extra;
                    self.unified_diffusion_engines
                        .get_mut(digest)
                        .unwrap()
                        .engine
                        .resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                } else {
                    return Err(first_err);
                }
            }
        }
        Ok((cache_hit, freed))
    }

    fn park_all(&mut self) -> Result<usize> {
        self.force_park_other_stages("", "")
    }

    fn set_soft_budget_bytes(&mut self, new_soft_bytes: usize) -> Result<usize> {
        self.soft_budget_bytes = new_soft_bytes.min(self.budget_bytes).max(64 << 20);
        let mut freed = 0usize;
        for (k, d, _) in self.list_hot_stages() {
            if self.allocated_vmm_bytes() <= self.soft_budget_bytes {
                break;
            }
            freed += self.park_single_stage(&k, &d)?;
        }
        Ok(freed)
    }

    fn unload_matching(&mut self, filter_digest: Option<&str>) -> usize {
        let Some(dig) = filter_digest else {
            let count = self.cached_stage_count();
            let _ = self.park_all();
            self.evict_all();
            self.lru_ticks.clear();
            return count;
        };
        let mut removed = 0usize;
        if self.clip_engines.remove(dig).is_some() { removed += 1; }
        if self.t5_engines.remove(dig).is_some() { removed += 1; }
        if self.qwen3vl_engines.remove(dig).is_some() { removed += 1; }
        if self.unet_engines.remove(dig).is_some() { removed += 1; }
        if self.flux_engines.remove(dig).is_some() { removed += 1; }
        if self.nextdit_engines.remove(dig).is_some() { removed += 1; }
        if self.qwen_image_engines.remove(dig).is_some() { removed += 1; }
        if self.wan_engines.remove(dig).is_some() { removed += 1; }
        if self.h3_engines.remove(dig).is_some() { removed += 1; }
        if self.vae2d_engines.remove(dig).is_some() { removed += 1; }
        if self.wan_vae_engines.remove(dig).is_some() { removed += 1; }
        if self.vision_engines.remove(dig).is_some() { removed += 1; }
        if self.h3_fun_control_engines.remove(dig).is_some() { removed += 1; }
        if self.unified_diffusion_engines.remove(dig).is_some() { removed += 1; }
        self.h3_refined_text_cache.retain(|(d, _), _| d != dig);
        self.lru_ticks.retain(|(_, d), _| d != dig);
        removed
    }

    fn cached_stage_count(&self) -> usize {
        self.clip_engines.len()
            + self.t5_engines.len()
            + self.qwen3vl_engines.len()
            + self.unet_engines.len()
            + self.flux_engines.len()
            + self.nextdit_engines.len()
            + self.qwen_image_engines.len()
            + self.wan_engines.len()
            + self.h3_engines.len()
            + self.vae2d_engines.len()
            + self.wan_vae_engines.len()
            + self.vision_engines.len()
            + self.h3_fun_control_engines.len()
            + self.unified_diffusion_engines.len()
            + self.mgpu_diffusion_engines.len()
    }

    fn affinity_snapshot(&self) -> (BTreeSet<String>, BTreeSet<String>, usize) {
        let mut hot = BTreeSet::new();
        let mut parked = BTreeSet::new();
        let mut record = |d: &String, is_p: bool| {
            if is_p {
                parked.insert(d.clone());
            } else {
                hot.insert(d.clone());
            }
        };
        for (d, s) in &self.clip_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.t5_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.qwen3vl_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.unet_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.flux_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.nextdit_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.qwen_image_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.wan_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.h3_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.vae2d_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.wan_vae_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.vision_engines { record(d, s.engine.is_parked()); }
        for (d, s) in &self.unified_diffusion_engines { record(d, s.engine.is_parked()); }
        let free_soft = self
            .soft_budget_bytes
            .saturating_sub(self.allocated_vmm_bytes());
        (hot, parked, free_soft)
    }

    fn evict_all(&mut self) {
        self.clip_engines.clear();
        self.t5_engines.clear();
        self.qwen3vl_engines.clear();
        self.unet_engines.clear();
        self.flux_engines.clear();
        self.nextdit_engines.clear();
        self.qwen_image_engines.clear();
        self.wan_engines.clear();
        self.h3_engines.clear();
        self.vae2d_engines.clear();
        self.wan_vae_engines.clear();
        self.vision_engines.clear();
        self.h3_fun_control_engines.clear();
        self.h3_refined_text_cache.clear();
        self.unified_diffusion_engines.clear();
        self.mgpu_diffusion_engines.clear();
    }

    fn status_json(&self) -> Value {
        let mut stages = Vec::new();
        let push_info =
            |out: &mut Vec<Value>, kind: &str, digest: &str, path: &Path, is_parked: bool, extra: Value| {
                out.push(json!({
                    "kind": kind,
                    "asset_digest": digest,
                    "path": path.display().to_string(),
                    "is_parked": is_parked,
                    "meta": extra,
                }));
            };
        for s in self.clip_engines.values() {
            push_info(&mut stages, "clip", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.t5_engines.values() {
            push_info(&mut stages, "t5", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        let mut total_prefix_entries = 0usize;
        for s in self.qwen3vl_engines.values() {
            total_prefix_entries += s.prefixes.len();
            push_info(
                &mut stages,
                "qwen3_vl",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "cached_prefixes": s.prefixes.len() }),
            );
        }
        for s in self.unet_engines.values() {
            push_info(&mut stages, "unet", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.flux_engines.values() {
            push_info(&mut stages, "flux", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.nextdit_engines.values() {
            push_info(&mut stages, "nextdit", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.qwen_image_engines.values() {
            push_info(
                &mut stages,
                "qwen_image",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.wan_engines.values() {
            push_info(&mut stages, "wan", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.h3_engines.values() {
            push_info(
                &mut stages,
                "minimax_h3",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.vae2d_engines.values() {
            push_info(&mut stages, "vae_2d", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.wan_vae_engines.values() {
            push_info(&mut stages, "wan_vae", &s.digest, &s.path, s.engine.is_parked(), json!({}));
        }
        for s in self.vision_engines.values() {
            push_info(
                &mut stages,
                "vision",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "arch": s.engine.arch().as_str() }),
            );
        }
        for s in self.h3_fun_control_engines.values() {
            push_info(
                &mut stages,
                "minimax_h3_fun_control",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({}),
            );
        }
        for s in self.unified_diffusion_engines.values() {
            push_info(
                &mut stages,
                "unified_diffusion",
                &s.digest,
                &s.path,
                s.engine.is_parked(),
                json!({ "family": s.engine.family_name() }),
            );
        }
        for s in self.mgpu_diffusion_engines.values() {
            push_info(
                &mut stages,
                "mgpu_diffusion",
                &s.digest,
                &s.path,
                false,
                json!({
                    "family": s.engine.family_kind().as_str(),
                    "world_size": s.engine.world_size(),
                }),
            );
        }

        let (cuda_init, alloc_vmm, peak_vmm, hw_delta, hw_free) = if let Some(ref be) = self.backend {
            (
                true,
                be.allocated_vram_bytes(),
                be.peak_vram_bytes(),
                be.hardware_used_delta_bytes(),
                be.free_hardware_vram_bytes(),
            )
        } else {
            (false, 0, 0, 0, 0)
        };

        json!({
            "ok": true,
            "device_ordinal": self.device_ordinal,
            "protocol_version": DKSV_VERSION,
            "pid": std::process::id(),
            "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
            "cuda_initialized": cuda_init,
            "budget_bytes": self.budget_bytes,
            "soft_budget_bytes": self.soft_budget_bytes,
            "baseline_context_vmm_bytes": self.baseline_context_vmm_bytes,
            "allocated_vmm_bytes": alloc_vmm,
            "model_allocated_vmm_bytes": self.model_vmm_bytes(),
            "peak_vmm_bytes": peak_vmm,
            "hardware_vram_delta_bytes": hw_delta,
            "free_hardware_vram_bytes": hw_free,
            "cached_stage_count": stages.len(),
            "qwen3vl_prefix_cache_entries": total_prefix_entries,
            "stages": stages,
        })
    }

    fn handle_request(
        &mut self,
        req: &Value,
        payload_bytes: &[u8],
    ) -> Result<(Value, PayloadBuilder, bool)> {
        let t_req = Instant::now();
        let op = req
            .get("op")
            .and_then(|v| v.as_str())
            .context("Missing 'op' string in DKSV request header")?;
        let tensor_descs: Vec<WireTensorDesc> = match req.get("tensors") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .context("Invalid 'tensors' descriptor array in request header")?,
            _ => Vec::new(),
        };
        let pview = PayloadView::new(&tensor_descs, payload_bytes)?;
        let mut resp_payload = PayloadBuilder::new();

        match op {
            "ping" => {
                let hdr = json!({
                    "ok": true,
                    "op": "ping",
                    "protocol_version": DKSV_VERSION,
                    "pid": std::process::id(),
                    "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
                    "cuda_initialized": self.backend.is_some(),
                });
                Ok((hdr, resp_payload, false))
            }
            "status" => Ok((self.status_json(), resp_payload, false)),
            "park_all" => {
                let freed = self.park_all()?;
                let alloc = self
                    .backend
                    .as_ref()
                    .map(|b| b.allocated_vram_bytes())
                    .unwrap_or(0);
                Ok((
                    json!({
                        "ok": true,
                        "op": "park_all",
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "model_allocated_vmm_bytes": self.model_vmm_bytes(),
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ))
            }
            "evict" => {
                let _ = self.park_all();
                self.evict_all();
                let alloc = self
                    .backend
                    .as_ref()
                    .map(|b| b.allocated_vram_bytes())
                    .unwrap_or(0);
                Ok((
                    json!({
                        "ok": true,
                        "op": "evict",
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ))
            }
            "shutdown" => {
                let _ = self.park_all();
                self.evict_all();
                Ok((
                    json!({
                        "ok": true,
                        "op": "shutdown",
                    }),
                    resp_payload,
                    true,
                ))
            }
            "encode_text" => {
                let hdr = self.handle_encode_text(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "encode_vision" => {
                let hdr = self.handle_encode_vision(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "forward_diffusion" | "denoise_step" => {
                let hdr = self.handle_forward_diffusion(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "diffusion_step" => {
                let hdr = self.handle_diffusion_step(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "diffusion_sample" => {
                let hdr = self.handle_diffusion_sample(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "vae_decode" => {
                let hdr = self.handle_vae_decode(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "vae_encode" => {
                let hdr = self.handle_vae_encode(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            "pipeline_prompt_to_image" => {
                let hdr =
                    self.handle_pipeline_prompt_to_image(req, &pview, &mut resp_payload, t_req)?;
                Ok((hdr, resp_payload, false))
            }
            other => bail!("Unknown DKSV daemon op '{other}'"),
        }
    }

    fn resolve_ckpt(req: &Value, field: &str) -> Result<(PathBuf, String)> {
        let raw = req
            .get(field)
            .and_then(|v| v.as_str())
            .with_context(|| format!("Missing required '{field}' path in request header"))?;
        let (canon, digest) = compute_asset_digest(Path::new(raw))?;
        if let Some(exp) = req.get("expected_asset_digest").and_then(|v| v.as_str()) {
            if !exp.is_empty() && exp != digest {
                bail!(
                    "Asset digest mismatch for '{}': expected {exp}, on-disk {digest}",
                    canon.display()
                );
            }
        }
        Ok((canon, digest))
    }

    fn handle_encode_text(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("clip");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "clip" => {
                let freed = self.park_other_stages("clip", &digest)?;
                let cache_hit = self.clip_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = ClipTextEngine::load(&be, &canon)?;
                    self.clip_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.clip_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                let t_exec = Instant::now();
                let out = if let Some((shape, ids)) = pview.optional_u32("token_ids")? {
                    if shape.len() != 2 {
                        bail!("CLIP token_ids expected 2D [B, S], got {:?}", shape);
                    }
                    let st = self.clip_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, shape[0], shape[1])?
                } else {
                    let prompt = req
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let pad_with_eos = req
                        .get("pad_with_eos")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(true);
                    let _ = self.ensure_clip_tokenizer()?;
                    let tok = self.clip_tok.as_ref().unwrap();
                    let st = self.clip_engines.get_mut(&digest).unwrap();
                    st.engine.encode_prompt(tok, prompt, pad_with_eos)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let b = out.batch_size;
                let s = out.seq_len;
                let d = out.hidden_size;
                resp_payload.push_f32(
                    "final_hidden",
                    "comfy.CONDITIONING",
                    vec![b, s, d],
                    &out.final_hidden_f32,
                );
                resp_payload.push_f32(
                    "penultimate_hidden",
                    "comfy.CONDITIONING",
                    vec![b, s, d],
                    &out.penultimate_hidden_f32,
                );
                resp_payload.push_f32(
                    "pooled",
                    "comfy.CONDITIONING",
                    vec![b, d],
                    &out.pooled_f32,
                );
                if let Some(ref pp) = out.projected_pooled_f32 {
                    let pd = pp.len() / b.max(1);
                    resp_payload.push_f32(
                        "projected_pooled",
                        "comfy.CONDITIONING",
                        vec![b, pd],
                        pp,
                    );
                }
                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": "clip",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "t5" | "umt5" => {
                let freed = self.park_other_stages("t5", &digest)?;
                let cache_hit = self.t5_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = T5EncoderEngine::open(&be, &canon)?;
                    self.t5_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.t5_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                let t_exec = Instant::now();
                let out = if let Some((shape, ids)) = pview.optional_u32("token_ids")? {
                    if shape.len() != 2 {
                        bail!("T5 token_ids expected 2D [B, S], got {:?}", shape);
                    }
                    let st = self.t5_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, shape[0], shape[1])?
                } else {
                    let prompt = req
                        .get("prompt")
                        .and_then(|v| v.as_str())
                        .unwrap_or("");
                    let has_embedded_spiece = self
                        .t5_engines
                        .get(&digest)
                        .unwrap()
                        .engine
                        .embedded_spiece()
                        .is_some();
                    let min_len = req
                        .get("min_length")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as usize)
                        .unwrap_or(if has_embedded_spiece { 512 } else { 256 });
                    let ids: Vec<u32> = if has_embedded_spiece {
                        let st = self.t5_engines.get(&digest).unwrap();
                        let (w, _) = st
                            .engine
                            .embedded_spiece()
                            .unwrap()
                            .tokenize_comfy(prompt, min_len);
                        w.into_iter().map(|(id, _)| id).collect()
                    } else {
                        let tok = self.ensure_t5_tokenizer()?;
                        let (w, _) = tok.tokenize_comfy(prompt, min_len)?;
                        w.into_iter().map(|(id, _)| id).collect()
                    };
                    let seq_len = ids.len();
                    let st = self.t5_engines.get_mut(&digest).unwrap();
                    st.engine.encode_ids(&ids, 1, seq_len)?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "hidden_states",
                    "comfy.CONDITIONING",
                    vec![out.batch_size, out.seq_len, out.hidden_size],
                    &out.hidden_states_f32,
                );
                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": kind,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "qwen3_vl" => {
                let freed = self.park_other_stages("qwen3_vl", &digest)?;
                let cache_hit = self.qwen3vl_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = Qwen3VlEncoder::load(&be, &canon)?;
                    self.qwen3vl_engines.insert(
                        digest.clone(),
                        CachedQwen3Vl {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                            prefixes: VecDeque::new(),
                        },
                    );
                } else if let Some(st) = self.qwen3vl_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }

                // Resolve token IDs + modality tags either from explicit payload tensors or prompt strings.
                let (ids, tags, prefix_split_opt): (Vec<i64>, Vec<i64>, Option<usize>) =
                    if let Some((_, p_ids)) = pview.optional_i64("token_ids")? {
                        let p_tags = pview
                            .optional_i64("modality_tags")?
                            .map(|(_, t)| t)
                            .unwrap_or_else(|| vec![0i64; p_ids.len()]);
                        let split = req
                            .get("prefix_token_len")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize);
                        (p_ids, p_tags, split)
                    } else if let Some(prefix_prompt) =
                        req.get("prefix_prompt").and_then(|v| v.as_str())
                    {
                        let suffix_prompt = req
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let full_prompt = format!("{prefix_prompt}{suffix_prompt}");
                        let tok = self.ensure_minimax_tokenizer()?;
                        let (p_ids_only, _) = tok.encode_t2va(prefix_prompt)?;
                        let (full_ids, full_tags) = tok.encode_t2va(&full_prompt)?;
                        // Exact common token prefix length between prefix-only and full prompt
                        let common = full_ids
                            .iter()
                            .zip(p_ids_only.iter())
                            .take_while(|(a, b)| a == b)
                            .count();
                        let split = if common > 0 && common < full_ids.len() {
                            Some(common)
                        } else {
                            None
                        };
                        (full_ids, full_tags, split)
                    } else {
                        let prompt = req
                            .get("prompt")
                            .and_then(|v| v.as_str())
                            .context("Qwen3-VL encode_text requires 'prompt' or 'token_ids'")?;
                        let tok = self.ensure_minimax_tokenizer()?;
                        let (full_ids, full_tags) = tok.encode_t2va(prompt)?;
                        let split = req
                            .get("prefix_token_len")
                            .and_then(|v| v.as_u64())
                            .map(|v| v as usize);
                        (full_ids, full_tags, split)
                    };

                let st = self.qwen3vl_engines.get_mut(&digest).unwrap();
                let d_model = st.engine.arch().hidden_size;
                let t_exec = Instant::now();
                let mut prefix_cache_hit = false;
                let mut prefix_cached_tokens = 0usize;

                let hidden_states = if let Some(split_at) =
                    prefix_split_opt.filter(|&k| k > 0 && k < ids.len())
                {
                    let pfx_ids = &ids[..split_at];
                    let pfx_tags = &tags[..split_at];
                    let sfx_ids = &ids[split_at..];
                    let sfx_tags = &tags[split_at..];
                    let h = hash_token_prefix(pfx_ids, pfx_tags);
                    prefix_cached_tokens = split_at;

                    if let Some(pos) = st.prefixes.iter().position(|e| {
                        e.key_hash == h && e.prefix_ids == pfx_ids && e.prefix_tags == pfx_tags
                    }) {
                        prefix_cache_hit = true;
                        let out = st
                            .engine
                            .encode_with_prefix(&st.prefixes[pos].cache, sfx_ids, sfx_tags)?;
                        out.hidden_states
                    } else {
                        let cache = st.engine.cache_prefix(pfx_ids, pfx_tags)?;
                        let out = st.engine.encode_with_prefix(&cache, sfx_ids, sfx_tags)?;
                        if st.prefixes.len() >= MAX_PREFIX_CACHE_ENTRIES {
                            st.prefixes.pop_front();
                        }
                        st.prefixes.push_back(PrefixKvEntry {
                            key_hash: h,
                            prefix_ids: pfx_ids.to_vec(),
                            prefix_tags: pfx_tags.to_vec(),
                            cache,
                        });
                        out.hidden_states
                    }
                } else {
                    st.engine.encode(&ids, &tags)?.hidden_states
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let seq_len = ids.len();
                resp_payload.push_f32(
                    "hidden_states",
                    "comfy.CONDITIONING",
                    vec![seq_len, d_model],
                    &hidden_states,
                );
                resp_payload.push_i64("token_ids", "comfy.CONDITIONING", vec![seq_len], &ids);
                resp_payload.push_i64(
                    "modality_tags",
                    "comfy.CONDITIONING",
                    vec![seq_len],
                    &tags,
                );

                Ok(json!({
                    "ok": true,
                    "op": "encode_text",
                    "kind": "qwen3_vl",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "prefix_cache_hit": prefix_cache_hit,
                    "prefix_cached_tokens": prefix_cached_tokens,
                    "seq_len": seq_len,
                    "hidden_size": d_model,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported encode_text kind '{other}'"),
        }
    }

    fn handle_encode_vision(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let freed = self.park_other_stages("vision", &digest)?;
        let cache_hit = self.vision_engines.contains_key(&digest);
        if !cache_hit {
            let eng = VisionEncoderEngine::load(&be, &canon)?;
            self.vision_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.vision_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

        let mut ipc_scope = CudaIpcScope::new(&be);
        let crop_center = req
            .get("crop_center")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let t_exec = Instant::now();
        let (arch_str, out) = if let Some((pv_shape, pv_f32)) =
            pview.optional_f32_or_ipc("pixel_values", Some((&be, &mut ipc_scope)))?
        {
            if pv_shape.len() != 4 || pv_shape[1] != 3 {
                bail!(
                    "encode_vision 'pixel_values' expected 4D [B, 3, H, W], got {:?}",
                    pv_shape
                );
            }
            let st = self.vision_engines.get_mut(&digest).unwrap();
            let arch = st.engine.arch().as_str();
            let res = st
                .engine
                .encode_preprocessed_nchw_f32(&pv_f32, pv_shape[0])?;
            (arch, res)
        } else {
            let (im_shape, im_f32) =
                pview.require_f32_or_ipc("image", Some((&be, &mut ipc_scope)))?;
            if im_shape.len() != 4 {
                bail!(
                    "encode_vision 'image' expected 4D [B, H, W, C] or [B, C, H, W], got {:?}",
                    im_shape
                );
            }
            let (nhwc, b_i, h_i, w_i, c_i) =
                if im_shape[1] <= 4 && im_shape[2] > 8 && im_shape[3] > 8 {
                    let (b, c, h, w) = (im_shape[0], im_shape[1], im_shape[2], im_shape[3]);
                    let hw = h * w;
                    let mut tr = vec![0.0f32; im_f32.len()];
                    for bi in 0..b {
                        for p in 0..hw {
                            for ci in 0..c {
                                tr[(bi * hw + p) * c + ci] = im_f32[(bi * c + ci) * hw + p];
                            }
                        }
                    }
                    (tr, b, h, w, c)
                } else {
                    (im_f32, im_shape[0], im_shape[1], im_shape[2], im_shape[3])
                };
            let st = self.vision_engines.get_mut(&digest).unwrap();
            let arch = st.engine.arch().as_str();
            let res = st
                .engine
                .encode_rgb_nhwc_f32(&nhwc, b_i, h_i, w_i, c_i, crop_center)?;
            (arch, res)
        };
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        drop(ipc_scope);

        let b = out.batch_size;
        let s = out.seq_len;
        let d = out.hidden_size;
        resp_payload.push_f32(
            "last_hidden_state",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, s, d],
            &out.last_hidden_state,
        );
        resp_payload.push_f32(
            "penultimate_hidden_states",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, s, d],
            &out.penultimate_hidden_states,
        );
        let emb_dim = out.image_embeds.len() / b.max(1);
        resp_payload.push_f32(
            "image_embeds",
            "comfy.CLIP_VISION_OUTPUT",
            vec![b, emb_dim],
            &out.image_embeds,
        );
        if let Some([ref low, ref mid, ref high]) = out.uso_hidden_states {
            resp_payload.push_f32("uso_low", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], low);
            resp_payload.push_f32("uso_mid", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], mid);
            resp_payload.push_f32("uso_high", "comfy.CLIP_VISION_OUTPUT", vec![b, s, d], high);
        }

        Ok(json!({
            "ok": true,
            "op": "encode_vision",
            "arch": arch_str,
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "batch_size": b,
            "seq_len": s,
            "hidden_size": d,
            "proj_dim": out.proj_dim,
            "has_uso_layers": out.uso_hidden_states.is_some(),
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_forward_diffusion(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .context("Missing 'kind' in forward_diffusion request")?;
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "unet" => {
                let freed = self.park_other_stages("unet", &digest)?;
                let cache_hit = self.unet_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = ConvUNetEngine::load(&be, &canon)?;
                    self.unet_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.unet_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("UNet 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                if ctx_shape.len() != 3 {
                    bail!("UNet 'context' expected 3D [B_ctx, S, D], got {:?}", ctx_shape);
                }
                let (_, ts) = pview.require_f32("timesteps")?;
                let y_opt = pview.optional_f32("y")?.map(|(_, v)| v);
                let t_exec = Instant::now();
                let st = self.unet_engines.get_mut(&digest).unwrap();
                let out = st.engine.forward_host_f32(
                    &x,
                    &ts,
                    &ctx,
                    ctx_shape[0],
                    ctx_shape[1],
                    y_opt.as_deref(),
                    x_shape[0],
                    x_shape[2],
                    x_shape[3],
                )?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "unet",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "qwen_image" => {
                let freed = self.park_other_stages("qwen_image", &digest)?;
                let cache_hit = self.qwen_image_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = QwenImageEngine::load(&be, &canon)?;
                    self.qwen_image_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.qwen_image_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("QwenImage 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let s_txt = if ctx_shape.len() == 3 {
                    ctx_shape[1]
                } else {
                    ctx_shape[0]
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let t_exec = Instant::now();
                let st = self.qwen_image_engines.get_mut(&digest).unwrap();
                let out = st.engine.forward_host_f32(
                    &x,
                    &ts,
                    &ctx,
                    s_txt,
                    x_shape[0],
                    x_shape[2],
                    x_shape[3],
                )?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "qwen_image",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "flux" => {
                let freed = self.park_other_stages("flux", &digest)?;
                let cache_hit = self.flux_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = FluxEngine::load(&be, &canon)?;
                    self.flux_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.flux_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("Flux 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let s_txt = if ctx_shape.len() == 3 {
                    ctx_shape[1]
                } else {
                    ctx_shape[0]
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let guidance = pview.optional_f32("guidance")?.map(|(_, g)| g);
                let y_opt = pview.optional_f32("y")?.map(|(_, y)| y);

                let stream = be.compute_stream();
                let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
                let ctx_bf16: Vec<bf16> = ctx.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
                let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
                x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
                ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
                let y_vmm = if let Some(ref y) = y_opt {
                    let y_bf16: Vec<bf16> = y.iter().map(|&v| bf16::from_f32(v)).collect();
                    let buf = VmmAllocation::alloc(&be, y_bf16.len() * 2)?;
                    buf.copy_from_host_async(0, bytemuck::cast_slice(&y_bf16), stream)?;
                    Some(buf)
                } else {
                    None
                };

                let t_exec = Instant::now();
                let st = self.flux_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.forward_device(
                        x_vmm.as_ptr(),
                        DType::BF16,
                        &ts,
                        ctx_vmm.as_ptr(),
                        s_txt,
                        y_vmm.as_ref().map(|b| b.as_ptr()).unwrap_or(std::ptr::null()),
                        guidance.as_deref(),
                        out_vmm.ptr_offset(0),
                        DType::F32,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let out = out_vmm.download_vec::<f32>(0, x.len())?;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "flux",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "nextdit" => {
                let freed = self.park_other_stages("nextdit", &digest)?;
                let cache_hit = self.nextdit_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = NextDiTEngine::load(&be, &canon)?;
                    self.nextdit_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.nextdit_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 4 {
                    bail!("NextDiT 'x' expected 4D [B, C, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let (b_ctx, s_cap) = if ctx_shape.len() == 3 {
                    (ctx_shape[0], ctx_shape[1])
                } else {
                    (1, ctx_shape[0])
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let stream = be.compute_stream();
                let x_bf16: Vec<bf16> = x.iter().map(|&v| bf16::from_f32(v)).collect();
                let ctx_bf16: Vec<bf16> = ctx.iter().map(|&v| bf16::from_f32(v)).collect();
                let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
                let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
                x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
                ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;

                let t_exec = Instant::now();
                let st = self.nextdit_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.forward_device(
                        x_vmm.as_ptr(),
                        x_shape[0],
                        x_shape[1],
                        x_shape[2],
                        x_shape[3],
                        DType::BF16,
                        &ts,
                        ctx_vmm.as_ptr(),
                        b_ctx,
                        s_cap,
                        out_vmm.ptr_offset(0),
                        DType::F32,
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let out = out_vmm.download_vec::<f32>(0, x.len())?;
                resp_payload.push_f32("output", "comfy.LATENT", x_shape, &out);
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "nextdit",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan" | "wan_vace" => {
                let freed = self.park_other_stages("wan", &digest)?;
                let cache_hit = self.wan_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanEngine::load(&be, &canon)?;
                    self.wan_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (x_shape, x) = pview.require_f32("x")?;
                if x_shape.len() != 5 {
                    bail!("Wan 'x' expected 5D [B, C, F, H, W], got {:?}", x_shape);
                }
                let (ctx_shape, ctx) = pview.require_f32("context")?;
                let (b_ctx, s_txt) = if ctx_shape.len() == 3 {
                    (ctx_shape[0], ctx_shape[1])
                } else {
                    (1, ctx_shape[0])
                };
                let (_, ts) = pview.require_f32("timesteps")?;
                let t_exec = Instant::now();
                let st = self.wan_engines.get_mut(&digest).unwrap();
                let out_c = st.engine.out_dim();
                let out = if let Some((_, vctx)) = pview.optional_f32("vace_context")? {
                    let vscale = pview
                        .optional_f32("vace_scale")?
                        .map(|(_, s)| s)
                        .unwrap_or_else(|| vec![1.0f32]);
                    st.engine.forward_vace_host_f32(
                        &x,
                        &ts,
                        &ctx,
                        b_ctx,
                        s_txt,
                        &vctx,
                        &vscale,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                        x_shape[4],
                    )?
                } else {
                    st.engine.forward_host_f32(
                        &x,
                        &ts,
                        &ctx,
                        b_ctx,
                        s_txt,
                        x_shape[0],
                        x_shape[2],
                        x_shape[3],
                        x_shape[4],
                    )?
                };
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "output",
                    "comfy.LATENT.video",
                    vec![x_shape[0], out_c, x_shape[2], x_shape[3], x_shape[4]],
                    &out,
                );
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": kind,
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_h3" => {
                // Multi-stream `comfy.LATENT.video` + `comfy.LATENT.audio` joint AV / Image DiT velocity evaluation!
                let freed = self.park_other_stages("minimax_h3", &digest)?;
                let attn_cfg = AttentionConfig {
                    dense: DenseAttentionKind::FlashBf16,
                    sol_sparse: None,
                };
                let (v_shape, video_x) = if let Some((d, b)) = pview.find_by_stream("comfy.LATENT.video") {
                    (d.shape.clone(), decode_bytes_to_f32(d, b)?)
                } else {
                    pview.require_f32("video")?
                };
                if v_shape.len() != 4 || v_shape[0] != 24 {
                    bail!(
                        "MiniMax-H3 video stream expected 4D [24, vid_t, lat_h, lat_w], got {:?}",
                        v_shape
                    );
                }
                let (vid_t, lat_h, lat_w) = (v_shape[1], v_shape[2], v_shape[3]);
                let (a_shape, audio_x) = if let Some((d, b)) = pview.find_by_stream("comfy.LATENT.audio") {
                    (d.shape.clone(), decode_bytes_to_f32(d, b)?)
                } else if let Some(pair) = pview.optional_f32("audio")? {
                    pair
                } else {
                    (vec![32, 2, 0], Vec::new())
                };
                if !audio_x.is_empty() && (a_shape.len() != 3 || a_shape[0] != 32 || a_shape[1] != 2) {
                    bail!(
                        "MiniMax-H3 audio stream expected 3D [32, 2, aud_t], got {:?}",
                        a_shape
                    );
                }
                let aud_t = if a_shape.len() == 3 { a_shape[2] } else { 0 };
                let (qh_shape, qwen_hidden) = pview.require_f32("qwen_hidden")?;
                let text_len = qh_shape[0];
                let tags = pview
                    .optional_i64("modality_tags")?
                    .map(|(_, t)| t)
                    .unwrap_or_else(|| vec![0i64; text_len]);
                let sigma = req
                    .get("sigma")
                    .and_then(|v| v.as_f64())
                    .unwrap_or(0.5) as f32;

                let has_ctrl_req = req
                    .get("control_slots")
                    .and_then(|v| v.as_array())
                    .map(|a| !a.is_empty())
                    .unwrap_or(false);
                let h3_headroom = if has_ctrl_req {
                    (2816 << 20).min(self.budget_bytes / 4)
                } else {
                    DEFAULT_HEADROOM_BYTES
                };
                let cache_hit = self.h3_engines.contains_key(&digest);
                if !cache_hit {
                    let est_s = text_len + vid_t * (lat_h / 2).max(1) * (lat_w / 2).max(1) + aud_t + 256;
                    let eng = MiniMaxH3Model::load(
                        &be,
                        &canon,
                        None,
                        1.0,
                        est_s.max(1024),
                        (vid_t * lat_h * lat_w).max(aud_t * 2).max(1024),
                        4,
                        &attn_cfg,
                        None,
                        h3_headroom,
                    )?;
                    self.h3_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.h3_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(h3_headroom)?;
                    }
                }

                let t_exec = Instant::now();
                let mut h3_tables: Vec<ControlScheduleDeviceTable> = Vec::new();
                if let Some(cs_val) = req.get("control_slots") {
                    let mut ipc_scope = CudaIpcScope::new(&be);
                    let parsed_slots =
                        parse_control_slots_from_request(cs_val, pview, &be, &mut ipc_scope)?;
                    let is_uncond = req
                        .get("is_uncond")
                        .and_then(|v| v.as_bool())
                        .unwrap_or(false);
                    let max_sigma = req
                        .get("max_sigma")
                        .and_then(|v| v.as_f64())
                        .map(|v| v as f32)
                        .unwrap_or(1.0);
                    let percent = req
                        .get("step_percent")
                        .and_then(|v| v.as_f64())
                        .map(|v| (v as f32).clamp(0.0, 1.0))
                        .unwrap_or_else(|| (1.0 - sigma / max_sigma.max(1.0)).clamp(0.0, 1.0));

                    for spec in parsed_slots {
                        let ckpt_p = spec
                            .ckpt_path
                            .as_ref()
                            .context("MiniMax-H3 Fun control_slot requires 'ckpt_path'")?;
                        let hint = spec
                            .hint_f32
                            .as_ref()
                            .context("MiniMax-H3 Fun control_slot requires 'hint' tensor")?;
                        let (c_canon, c_dig) = compute_asset_digest(ckpt_p)?;
                        if !self.h3_fun_control_engines.contains_key(&c_dig) {
                            let avail = be
                                .vram_budget_bytes()
                                .saturating_sub(be.allocated_vram_bytes());
                            let mut parked_h3_for_ctrl = false;
                            if avail < (2688 << 20) {
                                if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                    if !hst.engine.is_parked() {
                                        hst.engine.park_to_host()?;
                                        parked_h3_for_ctrl = true;
                                    }
                                }
                            }
                            let fc_eng = MiniMaxH3FunControlEngine::load(&be, &c_canon)?;
                            self.h3_fun_control_engines.insert(
                                c_dig.clone(),
                                CachedStage {
                                    path: c_canon,
                                    digest: c_dig.clone(),
                                    engine: fc_eng,
                                },
                            );
                            if parked_h3_for_ctrl {
                                if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                    hst.engine.resume_on_gpu(512 << 20)?;
                                }
                            }
                        } else if let Some(cst) = self.h3_fun_control_engines.get_mut(&c_dig) {
                            if cst.engine.is_parked() {
                                let avail = be
                                    .vram_budget_bytes()
                                    .saturating_sub(be.allocated_vram_bytes());
                                let mut parked_h3_for_ctrl = false;
                                if avail < (2688 << 20) {
                                    if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                        if !hst.engine.is_parked() {
                                            hst.engine.park_to_host()?;
                                            parked_h3_for_ctrl = true;
                                        }
                                    }
                                }
                                cst.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                                if parked_h3_for_ctrl {
                                    if let Some(hst) = self.h3_engines.get_mut(&digest) {
                                        hst.engine.resume_on_gpu(512 << 20)?;
                                    }
                                }
                            }
                        }
                        let c_in = match spec.hint_shape.as_slice() {
                            &[c, _, _, _] => c,
                            &[1, c, _, _, _] => c,
                            other => bail!(
                                "MiniMax-H3 Fun control 'hint' expected [C, T, H, W] or [1, C, T, H, W], got {:?}",
                                other
                            ),
                        };
                        let cst = self.h3_fun_control_engines.get_mut(&c_dig).unwrap();
                        let nb = cst.engine.num_blocks().max(1);
                        let t_idx: Vec<usize> = (0..vid_t.max(1)).collect();
                        let (lf2, bw, active) = if is_uncond {
                            let (lf, bw, _) = spec.envelope.evaluate_step_grid(
                                percent,
                                2,
                                vid_t.max(1),
                                &t_idx,
                                nb,
                                None,
                            );
                            let sf = vid_t.max(1);
                            let uc = lf[sf..2 * sf].to_vec();
                            let nz = uc.iter().any(|&v| v.abs() > 1e-8)
                                && bw.iter().any(|&v| v.abs() > 1e-8);
                            (uc, bw, nz)
                        } else {
                            spec.envelope.evaluate_step_grid(
                                percent,
                                1,
                                vid_t.max(1),
                                &t_idx,
                                nb,
                                None,
                            )
                        };
                        if active {
                            cst.engine.prepare_control_latent_host_f32(
                                hint,
                                c_in,
                                vid_t,
                                lat_h,
                                lat_w,
                            )?;
                            cst.engine.set_active_lane_idx(0);
                            let mut tbl = ControlScheduleDeviceTable::new(&be, 64 << 10)?;
                            tbl.set_host_b_lanes(1);
                            tbl.upload(&lf2, &bw, spec.envelope.weight_mask.as_ref())?;
                            h3_tables.push(tbl);
                        }
                    }
                }

                let st = self.h3_engines.get_mut(&digest).unwrap();
                st.engine.clear_control_hooks();
                if !h3_tables.is_empty() {
                    let mut hooks: Vec<*mut dyn MiniMaxH3ControlHook> = Vec::new();
                    let mut ti = 0usize;
                    if let Some(cs_val) = req.get("control_slots").and_then(|v| v.as_array()) {
                        for item in cs_val {
                            if let Some(cp) = item.get("ckpt_path").and_then(|v| v.as_str()) {
                                let (_, c_dig) = compute_asset_digest(Path::new(cp))?;
                                if let Some(cst) = self.h3_fun_control_engines.get_mut(&c_dig) {
                                    if ti < h3_tables.len() {
                                        unsafe {
                                            cst.engine.set_schedule_table(
                                                &h3_tables[ti] as *const ControlScheduleDeviceTable,
                                            );
                                        }
                                        hooks.push(&mut cst.engine as *mut dyn MiniMaxH3ControlHook);
                                        ti += 1;
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        st.engine.set_control_hooks(hooks);
                    }
                }

                let qwen_fp = {
                    let mut h = 0xcbf29ce484222325u64 ^ (qwen_hidden.len() as u64);
                    for &v in &qwen_hidden {
                        for b in v.to_bits().to_le_bytes() {
                            h ^= b as u64;
                            h = h.wrapping_mul(0x100000001b3);
                        }
                    }
                    h
                };
                let cache_key = (digest.clone(), qwen_fp);
                let refined_bf16 = if let Some(cached) = self.h3_refined_text_cache.get(&cache_key) {
                    cached.clone()
                } else {
                    let r = st.engine.refine_text_embeds_park_aware(&qwen_hidden, text_len)?;
                    if self.h3_refined_text_cache.len() >= 16 {
                        self.h3_refined_text_cache.clear();
                    }
                    self.h3_refined_text_cache.insert(cache_key, r.clone());
                    r
                };
                let st = self.h3_engines.get_mut(&digest).unwrap();
                let cond = H3Conditioning::default();
                let fwd_res = st.engine.forward_raw_velocity(
                    &refined_bf16,
                    &tags,
                    &video_x,
                    &audio_x,
                    vid_t,
                    lat_h,
                    lat_w,
                    aud_t,
                    sigma,
                    &cond,
                    &attn_cfg,
                );
                st.engine.clear_control_hooks();
                drop(h3_tables);
                let (vel_v, vel_a) = fwd_res?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32("velocity_video", "comfy.LATENT.video", v_shape, &vel_v);
                if aud_t > 0 && !vel_a.is_empty() {
                    resp_payload.push_f32(
                        "velocity_audio",
                        "comfy.LATENT.audio",
                        vec![32, 2, aud_t],
                        &vel_a,
                    );
                }
                Ok(json!({
                    "ok": true,
                    "op": "forward_diffusion",
                    "kind": "minimax_h3",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "is_image_model": st.engine.is_image_model(),
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "auto" | "unified" => {
                self.handle_diffusion_step(req, pview, resp_payload, t_req)
            }
            other => bail!("Unsupported forward_diffusion kind '{other}'"),
        }
    }

    /// Model-agnostic single-step diffusion / flow-matching evaluator (`op = "diffusion_step"`).
    ///
    /// Auto-detects any supported checkpoint family (`Flux.1`, `Flux.2`, `Chroma`, `NextDiT`,
    /// `Qwen-Image`, `Wan 2.1/2.2/VACE`, `ConvUNet`) and quantization/archive format (`.safetensors`,
    /// `.ckpt`, `.pt`, `.pth`, `.gguf`, `BF16`, `FP16`, `FP8`, `FP8+SVD`, `MXFP8`, `NVFP4`, `INT8`,
    /// `GGUF Q4/Q5/Q6/Q8`, and heterogeneous `MixedSiblings`), with zero-copy `CUDA IPC` support
    /// on both input `x` and preallocated `"ipc_output"`!
    fn handle_diffusion_step(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let (cache_hit, freed) = self.ensure_unified_diffusion_loaded(&canon, &digest)?;

        let mut ipc_scope = CudaIpcScope::new(&be);
        let mut cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_step")?;
        if req
            .get("is_uncond")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            cond.is_uncond_lane = true;
        }

        let x_desc = pview
            .find_desc("x")
            .context("Missing required 'x' latent tensor in diffusion_step")?;
        let input_was_5d = x_desc.shape.len() == 5;
        let shape = DiffusionTensorShape::from_dims(&x_desc.shape)?;

        let explicit_ts: Option<Vec<f32>> = if let Some((_, ts_vec)) =
            pview.optional_f32_or_ipc("timesteps", Some((&be, &mut ipc_scope)))?
        {
            Some(ts_vec)
        } else if let Some(arr) = req.get("timesteps").and_then(|v| v.as_array()) {
            let mut v = Vec::with_capacity(arr.len());
            for item in arr {
                v.push(
                    item.as_f64()
                        .context("Non-numeric entry in header 'timesteps'")?
                        as f32,
                );
            }
            Some(v)
        } else {
            None
        };

        let tile_off = (
            req.get("tile_y_patch_offset")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
            req.get("tile_x_patch_offset")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.0) as f32,
        );
        let full_hw = match (
            req.get("full_latent_h").and_then(|v| v.as_u64()),
            req.get("full_latent_w").and_then(|v| v.as_u64()),
        ) {
            (Some(fh), Some(fw)) => Some((fh as usize, fw as usize)),
            _ => None,
        };

        let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
        if req
            .get("clear_adapter_hooks")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            st.engine.clear_adapter_hooks();
        }
        if let Some(hooks_val) = req.get("adapter_hooks") {
            let hooks = parse_adapter_hooks_json(hooks_val)?;
            if hooks.is_empty() {
                st.engine.clear_adapter_hooks();
            } else {
                st.engine.attach_adapter_hooks(hooks)?;
            }
        }
        if let Some(wl_val) = req.get("window_layers") {
            let layers = parse_window_layers_json(wl_val)?;
            if layers.is_empty() {
                st.engine.clear_window_plan();
            } else {
                st.engine.set_window_plan_layers(layers);
            }
        }
        if req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
        {
            st.engine.clear_control_slots();
        }
        if let Some(cs_val) = req.get("control_slots") {
            let slots = parse_control_slots_from_request(cs_val, pview, &be, &mut ipc_scope)?;
            if slots.is_empty() {
                st.engine.clear_control_slots();
            } else {
                st.engine.attach_control_slots(slots)?;
            }
        }

        let family = st.engine.family_kind();
        let out_c = st.engine.out_channels();
        let out_shape = DiffusionTensorShape { c: out_c, ..shape };
        let out_elems = out_shape.numel();

        let sigma_opt = req.get("sigma").and_then(|v| v.as_f64()).map(|v| v as f32);
        let max_sigma = req
            .get("max_sigma")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32)
            .or(sigma_opt)
            .unwrap_or(1.0);
        let step_percent_opt = req
            .get("step_percent")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);
        let total_frames_opt = req
            .get("total_frames")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);
        if let Some(sig) = sigma_opt {
            let _ = st
                .engine
                .update_hook_step_scales(sig, max_sigma, shape.b.max(1), None)?;
        }
        st.engine.update_control_step(
            sigma_opt.unwrap_or(1.0),
            max_sigma,
            step_percent_opt,
            total_frames_opt.or(Some(shape.f.max(1))),
            None,
            (0.0, 1.0),
            (0.0, 1.0),
        )?;

        let (timesteps, unet_cin_scale): (Vec<f32>, Option<f32>) = if let Some(ts) = explicit_ts {
            (ts, None)
        } else {
            let sig = sigma_opt.unwrap_or(1.0);
            match family {
                DiffusionFamilyKind::ConvUNet => {
                    let t = dinkster_models::unified::discrete_eps_sigma_to_timestep(sig);
                    let c_in = 1.0f32 / (sig * sig + 1.0).sqrt();
                    (vec![t; (shape.b * shape.f).max(1)], Some(c_in))
                }
                DiffusionFamilyKind::Wan => {
                    let t = if sig <= 1.0001 { sig * 1000.0 } else { sig };
                    (vec![t; shape.b.max(1)], None)
                }
                _ => (vec![sig; shape.b.max(1)], None),
            }
        };

        let mut tmp_in_vmm: Option<VmmAllocation> = None;
        let mut zero_copy_in = false;
        let (x_ptr, x_dtype) = if x_desc.cuda_ipc_handle_hex.is_some() && unet_cin_scale.is_none() {
            let hex = x_desc.cuda_ipc_handle_hex.as_ref().unwrap();
            let ptr = ipc_scope.open_hex_offset_ptr(hex, x_desc.ipc_offset_bytes)?;
            zero_copy_in = true;
            (ptr as *const std::ffi::c_void, wire_dtype_to_hal(&x_desc.dtype)?)
        } else {
            let (_, mut x_f32) = pview.require_f32_or_ipc("x", Some((&be, &mut ipc_scope)))?;
            if let Some(c_in) = unet_cin_scale {
                for v in &mut x_f32 {
                    *v *= c_in;
                }
            }
            let vmm = VmmAllocation::alloc(&be, (x_f32.len() * 4).max(256))?;
            vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_f32), be.compute_stream())?;
            let ptr = vmm.as_ptr();
            tmp_in_vmm = Some(vmm);
            (ptr, DType::F32)
        };

        let ipc_out_desc = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some());
        let mut zero_copy_out = false;
        let t_exec = Instant::now();
        if let Some(odesc) = ipc_out_desc {
            let expected_out: usize = odesc.shape.iter().copied().product();
            if expected_out != out_elems {
                bail!(
                    "ipc_output shape {:?} ({expected_out} elems) != model output shape {:?} ({out_elems} elems)",
                    odesc.shape,
                    out_shape.to_vec_dims(!input_was_5d)
                );
            }
            let out_dtype = wire_dtype_to_hal(&odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                st.engine.forward_raw_device(
                    x_ptr,
                    x_dtype,
                    shape,
                    &timesteps,
                    &cond,
                    tile_off,
                    full_hw,
                    out_ptr,
                    out_dtype,
                )?;
            }
            be.sync_compute()?;
            zero_copy_out = true;
        } else {
            let out_vmm = VmmAllocation::alloc(&be, (out_elems * 4).max(256))?;
            unsafe {
                st.engine.forward_raw_device(
                    x_ptr,
                    x_dtype,
                    shape,
                    &timesteps,
                    &cond,
                    tile_off,
                    full_hw,
                    out_vmm.ptr_offset(0),
                    DType::F32,
                )?;
            }
            be.sync_compute()?;
            let out_f32 = out_vmm.download_vec::<f32>(0, out_elems)?;
            let stream_tag = if family.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "output",
                stream_tag,
                out_shape.to_vec_dims(!input_was_5d),
                &out_f32,
            );
        }
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
        let unique_ipc = ipc_scope.unique_open_handles();
        drop(tmp_in_vmm);
        drop(ipc_scope);

        Ok(json!({
            "ok": true,
            "op": "diffusion_step",
            "family": family.as_str(),
            "asset_digest": digest,
            "engine_cache_hit": cache_hit,
            "zero_copy_cuda_ipc_in": zero_copy_in,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "unique_ipc_handles_opened": unique_ipc,
            "output_shape": out_shape.to_vec_dims(!input_was_5d),
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    /// Model-agnostic multi-step sampling (`op = "diffusion_sample"`) across 1 GPU (`CFGGuider`)
    /// or `2..=8` GPUs (`UniversalMultiGpuEngine` / `DaemonCluster` gang scheduler in `auto`, `guidance`, or `window` mode).
    fn handle_diffusion_sample(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        self.handle_diffusion_sample_with_hooks(req, pview, resp_payload, t_req, None, None)
    }

    fn handle_diffusion_sample_with_hooks(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
        cancel_flag: Option<&AtomicBool>,
        progress_cb: Option<&(dyn Fn(SamplerProgressEvent) -> Result<()> + Send + Sync)>,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;
        let mut ipc_scope = CudaIpcScope::new(&be);

        let pos_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_sample")?;
        let neg_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be,
            &mut ipc_scope,
            "neg_context",
            "neg_pooled",
        )?;

        let x_name = if pview.find_desc("x").is_some() {
            "x"
        } else {
            "latent"
        };
        let (x_dims, init_x) = pview.require_f32_or_ipc(x_name, Some((&be, &mut ipc_scope)))?;
        let input_was_5d = x_dims.len() == 5;
        let shape = DiffusionTensorShape::from_dims(&x_dims)?;

        let (aud_shape_opt, init_aud) = if pview.find_desc("audio_x").is_some() {
            let (sh, vec) = pview.require_f32_or_ipc("audio_x", Some((&be, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else if pview.find_desc("audio_latent").is_some() {
            let (sh, vec) =
                pview.require_f32_or_ipc("audio_latent", Some((&be, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else {
            (None, Vec::new())
        };
        let aud_t = parse_secondary_aud_t(req, aud_shape_opt.as_deref());

        let sigmas = resolve_request_sigmas(req, pview, &be, &mut ipc_scope)?;
        let sampler_str = req
            .get("sampler")
            .and_then(|v| v.as_str())
            .unwrap_or("euler");
        let sampler = parse_sampler_kind_str(sampler_str)?;
        let cfg_scale = req
            .get("cfg")
            .or_else(|| req.get("cfg_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let window_layers = if let Some(wl) = req.get("window_layers") {
            parse_window_layers_json(wl)?
        } else {
            Vec::new()
        };

        let sde_opt = parse_request_sde_options(req, sampler_str);
        let dm_opt = pview
            .optional_f32_or_ipc("denoise_mask", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let adm_opt = pview
            .optional_f32_or_ipc("audio_denoise_mask", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let orig_clean_opt = pview
            .optional_f32_or_ipc("orig_clean_latent", Some((&be, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let diff_softness = req
            .get("differential_diffusion_softness")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let parsed_control_slots = if let Some(cs_val) = req.get("control_slots") {
            Some(parse_control_slots_from_request(
                cs_val,
                pview,
                &be,
                &mut ipc_scope,
            )?)
        } else {
            None
        };
        let clear_cs = req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let persist_attachments = req
            .get("persist_attachments")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let had_req_hooks = req.get("adapter_hooks").is_some();
        let had_req_slots = parsed_control_slots.is_some();

        let t_exec = Instant::now();
        let (hit, freed) = self.ensure_unified_diffusion_loaded(&canon, &digest)?;
        let st = self.unified_diffusion_engines.get_mut(&digest).unwrap();
        if let Some(hooks_val) = req.get("adapter_hooks") {
            let hooks = parse_adapter_hooks_json(hooks_val)?;
            if hooks.is_empty() {
                st.engine.clear_adapter_hooks();
            } else {
                st.engine.attach_adapter_hooks(hooks)?;
            }
        }
        if clear_cs {
            st.engine.clear_control_slots();
        }
        if let Some(slots) = parsed_control_slots {
            if slots.is_empty() {
                st.engine.clear_control_slots();
            } else {
                st.engine.attach_control_slots(slots)?;
            }
        }
        let fam = st.engine.family_kind();
        let oc = st.engine.out_channels();
        let diff_cfg = (diff_softness.is_some() || orig_clean_opt.is_some()).then(|| {
            DifferentialDiffusionConfig {
                softness: diff_softness.unwrap_or(0.0),
                orig_clean_primary: orig_clean_opt.as_deref(),
                orig_clean_secondary: None,
            }
        });
        let guider = CFGGuider {
            cfg_scale,
            sampler,
            denoise_mask: dm_opt.as_deref(),
            secondary_denoise_mask: adm_opt.as_deref(),
            sde: sde_opt,
            differential_diffusion: diff_cfg,
            cancel_flag,
            progress_cb,
            ..Default::default()
        };
        let sample_outcome = sample_diffusion_model_dual_f32(
            st.engine.as_mut(),
            &guider,
            init_x,
            init_aud,
            shape,
            aud_t,
            &sigmas,
            &pos_cond,
            neg_cond.as_ref(),
            &window_layers,
        );
        if !persist_attachments {
            if had_req_hooks {
                st.engine.clear_adapter_hooks();
            }
            if had_req_slots {
                st.engine.clear_control_slots();
            }
        }
        let sample_res = sample_outcome?;
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        let out_shape = DiffusionTensorShape { c: oc, ..shape };
        let out_dims = out_shape.to_vec_dims(!input_was_5d);
        let mut zero_copy_out = false;
        if let Some(odesc) = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some())
        {
            let raw_out = encode_f32_to_wire_bytes(&sample_res.final_video_latent, &odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                be.h2d_copy_sync(out_ptr, &raw_out)?;
            }
            zero_copy_out = true;
        } else {
            let stream_tag = if fam.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "latent",
                stream_tag,
                out_dims.clone(),
                &sample_res.final_video_latent,
            );
        }
        if !sample_res.final_audio_latent.is_empty() {
            let out_aud_shape = aud_shape_opt.unwrap_or_else(|| {
                if fam == DiffusionFamilyKind::MiniMaxH3 {
                    vec![1, 32, 2, aud_t.max(1)]
                } else {
                    vec![1, 8, aud_t.max(1), 16]
                }
            });
            resp_payload.push_f32(
                "audio_latent",
                "comfy.LATENT.audio",
                out_aud_shape,
                &sample_res.final_audio_latent,
            );
        }
        drop(ipc_scope);

        Ok(json!({
            "ok": true,
            "op": "diffusion_sample",
            "family": fam.as_str(),
            "asset_digest": digest,
            "device_ordinal": self.device_ordinal,
            "devices_used": [self.device_ordinal],
            "num_gpus": 1,
            "steps": sigmas.len().saturating_sub(1),
            "engine_cache_hit": hit,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "output_shape": out_dims,
            "parked_other_bytes": freed,
            "allocated_vmm_bytes": be.allocated_vram_bytes(),
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }

    fn handle_vae_decode(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("vae_2d");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "vae_2d" => {
                let freed = self.park_other_stages("vae_2d", &digest)?;
                let cache_hit = self.vae2d_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = AutoencoderKlEngine::load(&be, &canon)?;
                    self.vae2d_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                if z_shape.len() != 4 {
                    bail!("vae_2d 'latent' expected 4D [N, C, H, W], got {:?}", z_shape);
                }
                let t_exec = Instant::now();
                let st = self.vae2d_engines.get_mut(&digest).unwrap();
                let out_c = st.engine.out_channels();
                let rgb = st
                    .engine
                    .decode_nchw_f32(&z, z_shape[0], z_shape[2], z_shape[3])?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "rgb",
                    "comfy.IMAGE",
                    vec![z_shape[0], out_c, z_shape[2] * 8, z_shape[3] * 8],
                    &rgb,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "vae_2d",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan_vae" => {
                let freed = self.park_other_stages("wan_vae", &digest)?;
                let cache_hit = self.wan_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanVaeEngine::load(&be, &canon)?;
                    self.wan_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (z_shape, z) = pview.require_f32("latent")?;
                if z_shape.len() != 5 {
                    bail!(
                        "wan_vae 'latent' expected 5D [B, z_dim, T_lat, H_lat, W_lat], got {:?}",
                        z_shape
                    );
                }
                let (b, _, t_lat, h_lat, w_lat) =
                    (z_shape[0], z_shape[1], z_shape[2], z_shape[3], z_shape[4]);
                let patch_sz = self.wan_vae_engines.get(&digest).unwrap().engine.patch_size();
                let t_vid = 1 + 4 * t_lat.saturating_sub(1);
                let h_vid = h_lat * 8 * patch_sz;
                let w_vid = w_lat * 8 * patch_sz;
                let out_elems = b * 3 * t_vid * h_vid * w_vid;

                let stream = be.compute_stream();
                let z_bf16: Vec<bf16> = z.iter().map(|&v| bf16::from_f32(v)).collect();
                let z_vmm = VmmAllocation::alloc(&be, z_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, out_elems * 4)?;
                z_vmm.copy_from_host_async(0, bytemuck::cast_slice(&z_bf16), stream)?;

                let t_exec = Instant::now();
                let st = self.wan_vae_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.decode_device(
                        z_vmm.as_ptr(),
                        DType::BF16,
                        out_vmm.ptr_offset(0),
                        DType::F32,
                        b,
                        t_lat,
                        h_lat,
                        w_lat,
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let vid = out_vmm.download_vec::<f32>(0, out_elems)?;
                resp_payload.push_f32(
                    "video",
                    "comfy.IMAGE",
                    vec![b, 3, t_vid, h_vid, w_vid],
                    &vid,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "wan_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "minimax_image_vae" => {
                let freed = self.park_all()?;
                let (z_shape, z) = pview.require_f32("latent")?;
                let (lat_h, lat_w) = match z_shape.as_slice() {
                    [_, h, w] => (*h, *w),
                    [_, _, h, w] => (*h, *w),
                    other => bail!(
                        "minimax_image_vae 'latent' expected 3D [C,H,W] or 4D [1,C,H,W], got {:?}",
                        other
                    ),
                };
                let t_exec = Instant::now();
                let dec = decode_minimax_image_vae(&be, &canon, &z, lat_h, lat_w)?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "rgb",
                    "comfy.IMAGE",
                    dec.shape.to_vec(),
                    &dec.frames,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_decode",
                    "kind": "minimax_image_vae",
                    "asset_digest": digest,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported vae_decode kind '{other}'"),
        }
    }

    fn handle_vae_encode(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let kind = req
            .get("kind")
            .and_then(|v| v.as_str())
            .unwrap_or("vae_2d");
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let be = self.ensure_backend()?;

        match kind {
            "vae_2d" => {
                let freed = self.park_other_stages("vae_2d", &digest)?;
                let cache_hit = self.vae2d_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = AutoencoderKlEngine::load(&be, &canon)?;
                    self.vae2d_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (img_shape, img) = pview.require_f32("image")?;
                if img_shape.len() != 4 {
                    bail!("vae_2d 'image' expected 4D [N, 3, H, W], got {:?}", img_shape);
                }
                let t_exec = Instant::now();
                let st = self.vae2d_engines.get_mut(&digest).unwrap();
                let z_c = st.engine.z_channels();
                let lat = st
                    .engine
                    .encode_nchw_f32(&img, img_shape[0], img_shape[2], img_shape[3])?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT",
                    vec![img_shape[0], z_c, img_shape[2] / 8, img_shape[3] / 8],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "vae_2d",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            "wan_vae" => {
                let freed = self.park_other_stages("wan_vae", &digest)?;
                let cache_hit = self.wan_vae_engines.contains_key(&digest);
                if !cache_hit {
                    let eng = WanVaeEngine::load(&be, &canon)?;
                    self.wan_vae_engines.insert(
                        digest.clone(),
                        CachedStage {
                            path: canon.clone(),
                            digest: digest.clone(),
                            engine: eng,
                        },
                    );
                } else if let Some(st) = self.wan_vae_engines.get_mut(&digest) {
                    if st.engine.is_parked() {
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                    }
                }
                let (vid_shape, vid) = pview.require_f32("video")?;
                if vid_shape.len() != 5 {
                    bail!(
                        "wan_vae 'video' expected 5D [B, 3, T_vid, H_vid, W_vid], got {:?}",
                        vid_shape
                    );
                }
                let (b, _, t_vid, h_vid, w_vid) = (
                    vid_shape[0],
                    vid_shape[1],
                    vid_shape[2],
                    vid_shape[3],
                    vid_shape[4],
                );
                let (z_dim, patch_sz) = {
                    let e = &self.wan_vae_engines.get(&digest).unwrap().engine;
                    (e.z_dim(), e.patch_size())
                };
                let t_lat = 1 + (t_vid.saturating_sub(1)) / 4;
                let h_lat = h_vid / (8 * patch_sz);
                let w_lat = w_vid / (8 * patch_sz);
                let out_elems = b * z_dim * t_lat * h_lat * w_lat;

                let stream = be.compute_stream();
                let vid_bf16: Vec<bf16> = vid.iter().map(|&v| bf16::from_f32(v)).collect();
                let vid_vmm = VmmAllocation::alloc(&be, vid_bf16.len() * 2)?;
                let out_vmm = VmmAllocation::alloc(&be, out_elems * 4)?;
                vid_vmm.copy_from_host_async(0, bytemuck::cast_slice(&vid_bf16), stream)?;

                let t_exec = Instant::now();
                let st = self.wan_vae_engines.get_mut(&digest).unwrap();
                unsafe {
                    st.engine.encode_device(
                        vid_vmm.as_ptr(),
                        DType::BF16,
                        out_vmm.ptr_offset(0),
                        DType::F32,
                        b,
                        t_vid,
                        h_vid,
                        w_vid,
                    )?;
                }
                be.sync_compute()?;
                let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;
                let lat = out_vmm.download_vec::<f32>(0, out_elems)?;
                resp_payload.push_f32(
                    "latent",
                    "comfy.LATENT.video",
                    vec![b, z_dim, t_lat, h_lat, w_lat],
                    &lat,
                );
                Ok(json!({
                    "ok": true,
                    "op": "vae_encode",
                    "kind": "wan_vae",
                    "asset_digest": digest,
                    "engine_cache_hit": cache_hit,
                    "parked_other_bytes": freed,
                    "allocated_vmm_bytes": be.allocated_vram_bytes(),
                    "exec_ms": exec_ms,
                    "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                }))
            }
            other => bail!("Unsupported vae_encode kind '{other}'"),
        }
    }

    fn handle_pipeline_prompt_to_image(
        &mut self,
        req: &Value,
        _pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
    ) -> Result<Value> {
        let (canon, digest) = Self::resolve_ckpt(req, "ckpt_path")?;
        let prompt = req
            .get("prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("A cinematic wide shot of an astronaut walking through a glowing neon forest at night.");
        let neg_prompt = req
            .get("negative_prompt")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let width = req.get("width").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let height = req.get("height").and_then(|v| v.as_u64()).unwrap_or(512) as usize;
        let steps = req.get("steps").and_then(|v| v.as_u64()).unwrap_or(4).max(1) as usize;
        let cfg = req.get("cfg").and_then(|v| v.as_f64()).unwrap_or(7.5) as f32;
        let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
        let park_on_finish = req
            .get("park_on_finish")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let lat_h = (height / 8).max(8);
        let lat_w = (width / 8).max(8);
        let be = self.ensure_backend()?;
        let _ = self.ensure_clip_tokenizer()?;

        // Stage 1: CLIP TextEncoder (park all other stages first!)
        self.force_park_other_stages("clip", &digest)?;
        if !self.clip_engines.contains_key(&digest) {
            let eng = ClipTextEngine::load(&be, &canon)?;
            self.clip_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.clip_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_te = Instant::now();
        let vmm_during_te = self.model_vmm_bytes();
        let (cond, uncond) = {
            let tok = self.clip_tok.as_ref().unwrap();
            let st = self.clip_engines.get_mut(&digest).unwrap();
            let c = st.engine.encode_prompt(tok, prompt, true)?;
            let u = st.engine.encode_prompt(tok, neg_prompt, true)?;
            (c, u)
        };
        let te_ms = t_te.elapsed().as_secs_f64() * 1000.0;
        self.park_all()?;
        let vmm_between_stages = self.model_vmm_bytes();

        // Stage 2: ConvUNet Euler CFG Denoising
        if !self.unet_engines.contains_key(&digest) {
            let eng = ConvUNetEngine::load(&be, &canon)?;
            self.unet_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.unet_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_unet = Instant::now();
        let vmm_during_unet = self.model_vmm_bytes();
        let lat_elems = 4 * lat_h * lat_w;
        let sigma_max = 14.6146f32;
        let mut lat = vec![0.0f32; lat_elems];
        let mut rng = seed.wrapping_add(0x9e3779b97f4a7c15);
        for v in &mut lat {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            let u = ((rng.wrapping_mul(0x2545F4914F6CDD1D) >> 40) as f32) / ((1u32 << 24) as f32);
            *v = (u * 2.0 - 1.0) * sigma_max;
        }
        let s_txt = cond.seq_len.min(uncond.seq_len);
        let d_txt = cond.hidden_size;
        let mut cat_ctx = Vec::with_capacity(2 * s_txt * d_txt);
        cat_ctx.extend_from_slice(&uncond.final_hidden_f32[..s_txt * d_txt]);
        cat_ctx.extend_from_slice(&cond.final_hidden_f32[..s_txt * d_txt]);

        let mut x_in_2b = vec![0.0f32; 2 * lat_elems];
        {
            let st = self.unet_engines.get_mut(&digest).unwrap();
            for step in 0..steps {
                let frac0 = step as f32 / steps as f32;
                let frac1 = (step + 1) as f32 / steps as f32;
                let s_cur = sigma_max * (1.0 - frac0).powi(2);
                let s_next = if step + 1 == steps {
                    0.0
                } else {
                    sigma_max * (1.0 - frac1).powi(2)
                };
                let t_val = 999.0 * (1.0 - frac0);
                let c_in = 1.0 / (s_cur * s_cur + 1.0).sqrt();
                for k in 0..lat_elems {
                    let scaled = lat[k] * c_in;
                    x_in_2b[k] = scaled;
                    x_in_2b[lat_elems + k] = scaled;
                }
                let eps_2b = st.engine.forward_host_f32(
                    &x_in_2b,
                    &[t_val, t_val],
                    &cat_ctx,
                    2,
                    s_txt,
                    None,
                    2,
                    lat_h,
                    lat_w,
                )?;
                for k in 0..lat_elems {
                    let eu = eps_2b[k];
                    let ec = eps_2b[lat_elems + k];
                    let d = eu + cfg * (ec - eu);
                    lat[k] += (s_next - s_cur) * d;
                }
            }
        }
        let unet_ms = t_unet.elapsed().as_secs_f64() * 1000.0;
        self.park_all()?;

        // Stage 3: AutoencoderKL 2D VAE Decode
        if !self.vae2d_engines.contains_key(&digest) {
            let eng = AutoencoderKlEngine::load(&be, &canon)?;
            self.vae2d_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: eng,
                },
            );
        } else if let Some(st) = self.vae2d_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }
        let t_vae = Instant::now();
        let vmm_during_vae = self.model_vmm_bytes();
        for v in &mut lat {
            *v /= 0.18215;
        }
        let rgb = {
            let st = self.vae2d_engines.get_mut(&digest).unwrap();
            st.engine.decode_nchw_f32(&lat, 1, lat_h, lat_w)?
        };
        let vae_ms = t_vae.elapsed().as_secs_f64() * 1000.0;
        if park_on_finish {
            self.park_all()?;
        }
        let vmm_after = self.model_vmm_bytes();

        resp_payload.push_f32("rgb", "comfy.IMAGE", vec![1, 3, lat_h * 8, lat_w * 8], &rgb);
        Ok(json!({
            "ok": true,
            "op": "pipeline_prompt_to_image",
            "asset_digest": digest,
            "steps": steps,
            "width": lat_w * 8,
            "height": lat_h * 8,
            "vmm_during_te_bytes": vmm_during_te,
            "vmm_between_stages_bytes": vmm_between_stages,
            "vmm_during_unet_bytes": vmm_during_unet,
            "vmm_during_vae_bytes": vmm_during_vae,
            "vmm_after_finish_bytes": vmm_after,
            "te_ms": te_ms,
            "unet_ms": unet_ms,
            "vae_ms": vae_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

fn parse_secondary_aud_t(req: &Value, aud_shape: Option<&[usize]>) -> usize {
    if let Some(at) = req.get("aud_t").and_then(|v| v.as_u64()) {
        return at as usize;
    }
    let Some(sh) = aud_shape else {
        return 0;
    };
    match sh {
        // MiniMax-H3 `[32, 2, T]` or `[1, 32, 2, T]`:
        &[32, 2, t] | &[1, 32, 2, t] => t,
        // LTX-2.5 `[8, T, 16]` or `[1, 8, T, 16]`:
        &[8, t, 16] | &[1, 8, t, 16] => t,
        // 1D packed `[128, T]` or `[1, 128, T]` or `[64, T]`:
        &[_, t] | &[1, _, t] => t,
        other => *other.last().unwrap_or(&0),
    }
}

fn resolve_request_sigmas(
    req: &Value,
    pview: &PayloadView<'_>,
    be: &Arc<CudaBackend>,
    ipc_scope: &mut CudaIpcScope,
) -> Result<Vec<f32>> {
    if let Some((_, s_vec)) = pview.optional_f32_or_ipc("sigmas", Some((be, ipc_scope)))? {
        return Ok(s_vec);
    }
    if let Some(arr) = req.get("sigmas").and_then(|v| v.as_array()) {
        let mut v = Vec::with_capacity(arr.len());
        for item in arr {
            v.push(
                item.as_f64()
                    .context("Non-numeric entry in header 'sigmas'")? as f32,
            );
        }
        return Ok(v);
    }
    if req.get("scheduler").is_some() || req.get("steps").is_some() {
        let sched_name = req
            .get("scheduler")
            .and_then(|v| v.as_str())
            .unwrap_or("simple");
        let mut sched = SchedulerKind::from_name(sched_name)?;
        if matches!(sched, SchedulerKind::Beta { .. }) {
            let a = req
                .get("beta_alpha")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.6);
            let b = req.get("beta_beta").and_then(|v| v.as_f64()).unwrap_or(0.6);
            sched = SchedulerKind::Beta { alpha: a, beta: b };
        }
        let steps = req.get("steps").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
        let shift = req.get("shift").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
        if let (Some(smin), Some(smax)) = (
            req.get("sigma_min").and_then(|v| v.as_f64()),
            req.get("sigma_max").and_then(|v| v.as_f64()),
        ) {
            return Ok(sched.build_edm_sigmas(steps, smin, smax));
        }
        return Ok(sched.build_flow_sigmas(steps, shift));
    }
    bail!("diffusion_sample requires 'sigmas' array or ('scheduler' / 'steps') in header or payload")
}

fn parse_request_sde_options(req: &Value, sampler_str: &str) -> Option<SdeOptions> {
    let default_eta = SamplerKind::default_sde_eta(sampler_str);
    let eta = req
        .get("eta")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(default_eta);
    let s_noise = req
        .get("s_noise")
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let seed = req.get("seed").and_then(|v| v.as_u64()).unwrap_or(42);
    let sub_stage_noise = req
        .get("sub_stage_noise")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    if eta > 1e-7 || req.get("eta").is_some() || req.get("s_noise").is_some() || sub_stage_noise {
        Some(SdeOptions {
            eta,
            s_noise,
            seed,
            sub_stage_noise,
        })
    } else {
        None
    }
}

fn parse_devices_arg(devices_opt: Option<&str>) -> Result<Option<Vec<usize>>> {
    let Some(raw) = devices_opt else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    let mut out = Vec::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let ord: usize = p
            .parse()
            .with_context(|| format!("Invalid device ordinal '{p}' in --devices '{raw}'"))?;
        if !out.contains(&ord) {
            out.push(ord);
        }
    }
    if out.is_empty() {
        bail!("--devices '{raw}' did not specify any valid device ordinals");
    }
    out.sort_unstable();
    Ok(Some(out))
}

#[derive(Clone, Debug)]
struct DeviceSlotMeta {
    busy: bool,
    hot_digests: BTreeSet<String>,
    parked_digests: BTreeSet<String>,
    free_budget_bytes: usize,
}

/// Concurrent Multi-Workflow & Multi-GPU Daemon Cluster (`DaemonCluster`):
/// - Concurrent multi-connection `DKSV` socket dispatch (`1` OS thread per client connection).
/// - Cache-affinity Solo (`1` GPU) & deadlock-free atomic Gang (`2..=8` GPUs) `DeviceScheduler`.
/// - Zero-silo Multi-GPU sharing: Solo and Multi-GPU Gang workflows execute directly against
///   each GPU's own `DaemonState::unified_diffusion_engines` cache (`0` duplicate VRAM!).
/// - Lock-free inter-step & intra-step `CancelToken` / `CancelScope` cancellation + streaming progress frames.
struct DaemonCluster {
    started_at: Instant,
    budget_gib: f64,
    default_budget_bytes: usize,
    qwen_tokenizer_override: Option<PathBuf>,
    explicit_ordinals: Option<Vec<usize>>,
    shared_archives: Arc<SharedArchiveRegistry>,
    slots: RwLock<BTreeMap<usize, Mutex<DaemonState>>>,
    sched: (Mutex<BTreeMap<usize, DeviceSlotMeta>>, Condvar),
    active_requests: Mutex<BTreeMap<String, Arc<CancelToken>>>,
    req_seq: AtomicU64,
    shutdown_flag: AtomicBool,
}

struct ActiveRequestGuard<'c> {
    cluster: &'c DaemonCluster,
    req_id: String,
}

impl<'c> Drop for ActiveRequestGuard<'c> {
    fn drop(&mut self) {
        if let Ok(mut map) = self.cluster.active_requests.lock() {
            map.remove(&self.req_id);
        }
    }
}

struct ClusterLeaseGuard<'c> {
    cluster: &'c DaemonCluster,
    ordinals: Vec<usize>,
}

impl<'c> Drop for ClusterLeaseGuard<'c> {
    fn drop(&mut self) {
        self.cluster.release_ordinals(&self.ordinals);
    }
}

impl DaemonCluster {
    fn new(
        budget_gib: f64,
        qwen_tokenizer_override: Option<PathBuf>,
        explicit_ordinals: Option<Vec<usize>>,
    ) -> Self {
        let default_budget_bytes = (budget_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
        let shared_archives = Arc::new(SharedArchiveRegistry::default());
        let mut init_slots = BTreeMap::new();
        let mut init_meta = BTreeMap::new();
        if let Some(ref ords) = explicit_ordinals {
            for &ord in ords {
                init_slots.insert(
                    ord,
                    Mutex::new(DaemonState::new_on_device(
                        ord,
                        budget_gib,
                        qwen_tokenizer_override.clone(),
                        Arc::clone(&shared_archives),
                    )),
                );
                init_meta.insert(
                    ord,
                    DeviceSlotMeta {
                        busy: false,
                        hot_digests: BTreeSet::new(),
                        parked_digests: BTreeSet::new(),
                        free_budget_bytes: default_budget_bytes,
                    },
                );
            }
        }
        Self {
            started_at: Instant::now(),
            budget_gib,
            default_budget_bytes,
            qwen_tokenizer_override,
            explicit_ordinals,
            shared_archives,
            slots: RwLock::new(init_slots),
            sched: (Mutex::new(init_meta), Condvar::new()),
            active_requests: Mutex::new(BTreeMap::new()),
            req_seq: AtomicU64::new(1),
            shutdown_flag: AtomicBool::new(false),
        }
    }

    #[inline]
    fn is_shutdown(&self) -> bool {
        self.shutdown_flag.load(Ordering::Acquire)
    }

    fn ensure_devices_populated(&self) -> Result<()> {
        if !self.slots.read().unwrap().is_empty() {
            return Ok(());
        }
        let mut w_slots = self.slots.write().unwrap();
        if !w_slots.is_empty() {
            return Ok(());
        }
        let ords: Vec<usize> = match &self.explicit_ordinals {
            Some(v) => v.clone(),
            None => {
                let n = CudaBackend::device_count().max(1);
                (0..n).collect()
            }
        };
        let mut meta = self.sched.0.lock().unwrap();
        for ord in ords {
            w_slots.insert(
                ord,
                Mutex::new(DaemonState::new_on_device(
                    ord,
                    self.budget_gib,
                    self.qwen_tokenizer_override.clone(),
                    Arc::clone(&self.shared_archives),
                )),
            );
            meta.insert(
                ord,
                DeviceSlotMeta {
                    busy: false,
                    hot_digests: BTreeSet::new(),
                    parked_digests: BTreeSet::new(),
                    free_budget_bytes: self.default_budget_bytes,
                },
            );
        }
        Ok(())
    }

    fn eager_init_all(&self) -> Result<()> {
        self.ensure_devices_populated()?;
        let r_slots = self.slots.read().unwrap();
        for slot_mtx in r_slots.values() {
            let mut st = slot_mtx.lock().unwrap();
            let _ = st.ensure_backend()?;
        }
        Ok(())
    }

    fn register_request(&self, req: &Value) -> (String, Arc<CancelToken>, ActiveRequestGuard<'_>) {
        let req_id = req
            .get("request_id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| {
                let seq = self.req_seq.fetch_add(1, Ordering::Relaxed);
                format!("req-{seq}")
            });
        let tok = CancelToken::new();
        self.active_requests
            .lock()
            .unwrap()
            .insert(req_id.clone(), Arc::clone(&tok));
        (
            req_id.clone(),
            tok,
            ActiveRequestGuard {
                cluster: self,
                req_id,
            },
        )
    }

    fn score_device_affinity(meta: &DeviceSlotMeta, target_digest: Option<&str>) -> u128 {
        let mut score = meta.free_budget_bytes as u128;
        if let Some(dig) = target_digest {
            if meta.hot_digests.contains(dig) {
                score += 1_000_000_000_000u128;
            } else if meta.parked_digests.contains(dig) {
                score += 500_000_000_000u128;
            }
        }
        score
    }

    fn acquire_solo(
        &self,
        preferred_device: Option<usize>,
        target_digest: Option<&str>,
    ) -> Result<ClusterLeaseGuard<'_>> {
        self.ensure_devices_populated()?;
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        if let Some(ord) = preferred_device {
            if !meta_map.contains_key(&ord) {
                bail!(
                    "Requested device ordinal {ord} is not in allowed daemon devices {:?}",
                    meta_map.keys().collect::<Vec<_>>()
                );
            }
        }
        loop {
            if self.is_shutdown() {
                bail!("Daemon is shutting down");
            }
            if let Some(ord) = preferred_device {
                let entry = meta_map.get_mut(&ord).unwrap();
                if !entry.busy {
                    entry.busy = true;
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: vec![ord],
                    });
                }
            } else {
                let best = meta_map
                    .iter()
                    .filter(|(_, m)| !m.busy)
                    .max_by_key(|(_, m)| Self::score_device_affinity(m, target_digest))
                    .map(|(&ord, _)| ord);
                if let Some(ord) = best {
                    meta_map.get_mut(&ord).unwrap().busy = true;
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: vec![ord],
                    });
                }
            }
            meta_map = cv.wait(meta_map).unwrap();
        }
    }

    fn acquire_gang(
        &self,
        explicit_ordinals: Option<&[usize]>,
        num_gpus: usize,
        target_digest: Option<&str>,
    ) -> Result<ClusterLeaseGuard<'_>> {
        self.ensure_devices_populated()?;
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        let req_ords: Option<Vec<usize>> = if let Some(ords) = explicit_ordinals {
            let mut sorted = ords.to_vec();
            sorted.sort_unstable();
            sorted.dedup();
            if sorted.is_empty() {
                bail!("Empty 'device_ordinals' array");
            }
            for &o in &sorted {
                if !meta_map.contains_key(&o) {
                    bail!(
                        "Requested gang device ordinal {o} is not in allowed daemon devices {:?}",
                        meta_map.keys().collect::<Vec<_>>()
                    );
                }
            }
            Some(sorted)
        } else {
            if num_gpus > meta_map.len() {
                bail!(
                    "Requested num_gpus={num_gpus}, but daemon only has {} allowed GPU(s) {:?}",
                    meta_map.len(),
                    meta_map.keys().collect::<Vec<_>>()
                );
            }
            None
        };

        loop {
            if self.is_shutdown() {
                bail!("Daemon is shutting down");
            }
            if let Some(ref ords) = req_ords {
                if ords.iter().all(|o| !meta_map[o].busy) {
                    for &o in ords {
                        meta_map.get_mut(&o).unwrap().busy = true;
                    }
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: ords.clone(),
                    });
                }
            } else {
                let mut idle: Vec<(usize, u128)> = meta_map
                    .iter()
                    .filter(|(_, m)| !m.busy)
                    .map(|(&o, m)| (o, Self::score_device_affinity(m, target_digest)))
                    .collect();
                if idle.len() >= num_gpus {
                    idle.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let mut chosen: Vec<usize> =
                        idle.into_iter().take(num_gpus).map(|(o, _)| o).collect();
                    chosen.sort_unstable();
                    for &o in &chosen {
                        meta_map.get_mut(&o).unwrap().busy = true;
                    }
                    return Ok(ClusterLeaseGuard {
                        cluster: self,
                        ordinals: chosen,
                    });
                }
            }
            meta_map = cv.wait(meta_map).unwrap();
        }
    }

    fn acquire_all_devices(&self) -> Result<ClusterLeaseGuard<'_>> {
        if self.slots.read().unwrap().is_empty() {
            return Ok(ClusterLeaseGuard {
                cluster: self,
                ordinals: Vec::new(),
            });
        }
        let all_ords: Vec<usize> = self.slots.read().unwrap().keys().copied().collect();
        self.acquire_gang(Some(&all_ords), all_ords.len(), None)
    }

    fn release_ordinals(&self, ordinals: &[usize]) {
        if ordinals.is_empty() {
            return;
        }
        // Snapshot updated hot/parked digests & free budget on each released slot before notifying waiters:
        let mut updates = Vec::with_capacity(ordinals.len());
        {
            let r_slots = self.slots.read().unwrap();
            for &ord in ordinals {
                if let Some(slot_mtx) = r_slots.get(&ord) {
                    if let Ok(st) = slot_mtx.try_lock() {
                        updates.push((ord, st.affinity_snapshot()));
                    }
                }
            }
        }
        let (mtx, cv) = &self.sched;
        let mut meta_map = mtx.lock().unwrap();
        for (ord, (hot, parked, free_b)) in updates {
            if let Some(m) = meta_map.get_mut(&ord) {
                m.hot_digests = hot;
                m.parked_digests = parked;
                m.free_budget_bytes = free_b;
            }
        }
        for &ord in ordinals {
            if let Some(m) = meta_map.get_mut(&ord) {
                m.busy = false;
            }
        }
        cv.notify_all();
    }

    fn cluster_status_json(&self) -> Value {
        let r_slots = self.slots.read().unwrap();
        let meta_map = self.sched.0.lock().unwrap().clone();
        let active_reqs: Vec<String> = self
            .active_requests
            .lock()
            .unwrap()
            .keys()
            .cloned()
            .collect();

        let mut any_cuda_init = false;
        let mut total_alloc_vmm = 0usize;
        let mut total_model_vmm = 0usize;
        let mut max_peak_vmm = 0usize;
        let mut total_hw_delta = 0usize;
        let mut total_hw_free = 0usize;
        let mut total_prefixes = 0usize;
        let mut all_stages = Vec::new();
        let mut devices_arr = Vec::new();

        for (&ord, slot_mtx) in r_slots.iter() {
            let busy = meta_map.get(&ord).map(|m| m.busy).unwrap_or(false);
            if let Ok(st) = slot_mtx.try_lock() {
                let sj = st.status_json();
                let ci = sj["cuda_initialized"].as_bool().unwrap_or(false);
                any_cuda_init |= ci;
                total_alloc_vmm += sj["allocated_vmm_bytes"].as_u64().unwrap_or(0) as usize;
                total_model_vmm += sj["model_allocated_vmm_bytes"].as_u64().unwrap_or(0) as usize;
                max_peak_vmm =
                    max_peak_vmm.max(sj["peak_vmm_bytes"].as_u64().unwrap_or(0) as usize);
                total_hw_delta += sj["hardware_vram_delta_bytes"].as_u64().unwrap_or(0) as usize;
                total_hw_free += sj["free_hardware_vram_bytes"].as_u64().unwrap_or(0) as usize;
                total_prefixes +=
                    sj["qwen3vl_prefix_cache_entries"].as_u64().unwrap_or(0) as usize;
                if let Some(arr) = sj["stages"].as_array() {
                    for item in arr {
                        let mut tagged = item.clone();
                        if let Some(obj) = tagged.as_object_mut() {
                            obj.insert("device_ordinal".to_string(), json!(ord));
                        }
                        all_stages.push(tagged);
                    }
                }
                devices_arr.push(json!({
                    "device_ordinal": ord,
                    "busy": busy,
                    "status": sj,
                }));
            } else {
                let m = meta_map.get(&ord);
                devices_arr.push(json!({
                    "device_ordinal": ord,
                    "busy": true,
                    "hot_digests": m.map(|x| &x.hot_digests),
                    "parked_digests": m.map(|x| &x.parked_digests),
                }));
            }
        }

        json!({
            "ok": true,
            "protocol_version": DKSV_VERSION,
            "pid": std::process::id(),
            "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
            "cuda_initialized": any_cuda_init,
            "budget_bytes": self.default_budget_bytes,
            "allocated_vmm_bytes": total_alloc_vmm,
            "model_allocated_vmm_bytes": total_model_vmm,
            "peak_vmm_bytes": max_peak_vmm,
            "hardware_vram_delta_bytes": total_hw_delta,
            "free_hardware_vram_bytes": total_hw_free,
            "shared_archive_mmaps": self.shared_archives.len(),
            "active_requests": active_reqs,
            "cached_stage_count": all_stages.len(),
            "qwen3vl_prefix_cache_entries": total_prefixes,
            "stages": all_stages,
            "devices": devices_arr,
        })
    }

    fn handle_cluster_request<W: Write + Send>(
        &self,
        req: &Value,
        payload_bytes: &[u8],
        stream_writer: &Mutex<&mut W>,
    ) -> Result<(Value, PayloadBuilder, bool)> {
        let t_req = Instant::now();
        let op = req
            .get("op")
            .and_then(|v| v.as_str())
            .context("Missing 'op' string in DKSV request header")?;
        let mut resp_payload = PayloadBuilder::new();

        match op {
            "ping" => {
                let any_cuda = self
                    .slots
                    .read()
                    .unwrap()
                    .values()
                    .any(|m| m.try_lock().map(|s| s.backend.is_some()).unwrap_or(true));
                let hdr = json!({
                    "ok": true,
                    "op": "ping",
                    "protocol_version": DKSV_VERSION,
                    "pid": std::process::id(),
                    "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
                    "cuda_initialized": any_cuda,
                });
                return Ok((hdr, resp_payload, false));
            }
            "status" => return Ok((self.cluster_status_json(), resp_payload, false)),
            "cancel" => {
                let cancel_all = req
                    .get("cancel_all")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                let map = self.active_requests.lock().unwrap();
                let mut cancelled_ids = Vec::new();
                if cancel_all {
                    for (id, tok) in map.iter() {
                        tok.cancel();
                        cancelled_ids.push(id.clone());
                    }
                } else if let Some(target_id) = req.get("request_id").and_then(|v| v.as_str()) {
                    if let Some(tok) = map.get(target_id) {
                        tok.cancel();
                        cancelled_ids.push(target_id.to_string());
                    }
                } else {
                    bail!("op='cancel' requires 'request_id' string or 'cancel_all': true");
                }
                return Ok((
                    json!({
                        "ok": true,
                        "op": "cancel",
                        "cancelled_found": !cancelled_ids.is_empty(),
                        "cancelled_request_ids": cancelled_ids,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "trim_host_cache" => {
                let trimmed = self.shared_archives.clear();
                return Ok((
                    json!({
                        "ok": true,
                        "op": "trim_host_cache",
                        "trimmed_archive_mmaps": trimmed,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "park_all" | "park_models" => {
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => self.acquire_all_devices()?,
                };
                let mut freed = 0usize;
                let mut alloc = 0usize;
                let mut model_alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        freed += st.park_all()?;
                        alloc += st.allocated_vmm_bytes();
                        model_alloc += st.model_vmm_bytes();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": op,
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "model_allocated_vmm_bytes": model_alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "evict" | "unload_models" => {
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let filter_dig = req.get("asset_digest").and_then(|v| v.as_str());
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => self.acquire_all_devices()?,
                };
                let mut unloaded_count = 0usize;
                let mut alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        unloaded_count += st.unload_matching(filter_dig);
                        alloc += st.allocated_vmm_bytes();
                    }
                }
                if target_dev.is_none() {
                    if let Some(dig) = filter_dig {
                        self.shared_archives.remove(dig);
                    } else {
                        self.shared_archives.clear();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": op,
                        "unloaded_stages": unloaded_count,
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "set_vram_budget" => {
                let new_gib = req
                    .get("budget_gib")
                    .and_then(|v| v.as_f64())
                    .context("op='set_vram_budget' requires numeric 'budget_gib'")?;
                let new_bytes = (new_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
                let target_dev = req.get("device").and_then(|v| v.as_u64()).map(|n| n as usize);
                let lease = match target_dev {
                    Some(ord) => self.acquire_solo(Some(ord), None)?,
                    None => {
                        self.ensure_devices_populated()?;
                        self.acquire_all_devices()?
                    }
                };
                let mut freed = 0usize;
                let mut alloc = 0usize;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        freed += st.set_soft_budget_bytes(new_bytes)?;
                        alloc += st.allocated_vmm_bytes();
                    }
                }
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": "set_vram_budget",
                        "soft_budget_bytes": new_bytes,
                        "freed_vmm_bytes": freed,
                        "allocated_vmm_bytes": alloc,
                        "elapsed_ms": t_req.elapsed().as_secs_f64() * 1000.0,
                    }),
                    resp_payload,
                    false,
                ));
            }
            "shutdown" => {
                {
                    let map = self.active_requests.lock().unwrap();
                    for tok in map.values() {
                        tok.cancel();
                    }
                }
                let lease = self.acquire_all_devices()?;
                {
                    let r_slots = self.slots.read().unwrap();
                    for &ord in &lease.ordinals {
                        let mut st = r_slots[&ord].lock().unwrap();
                        let _ = st.park_all();
                        st.evict_all();
                    }
                }
                self.shared_archives.clear();
                self.shutdown_flag.store(true, Ordering::Release);
                self.sched.1.notify_all();
                drop(lease);
                return Ok((
                    json!({
                        "ok": true,
                        "op": "shutdown",
                    }),
                    resp_payload,
                    true,
                ));
            }
            _ => {}
        }

        let tensor_descs: Vec<WireTensorDesc> = match req.get("tensors") {
            Some(v) if !v.is_null() => serde_json::from_value(v.clone())
                .context("Invalid 'tensors' descriptor array in request header")?,
            _ => Vec::new(),
        };
        let pview = PayloadView::new(&tensor_descs, payload_bytes)?;
        let (req_id, cancel_token, _req_guard) = self.register_request(req);

        let preferred_device = req
            .get("device")
            .or_else(|| req.get("device_ordinal"))
            .and_then(|v| v.as_u64())
            .map(|n| n as usize);
        let target_digest_opt = req
            .get("ckpt_path")
            .and_then(|v| v.as_str())
            .and_then(|p| compute_asset_digest(Path::new(p)).ok().map(|(_, d)| d));

        if op == "diffusion_sample" {
            let hdr = self.handle_cluster_diffusion_sample(
                req,
                &pview,
                &mut resp_payload,
                t_req,
                &req_id,
                &cancel_token,
                preferred_device,
                stream_writer,
            )?;
            return Ok((hdr, resp_payload, false));
        }

        // Single-GPU stage ops (`encode_text`, `encode_vision`, `forward_diffusion`, `diffusion_step`, `vae_decode`, `vae_encode`, `pipeline_prompt_to_image`):
        let lease = self.acquire_solo(preferred_device, target_digest_opt.as_deref())?;
        let ord = lease.ordinals[0];
        let mut hdr = {
            let r_slots = self.slots.read().unwrap();
            let mut st = r_slots[&ord].lock().unwrap();
            let be = st.ensure_backend()?;
            let _cancel_scope = CancelScope::bind(&cancel_token, &[be]);
            let (h, pb, _) = st.handle_request(req, payload_bytes)?;
            resp_payload = pb;
            h
        };
        if let Some(obj) = hdr.as_object_mut() {
            obj.insert("device_ordinal".to_string(), json!(ord));
            obj.insert("request_id".to_string(), json!(req_id));
        }
        Ok((hdr, resp_payload, false))
    }

    #[allow(clippy::too_many_arguments)]
    fn handle_cluster_diffusion_sample<W: Write + Send>(
        &self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
        req_id: &str,
        cancel_token: &Arc<CancelToken>,
        preferred_device: Option<usize>,
        stream_writer: &Mutex<&mut W>,
    ) -> Result<Value> {
        let (canon, digest) = DaemonState::resolve_ckpt(req, "ckpt_path")?;
        let explicit_ords: Option<Vec<usize>> = if let Some(arr) = req
            .get("device_ordinals")
            .or_else(|| req.get("devices"))
            .and_then(|v| v.as_array())
        {
            let mut ords = Vec::with_capacity(arr.len());
            for item in arr {
                ords.push(
                    item.as_u64()
                        .context("Non-integer entry in 'device_ordinals'")?
                        as usize,
                );
            }
            Some(ords)
        } else {
            None
        };
        let num_gpus = explicit_ords
            .as_ref()
            .map(|o| o.len())
            .unwrap_or_else(|| {
                req.get("num_gpus")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize
            })
            .max(1);

        let stream_progress = req
            .get("stream_progress")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let req_id_owned = req_id.to_string();
        let progress_fn = |ev: SamplerProgressEvent| -> Result<()> {
            if stream_progress {
                let empty = PayloadBuilder::new();
                let frame_hdr = json!({
                    "ok": true,
                    "event": "progress",
                    "request_id": req_id_owned,
                    "step": ev.step_idx + 1,
                    "total_steps": ev.total_steps,
                    "sigma": ev.sigma,
                    "sigma_next": ev.sigma_next,
                    "percent": ev.percent,
                    "step_ms": ev.step_elapsed_s * 1000.0,
                });
                let mut w = stream_writer.lock().unwrap();
                write_wire_frame(*w, frame_hdr, &empty)?;
                w.flush()?;
            }
            Ok(())
        };
        let progress_cb_opt: Option<&(dyn Fn(SamplerProgressEvent) -> Result<()> + Send + Sync)> =
            if stream_progress {
                Some(&progress_fn)
            } else {
                None
            };

        if num_gpus == 1 && explicit_ords.as_ref().map(|v| v.len() <= 1).unwrap_or(true) {
            let pref = explicit_ords
                .as_ref()
                .and_then(|v| v.first().copied())
                .or(preferred_device);
            let lease = self.acquire_solo(pref, Some(&digest))?;
            let ord = lease.ordinals[0];
            let r_slots = self.slots.read().unwrap();
            let mut st = r_slots[&ord].lock().unwrap();
            let be = st.ensure_backend()?;
            let _cancel_scope = CancelScope::bind(cancel_token, &[be]);
            let mut hdr = st.handle_diffusion_sample_with_hooks(
                req,
                pview,
                resp_payload,
                t_req,
                Some(cancel_token.flag()),
                progress_cb_opt,
            )?;
            if let Some(obj) = hdr.as_object_mut() {
                obj.insert("request_id".to_string(), json!(req_id));
            }
            return Ok(hdr);
        }

        // Zero-Silo Multi-GPU Gang Lease (`2..=8` GPUs): drives each leased GPU's own `DaemonState`
        // `unified_diffusion_engines[digest]` in parallel via `sample_diffusion_gang_borrowed_f32`!
        let lease = self.acquire_gang(explicit_ords.as_deref(), num_gpus, Some(&digest))?;
        let leased_ords = lease.ordinals.clone();
        let r_slots = self.slots.read().unwrap();

        // Lock leased slots in strictly ascending ordinal order (deadlock-free):
        let mut guards = Vec::with_capacity(leased_ords.len());
        for &ord in &leased_ords {
            guards.push(r_slots[&ord].lock().unwrap());
        }

        let mut backends = Vec::with_capacity(guards.len());
        for g in guards.iter_mut() {
            backends.push(g.ensure_backend()?);
        }
        let _cancel_scope = CancelScope::bind(cancel_token, &backends);

        // Pre-open shared mmap archive ONCE across all gang GPUs, then load/resume all ranks in parallel!
        let _ = self.shared_archives.open_or_get(&canon, &digest)?;
        let load_stats: Vec<(bool, usize)> = {
            let state_refs: Vec<&mut DaemonState> =
                guards.iter_mut().map(|g| &mut **g).collect();
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(state_refs.len());
                let canon_ref = canon.as_path();
                let dig_ref = digest.as_str();
                for st in state_refs {
                    handles.push(
                        s.spawn(move || st.ensure_unified_diffusion_loaded(canon_ref, dig_ref)),
                    );
                }
                let mut out = Vec::with_capacity(handles.len());
                for h in handles {
                    out.push(
                        h.join()
                            .map_err(|_| anyhow::anyhow!("Gang rank load thread panicked"))??,
                    );
                }
                Ok::<_, anyhow::Error>(out)
            })?
        };
        let all_cache_hit = load_stats.iter().all(|(hit, _)| *hit);
        let total_freed: usize = load_stats.iter().map(|(_, f)| *f).sum();

        let be0 = Arc::clone(&backends[0]);
        be0.bind_thread();
        let mut ipc_scope = CudaIpcScope::new(&be0);

        let pos_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be0,
            &mut ipc_scope,
            "context",
            "pooled",
        )?
        .context("Missing required 'context' conditioning tensor in diffusion_sample")?;
        let neg_cond = build_diffusion_cond_from_view(
            req,
            pview,
            &be0,
            &mut ipc_scope,
            "neg_context",
            "neg_pooled",
        )?;

        let x_name = if pview.find_desc("x").is_some() {
            "x"
        } else {
            "latent"
        };
        let (x_dims, init_x) = pview.require_f32_or_ipc(x_name, Some((&be0, &mut ipc_scope)))?;
        let input_was_5d = x_dims.len() == 5;
        let shape = DiffusionTensorShape::from_dims(&x_dims)?;

        let (aud_shape_opt, init_aud) = if pview.find_desc("audio_x").is_some() {
            let (sh, vec) = pview.require_f32_or_ipc("audio_x", Some((&be0, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else if pview.find_desc("audio_latent").is_some() {
            let (sh, vec) =
                pview.require_f32_or_ipc("audio_latent", Some((&be0, &mut ipc_scope)))?;
            (Some(sh), vec)
        } else {
            (None, Vec::new())
        };
        let aud_t = parse_secondary_aud_t(req, aud_shape_opt.as_deref());

        let sigmas = resolve_request_sigmas(req, pview, &be0, &mut ipc_scope)?;
        let sampler_str = req
            .get("sampler")
            .and_then(|v| v.as_str())
            .unwrap_or("euler");
        let sampler = parse_sampler_kind_str(sampler_str)?;
        let cfg_scale = req
            .get("cfg")
            .or_else(|| req.get("cfg_scale"))
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32;
        let mgpu_mode = parse_mgpu_mode_str(
            req.get("mgpu_mode")
                .and_then(|v| v.as_str())
                .unwrap_or("auto"),
        )?;
        let window_layers = if let Some(wl) = req.get("window_layers") {
            parse_window_layers_json(wl)?
        } else {
            Vec::new()
        };
        let sde_opt = parse_request_sde_options(req, sampler_str);
        let dm_opt = pview
            .optional_f32_or_ipc("denoise_mask", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let adm_opt = pview
            .optional_f32_or_ipc("audio_denoise_mask", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let orig_clean_opt = pview
            .optional_f32_or_ipc("orig_clean_latent", Some((&be0, &mut ipc_scope)))?
            .map(|(_, v)| v);
        let diff_softness = req
            .get("differential_diffusion_softness")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let parsed_hooks = match req.get("adapter_hooks") {
            Some(hv) => Some(parse_adapter_hooks_json(hv)?),
            None => None,
        };
        let parsed_control_slots = match req.get("control_slots") {
            Some(cs_val) => Some(parse_control_slots_from_request(
                cs_val,
                pview,
                &be0,
                &mut ipc_scope,
            )?),
            None => None,
        };
        let clear_cs = req
            .get("clear_control_slots")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let persist_attachments = req
            .get("persist_attachments")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let had_req_hooks = parsed_hooks.is_some();
        let had_req_slots = parsed_control_slots.is_some();

        let t_exec = Instant::now();
        let (fam, out_c, sample_res) = {
            let mut borrowed: Vec<&mut dyn DiffusionModel> = Vec::with_capacity(guards.len());
            for g in guards.iter_mut() {
                let st = g.unified_diffusion_engines.get_mut(&digest).unwrap();
                st.engine.backend().bind_thread();
                if let Some(ref hooks) = parsed_hooks {
                    if hooks.is_empty() {
                        st.engine.clear_adapter_hooks();
                    } else {
                        st.engine.attach_adapter_hooks(hooks.clone())?;
                    }
                }
                if clear_cs {
                    st.engine.clear_control_slots();
                }
                if let Some(ref slots) = parsed_control_slots {
                    if slots.is_empty() {
                        st.engine.clear_control_slots();
                    } else {
                        st.engine.attach_control_slots(slots.clone())?;
                    }
                }
                borrowed.push(st.engine.as_mut());
            }
            let fam = borrowed[0].family_kind();
            let out_c = borrowed[0].out_channels();
            let diff_cfg = (diff_softness.is_some() || orig_clean_opt.is_some()).then(|| {
                DifferentialDiffusionConfig {
                    softness: diff_softness.unwrap_or(0.0),
                    orig_clean_primary: orig_clean_opt.as_deref(),
                    orig_clean_secondary: None,
                }
            });
            let guider = CFGGuider {
                cfg_scale,
                sampler,
                denoise_mask: dm_opt.as_deref(),
                secondary_denoise_mask: adm_opt.as_deref(),
                sde: sde_opt,
                differential_diffusion: diff_cfg,
                cancel_flag: Some(cancel_token.flag()),
                progress_cb: progress_cb_opt,
                ..Default::default()
            };
            let outcome = sample_diffusion_gang_borrowed_f32(
                &mut borrowed,
                mgpu_mode,
                &guider,
                init_x,
                init_aud,
                shape,
                aud_t,
                &sigmas,
                &pos_cond,
                neg_cond.as_ref(),
                &window_layers,
            );
            if !persist_attachments {
                for r in borrowed.iter_mut() {
                    r.backend().bind_thread();
                    if had_req_hooks {
                        r.clear_adapter_hooks();
                    }
                    if had_req_slots {
                        r.clear_control_slots();
                    }
                }
            }
            (fam, out_c, outcome?)
        };
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

        be0.bind_thread();
        let out_shape = DiffusionTensorShape { c: out_c, ..shape };
        let out_dims = out_shape.to_vec_dims(!input_was_5d);
        let mut zero_copy_out = false;
        if let Some(odesc) = pview
            .find_desc("ipc_output")
            .filter(|d| d.cuda_ipc_handle_hex.is_some())
        {
            let raw_out = encode_f32_to_wire_bytes(&sample_res.final_video_latent, &odesc.dtype)?;
            let out_ptr = ipc_scope.open_hex_offset_ptr(
                odesc.cuda_ipc_handle_hex.as_ref().unwrap(),
                odesc.ipc_offset_bytes,
            )?;
            unsafe {
                be0.h2d_copy_sync(out_ptr, &raw_out)?;
            }
            zero_copy_out = true;
        } else {
            let stream_tag = if fam.is_video_3d() || input_was_5d {
                "comfy.LATENT.video"
            } else {
                "comfy.LATENT"
            };
            resp_payload.push_f32(
                "latent",
                stream_tag,
                out_dims.clone(),
                &sample_res.final_video_latent,
            );
        }
        if !sample_res.final_audio_latent.is_empty() {
            let out_aud_shape = aud_shape_opt.unwrap_or_else(|| {
                if fam == DiffusionFamilyKind::MiniMaxH3 {
                    vec![1, 32, 2, aud_t.max(1)]
                } else {
                    vec![1, 8, aud_t.max(1), 16]
                }
            });
            resp_payload.push_f32(
                "audio_latent",
                "comfy.LATENT.audio",
                out_aud_shape,
                &sample_res.final_audio_latent,
            );
        }
        drop(ipc_scope);
        let total_vmm: usize = backends.iter().map(|b| b.allocated_vram_bytes()).sum();

        Ok(json!({
            "ok": true,
            "op": "diffusion_sample",
            "request_id": req_id,
            "family": fam.as_str(),
            "asset_digest": digest,
            "devices_used": leased_ords,
            "num_gpus": leased_ords.len(),
            "steps": sigmas.len().saturating_sub(1),
            "engine_cache_hit": all_cache_hit,
            "zero_copy_cuda_ipc_out": zero_copy_out,
            "output_shape": out_dims,
            "parked_other_bytes": total_freed,
            "allocated_vmm_bytes": total_vmm,
            "exec_ms": exec_ms,
            "total_ms": t_req.elapsed().as_secs_f64() * 1000.0,
        }))
    }
}

#[allow(dead_code)]
fn serve_stream<S: Read + Write>(mut stream: S, state: &mut DaemonState) -> Result<bool> {
    while let Some((req_hdr, req_payload)) = read_wire_frame(&mut stream)? {
        match state.handle_request(&req_hdr, &req_payload) {
            Ok((resp_hdr, resp_payload, should_shutdown)) => {
                write_wire_frame(&mut stream, resp_hdr, &resp_payload)?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let cancelled = is_cancelled_error(&err);
                let err_hdr = json!({
                    "ok": false,
                    "cancelled": cancelled,
                    "error": format!("{err:#}"),
                });
                let empty = PayloadBuilder::new();
                write_wire_frame(&mut stream, err_hdr, &empty)?;
            }
        }
    }
    Ok(false)
}

fn serve_stream_cluster<S: Read + Write + Send>(
    mut stream: S,
    cluster: &DaemonCluster,
) -> Result<bool> {
    loop {
        if cluster.is_shutdown() {
            return Ok(true);
        }
        let Some((req_hdr, req_payload)) = read_wire_frame(&mut stream)? else {
            break;
        };
        let req_id_echo = req_hdr
            .get("request_id")
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let outcome = {
            let writer_mtx = Mutex::new(&mut stream);
            cluster.handle_cluster_request(&req_hdr, &req_payload, &writer_mtx)
        };
        match outcome {
            Ok((resp_hdr, resp_payload, should_shutdown)) => {
                write_wire_frame(&mut stream, resp_hdr, &resp_payload)?;
                stream.flush()?;
                if should_shutdown {
                    return Ok(true);
                }
            }
            Err(err) => {
                let cancelled = is_cancelled_error(&err);
                let err_hdr = json!({
                    "ok": false,
                    "cancelled": cancelled,
                    "request_id": req_id_echo,
                    "error": format!("{err:#}"),
                });
                let empty = PayloadBuilder::new();
                write_wire_frame(&mut stream, err_hdr, &empty)?;
                stream.flush()?;
            }
        }
    }
    Ok(false)
}

fn write_ready_file_atomic(ready_file: &Path, endpoint: &str) -> Result<()> {
    if let Some(parent) = ready_file.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let tmp = ready_file.with_extension(format!("tmp.{}", std::process::id()));
    let body = serde_json::to_vec_pretty(&json!({
        "ok": true,
        "endpoint": endpoint,
        "protocol_version": DKSV_VERSION,
        "pid": std::process::id(),
    }))?;
    std::fs::write(&tmp, &body)?;
    std::fs::rename(&tmp, ready_file)?;
    Ok(())
}

pub fn run_serve(args: &ServeArgs) -> Result<()> {
    if args.unix_socket.is_none() && args.bind.is_none() {
        bail!("dinkster-cli serve requires either --unix-socket <PATH> or --bind <HOST:PORT>");
    }
    if args.unix_socket.is_some() && args.bind.is_some() {
        bail!("Specify either --unix-socket or --bind, not both");
    }

    let explicit_ords = parse_devices_arg(args.devices.as_deref())?;
    let cluster = Arc::new(DaemonCluster::new(
        args.budget_gib,
        args.qwen_tokenizer_override_path(),
        explicit_ords,
    ));
    if args.eager_cuda_init {
        cluster.eager_init_all()?;
    }

    if let Some(ref sock_path) = args.unix_socket {
        #[cfg(not(unix))]
        {
            let _ = sock_path;
            bail!("--unix-socket is only supported on Unix platforms; use --bind 127.0.0.1:<PORT> on Windows");
        }
        #[cfg(unix)]
        {
            if sock_path.exists() {
                let _ = std::fs::remove_file(sock_path);
            }
            if let Some(parent) = sock_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let listener = UnixListener::bind(sock_path)
                .with_context(|| format!("Failed to bind Unix socket {}", sock_path.display()))?;
            let endpoint = format!("unix://{}", sock_path.display());
            if let Some(ref rf) = args.ready_file {
                write_ready_file_atomic(rf, &endpoint)?;
            }
            println!(
                "[dinkster-serve] Ready on {endpoint} (per-GPU budget={:.2} GiB, multi-workflow cluster)",
                args.budget_gib
            );
            let _ = std::io::stdout().flush();

            let mut workers = Vec::new();
            for conn in listener.incoming() {
                if cluster.is_shutdown() {
                    break;
                }
                match conn {
                    Ok(stream) => {
                        let cl = Arc::clone(&cluster);
                        let wake_path = sock_path.clone();
                        workers.push(
                            std::thread::Builder::new()
                                .name("dksv-unix-worker".to_string())
                                .stack_size(16 << 20)
                                .spawn(move || match serve_stream_cluster(stream, &cl) {
                                    Ok(true) => {
                                        let _ = UnixStream::connect(&wake_path);
                                    }
                                    Ok(false) => {}
                                    Err(e) => {
                                        eprintln!("[dinkster-serve] Unix worker error: {e:#}");
                                    }
                                })?,
                        );
                    }
                    Err(e) => {
                        if cluster.is_shutdown() {
                            break;
                        }
                        eprintln!("[dinkster-serve] Unix accept error: {e}");
                    }
                }
            }
            for h in workers {
                let _ = h.join();
            }
            let _ = std::fs::remove_file(sock_path);
            if let Some(ref rf) = args.ready_file {
                let _ = std::fs::remove_file(rf);
            }
            return Ok(());
        }
    }

    if let Some(ref addr) = args.bind {
        let listener = TcpListener::bind(addr)
            .with_context(|| format!("Failed to bind TCP address {addr}"))?;
        let local_addr = listener.local_addr()?;
        let endpoint = format!("tcp://{local_addr}");
        if let Some(ref rf) = args.ready_file {
            write_ready_file_atomic(rf, &endpoint)?;
        }
        println!(
            "[dinkster-serve] Ready on {endpoint} (per-GPU budget={:.2} GiB, multi-workflow cluster)",
            args.budget_gib
        );
        let _ = std::io::stdout().flush();

        let mut workers = Vec::new();
        for conn in listener.incoming() {
            if cluster.is_shutdown() {
                break;
            }
            match conn {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    let cl = Arc::clone(&cluster);
                    workers.push(
                        std::thread::Builder::new()
                            .name("dksv-tcp-worker".to_string())
                            .stack_size(16 << 20)
                            .spawn(move || match serve_stream_cluster(stream, &cl) {
                                Ok(true) => {
                                    let _ = TcpStream::connect(local_addr);
                                }
                                Ok(false) => {}
                                Err(e) => {
                                    eprintln!("[dinkster-serve] TCP worker error: {e:#}");
                                }
                            })?,
                    );
                }
                Err(e) => {
                    if cluster.is_shutdown() {
                        break;
                    }
                    eprintln!("[dinkster-serve] TCP accept error: {e}");
                }
            }
        }
        for h in workers {
            let _ = h.join();
        }
        if let Some(ref rf) = args.ready_file {
            let _ = std::fs::remove_file(rf);
        }
    }

    Ok(())
}

impl ServeArgs {
    fn qwen_tokenizer_override_path(&self) -> Option<PathBuf> {
        self.qwen_tokenizer_path.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn test_dksv_multistream_wire_roundtrip() {
        let mut pb = PayloadBuilder::new();
        pb.push_f32(
            "video",
            "comfy.LATENT.video",
            vec![128, 2, 4, 4],
            &vec![1.25f32; 128 * 2 * 4 * 4],
        );
        pb.push_f32(
            "audio",
            "comfy.LATENT.audio",
            vec![64, 2, 9],
            &vec![-0.5f32; 64 * 2 * 9],
        );
        pb.push_i64("tags", "comfy.CONDITIONING", vec![3], &[0, 1, 2]);

        let mut wire = Vec::new();
        write_wire_frame(
            &mut wire,
            json!({
                "op": "forward_diffusion",
                "kind": "minimax_h3",
            }),
            &pb,
        )
        .unwrap();

        let mut cur = Cursor::new(wire);
        let (hdr, raw_payload) = read_wire_frame(&mut cur).unwrap().unwrap();
        assert_eq!(hdr["op"], "forward_diffusion");
        let descs: Vec<WireTensorDesc> = serde_json::from_value(hdr["tensors"].clone()).unwrap();
        let view = PayloadView::new(&descs, &raw_payload).unwrap();

        let (vd, vb) = view.find_by_stream("comfy.LATENT.video").unwrap();
        assert_eq!(vd.shape, vec![128, 2, 4, 4]);
        let v_f32 = decode_bytes_to_f32(vd, vb).unwrap();
        assert_eq!(v_f32.len(), 128 * 2 * 4 * 4);
        assert!((v_f32[0] - 1.25).abs() < 1e-6);

        let (ad, ab) = view.find_by_stream("comfy.LATENT.audio").unwrap();
        assert_eq!(ad.shape, vec![64, 2, 9]);
        let a_f32 = decode_bytes_to_f32(ad, ab).unwrap();
        assert!((a_f32[0] + 0.5).abs() < 1e-6);

        let (t_shape, tags) = view.optional_i64("tags").unwrap().unwrap();
        assert_eq!(t_shape, vec![3]);
        assert_eq!(tags, vec![0, 1, 2]);
        assert!(read_wire_frame(&mut cur).unwrap().is_none());
    }

    #[test]
    fn test_asset_digest_detects_mutation() {
        let dir = std::env::temp_dir().join(format!("dk_digest_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let fp = dir.join("dummy.safetensors");
        std::fs::write(&fp, b"header_v1_weights_payload").unwrap();
        let (_, d1) = compute_asset_digest(&fp).unwrap();
        let (_, d1_repeat) = compute_asset_digest(&fp).unwrap();
        assert_eq!(d1, d1_repeat);

        std::fs::write(&fp, b"header_v2_weights_payload_changed").unwrap();
        let (_, d2) = compute_asset_digest(&fp).unwrap();
        assert_ne!(d1, d2);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_tcp_daemon_cold_ping_and_shutdown() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut state = DaemonState::new(8.0, None);
            let (stream, _) = listener.accept().unwrap();
            let should_stop = serve_stream(stream, &mut state).unwrap();
            assert!(should_stop);
        });

        let mut client = std::net::TcpStream::connect(addr).unwrap();
        let empty = PayloadBuilder::new();
        write_wire_frame(&mut client, json!({ "op": "ping" }), &empty).unwrap();
        let (ping_resp, _) = read_wire_frame(&mut client).unwrap().unwrap();
        assert_eq!(ping_resp["ok"], true);
        assert_eq!(ping_resp["cuda_initialized"], false);

        write_wire_frame(&mut client, json!({ "op": "shutdown" }), &empty).unwrap();
        let (shut_resp, _) = read_wire_frame(&mut client).unwrap().unwrap();
        assert_eq!(shut_resp["ok"], true);
        handle.join().unwrap();
    }

    #[test]
    fn test_wire_tensor_desc_cuda_ipc_backwards_compat() {
        let ipc_hex = "a5".repeat(64);
        let desc = WireTensorDesc {
            name: "x".to_string(),
            stream: "comfy.LATENT".to_string(),
            dtype: "bf16".to_string(),
            shape: vec![1, 16, 64, 64],
            byte_offset: 0,
            byte_len: 0,
            cuda_ipc_handle_hex: Some(ipc_hex.clone()),
            ipc_offset_bytes: 4096,
        };
        let mut wire = Vec::new();
        let mut pb = PayloadBuilder::new();
        pb.tensors.push(desc);
        write_wire_frame(&mut wire, json!({ "op": "diffusion_step" }), &pb).unwrap();

        let mut cur = Cursor::new(wire);
        let (hdr, raw_payload) = read_wire_frame(&mut cur).unwrap().unwrap();
        assert!(raw_payload.is_empty());
        let descs: Vec<WireTensorDesc> = serde_json::from_value(hdr["tensors"].clone()).unwrap();
        let view = PayloadView::new(&descs, &raw_payload).unwrap();
        let d = view.find_desc("x").unwrap();
        assert_eq!(d.cuda_ipc_handle_hex.as_deref(), Some(ipc_hex.as_str()));
        assert_eq!(d.ipc_offset_bytes, 4096);
    }

    #[test]
    fn test_daemon_cluster_multi_device_scheduler_affinity_and_cancel() {
        // Pure CPU scheduler & control-plane test (does not initialize CUDA!):
        let cluster = Arc::new(DaemonCluster::new(8.0, None, Some(vec![1, 2, 3])));
        let st_json = cluster.cluster_status_json();
        assert_eq!(st_json["cuda_initialized"], false);
        assert_eq!(st_json["devices"].as_array().unwrap().len(), 3);

        // Seed hot affinity for `"digest_h3"` on device 2 and `"digest_flux"` on device 3:
        {
            let mut meta = cluster.sched.0.lock().unwrap();
            meta.get_mut(&2)
                .unwrap()
                .hot_digests
                .insert("digest_h3".to_string());
            meta.get_mut(&3)
                .unwrap()
                .hot_digests
                .insert("digest_flux".to_string());
        }

        // 1. Solo request for `"digest_flux"` automatically routes to device 3 (hot cache affinity!):
        let lease_flux = cluster.acquire_solo(None, Some("digest_flux")).unwrap();
        assert_eq!(lease_flux.ordinals, vec![3]);

        // 2. Simultaneously, a 2-GPU Gang request for `"digest_h3"` atomically acquires idle `[1, 2]`
        //    without blocking on busy device 3 (Scenario 3!):
        let lease_gang = cluster.acquire_gang(None, 2, Some("digest_h3")).unwrap();
        assert_eq!(lease_gang.ordinals, vec![1, 2]);

        // 3. Register an active request ID and cancel it over the control plane while leases are held:
        let (rid, tok, _rg) = cluster.register_request(&json!({ "request_id": "wf-cancel-42" }));
        assert_eq!(rid, "wf-cancel-42");
        assert!(!tok.is_cancelled());
        let mut sink = Vec::new();
        let writer_mtx = Mutex::new(&mut sink);
        let (c_resp, _, _) = cluster
            .handle_cluster_request(
                &json!({ "op": "cancel", "request_id": "wf-cancel-42" }),
                &[],
                &writer_mtx,
            )
            .unwrap();
        assert_eq!(c_resp["ok"], true);
        assert_eq!(c_resp["cancelled_found"], true);
        assert!(tok.is_cancelled());

        // Release gang lease `[1, 2]` while `[3]` stays busy, and verify a solo request for `"digest_h3"`
        // immediately picks device 2!
        drop(lease_gang);
        {
            // Re-seed meta since DaemonState wasn't backed by CUDA in this CPU-only unit test:
            cluster
                .sched
                .0
                .lock()
                .unwrap()
                .get_mut(&2)
                .unwrap()
                .hot_digests
                .insert("digest_h3".to_string());
        }
        let lease_solo_h3 = cluster.acquire_solo(None, Some("digest_h3")).unwrap();
        assert_eq!(lease_solo_h3.ordinals, vec![2]);
        drop(lease_solo_h3);
        drop(lease_flux);
    }
}
