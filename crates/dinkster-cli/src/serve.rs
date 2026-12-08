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
use dinkster_hal::{ComputeBackend, CudaBackend, CudaIpcScope, DType, VmmAllocation};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    dit_control::MiniMaxH3FunControlEngine,
    flux::FluxEngine,
    minimax_h3::{H3Conditioning, MiniMaxH3ControlHook, MiniMaxH3Model},
    minimax_video_vae::decode_minimax_image_vae,
    nextdit::NextDiTEngine,
    qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder, Qwen3VlPrefixCache},
    qwen_image::QwenImageEngine,
    text_encoders::{ClipTextEngine, ClipTokenizer, T5EncoderEngine, T5FastTokenizer},
    unet::ConvUNetEngine,
    unified::{
        load_any_diffusion_model, sample_diffusion_model_f32, ControlSlotSpec,
        DiffusionConditioning, DiffusionFamilyKind, DiffusionModel, DiffusionTensorShape,
        UniversalMultiGpuEngine,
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
use dinkster_samplers::{multigpu::MultiGpuDiffusionMode, SamplerKind};
use half::{bf16, f16};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs::File;
use std::io::{Read, Write};
use std::net::TcpListener;
#[cfg(unix)]
use std::os::unix::net::UnixListener;
use std::path::{Path, PathBuf};
use std::sync::Arc;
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
    /// Hard GPU VMM budget in GiB managed by the daemon's `CudaBackend`.
    #[arg(long, default_value_t = 24.0)]
    pub budget_gib: f64,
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
            .and_then(|v| v.as_str())
            .context("Each adapter_hooks entry requires 'path'")?;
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
                    },
                    retain_indices: Vec::new(),
                });
            }
            other => bail!("Unsupported window_layers entry kind '{other}'"),
        }
    }
    Ok(out)
}

fn parse_sampler_kind_str(s: &str) -> Result<SamplerKind> {
    match s.to_ascii_lowercase().as_str() {
        "euler" => Ok(SamplerKind::Euler),
        "heun" => Ok(SamplerKind::Heun),
        "res_multistep" | "res-multistep" => Ok(SamplerKind::ResMultistep),
        "dpmpp_2m" | "dpm++_2m" | "dpmpp2m" => Ok(SamplerKind::Dpmpp2m),
        other => bail!(
            "Unsupported sampler '{other}' (expected euler, heun, res_multistep, or dpmpp_2m)"
        ),
    }
}

fn parse_mgpu_mode_str(s: &str) -> Result<MultiGpuDiffusionMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(MultiGpuDiffusionMode::Auto),
        "guidance" | "cfg" => Ok(MultiGpuDiffusionMode::Guidance),
        "window" | "multidiffusion" | "context_windows" => Ok(MultiGpuDiffusionMode::Window),
        other => bail!("Unsupported mgpu_mode '{other}' (expected auto, guidance, or window)"),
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

struct DaemonState {
    started_at: Instant,
    budget_bytes: usize,
    baseline_context_vmm_bytes: usize,
    qwen_tokenizer_override: Option<PathBuf>,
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
        let budget_bytes = (budget_gib * 1024.0 * 1024.0 * 1024.0).round() as usize;
        Self {
            started_at: Instant::now(),
            budget_bytes,
            baseline_context_vmm_bytes: 0,
            qwen_tokenizer_override,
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
            return Ok(Arc::clone(be));
        }
        let be = CudaBackend::new(self.budget_bytes)?;
        self.baseline_context_vmm_bytes = be.allocated_vram_bytes();
        self.backend = Some(Arc::clone(&be));
        Ok(be)
    }

    fn model_vmm_bytes(&self) -> usize {
        self.backend
            .as_ref()
            .map(|b| b.allocated_vram_bytes().saturating_sub(self.baseline_context_vmm_bytes))
            .unwrap_or(0)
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

    /// Parks every resident stage except `(keep_kind, keep_digest)` to 2 MiB hugepage pinned host RAM.
    fn park_other_stages(&mut self, keep_kind: &str, keep_digest: &str) -> Result<usize> {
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

    fn park_all(&mut self) -> Result<usize> {
        self.park_other_stages("", "")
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
            "protocol_version": DKSV_VERSION,
            "pid": std::process::id(),
            "uptime_ms": self.started_at.elapsed().as_secs_f64() * 1000.0,
            "cuda_initialized": cuda_init,
            "budget_bytes": self.budget_bytes,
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
                        DEFAULT_HEADROOM_BYTES,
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
                        st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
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
                            let fc_eng = MiniMaxH3FunControlEngine::load(&be, &c_canon)?;
                            self.h3_fun_control_engines.insert(
                                c_dig.clone(),
                                CachedStage {
                                    path: c_canon,
                                    digest: c_dig.clone(),
                                    engine: fc_eng,
                                },
                            );
                        } else if let Some(cst) = self.h3_fun_control_engines.get_mut(&c_dig) {
                            if cst.engine.is_parked() {
                                cst.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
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
                    let r = st.engine.refine_text_embeds(&qwen_hidden, text_len)?;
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
        let freed = self.park_other_stages("unified_diffusion", &digest)?;
        let cache_hit = self.unified_diffusion_engines.contains_key(&digest);
        if !cache_hit {
            let model = load_any_diffusion_model(&be, &canon)?;
            self.unified_diffusion_engines.insert(
                digest.clone(),
                CachedStage {
                    path: canon.clone(),
                    digest: digest.clone(),
                    engine: model,
                },
            );
        } else if let Some(st) = self.unified_diffusion_engines.get_mut(&digest) {
            if st.engine.is_parked() {
                st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
            }
        }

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
    /// or `2..=8` GPUs (`UniversalMultiGpuEngine` in `auto`, `guidance`, or `window` mode).
    fn handle_diffusion_sample(
        &mut self,
        req: &Value,
        pview: &PayloadView<'_>,
        resp_payload: &mut PayloadBuilder,
        t_req: Instant,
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

        let sigmas: Vec<f32> = if let Some((_, s_vec)) =
            pview.optional_f32_or_ipc("sigmas", Some((&be, &mut ipc_scope)))?
        {
            s_vec
        } else if let Some(arr) = req.get("sigmas").and_then(|v| v.as_array()) {
            let mut v = Vec::with_capacity(arr.len());
            for item in arr {
                v.push(
                    item.as_f64()
                        .context("Non-numeric entry in header 'sigmas'")?
                        as f32,
                );
            }
            v
        } else {
            bail!("diffusion_sample requires 'sigmas' array in header or payload");
        };

        let sampler = parse_sampler_kind_str(
            req.get("sampler")
                .and_then(|v| v.as_str())
                .unwrap_or("euler"),
        )?;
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

        let device_ordinals: Option<Vec<usize>> =
            if let Some(arr) = req.get("device_ordinals").and_then(|v| v.as_array()) {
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
        let num_gpus = device_ordinals
            .as_ref()
            .map(|o| o.len())
            .unwrap_or_else(|| {
                req.get("num_gpus")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(1) as usize
            })
            .max(1);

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

        let t_exec = Instant::now();
        let (family, out_c, cache_hit, freed, sample_res) = if num_gpus >= 2 {
            let freed = self.park_all()?;
            let mgpu_mode = parse_mgpu_mode_str(
                req.get("mgpu_mode")
                    .and_then(|v| v.as_str())
                    .unwrap_or("auto"),
            )?;
            let ords: Vec<usize> = device_ordinals.unwrap_or_else(|| (0..num_gpus).collect());
            let mgpu_key = format!("{digest}:ords={:?}", ords);
            let hit = self.mgpu_diffusion_engines.contains_key(&mgpu_key);
            if !hit {
                let eng =
                    UniversalMultiGpuEngine::spawn_on_devices(&ords, self.budget_bytes, &canon)?;
                self.mgpu_diffusion_engines.insert(
                    mgpu_key.clone(),
                    CachedStage {
                        path: canon.clone(),
                        digest: digest.clone(),
                        engine: eng,
                    },
                );
            }
            let st = self.mgpu_diffusion_engines.get(&mgpu_key).unwrap();
            if let Some(hooks_val) = req.get("adapter_hooks") {
                let hooks = parse_adapter_hooks_json(hooks_val)?;
                st.engine.attach_adapter_hooks(hooks)?;
            }
            if clear_cs {
                st.engine.clear_control_slots()?;
            }
            if let Some(slots) = parsed_control_slots {
                st.engine.attach_control_slots(slots)?;
            }
            let res = st.engine.sample_f32(
                mgpu_mode,
                sampler,
                init_x,
                shape,
                &sigmas,
                &pos_cond,
                neg_cond.as_ref(),
                cfg_scale,
                &window_layers,
            )?;
            (
                st.engine.family_kind(),
                st.engine.out_channels(),
                hit,
                freed,
                res,
            )
        } else {
            let freed = self.park_other_stages("unified_diffusion", &digest)?;
            let hit = self.unified_diffusion_engines.contains_key(&digest);
            if !hit {
                let model = load_any_diffusion_model(&be, &canon)?;
                self.unified_diffusion_engines.insert(
                    digest.clone(),
                    CachedStage {
                        path: canon.clone(),
                        digest: digest.clone(),
                        engine: model,
                    },
                );
            } else if let Some(st) = self.unified_diffusion_engines.get_mut(&digest) {
                if st.engine.is_parked() {
                    st.engine.resume_on_gpu(DEFAULT_HEADROOM_BYTES)?;
                }
            }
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
            let res = sample_diffusion_model_f32(
                st.engine.as_mut(),
                sampler,
                init_x,
                shape,
                &sigmas,
                &pos_cond,
                neg_cond.as_ref(),
                cfg_scale,
                &window_layers,
            )?;
            (fam, oc, hit, freed, res)
        };
        let exec_ms = t_exec.elapsed().as_secs_f64() * 1000.0;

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
                be.h2d_copy_sync(out_ptr, &raw_out)?;
            }
            zero_copy_out = true;
        } else {
            let stream_tag = if family.is_video_3d() || input_was_5d {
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
        drop(ipc_scope);

        Ok(json!({
            "ok": true,
            "op": "diffusion_sample",
            "family": family.as_str(),
            "asset_digest": digest,
            "num_gpus": num_gpus,
            "steps": sigmas.len().saturating_sub(1),
            "engine_cache_hit": cache_hit,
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
        self.park_other_stages("clip", &digest)?;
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
                let err_hdr = json!({
                    "ok": false,
                    "error": format!("{err:#}"),
                });
                let empty = PayloadBuilder::new();
                write_wire_frame(&mut stream, err_hdr, &empty)?;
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

    let mut state = DaemonState::new(args.budget_gib, args.qwen_tokenizer_override_path());
    if args.eager_cuda_init {
        let _ = state.ensure_backend()?;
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
            println!("[dinkster-serve] Ready on {endpoint} (budget={:.2} GiB)", args.budget_gib);
            let _ = std::io::stdout().flush();

            for conn in listener.incoming() {
                match conn {
                    Ok(stream) => {
                        if serve_stream(stream, &mut state)? {
                            break;
                        }
                    }
                    Err(e) => eprintln!("[dinkster-serve] Unix accept error: {e}"),
                }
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
        println!("[dinkster-serve] Ready on {endpoint} (budget={:.2} GiB)", args.budget_gib);
        let _ = std::io::stdout().flush();

        for conn in listener.incoming() {
            match conn {
                Ok(stream) => {
                    let _ = stream.set_nodelay(true);
                    if serve_stream(stream, &mut state)? {
                        break;
                    }
                }
                Err(e) => eprintln!("[dinkster-serve] TCP accept error: {e}"),
            }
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
}
