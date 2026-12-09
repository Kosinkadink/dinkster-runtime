//! Binary `DKSV` Wire Protocol, Tensor Payloads, and Request Envelope Parsers.

use super::*;

pub(super) fn default_stream_name() -> String {
    "default".to_string()
}

pub(super) fn is_zero_usize(v: &usize) -> bool {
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

pub(super) fn wire_dtype_byte_size(dt: &str) -> Result<usize> {
    match dt {
        "f32" | "u32" => Ok(4),
        "bf16" | "f16" => Ok(2),
        "i64" => Ok(8),
        "u8" => Ok(1),
        other => bail!("Unsupported WireTensorDesc dtype '{other}'"),
    }
}

pub(super) fn wire_dtype_to_hal(dt: &str) -> Result<DType> {
    match dt {
        "f32" => Ok(DType::F32),
        "bf16" => Ok(DType::BF16),
        "f16" => Ok(DType::F16),
        other => bail!("Unsupported GPU floating dtype '{other}' (expected f32, bf16, or f16)"),
    }
}

pub(super) fn encode_f32_to_wire_bytes(vals: &[f32], dt: &str) -> Result<Vec<u8>> {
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

pub(super) fn parse_adapter_hooks_json(val: &Value) -> Result<Vec<AdapterHookSpec>> {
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

pub(super) fn parse_hook_interp_opt(s: Option<&str>) -> Result<Option<HookInterpolation>> {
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

pub(super) fn parse_control_weights_json(val: &Value) -> Result<ControlWeights> {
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

pub(super) fn parse_latent_keyframes_json(val: &Value) -> Result<ControlLatentKeyframeGroup> {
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

pub(super) fn parse_control_envelope_json(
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

pub(super) fn parse_control_slots_from_request(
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
            gligen_boxes: {
                let mut gboxes = Vec::new();
                if let Some(arr) = item.get("gligen_boxes").and_then(|v| v.as_array()) {
                    let emb_tensor_name = item
                        .get("gligen_embeds_tensor")
                        .and_then(|v| v.as_str())
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("control_slot_{i}_gligen_embeds"));
                    let emb_pack = pview.optional_f32_or_ipc(&emb_tensor_name, Some((be, ipc_scope)))?;
                    for (bi, b_obj) in arr.iter().enumerate() {
                        let coords = if let Some(ca) = b_obj
                            .get("box")
                            .or_else(|| b_obj.get("box_xyxy"))
                            .and_then(|v| v.as_array())
                        {
                            if ca.len() >= 4 {
                                [
                                    ca[0].as_f64().unwrap_or(0.0) as f32,
                                    ca[1].as_f64().unwrap_or(0.0) as f32,
                                    ca[2].as_f64().unwrap_or(1.0) as f32,
                                    ca[3].as_f64().unwrap_or(1.0) as f32,
                                ]
                            } else {
                                [0.0, 0.0, 1.0, 1.0]
                            }
                        } else {
                            [0.0, 0.0, 1.0, 1.0]
                        };
                        let emb = if let Some(ea) = b_obj.get("embed").and_then(|v| v.as_array()) {
                            ea.iter().map(|v| v.as_f64().unwrap_or(0.0) as f32).collect()
                        } else if let Some((ref sh, ref flat)) = emb_pack {
                            let kd = *sh.last().unwrap_or(&768);
                            let start = bi * kd;
                            let end = (start + kd).min(flat.len());
                            if start < end {
                                flat[start..end].to_vec()
                            } else {
                                Vec::new()
                            }
                        } else {
                            Vec::new()
                        };
                        gboxes.push(dinkster_models::image_backbones_ext::GligenBoxPrompt {
                            box_xyxy_norm: coords,
                            positive_embed_f32: emb,
                        });
                    }
                }
                gboxes
            },
        });
    }
    Ok(out)
}

pub(super) fn parse_fuse_kind(s: Option<&str>) -> Result<ContextFuseKind> {
    match s.unwrap_or("pyramid") {
        "pyramid" | "linear" => Ok(ContextFuseKind::Pyramid),
        "flat" | "uniform" => Ok(ContextFuseKind::Flat),
        "overlap_linear" | " relative" | "overlap-linear" => Ok(ContextFuseKind::OverlapLinear),
        other => bail!("Unsupported window fuse method '{other}'"),
    }
}

pub(super) fn parse_window_layers_json(val: &Value) -> Result<Vec<WindowPlanLayer>> {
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

pub(super) fn parse_sampler_kind_str(s: &str) -> Result<SamplerKind> {
    let norm = s.trim().replace('-', "_");
    SamplerKind::from_name(&norm)
}

pub(super) fn parse_mgpu_mode_str(s: &str) -> Result<MultiGpuDiffusionMode> {
    match s.to_ascii_lowercase().as_str() {
        "auto" => Ok(MultiGpuDiffusionMode::Auto),
        "guidance" | "cfg" => Ok(MultiGpuDiffusionMode::Guidance),
        "window" | "multidiffusion" | "context_windows" => Ok(MultiGpuDiffusionMode::Window),
        other => bail!("Unsupported mgpu_mode '{other}' (expected auto, guidance, or window)"),
    }
}

pub(super) fn parse_attn_cfg(req: &Value) -> AttentionConfig {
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

pub(super) fn build_diffusion_cond_from_view(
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

pub(super) fn decode_bytes_to_f32(desc: &WireTensorDesc, bytes: &[u8]) -> Result<Vec<f32>> {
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

pub(super) fn hash_token_prefix(ids: &[i64], tags: &[i64]) -> u64 {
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

