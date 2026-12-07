//! Zero-copy `.safetensors` mmap reader/writer + `<prefix>.comfy_quant` & LoRA parser.

use anyhow::{bail, Context, Result};
use dinkster_hal::DType;
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use serde::Deserialize;
use serde_json::Value;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone)]
pub struct TensorMeta {
    pub name: String,
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data_start: usize,
    pub data_end: usize,
}

impl TensorMeta {
    pub fn numel(&self) -> usize {
        self.shape.iter().copied().product()
    }

    pub fn byte_len(&self) -> usize {
        self.data_end - self.data_start
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct ComfyQuantConfig {
    pub format: String,
    #[serde(default)]
    pub convrot: bool,
    #[serde(default = "default_convrot_group")]
    pub convrot_groupsize: usize,
    #[serde(default)]
    pub full_precision_matrix_mult: bool,
}

fn default_convrot_group() -> usize {
    256
}

#[derive(Debug, Clone)]
pub enum QuantSpec {
    Unquantized(DType),
    Int8Tensorwise {
        convrot_groupsize: usize, // 0 if convrot == false
    },
    Float8E4M3 {
        full_precision_mm: bool,
    },
}

pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    header_offset: usize,
    metadata: HashMap<String, String>,
    tensors: HashMap<String, TensorMeta>,
}

impl SafetensorsFile {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        if mmap.len() < 8 {
            bail!("Safetensors file too small: {}", path.display());
        }
        let hdr_len = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let header_offset = 8 + hdr_len;
        if mmap.len() < header_offset {
            bail!("Safetensors header truncated: {}", path.display());
        }
        let raw_json: HashMap<String, Value> = serde_json::from_slice(&mmap[8..header_offset])
            .with_context(|| format!("Invalid safetensors header JSON in {}", path.display()))?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::with_capacity(raw_json.len());
        for (name, val) in raw_json {
            if name == "__metadata__" {
                if let Some(obj) = val.as_object() {
                    for (mk, mv) in obj {
                        if let Some(ms) = mv.as_str() {
                            metadata.insert(mk.clone(), ms.to_string());
                        }
                    }
                }
                continue;
            }
            let dtype_str = val
                .get("dtype")
                .and_then(Value::as_str)
                .with_context(|| format!("Missing dtype for {name}"))?;
            let dtype = match dtype_str {
                "F32" => DType::F32,
                "F16" => DType::F16,
                "BF16" => DType::BF16,
                "I8" => DType::I8,
                "U8" => DType::U8,
                "I32" => DType::I32,
                "F8_E4M3" => DType::F8E4M3,
                "I64" => DType::I32, // handled via raw bytes when reading token_ids
                other => bail!("Unsupported safetensors dtype {other} on tensor {name}"),
            };
            let shape: Vec<usize> = val
                .get("shape")
                .and_then(Value::as_array)
                .with_context(|| format!("Missing shape for {name}"))?
                .iter()
                .map(|x| x.as_u64().unwrap() as usize)
                .collect();
            let offsets = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .with_context(|| format!("Missing data_offsets for {name}"))?;
            let s = offsets[0].as_u64().unwrap() as usize;
            let e = offsets[1].as_u64().unwrap() as usize;
            tensors.insert(
                name.clone(),
                TensorMeta {
                    name,
                    dtype,
                    shape,
                    data_start: s,
                    data_end: e,
                },
            );
        }

        Ok(Self {
            path,
            mmap,
            header_offset,
            metadata,
            tensors,
        })
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn meta(&self, name: &str) -> Result<&TensorMeta> {
        self.tensors
            .get(name)
            .with_context(|| format!("Missing tensor '{name}' in {}", self.path.display()))
    }

    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    pub fn bytes(&self, name: &str) -> Result<&[u8]> {
        let m = self.meta(name)?;
        Ok(&self.mmap[self.header_offset + m.data_start..self.header_offset + m.data_end])
    }

    /// Reads any floating or integer tensor on CPU and converts to `Vec<f32>`.
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        let out = match m.dtype {
            DType::F32 => bytemuck::cast_slice::<u8, f32>(raw).to_vec(),
            DType::F16 => bytemuck::cast_slice::<u8, f16>(raw)
                .iter()
                .map(|x| x.to_f32())
                .collect(),
            DType::BF16 => bytemuck::cast_slice::<u8, bf16>(raw)
                .iter()
                .map(|x| x.to_f32())
                .collect(),
            DType::I8 => raw.iter().map(|&b| (b as i8) as f32).collect(),
            other => bail!("Cannot convert {name} ({other:?}) directly to f32 vec"),
        };
        Ok(out)
    }

    pub fn read_bf16_bytes(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        match m.dtype {
            DType::BF16 => Ok(std::borrow::Cow::Borrowed(raw)),
            DType::F32 => {
                let f = bytemuck::cast_slice::<u8, f32>(raw);
                let b: Vec<bf16> = f.iter().map(|&x| bf16::from_f32(x)).collect();
                Ok(std::borrow::Cow::Owned(bytemuck::cast_slice(&b).to_vec()))
            }
            DType::F16 => {
                let f = bytemuck::cast_slice::<u8, f16>(raw);
                let b: Vec<bf16> = f.iter().map(|x| bf16::from_f32(x.to_f32())).collect();
                Ok(std::borrow::Cow::Owned(bytemuck::cast_slice(&b).to_vec()))
            }
            other => bail!("Cannot convert {name} ({other:?}) to bf16"),
        }
    }

    pub fn read_f16_bytes(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        match m.dtype {
            DType::F16 => Ok(std::borrow::Cow::Borrowed(raw)),
            DType::F32 => {
                let f = bytemuck::cast_slice::<u8, f32>(raw);
                let h: Vec<f16> = f.iter().map(|&x| f16::from_f32(x)).collect();
                Ok(std::borrow::Cow::Owned(bytemuck::cast_slice(&h).to_vec()))
            }
            DType::BF16 => {
                let b = bytemuck::cast_slice::<u8, bf16>(raw);
                let h: Vec<f16> = b.iter().map(|x| f16::from_f32(x.to_f32())).collect();
                Ok(std::borrow::Cow::Owned(bytemuck::cast_slice(&h).to_vec()))
            }
            other => bail!("Cannot convert {name} ({other:?}) to f16"),
        }
    }

    pub fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>> {
        let raw = self.bytes(name)?;
        Ok(bytemuck::cast_slice::<u8, i64>(raw).to_vec())
    }

    pub fn module_quant_spec(&self, prefix: &str) -> Result<QuantSpec> {
        let q_key = format!("{prefix}.comfy_quant");
        if self.contains(&q_key) {
            let raw = self.bytes(&q_key)?;
            let cfg: ComfyQuantConfig = serde_json::from_slice(raw)
                .with_context(|| format!("Invalid comfy_quant JSON at {q_key}"))?;
            match cfg.format.as_str() {
                "int8_tensorwise" => Ok(QuantSpec::Int8Tensorwise {
                    convrot_groupsize: if cfg.convrot { cfg.convrot_groupsize } else { 0 },
                }),
                "float8_e4m3fn" => Ok(QuantSpec::Float8E4M3 {
                    full_precision_mm: cfg.full_precision_matrix_mult,
                }),
                other => bail!("Unsupported comfy_quant format '{other}' at {q_key}"),
            }
        } else {
            let w_meta = self.meta(&format!("{prefix}.weight"))?;
            Ok(QuantSpec::Unquantized(w_meta.dtype))
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoraPair<'a> {
    pub lora_a_bytes: &'a [u8],
    pub lora_a_dtype: DType,
    pub lora_b_bytes: &'a [u8],
    pub lora_b_dtype: DType,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub scale: f32, // strength * (alpha / rank)
}

pub struct LoraArchive {
    st: SafetensorsFile,
    strength: f32,
}

impl LoraArchive {
    pub fn open(path: impl AsRef<Path>, strength: f32) -> Result<Self> {
        Ok(Self {
            st: SafetensorsFile::open(path)?,
            strength,
        })
    }

    /// Looks up a ComfyUI LoRA pair for `module_prefix` (tries `diffusion_model.<prefix>`, `model.diffusion_model.<prefix>`, and `<prefix>`).
    pub fn get_pair(&self, module_prefix: &str) -> Result<Option<LoraPair<'_>>> {
        let bare = module_prefix
            .strip_prefix("model.diffusion_model.")
            .or_else(|| module_prefix.strip_prefix("diffusion_model."))
            .unwrap_or(module_prefix);
        for cand in [
            format!("diffusion_model.{bare}"),
            format!("model.diffusion_model.{bare}"),
            bare.to_string(),
        ] {
            let a_key = if self.st.contains(&format!("{cand}.lora_A.weight")) {
                Some((
                    format!("{cand}.lora_A.weight"),
                    format!("{cand}.lora_B.weight"),
                    format!("{cand}.alpha"),
                ))
            } else if self.st.contains(&format!("{cand}.lora_down.weight")) {
                Some((
                    format!("{cand}.lora_down.weight"),
                    format!("{cand}.lora_up.weight"),
                    format!("{cand}.alpha"),
                ))
            } else {
                None
            };

            if let Some((ak, bk, alphak)) = a_key {
                let am = self.st.meta(&ak)?;
                let bm = self.st.meta(&bk)?;
                let rank = am.shape[0];
                let in_features = am.shape[1];
                let out_features = bm.shape[0];
                let alpha = if self.st.contains(&alphak) {
                    self.st.read_f32_vec(&alphak)?[0]
                } else {
                    rank as f32
                };
                return Ok(Some(LoraPair {
                    lora_a_bytes: self.st.bytes(&ak)?,
                    lora_a_dtype: am.dtype,
                    lora_b_bytes: self.st.bytes(&bk)?,
                    lora_b_dtype: bm.dtype,
                    rank,
                    in_features,
                    out_features,
                    scale: self.strength * (alpha / rank as f32),
                }));
            }
        }
        Ok(None)
    }
}

pub fn write_f32_safetensors(path: impl AsRef<Path>, tensors: &[(&str, &[usize], &[f32])]) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    for (name, shape, data) in tensors {
        let byte_len = std::mem::size_of_val(*data);
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_string(), Value::String("F32".to_string()));
        entry.insert(
            "shape".to_string(),
            Value::Array(shape.iter().map(|&s| Value::from(s as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(offset as u64), Value::from((offset + byte_len) as u64)]),
        );
        header_map.insert((*name).to_string(), Value::Object(entry));
        offset += byte_len;
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut f = File::create(path)?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for (_, _, data) in tensors {
        f.write_all(bytemuck::cast_slice(data))?;
    }
    Ok(())
}

/// Exact CRC32 seed matching `dinkster_inference/utils.py:string_to_seed("diffusion_model.{key}.weight")`.
pub fn deterministic_layer_seed(key: &str) -> u64 {
    let bare = key
        .strip_prefix("model.diffusion_model.")
        .or_else(|| key.strip_prefix("diffusion_model."))
        .unwrap_or(key);
    let full = format!("diffusion_model.{bare}.weight");
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in full.as_bytes() {
        crc ^= b as u32;
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    (crc ^ 0xFFFF_FFFF) as u64
}
