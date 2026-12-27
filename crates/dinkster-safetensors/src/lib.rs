//! Zero-copy `.safetensors`, `.gguf` v2/v3, & safe weights-only PyTorch `.ckpt`/`.pt`/`.pth` mmap reader/writer + `<prefix>.comfy_quant` & LoRA parser.

mod ckpt;
pub mod dkst;
pub mod gguf;
#[cfg(windows)]
mod windows_storage;

use anyhow::{bail, Context, Result};
use dinkster_hal::DType;
use half::{bf16, f16};
use memmap2::{Mmap, MmapOptions};
use rayon::prelude::*;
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
    #[serde(default = "default_w4_group")]
    pub group_size: usize,
    #[serde(default = "default_mxfp8_block")]
    pub block_size: usize,
    #[serde(default)]
    pub orig_shape: Option<Vec<usize>>,
    #[serde(default)]
    pub full_precision_matrix_mult: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct QuantizationMetadataRoot {
    #[serde(default)]
    layers: HashMap<String, ComfyQuantConfig>,
}

fn default_convrot_group() -> usize {
    256
}

fn default_w4_group() -> usize {
    16
}

fn default_mxfp8_block() -> usize {
    32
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
    MxFp8 {
        block_size: usize,
        full_precision_mm: bool,
        orig_shape: Option<[usize; 2]>,
    },
    NvFp4 {
        full_precision_mm: bool,
    },
    TelaW4A8 {
        group_size: usize,
        rank: usize,
    },
    AsymW4A8Int8 {
        group_size: usize,
        convrot_groupsize: usize,
        bits: usize,
    },
    Gguf {
        ggml_type: u32,
    },
}

pub type WeightArchive = SafetensorsFile;

// Tela exports both mixed prefixes and self-contained, fully prefixed NVFP4 files.
// Normalize after reading either header representation, leaving the sidecar in file order.
fn normalize_tela_names(
    metadata: &HashMap<String, String>,
    tensors: &mut HashMap<String, TensorMeta>,
) -> Result<()> {
    let format = metadata.get("format").map(String::as_str);
    if !matches!(format, Some("tela_w4a4_v1" | "nvfp4")) {
        return Ok(());
    }
    let self_contained = format == Some("nvfp4")
        && metadata.get("self_contained").is_some_and(|v| v == "true")
        && metadata.get("cache_tag").is_some_and(|tag| tag.contains("nvfp4_hsvd"));
    if !self_contained && !tensors.keys().any(|k| k.starts_with("blocks.")) {
        return Ok(());
    }
    for (key, mut meta) in std::mem::take(tensors) {
        if let Some(bare) = key.strip_prefix("model.diffusion_model.").or_else(|| key.strip_prefix("diffusion_model.")) {
            meta.name = bare.to_owned();
        }
        if tensors.insert(meta.name.clone(), meta).is_some() {
            bail!("Conflicting Tela diffusion tensor names at {key}");
        }
    }
    Ok(())
}

pub struct SafetensorsFile {
    path: PathBuf,
    mmap: Mmap,
    header_offset: usize,
    metadata: HashMap<String, String>,
    layer_quant_map: HashMap<String, ComfyQuantConfig>,
    tensors: HashMap<String, TensorMeta>,
    owned_tensors: HashMap<String, Vec<u8>>,
    ggml_types: HashMap<String, u32>,
    gguf_spiece_vocab: Option<Vec<(String, f32, u32)>>,
    has_non_f32_weights: bool,
    /// What readers have taken from the file, once it is listed as open.
    mapping_use: Option<std::sync::Arc<MappingUse>>,
}

fn detect_has_non_f32_weights(
    layer_quant_map: &HashMap<String, ComfyQuantConfig>,
    tensors: &HashMap<String, TensorMeta>,
    ggml_types: &HashMap<String, u32>,
) -> bool {
    if !layer_quant_map.is_empty() || !ggml_types.is_empty() {
        return true;
    }
    tensors.iter().any(|(k, m)| {
        k.ends_with(".comfy_quant")
            || k.ends_with(".weight_scale")
            || k.ends_with(".scale_weight")
            || (k.ends_with(".weight") && m.dtype != DType::F32)
    })
}

impl SafetensorsFile {
    fn configured_dkst_cache_dir() -> Option<PathBuf> {
        if let Ok(d) = std::env::var("DK_DKST_CACHE_DIR") {
            let trimmed = d.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed));
            }
        }
        if let Ok(es) = std::env::var("DK_ENGINE_STATE_DIR") {
            let trimmed = es.trim();
            if !trimmed.is_empty() {
                return Some(PathBuf::from(trimmed).join("dkst-cache"));
            }
        }
        None
    }

    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let cache_dir = Self::configured_dkst_cache_dir();
        Self::open_inner(path.as_ref(), cache_dir.as_deref()).map(|(st, _)| st)
    }

    /// Opens a weight archive using an explicit `.dkst` fast-mmap sidecar cache directory.
    /// Returns `(SafetensorsFile, dkst_cache_hit)`.
    pub fn open_with_dkst_cache(
        path: impl AsRef<Path>,
        cache_dir: impl AsRef<Path>,
    ) -> Result<(Self, bool)> {
        Self::open_inner(path.as_ref(), Some(cache_dir.as_ref()))
    }

    /// Lists the file's mapping for `release_open_file_pages` and the read-ahead. A file
    /// that is already open shares its record of what readers took with this mapping.
    fn listed(mut self, file: File) -> Self {
        if !self.mmap.is_empty() {
            let identity = file_identity(&file);
            let mut open = OPEN_MAPPINGS.lock().unwrap();
            let mapping_use = open
                .iter()
                .find(|m| {
                    identity.is_some()
                        && m.used.identity == identity
                        && m.used.len == self.mmap.len()
                })
                .map(|m| std::sync::Arc::clone(&m.used))
                .unwrap_or_else(|| {
                    std::sync::Arc::new(MappingUse::new(
                        self.mmap.len(),
                        self.path.clone(),
                        identity,
                        &file,
                    ))
                });
            open.push(OpenMapping {
                addr: self.mmap.as_ptr() as usize,
                used: std::sync::Arc::clone(&mapping_use),
                #[cfg(windows)]
                file: std::sync::Arc::new(WindowsReader::new(file)),
            });
            drop(open);
            self.mapping_use = Some(mapping_use);
            #[cfg(unix)]
            if let Ok(mut unopened) = READ_AHEAD_UNOPENED.lock() {
                if !unopened.is_empty() {
                    if let Ok(canonical) = std::fs::canonicalize(&self.path) {
                        unopened.retain(|(p, _)| *p != canonical);
                    }
                }
            }
        }
        self
    }

    fn open_inner(path: &Path, dkst_cache_dir: Option<&Path>) -> Result<(Self, bool)> {
        let path = path.to_path_buf();
        let file = File::open(&path).with_context(|| format!("Failed to open {}", path.display()))?;
        let mmap = unsafe { MmapOptions::new().map(&file)? };
        let (archive, hit) = Self::parse_mapping(path, mmap, dkst_cache_dir)?;
        Ok((archive.listed(file), hit))
    }

    fn parse_mapping(path: PathBuf, mmap: Mmap, dkst_cache_dir: Option<&Path>) -> Result<(Self, bool)> {
        if mmap.len() < 8 {
            bail!("Weight archive file too small: {}", path.display());
        }

        // Zero-copy GGUF v2/v3 archive detection (`b"GGUF"`)
        if mmap.len() >= 4 && &mmap[0..4] == b"GGUF" {
            let parsed = gguf::parse_gguf_mmap(&path, &mmap)?;
            let has_non_f32_weights = detect_has_non_f32_weights(
                &HashMap::new(),
                &parsed.tensors,
                &parsed.ggml_types,
            );
            return Ok((
                Self {
                    path,
                    mmap,
                    header_offset: parsed.data_offset,
                    metadata: parsed.metadata,
                    layer_quant_map: HashMap::new(),
                    tensors: parsed.tensors,
                    owned_tensors: HashMap::new(),
                    ggml_types: parsed.ggml_types,
                    gguf_spiece_vocab: parsed.spiece_vocab,
                    has_non_f32_weights,
                    mapping_use: None,
                },
                false,
            ));
        }

        // Safe zero-code-execution PyTorch `.ckpt` / `.pt` / `.pth` ZIP archive detection (`PK\x03\x04`)
        if mmap.len() >= 4 && mmap[0..4] == [0x50, 0x4b, 0x03, 0x04] {
            let (tensors, owned_tensors) = ckpt::parse_pytorch_zip_ckpt(&path, &mmap)?;
            let mut metadata = HashMap::new();
            metadata.insert("__format__".to_string(), "pytorch_zip_ckpt".to_string());
            let empty_qm = HashMap::new();
            let empty_gt = HashMap::new();
            let has_non_f32_weights = detect_has_non_f32_weights(&empty_qm, &tensors, &empty_gt);
            return Ok((
                Self {
                    path,
                    mmap,
                    header_offset: 0,
                    metadata,
                    layer_quant_map: empty_qm,
                    tensors,
                    owned_tensors,
                    ggml_types: empty_gt,
                    gguf_spiece_vocab: None,
                    has_non_f32_weights,
                    mapping_use: None,
                },
                false,
            ));
        }

        // Safe zero-code-execution legacy PyTorch (< 1.6) non-ZIP `.pt` / `.pth` detection (`PROTO 2..5`)
        if mmap.len() >= 16 && mmap[0] == 0x80 && (2..=5).contains(&mmap[1]) {
            let (tensors, owned_tensors) = ckpt::parse_pytorch_legacy_ckpt(&path, &mmap)?;
            let mut metadata = HashMap::new();
            metadata.insert("__format__".to_string(), "pytorch_legacy_ckpt".to_string());
            let empty_qm = HashMap::new();
            let empty_gt = HashMap::new();
            let has_non_f32_weights = detect_has_non_f32_weights(&empty_qm, &tensors, &empty_gt);
            return Ok((
                Self {
                    path,
                    mmap,
                    header_offset: 0,
                    metadata,
                    layer_quant_map: empty_qm,
                    tensors,
                    owned_tensors,
                    ggml_types: empty_gt,
                    gguf_spiece_vocab: None,
                    has_non_f32_weights,
                    mapping_use: None,
                },
                false,
            ));
        }

        let dkst_fp = if let Some(cdir) = dkst_cache_dir {
            if let Ok((canon, sz, mt, ph)) = dkst::source_fingerprint(&path, &mmap) {
                let sc_path = dkst::sidecar_path_for(cdir, &canon, sz, mt);
                if let Some(mut hit) =
                    dkst::try_read_dkst_sidecar(&sc_path, &canon, sz, mt, ph, mmap.len())
                {
                    normalize_tela_names(&hit.metadata, &mut hit.tensors)?;
                    let mut layer_quant_map = HashMap::new();
                    if let Some(qm_str) = hit.metadata.get("_quantization_metadata") {
                        if let Ok(parsed) = serde_json::from_str::<QuantizationMetadataRoot>(qm_str)
                        {
                            layer_quant_map = parsed.layers;
                        }
                    }
                    let empty_gt = HashMap::new();
                    let has_non_f32_weights =
                        detect_has_non_f32_weights(&layer_quant_map, &hit.tensors, &empty_gt);
                    return Ok((
                        Self {
                            path,
                            mmap,
                            header_offset: hit.header_offset,
                            metadata: hit.metadata,
                            layer_quant_map,
                            tensors: hit.tensors,
                            owned_tensors: HashMap::new(),
                            ggml_types: empty_gt,
                            gguf_spiece_vocab: None,
                            has_non_f32_weights,
                            mapping_use: None,
                        },
                        true,
                    ));
                }
                Some((sc_path, canon, sz, mt, ph))
            } else {
                None
            }
        } else {
            None
        };

        let hdr_len_u64 = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
        const MAX_SAFETENSORS_HEADER_BYTES: u64 = 256 * 1024 * 1024;
        if hdr_len_u64 > MAX_SAFETENSORS_HEADER_BYTES {
            bail!(
                "Safetensors header length {} exceeds 256 MiB sanity limit in {}",
                hdr_len_u64,
                path.display()
            );
        }
        let hdr_len = hdr_len_u64 as usize;
        let header_offset = 8usize
            .checked_add(hdr_len)
            .with_context(|| format!("Safetensors header offset overflow in {}", path.display()))?;
        if mmap.len() < header_offset {
            bail!("Safetensors header truncated: {}", path.display());
        }
        let raw_json: HashMap<String, Value> = serde_json::from_slice(&mmap[8..header_offset])
            .with_context(|| format!("Invalid safetensors header JSON in {}", path.display()))?;

        let mut metadata = HashMap::new();
        let mut tensors = HashMap::with_capacity(raw_json.len().min(65536));
        let data_payload_len = mmap.len() - header_offset;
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
                "U8" | "BOOL" => DType::U8,
                "I32" | "U32" => DType::I32,
                "F8_E4M3" => DType::F8E4M3,
                "I64" | "U64" => DType::I32, // handled via raw bytes when reading token_ids
                "I16" | "U16" | "F64" => DType::U8,
                other => bail!("Unsupported safetensors dtype {other} on tensor {name}"),
            };
            let shape_arr = val
                .get("shape")
                .and_then(Value::as_array)
                .with_context(|| format!("Missing shape for {name}"))?;
            let mut shape = Vec::with_capacity(shape_arr.len().min(16));
            let mut numel_check = 1usize;
            for x in shape_arr {
                let d_u64 = x
                    .as_u64()
                    .with_context(|| format!("Non-unsigned-integer dim in shape for {name}"))?;
                let d = usize::try_from(d_u64)
                    .with_context(|| format!("Shape dim overflow for {name}"))?;
                numel_check = numel_check
                    .checked_mul(d)
                    .with_context(|| format!("Shape element product overflow for {name}"))?;
                shape.push(d);
            }
            let _ = numel_check;
            let offsets = val
                .get("data_offsets")
                .and_then(Value::as_array)
                .with_context(|| format!("Missing data_offsets for {name}"))?;
            if offsets.len() != 2 {
                bail!(
                    "Invalid data_offsets length {} (expected 2) for {name}",
                    offsets.len()
                );
            }
            let s_u64 = offsets[0]
                .as_u64()
                .with_context(|| format!("Invalid start offset for {name}"))?;
            let e_u64 = offsets[1]
                .as_u64()
                .with_context(|| format!("Invalid end offset for {name}"))?;
            let s = usize::try_from(s_u64)
                .with_context(|| format!("Start offset overflow for {name}"))?;
            let e = usize::try_from(e_u64)
                .with_context(|| format!("End offset overflow for {name}"))?;
            if s > e || e > data_payload_len {
                bail!(
                    "Safetensors tensor '{name}' data_offsets [{s}..{e}] out of bounds (payload_len={data_payload_len}) in {}",
                    path.display()
                );
            }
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

        let mut layer_quant_map = HashMap::new();
        if let Some(qm_str) = metadata.get("_quantization_metadata") {
            if let Ok(parsed) = serde_json::from_str::<QuantizationMetadataRoot>(qm_str) {
                layer_quant_map = parsed.layers;
            }
        }

        if let Some((sc_path, canon, sz, mt, ph)) = dkst_fp {
            let _ = dkst::write_dkst_sidecar_atomic(
                &sc_path,
                &canon,
                sz,
                mt,
                ph,
                header_offset,
                &metadata,
                &tensors,
            );
        }

        normalize_tela_names(&metadata, &mut tensors)?;
        let empty_gt = HashMap::new();
        let has_non_f32_weights = detect_has_non_f32_weights(&layer_quant_map, &tensors, &empty_gt);

        Ok((
            Self {
                path,
                mmap,
                header_offset,
                metadata,
                layer_quant_map,
                tensors,
                owned_tensors: HashMap::new(),
                ggml_types: empty_gt,
                gguf_spiece_vocab: None,
                has_non_f32_weights,
                mapping_use: None,
            },
            false,
        ))
    }

    pub fn gguf_spiece_vocab(&self) -> Option<&[(String, f32, u32)]> {
        self.gguf_spiece_vocab.as_deref()
    }

    /// Returns `true` when the archive contains any quantized or sub-FP32 (`BF16`/`FP16`/`FP8`/`INT8`/`NVFP4`/`MXFP8`/`GGUF`)
    /// weights, indicating that any linear weight explicitly stored as `F32` was intentionally kept in full `FP32`
    /// precision (ComfyUI `manual_cast` mixed-precision semantics) rather than being a legacy all-`F32` checkpoint.
    #[inline]
    pub fn has_mixed_non_f32_weights(&self) -> bool {
        self.has_non_f32_weights
    }

    pub fn is_pytorch_ckpt(&self) -> bool {
        self.metadata.get("__format__").map(String::as_str) == Some("pytorch_zip_ckpt")
    }

    pub fn is_gguf(&self) -> bool {
        self.metadata.get("__format__").map(String::as_str) == Some("gguf")
    }

    pub fn tensor_ggml_type(&self, name: &str) -> Option<u32> {
        self.ggml_types.get(name).copied()
    }

    pub fn metadata_str(&self, key: &str) -> Option<&str> {
        self.metadata.get(key).map(String::as_str)
    }

    pub fn metadata_entries(&self) -> impl Iterator<Item = (&str, &str)> {
        self.metadata
            .iter()
            .map(|(k, v)| (k.as_str(), v.as_str()))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Share the storage probe across blocks and concurrent mappings of this checkpoint.
    pub fn fast_storage(&self) -> Option<bool> {
        let mapping = self.mapping_use.as_ref()?;
        *mapping.fast_storage.get_or_init(|| fast_storage(self.path()))
    }

    /// The addresses of the file's mapping. `bytes` hands out tensors that lie there
    /// without reading them.
    pub fn mapped_addresses(&self) -> std::ops::Range<usize> {
        let start = self.mmap.as_ptr() as usize;
        start..start + self.mmap.len()
    }

    /// Bytes `range` of the file, which lie in its mapping and are not read by this. None
    /// when the file is shorter.
    pub fn mapped_range(&self, range: std::ops::Range<usize>) -> Option<&[u8]> {
        let bytes = self.mmap.get(range.clone())?;
        if let Some(mapping_use) = &self.mapping_use {
            mapping_use.note_handed_out(range.start, range.end);
        }
        Some(bytes)
    }

    /// Bytes that `read_mapped_bytes_direct` has delivered out of this file's tensors of
    /// 64 KiB and more since it was opened, through this or any other mapping of it open at
    /// the same time. A read that fails delivers nothing and is not counted: its caller
    /// copies those bytes from the mapping. Linux and Windows; 0 elsewhere.
    pub fn reader_copied_bytes(&self) -> u64 {
        self.mapping_use.as_ref().map_or(0, |used| {
            used.reader_copied_bytes.load(std::sync::atomic::Ordering::Relaxed)
        })
    }

    /// Evicts cold OS page-cache pages backing `self.mmap` (`MADV_DONTNEED` on Unix;
    /// `VirtualUnlock` working-set trim on Windows). Essential on unified-memory hardware
    /// (`DGX Spark`, `RTX Spark`, `Apple Silicon`, `Strix Halo`) where keeping both the
    /// `.safetensors` file cache and GPU VMM weights in the same physical DRAM pool would
    /// double memory consumption.
    pub fn evict_os_page_cache(&self) {
        if self.mmap.is_empty() {
            return;
        }
        #[cfg(unix)]
        unsafe {
            let _ = self.mmap.unchecked_advise(memmap2::UncheckedAdvice::DontNeed);
        }
        #[cfg(windows)]
        {
            use std::ffi::c_void;
            type FnGetModuleHandleA = unsafe extern "system" fn(*const u8) -> *mut c_void;
            type FnGetProcAddress = unsafe extern "system" fn(*mut c_void, *const u8) -> *mut c_void;
            type FnVirtualUnlock = unsafe extern "system" fn(*const c_void, usize) -> i32;
            extern "system" {
                fn GetModuleHandleA(lpModuleName: *const u8) -> *mut c_void;
                fn GetProcAddress(hModule: *mut c_void, lpProcName: *const u8) -> *mut c_void;
            }
            let _ = (GetModuleHandleA as FnGetModuleHandleA, GetProcAddress as FnGetProcAddress);
            unsafe {
                let k32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
                if !k32.is_null() {
                    let sym = GetProcAddress(k32, b"VirtualUnlock\0".as_ptr());
                    if !sym.is_null() {
                        let unlock: FnVirtualUnlock = std::mem::transmute(sym);
                        let _ = unlock(self.mmap.as_ptr() as *const c_void, self.mmap.len());
                    }
                }
            }
        }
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
        if let Some(owned) = self.owned_tensors.get(name) {
            return Ok(owned.as_slice());
        }
        let m = self.meta(name)?;
        let (start, end) = (
            self.header_offset + m.data_start,
            self.header_offset + m.data_end,
        );
        if let Some(mapping_use) = &self.mapping_use {
            mapping_use.note_handed_out(start, end);
        }
        Ok(&self.mmap[start..end])
    }

    /// Reads any floating, integer, or GGUF-quantized tensor on CPU and converts to `Vec<f32>`.
    pub fn read_f32_vec(&self, name: &str) -> Result<Vec<f32>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        if let Some(&gt) = self.ggml_types.get(name) {
            return gguf::dequantize_gguf_to_f32(gt, raw, m.numel());
        }
        const PAR_MIN_BYTES: usize = 512 << 10;
        let out = match m.dtype {
            DType::F32 => {
                let n = raw.len() / 4;
                let mut dst = vec![0.0f32; n];
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(65536)
                        .zip(raw.par_chunks(65536 * 4))
                        .for_each(|(d, s)| {
                            for (o, c) in d.iter_mut().zip(s.chunks_exact(4)) {
                                *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            }
                        });
                } else {
                    for (o, c) in dst.iter_mut().zip(raw.chunks_exact(4)) {
                        *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                dst
            }
            DType::F16 => {
                let n = raw.len() / 2;
                let mut dst = vec![0.0f32; n];
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(65536)
                        .zip(raw.par_chunks(65536 * 2))
                        .for_each(|(d, s)| {
                            for (o, c) in d.iter_mut().zip(s.chunks_exact(2)) {
                                *o = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                            }
                        });
                } else {
                    for (o, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                        *o = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    }
                }
                dst
            }
            DType::BF16 => {
                let n = raw.len() / 2;
                let mut dst = vec![0.0f32; n];
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(65536)
                        .zip(raw.par_chunks(65536 * 2))
                        .for_each(|(d, s)| {
                            for (o, c) in d.iter_mut().zip(s.chunks_exact(2)) {
                                *o = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                            }
                        });
                } else {
                    for (o, c) in dst.iter_mut().zip(raw.chunks_exact(2)) {
                        *o = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
                    }
                }
                dst
            }
            DType::I8 => raw.iter().map(|&b| (b as i8) as f32).collect(),
            DType::F8E4M3 => raw.iter().map(|&b| fp8_e4m3fn_to_f32(b)).collect(),
            other => bail!("Cannot convert {name} ({other:?}) directly to f32 vec"),
        };
        Ok(out)
    }

    pub fn bf16_byte_len(&self, name: &str) -> Result<usize> {
        let m = self.meta(name)?;
        if self.ggml_types.contains_key(name) {
            return Ok(m.numel() * 2);
        }
        // Asking for a size must not register a tensor read with file read-ahead.
        let raw_len = m.byte_len();
        match m.dtype {
            DType::BF16 | DType::F16 => Ok(raw_len),
            DType::F32 => Ok(raw_len / 2),
            DType::F8E4M3 => Ok(raw_len * 2),
            other => bail!("Cannot convert {name} ({other:?}) to bf16"),
        }
    }

    /// Writes `BF16` bytes directly into `dst` from the memory-mapped archive in one parallel Rayon pass
    /// (`0` intermediate `Vec<u8>` heap allocations and `0` extra OS page faults for `F16`/`F32` checkpoints).
    pub fn write_bf16_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        if let Some(&gt) = self.ggml_types.get(name) {
            return gguf::write_gguf_bf16_into(gt, raw, m.numel(), dst);
        }
        const PAR_MIN_BYTES: usize = 256 << 10;
        match m.dtype {
            DType::BF16 => {
                if dst.len() != raw.len() {
                    bail!("write_bf16_into {name}: dst len {} != {}", dst.len(), raw.len());
                }
                if read_mapped_bytes_direct(dst, raw) {
                    return Ok(());
                }
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(262144)
                        .zip(raw.par_chunks(262144))
                        .for_each(|(d, s)| d.copy_from_slice(s));
                } else {
                    dst.copy_from_slice(raw);
                }
                Ok(())
            }
            DType::F16 => {
                if dst.len() != raw.len() {
                    bail!("write_bf16_into {name}: dst len {} != {}", dst.len(), raw.len());
                }
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(131072)
                        .zip(raw.par_chunks(131072))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                                let hv = f16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                                dc.copy_from_slice(&bf16::from_f32(hv.to_f32()).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in dst.chunks_exact_mut(2).zip(raw.chunks_exact(2)) {
                        let hv = f16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                        dc.copy_from_slice(&bf16::from_f32(hv.to_f32()).to_bits().to_le_bytes());
                    }
                }
                Ok(())
            }
            DType::F32 => {
                let n = raw.len() / 4;
                if dst.len() != n * 2 {
                    bail!("write_bf16_into {name}: dst len {} != {}", dst.len(), n * 2);
                }
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536 * 4))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(4)) {
                                let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in dst.chunks_exact_mut(2).zip(raw.chunks_exact(4)) {
                        let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                        dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                    }
                }
                Ok(())
            }
            DType::F8E4M3 => {
                if dst.len() != raw.len() * 2 {
                    bail!(
                        "write_bf16_into {name}: dst len {} != {}",
                        dst.len(),
                        raw.len() * 2
                    );
                }
                if raw.len() >= PAR_MIN_BYTES {
                    dst.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536))
                        .for_each(|(d, s)| {
                            for (dc, &sb) in d.chunks_exact_mut(2).zip(s.iter()) {
                                let fv = fp8_e4m3fn_to_f32(sb);
                                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, &sb) in dst.chunks_exact_mut(2).zip(raw.iter()) {
                        let fv = fp8_e4m3fn_to_f32(sb);
                        dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                    }
                }
                Ok(())
            }
            other => bail!("Cannot convert {name} ({other:?}) to bf16"),
        }
    }

    pub fn read_bf16_bytes(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        if let Some(&gt) = self.ggml_types.get(name) {
            let mut out = vec![0u8; m.numel() * 2];
            gguf::write_gguf_bf16_into(gt, raw, m.numel(), &mut out)?;
            return Ok(std::borrow::Cow::Owned(out));
        }
        const PAR_MIN_BYTES: usize = 512 << 10;
        match m.dtype {
            DType::BF16 => Ok(std::borrow::Cow::Borrowed(raw)),
            DType::F32 => {
                let n = raw.len() / 4;
                let mut out = vec![0u8; n * 2];
                if raw.len() >= PAR_MIN_BYTES {
                    out.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536 * 4))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(4)) {
                                let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in out.chunks_exact_mut(2).zip(raw.chunks_exact(4)) {
                        let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                        dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                    }
                }
                Ok(std::borrow::Cow::Owned(out))
            }
            DType::F16 => {
                let n = raw.len() / 2;
                let mut out = vec![0u8; n * 2];
                if raw.len() >= PAR_MIN_BYTES {
                    out.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536 * 2))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                                let hv = f16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                                dc.copy_from_slice(&bf16::from_f32(hv.to_f32()).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in out.chunks_exact_mut(2).zip(raw.chunks_exact(2)) {
                        let hv = f16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                        dc.copy_from_slice(&bf16::from_f32(hv.to_f32()).to_bits().to_le_bytes());
                    }
                }
                Ok(std::borrow::Cow::Owned(out))
            }
            DType::F8E4M3 => {
                let mut out = vec![0u8; raw.len() * 2];
                for (dc, &sb) in out.chunks_exact_mut(2).zip(raw.iter()) {
                    let fv = fp8_e4m3fn_to_f32(sb);
                    dc.copy_from_slice(&bf16::from_f32(fv).to_bits().to_le_bytes());
                }
                Ok(std::borrow::Cow::Owned(out))
            }
            other => bail!("Cannot convert {name} ({other:?}) to bf16"),
        }
    }

    pub fn read_f16_bytes(&self, name: &str) -> Result<std::borrow::Cow<'_, [u8]>> {
        let m = self.meta(name)?;
        let raw = self.bytes(name)?;
        if let Some(&gt) = self.ggml_types.get(name) {
            let f = gguf::dequantize_gguf_to_f32(gt, raw, m.numel())?;
            let mut out = vec![0u8; f.len() * 2];
            for (dc, &fv) in out.chunks_exact_mut(2).zip(f.iter()) {
                dc.copy_from_slice(&f16::from_f32(fv).to_bits().to_le_bytes());
            }
            return Ok(std::borrow::Cow::Owned(out));
        }
        const PAR_MIN_BYTES: usize = 512 << 10;
        match m.dtype {
            DType::F16 => Ok(std::borrow::Cow::Borrowed(raw)),
            DType::F32 => {
                let n = raw.len() / 4;
                let mut out = vec![0u8; n * 2];
                if raw.len() >= PAR_MIN_BYTES {
                    out.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536 * 4))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(4)) {
                                let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                dc.copy_from_slice(&f16::from_f32(fv).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in out.chunks_exact_mut(2).zip(raw.chunks_exact(4)) {
                        let fv = f32::from_le_bytes([sc[0], sc[1], sc[2], sc[3]]);
                        dc.copy_from_slice(&f16::from_f32(fv).to_bits().to_le_bytes());
                    }
                }
                Ok(std::borrow::Cow::Owned(out))
            }
            DType::BF16 => {
                let n = raw.len() / 2;
                let mut out = vec![0u8; n * 2];
                if raw.len() >= PAR_MIN_BYTES {
                    out.par_chunks_mut(65536 * 2)
                        .zip(raw.par_chunks(65536 * 2))
                        .for_each(|(d, s)| {
                            for (dc, sc) in d.chunks_exact_mut(2).zip(s.chunks_exact(2)) {
                                let bv = bf16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                                dc.copy_from_slice(&f16::from_f32(bv.to_f32()).to_bits().to_le_bytes());
                            }
                        });
                } else {
                    for (dc, sc) in out.chunks_exact_mut(2).zip(raw.chunks_exact(2)) {
                        let bv = bf16::from_bits(u16::from_le_bytes([sc[0], sc[1]]));
                        dc.copy_from_slice(&f16::from_f32(bv.to_f32()).to_bits().to_le_bytes());
                    }
                }
                Ok(std::borrow::Cow::Owned(out))
            }
            other => bail!("Cannot convert {name} ({other:?}) to f16"),
        }
    }

    pub fn read_i64_vec(&self, name: &str) -> Result<Vec<i64>> {
        let raw = self.bytes(name)?;
        Ok(raw
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect())
    }

    pub fn has_linear(&self, prefix: &str) -> bool {
        self.contains(&format!("{prefix}.weight")) || self.contains(&format!("{prefix}.q_weight"))
    }

    fn grouped_int8_spec(
        &self,
        prefix: &str,
        group_size: usize,
        convrot_groupsize: usize,
        declared: Option<usize>,
    ) -> Result<QuantSpec> {
        let weight = self.meta(&format!("{prefix}.weight"))?;
        let scales = self.meta(&format!("{prefix}.weight_s_rel"))?;
        let ([n, row], [rows, groups]) = (weight.shape.as_slice(), scales.shape.as_slice()) else {
            bail!("Expected matrix weight and relative scales at {prefix}");
        };
        let k = groups.checked_mul(group_size).context("Grouped input width overflow")?;
        let row_bits = row.checked_mul(8).context("Packed row width overflow")?;
        if *n == 0 || n != rows || k == 0 || row_bits % k != 0 {
            bail!("Invalid grouped weight or scale dimensions at {prefix}");
        }
        let bits = row_bits / k;
        if !(3..=6).contains(&bits) || declared.is_some_and(|width| width != bits) {
            bail!("Packed row does not match grouped format at {prefix}: {bits} bits");
        }
        if bits != 4 {
            let channel = self.meta(&format!("{prefix}.weight_s_channel"))?;
            let check_bytes = |meta: &TensorMeta| -> Result<()> {
                let expected = meta.shape.iter().copied().try_fold(meta.dtype.byte_size(), usize::checked_mul);
                if expected != Some(meta.byte_len()) {
                    bail!("Invalid byte length for {}", meta.name);
                }
                Ok(())
            };
            for meta in [weight, scales, channel] {
                check_bytes(meta)?;
            }
            if self.contains(&format!("{prefix}.weight_correction")) {
                bail!("Unsupported W{bits}A8 correction at {prefix}");
            }
            let bias = format!("{prefix}.bias");
            if self.contains(&bias) {
                let meta = self.meta(&bias)?;
                check_bytes(meta)?;
                if meta.shape != [*n] || !matches!(meta.dtype, DType::F32 | DType::BF16 | DType::F16) {
                    bail!("Expected one floating bias per W{bits}A8 output at {prefix}");
                }
            }
            // The rowwise fallback rotates only 64-wide groups beyond the warp kernel limit.
            if !matches!(convrot_groupsize, 64 | 256) || (convrot_groupsize == 256 && k > 28672)
                || group_size % 16 != 0
                || k % convrot_groupsize != 0 || weight.dtype != DType::I8
                || scales.dtype != DType::F8E4M3 || channel.shape != [*n]
                || !matches!(channel.dtype, DType::F32 | DType::BF16 | DType::F16)
            {
                bail!("Invalid W{bits}A8 planes, rotation or scales at {prefix}");
            }
            let cb = format!("{prefix}.weight_codebook");
            if bits == 3 {
                let table = self.meta(&cb)?;
                check_bytes(table)?;
                if table.shape != [8] || !matches!(table.dtype, DType::F32 | DType::BF16 | DType::F16) {
                    bail!("Expected eight W3A8 codebook levels at {prefix}");
                }
            } else if self.contains(&cb) {
                bail!("Uniform W{bits}A8 cannot use a codebook at {prefix}");
            }
        }
        Ok(QuantSpec::AsymW4A8Int8 { group_size, convrot_groupsize, bits })
    }

    pub fn module_quant_spec(&self, prefix: &str) -> Result<QuantSpec> {
        let w_key = format!("{prefix}.weight");
        if let Some(q) = self.tensors.get(&format!("{prefix}.q_weight")) {
            let [n, packed] = q.shape[..] else { bail!("Invalid Tela weight at {prefix}") };
            let k = packed.checked_mul(2).context("Tela width overflow")?;
            let groups = self.meta(&format!("{prefix}.w_scale"))?.shape.get(1).copied().unwrap_or(0);
            let rank = self.meta(&format!("{prefix}.lora_up"))?.shape.get(1).copied().unwrap_or(0);
            if n == 0 || self.contains(&w_key) || groups == 0 || k % groups != 0
                || !matches!(k / groups, 64 | 128 | 256) || !(8..=64).contains(&rank) || rank % 8 != 0
                || self.metadata_str("hadamard").is_some_and(|h| h != "walsh")
            {
                bail!("Invalid Tela W4A8 layout at {prefix}");
            }
            for (suffix, dtype, shape) in [
                ("q_weight", DType::U8, &[n, packed][..]),
                ("w_scale", DType::F16, &[n, groups][..]),
                ("smooth_scale", DType::BF16, &[k][..]),
                ("lora_down", DType::BF16, &[rank, k][..]),
                ("lora_up", DType::BF16, &[n, rank][..]),
            ] {
                let t = self.meta(&format!("{prefix}.{suffix}"))?;
                let len = shape.iter().try_fold(dtype.byte_size(), |v, &d| v.checked_mul(d));
                if t.dtype != dtype || t.shape != shape || len != Some(t.byte_len()) {
                    bail!("Invalid Tela tensor {prefix}.{suffix}: expected {dtype:?} {shape:?}");
                }
            }
            return Ok(QuantSpec::TelaW4A8 { group_size: k / groups, rank });
        }
        if let Some(&gt) = self.ggml_types.get(&w_key) {
            return Ok(QuantSpec::Gguf { ggml_type: gt });
        }

        let q_key = format!("{prefix}.comfy_quant");
        let cfg_opt: Option<ComfyQuantConfig> = if self.contains(&q_key) {
            let raw = self.bytes(&q_key)?;
            Some(
                serde_json::from_slice(raw)
                    .with_context(|| format!("Invalid comfy_quant JSON at {q_key}"))?,
            )
        } else if let Some(c) = self.layer_quant_map.get(prefix) {
            Some(c.clone())
        } else {
            let stripped = prefix
                .strip_prefix("model.diffusion_model.")
                .or_else(|| prefix.strip_prefix("diffusion_model."))
                .or_else(|| prefix.strip_prefix("model."));
            stripped.and_then(|s| self.layer_quant_map.get(s).cloned())
        };

        if let Some(cfg) = cfg_opt {
            return match cfg.format.as_str() {
                "int8_tensorwise" => Ok(QuantSpec::Int8Tensorwise {
                    convrot_groupsize: if cfg.convrot { cfg.convrot_groupsize } else { 0 },
                }),
                "float8_e4m3fn" => Ok(QuantSpec::Float8E4M3 {
                    full_precision_mm: cfg.full_precision_matrix_mult,
                }),
                "mxfp8" => {
                    let orig_shape = cfg.orig_shape.as_ref().and_then(|v| {
                        if v.len() == 2 {
                            Some([v[0], v[1]])
                        } else {
                            None
                        }
                    });
                    Ok(QuantSpec::MxFp8 {
                        block_size: if cfg.block_size > 0 { cfg.block_size } else { 32 },
                        full_precision_mm: cfg.full_precision_matrix_mult,
                        orig_shape,
                    })
                }
                "nvfp4" => Ok(QuantSpec::NvFp4 {
                    full_precision_mm: cfg.full_precision_matrix_mult,
                }),
                "asym_w4a8_int8" | "w4a8_int8" | "w6a8_int8" | "w5a8_int8" | "w3a8_int8" => {
                    let bits = match cfg.format.as_str() {
                        "w6a8_int8" => 6,
                        "w5a8_int8" => 5,
                        "w3a8_int8" => 3,
                        _ => 4,
                    };
                    let rotation = if bits == 4 { cfg.convrot_groupsize.max(256) } else { cfg.convrot_groupsize };
                    self.grouped_int8_spec(prefix, cfg.group_size, rotation, Some(bits))
                }
                other => bail!("Unsupported comfy_quant format '{other}' at {prefix}"),
            };
        }

        // Tensor-signature fallback when neither `.comfy_quant` nor `_quantization_metadata` is present
        let w_meta = self.meta(&w_key)?;
        if self.contains(&format!("{prefix}.weight_scale_2")) && self.contains(&format!("{prefix}.weight_scale")) {
            return Ok(QuantSpec::NvFp4 {
                full_precision_mm: false,
            });
        }
        if self.contains(&format!("{prefix}.weight_s_rel")) && self.contains(&format!("{prefix}.weight_s_channel")) {
            return self.grouped_int8_spec(prefix, 16, 256, None);
        }
        if w_meta.dtype == DType::F8E4M3 {
            if let Ok(ws_meta) = self.meta(&format!("{prefix}.weight_scale")) {
                if ws_meta.dtype == DType::U8 && ws_meta.shape.len() == 2 {
                    return Ok(QuantSpec::MxFp8 {
                        block_size: 32,
                        full_precision_mm: false,
                        orig_shape: None,
                    });
                }
            }
            if self.contains(&format!("{prefix}.weight_scale"))
                || self.contains(&format!("{prefix}.scale_weight"))
                || (w_meta.shape.len() == 2 && w_meta.shape[0] % 16 == 0 && w_meta.shape[1] % 16 == 0)
            {
                return Ok(QuantSpec::Float8E4M3 {
                    full_precision_mm: false,
                });
            }
        }
        if w_meta.dtype == DType::I8
            && (self.contains(&format!("{prefix}.weight_scale"))
                || self.contains(&format!("{prefix}.scale_weight"))
                || w_meta.shape.len() == 2)
        {
            return Ok(QuantSpec::Int8Tensorwise {
                convrot_groupsize: 0,
            });
        }
        Ok(QuantSpec::Unquantized(w_meta.dtype))
    }

    /// Returns the logical `(out_features, in_features)` of a linear module at `prefix`,
    /// automatically expanding packed sub-byte formats (`NVFP4`, `AsymW4A8Int8`) or cropped `MXFP8`.
    pub fn linear_logical_shape(&self, prefix: &str) -> Result<(usize, usize)> {
        let spec = self.module_quant_spec(prefix)?;
        if let QuantSpec::TelaW4A8 { .. } = spec {
            let w = self.meta(&format!("{prefix}.q_weight"))?;
            return Ok((w.shape[0], w.shape[1] * 2));
        }
        let w_meta = self.meta(&format!("{prefix}.weight"))?;
        let mut out_features = *w_meta.shape.first().context("Expected non-scalar linear weight")?;
        let in_features = match spec {
            QuantSpec::MxFp8 {
                orig_shape: Some([orig_out, orig_in]),
                ..
            } => {
                out_features = orig_out;
                orig_in
            }
            QuantSpec::NvFp4 { .. } => w_meta.shape[1] * 2,
            QuantSpec::AsymW4A8Int8 { group_size, bits, .. } => {
                if let Ok(sr) = self.meta(&format!("{prefix}.weight_s_rel")) {
                    sr.shape[1] * group_size
                } else {
                    (w_meta.shape[1] * 8) / bits.max(1)
                }
            }
            // A convolution whose kernel is its stride is a linear layer over the flattened
            // patch, so every dimension after the first counts as input.
            _ => w_meta.shape[1..].iter().product(),
        };
        Ok((out_features, in_features))
    }
}

#[derive(Debug, Clone)]
pub struct LoraPair<'a> {
    pub lora_a_bytes: &'a [u8],
    pub lora_a_dtype: DType,
    pub lora_a_shape: Vec<usize>,
    pub lora_b_bytes: &'a [u8],
    pub lora_b_dtype: DType,
    pub lora_b_shape: Vec<usize>,
    pub rank: usize,
    pub in_features: usize,
    pub out_features: usize,
    pub alpha: f32,
    pub scale: f32, // strength * (alpha / rank)
}

impl<'a> LoraPair<'a> {
    /// Converts `(lora_A, lora_B)` to `(Vec<bf16> [rank, in_features], Vec<bf16> [out_features, rank])`
    /// with `alpha / rank` folded into `lora_A` (so runtime dynamic hook scale is simply `strength * kf_mult`).
    /// When `nhwc_conv_permute` is true and `lora_a_shape == [rank, c_in, kh, kw]` (`kh*kw > 1`),
    /// permutes `lora_A` to `[rank, kh, kw, c_in]` to match `ConvUNetEngine`'s NHWC `im2col` column order!
    pub fn to_bf16_ab_alpha_folded(&self, nhwc_conv_permute: bool) -> Result<(Vec<bf16>, Vec<bf16>)> {
        let mut a_bf16 = vec![bf16::ZERO; self.rank * self.in_features];
        let mut b_bf16 = vec![bf16::ZERO; self.out_features * self.rank];
        self.write_bf16_a_alpha_folded_into(nhwc_conv_permute, &mut a_bf16)?;
        self.write_bf16_b_strided_into(&mut b_bf16, self.rank, 0)?;
        Ok((a_bf16, b_bf16))
    }

    /// Writes `lora_A` (`[rank, in_features]`, `alpha / rank` folded) directly into `dst_a`
    /// with zero intermediate heap allocations.
    pub fn write_bf16_a_alpha_folded_into(
        &self,
        nhwc_conv_permute: bool,
        dst_a: &mut [bf16],
    ) -> Result<()> {
        let expected = self.rank * self.in_features;
        if dst_a.len() != expected {
            bail!(
                "LoraPair::write_bf16_a_alpha_folded_into buffer length mismatch: got {}, expected {}",
                dst_a.len(),
                expected
            );
        }
        let alpha_over_r = if self.rank > 0 {
            self.alpha / (self.rank as f32)
        } else {
            1.0
        };
        let is_spatial_conv = nhwc_conv_permute
            && self.lora_a_shape.len() == 4
            && (self.lora_a_shape[2] * self.lora_a_shape[3]) > 1;

        if is_spatial_conv {
            let r = self.lora_a_shape[0];
            let ci = self.lora_a_shape[1];
            let k_area = self.lora_a_shape[2] * self.lora_a_shape[3];
            let row_len = ci * k_area;
            match self.lora_a_dtype {
                DType::F32 => {
                    for ri in 0..r {
                        let base = ri * row_len * 4;
                        let dst_r = &mut dst_a[ri * row_len..(ri + 1) * row_len];
                        for c in 0..ci {
                            for k in 0..k_area {
                                let off = base + (c * k_area + k) * 4;
                                let v = f32::from_le_bytes([
                                    self.lora_a_bytes[off],
                                    self.lora_a_bytes[off + 1],
                                    self.lora_a_bytes[off + 2],
                                    self.lora_a_bytes[off + 3],
                                ]);
                                dst_r[k * ci + c] = bf16::from_f32(v * alpha_over_r);
                            }
                        }
                    }
                }
                DType::BF16 => {
                    for ri in 0..r {
                        let base = ri * row_len * 2;
                        let dst_r = &mut dst_a[ri * row_len..(ri + 1) * row_len];
                        for c in 0..ci {
                            for k in 0..k_area {
                                let off = base + (c * k_area + k) * 2;
                                let u = u16::from_le_bytes([
                                    self.lora_a_bytes[off],
                                    self.lora_a_bytes[off + 1],
                                ]);
                                dst_r[k * ci + c] =
                                    bf16::from_f32(bf16::from_bits(u).to_f32() * alpha_over_r);
                            }
                        }
                    }
                }
                DType::F16 => {
                    for ri in 0..r {
                        let base = ri * row_len * 2;
                        let dst_r = &mut dst_a[ri * row_len..(ri + 1) * row_len];
                        for c in 0..ci {
                            for k in 0..k_area {
                                let off = base + (c * k_area + k) * 2;
                                let u = u16::from_le_bytes([
                                    self.lora_a_bytes[off],
                                    self.lora_a_bytes[off + 1],
                                ]);
                                dst_r[k * ci + c] =
                                    bf16::from_f32(f16::from_bits(u).to_f32() * alpha_over_r);
                            }
                        }
                    }
                }
                other => bail!("Unsupported LoRA float dtype {other:?}"),
            }
            return Ok(());
        }

        match self.lora_a_dtype {
            DType::BF16 if alpha_over_r == 1.0 => {
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst_a);
                dst_bytes.copy_from_slice(&self.lora_a_bytes[..expected * 2]);
            }
            DType::BF16 => {
                for (d, chunk) in dst_a
                    .iter_mut()
                    .zip(self.lora_a_bytes[..expected * 2].chunks_exact(2))
                {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    *d = bf16::from_f32(bf16::from_bits(u).to_f32() * alpha_over_r);
                }
            }
            DType::F32 => {
                for (d, chunk) in dst_a
                    .iter_mut()
                    .zip(self.lora_a_bytes[..expected * 4].chunks_exact(4))
                {
                    let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    *d = bf16::from_f32(v * alpha_over_r);
                }
            }
            DType::F16 => {
                for (d, chunk) in dst_a
                    .iter_mut()
                    .zip(self.lora_a_bytes[..expected * 2].chunks_exact(2))
                {
                    let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                    *d = bf16::from_f32(f16::from_bits(u).to_f32() * alpha_over_r);
                }
            }
            other => bail!("Unsupported LoRA float dtype {other:?}"),
        }
        Ok(())
    }

    /// Writes `lora_B` (`[out_features, rank]`) directly into `dst_b` (a `[out_features, dst_row_stride]`
    /// submatrix starting at column `dst_col_offset`) with zero intermediate heap allocations.
    pub fn write_bf16_b_strided_into(
        &self,
        dst_b: &mut [bf16],
        dst_row_stride: usize,
        dst_col_offset: usize,
    ) -> Result<()> {
        let r = self.rank;
        let out_f = self.out_features;
        if dst_col_offset + r > dst_row_stride || dst_b.len() < out_f * dst_row_stride {
            bail!(
                "LoraPair::write_bf16_b_strided_into stride/buffer mismatch: out={out_f}, r={r}, stride={dst_row_stride}, col_off={dst_col_offset}, len={}",
                dst_b.len()
            );
        }
        match self.lora_b_dtype {
            DType::BF16 if dst_row_stride == r && dst_col_offset == 0 => {
                let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(&mut dst_b[..out_f * r]);
                dst_bytes.copy_from_slice(&self.lora_b_bytes[..out_f * r * 2]);
            }
            DType::BF16 => {
                for row in 0..out_f {
                    let dst_row_bytes: &mut [u8] = bytemuck::cast_slice_mut(
                        &mut dst_b[row * dst_row_stride + dst_col_offset
                            ..row * dst_row_stride + dst_col_offset + r],
                    );
                    let src_row_bytes = &self.lora_b_bytes[row * r * 2..(row + 1) * r * 2];
                    dst_row_bytes.copy_from_slice(src_row_bytes);
                }
            }
            DType::F32 => {
                for row in 0..out_f {
                    let dst_row = &mut dst_b[row * dst_row_stride + dst_col_offset
                        ..row * dst_row_stride + dst_col_offset + r];
                    let src_row = &self.lora_b_bytes[row * r * 4..(row + 1) * r * 4];
                    for (d, chunk) in dst_row.iter_mut().zip(src_row.chunks_exact(4)) {
                        let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        *d = bf16::from_f32(v);
                    }
                }
            }
            DType::F16 => {
                for row in 0..out_f {
                    let dst_row = &mut dst_b[row * dst_row_stride + dst_col_offset
                        ..row * dst_row_stride + dst_col_offset + r];
                    let src_row = &self.lora_b_bytes[row * r * 2..(row + 1) * r * 2];
                    for (d, chunk) in dst_row.iter_mut().zip(src_row.chunks_exact(2)) {
                        let u = u16::from_le_bytes([chunk[0], chunk[1]]);
                        *d = bf16::from_f32(f16::from_bits(u).to_f32());
                    }
                }
            }
            other => bail!("Unsupported LoRA float dtype {other:?}"),
        }
        Ok(())
    }
}

/// Where one low-rank `(lora_A / down, lora_B / up)` pair lies in the mapped files of an
/// `OpenedFileLoraPairs`.
#[derive(Debug, Clone)]
struct MappedLoraPairEntry {
    lora_a_ptr: usize,
    lora_a_len: usize,
    lora_a_dtype: DType,
    lora_a_shape: Vec<usize>,
    lora_b_ptr: usize,
    lora_b_len: usize,
    lora_b_dtype: DType,
    lora_b_shape: Vec<usize>,
    alpha: Option<f32>,
}

/// The pairs of an `OpenedFileLoraPairs` by module name.
#[derive(Debug, Clone)]
struct MappedLoraPairs {
    pairs: HashMap<String, MappedLoraPairEntry>,
    strength: f32,
}

impl MappedLoraPairs {
    fn new(raw_pairs: Vec<(String, MappedLoraPairEntry)>, strength: f32) -> Self {
        let mut pairs = HashMap::with_capacity(raw_pairs.len() * 2);
        for (k, entry) in raw_pairs {
            let trimmed = k.trim();
            let without_weight = trimmed.strip_suffix(".weight").unwrap_or(trimmed);
            let bare = without_weight
                .strip_prefix("model.diffusion_model.")
                .or_else(|| without_weight.strip_prefix("diffusion_model."))
                .or_else(|| without_weight.strip_prefix("transformer."))
                .or_else(|| without_weight.strip_prefix("unet."))
                .unwrap_or(without_weight)
                .to_string();
            pairs.insert(without_weight.to_string(), entry.clone());
            pairs.entry(bare).or_insert(entry);
        }
        Self { pairs, strength }
    }

    /// Resolves `module_prefix` using the same alias set as `LoraArchive::get_pair`.
    ///
    /// # Safety
    /// Every `lora_a_ptr..+lora_a_len` and `lora_b_ptr..+lora_b_len` in `self` must remain live
    /// and immutable while the returned `LoraPair` is read.
    unsafe fn get_pair(&self, module_prefix: &str) -> Result<Option<LoraPair<'_>>> {
        for raw_alias in module_prefix.split('|') {
            let alias = raw_alias.trim();
            if alias.is_empty() {
                continue;
            }
            let bare = alias
                .strip_prefix("model.diffusion_model.")
                .or_else(|| alias.strip_prefix("diffusion_model."))
                .or_else(|| alias.strip_prefix("transformer."))
                .or_else(|| alias.strip_prefix("unet."))
                .unwrap_or(alias);
            let under = bare.replace('.', "_");
            let kohya = format!("lora_unet_{under}");
            let lycoris = format!("lycoris_{under}");
            for cand in [
                bare,
                alias,
                kohya.as_str(),
                lycoris.as_str(),
            ] {
                let Some(e) = self.pairs.get(cand) else {
                    continue;
                };
                if e.lora_a_shape.len() < 2 || e.lora_b_shape.len() < 2 {
                    continue;
                }
                if e.lora_b_shape.len() == 4 && (e.lora_b_shape[2] * e.lora_b_shape[3]) > 1 {
                    continue;
                }
                let rank = e.lora_a_shape[0];
                let in_features: usize = e.lora_a_shape[1..].iter().product();
                let out_features = e.lora_b_shape[0];
                if rank == 0 || e.lora_b_shape[1] != rank {
                    continue;
                }
                let expected_a = rank * in_features * e.lora_a_dtype.byte_size();
                let expected_b = out_features * rank * e.lora_b_dtype.byte_size();
                if e.lora_a_ptr == 0
                    || e.lora_b_ptr == 0
                    || e.lora_a_len < expected_a
                    || e.lora_b_len < expected_b
                {
                    bail!(
                        "MappedLoraPairs invalid pointer/length for '{cand}': a_len={} (need {expected_a}), b_len={} (need {expected_b})",
                        e.lora_a_len,
                        e.lora_b_len
                    );
                }
                let alpha = e.alpha.unwrap_or(rank as f32);
                return Ok(Some(LoraPair {
                    lora_a_bytes: std::slice::from_raw_parts(
                        e.lora_a_ptr as *const u8,
                        expected_a,
                    ),
                    lora_a_dtype: e.lora_a_dtype,
                    lora_a_shape: e.lora_a_shape.clone(),
                    lora_b_bytes: std::slice::from_raw_parts(
                        e.lora_b_ptr as *const u8,
                        expected_b,
                    ),
                    lora_b_dtype: e.lora_b_dtype,
                    lora_b_shape: e.lora_b_shape.clone(),
                    rank,
                    in_features,
                    out_features,
                    alpha,
                    scale: self.strength * (alpha / rank as f32),
                }));
            }
        }
        Ok(None)
    }
}

/// A tensor given as a byte range of a file.
#[derive(Debug, Clone)]
pub struct FileTensorSlice {
    /// Index into the files of the `FileLoraPairs` that holds this slice.
    pub file: usize,
    pub offset: u64,
    pub len: usize,
    pub dtype: DType,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone)]
pub struct FileLoraPairEntry {
    pub lora_a: FileTensorSlice,
    pub lora_b: FileTensorSlice,
    pub alpha: Option<f32>,
}

/// LoRA pairs a caller matched to modules itself, given as byte ranges of the files they were
/// loaded from. The runtime reads the bytes from the files, so the pairs can be read again at
/// any later time and no memory of the caller is borrowed.
#[derive(Debug, Clone)]
pub struct FileLoraPairs {
    files: Vec<PathBuf>,
    pairs: Vec<(String, FileLoraPairEntry)>,
}

impl FileLoraPairs {
    pub fn new(files: Vec<PathBuf>, pairs: Vec<(String, FileLoraPairEntry)>) -> Result<Self> {
        for (module, e) in &pairs {
            for slice in [&e.lora_a, &e.lora_b] {
                if slice.file >= files.len() {
                    bail!("LoRA pair '{module}' names file {} of {}", slice.file, files.len());
                }
            }
        }
        Ok(Self { files, pairs })
    }

    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    /// Maps the files and checks every byte range against its file's length.
    pub fn open(&self) -> Result<OpenedFileLoraPairs> {
        let maps = self
            .files
            .iter()
            .map(|path| {
                let file = File::open(path)
                    .with_context(|| format!("Failed to open LoRA file {}", path.display()))?;
                Ok(unsafe { MmapOptions::new().map(&file)? })
            })
            .collect::<Result<Vec<Mmap>>>()?;
        let located = |module: &str, slice: &FileTensorSlice| -> Result<usize> {
            let map = &maps[slice.file];
            let end = (slice.offset as usize).checked_add(slice.len);
            if end.is_none_or(|end| end > map.len()) {
                bail!(
                    "LoRA pair '{module}' reads {} bytes at {} of {}, which holds {} bytes",
                    slice.len,
                    slice.offset,
                    self.files[slice.file].display(),
                    map.len()
                );
            }
            Ok(map.as_ptr() as usize + slice.offset as usize)
        };
        let mut entries = Vec::with_capacity(self.pairs.len());
        for (module, e) in &self.pairs {
            entries.push((
                module.clone(),
                MappedLoraPairEntry {
                    lora_a_ptr: located(module, &e.lora_a)?,
                    lora_a_len: e.lora_a.len,
                    lora_a_dtype: e.lora_a.dtype,
                    lora_a_shape: e.lora_a.shape.clone(),
                    lora_b_ptr: located(module, &e.lora_b)?,
                    lora_b_len: e.lora_b.len,
                    lora_b_dtype: e.lora_b.dtype,
                    lora_b_shape: e.lora_b.shape.clone(),
                    alpha: e.alpha,
                },
            ));
        }
        Ok(OpenedFileLoraPairs {
            archive: MappedLoraPairs::new(entries, 1.0),
            _maps: maps,
        })
    }
}

/// `FileLoraPairs` with its files mapped. The pairs point into the mappings, which are held
/// for as long as this is.
pub struct OpenedFileLoraPairs {
    archive: MappedLoraPairs,
    _maps: Vec<Mmap>,
}

impl OpenedFileLoraPairs {
    /// Resolves `module_prefix` using the same alias set as `LoraArchive::get_pair`.
    pub fn get_pair(&self, module_prefix: &str) -> Result<Option<LoraPair<'_>>> {
        // The pointers in `archive` lie inside `_maps`, which `self` keeps mapped.
        unsafe { self.archive.get_pair(module_prefix) }
    }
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

    pub fn strength(&self) -> f32 {
        self.strength
    }

    /// Looks up a ComfyUI / Kohya / LyCORIS / Diffusers / XLabs LoRA pair for `module_prefix`
    /// (supports `|`-separated aliases such as `"input_blocks.1.1.proj_in|down_blocks.0.attentions.0.proj_in"`).
    pub fn get_pair(&self, module_prefix: &str) -> Result<Option<LoraPair<'_>>> {
        for raw_alias in module_prefix.split('|') {
            let alias = raw_alias.trim();
            if alias.is_empty() {
                continue;
            }
            let bare = alias
                .strip_prefix("model.diffusion_model.")
                .or_else(|| alias.strip_prefix("diffusion_model."))
                .or_else(|| alias.strip_prefix("transformer."))
                .unwrap_or(alias);
            let under = bare.replace('.', "_");
            let kohya = format!("lora_unet_{under}");
            let lycoris = format!("lycoris_{under}");
            for cand in [
                format!("diffusion_model.{bare}"),
                format!("model.diffusion_model.{bare}"),
                format!("transformer.{bare}"),
                format!("unet.{bare}"),
                bare.to_string(),
                kohya,
                lycoris,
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
                } else if self.st.contains(&format!("{cand}.lora.down.weight")) {
                    Some((
                        format!("{cand}.lora.down.weight"),
                        format!("{cand}.lora.up.weight"),
                        format!("{cand}.alpha"),
                    ))
                } else if self.st.contains(&format!("{cand}.down.weight")) {
                    Some((
                        format!("{cand}.down.weight"),
                        format!("{cand}.up.weight"),
                        format!("{cand}.alpha"),
                    ))
                } else {
                    None
                };

                if let Some((ak, bk, alphak)) = a_key {
                    let am = self.st.meta(&ak)?;
                    let bm = self.st.meta(&bk)?;
                    if am.shape.len() < 2 || bm.shape.len() < 2 {
                        continue;
                    }
                    // Ignore spatial `kh*kw > 1` on `lora_up` (LoCon conv-up) for linear bypass unless `1x1`
                    if bm.shape.len() == 4 && (bm.shape[2] * bm.shape[3]) > 1 {
                        continue;
                    }
                    let rank = am.shape[0];
                    let in_features: usize = am.shape[1..].iter().product();
                    let out_features = bm.shape[0];
                    if bm.shape[1] != rank {
                        continue;
                    }
                    let alpha = if self.st.contains(&alphak) {
                        self.st.read_f32_vec(&alphak)?[0]
                    } else {
                        rank as f32
                    };
                    return Ok(Some(LoraPair {
                        lora_a_bytes: self.st.bytes(&ak)?,
                        lora_a_dtype: am.dtype,
                        lora_a_shape: am.shape.clone(),
                        lora_b_bytes: self.st.bytes(&bk)?,
                        lora_b_dtype: bm.dtype,
                        lora_b_shape: bm.shape.clone(),
                        rank,
                        in_features,
                        out_features,
                        alpha,
                        scale: self.strength * (alpha / rank as f32),
                    }));
                }
            }
        }
        Ok(None)
    }
}

/// Unswizzles cuBLAS `SWIZZLE_32_4_4` (`to_blocked`) block scales `[RoundUp(N, 128), RoundUp(K_blocks, 4)]`
/// back to dense row-major `[N, K_blocks]` (`1 byte` `UE4M3` per 16 weights).
pub fn unswizzle_nvfp4_block_scales(blocked: &[u8], num_rows: usize, num_cols: usize) -> Vec<u8> {
    let n_col_blocks = (num_cols + 3) / 4;
    let mut out = vec![0u8; num_rows * num_cols];
    out.par_chunks_mut(num_cols)
        .enumerate()
        .for_each(|(r, dst_row)| {
            let rb = r / 128;
            let rem = r % 128;
            let d4 = rem / 32;
            let d3 = rem % 32;
            for c in 0..num_cols {
                let cbg = c / 4;
                let d5 = c % 4;
                let sw_off = ((rb * n_col_blocks + cbg) * 32 + d3) * 16 + d4 * 4 + d5;
                dst_row[c] = blocked[sw_off];
            }
        });
    out
}

/// Swizzles dense row-major `[num_rows, num_cols]` block scales into cuBLAS `SWIZZLE_32_4_4`
/// (`[RoundUp(num_rows, 128), RoundUp(num_cols, 4)]`) for ComfyUI-compatible `.safetensors` export.
pub fn swizzle_nvfp4_block_scales(unswizzled: &[u8], num_rows: usize, num_cols: usize) -> (Vec<u8>, [usize; 2]) {
    let n_row_blocks = (num_rows + 127) / 128;
    let n_col_blocks = (num_cols + 3) / 4;
    let padded_rows = n_row_blocks * 128;
    let padded_cols = n_col_blocks * 4;
    let mut out = vec![0u8; padded_rows * padded_cols];
    for r in 0..num_rows {
        let rb = r / 128;
        let rem = r % 128;
        let d4 = rem / 32;
        let d3 = rem % 32;
        let src_row = &unswizzled[r * num_cols..(r + 1) * num_cols];
        for c in 0..num_cols {
            let cbg = c / 4;
            let d5 = c % 4;
            let sw_off = ((rb * n_col_blocks + cbg) * 32 + d3) * 16 + d4 * 4 + d5;
            out[sw_off] = src_row[c];
        }
    }
    (out, [padded_rows, padded_cols])
}

/// Swaps high and low nibbles of every byte (`hi_first <-> lo_first`) into `dst` in parallel.
pub fn swap_nibbles_into(src: &[u8], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len());
    // Bytes of a weight file that are not in memory yet are read straight from the disk into
    // `dst` and swapped there.
    if read_mapped_bytes_direct(dst, src) {
        dst.par_chunks_mut(262144).for_each(|d| {
            for b in d.iter_mut() {
                *b = (*b << 4) | (*b >> 4);
            }
        });
        return;
    }
    if src.len() >= (512 << 10) {
        dst.par_chunks_mut(262144)
            .zip(src.par_chunks(262144))
            .for_each(|(d, s)| {
                for (o, &b) in d.iter_mut().zip(s.iter()) {
                    *o = (b << 4) | (b >> 4);
                }
            });
    } else {
        for (o, &b) in dst.iter_mut().zip(src.iter()) {
            *o = (b << 4) | (b >> 4);
        }
    }
}

pub struct RawSafetensorEntry<'a> {
    pub name: &'a str,
    pub dtype: &'a str, // "F32", "BF16", "F16", "U8", "I8", "F8_E4M3"
    pub shape: &'a [usize],
    pub data: &'a [u8],
}

pub fn write_raw_safetensors(
    path: impl AsRef<Path>,
    metadata: &[(&str, &str)],
    tensors: &[RawSafetensorEntry<'_>],
) -> Result<()> {
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for &(k, v) in metadata {
            meta_obj.insert(k.to_string(), Value::String(v.to_string()));
        }
        header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));
    }
    let mut offset = 0usize;
    for t in tensors {
        let byte_len = t.data.len();
        let mut entry = serde_json::Map::new();
        entry.insert("dtype".to_string(), Value::String(t.dtype.to_string()));
        entry.insert(
            "shape".to_string(),
            Value::Array(t.shape.iter().map(|&s| Value::from(s as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(offset as u64), Value::from((offset + byte_len) as u64)]),
        );
        header_map.insert(t.name.to_string(), Value::Object(entry));
        offset += byte_len;
    }
    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut f = std::io::BufWriter::with_capacity(8 << 20, File::create(path)?);
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    for t in tensors {
        f.write_all(t.data)?;
    }
    f.flush()?;
    Ok(())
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

/// DynamicVRAM seeds stochastic rounding with the module name, not the tensor name.
pub fn deterministic_layer_seed(key: &str) -> u64 {
    let bare = key
        .strip_prefix("model.diffusion_model.")
        .or_else(|| key.strip_prefix("diffusion_model."))
        .unwrap_or(key);
    let full = format!("diffusion_model.{bare}");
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tela_nvfp4_prefixed_blocks_keep_their_metadata() {
        let dir = std::env::temp_dir().join(format!("dk_tela_nvfp4_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("prefixed.safetensors");
        let metadata = [
            ("format", "nvfp4"),
            ("self_contained", "true"),
            ("cache_tag", "h3_nvfp4_hsvd_r32_v3|fixture"),
            ("hadamard", "none"),
        ];
        let mut entries = [
            RawSafetensorEntry { name: "model.diffusion_model.blocks.0.norm1.weight", dtype: "F32", shape: &[1], data: &3_f32.to_le_bytes() },
            RawSafetensorEntry { name: "model.diffusion_model.final_layer.bias", dtype: "F32", shape: &[1], data: &7_f32.to_le_bytes() },
        ];
        write_raw_safetensors(&path, &metadata, &entries).unwrap();
        for cached in [false, true] {
            let (st, hit) = SafetensorsFile::open_with_dkst_cache(&path, &dir).unwrap();
            assert_eq!(hit, cached);
            assert_eq!(st.read_f32_vec("blocks.0.norm1.weight").unwrap(), [3.0]);
            assert_eq!(st.read_f32_vec("final_layer.bias").unwrap(), [7.0]);
            for (key, value) in metadata {
                assert_eq!(st.metadata_str(key), Some(value));
            }
        }
        write_raw_safetensors(&path, &metadata[..1], &entries).unwrap();
        assert!(SafetensorsFile::open(&path).unwrap().contains(entries[0].name));
        entries[1].name = "diffusion_model.blocks.0.norm1.weight";
        write_raw_safetensors(&path, &metadata, &entries).unwrap();
        assert!(SafetensorsFile::open(&path).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn tela_mixed_keys_resolve_without_shadowing_dense_weights() {
        let dir = std::env::temp_dir().join(format!("dk_tela_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("mixed.safetensors");
        let mut entries = [
            RawSafetensorEntry { name: "model.diffusion_model.norm.weight", dtype: "F32", shape: &[1], data: &3_f32.to_le_bytes() },
            RawSafetensorEntry { name: "blocks.0.q_weight", dtype: "U8", shape: &[2, 64], data: &[0; 128] },
            RawSafetensorEntry { name: "blocks.0.w_scale", dtype: "F16", shape: &[2, 2], data: &[0; 8] },
            RawSafetensorEntry { name: "blocks.0.lora_up", dtype: "BF16", shape: &[2, 8], data: &[0; 32] },
            RawSafetensorEntry { name: "blocks.0.lora_down", dtype: "BF16", shape: &[8, 128], data: &[0; 2048] },
            RawSafetensorEntry { name: "blocks.0.smooth_scale", dtype: "BF16", shape: &[128], data: &[0; 256] },
        ];
        let metadata = [("format", "tela_w4a4_v1")];
        write_raw_safetensors(&path, &metadata, &entries).unwrap();
        for cached in [false, true] {
            let (st, hit) = SafetensorsFile::open_with_dkst_cache(&path, &dir).unwrap();
            assert_eq!(hit, cached);
            assert_eq!(st.read_f32_vec("norm.weight").unwrap(), [3.0]);
            assert_eq!(st.linear_logical_shape("blocks.0").unwrap(), (2, 128));
        }
        entries[4].shape = &[128, 8];
        write_raw_safetensors(&path, &metadata, &entries).unwrap();
        assert!(SafetensorsFile::open(&path).unwrap().linear_logical_shape("blocks.0").is_err());
        entries[0].name = "model.diffusion_model.blocks.0.q_weight";
        write_raw_safetensors(&path, &metadata, &entries).unwrap();
        assert!(SafetensorsFile::open(&path).is_err());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn adapter_rounding_uses_the_same_module_seed_for_all_checkpoint_prefixes() {
        // zlib.crc32(b"diffusion_model.blocks.17.mlp.fc2")
        for prefix in ["", "diffusion_model.", "model.diffusion_model."] {
            let module = format!("{prefix}blocks.17.mlp.fc2");
            assert_eq!(deterministic_layer_seed(&module), 0x07e6_43f8);
        }
    }

    fn build_minimal_stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut cd = Vec::new();
        for &(name, data) in entries {
            let lh_off = out.len() as u32;
            let nb = name.as_bytes();
            let sz = data.len() as u32;
            // Local file header
            out.extend_from_slice(&[0x50, 0x4b, 0x03, 0x04]);
            out.extend_from_slice(&20u16.to_le_bytes()); // version needed
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // method 0 = STORED
            out.extend_from_slice(&0u16.to_le_bytes()); // mtime
            out.extend_from_slice(&0u16.to_le_bytes()); // mdate
            out.extend_from_slice(&0u32.to_le_bytes()); // crc32
            out.extend_from_slice(&sz.to_le_bytes()); // comp_size
            out.extend_from_slice(&sz.to_le_bytes()); // uncomp_size
            out.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // extra_len
            out.extend_from_slice(nb);
            out.extend_from_slice(data);

            // Central directory header
            cd.extend_from_slice(&[0x50, 0x4b, 0x01, 0x02]);
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&20u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // STORED
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes());
            cd.extend_from_slice(&0u32.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&sz.to_le_bytes());
            cd.extend_from_slice(&(nb.len() as u16).to_le_bytes());
            cd.extend_from_slice(&0u16.to_le_bytes()); // extra
            cd.extend_from_slice(&0u16.to_le_bytes()); // comment
            cd.extend_from_slice(&0u16.to_le_bytes()); // disk
            cd.extend_from_slice(&0u16.to_le_bytes()); // iattr
            cd.extend_from_slice(&0u32.to_le_bytes()); // eattr
            cd.extend_from_slice(&lh_off.to_le_bytes());
            cd.extend_from_slice(nb);
        }
        let cd_off = out.len() as u32;
        let cd_sz = cd.len() as u32;
        out.extend_from_slice(&cd);
        // EOCD
        out.extend_from_slice(&[0x50, 0x4b, 0x05, 0x06]);
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_sz.to_le_bytes());
        out.extend_from_slice(&cd_off.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    #[test]
    fn test_safe_pytorch_ckpt_zip_roundtrip_and_real_files() {
        // Synthetic protocol-2 pickle: {"state_dict": {"layer.weight": _rebuild_tensor_v2(FloatStorage("0", 6), 0, (2, 3), (3, 1), False, {})}}
        let mut pkl = Vec::new();
        pkl.extend_from_slice(&[0x80, 0x02, 0x7d]); // PROTO 2, EMPTY_DICT
        pkl.extend_from_slice(&[0x8c, 0x0a]);
        pkl.extend_from_slice(b"state_dict");
        pkl.push(0x7d); // inner EMPTY_DICT
        pkl.extend_from_slice(&[0x8c, 0x0c]);
        pkl.extend_from_slice(b"layer.weight");
        pkl.push(0x63);
        pkl.extend_from_slice(b"torch._utils\n_rebuild_tensor_v2\n");
        pkl.push(0x28); // MARK for _rebuild_tensor_v2 args
        pkl.push(0x28); // MARK for storage tuple
        pkl.extend_from_slice(&[0x8c, 0x07]);
        pkl.extend_from_slice(b"storage");
        pkl.push(0x63);
        pkl.extend_from_slice(b"torch\nFloatStorage\n");
        pkl.extend_from_slice(&[0x8c, 0x01, b'0']);
        pkl.extend_from_slice(&[0x8c, 0x03, b'c', b'p', b'u']);
        pkl.extend_from_slice(&[0x4b, 6]); // numel = 6
        pkl.extend_from_slice(&[0x74, 0x51]); // TUPLE, BINPERSID
        pkl.extend_from_slice(&[0x4b, 0]); // offset = 0
        pkl.extend_from_slice(&[0x4b, 2, 0x4b, 3, 0x86]); // shape (2, 3)
        pkl.extend_from_slice(&[0x4b, 3, 0x4b, 1, 0x86]); // stride (3, 1)
        pkl.push(0x89); // NEWFALSE
        pkl.push(0x7d); // EMPTY_DICT
        pkl.extend_from_slice(&[0x74, 0x52]); // TUPLE, REDUCE -> Tensor
        pkl.push(0x73); // SETITEM on inner dict
        pkl.push(0x73); // SETITEM on outer dict
        pkl.push(0x2e); // STOP

        let vals = [1.5f32, -2.25, 3.0, 4.125, -5.5, 6.75];
        let mut raw_f32 = Vec::with_capacity(24);
        for v in vals {
            raw_f32.extend_from_slice(&v.to_le_bytes());
        }
        // Use an odd-length filename ("a/data/0", 8 bytes -> 30+8=38 mod 4 == 2) to test unaligned f32 mmap reads!
        let zip_bytes = build_minimal_stored_zip(&[("a/data.pkl", &pkl), ("a/data/0", &raw_f32)]);
        let tmp = std::env::temp_dir().join(format!("dinkster_ckpt_test_{}.ckpt", std::process::id()));
        std::fs::write(&tmp, &zip_bytes).unwrap();

        let st = SafetensorsFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(st.is_pytorch_ckpt());
        assert!(st.contains("layer.weight"));
        assert_eq!(st.meta("layer.weight").unwrap().shape, vec![2, 3]);
        assert_eq!(st.read_f32_vec("layer.weight").unwrap(), vals);

        // If local `.ckpt` / `.pth` / `.pt` files exist, verify zero-copy parsing on real checkpoints!
        for real_p in [
            "/home/kosin/Dinkster/Models/checkpoints/Anything-V3.0-pruned.ckpt",
            "/home/kosin/Dinkster/Models/animatediff_models/ComfyUIOld/mm_sd_v15_v2.ckpt",
            "/home/kosin/Dinkster/Models/animatediff_models/ComfyUIOld/v3_sd15_mm.ckpt",
            "/home/kosin/Dinkster/Models/animatediff_models/ComfyUIOld/mm_sdxl_v10_beta.ckpt",
            "/home/kosin/Dinkster/Models/animatediff_models/ComfyUIOld/hotshotxl_mm_v1.pth",
            "/home/kosin/Dinkster/Models/vae/final-pruned.vae.pt",
        ] {
            let p = Path::new(real_p);
            if p.exists() {
                let arch = SafetensorsFile::open(p).unwrap();
                assert!(arch.is_pytorch_ckpt());
                let count = arch.tensor_names().count();
                assert!(count > 50, "expected >50 tensors in {real_p}, got {count}");
                let first_key = arch
                    .tensor_names()
                    .find(|k| {
                        matches!(
                            arch.meta(k).unwrap().dtype,
                            DType::F32 | DType::F16 | DType::BF16
                        )
                    })
                    .unwrap()
                    .to_string();
                let v = arch.read_f32_vec(&first_key).unwrap();
                assert!(!v.is_empty() && v[0].is_finite(), "non-finite value in {real_p}:{first_key}");
            }
        }
    }

    #[test]
    fn test_gguf_v3_and_mxfp8_and_scale_weight_archives() {
        // Build a synthetic GGUF v3 archive containing a 2x32 Q8_0 linear weight (`ne = [32, 2]` -> PyTorch `[2, 32]`)
        // and a 1D F16 bias (`ne = [2]` -> `[2]`).
        let mut g = Vec::new();
        g.extend_from_slice(b"GGUF");
        g.extend_from_slice(&3u32.to_le_bytes()); // version 3
        g.extend_from_slice(&2u64.to_le_bytes()); // n_tensors = 2
        g.extend_from_slice(&1u64.to_le_bytes()); // n_kv = 1
        // KV: general.architecture = "flux"
        let k0 = b"general.architecture";
        g.extend_from_slice(&(k0.len() as u64).to_le_bytes());
        g.extend_from_slice(k0);
        g.extend_from_slice(&8u32.to_le_bytes()); // string
        let v0 = b"flux";
        g.extend_from_slice(&(v0.len() as u64).to_le_bytes());
        g.extend_from_slice(v0);

        // Tensor 0: "lin.weight", n_dims=2, ne=[32, 2], type=Q8_0 (8), rel_off=0 (2 * 34 = 68 bytes)
        let t0 = b"lin.weight";
        g.extend_from_slice(&(t0.len() as u64).to_le_bytes());
        g.extend_from_slice(t0);
        g.extend_from_slice(&2u32.to_le_bytes());
        g.extend_from_slice(&32u64.to_le_bytes()); // ne[0] = in_features = 32
        g.extend_from_slice(&2u64.to_le_bytes()); // ne[1] = out_features = 2
        g.extend_from_slice(&gguf::GGML_TYPE_Q8_0.to_le_bytes());
        g.extend_from_slice(&0u64.to_le_bytes());

        // Tensor 1: "lin.bias", n_dims=1, ne=[2], type=F16 (1), rel_off=96 (aligned)
        let t1 = b"lin.bias";
        g.extend_from_slice(&(t1.len() as u64).to_le_bytes());
        g.extend_from_slice(t1);
        g.extend_from_slice(&1u32.to_le_bytes());
        g.extend_from_slice(&2u64.to_le_bytes());
        g.extend_from_slice(&gguf::GGML_TYPE_F16.to_le_bytes());
        g.extend_from_slice(&96u64.to_le_bytes());

        while g.len() % 32 != 0 {
            g.push(0);
        }
        let data_base = g.len();
        g.resize(data_base + 100, 0);
        // Row 0 Q8_0: d = 0.5, qs[i] = i as i8 (0..32)
        let d0 = f16::from_f32(0.5).to_bits().to_le_bytes();
        g[data_base..data_base + 2].copy_from_slice(&d0);
        for i in 0..32 {
            g[data_base + 2 + i] = i as u8;
        }
        // Row 1 Q8_0: d = -0.25, qs[i] = (i as i8) - 10
        let d1 = f16::from_f32(-0.25).to_bits().to_le_bytes();
        g[data_base + 34..data_base + 36].copy_from_slice(&d1);
        for i in 0..32 {
            g[data_base + 36 + i] = ((i as i8) - 10) as u8;
        }
        // Bias F16: [1.25, -2.5]
        g[data_base + 96..data_base + 98].copy_from_slice(&f16::from_f32(1.25).to_bits().to_le_bytes());
        g[data_base + 98..data_base + 100].copy_from_slice(&f16::from_f32(-2.5).to_bits().to_le_bytes());

        let tmp = std::env::temp_dir().join(format!("dinkster_gguf_test_{}.gguf", std::process::id()));
        std::fs::write(&tmp, &g).unwrap();
        let st = SafetensorsFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);

        assert!(st.is_gguf());
        assert_eq!(st.metadata_str("general.architecture"), Some("flux"));
        assert_eq!(st.meta("lin.weight").unwrap().shape, vec![2, 32]);
        assert!(matches!(
            st.module_quant_spec("lin").unwrap(),
            QuantSpec::Gguf { ggml_type: gguf::GGML_TYPE_Q8_0 }
        ));
        let w_f32 = st.read_f32_vec("lin.weight").unwrap();
        assert_eq!(w_f32.len(), 64);
        assert!((w_f32[6] - 3.0).abs() < 1e-5);
        assert!((w_f32[32] - 2.5).abs() < 1e-5);
        let b_f32 = st.read_f32_vec("lin.bias").unwrap();
        assert_eq!(b_f32, vec![1.25, -2.5]);

        // Verify real local GGUF / MXFP8 / Chroma-SVD checkpoints when available
        let flux_gguf = Path::new("/home/kosin/Dinkster/Models/diffusion_models/flux1-dev-Q8_0.gguf");
        if flux_gguf.exists() {
            let arch = SafetensorsFile::open(flux_gguf).unwrap();
            assert!(arch.is_gguf());
            assert_eq!(arch.meta("double_blocks.0.img_attn.qkv.weight").unwrap().shape, vec![9216, 3072]);
            assert!(matches!(
                arch.module_quant_spec("double_blocks.0.img_attn.qkv").unwrap(),
                QuantSpec::Gguf { ggml_type: gguf::GGML_TYPE_Q8_0 }
            ));
        }
        let wan_mxfp8 = Path::new("/home/kosin/Dinkster/Models/diffusion_models/Wan22_Bernini_HIGH_mxfp8.safetensors");
        if wan_mxfp8.exists() {
            let arch = SafetensorsFile::open(wan_mxfp8).unwrap();
            assert!(matches!(
                arch.module_quant_spec("blocks.0.cross_attn.q").unwrap(),
                QuantSpec::MxFp8 { block_size: 32, .. }
            ));
        }
        let chroma_svd = Path::new("/home/kosin/Dinkster/Models/diffusion_models/Chroma1-HD-fp8_scaled_rev2_learned_topp0.25_k16-2688_svd.safetensors");
        if chroma_svd.exists() {
            let arch = SafetensorsFile::open(chroma_svd).unwrap();
            assert!(matches!(
                arch.module_quant_spec("double_blocks.0.img_attn.qkv").unwrap(),
                QuantSpec::Float8E4M3 { .. }
            ));
        }
    }

    #[test]
    fn test_corrupt_and_malformed_safetensors_and_gguf_headers_never_panic() {
        let dir = std::env::temp_dir().join(format!("dk_corrupt_archive_fuzz_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);

        let check_err = |name: &str, bytes: &[u8]| {
            let p = dir.join(name);
            std::fs::write(&p, bytes).unwrap();
            let res = SafetensorsFile::open(&p);
            assert!(res.is_err(), "expected clean Err on corrupt archive {name}");
        };

        // 1. Huge u64::MAX safetensors header length (overflow probe):
        check_err("overflow_hdr.safetensors", &[0xFF; 16]);
        // 2. Out-of-bounds `data_offsets`:
        let bad_off_json = br#"{"w":{"dtype":"F32","shape":[4,4],"data_offsets":[0,999999]}}"#;
        let mut bad_st = (bad_off_json.len() as u64).to_le_bytes().to_vec();
        bad_st.extend_from_slice(bad_off_json);
        bad_st.extend_from_slice(&[0u8; 16]);
        check_err("oob_offsets.safetensors", &bad_st);
        // 3. Inverted `data_offsets` `[16, 4]`:
        let inv_off_json = br#"{"w":{"dtype":"F32","shape":[4],"data_offsets":[16,4]}}"#;
        let mut inv_st = (inv_off_json.len() as u64).to_le_bytes().to_vec();
        inv_st.extend_from_slice(inv_off_json);
        inv_st.extend_from_slice(&[0u8; 32]);
        check_err("inverted_offsets.safetensors", &inv_st);
        // 4. Negative / invalid shape entry:
        let neg_shape_json = br#"{"w":{"dtype":"F32","shape":[-4,4],"data_offsets":[0,16]}}"#;
        let mut neg_st = (neg_shape_json.len() as u64).to_le_bytes().to_vec();
        neg_st.extend_from_slice(neg_shape_json);
        neg_st.extend_from_slice(&[0u8; 16]);
        check_err("neg_shape.safetensors", &neg_st);
        // 5. GGUF with `u64::MAX` `n_kv` / `n_tensors` (capacity overflow probe):
        let mut bad_gguf = Vec::new();
        bad_gguf.extend_from_slice(b"GGUF");
        bad_gguf.extend_from_slice(&3u32.to_le_bytes());
        bad_gguf.extend_from_slice(&u64::MAX.to_le_bytes());
        bad_gguf.extend_from_slice(&u64::MAX.to_le_bytes());
        check_err("huge_counts.gguf", &bad_gguf);
        // 6. Truncated GGUF mid-tensor table:
        let mut trunc_gguf = Vec::new();
        trunc_gguf.extend_from_slice(b"GGUF");
        trunc_gguf.extend_from_slice(&3u32.to_le_bytes());
        trunc_gguf.extend_from_slice(&2u64.to_le_bytes());
        trunc_gguf.extend_from_slice(&0u64.to_le_bytes());
        trunc_gguf.extend_from_slice(&4u64.to_le_bytes());
        trunc_gguf.extend_from_slice(b"blk0");
        check_err("truncated.gguf", &trunc_gguf);

        // The scale range fits the file but omits the last group of a 256-column W6 row.
        let path = dir.join("short_scales.safetensors");
        write_raw_safetensors(&path, &[], &[
            RawSafetensorEntry { name: "x.weight", dtype: "I8", shape: &[1, 192], data: &[0; 192] },
            RawSafetensorEntry { name: "x.weight_s_rel", dtype: "F8_E4M3", shape: &[1, 16], data: &[0; 15] },
            RawSafetensorEntry { name: "x.weight_s_channel", dtype: "F32", shape: &[1], data: &[0; 4] },
        ]).unwrap();
        assert!(SafetensorsFile::open(&path).and_then(|st| st.module_quant_spec("x")).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn test_dkst_sidecar_roundtrip_and_invalidation() {
        let dir = std::env::temp_dir().join(format!("dk_dkst_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let st_path = dir.join("sample.safetensors");
        let cache_dir = dir.join("dkst_cache");

        let write_mini_st = |p: &Path, shape: &[usize], vals: &[f32]| {
            let mut data = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                data.extend_from_slice(&v.to_le_bytes());
            }
            let hdr = serde_json::json!({
                "__metadata__": { "arch": "flux" },
                "w0": { "dtype": "F32", "shape": shape, "data_offsets": [0, data.len()] }
            });
            let hdr_bytes = serde_json::to_vec(&hdr).unwrap();
            let mut out = (hdr_bytes.len() as u64).to_le_bytes().to_vec();
            out.extend_from_slice(&hdr_bytes);
            out.extend_from_slice(&data);
            std::fs::write(p, out).unwrap();
        };

        write_mini_st(&st_path, &[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let (st1, hit1) = SafetensorsFile::open_with_dkst_cache(&st_path, &cache_dir).unwrap();
        assert!(!hit1, "first open must populate .dkst sidecar");
        assert_eq!(st1.read_f32_vec("w0").unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        let (st2, hit2) = SafetensorsFile::open_with_dkst_cache(&st_path, &cache_dir).unwrap();
        assert!(hit2, "second open must hit .dkst binary header sidecar");
        assert_eq!(st2.metadata_str("arch"), Some("flux"));
        assert_eq!(st2.meta("w0").unwrap().shape, vec![2, 3]);
        assert_eq!(st2.read_f32_vec("w0").unwrap(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);

        // Windows cannot truncate a checkpoint while its source mappings are open.
        drop(st1);
        drop(st2);

        // Mutating the checkpoint invalidates the sidecar cleanly:
        write_mini_st(&st_path, &[2, 2], &[9.0, 8.0, 7.0, 6.0]);
        let (st3, hit3) = SafetensorsFile::open_with_dkst_cache(&st_path, &cache_dir).unwrap();
        assert!(!hit3, "mutated checkpoint must miss old .dkst sidecar");
        assert_eq!(st3.read_f32_vec("w0").unwrap(), vec![9.0, 8.0, 7.0, 6.0]);

        drop(st3);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn test_unaligned_lora_pair_direct_pack_and_mapped_pairs() {
        // 1-byte-misaligned buffers for F32, BF16, and F16 LoRA tensors.
        let a_vals = [1.0f32, -2.0, 0.5, 4.0, -0.25, 3.0];
        let b_vals = [2.0f32, -1.0, 0.25, 0.75, -3.0, 1.5];

        let mut a_f32_misaligned = vec![0xAAu8];
        for v in a_vals {
            a_f32_misaligned.extend_from_slice(&v.to_le_bytes());
        }
        let mut b_bf16_misaligned = vec![0xBBu8];
        for v in b_vals {
            b_bf16_misaligned.extend_from_slice(&bf16::from_f32(v).to_bits().to_le_bytes());
        }

        let a_slice = &a_f32_misaligned[1..];
        let b_slice = &b_bf16_misaligned[1..];
        assert_ne!(a_slice.as_ptr() as usize % 4, 0);
        assert_ne!(b_slice.as_ptr() as usize % 2, 0);

        let arch = MappedLoraPairs::new(
            vec![(
                "diffusion_model.blocks.0.attn.qkv_proj.weight".to_string(),
                MappedLoraPairEntry {
                    lora_a_ptr: a_slice.as_ptr() as usize,
                    lora_a_len: a_slice.len(),
                    lora_a_dtype: DType::F32,
                    lora_a_shape: vec![2, 3],
                    lora_b_ptr: b_slice.as_ptr() as usize,
                    lora_b_len: b_slice.len(),
                    lora_b_dtype: DType::BF16,
                    lora_b_shape: vec![3, 2],
                    alpha: Some(4.0), // alpha / rank = 2.0
                },
            )],
            1.0,
        );

        let pair = unsafe { arch.get_pair("blocks.0.attn.qkv_proj").unwrap().unwrap() };
        let (a_out, b_out) = pair.to_bf16_ab_alpha_folded(false).unwrap();
        for (got, &src) in a_out.iter().zip(a_vals.iter()) {
            assert_eq!(*got, bf16::from_f32(src * 2.0));
        }
        for (got, &src) in b_out.iter().zip(b_vals.iter()) {
            assert_eq!(*got, bf16::from_f32(src));
        }

        // Strided B write into wider rank_sum = 4 at col_offset = 1
        let mut b_wide = vec![bf16::ZERO; 3 * 4];
        pair.write_bf16_b_strided_into(&mut b_wide, 4, 1).unwrap();
        for row in 0..3 {
            assert_eq!(b_wide[row * 4], bf16::ZERO);
            assert_eq!(b_wide[row * 4 + 1], bf16::from_f32(b_vals[row * 2]));
            assert_eq!(b_wide[row * 4 + 2], bf16::from_f32(b_vals[row * 2 + 1]));
            assert_eq!(b_wide[row * 4 + 3], bf16::ZERO);
        }
    }

    /// Pairs given as byte ranges of two files are read from those files, at offsets that
    /// are not multiples of the element size, and a range past the end of its file is
    /// refused when the pairs are opened.
    #[test]
    fn lora_pairs_given_as_byte_ranges_are_read_from_their_files() {
        let dir = std::env::temp_dir().join(format!("dk_file_lora_pairs_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let a_vals = [1.0f32, -2.0, 0.5, 4.0, -0.25, 3.0];
        let b_vals = [2.0f32, -1.0, 0.25, 0.75, -3.0, 1.5];
        // File one holds a 3-byte header, then A as F32. File two holds 5 bytes, then B as BF16.
        let mut one = vec![0xAAu8; 3];
        one.extend(a_vals.iter().flat_map(|v| v.to_le_bytes()));
        let mut two = vec![0xBBu8; 5];
        two.extend(b_vals.iter().flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes()));
        let (path_one, path_two) = (dir.join("one.bin"), dir.join("two.bin"));
        std::fs::write(&path_one, &one).unwrap();
        std::fs::write(&path_two, &two).unwrap();

        let entry = |b_len: usize| FileLoraPairEntry {
            lora_a: FileTensorSlice {
                file: 0,
                offset: 3,
                len: 24,
                dtype: DType::F32,
                shape: vec![2, 3],
            },
            lora_b: FileTensorSlice {
                file: 1,
                offset: 5,
                len: b_len,
                dtype: DType::BF16,
                shape: vec![3, 2],
            },
            alpha: Some(4.0), // alpha / rank = 2.0
        };
        let module = "diffusion_model.blocks.0.attn.qkv_proj.weight".to_string();
        let files = vec![path_one.clone(), path_two.clone()];

        let pairs = FileLoraPairs::new(files.clone(), vec![(module.clone(), entry(12))]).unwrap();
        assert_eq!(pairs.files(), &files[..]);
        let opened = pairs.open().unwrap();
        let pair = opened.get_pair("blocks.0.attn.qkv_proj").unwrap().unwrap();
        let (a_out, b_out) = pair.to_bf16_ab_alpha_folded(false).unwrap();
        for (got, &src) in a_out.iter().zip(a_vals.iter()) {
            assert_eq!(*got, bf16::from_f32(src * 2.0));
        }
        for (got, &src) in b_out.iter().zip(b_vals.iter()) {
            assert_eq!(*got, bf16::from_f32(src));
        }
        assert!(opened.get_pair("blocks.1.attn.qkv_proj").unwrap().is_none());
        drop(opened);

        // One byte more than file two holds.
        let past_end = FileLoraPairs::new(files.clone(), vec![(module.clone(), entry(13))]).unwrap();
        assert!(past_end.open().is_err());
        // A pair that names a file the list does not have.
        assert!(FileLoraPairs::new(vec![path_one], vec![(module, entry(12))]).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    #[cfg(windows)]
    fn concurrent_checkpoint_reads_use_the_mapped_file_and_exact_offsets() {
        let path = std::env::temp_dir().join(format!("dk_range_{}.safetensors", std::process::id()));
        let data: Vec<u8> = (0..(19 << 20) + 19).map(|i| ((i * 17 + i / 4093) % 251) as u8).collect();
        let entry = RawSafetensorEntry { name: "w", dtype: "U8", shape: &[data.len()], data: &data };
        write_raw_safetensors(&path, &[], &[entry]).unwrap();
        let archive = SafetensorsFile::open(&path).unwrap();
        let watch = SafetensorsFile::open(&path).unwrap();
        let source = archive.bytes("w").unwrap();
        let ranges = [3..(10 << 20), (9 << 20) + 7..data.len(), 11..100_003];
        let expected = ranges.iter().map(|r| r.len() as u64).sum::<u64>();
        ranges.into_par_iter().for_each(|range| {
            let mut dst = vec![0; range.len()];
            assert!(read_mapped_bytes_direct(&mut dst, &source[range.clone()]));
            assert_eq!(dst, &data[range]);
        });
        assert!(!read_mapped_bytes_direct(&mut vec![0; data.len()], &data));
        drop(archive);
        assert_eq!(watch.reader_copied_bytes(), expected);
        drop(watch);
        assert_eq!(SafetensorsFile::open(&path).unwrap().reader_copied_bytes(), 0);
        std::fs::remove_file(path).unwrap();
    }

    /// A checkpoint is read from the file that was mapped, through the file object
    /// opened for overlapped reads as through the mapped one, also once its path names
    /// another file.
    #[test]
    #[cfg(windows)]
    fn a_checkpoint_whose_path_names_another_file_is_read_from_the_file_that_was_mapped() {
        let dir = std::env::temp_dir().join(format!("dk_reopen_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (path, moved) = (dir.join("w.safetensors"), dir.join("moved.safetensors"));
        let data: Vec<u8> = (0..(9 << 20) + 5).map(|i| ((i * 29 + i / 4091) % 251) as u8).collect();
        let other: Vec<u8> = data.iter().map(|b| !b).collect();
        let write = |bytes: &[u8]| {
            let entry = RawSafetensorEntry { name: "w", dtype: "U8", shape: &[bytes.len()], data: bytes };
            write_raw_safetensors(&path, &[], &[entry]).unwrap();
        };
        write(&data);
        let archive = SafetensorsFile::open(&path).unwrap();
        std::fs::rename(&path, &moved).unwrap();
        write(&other);
        let source = archive.bytes("w").unwrap();
        // All but a byte of the tensor is read in overlapped requests, a mebibyte in one
        // request of the mapped file object.
        for range in [1..data.len(), 7..(1 << 20) + 7] {
            let mut dst = vec![0; range.len()];
            assert!(read_mapped_bytes_direct(&mut dst, &source[range.clone()]));
            assert!(dst == data[range.clone()], "bytes {range:?} are not the mapped file's");
        }
        drop(archive);
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_file(&moved).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A range read from the file object opened for overlapped reads holds the file's
    /// bytes up to the file's last byte, in a range of whole requests and in one that ends
    /// in part of a request. A range that runs past the end of the file fails, whether
    /// the file ends inside a request or where one begins. The file objects opened for
    /// concurrent reads, which a file that cannot be opened for overlapped reads is read
    /// through, give the same.
    #[test]
    #[cfg(windows)]
    fn overlapped_checkpoint_reads_are_exact_and_end_with_the_file() {
        const MIB: usize = 1 << 20;
        let path = std::env::temp_dir().join(format!("dk_overlapped_{}.bin", std::process::id()));
        let data: Vec<u8> = (0..20 * MIB + 4099).map(|i| ((i * 13 + i / 4093) % 251) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let reader = WindowsReader::new(File::open(&path).unwrap());
        assert!(reader.overlapped().is_some());
        let whole = |offset: usize, len: usize, read: &dyn Fn(&mut [u8], usize) -> bool| {
            let mut dst = vec![0xa5u8; len];
            (read(&mut dst, offset), data.get(offset..offset + len) == Some(&dst[..]))
        };
        let overlapped = |dst: &mut [u8], offset: usize| reader.read(dst, offset);
        let lanes = |dst: &mut [u8], offset: usize| reader.read_in_lanes(dst, offset);
        for read in [&overlapped as &dyn Fn(&mut [u8], usize) -> bool, &lanes] {
            assert_eq!(whole(4099, 16 * MIB, read), (true, true));
            assert_eq!(whole(3, 9 * MIB + 7, read), (true, true));
            assert_eq!(whole(data.len() - 8 * MIB, 8 * MIB, read), (true, true));
            assert_eq!(whole(data.len() - 9 * MIB - 5, 9 * MIB + 5, read), (true, true));
            // The file ends a byte before the range does, and 2 MiB before it does.
            assert!(!whole(data.len() - 8 * MIB, 8 * MIB + 1, read).0);
            assert!(!whole(data.len() - 8 * MIB, 10 * MIB, read).0);
            assert!(!whole(data.len(), 8 * MIB, read).0);
        }
        // Ranges read at the same time each hold their own bytes.
        [5..12 * MIB, 7 * MIB + 1..data.len(), 11 * MIB..19 * MIB + 3].into_par_iter().for_each(|range| {
            let mut dst = vec![0; range.len()];
            assert!(reader.read(&mut dst, range.start));
            assert!(dst == data[range]);
        });
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    /// A range that lies across the fourth gibibyte of a file, as most of a large
    /// checkpoint lies past it, holds the file's bytes there, through the file object
    /// opened for overlapped reads as through the synchronous ones.
    #[test]
    #[cfg(windows)]
    fn checkpoint_reads_past_four_gibibytes_hold_the_bytes_at_their_offsets() {
        use std::os::windows::fs::FileExt;
        use std::os::windows::io::{AsRawHandle, RawHandle};

        #[link(name = "kernel32")]
        extern "system" {
            fn DeviceIoControl(
                file: RawHandle, code: u32, input: *const std::ffi::c_void, input_size: u32,
                output: *mut std::ffi::c_void, output_size: u32, returned: *mut u32,
                overlapped: *mut std::ffi::c_void,
            ) -> i32;
        }
        const FSCTL_SET_SPARSE: u32 = 0x000900c4;
        const MIB: usize = 1 << 20;
        let path = std::env::temp_dir().join(format!("dk_past_4g_{}.bin", std::process::id()));
        let start = (4usize << 30) - 3 * MIB - 7;
        let data: Vec<u8> = (0..12 * MIB + 11).map(|i| ((i * 19 + i / 4093) % 251) as u8).collect();
        let file = std::fs::OpenOptions::new().read(true).write(true).create(true).truncate(true).open(&path).unwrap();
        // A sparse file takes no room on the disk for the gibibytes before the data, and
        // no time to fill them with zeros. Where a file cannot be sparse, it takes both.
        let mut returned = 0u32;
        unsafe {
            DeviceIoControl(
                file.as_raw_handle(), FSCTL_SET_SPARSE, std::ptr::null(), 0, std::ptr::null_mut(), 0,
                &mut returned, std::ptr::null_mut(),
            );
        }
        let mut written = 0;
        while written < data.len() {
            written += file.seek_write(&data[written..], (start + written) as u64).unwrap();
        }
        drop(file);
        let reader = WindowsReader::new(File::open(&path).unwrap());
        assert!(reader.overlapped().is_some());
        let mut dst = vec![0xa5u8; data.len()];
        assert!(reader.read(&mut dst, start));
        assert!(dst == data, "overlapped requests read other bytes");
        dst.fill(0xa5);
        assert!(reader.read_in_lanes(&mut dst, start));
        assert!(dst == data, "the synchronous file objects read other bytes");
        // Past the data the file ends.
        assert!(!reader.read(&mut dst, start + 1));
        drop(reader);
        std::fs::remove_file(path).unwrap();
    }

    /// An overlapped request that the system does not complete at once is waited for: it
    /// returns with the bytes that arrive later, and fails when what it reads from goes
    /// away instead. A pipe stands for a file whose bytes are not in memory, which a
    /// file written by a test is not.
    #[test]
    #[cfg(windows)]
    fn an_overlapped_request_is_waited_for_until_it_completes() {
        use std::os::windows::ffi::OsStrExt;
        use std::os::windows::io::{FromRawHandle, OwnedHandle, RawHandle};
        use std::time::{Duration, Instant};

        #[link(name = "kernel32")]
        extern "system" {
            fn CreateNamedPipeW(
                name: *const u16, open_mode: u32, pipe_mode: u32, instances: u32, out_buffer: u32,
                in_buffer: u32, timeout: u32, security: *const std::ffi::c_void,
            ) -> RawHandle;
        }
        const PIPE_ACCESS_INBOUND: u32 = 1;
        const FILE_FLAG_OVERLAPPED: u32 = 0x40000000;
        const ERROR_BROKEN_PIPE: i32 = 109;
        let name = format!(r"\\.\pipe\dk_overlapped_{}", std::process::id());
        let wide: Vec<u16> = std::ffi::OsStr::new(&name).encode_wide().chain([0]).collect();
        let pipe = unsafe {
            CreateNamedPipeW(
                wide.as_ptr(), PIPE_ACCESS_INBOUND | FILE_FLAG_OVERLAPPED, 0, 1, 0, 1 << 16, 0, std::ptr::null(),
            )
        };
        assert!(pipe != -1isize as RawHandle);
        let pipe = unsafe { OwnedHandle::from_raw_handle(pipe) };
        let mut writer = std::fs::OpenOptions::new().write(true).open(&name).unwrap();
        let sent: Vec<u8> = (0..5000).map(|i| (i % 251) as u8).collect();
        let (pause, sent) = (Duration::from_millis(300), &sent);
        std::thread::scope(|scope| {
            scope.spawn(move || {
                std::thread::sleep(pause);
                writer.write_all(sent).unwrap();
                std::thread::sleep(pause);
                // Closes the pipe's other end while the second request is in flight.
                drop(writer);
            });
            let mut got = vec![0u8; 8192];
            let asked = Instant::now();
            let n = read_overlapped(&pipe, &mut got, 0).unwrap();
            assert!(asked.elapsed() >= pause - Duration::from_millis(50));
            assert_eq!(&got[..n], &sent[..]);
            let error = read_overlapped(&pipe, &mut got, 0).unwrap_err();
            assert_eq!(error.raw_os_error(), Some(ERROR_BROKEN_PIPE));
        });
    }

    /// A range read in requests that are in flight together holds the file's bytes, at
    /// offsets and lengths that divide unevenly. The requests are for consecutive 2 MiB
    /// of the range and a last one for what remains, as many in flight at once as were
    /// allowed, or as there are requests when those are fewer, and never more. A read that
    /// delivers less than was asked is continued where it stopped. A request that fails,
    /// or that runs out of file, fails the whole read, and is the last one started when
    /// requests are made one at a time.
    #[test]
    fn a_range_is_read_in_consecutive_requests_of_two_mebibytes_several_at_once() {
        use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
        const MIB: usize = 1 << 20;
        let file: Vec<u8> = (0..41 * MIB + 77).map(|i| ((i * 37 + i / 4099) % 253) as u8).collect();
        let pool = rayon::ThreadPoolBuilder::new().num_threads(12).build().unwrap();
        // Reads `len` bytes from `offset` with `outstanding` requests allowed in flight, of
        // a source that delivers at most `most` bytes for a request and fails the requests
        // `fails` picks. Each request stays in flight until as many are as the read should
        // have at once. Returns whether the read succeeded, whether it holds the file's
        // bytes, the requests made, as (file offset, bytes asked), in the file's order,
        // and the most that were in flight together.
        let read = |offset: usize, len: usize, outstanding: usize, most: usize, fails: &(dyn Fn(usize) -> bool + Sync)| {
            let asked = std::sync::Mutex::new(Vec::new());
            let (flying, peak) = (AtomicUsize::new(0), AtomicUsize::new(0));
            let together = outstanding.min(len.div_ceil(2 * MIB));
            let mut dst = vec![0u8; len];
            let done = pool.install(|| {
                read_in_requests(&mut dst, offset, outstanding, |part, at| {
                    let at = at as usize;
                    asked.lock().unwrap().push((at, part.len()));
                    peak.fetch_max(flying.fetch_add(1, SeqCst) + 1, SeqCst);
                    let waited = std::time::Instant::now();
                    while peak.load(SeqCst) < together && waited.elapsed().as_secs() < 10 {
                        std::thread::yield_now();
                    }
                    flying.fetch_sub(1, SeqCst);
                    if fails(at) {
                        return Err(std::io::Error::other("the read failed"));
                    }
                    let n = part.len().min(most).min(file.len().saturating_sub(at));
                    part[..n].copy_from_slice(&file[at..at + n]);
                    Ok(n)
                })
            });
            let mut asked = asked.into_inner().unwrap();
            asked.sort();
            (done, done && file.get(offset..offset + len) == Some(&dst[..]), asked, peak.into_inner())
        };
        let never = |_: usize| false;

        // 8 MiB and a byte are four requests and one for the byte, all in flight at once
        // when eight may be, and two at a time when two may be.
        let five: Vec<_> = (0..4).map(|i| (5 + i * 2 * MIB, 2 * MIB)).chain([(5 + 8 * MIB, 1)]).collect();
        assert_eq!(read(5, 8 * MIB + 1, 8, usize::MAX, &never), (true, true, five.clone(), 5));
        assert_eq!(read(5, 8 * MIB + 1, 2, usize::MAX, &never), (true, true, five, 2));
        // Forty mebibytes are twenty requests, eight in flight at once, up to the file's
        // last byte.
        let end = file.len() - 40 * MIB;
        let twenty: Vec<_> = (0..20).map(|i| (end + i * 2 * MIB, 2 * MIB)).collect();
        assert_eq!(read(end, 40 * MIB, 8, usize::MAX, &never), (true, true, twenty, 8));
        // A range shorter than a request is one request.
        assert_eq!(read(4097, 123, 8, usize::MAX, &never), (true, true, vec![(4097, 123)], 1));

        // A source that delivers part of what is asked is asked for the rest from where it
        // stopped, and never for more than 2 MiB.
        let (done, right, asked, peak) = read(3, 10 * MIB - 3, 8, MIB - 3, &never);
        assert!(done && right && peak == 5);
        assert!(asked.len() > 10 && asked.iter().all(|&(_, bytes)| bytes <= 2 * MIB));
        // The third of six requests fails: with one request at a time no fourth is made.
        let third = |at: usize| at == 3 + 4 * MIB;
        let (done, _, asked, peak) = read(3, 12 * MIB, 1, usize::MAX, &third);
        assert!(!done && peak == 1);
        assert_eq!(asked, (0..3).map(|i| (3 + i * 2 * MIB, 2 * MIB)).collect::<Vec<_>>());
        assert!(!read(3, 12 * MIB, 8, usize::MAX, &third).0);
        // The file ends before the range does: inside a request, and where one begins.
        assert!(!read(file.len() - 9 * MIB, 9 * MIB + 1, 8, usize::MAX, &never).0);
        assert!(!read(file.len() - 8 * MIB, 10 * MIB, 8, usize::MAX, &never).0);
    }

    /// A range read through several file objects at once holds the file's bytes, at
    /// offsets and lengths that divide unevenly. Each lane asks for its share in order
    /// in requests of 2 MiB and a last one for what remains, with four lanes and with
    /// the fewer there are when the file could not be reopened. A read that delivers
    /// less than was asked is continued where it stopped. A lane whose read fails, or
    /// that runs out of file, fails the whole read.
    #[test]
    fn a_range_read_in_lanes_is_asked_for_in_requests_of_two_mebibytes() {
        const MIB: usize = 1 << 20;
        let file: Vec<u8> = (0..21 * MIB + 77).map(|i| ((i * 31 + i / 4099) % 253) as u8).collect();
        // Reads `len` bytes from `offset` through `lanes` lanes of a source that delivers at
        // most `most` bytes for a request and fails the requests `fails` picks. Returns
        // whether the read succeeded, whether it holds the file's bytes, and the requests
        // made, as (lane, file offset, bytes asked), in order.
        let read = |offset: usize, len: usize, lanes: usize, most: usize, fails: &(dyn Fn(usize, usize) -> bool + Sync)| {
            let asked = std::sync::Mutex::new(Vec::new());
            let mut dst = vec![0u8; len];
            let done = read_in_lanes(&mut dst, offset, lanes, |lane, part, at| {
                let at = at as usize;
                asked.lock().unwrap().push((lane, at, part.len()));
                if fails(lane, at) {
                    return Err(std::io::Error::other("the read failed"));
                }
                let n = part.len().min(most).min(file.len().saturating_sub(at));
                part[..n].copy_from_slice(&file[at..at + n]);
                Ok(n)
            });
            let mut asked = asked.into_inner().unwrap();
            asked.sort();
            (done, done && file.get(offset..offset + len) == Some(&dst[..]), asked)
        };
        let never = |_: usize, _: usize| false;

        // Four lanes share 8 MiB and a byte: three take 2 MiB and a byte, the last two
        // bytes less than 2 MiB.
        assert_eq!(
            read(5, 8 * MIB + 1, 4, usize::MAX, &never),
            (true, true, vec![
                (0, 5, 2 * MIB),
                (0, 5 + 2 * MIB, 1),
                (1, 6 + 2 * MIB, 2 * MIB),
                (1, 6 + 4 * MIB, 1),
                (2, 7 + 4 * MIB, 2 * MIB),
                (2, 7 + 6 * MIB, 1),
                (3, 8 + 6 * MIB, 2 * MIB - 2),
            ])
        );
        // Two lanes, as when the file was reopened once, and one, as when it was not.
        assert_eq!(
            read(4097, 8 * MIB + 3, 2, usize::MAX, &never),
            (true, true, vec![
                (0, 4097, 2 * MIB),
                (0, 4097 + 2 * MIB, 2 * MIB),
                (0, 4097 + 4 * MIB, 2),
                (1, 4099 + 4 * MIB, 2 * MIB),
                (1, 4099 + 6 * MIB, 2 * MIB),
                (1, 4099 + 8 * MIB, 1),
            ])
        );
        assert_eq!(
            read(0, 4 * MIB + 123, 1, usize::MAX, &never),
            (true, true, vec![(0, 0, 2 * MIB), (0, 2 * MIB, 2 * MIB), (0, 4 * MIB, 123)])
        );
        // Shares that are whole requests have no short one, up to the file's last byte.
        let end = file.len() - 8 * MIB;
        assert_eq!(
            read(end, 8 * MIB, 4, usize::MAX, &never),
            (true, true, (0..4).map(|lane| (lane, end + lane * 2 * MIB, 2 * MIB)).collect())
        );

        // A source that delivers part of what is asked is asked for the rest from where it
        // stopped, and never for more than 2 MiB.
        let (done, right, asked) = read(3, 10 * MIB - 3, 4, MIB - 3, &never);
        assert!(done && right);
        assert!(asked.len() > 10 && asked.iter().all(|&(_, _, bytes)| bytes <= 2 * MIB));
        // One lane fails its second request; the file ends before the range does.
        let third_lane_later = |lane: usize, at: usize| lane == 2 && at > 7 * MIB;
        assert!(!read(3, 10 * MIB - 3, 4, usize::MAX, &third_lane_later).0);
        assert!(!read(file.len() - 9 * MIB, 9 * MIB + 1, 4, usize::MAX, &never).0);
    }

    /// The bytes readers are counted to have copied out of a file are those a read
    /// delivered. A read that fails counts nothing and leaves the copy to its caller.
    #[test]
    #[cfg(target_os = "linux")]
    fn a_read_that_fails_is_not_counted_as_copied() {
        let dir = std::env::temp_dir().join(format!("dk_failed_read_test_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let data: Vec<u8> = (0..(1usize << 20) + 5).map(|j| (j * 13 + j / 4093) as u8).collect();
        let open = |name: &str| {
            let path = dir.join(name);
            let entry = RawSafetensorEntry { name: "w", dtype: "U8", shape: &[data.len()], data: &data };
            write_raw_safetensors(&path, &[], &[entry]).unwrap();
            (SafetensorsFile::open(&path).unwrap(), path)
        };
        let (read, read_path) = open("read.safetensors");
        let mut dst = vec![0u8; data.len()];
        assert!(read_mapped_bytes_direct(&mut dst, read.bytes("w").unwrap()));
        assert_eq!(dst, data);
        assert_eq!(read.reader_copied_bytes(), data.len() as u64);

        // A file that is gone by its first read cannot be opened for it.
        let (gone, gone_path) = open("gone.safetensors");
        std::fs::remove_file(&gone_path).unwrap();
        assert!(!read_mapped_bytes_direct(&mut dst, gone.bytes("w").unwrap()));
        assert_eq!(gone.reader_copied_bytes(), 0);

        drop((read, gone));
        std::fs::remove_file(&read_path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// Only pages that lie whole within byte ranges are named to the system: a page that
    /// also holds a byte outside them belongs to someone else as well.
    #[test]
    #[cfg(target_os = "linux")]
    fn only_pages_whole_within_the_ranges_are_given_up() {
        // A page is as large as the system says: 4, 16 and 64 KiB are all in use.
        for p in [4096, 16384, 65536] {
            let len = 10 * p + 100;
            let pages = |ranges: &[std::ops::Range<usize>]| file_cache::whole_pages(ranges, len, p);
            assert_eq!(pages(&[1..2 * p]), [p..2 * p]);
            assert_eq!(pages(&[p..2 * p - 1, 0..0]), []);
            // Ranges that touch are one run, in whatever order they come; one byte between
            // two ranges keeps its page.
            assert_eq!(pages(&[p + 904..3 * p + 1, 100..p + 904]), [p..3 * p]);
            assert_eq!(pages(&[2 * p - 1..3 * p, 0..p + 10, p..2 * p]), [0..3 * p]);
            assert_eq!(pages(&[100..p + 904, p + 905..3 * p]), [2 * p..3 * p]);
            // The last page of the file is whole once a range reaches the end of the file.
            assert_eq!(pages(&[9 * p + 1..len]), [10 * p..11 * p]);
            assert_eq!(pages(&[9 * p..len - 1]), [9 * p..10 * p]);
            assert_eq!(pages(&[10 * p..usize::MAX]), [10 * p..11 * p]);
        }
    }

    /// A directory of a test's own under the system's temporary directory, made new. A
    /// directory that is already there is someone else's, whatever its name says: it is
    /// left as it is and another name is taken.
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn fresh_test_dir(tag: &str) -> PathBuf {
        let pid = std::process::id();
        (0u32..)
            .map(|n| std::env::temp_dir().join(format!("dk_{tag}_test_{pid}_{n}")))
            .find(|dir| match std::fs::create_dir(dir) {
                Ok(()) => true,
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => false,
                Err(e) => panic!("{}: {e}", dir.display()),
            })
            .unwrap()
    }

    /// The file cache of an open weight file is that of the file its mapping was made
    /// from, also once its path names another file. Pages this process has mapped are
    /// given up with the others, which dropping them from the process alone
    /// (`release_open_file_pages`) does not do. Nothing is given up of a range with a
    /// page that is not on the disk yet, and nothing once the file is closed.
    #[test]
    #[cfg(all(target_os = "linux", target_pointer_width = "64"))]
    fn the_file_cache_given_up_is_that_of_the_file_that_was_mapped() {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;
        let page = file_cache::page_size().unwrap();
        // How many pages of `file` the file cache holds, found without bringing any in.
        let cached = |file: &File| -> usize {
            let map = unsafe { MmapOptions::new().map(file).unwrap() };
            let mut pages = vec![0u8; map.len().div_ceil(page)];
            assert_eq!(unsafe { mincore(map.as_ptr() as *mut _, map.len(), pages.as_mut_ptr()) }, 0);
            pages.iter().filter(|p| *p & 1 == 1).count()
        };
        let dir = fresh_test_dir("file_cache");
        let (path, other_path) = (dir.join("weights.safetensors"), dir.join("other.safetensors"));
        let data: Vec<u8> = (0..8usize << 20).map(|j| (j * 31 + j / 4093) as u8).collect();
        let entry = RawSafetensorEntry { name: "w", dtype: "U8", shape: &[data.len()], data: &data };
        for path in [&path, &other_path] {
            write_raw_safetensors(path, &[], std::slice::from_ref(&entry)).unwrap();
            File::open(path).unwrap().sync_all().unwrap();
        }
        let (mapped, other) = (File::open(&path).unwrap(), File::open(&other_path).unwrap());
        let written = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        let st = SafetensorsFile::open(&path).unwrap();
        let cache = FileCachePages::at(st.mapped_addresses().start);
        let len = st.mapped_addresses().len();
        let all = len.div_ceil(page);
        // Not every file system gives pages up when asked, and not every system says
        // which pages are on the disk. Where both do, the pages must go.
        std::fs::read(&other_path).unwrap();
        let says = file_cache::on_disk(other.as_raw_fd(), &(0..len));
        unsafe { posix_fadvise(other.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        let gives_up = says && cached(&other) < all;
        // A file the system counts no cached page of is one it says nothing of: a file
        // system layered over another shows none of the pages of the file underneath.
        if cached(&other) == 0 {
            assert!(!file_cache::on_disk(other.as_raw_fd(), &(0..len)));
        }
        std::fs::rename(&other_path, &path).unwrap();

        // Brings every page into the cache and into this process.
        let bring_in = |st: &SafetensorsFile| {
            let read = st.mapped_range(0..len).unwrap().iter().step_by(page).fold(0u8, |a, b| a ^ b);
            std::hint::black_box(read);
        };
        std::fs::read(&path).unwrap();
        bring_in(&st);
        release_open_file_pages();
        assert_eq!((cached(&mapped), cached(&other)), (all, all));
        bring_in(&st);
        cache.release(&[0..len]);
        let left = cached(&mapped);
        assert_eq!(cached(&other), all, "the file the path came to name lost pages");
        if gives_up {
            assert_eq!(left, 0, "pages of the mapped file are still in the file cache");
        }
        assert!(st.bytes("w").unwrap() == data);

        // A page written again, with the bytes it had, is not on the disk until synced.
        bring_in(&st);
        std::os::unix::fs::FileExt::write_all_at(&written, &data[..4096], (len - data.len()) as u64).unwrap();
        cache.release(&[0..len]);
        assert_eq!(cached(&mapped), all, "a file with a page not yet on the disk lost pages");
        written.sync_all().unwrap();
        cache.release(&[0..len]);
        assert!(!gives_up || cached(&mapped) == 0);

        // A file is closed once its mapping is, also while its record lives on: the
        // read-ahead of a load holds the record of every file open when it started.
        bring_in(&st);
        let record = st.mapping_use.clone();
        drop(st);
        assert_eq!(cached(&mapped), all);
        cache.release(&[0..len]);
        assert_eq!(cached(&mapped), all, "a closed file lost pages");
        drop(record);
        // What the test made, and nothing else: the one file left, then its directory.
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&dir).unwrap();
    }

    /// A tensor copied out of a weight file's mapping holds the file's bytes whether they
    /// come from the disk directly or from the file cache, at offsets and lengths that are
    /// not multiples of a disk block, up to the last byte of the file.
    #[test]
    #[cfg(target_os = "linux")]
    fn tensors_read_directly_from_disk_hold_the_bytes_of_the_file() {
        use std::os::unix::io::AsRawFd;
        extern "C" {
            fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        }
        const POSIX_FADV_DONTNEED: i32 = 4;

        let dir = std::env::temp_dir().join(format!("dk_direct_read_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("weights.safetensors");
        let pattern = |salt: usize, len: usize| -> Vec<u8> {
            (0..len).map(|j| ((j * 31 + j / 4093 + salt) % 251) as u8).collect()
        };
        let tensors = [
            ("a", pattern(1, (9 << 20) + 13)),
            ("b", pattern(2, 3 << 20)),
            ("c", pattern(3, (14 << 20) + 4097)),
        ];
        let shapes: Vec<[usize; 1]> = tensors.iter().map(|(_, data)| [data.len()]).collect();
        let entries: Vec<RawSafetensorEntry<'_>> = tensors
            .iter()
            .zip(&shapes)
            .map(|((name, data), shape)| RawSafetensorEntry {
                name,
                dtype: "U8",
                shape,
                data,
            })
            .collect();
        write_raw_safetensors(&path, &[], &entries).unwrap();
        let written = File::open(&path).unwrap();
        written.sync_all().unwrap();

        let st = SafetensorsFile::open(&path).unwrap();
        let followed = |st: &SafetensorsFile| {
            use std::sync::atomic::Ordering::Relaxed;
            let mapping = std::sync::Arc::clone(st.mapping_use.as_ref().unwrap());
            FollowedFile {
                handed_out_at_start: mapping.handed_out_bytes.load(Relaxed),
                reader_fetched_at_start: mapping.reader_fetched_bytes.load(Relaxed),
                mapping,
            }
        };
        // A tensor too small to be read directly comes through the file cache.
        let through_cache = followed(&st);
        let _ = st.bytes("b").unwrap();
        assert!(through_cache.wants_read_ahead(), "a file read through the file cache is not read ahead");
        let fetched_by_reader = followed(&st);
        let mut all_direct = true;
        for in_cache in [false, true] {
            if !in_cache {
                // Pages just written are in the file cache; a file system that keeps them
                // there regardless is read from the cache, which the second round covers.
                unsafe { posix_fadvise(written.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
            }
            let before = direct_read_bytes();
            let mut expected_from_disk = 0u64;
            for (name, data) in &tensors {
                let src = st.bytes(name).unwrap();
                let on_disk_only = !direct_read::in_file_cache(&src[..1 << 20]);
                let mut dst = vec![0u8; src.len()];
                let direct = read_mapped_bytes_direct(&mut dst, src);
                all_direct &= direct || src.len() < (4 << 20);
                if direct {
                    assert!(&dst == data, "tensor {name} read wrong (in_cache={in_cache})");
                    if on_disk_only {
                        expected_from_disk += 1 << 20;
                    }
                } else {
                    assert!(src == &data[..], "tensor {name} mapped wrong");
                }
            }
            let from_disk = direct_read_bytes() - before;
            assert!(from_disk >= expected_from_disk, "bytes not in the file cache were not read from disk");
            if in_cache {
                assert_eq!(from_disk, 0, "bytes in the file cache were read from disk");
            } else if all_direct {
                assert!(
                    !fetched_by_reader.wants_read_ahead(),
                    "a file whose readers fetch its bytes themselves is read ahead as well"
                );
            }
            // Bring every page into the file cache for the second round.
            for (name, data) in &tensors {
                assert!(st.bytes(name).unwrap() == &data[..]);
            }
        }
        let mut dst = vec![0u8; 8 << 20];
        assert!(!read_mapped_bytes_direct(&mut dst, &vec![1u8; 8 << 20]));

        // A file read ahead on speculation waits for a load that is reading. The file is a
        // second one whose pages this process has not touched, so the system can drop them.
        let named_path = dir.join("named.safetensors");
        write_raw_safetensors(&named_path, &[], &entries).unwrap();
        let named_written = File::open(&named_path).unwrap();
        named_written.sync_all().unwrap();
        unsafe { posix_fadvise(named_written.as_raw_fd(), 0, 0, POSIX_FADV_DONTNEED) };
        let named = SafetensorsFile::open(&named_path).unwrap();
        let far = &named.bytes("c").unwrap()[4 << 20..5 << 20];
        if !direct_read::in_file_cache(far) {
            let load = OpenFileReadAhead::start();
            read_file_ahead(&named_path);
            std::thread::sleep(std::time::Duration::from_millis(100));
            assert!(!direct_read::in_file_cache(far), "a file was read ahead while a load was reading");
            drop(load);
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
            while !direct_read::in_file_cache(far) && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            assert!(direct_read::in_file_cache(far), "the file was not read ahead once the load had ended");
        }
        drop(named);
        drop(st);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The read-ahead reads a file only once a reader has taken a tensor from it, skips the
    /// chunks readers already took, and leaves the other open files alone.
    #[test]
    #[cfg(unix)]
    fn read_ahead_follows_the_reader_and_leaves_other_open_files_alone() {
        use std::sync::atomic::Ordering::Relaxed;
        use std::time::{Duration, Instant};

        let dir = std::env::temp_dir().join(format!("dk_read_ahead_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tensor = vec![7u8; READ_AHEAD_CHUNK];
        let write = |path: &Path| {
            let entries: Vec<RawSafetensorEntry<'_>> = ["a", "b", "c", "d"]
                .into_iter()
                .map(|name| RawSafetensorEntry {
                    name,
                    dtype: "BF16",
                    shape: &[READ_AHEAD_CHUNK / 2],
                    data: &tensor,
                })
                .collect();
            write_raw_safetensors(path, &[], &entries).unwrap();
        };
        let (read_path, idle_path) = (dir.join("read.safetensors"), dir.join("idle.safetensors"));
        write(&read_path);
        write(&idle_path);
        let read = SafetensorsFile::open(&read_path).unwrap();
        let idle = SafetensorsFile::open(&idle_path).unwrap();
        let states = |st: &SafetensorsFile| -> Vec<u8> {
            let mapping = st.mapping_use.as_ref().unwrap();
            mapping.chunks.iter().map(|c| c.load(Relaxed)).collect()
        };

        let read_ahead = OpenFileReadAhead::start();
        assert_eq!(idle.bf16_byte_len("b").unwrap(), READ_AHEAD_CHUNK);
        std::thread::sleep(Duration::from_millis(50));
        assert!(
            states(&read).iter().all(|&s| s == CHUNK_UNREAD),
            "a file no reader has started on was read ahead"
        );

        let meta = read.meta("c").unwrap();
        let taken = (read.header_offset + meta.data_start) / READ_AHEAD_CHUNK
            ..=(read.header_offset + meta.data_end - 1) / READ_AHEAD_CHUNK;
        let _ = read.bytes("c").unwrap();
        let deadline = Instant::now() + Duration::from_secs(20);
        while states(&read).contains(&CHUNK_UNREAD) && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        drop(read_ahead);

        for (chunk, &state) in states(&read).iter().enumerate() {
            let expected = if taken.contains(&chunk) {
                CHUNK_HANDED_OUT
            } else {
                CHUNK_READ_AHEAD
            };
            assert_eq!(state, expected, "chunk {chunk} of the file being read");
        }
        let mapping = read.mapping_use.as_ref().unwrap();
        assert_eq!(
            mapping.chunks_read_ahead.load(Relaxed),
            mapping.chunks.len() - taken.count()
        );
        assert!(
            states(&idle).iter().all(|&s| s == CHUNK_UNREAD),
            "an open file no reader took anything from was read ahead"
        );
        drop((read, idle));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Mappings of one file that are open at the same time share the record of what readers
    /// took, whichever path each was opened by, so a read-ahead skips through one mapping
    /// what a reader took through another. A mapping opened once all others are closed
    /// starts a record of its own.
    #[test]
    #[cfg(unix)]
    fn mappings_of_one_file_open_together_share_what_readers_took() {
        use std::sync::atomic::Ordering::Relaxed;

        let dir = std::env::temp_dir().join(format!("dk_shared_use_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let tensor = vec![3u8; READ_AHEAD_CHUNK];
        let entries: Vec<RawSafetensorEntry<'_>> = ["a", "b", "c"]
            .into_iter()
            .map(|name| RawSafetensorEntry {
                name,
                dtype: "U8",
                shape: &[READ_AHEAD_CHUNK],
                data: &tensor,
            })
            .collect();
        let path = dir.join("weights.safetensors");
        write_raw_safetensors(&path, &[], &entries).unwrap();
        let states = |st: &SafetensorsFile| -> Vec<u8> {
            let mapping = st.mapping_use.as_ref().unwrap();
            mapping.chunks.iter().map(|c| c.load(Relaxed)).collect()
        };

        let first = SafetensorsFile::open(&path).unwrap();
        let second = SafetensorsFile::open(dir.join(".").join("weights.safetensors")).unwrap();
        let meta = first.meta("b").unwrap();
        let taken = (first.header_offset + meta.data_start) / READ_AHEAD_CHUNK
            ..=(first.header_offset + meta.data_end - 1) / READ_AHEAD_CHUNK;
        let _ = first.bytes("b").unwrap();
        // Another test's read-ahead may mark the chunks no reader took, so only the chunks
        // handed out are looked at.
        let handed_out = |st: &SafetensorsFile| -> Vec<usize> {
            let states = states(st);
            (0..states.len()).filter(|&c| states[c] == CHUNK_HANDED_OUT).collect()
        };
        let expected: Vec<usize> = taken.collect();
        assert_eq!(handed_out(&second), expected, "a second mapping does not see what the first handed out");

        drop(first);
        let third = SafetensorsFile::open(&path).unwrap();
        assert_eq!(handed_out(&third), expected, "a mapping opened beside an open one started anew");

        drop((second, third));
        let alone = SafetensorsFile::open(&path).unwrap();
        assert!(
            handed_out(&alone).is_empty(),
            "a mapping opened after the file was closed kept the old record"
        );
        drop(alone);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

impl Drop for SafetensorsFile {
    fn drop(&mut self) {
        let addr = self.mmap.as_ptr() as usize;
        OPEN_MAPPINGS.lock().unwrap().retain(|m| m.addr != addr);
        if dinkster_hal::has_integrated_gpu_active() {
            self.evict_os_page_cache();
        }
    }
}

/// One mapping of an open weight file.
struct OpenMapping {
    addr: usize,
    used: std::sync::Arc<MappingUse>,
    // A path can be replaced while the original mapping is still live.
    #[cfg(windows)]
    file: std::sync::Arc<WindowsReader>,
}

#[cfg(windows)]
struct WindowsReader {
    mapped: File,
    readers: std::sync::OnceLock<Vec<File>>,
    /// The mapped file opened once more for overlapped reads, `None` when it could not be.
    /// Never read through `File`: a synchronous read of this object returns before the
    /// request completes.
    overlapped: std::sync::OnceLock<Option<std::os::windows::io::OwnedHandle>>,
}

#[cfg(windows)]
impl WindowsReader {
    fn new(mapped: File) -> Self {
        WindowsReader {
            mapped,
            readers: std::sync::OnceLock::new(),
            overlapped: std::sync::OnceLock::new(),
        }
    }

    fn read(&self, dst: &mut [u8], offset: usize) -> bool {
        use std::os::windows::fs::FileExt;

        if dst.len() < 8 << 20 {
            return fill_from(dst, offset, dst.len(), |part, at| self.mapped.seek_read(part, at));
        }
        match self.overlapped() {
            Some(file) => read_in_requests(dst, offset, OUTSTANDING_REQUESTS, |part, at| {
                read_overlapped(file, part, at)
            }),
            None => self.read_in_lanes(dst, offset),
        }
    }

    /// Opens the mapped object again, never its path, with the file flags given. The
    /// mapping owns the input handle; a successful reopen returns a new handle that the
    /// caller owns.
    fn reopen(&self, flags: u32) -> Option<std::os::windows::io::RawHandle> {
        use std::os::windows::io::{AsRawHandle, RawHandle};

        #[link(name = "kernel32")]
        extern "system" {
            fn ReOpenFile(file: RawHandle, access: u32, share: u32, flags: u32) -> RawHandle;
        }
        const GENERIC_READ: u32 = 0x80000000;
        const SHARE_READ_WRITE_DELETE: u32 = 1 | 2 | 4;
        let handle = unsafe {
            ReOpenFile(self.mapped.as_raw_handle(), GENERIC_READ, SHARE_READ_WRITE_DELETE, flags)
        };
        (handle != -1isize as RawHandle).then_some(handle)
    }

    /// The file object for overlapped reads. Requests on it are not queued behind one
    /// another as on a synchronous file object, so one object carries all of them.
    fn overlapped(&self) -> Option<&std::os::windows::io::OwnedHandle> {
        use std::os::windows::io::{FromRawHandle, OwnedHandle};

        const FILE_FLAG_OVERLAPPED: u32 = 0x40000000;
        self.overlapped
            .get_or_init(|| {
                self.reopen(FILE_FLAG_OVERLAPPED)
                    .map(|handle| unsafe { OwnedHandle::from_raw_handle(handle) })
            })
            .as_ref()
    }

    /// Reads through the mapped file object and up to three synchronous ones more, for a
    /// file that could not be opened for overlapped reads.
    fn read_in_lanes(&self, dst: &mut [u8], offset: usize) -> bool {
        use std::os::windows::fs::FileExt;
        use std::os::windows::io::FromRawHandle;

        // Duplicated handles share a synchronous file object's I/O queue. Reopen the
        // mapped object so disjoint ranges can be in flight together.
        let readers = self.readers.get_or_init(|| {
            let mut files = Vec::new();
            for _ in 0..3 {
                let Some(handle) = self.reopen(0) else { break };
                // Closed by File when this mapping goes away.
                files.push(unsafe { File::from_raw_handle(handle) });
            }
            files
        });
        read_in_lanes(dst, offset, readers.len() + 1, |lane, part, at| {
            let file = if lane == 0 { &self.mapped } else { &readers[lane - 1] };
            file.seek_read(part, at)
        })
    }
}

/// Reads into `part` from byte `at` of `file`, a file object opened for overlapped reads,
/// and returns once the request has completed, however it ends: until then the request
/// writes to `part` and to the record of its state, which both live in this call.
#[cfg(windows)]
fn read_overlapped(
    file: &std::os::windows::io::OwnedHandle,
    part: &mut [u8],
    at: u64,
) -> std::io::Result<usize> {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle, RawHandle};

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        event: RawHandle,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn CreateEventW(
            security: *const std::ffi::c_void, manual_reset: i32, signaled: i32, name: *const u16,
        ) -> RawHandle;
        fn ReadFile(
            file: RawHandle, buffer: *mut u8, bytes: u32, read: *mut u32, overlapped: *mut Overlapped,
        ) -> i32;
        fn GetOverlappedResult(
            file: RawHandle, overlapped: *mut Overlapped, read: *mut u32, wait: i32,
        ) -> i32;
    }
    const ERROR_IO_PENDING: i32 = 997;
    const STATUS_PENDING: usize = 0x103;

    // Each request waits on an event of its own: the file object is signaled when any of
    // the requests on it completes.
    let event = unsafe { CreateEventW(std::ptr::null(), 1, 0, std::ptr::null()) };
    if event.is_null() {
        return Err(std::io::Error::last_os_error());
    }
    let event = unsafe { OwnedHandle::from_raw_handle(event) };
    let mut request = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: at as u32,
        offset_high: (at >> 32) as u32,
        event: event.as_raw_handle(),
    };
    // The system writes the request's state through this pointer until it completes.
    let request = std::ptr::addr_of_mut!(request);
    let file = file.as_raw_handle();
    let ask = part.len().min(0x7fff_f000) as u32;
    let mut read = 0u32;
    if unsafe { ReadFile(file, part.as_mut_ptr(), ask, &mut read, request) } != 0 {
        return Ok(read as usize);
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() != Some(ERROR_IO_PENDING) {
        // The request was not started, as at the end of the file.
        return Err(error);
    }
    loop {
        if unsafe { GetOverlappedResult(file, request, &mut read, 1) } != 0 {
            return Ok(read as usize);
        }
        let error = std::io::Error::last_os_error();
        if unsafe { std::ptr::addr_of!((*request).internal).read_volatile() } != STATUS_PENDING {
            return Err(error);
        }
        // The wait failed, not the request, which is still in flight.
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

/// The most one request asks of a file object when several requests read a range
/// together. Four file objects gave a higher rate on an NVMe disk in requests of this size
/// than in one request each for a quarter of a tensor.
#[cfg(any(windows, test))]
const LANE_REQUEST: usize = 2 << 20;

/// The requests of one range that are in flight together on the file object opened for
/// overlapped reads.
#[cfg(windows)]
const OUTSTANDING_REQUESTS: usize = 8;

/// Fills `dst` with the bytes from `offset` on of the file `read_at` reads, in requests
/// for consecutive `LANE_REQUEST` bytes of the range and a last one for what remains, up
/// to `outstanding` of them in flight at once. Requests are started in the order of the
/// file. False when a read fails or the file ends first: a reader that sees the failure
/// starts no further request. Every request in flight completes before this returns, as
/// it does when a read panics.
#[cfg(any(windows, test))]
fn read_in_requests(
    dst: &mut [u8],
    offset: usize,
    outstanding: usize,
    read_at: impl Fn(&mut [u8], u64) -> std::io::Result<usize> + Sync,
) -> bool {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    let failed = AtomicBool::new(false);
    let readers = outstanding.min(dst.len().div_ceil(LANE_REQUEST));
    let requests = std::sync::Mutex::new(dst.chunks_mut(LANE_REQUEST).enumerate());
    rayon::scope(|scope| {
        for _ in 0..readers {
            scope.spawn(|_| loop {
                if failed.load(Relaxed) {
                    break;
                }
                let Some((index, part)) = requests.lock().unwrap().next() else { break };
                if !fill_from(part, offset + index * LANE_REQUEST, LANE_REQUEST, &read_at) {
                    failed.store(true, Relaxed);
                }
            });
        }
    });
    !failed.into_inner()
}

/// Fills `dst` with the bytes from `offset` on of the file `read_at` reads, in requests
/// of at most `request` bytes. False when a read fails or the file ends first.
#[cfg(any(windows, test))]
fn fill_from(
    dst: &mut [u8],
    offset: usize,
    request: usize,
    read_at: impl Fn(&mut [u8], u64) -> std::io::Result<usize>,
) -> bool {
    let mut done = 0;
    while done < dst.len() {
        let ask = (dst.len() - done).min(request);
        match read_at(&mut dst[done..done + ask], (offset + done) as u64) {
            Ok(0) | Err(_) => return false,
            Ok(n) => done += n,
        }
    }
    true
}

/// Fills `dst` with the bytes from `offset` on of a file through `lanes` file objects at
/// once. Each lane takes an equal share of the range, the last what is left of it, and
/// reads its share in order in requests of at most `LANE_REQUEST` bytes, down to a last
/// request for what remains. `read_at` reads through the file object of the lane it is
/// given. False when any lane's read fails or the file ends first.
#[cfg(any(windows, test))]
fn read_in_lanes(
    dst: &mut [u8],
    offset: usize,
    lanes: usize,
    read_at: impl Fn(usize, &mut [u8], u64) -> std::io::Result<usize> + Sync,
) -> bool {
    let share = dst.len().div_ceil(lanes).max(1);
    dst.par_chunks_mut(share).enumerate().all(|(lane, part)| {
        fill_from(part, offset + lane * share, LANE_REQUEST, |piece, at| read_at(lane, piece, at))
    })
}

/// Identify the open file, since its path can be replaced while the mapping is live.
fn file_identity(file: &File) -> Option<(u64, u128)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        file.metadata().ok().map(|m| (m.dev(), m.ino().into()))
    }
    #[cfg(windows)]
    {
        use std::os::windows::io::{AsRawHandle, RawHandle};

        #[repr(C)]
        struct FileIdInfo {
            volume: u64,
            id: [u8; 16],
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetFileInformationByHandleEx(
                handle: RawHandle, class: i32, info: *mut FileIdInfo, size: u32,
            ) -> i32;
        }
        const FILE_ID_INFO: i32 = 18;
        let mut info = FileIdInfo { volume: 0, id: [0; 16] };
        // FileIdInfo returns the volume serial and the full 128-bit file ID, including on ReFS.
        let ok = unsafe {
            GetFileInformationByHandleEx(
                file.as_raw_handle(), FILE_ID_INFO, &mut info, std::mem::size_of::<FileIdInfo>() as u32,
            )
        };
        (ok != 0).then(|| (info.volume, u128::from_le_bytes(info.id)))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        None
    }
}

/// What readers have taken from one open weight file. The read-ahead follows the readers
/// with it: it reads the file only once a reader has started on it, from where the last
/// reader was, and no further ahead than memory can hold.
///
/// Mappings of the same file that are open at the same time share one of these. A model
/// whose parts are loaded by loaders that each open the checkpoint reads the file once in
/// all, and the read-ahead of one part must not read what another part already took.
struct MappingUse {
    /// The length of the file, and of each of its mappings.
    len: usize,
    #[cfg_attr(not(unix), allow(dead_code))]
    path: PathBuf,
    identity: Option<(u64, u128)>,
    fast_storage: std::sync::OnceLock<Option<bool>>,
    /// Bytes of tensors handed to readers since the file was opened.
    handed_out_bytes: std::sync::atomic::AtomicU64,
    /// Bytes of those that their reader fetches itself, past the file cache
    /// (`read_mapped_bytes_direct`).
    #[cfg_attr(not(unix), allow(dead_code))]
    reader_fetched_bytes: std::sync::atomic::AtomicU64,
    /// Bytes `read_mapped_bytes_direct` delivered to readers, from the disk or the file
    /// cache. Bytes a failed read left to a copy out of the mapping are not counted.
    reader_copied_bytes: std::sync::atomic::AtomicU64,
    /// File offset where the tensor handed out last ends.
    last_handed_out_end: std::sync::atomic::AtomicU64,
    /// One state per `READ_AHEAD_CHUNK` of the file: `CHUNK_UNREAD`, `CHUNK_READ_AHEAD`, or
    /// `CHUNK_HANDED_OUT`.
    chunks: Vec<std::sync::atomic::AtomicU8>,
    /// Chunks in `CHUNK_READ_AHEAD`: read into the file cache and not yet handed to a reader.
    chunks_read_ahead: std::sync::atomic::AtomicUsize,
    /// The handle the first of the mappings was made from, through which the system is
    /// told which of the file's pages its cache need not hold (`FileCachePages`). `None`
    /// when the system gave no second handle to it.
    #[cfg(target_os = "linux")]
    mapped_from: Option<File>,
    /// The file opened for reads that bypass the file cache; `None` once that has failed.
    #[cfg(target_os = "linux")]
    direct: std::sync::OnceLock<Option<File>>,
    /// The file opened for reads from the file cache that map none of its pages into this
    /// process; `None` once that has failed.
    #[cfg(target_os = "linux")]
    cached: std::sync::OnceLock<Option<File>>,
}

const CHUNK_UNREAD: u8 = 0;
const CHUNK_READ_AHEAD: u8 = 1;
const CHUNK_HANDED_OUT: u8 = 2;

impl MappingUse {
    /// For a file of `len` bytes that `mapped_from` was just mapped from.
    fn new(
        len: usize,
        path: PathBuf,
        identity: Option<(u64, u128)>,
        #[cfg_attr(not(target_os = "linux"), allow(unused_variables))] mapped_from: &File,
    ) -> Self {
        Self {
            len,
            path,
            identity,
            #[cfg(target_os = "linux")]
            mapped_from: mapped_from.try_clone().ok(),
            fast_storage: std::sync::OnceLock::new(),
            handed_out_bytes: std::sync::atomic::AtomicU64::new(0),
            reader_fetched_bytes: std::sync::atomic::AtomicU64::new(0),
            reader_copied_bytes: std::sync::atomic::AtomicU64::new(0),
            last_handed_out_end: std::sync::atomic::AtomicU64::new(0),
            chunks: (0..len.div_ceil(READ_AHEAD_CHUNK))
                .map(|_| std::sync::atomic::AtomicU8::new(CHUNK_UNREAD))
                .collect(),
            chunks_read_ahead: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(target_os = "linux")]
            direct: std::sync::OnceLock::new(),
            #[cfg(target_os = "linux")]
            cached: std::sync::OnceLock::new(),
        }
    }

    fn note_handed_out(&self, start: usize, end: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if start >= end {
            return;
        }
        self.handed_out_bytes.fetch_add((end - start) as u64, Relaxed);
        self.last_handed_out_end.store(end as u64, Relaxed);
        for chunk in &self.chunks[start / READ_AHEAD_CHUNK..=(end - 1) / READ_AHEAD_CHUNK] {
            if chunk.swap(CHUNK_HANDED_OUT, Relaxed) == CHUNK_READ_AHEAD {
                self.chunks_read_ahead.fetch_sub(1, Relaxed);
            }
        }
    }

    /// Forgets which chunks were read ahead: a new load cannot count on pages an earlier one
    /// left in the file cache.
    #[cfg(unix)]
    fn forget_read_ahead(&self) {
        for i in 0..self.chunks.len() {
            self.unclaim_chunk(i);
        }
    }

    #[cfg(unix)]
    fn unclaim_chunk(&self, i: usize) {
        use std::sync::atomic::Ordering::Relaxed;
        if self.chunks[i]
            .compare_exchange(CHUNK_READ_AHEAD, CHUNK_UNREAD, Relaxed, Relaxed)
            .is_ok()
        {
            self.chunks_read_ahead.fetch_sub(1, Relaxed);
        }
    }

    /// Takes the next unread chunk at or after the last reader's place, wrapping to the start
    /// of the file, and marks it read ahead.
    #[cfg(unix)]
    fn take_chunk_to_read_ahead(&self) -> Option<usize> {
        use std::sync::atomic::Ordering::Relaxed;
        let n = self.chunks.len();
        let from = (self.last_handed_out_end.load(Relaxed) as usize / READ_AHEAD_CHUNK).min(n);
        (from..n).chain(0..from).find(|&i| {
            let took = self.chunks[i]
                .compare_exchange(CHUNK_UNREAD, CHUNK_READ_AHEAD, Relaxed, Relaxed)
                .is_ok();
            if took {
                self.chunks_read_ahead.fetch_add(1, Relaxed);
            }
            took
        })
    }
}

/// Reads a weight range into the destination without faulting each source page into
/// the process. Windows uses the file cache; Linux can also bypass it for cold pages.
/// On false the caller must overwrite the whole destination from the mapping.
pub fn read_mapped_bytes_direct(dst: &mut [u8], src: &[u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        direct_read::read(dst, src, true)
    }
    #[cfg(windows)]
    {
        if dst.len() != src.len() || src.len() < 64 << 10 {
            return false;
        }
        let addr = src.as_ptr() as usize;
        let range = OPEN_MAPPINGS.lock().unwrap().iter().find_map(|m| {
            let offset = addr.checked_sub(m.addr)?;
            (offset.checked_add(src.len())? <= m.used.len)
                .then(|| (m.file.clone(), offset, m.used.clone()))
        });
        range.is_some_and(|(file, offset, used)| {
            let read = file.read(dst, offset);
            if read {
                used.reader_copied_bytes
                    .fetch_add(src.len() as u64, std::sync::atomic::Ordering::Relaxed);
            }
            read
        })
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = (dst, src);
        false
    }
}

/// `read_mapped_bytes_direct` for bytes the caller keeps no copy of and reads from the file
/// again: every one of them comes through the system's file cache, which then holds them
/// for the next read. A read past the cache leaves nothing there, and the disk is read
/// each time. On false the caller must overwrite the whole destination from the mapping.
pub fn read_mapped_bytes_cached(dst: &mut [u8], src: &[u8]) -> bool {
    #[cfg(target_os = "linux")]
    {
        direct_read::read(dst, src, false)
    }
    #[cfg(not(target_os = "linux"))]
    {
        read_mapped_bytes_direct(dst, src)
    }
}

/// Bytes `read_mapped_bytes_direct` has read from disk in this process.
pub fn direct_read_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        direct_read::READ_BYTES.load(std::sync::atomic::Ordering::Relaxed)
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Anonymous mappings return checkpoint scratch space to the OS on drop. Charge the
/// mapping while a reader or the reuse pool owns it, not once per read.
#[cfg(unix)]
struct ReadBuffer(memmap2::MmapMut);

#[cfg(unix)]
impl ReadBuffer {
    fn new(bytes: usize) -> Option<Self> {
        // Direct and speculative readers compete for the same room. Never call a
        // weight reclaimer here: it may be holding a lock while loading this file.
        static ADMISSION: std::sync::Mutex<()> = std::sync::Mutex::new(());
        let _guard = ADMISSION.lock().unwrap();
        let pool = dinkster_hal::HostRamPool::global();
        if pool.compute_tier2_shortfall(bytes) != 0 {
            return None;
        }
        let mapping = MmapOptions::new().len(bytes).map_anon().ok()?;
        pool.note_alloc(mapping.len());
        Some(Self(mapping))
    }
}

#[cfg(unix)]
impl Drop for ReadBuffer {
    fn drop(&mut self) {
        dinkster_hal::HostRamPool::global().note_free(self.0.len());
    }
}

#[cfg(target_os = "linux")]
mod direct_read {
    use super::{MappingUse, ReadBuffer, OPEN_MAPPINGS};
    use rayon::prelude::*;
    use std::fs::File;
    use std::os::unix::fs::{FileExt, OpenOptionsExt};
    use std::sync::{Arc, Condvar, Mutex};

    /// Bytes read by one request. Also the size of a staging buffer.
    const CHUNK: usize = 4 << 20;
    /// A tensor shorter than this is left to its caller's copy out of the mapping.
    const SMALL: usize = 64 << 10;
    /// Requests in flight at once, over every load in the process. An NVMe disk gave its
    /// full rate to between 4 and 16 readers and less to 32.
    const MAX_IN_FLIGHT: usize = 16;
    /// File offsets, lengths and buffer addresses of a direct read are multiples of this.
    const ALIGN: usize = 4096;
    const PAGE: usize = 4096;
    pub(super) const STAGING_BYTES: usize = MAX_IN_FLIGHT * (CHUNK + ALIGN);

    pub(super) static READ_BYTES: std::sync::atomic::AtomicU64 =
        std::sync::atomic::AtomicU64::new(0);

    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    const O_DIRECT: i32 = 0x4000;
    #[cfg(any(target_arch = "aarch64", target_arch = "arm"))]
    const O_DIRECT: i32 = 0x10000;
    #[cfg(not(any(
        target_arch = "x86_64",
        target_arch = "x86",
        target_arch = "aarch64",
        target_arch = "arm"
    )))]
    const O_DIRECT: i32 = 0;

    extern "C" {
        fn mincore(addr: *mut std::ffi::c_void, len: usize, vec: *mut u8) -> i32;
    }

    /// The staging buffers not in use, and how many exist. Taking one is also what bounds
    /// the requests in flight.
    static STAGING: (Mutex<(Vec<ReadBuffer>, usize)>, Condvar) =
        (Mutex::new((Vec::new(), 0)), Condvar::new());

    fn take_staging() -> Option<ReadBuffer> {
        let (lock, returned) = &STAGING;
        let mut pool = lock.lock().unwrap();
        loop {
            if let Some(buf) = pool.0.pop() {
                return Some(buf);
            }
            if pool.1 < MAX_IN_FLIGHT {
                // An unaligned file offset can span one extra page.
                let buf = ReadBuffer::new(CHUNK + ALIGN)?;
                pool.1 += 1;
                return Some(buf);
            }
            pool = returned.wait(pool).unwrap();
        }
    }

    fn return_staging(buf: ReadBuffer) {
        let (lock, returned) = &STAGING;
        lock.lock().unwrap().0.push(buf);
        returned.notify_one();
    }

    /// Gives the staging buffers no request is using back to the system. A load calls it
    /// when it ends, so the process does not keep `MAX_IN_FLIGHT` buffers between loads.
    pub(super) fn drop_idle_staging() {
        let mut pool = STAGING.0.lock().unwrap();
        pool.1 -= pool.0.len();
        pool.0.clear();
        STAGING.1.notify_all();
    }

    fn direct_file(mapping: &MappingUse) -> Option<&File> {
        mapping
            .direct
            .get_or_init(|| {
                if O_DIRECT == 0 {
                    return None;
                }
                std::fs::OpenOptions::new()
                    .read(true)
                    .custom_flags(O_DIRECT)
                    .open(&mapping.path)
                    .ok()
            })
            .as_ref()
    }

    /// Reads file bytes `off..off + dst.len()` from the file cache into `dst`. A copy out of
    /// the mapping would leave the same bytes in `dst` and their pages in this process
    /// besides, until the loader next drops them: a load would hold the file beside its
    /// packed copy for that long.
    fn read_cached(mapping: &MappingUse, off: usize, dst: &mut [u8]) -> bool {
        mapping
            .cached
            .get_or_init(|| File::open(&mapping.path).ok())
            .as_ref()
            .is_some_and(|file| file.read_exact_at(dst, off as u64).is_ok())
    }

    /// Whether every page of `bytes`, part of a mapping, is in the file cache.
    pub(super) fn in_file_cache(bytes: &[u8]) -> bool {
        let start = bytes.as_ptr() as usize / PAGE * PAGE;
        let end = (bytes.as_ptr() as usize + bytes.len()).div_ceil(PAGE) * PAGE;
        let mut pages = [0u8; CHUNK / PAGE + 2];
        let n = (end - start) / PAGE;
        if n > pages.len() {
            return false;
        }
        let rc = unsafe { mincore(start as *mut std::ffi::c_void, end - start, pages.as_mut_ptr()) };
        rc == 0 && pages[..n].iter().all(|p| p & 1 == 1)
    }

    /// Reads file bytes `off..off + dst.len()` into `dst`, which is at most `CHUNK` long.
    fn read_chunk(file: &File, off: usize, dst: &mut [u8]) -> bool {
        let Some(mut staging) = take_staging() else {
            return false;
        };
        let from = off / ALIGN * ALIGN;
        let skip = off - from;
        let want = (skip + dst.len()).div_ceil(ALIGN) * ALIGN;
        let buf = &mut staging.0[..want];
        let mut got = 0usize;
        // The last request of a file ends past its end and comes back short.
        while got < skip + dst.len() {
            match file.read_at(&mut buf[got..], (from + got) as u64) {
                Ok(0) | Err(_) => break,
                Ok(n) if n % ALIGN != 0 => {
                    got += n;
                    break;
                }
                Ok(n) => got += n,
            }
        }
        let ok = got >= skip + dst.len();
        if ok {
            dst.copy_from_slice(&buf[skip..skip + dst.len()]);
            READ_BYTES.fetch_add(dst.len() as u64, std::sync::atomic::Ordering::Relaxed);
        }
        return_staging(staging);
        ok
    }

    /// Reads `src`, bytes of an open weight file's mapping, into `dst`. With `past_cache`,
    /// what the file cache does not hold comes straight from the disk and stays out of
    /// the cache; without it, everything comes through the cache and stays there.
    pub(super) fn read(dst: &mut [u8], src: &[u8], past_cache: bool) -> bool {
        if dst.len() != src.len() || src.len() < SMALL {
            return false;
        }
        let addr = src.as_ptr() as usize;
        let mapping: Option<(usize, Arc<MappingUse>)> = OPEN_MAPPINGS
            .lock()
            .unwrap()
            .iter()
            .find(|m| m.addr <= addr && addr + src.len() <= m.addr + m.used.len)
            .map(|m| (m.addr, Arc::clone(&m.used)));
        let Some((mapping_addr, mapping)) = mapping else {
            return false;
        };
        let file_off = addr - mapping_addr;
        // Only bytes a read delivered count as copied: what a failed read leaves to a copy
        // out of the mapping does not.
        let copied = |bytes: usize| {
            mapping
                .reader_copied_bytes
                .fetch_add(bytes as u64, std::sync::atomic::Ordering::Relaxed);
        };
        if src.len() < CHUNK {
            // Too short for a request past the file cache: read through the cache, which the
            // system reads ahead into. The caller's copy out of the mapping would bring the
            // same pages into this process as well.
            let read = read_cached(&mapping, file_off, dst);
            if read {
                copied(src.len());
            }
            return read;
        }
        let file = if past_cache {
            let Some(file) = direct_file(&mapping) else {
                return false;
            };
            // Bytes the reader fetches itself: reading them ahead into the file cache
            // too would have the disk read them twice.
            mapping
                .reader_fetched_bytes
                .fetch_add(src.len() as u64, std::sync::atomic::Ordering::Relaxed);
            Some(file)
        } else {
            None
        };
        // Bytes neither read delivers are copied from the mapping, so a file system that
        // refuses such reads part way through still gives the right bytes.
        dst.par_chunks_mut(CHUNK)
            .zip(src.par_chunks(CHUNK))
            .enumerate()
            .for_each(|(i, (d, s))| {
                let off = file_off + i * CHUNK;
                let direct = file.is_some_and(|file| !in_file_cache(s) && read_chunk(file, off, d));
                if direct || read_cached(&mapping, off, d) {
                    copied(d.len());
                } else {
                    d.copy_from_slice(s);
                }
            });
        // Rebuilding a discarded block can read outside an OpenFileReadAhead scope.
        if super::LOADS_READING.load(std::sync::atomic::Ordering::Relaxed) == 0 {
            drop_idle_staging();
        }
        true
    }
}

/// Whether every disk backing `path` qualifies for file-backed weight reuse under
/// ComfyUI's platform-specific NVMe link rules. Unknown storage keeps the RAM path.
fn fast_storage(path: &Path) -> Option<bool> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        let device = std::fs::metadata(path).ok()?.dev();
        storage_speed::fast(Path::new("/sys"), device)
    }
    #[cfg(windows)]
    {
        windows_storage::fast_storage(path)
    }
    #[cfg(not(any(target_os = "linux", windows)))]
    {
        let _ = path;
        None
    }
}

#[cfg(target_os = "linux")]
mod storage_speed {
    use std::path::Path;

    fn file_name(path: &Path) -> Option<String> {
        path.file_name().map(|name| name.to_string_lossy().into_owned())
    }

    /// The disks block device `name` stands on: the disk of a partition, the devices under
    /// a stacked device and theirs in turn, or the device itself.
    fn physical_block_devices(sys: &Path, name: &str) -> Vec<String> {
        let class = sys.join("class/block");
        let mut name = name.to_string();
        if class.join(&name).join("partition").exists() {
            let disk = std::fs::canonicalize(class.join(&name)).ok();
            if let Some(disk) = disk.as_deref().and_then(Path::parent).and_then(file_name) {
                name = disk;
            }
        }
        let under: Vec<String> = std::fs::read_dir(class.join(&name).join("slaves"))
            .map(|dir| dir.filter_map(|entry| file_name(&entry.ok()?.path())).collect())
            .unwrap_or_default();
        if under.is_empty() {
            return vec![name];
        }
        under.iter().flat_map(|device| physical_block_devices(sys, device)).collect()
    }

    /// The controller of NVMe namespace `name` (`nvme1` of `nvme1n1`).
    fn nvme_controller(name: &str) -> Option<&str> {
        let digits = |s: &str| s.bytes().take_while(u8::is_ascii_digit).count();
        let controller = 4 + digits(name.strip_prefix("nvme")?);
        let namespace = name[controller..].strip_prefix('n')?;
        (controller > 4 && !namespace.is_empty() && digits(namespace) == namespace.len())
            .then(|| &name[..controller])
    }

    /// Whether disk `name` is an NVMe disk on a fast link. None when it is one and does
    /// not report its link.
    fn fast_nvme(sys: &Path, name: &str) -> Option<bool> {
        let Some(controller) = nvme_controller(name) else {
            return Some(false);
        };
        let link = sys.join("class/nvme").join(controller).join("device");
        let read = |file: &str| std::fs::read_to_string(link.join(file)).ok();
        let (speed, width) = (read("current_link_speed")?, read("current_link_width")?);
        let gts: f64 = speed.split_whitespace().next()?.parse().ok()?;
        let lanes: u32 = width.trim().parse().ok()?;
        Some((gts >= 8.0 && lanes >= 4) || (gts >= 32.0 && lanes >= 2))
    }

    /// `fast_storage` for device number `device`, as `sys` (`/sys`) describes it.
    pub(super) fn fast(sys: &Path, device: u64) -> Option<bool> {
        let major = ((device >> 32) & 0xffff_f000) | ((device >> 8) & 0xfff);
        let minor = ((device >> 12) & 0xffff_ff00) | (device & 0xff);
        let listed = sys.join(format!("dev/block/{major}:{minor}"));
        if !listed.exists() {
            return None;
        }
        let name = file_name(&std::fs::canonicalize(listed).ok()?)?;
        let disks = physical_block_devices(sys, &name);
        let fast: Vec<Option<bool>> = disks.iter().map(|disk| fast_nvme(sys, disk)).collect();
        if fast.contains(&None) {
            return None;
        }
        Some(fast.iter().all(|fast| *fast == Some(true)))
    }

    /// Storage is fast only when every disk under a file is an NVMe disk on a link of
    /// 8 GT/s with four lanes or 32 GT/s with two: through a partition, and through a
    /// stacked device whatever one of its disks is. A disk that does not report its link,
    /// and a device the system does not list, leave it unknown.
    #[test]
    fn storage_is_fast_only_when_every_disk_under_it_is_nvme_on_a_fast_link() {
        use std::os::unix::fs::symlink;
        let sys = std::env::temp_dir().join(format!("dk_storage_speed_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&sys);
        let dir = |path: &str| std::fs::create_dir_all(sys.join(path)).unwrap();
        let device = |major: u64, minor: u64| (major << 8) | minor;
        // A device at `at` under devices/, listed by number and by name.
        let list = |number: &str, name: &str, at: &str| {
            dir(&format!("devices/{at}"));
            dir("dev/block");
            dir("class/block");
            symlink(format!("../../devices/{at}"), sys.join("dev/block").join(number)).unwrap();
            symlink(format!("../../devices/{at}"), sys.join("class/block").join(name)).unwrap();
        };
        let nvme = |n: u64, link: Option<(&str, &str)>| {
            list(&format!("259:{}", 2 * n), &format!("nvme{n}n1"), &format!("nvme{n}/nvme{n}n1"));
            let part = format!("nvme{n}/nvme{n}n1/nvme{n}n1p2");
            list(&format!("259:{}", 2 * n + 1), &format!("nvme{n}n1p2"), &part);
            std::fs::write(sys.join("devices").join(&part).join("partition"), "2\n").unwrap();
            dir(&format!("class/nvme/nvme{n}/device"));
            if let Some((speed, width)) = link {
                let link = sys.join(format!("class/nvme/nvme{n}/device"));
                std::fs::write(link.join("current_link_speed"), speed).unwrap();
                std::fs::write(link.join("current_link_width"), width).unwrap();
            }
        };
        nvme(0, Some(("8.0 GT/s PCIe\n", "4\n")));
        nvme(1, Some(("16.0 GT/s PCIe\n", "4\n")));
        nvme(2, Some(("5.0 GT/s PCIe\n", "4\n")));
        nvme(3, Some(("16.0 GT/s PCIe\n", "2\n")));
        nvme(4, Some(("32.0 GT/s PCIe\n", "2\n")));
        nvme(5, None);
        nvme(6, Some(("Unknown\n", "4\n")));
        list("8:0", "sda", "sda");
        list("8:1", "sda1", "sda/sda1");
        std::fs::write(sys.join("devices/sda/sda1/partition"), "1\n").unwrap();
        // Stacked devices: on two fast disks, on a fast disk and a slow one, on another
        // stacked device, and on a disk that does not report its link.
        let stack = |n: u64, under: &[&str]| {
            list(&format!("253:{n}"), &format!("dm-{n}"), &format!("virtual/dm-{n}"));
            for name in under {
                dir(&format!("devices/virtual/dm-{n}/slaves/{name}"));
            }
        };
        stack(0, &["nvme0n1p2", "nvme1n1"]);
        stack(1, &["nvme1n1p2", "sda1"]);
        stack(2, &["dm-0", "nvme4n1p2"]);
        stack(3, &["nvme1n1p2", "nvme5n1"]);

        let fast = |major, minor| fast(&sys, device(major, minor));
        for n in 0..7 {
            let link = [Some(true), Some(true), Some(false), Some(false), Some(true), None, None][n as usize];
            assert_eq!((fast(259, 2 * n), fast(259, 2 * n + 1)), (link, link), "nvme{n}");
        }
        assert_eq!((fast(8, 0), fast(8, 1)), (Some(false), Some(false)));
        assert_eq!(fast(253, 0), Some(true));
        assert_eq!(fast(253, 1), Some(false));
        assert_eq!(fast(253, 2), Some(true));
        assert_eq!(fast(253, 3), None);
        assert_eq!(fast(0, 42), None, "a device the system does not list");
        assert_eq!(nvme_controller("nvme12n3"), Some("nvme12"));
        for name in ["nvme0", "nvme0n", "nvmen1", "nvme0n1p2", "nvme0c0n1", "sda"] {
            assert_eq!(nvme_controller(name), None, "{name}");
        }
        std::fs::remove_dir_all(&sys).unwrap();
    }
}

/// Every open weight file's mapping.
static OPEN_MAPPINGS: std::sync::Mutex<Vec<OpenMapping>> =
    std::sync::Mutex::new(Vec::new());

/// Drops the file pages that open weight files have brought into this process. A loader calls
/// it as it goes: weights already packed for the device are not read from the file again, and
/// without this a load holds the whole file in memory beside its packed copy. Pages still
/// needed come back from the system's file cache on the next read. Unix only.
pub fn release_open_file_pages() {
    #[cfg(unix)]
    {
        extern "C" {
            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
        }
        const MADV_DONTNEED: i32 = 4;
        #[cfg(target_os = "linux")]
        const MADV_COLD: i32 = 20;
        // The lock is held across the calls so a file cannot be unmapped under them.
        let open = OPEN_MAPPINGS.lock().unwrap();
        for mapping in open.iter() {
            unsafe {
                let (addr, len) = (mapping.addr as *mut std::ffi::c_void, mapping.used.len);
                // Cold first, while the pages are still mapped: that moves them to the
                // kernel's inactive list, where a memory-limited container counts them as
                // reclaimable. Pages only unmapped stay on the active list and count as the
                // container's working set.
                #[cfg(target_os = "linux")]
                let _ = madvise(addr, len, MADV_COLD);
                let _ = madvise(addr, len, MADV_DONTNEED);
            }
        }
    }
}

/// The system's file cache of one open weight file. It names the file by the handle its
/// mapping was made from, never by its path, which can come to name another file while the
/// mapping lives. It keeps nothing open: once every mapping of the file has closed it names
/// no file.
#[derive(Clone, Default)]
pub struct FileCachePages(
    #[cfg_attr(not(target_os = "linux"), allow(dead_code))] std::sync::Weak<MappingUse>,
);

impl FileCachePages {
    /// Of the open weight file whose mapping holds address `addr`; of no file when none
    /// does.
    pub fn at(addr: usize) -> Self {
        let open = OPEN_MAPPINGS.lock().unwrap();
        open.iter()
            .find(|m| m.addr <= addr && addr < m.addr + m.used.len)
            .map_or_else(Self::default, |m| Self(std::sync::Arc::downgrade(&m.used)))
    }

    /// Has the system drop from its file cache the pages of byte `ranges` of the file,
    /// for a caller that holds a copy of those bytes that stays: the cache would hold
    /// them a second time. `release_open_file_pages` does not do this; it takes the pages
    /// out of this process and leaves them in the cache.
    ///
    /// Only pages that lie whole within the ranges go, ranges that touch counting as one:
    /// a page with bytes outside them stays, as does what the cache holds in a larger
    /// unit across an end of a range. A range with a page that is not on the disk as it
    /// is in memory is left as it is, and so is every range where the system does not
    /// say. Pages another process has mapped stay. This process's mappings of the file
    /// give the pages up first, and read them from the file again when asked for them.
    /// Linux on x86_64 and aarch64 only; nothing elsewhere, and nothing once the file is
    /// closed.
    pub fn release(&self, ranges: &[std::ops::Range<usize>]) {
        #[cfg(target_os = "linux")]
        if let Some(used) = self.0.upgrade() {
            file_cache::release(&used, ranges);
        }
        #[cfg(not(target_os = "linux"))]
        let _ = ranges;
    }
}

#[cfg(target_os = "linux")]
mod file_cache {
    use super::{MappingUse, OPEN_MAPPINGS};
    use std::ffi::{c_long, c_void};
    use std::ops::Range;
    use std::os::fd::AsRawFd;

    extern "C" {
        fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
        /// Called only where `SYS_CACHESTAT` is known: file offsets are 64-bit there.
        fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
        fn syscall(number: c_long, ...) -> c_long;
        fn sysconf(name: i32) -> c_long;
    }
    const MADV_DONTNEED: i32 = 4;
    const POSIX_FADV_DONTNEED: i32 = 4;
    const SC_PAGESIZE: i32 = 30;
    /// The number of `cachestat`, which the C library has no function for. Zero on a
    /// system where that number, the advice values above and 64-bit file offsets are not
    /// known to hold together: the system then does not say which pages are on the disk,
    /// and nothing is given up.
    #[cfg(all(target_pointer_width = "64", any(target_arch = "x86_64", target_arch = "aarch64")))]
    const SYS_CACHESTAT: c_long = 451;
    #[cfg(not(all(target_pointer_width = "64", any(target_arch = "x86_64", target_arch = "aarch64"))))]
    const SYS_CACHESTAT: c_long = 0;

    #[repr(C)]
    struct CachestatRange {
        off: u64,
        len: u64,
    }

    #[repr(C)]
    #[derive(Default)]
    struct Cachestat {
        cached: u64,
        dirty: u64,
        writeback: u64,
        evicted: u64,
        recently_evicted: u64,
    }

    /// The runs of whole pages within `ranges` of a file of `len` bytes, in file order.
    /// Ranges that touch or overlap make one run. The file's last page counts as whole
    /// when a range reaches the end of the file.
    pub(super) fn whole_pages(ranges: &[Range<usize>], len: usize, page: usize) -> Vec<Range<usize>> {
        let mut sorted: Vec<Range<usize>> =
            ranges.iter().filter(|r| r.start < r.end).map(|r| r.start..r.end.min(len)).collect();
        sorted.sort_by_key(|r| r.start);
        let mut joined: Vec<Range<usize>> = Vec::new();
        for r in sorted {
            match joined.last_mut() {
                Some(last) if r.start <= last.end => last.end = last.end.max(r.end),
                _ => joined.push(r),
            }
        }
        let whole = |r: Range<usize>| {
            let end = if r.end >= len { len.next_multiple_of(page) } else { r.end / page * page };
            r.start.next_multiple_of(page)..end
        };
        joined.into_iter().map(whole).filter(|r| r.start < r.end).collect()
    }

    /// The size of a page of memory on this system. None when the system does not say.
    pub(super) fn page_size() -> Option<usize> {
        usize::try_from(unsafe { sysconf(SC_PAGESIZE) }).ok().filter(|&page| page > 0)
    }

    /// Whether the cache holds pages of `pages` of the file and every one it holds is on
    /// the disk as it is in memory. False where the system does not say: before Linux
    /// 6.5, where the call is not let through, for a file that is another user's and not
    /// this one's to write, and on a system `SYS_CACHESTAT` is not known for.
    ///
    /// False also where the system reports no page at all. Nothing is then to be given
    /// up, or the handle does not show the file's cache: on a file system layered over
    /// another, as a container's own files are on overlayfs, the pages belong to the file
    /// underneath, and before Linux 7.5 the system counts none of them, dirty or not.
    pub(super) fn on_disk(fd: i32, pages: &Range<usize>) -> bool {
        if SYS_CACHESTAT == 0 {
            return false;
        }
        let range = CachestatRange { off: pages.start as u64, len: pages.len() as u64 };
        let mut stat = Cachestat::default();
        // Every argument is passed as wide as a register: the call takes them as such.
        let (fd, flags): (c_long, c_long) = (fd.into(), 0);
        let rc = unsafe {
            syscall(SYS_CACHESTAT, fd, &range as *const CachestatRange, &mut stat as *mut Cachestat, flags)
        };
        rc == 0 && stat.cached > 0 && stat.dirty == 0 && stat.writeback == 0
    }

    pub(super) fn release(used: &std::sync::Arc<MappingUse>, ranges: &[Range<usize>]) {
        let Some(file) = &used.mapped_from else {
            return;
        };
        let Some(page) = page_size() else {
            return;
        };
        let fd = file.as_raw_fd();
        let mut runs = whole_pages(ranges, used.len, page);
        runs.retain(|run| on_disk(fd, run));
        if runs.is_empty() {
            return;
        }
        // The cache keeps a page that any process has mapped, this one included. The lock
        // is held across the calls so a file cannot be unmapped under them. A file with no
        // mapping left is closed, also while a read-ahead still holds its record.
        let open = OPEN_MAPPINGS.lock().unwrap();
        let mut mappings = open.iter().filter(|m| std::sync::Arc::ptr_eq(&m.used, used)).peekable();
        if mappings.peek().is_none() {
            return;
        }
        for mapping in mappings {
            for run in &runs {
                unsafe { madvise((mapping.addr + run.start) as *mut c_void, run.len(), MADV_DONTNEED) };
            }
        }
        drop(open);
        for run in &runs {
            unsafe { posix_fadvise(fd, run.start as i64, run.len() as i64, POSIX_FADV_DONTNEED) };
        }
    }
}

/// Reads the weight files a load is reading into the system's file cache from threads of its
/// own, until dropped. A loader that copies out of a mapping reads the disk on the copying
/// thread, one request at a time; an NVMe disk gives close to twice that to four readers.
///
/// It reads a file only once a reader has taken a tensor from it, starts from where the last
/// reader was, and stays within the file cache the system can hold
/// (`HostRamPool::file_cache_room_bytes`). Reading every open file from its start, or further
/// ahead than memory holds, pushes pages out of the cache before the load reaches them, and
/// the disk then reads them a second time. Unix only; elsewhere it does nothing.
pub struct OpenFileReadAhead {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    threads: Vec<std::thread::JoinHandle<()>>,
}

impl OpenFileReadAhead {
    /// One checkpoint load can use speculative readers and direct reads together.
    pub const fn host_capacity() -> usize {
        #[cfg(target_os = "linux")]
        let direct = direct_read::STAGING_BYTES;
        #[cfg(not(target_os = "linux"))]
        let direct = 0;
        #[cfg(unix)]
        let readers = READ_AHEAD_THREADS * READ_AHEAD_CHUNK;
        #[cfg(not(unix))]
        let readers = 0;
        direct + readers
    }

    pub fn start() -> Self {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        #[cfg(not(unix))]
        let threads = Vec::new();
        #[cfg(unix)]
        let threads = {
            // One entry for each open file, however many mappings of it are open.
            let mut files: Vec<FollowedFile> = Vec::new();
            for m in OPEN_MAPPINGS.lock().unwrap().iter() {
                use std::sync::atomic::Ordering::Relaxed;
                if files.iter().any(|f| std::sync::Arc::ptr_eq(&f.mapping, &m.used)) {
                    continue;
                }
                m.used.forget_read_ahead();
                files.push(FollowedFile {
                    mapping: std::sync::Arc::clone(&m.used),
                    handed_out_at_start: m.used.handed_out_bytes.load(Relaxed),
                    reader_fetched_at_start: m.used.reader_fetched_bytes.load(Relaxed),
                });
            }
            let files = std::sync::Arc::new(files);
            let room = std::sync::Arc::new(FileCacheRoom::default());
            LOADS_READING.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            (0..READ_AHEAD_THREADS)
                .filter_map(|_| {
                    let (stop, files, room) = (
                        std::sync::Arc::clone(&stop),
                        std::sync::Arc::clone(&files),
                        std::sync::Arc::clone(&room),
                    );
                    std::thread::Builder::new()
                        .name("dk-file-read-ahead".into())
                        .spawn(move || read_ahead_of_readers(&files, &room, &stop))
                        .ok()
                })
                .collect()
        };
        Self { stop, threads }
    }
}

impl Drop for OpenFileReadAhead {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        #[cfg(unix)]
        let last = LOADS_READING.fetch_sub(1, std::sync::atomic::Ordering::Relaxed) == 1;
        for t in self.threads.drain(..) {
            let _ = t.join();
        }
        #[cfg(target_os = "linux")]
        if last {
            direct_read::drop_idle_staging();
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        let _ = last;
    }
}

/// `HostRamPool::file_cache_room_bytes`, read from the system at most every 50 ms.
#[cfg(unix)]
#[derive(Default)]
struct FileCacheRoom {
    read: std::sync::Mutex<Option<(std::time::Instant, usize)>>,
}

#[cfg(unix)]
impl FileCacheRoom {
    fn bytes(&self) -> usize {
        let mut read = self.read.lock().unwrap();
        match *read {
            Some((at, bytes)) if at.elapsed() < std::time::Duration::from_millis(50) => bytes,
            _ => {
                let bytes = dinkster_hal::HostRamPool::global().file_cache_room_bytes();
                *read = Some((std::time::Instant::now(), bytes));
                bytes
            }
        }
    }
}

/// Weight files read ahead by `read_file_ahead` that no loader has opened yet, with their
/// sizes. Their pages are in the file cache on speculation, so a further file is read ahead
/// only while all of them fit in half the file cache the system can hold.
#[cfg(unix)]
static READ_AHEAD_UNOPENED: std::sync::Mutex<Vec<(PathBuf, u64)>> =
    std::sync::Mutex::new(Vec::new());

/// Starts reading `path` into the system's file cache on threads of their own and returns at
/// once. A caller that knows a weight file will be loaded soon, but cannot load it yet, gets
/// the disk's work done while it does something else.
///
/// The file is left alone when it, together with the files read ahead this way and not yet
/// opened, is larger than half the file cache the system can hold: the models loaded before it
/// would push its pages out again, and the disk would have read them for nothing. Unix only;
/// elsewhere it does nothing.
///
/// The read waits while a load is reading its own files: the disk gives one rate in all, and
/// a model that is loading is needed before one that is only named.
pub fn read_file_ahead(path: &Path) {
    #[cfg(unix)]
    {
        let Ok(path) = std::fs::canonicalize(path) else {
            return;
        };
        let Ok(len) = std::fs::metadata(&path).map(|m| m.len()) else {
            return;
        };
        {
            let mut unopened = READ_AHEAD_UNOPENED.lock().unwrap();
            if unopened.iter().any(|(p, _)| *p == path) {
                return;
            }
            let waiting: u64 = unopened.iter().map(|&(_, l)| l).sum();
            let room = dinkster_hal::HostRamPool::global().file_cache_room_bytes() as u64;
            if waiting.saturating_add(len) > room / 2 {
                return;
            }
            unopened.push((path.clone(), len));
        }
        let next = std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
        for _ in 0..READ_AHEAD_THREADS {
            let (path, next) = (path.clone(), std::sync::Arc::clone(&next));
            let _ = std::thread::Builder::new()
                .name("dk-file-read-ahead".into())
                .spawn(move || read_whole_file_ahead(&path, len, &next));
        }
    }
    #[cfg(not(unix))]
    let _ = path;
}

/// Loads that are reading weight files now: the `OpenFileReadAhead` alive in the process.
#[cfg(unix)]
static LOADS_READING: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
#[cfg(unix)]
const READ_AHEAD_THREADS: usize = 8;
const READ_AHEAD_CHUNK: usize = 8 << 20;

/// Reads the file in chunks, each thread taking the next chunk not yet taken, and discards
/// what it reads: the pages stay in the file cache for the mapping.
#[cfg(unix)]
fn read_whole_file_ahead(path: &Path, len: u64, next: &std::sync::atomic::AtomicU64) {
    use std::os::unix::fs::FileExt;
    let Ok(file) = File::open(path) else {
        return;
    };
    let chunk = READ_AHEAD_CHUNK as u64;
    let mut buffer = None;
    loop {
        // A load that is reading has the disk before a file read on speculation.
        while LOADS_READING.load(std::sync::atomic::Ordering::Relaxed) > 0 {
            buffer = None;
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let off = next.fetch_add(chunk, std::sync::atomic::Ordering::Relaxed);
        if off >= len {
            return;
        }
        if buffer.is_none() {
            buffer = ReadBuffer::new(READ_AHEAD_CHUNK);
        }
        let Some(buf) = &mut buffer else { return };
        let take = chunk.min(len - off) as usize;
        let _ = file.read_exact_at(&mut buf.0[..take], off);
    }
}

/// An open weight file and what its mapping had handed out when a read-ahead started.
#[cfg(unix)]
struct FollowedFile {
    mapping: std::sync::Arc<MappingUse>,
    handed_out_at_start: u64,
    reader_fetched_at_start: u64,
}

#[cfg(unix)]
impl FollowedFile {
    /// Whether a reader has started on the file and takes its bytes through the file cache.
    /// A file whose readers fetch three quarters or more of their bytes themselves is left
    /// alone: reading it into the file cache too has the disk read those bytes twice.
    fn wants_read_ahead(&self) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        let handed_out = self.mapping.handed_out_bytes.load(Relaxed) - self.handed_out_at_start;
        let fetched = self.mapping.reader_fetched_bytes.load(Relaxed) - self.reader_fetched_at_start;
        handed_out > 0 && fetched.saturating_mul(4) < handed_out.saturating_mul(3)
    }
}

/// Reads chunks of the files a reader has started on since `files` was taken, and discards
/// what it reads: the pages stay in the file cache for the mapping.
#[cfg(unix)]
fn read_ahead_of_readers(
    files: &[FollowedFile],
    room: &FileCacheRoom,
    stop: &std::sync::atomic::AtomicBool,
) {
    use std::os::unix::fs::FileExt;
    use std::sync::atomic::Ordering::Relaxed;
    let mut opened: Vec<Option<File>> = files.iter().map(|_| None).collect();
    let mut buffer = None;
    while !stop.load(Relaxed) {
        // Pages read ahead and not yet used, over every file: these are what a full file
        // cache would have to give up. Each thread may always have one chunk on its way.
        let read_ahead: usize = files
            .iter()
            .map(|f| f.mapping.chunks_read_ahead.load(Relaxed) * READ_AHEAD_CHUNK)
            .sum();
        let within_room = read_ahead + READ_AHEAD_CHUNK
            <= room.bytes().max(READ_AHEAD_THREADS * READ_AHEAD_CHUNK);
        let taken = within_room
            .then(|| {
                files.iter().enumerate().find_map(|(f, file)| {
                    file.wants_read_ahead()
                        .then(|| file.mapping.take_chunk_to_read_ahead())
                        .flatten()
                        .map(|chunk| (f, chunk))
                })
            })
            .flatten();
        let Some((f, chunk)) = taken else {
            std::thread::sleep(std::time::Duration::from_millis(1));
            continue;
        };
        let mapping = &files[f].mapping;
        if opened[f].is_none() {
            opened[f] = File::open(&mapping.path).ok();
        }
        let Some(file) = &opened[f] else {
            mapping.unclaim_chunk(chunk);
            return;
        };
        if buffer.is_none() {
            buffer = ReadBuffer::new(READ_AHEAD_CHUNK);
        }
        let Some(buf) = &mut buffer else {
            mapping.unclaim_chunk(chunk);
            return;
        };
        let off = chunk * READ_AHEAD_CHUNK;
        let take = READ_AHEAD_CHUNK.min(mapping.len - off);
        let _ = file.read_exact_at(&mut buf.0[..take], off as u64);
    }
}

#[inline]
pub fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = if (b & 0x80) != 0 { -1.0f32 } else { 1.0f32 };
    let exp = ((b >> 3) & 0x0F) as i32;
    let mant = (b & 0x07) as u32;
    if exp == 15 && mant == 7 {
        0.0f32 // NaN -> 0.0 (matching `torch.nan_to_num(x)`)
    } else if exp == 0 {
        sign * (mant as f32) * (1.0f32 / 512.0f32) // 2^-6 * (mant / 8)
    } else {
        let val = (1.0f32 + (mant as f32) * 0.125f32) * 2.0f32.powi(exp - 7);
        sign * val
    }
}
