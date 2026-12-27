//! GPU-Accelerated Offline 4-Bit + `SVDQuant` Checkpoint Quantizer (`dinkster-cli quantize`).
//.
//! Two-pass zero-RAM-spike streaming architecture:
//! - Pass 1 (metadata only): scans tensor shapes & names, determines quantized vs verbatim tensors,
//!   constructs Comfy-compatible `_quantization_metadata` JSON + exact `data_offsets` header, and
//!   writes the `.safetensors` header to disk (`< 1 ms`, `0` MB tensor RAM).
//! - Pass 2 (streaming GPU Tensor Core quantizer): processes one weight matrix at a time on GPU:
//!   - Optional per-column smooth factor `s_j = (col_absmax_j / mean_col_absmax)^alpha` (`--smooth-alpha`).
//!   - Optional rank-`R` (`R = 32`) `SVDQuant` low-rank extraction via GPU Tensor-Core randomized subspace
//!     power iteration (`3` passes) + exact symmetric Jacobi eigendecomposition on `[R, R]`, rounding
//!     `(svd_up, svd_down)` to `BF16` BEFORE subtracting `L_up @ L_down_s` on GPU so the 4-bit branch
//!     even compensates for `BF16` low-rank rounding!
//!   - `nvfp4`: `dk_quantize_f32_to_nvfp4_hi_first` (`hi_first = True`) + `swizzle_nvfp4_block_scales` (`SWIZZLE_32_4_4`)
//!     + `weight_scale_2` + `comfy_quant` JSON (`{"format": "nvfp4"}`).
//!   - `w4a8`: `dk_quantize_f32_to_w4a8_convrot256` (`group_size=16, convrot=true, convrot_groupsize=256`)
//!     + `weight_s_rel` (`F8_E4M3`), `weight_s_channel` (`F32`), `weight_codebook` (`F32`), and `comfy_quant` JSON.

use anyhow::{bail, Context, Result};
use dinkster_hal::{CudaBackend, DType, VmmAllocation};
use dinkster_kernels::{
    dk_quantize_f32_to_nvfp4_hi_first, dk_quantize_f32_to_w4a8_convrot256, dk_transpose_to_f32,
};
use dinkster_nn::DEFAULT_W4A8_CODEBOOK16;
use dinkster_safetensors::{swizzle_nvfp4_block_scales, SafetensorsFile};
use half::bf16;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat {
    NvFp4,
    W4A8,
}

impl QuantFormat {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "nvfp4" | "fp4" => Ok(Self::NvFp4),
            "w4a8" | "asym_w4a8_int8" | "w4a8_int8" => Ok(Self::W4A8),
            other => bail!("Unknown --format `{other}` (expected `nvfp4` or `w4a8`)"),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::NvFp4 => "nvfp4",
            Self::W4A8 => "asym_w4a8_int8",
        }
    }
}

fn should_quantize_weight(name: &str, shape: &[usize], fmt: QuantFormat) -> Option<(String, usize, usize)> {
    if shape.len() != 2 || !name.ends_with(".weight") {
        return None;
    }
    let prefix = name.strip_suffix(".weight")?;
    let n = shape[0];
    let k = shape[1];
    if n < 128 || k < 256 {
        return None;
    }
    match fmt {
        QuantFormat::NvFp4 => {
            if n % 32 != 0 || k % 64 != 0 {
                return None;
            }
        }
        QuantFormat::W4A8 => {
            if k % 256 != 0 {
                return None;
            }
        }
    }
    let in_block = prefix.contains("blocks.")
        || prefix.contains("double_blocks.")
        || prefix.contains("single_blocks.")
        || prefix.contains("layers.")
        || prefix.contains("transformer_blocks.");
    if !in_block {
        return None;
    }
    let skip_sensitive = prefix.contains("token_refiner.")
        || prefix.contains("adaln")
        || prefix.contains("adaLN")
        || prefix.contains("modulation")
        || prefix.contains("norm")
        || prefix.contains("embed_tokens")
        || prefix.contains("lm_head")
        || prefix.contains("final_layer")
        || prefix.contains("time_")
        || prefix.contains("img_emb");
    if skip_sensitive {
        return None;
    }
    Some((prefix.to_string(), n, k))
}

fn passthrough_dtype_str(dtype: DType, byte_len: usize, shape: &[usize]) -> &'static str {
    let numel: usize = shape.iter().copied().product::<usize>().max(1);
    match dtype {
        DType::F32 => "F32",
        DType::F16 => "F16",
        DType::BF16 => "BF16",
        DType::I8 => "I8",
        DType::U8 => "U8",
        DType::F8E4M3 => "F8_E4M3",
        DType::I32 => {
            if byte_len == numel * 8 {
                "I64"
            } else {
                "I32"
            }
        }
    }
}

struct PlannedOutEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    byte_len: usize,
}

enum TensorPlan {
    Passthrough {
        src_name: String,
        expected_bytes: usize,
    },
    Quantize {
        src_weight_name: String,
        prefix: String,
        n: usize,
        k: usize,
        svd_rank: usize,
        use_smooth: bool,
        comfy_quant_bytes: Vec<u8>,
    },
}

/// Deterministic Xorshift64* Gaussian probe generator for randomized subspace SVD.
fn build_random_gaussian_probe(rows: usize, cols: usize, mut seed: u64) -> Vec<f32> {
    seed ^= 0x9E37_79B9_7F4A_7C15;
    let mut next_u64 = || -> u64 {
        seed ^= seed >> 12;
        seed ^= seed << 25;
        seed ^= seed >> 27;
        seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    let mut out = vec![0.0f32; rows * cols];
    let mut i = 0usize;
    while i < out.len() {
        let u1 = (((next_u64() >> 40) as f32) + 0.5) / 16777216.0;
        let u2 = (((next_u64() >> 40) as f32) + 0.5) / 16777216.0;
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f32::consts::PI * u2;
        out[i] = r * th.cos();
        if i + 1 < out.len() {
            out[i + 1] = r * th.sin();
        }
        i += 2;
    }
    out
}

/// Modified Gram-Schmidt orthonormalization over `r` rows of length `len` (`[r, len]`).
fn orthonormalize_rows_mgs(mat: &mut [f32], r: usize, len: usize) {
    for i in 0..r {
        for _pass in 0..2 {
            for j in 0..i {
                let mut dot = 0.0f64;
                let ri_off = i * len;
                let rj_off = j * len;
                for c in 0..len {
                    dot += (mat[ri_off + c] as f64) * (mat[rj_off + c] as f64);
                }
                let d = dot as f32;
                for c in 0..len {
                    mat[ri_off + c] -= d * mat[rj_off + c];
                }
            }
        }
        let ri_off = i * len;
        let mut norm_sq = 0.0f64;
        for c in 0..len {
            let v = mat[ri_off + c] as f64;
            norm_sq += v * v;
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            let inv = (1.0 / norm) as f32;
            for c in 0..len {
                mat[ri_off + c] *= inv;
            }
        } else {
            for c in 0..len {
                mat[ri_off + c] = if c == (i % len) { 1.0 } else { 0.0 };
            }
        }
    }
}

/// Exact cyclic Jacobi eigendecomposition of symmetric `r x r` matrix `a` (`a = V * diag(evals) * V^T`),
/// returning `(evals_desc, evecs_cols_desc)` where column `j` (`evecs[i * r + j]`) is eigenvector `j`.
fn symmetric_jacobi_eigen(a_in: &[f64], r: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0.0f64; r * r];
    for i in 0..r {
        v[i * r + i] = 1.0;
    }
    for _sweep in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..r {
            for q in (p + 1)..r {
                max_off = max_off.max(a[p * r + q].abs());
            }
        }
        if max_off < 1e-13 {
            break;
        }
        for p in 0..r {
            for q in (p + 1)..r {
                let apq = a[p * r + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * r + p];
                let aqq = a[q * r + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                a[p * r + p] = app - t * apq;
                a[q * r + q] = aqq + t * apq;
                a[p * r + q] = 0.0;
                a[q * r + p] = 0.0;
                for k in 0..r {
                    if k != p && k != q {
                        let akp = a[k * r + p];
                        let akq = a[k * r + q];
                        a[k * r + p] = c * akp - s * akq;
                        a[p * r + k] = a[k * r + p];
                        a[k * r + q] = s * akp + c * akq;
                        a[q * r + k] = a[k * r + q];
                    }
                    let vkp = v[k * r + p];
                    let vkq = v[k * r + q];
                    v[k * r + p] = c * vkp - s * vkq;
                    v[k * r + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..r).collect();
    order.sort_by(|&i, &j| a[j * r + j].total_cmp(&a[i * r + i]));
    let mut evals = vec![0.0f64; r];
    let mut evecs = vec![0.0f64; r * r];
    for (new_col, &old_col) in order.iter().enumerate() {
        evals[new_col] = a[old_col * r + old_col].max(0.0);
        for row in 0..r {
            evecs[row * r + new_col] = v[row * r + old_col];
        }
    }
    (evals, evecs)
}

#[allow(clippy::too_many_arguments)]
pub fn run_quantize_cli(
    budget_gib: f64,
    input_path: &Path,
    output_path: &Path,
    format_str: &str,
    svd_rank: usize,
    smooth_alpha: f32,
    out_json: Option<&Path>,
) -> Result<()> {
    let t0 = Instant::now();
    let fmt = QuantFormat::parse(format_str)?;
    if svd_rank != 0 && (svd_rank < 4 || svd_rank > 128) {
        bail!("--svd-rank must be 0 or in 4..=128, got {svd_rank}");
    }
    let st = SafetensorsFile::open(input_path)
        .with_context(|| format!("Failed to open input checkpoint {}", input_path.display()))?;

    let mut names: Vec<String> = st.tensor_names().map(String::from).collect();
    names.sort();

    // Pass 1: Plan every output tensor & exact byte offsets without allocating tensor buffers!
    let mut plans = Vec::with_capacity(names.len());
    let mut entries = Vec::with_capacity(names.len() * 4);
    let mut quant_metadata = match st.metadata_str("_quantization_metadata") {
        Some(raw) => serde_json::from_str(raw).context("Invalid _quantization_metadata")?,
        None => json!({"format_version": "1.0", "layers": {}}),
    };
    let quant_layers_meta = quant_metadata
        .get_mut("layers")
        .and_then(Value::as_object_mut)
        .context("Expected a layer map in _quantization_metadata")?;
    let mut max_n = 256usize;
    let mut max_k = 256usize;
    let mut num_quantized = 0usize;
    let mut orig_quantized_bytes = 0usize;
    let mut new_quantized_bytes = 0usize;

    for name in &names {
        let meta = st.meta(name)?;
        let raw_len = meta.data_end - meta.data_start;
        // Packed codes and scaled weights are not standalone floating-point values.
        if let Some((prefix, n, k)) = should_quantize_weight(name, &meta.shape, fmt).filter(|(prefix, _, _)| {
            matches!(meta.dtype, DType::F32 | DType::F16 | DType::BF16)
                && !quant_layers_meta.contains_key(prefix)
                && !st.contains(&format!("{prefix}.comfy_quant"))
                && !st.contains(&format!("{prefix}.weight_scale"))
                && !st.contains(&format!("{prefix}.scale_weight"))
        }) {
            max_n = max_n.max(n);
            max_k = max_k.max(k);
            num_quantized += 1;
            orig_quantized_bytes += raw_len;

            let is_fused_sibling = prefix.ends_with(".q")
                || prefix.ends_with(".k")
                || prefix.ends_with(".v")
                || prefix.ends_with(".q_proj")
                || prefix.ends_with(".k_proj")
                || prefix.ends_with(".v_proj")
                || prefix.ends_with(".to_q")
                || prefix.ends_with(".to_k")
                || prefix.ends_with(".to_v")
                || prefix.ends_with(".add_q_proj")
                || prefix.ends_with(".add_k_proj")
                || prefix.ends_with(".add_v_proj")
                || prefix.ends_with(".gate_proj")
                || prefix.ends_with(".up_proj")
                || prefix.ends_with(".w1")
                || prefix.ends_with(".w3")
                || prefix.ends_with(".linear_1")
                || prefix.ends_with(".linear_3")
                || prefix.ends_with(".wi_0")
                || prefix.ends_with(".wi_1");
            let use_smooth = fmt == QuantFormat::NvFp4 && svd_rank > 0 && smooth_alpha > 0.0 && !is_fused_sibling;
            let cq_val = match fmt {
                QuantFormat::NvFp4 => json!({"format": "nvfp4"}),
                QuantFormat::W4A8 => json!({
                    "format": "asym_w4a8_int8",
                    "group_size": 16,
                    "bits": 4,
                    "convrot": true,
                    "convrot_groupsize": 256
                }),
            };
            quant_layers_meta.insert(prefix.clone(), cq_val.clone());
            let mut cq_bytes = serde_json::to_vec(&cq_val)?;
            while cq_bytes.len() % 16 != 0 {
                cq_bytes.push(b' ');
            }

            match fmt {
                QuantFormat::NvFp4 => {
                    let w_bytes = n * (k / 2);
                    let sc_rows = ((n + 127) / 128) * 128;
                    let sc_cols = (((k / 16) + 3) / 4) * 4;
                    let sc_bytes = sc_rows * sc_cols;
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight"),
                        dtype: "U8",
                        shape: vec![n, k / 2],
                        byte_len: w_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight_scale"),
                        dtype: "F8_E4M3",
                        shape: vec![sc_rows, sc_cols],
                        byte_len: sc_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight_scale_2"),
                        dtype: "F32",
                        shape: vec![],
                        byte_len: 4,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_bytes.len()],
                        byte_len: cq_bytes.len(),
                    });
                    new_quantized_bytes += w_bytes + sc_bytes + 4 + cq_bytes.len();
                }
                QuantFormat::W4A8 => {
                    let w_bytes = n * (k / 2);
                    let sr_bytes = n * (k / 16);
                    let sc_bytes = n * 4;
                    let cb_bytes = 16 * 4;
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight"),
                        dtype: "I8",
                        shape: vec![n, k / 2],
                        byte_len: w_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight_s_rel"),
                        dtype: "F8_E4M3",
                        shape: vec![n, k / 16],
                        byte_len: sr_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight_s_channel"),
                        dtype: "F32",
                        shape: vec![n],
                        byte_len: sc_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.weight_codebook"),
                        dtype: "F32",
                        shape: vec![16],
                        byte_len: cb_bytes,
                    });
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.comfy_quant"),
                        dtype: "U8",
                        shape: vec![cq_bytes.len()],
                        byte_len: cq_bytes.len(),
                    });
                    new_quantized_bytes += w_bytes + sr_bytes + sc_bytes + cb_bytes + cq_bytes.len();
                }
            }

            if svd_rank > 0 {
                let down_b = svd_rank * k * 2;
                let up_b = n * svd_rank * 2;
                entries.push(PlannedOutEntry {
                    name: format!("{prefix}.svd_down"),
                    dtype: "BF16",
                    shape: vec![svd_rank, k],
                    byte_len: down_b,
                });
                entries.push(PlannedOutEntry {
                    name: format!("{prefix}.svd_up"),
                    dtype: "BF16",
                    shape: vec![n, svd_rank],
                    byte_len: up_b,
                });
                new_quantized_bytes += down_b + up_b;
                if use_smooth {
                    let sm_b = k * 2;
                    entries.push(PlannedOutEntry {
                        name: format!("{prefix}.svd_smooth"),
                        dtype: "BF16",
                        shape: vec![k],
                        byte_len: sm_b,
                    });
                    new_quantized_bytes += sm_b;
                }
            }

            plans.push(TensorPlan::Quantize {
                src_weight_name: name.clone(),
                prefix,
                n,
                k,
                svd_rank,
                use_smooth,
                comfy_quant_bytes: cq_bytes,
            });
        } else {
            entries.push(PlannedOutEntry {
                name: name.clone(),
                dtype: passthrough_dtype_str(meta.dtype, raw_len, &meta.shape),
                shape: meta.shape.clone(),
                byte_len: raw_len,
            });
            plans.push(TensorPlan::Passthrough {
                src_name: name.clone(),
                expected_bytes: raw_len,
            });
        }
    }

    if num_quantized == 0 {
        bail!(
            "No eligible 2D block weights found to quantize in {}",
            input_path.display()
        );
    }

    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    // Write safetensors JSON header!
    let mut header_map = serde_json::Map::new();
    let mut meta_obj = serde_json::Map::new();
    for (mk, mv) in st.metadata_entries() {
        if mk != "__format__" && mk != "_quantization_metadata" {
            meta_obj.insert(mk.to_string(), Value::String(mv.to_string()));
        }
    }
    let qm_json = serde_json::to_string(&quant_metadata)?;
    meta_obj.insert("_quantization_metadata".to_string(), Value::String(qm_json));
    meta_obj.insert(
        "dinkster_quantizer".to_string(),
        Value::String(format!(
            "format={},svd_rank={},smooth_alpha={:.3}",
            fmt.as_str(),
            svd_rank,
            smooth_alpha
        )),
    );
    header_map.insert("__metadata__".to_string(), Value::Object(meta_obj));

    let mut cur_offset = 0usize;
    for e in &entries {
        let mut t_obj = serde_json::Map::new();
        t_obj.insert("dtype".to_string(), Value::String(e.dtype.to_string()));
        t_obj.insert(
            "shape".to_string(),
            Value::Array(e.shape.iter().map(|&s| Value::from(s as u64)).collect()),
        );
        t_obj.insert(
            "data_offsets".to_string(),
            Value::Array(vec![
                Value::from(cur_offset as u64),
                Value::from((cur_offset + e.byte_len) as u64),
            ]),
        );
        if header_map.insert(e.name.clone(), Value::Object(t_obj)).is_some() {
            bail!("Quantization would overwrite existing tensor {}", e.name);
        }
        cur_offset += e.byte_len;
    }
    let total_payload_bytes = cur_offset;

    let mut hdr_bytes = serde_json::to_vec(&Value::Object(header_map))?;
    while (8 + hdr_bytes.len()) % 16 != 0 {
        hdr_bytes.push(b' ');
    }
    let mut writer = BufWriter::with_capacity(16 << 20, File::create(output_path)?);
    writer.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    writer.write_all(&hdr_bytes)?;

    // Allocate reusable single-layer GPU workspace (`< 1.5 GiB` even for `[51200, 5120]`)
    let budget_bytes = ((budget_gib * 1024.0 * 1024.0 * 1024.0) as usize).max(4 << 30);
    let backend = CudaBackend::new(budget_bytes)?;
    let align = |v: usize| (v + 255) & !255;
    let r_cap = svd_rank.max(16);
    let off_w = 0usize;
    let off_wt = align(off_w + max_n * max_k * 4);
    let off_q_out = align(off_wt + if svd_rank > 0 || fmt == QuantFormat::W4A8 { max_n * max_k * 4 } else { 4096 });
    let off_sc_out = align(off_q_out + max_n * (max_k / 2) + 4096);
    let off_schan = align(off_sc_out + max_n * (max_k / 16) + 4096);
    let off_cb = align(off_schan + max_n * 4 + 4096);
    let off_sub_a = align(off_cb + 4096); // [r_cap, max_n.max(max_k)] or [max_n, r_cap]
    let off_sub_b = align(off_sub_a + r_cap * max_n.max(max_k) * 4 + 4096);
    let total_gpu_ws = align(off_sub_b + r_cap * max_n.max(max_k) * 4 + 4096);
    let ws = VmmAllocation::alloc(&backend, total_gpu_ws)?;
    let stream = backend.compute_stream();
    ws.upload_slice(off_cb, &DEFAULT_W4A8_CODEBOOK16, stream)?;
    backend.sync_compute()?;

    println!(
        "[quantize] Streaming {} -> {} | format={} | svd_rank={} | smooth_alpha={:.2} | quantizing {} layers ({:.2} GiB -> {:.2} GiB)",
        input_path.display(),
        output_path.display(),
        fmt.as_str(),
        svd_rank,
        smooth_alpha,
        num_quantized,
        orig_quantized_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        new_quantized_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
    );

    let mut written_payload = 0usize;
    let mut done_q = 0usize;

    for (pi, plan) in plans.iter().enumerate() {
        match plan {
            TensorPlan::Passthrough {
                src_name,
                expected_bytes,
            } => {
                let raw = st.bytes(src_name)?;
                assert_eq!(raw.len(), *expected_bytes);
                writer.write_all(raw)?;
                written_payload += raw.len();
            }
            TensorPlan::Quantize {
                src_weight_name,
                prefix,
                n,
                k,
                svd_rank: r,
                use_smooth,
                comfy_quant_bytes,
            } => {
                let n = *n;
                let k = *k;
                let r = *r;
                let mut w_f32 = st.read_f32_vec(src_weight_name)?;

                // 1. Optional per-column outlier smooth factor `s[j]` (`W_s[i, j] = W[i, j] * s[j]`)
                let mut smooth_f32 = vec![1.0f32; k];
                let mut smooth_bf16 = vec![bf16::from_f32(1.0); k];
                if *use_smooth {
                    let mut col_max = vec![0.0f32; k];
                    for row in w_f32.chunks_exact(k) {
                        for (cm, &v) in col_max.iter_mut().zip(row.iter()) {
                            let av = v.abs();
                            if av > *cm {
                                *cm = av;
                            }
                        }
                    }
                    let mean_cm = (col_max.iter().map(|&x| x as f64).sum::<f64>() / (k as f64))
                        .max(1e-8) as f32;
                    for j in 0..k {
                        let ratio = (col_max[j].max(1e-8) / mean_cm).powf(smooth_alpha).clamp(0.125, 8.0);
                        let sb = bf16::from_f32(ratio);
                        smooth_bf16[j] = sb;
                        smooth_f32[j] = sb.to_f32();
                    }
                    w_f32.par_chunks_mut(k).for_each(|row| {
                        for (v, &sj) in row.iter_mut().zip(smooth_f32.iter()) {
                            *v *= sj;
                        }
                    });
                }

                ws.upload_slice(off_w, &w_f32, stream)?;

                // 2. Optional GPU Tensor-Core Randomized Subspace Power-Iteration Rank-R `SVDQuant`.
                let mut svd_down_bf16 = Vec::new();
                let mut svd_up_bf16 = Vec::new();
                if r > 0 {
                    unsafe {
                        // Transpose `W_s [N, K] -> W_s_T [K, N]` once on GPU
                        dk_transpose_to_f32(
                            ws.ptr_offset(off_w),
                            ws.ptr_offset(off_wt) as *mut f32,
                            n as i64,
                            k as i64,
                            0,
                            stream,
                        );
                    }
                    let probe = build_random_gaussian_probe(r, k, 0xD14B_57E2_0000_0000 ^ (pi as u64));
                    ws.upload_slice(off_sub_a, &probe, stream)?;
                    unsafe {
                        // `Y_T [R, N] = Omega_T [R, K] @ W_s [N, K]^T`
                        backend.gemm_float_raw(
                            ws.ptr_offset(off_sub_a),
                            ws.ptr_offset(off_w),
                            std::ptr::null(),
                            ws.ptr_offset(off_sub_b),
                            r,
                            n,
                            k,
                            DType::F32,
                            1.0,
                            0.0,
                        )?;
                    }
                    let mut q_t = ws.download_vec::<f32>(off_sub_b, r * n)?;
                    orthonormalize_rows_mgs(&mut q_t, r, n);

                    for _iter in 0..2 {
                        ws.upload_slice(off_sub_a, &q_t, stream)?;
                        unsafe {
                            // `Z_T [R, K] = Q_T [R, N] @ W_s_T [K, N]^T`
                            backend.gemm_float_raw(
                                ws.ptr_offset(off_sub_a),
                                ws.ptr_offset(off_wt),
                                std::ptr::null(),
                                ws.ptr_offset(off_sub_b),
                                r,
                                k,
                                n,
                                DType::F32,
                                1.0,
                                0.0,
                            )?;
                        }
                        let mut z_t = ws.download_vec::<f32>(off_sub_b, r * k)?;
                        orthonormalize_rows_mgs(&mut z_t, r, k);

                        ws.upload_slice(off_sub_a, &z_t, stream)?;
                        unsafe {
                            // `Y_T [R, N] = Z_T [R, K] @ W_s [N, K]^T`
                            backend.gemm_float_raw(
                                ws.ptr_offset(off_sub_a),
                                ws.ptr_offset(off_w),
                                std::ptr::null(),
                                ws.ptr_offset(off_sub_b),
                                r,
                                n,
                                k,
                                DType::F32,
                                1.0,
                                0.0,
                            )?;
                        }
                        q_t = ws.download_vec::<f32>(off_sub_b, r * n)?;
                        orthonormalize_rows_mgs(&mut q_t, r, n);
                    }

                    // `B_mat [R, K] = Q_T [R, N] @ W_s`
                    ws.upload_slice(off_sub_a, &q_t, stream)?;
                    unsafe {
                        backend.gemm_float_raw(
                            ws.ptr_offset(off_sub_a),
                            ws.ptr_offset(off_wt),
                            std::ptr::null(),
                            ws.ptr_offset(off_sub_b),
                            r,
                            k,
                            n,
                            DType::F32,
                            1.0,
                            0.0,
                        )?;
                    }
                    let b_mat = ws.download_vec::<f32>(off_sub_b, r * k)?;

                    // Form symmetric `G = B_mat @ B_mat^T` `[R, R]` in f64 & run exact Jacobi SVD!
                    let mut g_rr = vec![0.0f64; r * r];
                    for a_i in 0..r {
                        for b_i in a_i..r {
                            let mut dot = 0.0f64;
                            let ra = &b_mat[a_i * k..(a_i + 1) * k];
                            let rb = &b_mat[b_i * k..(b_i + 1) * k];
                            for (&va, &vb) in ra.iter().zip(rb.iter()) {
                                dot += (va as f64) * (vb as f64);
                            }
                            g_rr[a_i * r + b_i] = dot;
                            g_rr[b_i * r + a_i] = dot;
                        }
                    }
                    let (evals, u_r) = symmetric_jacobi_eigen(&g_rr, r);
                    let mut sigmas = vec![0.0f64; r];
                    let mut sqrt_sigmas = vec![0.0f64; r];
                    let mut inv_sqrt_sigmas = vec![0.0f64; r];
                    for idx in 0..r {
                        let s = evals[idx].max(0.0).sqrt();
                        sigmas[idx] = s;
                        sqrt_sigmas[idx] = s.sqrt();
                        inv_sqrt_sigmas[idx] = if s > 1e-10 { 1.0 / s.sqrt() } else { 0.0 };
                    }

                    // `L_up [N, R] = Q_T^T [N, R] @ (U_r * diag(sqrt(sigma)))` -> round to BF16!
                    svd_up_bf16 = vec![bf16::ZERO; n * r];
                    let mut l_up_f32 = vec![0.0f32; n * r];
                    svd_up_bf16
                        .par_chunks_mut(r)
                        .zip(l_up_f32.par_chunks_mut(r))
                        .enumerate()
                        .for_each(|(row_n, (dst_bf, dst_f))| {
                            for col_r in 0..r {
                                let mut acc = 0.0f64;
                                for m_i in 0..r {
                                    acc += (q_t[m_i * n + row_n] as f64) * u_r[m_i * r + col_r];
                                }
                                let bval = bf16::from_f32((acc * sqrt_sigmas[col_r]) as f32);
                                dst_bf[col_r] = bval;
                                dst_f[col_r] = bval.to_f32();
                            }
                        });

                    // `L_down [R, K]`: `(diag(1 / sqrt(sigma)) * U_r^T @ B_mat) * diag(1 / smooth)` -> round to BF16!
                    // And `L_down_s_col [K, R]` = `(L_down_bf16 * diag(smooth))^T` so GPU `W_s -= L_up @ L_down_s_col^T` is exact!
                    svd_down_bf16 = vec![bf16::ZERO; r * k];
                    let mut l_down_s_col = vec![0.0f32; k * r];
                    for col_k in 0..k {
                        let sj = smooth_f32[col_k];
                        let inv_sj = if sj.abs() > 1e-12 { 1.0 / sj } else { 0.0 };
                        for row_r in 0..r {
                            let mut acc = 0.0f64;
                            for m_i in 0..r {
                                acc += u_r[m_i * r + row_r] * (b_mat[m_i * k + col_k] as f64);
                            }
                            let raw_s = (acc * inv_sqrt_sigmas[row_r]) as f32;
                            let bval = bf16::from_f32(raw_s * inv_sj);
                            svd_down_bf16[row_r * k + col_k] = bval;
                            l_down_s_col[col_k * r + row_r] = bval.to_f32() * sj;
                        }
                    }

                    // Subtract `L_up [N, R] @ L_down_s_col [K, R]^T` from `W_s [N, K]` directly on GPU!
                    ws.upload_slice(off_sub_a, &l_up_f32, stream)?;
                    ws.upload_slice(off_sub_b, &l_down_s_col, stream)?;
                    unsafe {
                        backend.gemm_float_raw(
                            ws.ptr_offset(off_sub_a),
                            ws.ptr_offset(off_sub_b),
                            std::ptr::null(),
                            ws.ptr_offset(off_w),
                            n,
                            k,
                            r,
                            DType::F32,
                            -1.0,
                            1.0,
                        )?;
                    }
                }

                // 3. Quantize residual `W_s [N, K]` on GPU into `NVFP4` or `W4A8`.
                match fmt {
                    QuantFormat::NvFp4 => {
                        let w_res = if r > 0 {
                            ws.download_vec::<f32>(off_w, n * k)?
                        } else {
                            w_f32
                        };
                        let amax = w_res
                            .par_iter()
                            .copied()
                            .map(f32::abs)
                            .reduce(|| 0.0f32, f32::max);
                        let per_tensor_scale = if amax > 0.0 {
                            amax / (448.0 * 6.0)
                        } else {
                            1e-12
                        };
                        unsafe {
                            dk_quantize_f32_to_nvfp4_hi_first(
                                ws.ptr_offset(off_w) as *const f32,
                                per_tensor_scale,
                                ws.ptr_offset(off_q_out) as *mut u8,
                                ws.ptr_offset(off_sc_out) as *mut u8,
                                n as i64,
                                k as i64,
                                stream,
                            );
                        }
                        let q_hi = ws.download_vec::<u8>(off_q_out, n * (k / 2))?;
                        let sc_unsw = ws.download_vec::<u8>(off_sc_out, n * (k / 16))?;
                        let (sc_swizzled, _) = swizzle_nvfp4_block_scales(&sc_unsw, n, k / 16);
                        let s2_bytes = per_tensor_scale.to_le_bytes();

                        writer.write_all(&q_hi)?;
                        writer.write_all(&sc_swizzled)?;
                        writer.write_all(&s2_bytes)?;
                        writer.write_all(comfy_quant_bytes)?;
                        written_payload +=
                            q_hi.len() + sc_swizzled.len() + s2_bytes.len() + comfy_quant_bytes.len();
                    }
                    QuantFormat::W4A8 => {
                        unsafe {
                            dk_quantize_f32_to_w4a8_convrot256(
                                ws.ptr_offset(off_w) as *const f32,
                                ws.ptr_offset(off_cb) as *const f32,
                                ws.ptr_offset(off_q_out) as *mut u8,
                                ws.ptr_offset(off_sc_out) as *mut u8,
                                ws.ptr_offset(off_schan) as *mut f32,
                                ws.ptr_offset(off_wt) as *mut f32,
                                n as i64,
                                k as i64,
                                stream,
                            );
                        }
                        let q_w4 = ws.download_vec::<u8>(off_q_out, n * (k / 2))?;
                        let s_rel = ws.download_vec::<u8>(off_sc_out, n * (k / 16))?;
                        let s_chan = ws.download_vec::<f32>(off_schan, n)?;
                        let s_chan_bytes: &[u8] = bytemuck::cast_slice(&s_chan);
                        let cb_bytes: &[u8] = bytemuck::cast_slice(&DEFAULT_W4A8_CODEBOOK16);

                        writer.write_all(&q_w4)?;
                        writer.write_all(&s_rel)?;
                        writer.write_all(s_chan_bytes)?;
                        writer.write_all(cb_bytes)?;
                        writer.write_all(comfy_quant_bytes)?;
                        written_payload += q_w4.len()
                            + s_rel.len()
                            + s_chan_bytes.len()
                            + cb_bytes.len()
                            + comfy_quant_bytes.len();
                    }
                }

                if r > 0 {
                    let down_bytes: &[u8] = bytemuck::cast_slice(&svd_down_bf16);
                    let up_bytes: &[u8] = bytemuck::cast_slice(&svd_up_bf16);
                    writer.write_all(down_bytes)?;
                    writer.write_all(up_bytes)?;
                    written_payload += down_bytes.len() + up_bytes.len();
                    if *use_smooth {
                        let sm_bytes: &[u8] = bytemuck::cast_slice(&smooth_bf16);
                        writer.write_all(sm_bytes)?;
                        written_payload += sm_bytes.len();
                    }
                }

                done_q += 1;
                if done_q % 50 == 0 || done_q == num_quantized {
                    println!(
                        "  [quantize] {done_q}/{num_quantized} layers ({prefix} [{n}x{k}]) elapsed={:.2}s",
                        t0.elapsed().as_secs_f64()
                    );
                }
            }
        }
    }

    writer.flush()?;
    drop(writer);
    assert_eq!(
        written_payload, total_payload_bytes,
        "Streaming safetensors payload mismatch"
    );
    let out_file_bytes = std::fs::metadata(output_path)?.len();
    let in_file_bytes = std::fs::metadata(input_path)?.len();
    let elapsed_s = t0.elapsed().as_secs_f64();

    println!(
        "[quantize] Done in {elapsed_s:.2}s! {} ({:.2} GiB -> {:.2} GiB, {:.2}x compression)",
        output_path.display(),
        in_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        out_file_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        in_file_bytes as f64 / (out_file_bytes.max(1) as f64),
    );

    if let Some(jp) = out_json {
        if let Some(parent) = jp.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)?;
            }
        }
        let mut rep = BTreeMap::new();
        rep.insert("input_path", json!(input_path.display().to_string()));
        rep.insert("output_path", json!(output_path.display().to_string()));
        rep.insert("format", json!(fmt.as_str()));
        rep.insert("svd_rank", json!(svd_rank));
        rep.insert("smooth_alpha", json!(smooth_alpha));
        rep.insert("quantized_layers", json!(num_quantized));
        rep.insert("input_bytes", json!(in_file_bytes));
        rep.insert("output_bytes", json!(out_file_bytes));
        rep.insert(
            "compression_ratio",
            json!(in_file_bytes as f64 / (out_file_bytes.max(1) as f64)),
        );
        rep.insert("elapsed_s", json!(elapsed_s));
        std::fs::write(jp, serde_json::to_string_pretty(&rep)?)?;
    }
    Ok(())
}
