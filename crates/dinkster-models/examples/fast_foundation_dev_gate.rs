//! Sub-30-second Foundation Hardening inner-loop verification gate (`fast_foundation_dev_gate`).
//!
//! Self-contained, pure-Rust (`--no-default-features` against dynamic `libdinkster_driver.so` /
//! `dinkster_driver.dll`, or static `--features cuda`) GPU gate that exercises all 6 Foundation
//! Hardening items (H1..H6) on real CUDA hardware in a few seconds with zero 40 GB checkpoint I/O:
//! - H5: Dynamic `dinkster-driver` ABI bundle autoload (`DkDriverAbiBundle`) + zero-`nvcc` build
//!   executing real CUDA VMM, BF16 cuBLASLt GEMM, INT8 CUTLASS/cuBLASLt GEMM, and FlashAttention-2.
//! - H2: Single-streamer `BlockStreamer::attach_stem` + `ContextPassGuard::stem_ptr0` residency
//!   across full residency, block streaming, and `OpPaging`, plus automatic `pack_linear`
//!   `kernel_workspace` & `row_tile_scratch` sizing with zero manual scratch reservation calls.
//! - H1 + H4: Process-wide `report_inproc_external_vram_bytes` own-usage accounting (no false
//!   external shrink from in-process PyTorch VRAM) + `stage_ceiling` hold under active-stage
//!   contraction (no mid-stage bounce when transient workspace shrinks) and lift on stage switch.
//! - H3: Background async host-RAM decommit worker (`flush_async_host_decommits`), 6-slot parallel
//!   pipelined cold checkpoint load, Two-Tier `HostRamPool` Tier-1 pin-unregister + Tier-2
//!   `EvictedToDisk` deterministic reload, and 12-slot non-blocking unpinned H2D `stage_ring`.
//! - H6: Total wall-clock runtime `< 30.0` seconds with strict pool accounting (`refused == 0`,
//!   `unclassified_bytes == 0`, `kernel_fallback_bytes == 0`, `cutlass_fallback_bytes == 0`,
//!   `nonlocal_spill_bytes == 0`).

use anyhow::{bail, Context, Result};
use dinkster_hal::{
    flush_async_host_decommits, report_inproc_external_vram_bytes, ComputeBackend, CudaBackend,
    DType, HostRamPool, PoolUse, WddmDriverMode,
};
use dinkster_kernels::{cutlass_fallback_workspace_bytes, EpilogueMode, InputAct};
use dinkster_nn::linear_exec::{
    exec_attention_bf16_strided_out, exec_linear, LinearScratch,
};
use dinkster_nn::{
    estimate_packed_linear_bytes, pack_linear, pool_stats, BlobSink, BlockStreamer,
    ExecutionContext, LinearSpec,
};
use dinkster_safetensors::SafetensorsFile;
use serde::Serialize;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

const MIB: usize = 1 << 20;
const NUM_BLOCKS: usize = 4;
const HIDDEN: usize = 2048;
const FFN_INTER: usize = 4096;
const NUM_HEADS: usize = 16;
const HEAD_DIM: usize = 128;
const SEQ_LEN: usize = 128;

#[derive(Clone)]
struct SyntheticStemSpec {
    in_proj: LinearSpec,
    out_proj: LinearSpec,
}

#[derive(Clone)]
struct SyntheticBlockSpec {
    rms1_off: usize,
    q_proj: LinearSpec,
    k_proj: LinearSpec,
    v_proj: LinearSpec,
    o_proj: LinearSpec,
    rms2_off: usize,
    up_proj_i8: LinearSpec,
    down_proj_i8: LinearSpec,
}

struct RawTensorEntry {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    bytes: Vec<u8>,
}

fn det_f32(seed: u64, idx: usize, scale: f32) -> f32 {
    let mut x = seed
        .wrapping_add((idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 30;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    let unit = ((x >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
    unit * scale
}

fn make_bf16_bytes(seed: u64, len: usize, scale: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(len * 2);
    for i in 0..len {
        let b = half::bf16::from_f32(det_f32(seed, i, scale)).to_bits();
        out.extend_from_slice(&b.to_le_bytes());
    }
    out
}

fn make_i8_bytes(seed: u64, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let v = (det_f32(seed, i, 32.0).round() as i32).clamp(-64, 64) as i8;
        out.push(v as u8);
    }
    out
}

fn write_synthetic_safetensors(path: &Path, seed_base: u64) -> Result<usize> {
    let mut entries: Vec<RawTensorEntry> = Vec::new();

    entries.push(RawTensorEntry {
        name: "stem.in_proj.weight".to_string(),
        dtype: "BF16",
        shape: vec![HIDDEN, HIDDEN],
        bytes: make_bf16_bytes(seed_base ^ 0x11, HIDDEN * HIDDEN, 0.02),
    });
    entries.push(RawTensorEntry {
        name: "stem.out_proj.weight".to_string(),
        dtype: "BF16",
        shape: vec![HIDDEN, HIDDEN],
        bytes: make_bf16_bytes(seed_base ^ 0x22, HIDDEN * HIDDEN, 0.02),
    });

    let rms_ones = {
        let mut v = Vec::with_capacity(HIDDEN * 2);
        let one_bits = half::bf16::from_f32(1.0).to_bits().to_le_bytes();
        for _ in 0..HIDDEN {
            v.extend_from_slice(&one_bits);
        }
        v
    };

    for bi in 0..NUM_BLOCKS {
        let s = seed_base.wrapping_add((bi as u64 + 1) * 0x10007);
        let pfx = format!("blocks.{bi}");
        entries.push(RawTensorEntry {
            name: format!("{pfx}.rms1.weight"),
            dtype: "BF16",
            shape: vec![HIDDEN],
            bytes: rms_ones.clone(),
        });
        for (sub, tag) in [
            ("q_proj", 1u64),
            ("k_proj", 2u64),
            ("v_proj", 3u64),
            ("o_proj", 4u64),
        ] {
            entries.push(RawTensorEntry {
                name: format!("{pfx}.{sub}.weight"),
                dtype: "BF16",
                shape: vec![HIDDEN, HIDDEN],
                bytes: make_bf16_bytes(s ^ tag, HIDDEN * HIDDEN, 0.015),
            });
        }
        entries.push(RawTensorEntry {
            name: format!("{pfx}.rms2.weight"),
            dtype: "BF16",
            shape: vec![HIDDEN],
            bytes: rms_ones.clone(),
        });
        // INT8 tensorwise FFN layers exercise automatic `note_linear_scratch_shape` +
        // `ensure_packed_linear_scratch` CUTLASS workspace and row-tile scratch sizing (H2).
        let ws_bytes = (0.0005f32).to_le_bytes().to_vec();
        entries.push(RawTensorEntry {
            name: format!("{pfx}.up_proj.weight"),
            dtype: "I8",
            shape: vec![FFN_INTER, HIDDEN],
            bytes: make_i8_bytes(s ^ 0x55, FFN_INTER * HIDDEN),
        });
        entries.push(RawTensorEntry {
            name: format!("{pfx}.up_proj.weight_scale"),
            dtype: "F32",
            shape: vec![1],
            bytes: ws_bytes.clone(),
        });
        entries.push(RawTensorEntry {
            name: format!("{pfx}.down_proj.weight"),
            dtype: "I8",
            shape: vec![HIDDEN, FFN_INTER],
            bytes: make_i8_bytes(s ^ 0x66, HIDDEN * FFN_INTER),
        });
        entries.push(RawTensorEntry {
            name: format!("{pfx}.down_proj.weight_scale"),
            dtype: "F32",
            shape: vec![1],
            bytes: ws_bytes,
        });
    }

    let mut header_map = serde_json::Map::new();
    let mut offset = 0usize;
    for e in &entries {
        let end = offset + e.bytes.len();
        let mut obj = serde_json::Map::new();
        obj.insert(
            "dtype".to_string(),
            serde_json::Value::String(e.dtype.to_string()),
        );
        obj.insert(
            "shape".to_string(),
            serde_json::Value::Array(
                e.shape
                    .iter()
                    .map(|&d| serde_json::Value::Number(serde_json::Number::from(d)))
                    .collect(),
            ),
        );
        obj.insert(
            "data_offsets".to_string(),
            serde_json::Value::Array(vec![
                serde_json::Value::Number(serde_json::Number::from(offset)),
                serde_json::Value::Number(serde_json::Number::from(end)),
            ]),
        );
        header_map.insert(e.name.clone(), serde_json::Value::Object(obj));
        offset = end;
    }

    let mut header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map))?;
    while header_bytes.len() % 8 != 0 {
        header_bytes.push(b' ');
    }

    let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + offset);
    file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    file_bytes.extend_from_slice(&header_bytes);
    for e in &entries {
        file_bytes.extend_from_slice(&e.bytes);
    }
    let total = file_bytes.len();
    std::fs::write(path, file_bytes)
        .with_context(|| format!("Failed to write synthetic checkpoint {}", path.display()))?;
    Ok(total)
}

struct SyntheticEngine {
    stem_spec: SyntheticStemSpec,
    block_specs: Vec<SyntheticBlockSpec>,
    streamer: BlockStreamer,
}

impl SyntheticEngine {
    fn load(backend: &Arc<CudaBackend>, ckpt_path: &Path, role_prefix: &str) -> Result<Self> {
        let st = SafetensorsFile::open(ckpt_path)?;
        let stem_est = estimate_packed_linear_bytes(&st, "stem.in_proj", DType::BF16)?
            + estimate_packed_linear_bytes(&st, "stem.out_proj", DType::BF16)?;
        let stem_cap = ((stem_est + (2 * MIB)) + ((2 * MIB) - 1)) & !((2 * MIB) - 1);

        let stem_role = format!("{role_prefix}.stem");
        let (mut stem_specs, stem_streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            ckpt_path,
            &stem_role,
            &[stem_cap],
            0,
            |st_f, _idx, sink| {
                let in_proj = pack_linear(st_f, "stem.in_proj", DType::BF16, None, sink)?;
                let out_proj = pack_linear(st_f, "stem.out_proj", DType::BF16, None, sink)?;
                Ok(SyntheticStemSpec { in_proj, out_proj })
            },
        )?;
        let stem_spec = stem_specs.remove(0);

        let mut block_caps = Vec::with_capacity(NUM_BLOCKS);
        for bi in 0..NUM_BLOCKS {
            let pfx = format!("blocks.{bi}");
            let est = estimate_packed_linear_bytes(&st, &format!("{pfx}.q_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.k_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.v_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.o_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.up_proj"), DType::BF16)?
                + estimate_packed_linear_bytes(&st, &format!("{pfx}.down_proj"), DType::BF16)?
                + 16384;
            let cap = ((est + (2 * MIB)) + ((2 * MIB) - 1)) & !((2 * MIB) - 1);
            block_caps.push(cap);
        }

        let blocks_role = format!("{role_prefix}.blocks");
        let (block_specs, mut streamer) = BlockStreamer::build_streaming_from_checkpoint(
            backend,
            ckpt_path,
            &blocks_role,
            &block_caps,
            0,
            |st_f, bi, sink: &mut _| {
                let pfx = format!("blocks.{bi}");
                let rms1_off =
                    sink.push_aligned(&st_f.read_bf16_bytes(&format!("{pfx}.rms1.weight"))?);
                let q_proj =
                    pack_linear(st_f, &format!("{pfx}.q_proj"), DType::BF16, None, sink)?;
                let k_proj =
                    pack_linear(st_f, &format!("{pfx}.k_proj"), DType::BF16, None, sink)?;
                let v_proj =
                    pack_linear(st_f, &format!("{pfx}.v_proj"), DType::BF16, None, sink)?;
                let o_proj =
                    pack_linear(st_f, &format!("{pfx}.o_proj"), DType::BF16, None, sink)?;
                let rms2_off =
                    sink.push_aligned(&st_f.read_bf16_bytes(&format!("{pfx}.rms2.weight"))?);
                let up_proj_i8 =
                    pack_linear(st_f, &format!("{pfx}.up_proj"), DType::BF16, None, sink)?;
                let down_proj_i8 =
                    pack_linear(st_f, &format!("{pfx}.down_proj"), DType::BF16, None, sink)?;
                Ok(SyntheticBlockSpec {
                    rms1_off,
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    rms2_off,
                    up_proj_i8,
                    down_proj_i8,
                })
            },
        )?;
        // H2: Attach stem directly onto the single BlockStreamer, with ZERO manual
        // `reserve_kernel_workspace`, `set_row_tile_scratch`, or CUTLASS workspace probes.
        streamer.attach_stem(stem_streamer);

        Ok(Self {
            stem_spec,
            block_specs,
            streamer,
        })
    }

    fn forward(
        &self,
        ctx: &mut ExecutionContext,
        x_bf16_host: &[u8],
        extra_ws_bytes: usize,
    ) -> Result<Vec<f32>> {
        let align256 = |n: usize| (n + 255) & !255;
        let act_bytes = align256(SEQ_LEN * HIDDEN * 2);
        let ffn_bytes = align256(SEQ_LEN * FFN_INTER * 2);
        let q_i8_bytes = align256(SEQ_LEN * FFN_INTER);
        let scales_bytes = align256(SEQ_LEN * 4);
        let c_i32_bytes = align256(SEQ_LEN * FFN_INTER * 4);
        let act_buf_bytes = align256(SEQ_LEN * FFN_INTER * 2);

        let off_x = 0usize;
        let off_h = off_x + act_bytes;
        let off_q = off_h + act_bytes;
        let off_k = off_q + act_bytes;
        let off_v = off_k + act_bytes;
        let off_attn = off_v + act_bytes;
        let off_ffn = off_attn + act_bytes;
        let off_qi8 = off_ffn + ffn_bytes;
        let off_rs = off_qi8 + q_i8_bytes;
        let off_ci32 = off_rs + scales_bytes;
        let off_abuf = off_ci32 + c_i32_bytes;
        let base_ws = off_abuf + act_buf_bytes;
        let total_ws = base_ws + align256(extra_ws_bytes);

        let guard = self.streamer.enter_context_pass(ctx, total_ws)?;
        let stem_base = guard.stem_ptr0()?;
        let ws_base = guard.ws_ptr() as *mut u8;

        unsafe {
            let ptr_x = ws_base.add(off_x) as *mut c_void;
            let ptr_h = ws_base.add(off_h) as *mut c_void;
            let ptr_q = ws_base.add(off_q) as *mut c_void;
            let ptr_k = ws_base.add(off_k) as *mut c_void;
            let ptr_v = ws_base.add(off_v) as *mut c_void;
            let ptr_attn = ws_base.add(off_attn) as *mut c_void;
            let ptr_ffn = ws_base.add(off_ffn) as *mut c_void;
            let scratch = LinearScratch {
                q_act_i8: ws_base.add(off_qi8) as *mut i8,
                row_scales: ws_base.add(off_rs) as *mut f32,
                c_i32: ws_base.add(off_ci32) as *mut i32,
                act_buf: ws_base.add(off_abuf) as *mut c_void,
            };

            ctx.backend().h2d_copy_sync(ptr_x, x_bf16_host)?;
            exec_linear(
                ctx.backend(),
                &self.stem_spec.in_proj,
                stem_base,
                ptr_x,
                SEQ_LEN,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ptr_h,
                &scratch,
            )?;

            self.streamer.run_all_in_context_pass(
                &guard,
                ctx,
                None,
                |bi, blob_ptr, be| {
                    let sp = &self.block_specs[bi];
                    let rms1_ptr = (blob_ptr as *const u8).add(sp.rms1_off) as *const c_void;
                    let rms2_ptr = (blob_ptr as *const u8).add(sp.rms2_off) as *const c_void;

                    exec_linear(
                        be,
                        &sp.q_proj,
                        blob_ptr,
                        ptr_h,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::RmsNorm,
                        rms1_ptr,
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_q,
                        &scratch,
                    )?;
                    exec_linear(
                        be,
                        &sp.k_proj,
                        blob_ptr,
                        ptr_h,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::RmsNorm,
                        rms1_ptr,
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_k,
                        &scratch,
                    )?;
                    exec_linear(
                        be,
                        &sp.v_proj,
                        blob_ptr,
                        ptr_h,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::RmsNorm,
                        rms1_ptr,
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_v,
                        &scratch,
                    )?;

                    let stride_s = NUM_HEADS * HEAD_DIM;
                    let stride_b = SEQ_LEN * stride_s;
                    exec_attention_bf16_strided_out(
                        ptr_q,
                        stride_b,
                        stride_s,
                        ptr_k,
                        stride_b,
                        stride_s,
                        ptr_v,
                        stride_b,
                        stride_s,
                        ptr_attn,
                        stride_b,
                        stride_s,
                        1,
                        SEQ_LEN,
                        SEQ_LEN,
                        NUM_HEADS,
                        NUM_HEADS,
                        HEAD_DIM,
                        false,
                        None,
                        be.compute_stream(),
                    )?;

                    exec_linear(
                        be,
                        &sp.o_proj,
                        blob_ptr,
                        ptr_attn,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::AddResidual,
                        ptr_h,
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_h,
                        &scratch,
                    )?;

                    // INT8 tensorwise FFN layers (exercising H2 auto-sized CUTLASS/row-tile scratch).
                    exec_linear(
                        be,
                        &sp.up_proj_i8,
                        blob_ptr,
                        ptr_h,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::RmsNorm,
                        rms2_ptr,
                        1e-6,
                        EpilogueMode::None,
                        std::ptr::null_mut(),
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_ffn,
                        &scratch,
                    )?;
                    exec_linear(
                        be,
                        &sp.down_proj_i8,
                        blob_ptr,
                        ptr_ffn,
                        SEQ_LEN,
                        DType::BF16,
                        InputAct::None,
                        std::ptr::null(),
                        1e-6,
                        EpilogueMode::AddResidual,
                        ptr_h,
                        std::ptr::null(),
                        std::ptr::null(),
                        ptr_h,
                        &scratch,
                    )?;
                    Ok(())
                },
            )?;

            exec_linear(
                ctx.backend(),
                &self.stem_spec.out_proj,
                stem_base,
                ptr_h,
                SEQ_LEN,
                DType::BF16,
                InputAct::None,
                std::ptr::null(),
                1e-6,
                EpilogueMode::None,
                std::ptr::null_mut(),
                std::ptr::null(),
                std::ptr::null(),
                ptr_x,
                &scratch,
            )?;

            let mut out_bf16 = vec![0u8; SEQ_LEN * HIDDEN * 2];
            ctx.backend().d2h_copy_sync(&mut out_bf16, ptr_x)?;
            guard.finish_pass(ctx)?;

            Ok(out_bf16
                .chunks_exact(2)
                .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
                .collect())
        }
    }
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-30);
    dot / denom
}

#[derive(Serialize)]
struct FastFoundationDevReceipt {
    passed: bool,
    elapsed_s: f64,
    max_allowed_elapsed_s: f64,
    os: &'static str,
    wddm_mode: &'static str,
    compiled_with_static_cuda: bool,
    dynamic_driver_autoload_active: bool,
    stem_attached: bool,
    stem_caps_bytes: usize,
    auto_row_tile_scratch_bytes: usize,
    full_resident_blocks: usize,
    full_weights_bytes: usize,
    streamed_weights_bytes: usize,
    streamed_ring_bytes: usize,
    op_paging_weights_bytes: usize,
    op_paging_ring_bytes: usize,
    cos_streamed_vs_full: f64,
    cos_op_paging_vs_full: f64,
    inproc_hook_preserved_resident_blocks: usize,
    stage_ceiling_shrunk_weights_bytes: usize,
    stage_ceiling_held_weights_bytes: usize,
    stage_ceiling_lifted_blocks: usize,
    tier1_unregistered_bytes: usize,
    tier2_evicted_bytes: usize,
    tier2_reloaded_bytes: usize,
    cos_after_tier2_reload_and_unpinned_ring: f64,
    steady_driver_calls_delta: u64,
    pool_refused: u64,
    unclassified_bytes: usize,
    kernel_fallback_bytes: u64,
    cutlass_fallback_bytes: u64,
    nonlocal_spill_bytes: usize,
    failures: Vec<String>,
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let mut out_path: Option<PathBuf> = None;
    let mut device_ord: usize = 0;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" => {
                i += 1;
                if i < args.len() {
                    out_path = Some(PathBuf::from(&args[i]));
                }
            }
            "--device" => {
                i += 1;
                if i < args.len() {
                    device_ord = args[i].parse::<usize>()?;
                }
            }
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }

    let tmp_dir = std::env::temp_dir().join(format!(
        "dinkster_fast_dev_gate_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&tmp_dir)?;

    let res = run_gate(&tmp_dir, device_ord, t0);
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let receipt = res?;

    let json_txt = serde_json::to_string_pretty(&receipt)?;
    if let Some(ref p) = out_path {
        if let Some(parent) = p.parent() {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(p, &json_txt)?;
    }
    println!("{json_txt}");
    if !receipt.passed {
        bail!(
            "fast_foundation_dev_gate FAILED: {}",
            receipt.failures.join("; ")
        );
    }
    Ok(())
}

fn run_gate(
    tmp_dir: &Path,
    device_ord: usize,
    t0: Instant,
) -> Result<FastFoundationDevReceipt> {
    let mut failures: Vec<String> = Vec::new();
    let ckpt_a = tmp_dir.join("synthetic_a.safetensors");
    let ckpt_b = tmp_dir.join("synthetic_b.safetensors");
    let ckpt_a_bytes = write_synthetic_safetensors(&ckpt_a, 0xA11C_E001)?;
    let _ckpt_b_bytes = write_synthetic_safetensors(&ckpt_b, 0xB0B0_2002)?;

    let compiled_with_static_cuda = cfg!(feature = "cuda");
    let init_budget = 2048 * MIB;
    let backend = CudaBackend::new_on_device(device_ord, init_budget)
        .context("Failed to initialize CudaBackend (dynamic driver autoload or static CUDA)")?;
    let base_overhead = backend.allocated_vram_bytes();
    let full_budget = base_overhead + 512 * MIB;
    backend.set_budget_bytes(full_budget);
    let dynamic_driver_autoload_active = !compiled_with_static_cuda;

    let tel0 = backend.memory_telemetry();
    let wddm_mode = match tel0.wddm_mode {
        WddmDriverMode::None => "none",
        WddmDriverMode::WindowsD3dkmt => "windows_d3dkmt",
        WddmDriverMode::Wsl2DxgD3dkmt => "wsl2_dxg_d3dkmt",
    };

    HostRamPool::global().set_explicit_cap_bytes(None);
    HostRamPool::global().reset_stats();

    // 1. H2 + H5: Load engine A with attached stem & zero manual scratch calls, run full-residency reference.
    let mut engine_a = SyntheticEngine::load(&backend, &ckpt_a, "fast_gate_a")?;
    let stem_attached = engine_a.streamer.has_stem();
    let stem_caps_bytes = engine_a.streamer.stem_caps_bytes();
    if !stem_attached || stem_caps_bytes == 0 {
        failures.push(format!(
            "H2 stem check failed: has_stem={stem_attached}, stem_caps_bytes={stem_caps_bytes}"
        ));
    }

    let x_input = make_bf16_bytes(0xFEED_FACE, SEQ_LEN * HIDDEN, 0.25);
    let mut ctx = ExecutionContext::new_lane(&backend)?;

    let ref_out = engine_a.forward(&mut ctx, &x_input, 0)?;
    let full_resident_blocks = engine_a.streamer.num_resident();
    let full_weights_bytes = pool_stats(&backend).held_for(PoolUse::Weights);
    let auto_row_tile_scratch_bytes = ctx.backend().row_tile_scratch();
    if full_resident_blocks != NUM_BLOCKS {
        failures.push(format!(
            "expected full_resident_blocks == {NUM_BLOCKS}, got {full_resident_blocks}"
        ));
    }
    if auto_row_tile_scratch_bytes == 0 {
        failures.push("H2 automatic row_tile_scratch sizing produced 0 bytes".to_string());
    }

    // Verify 0 steady-state driver calls on repeated full-residency pass.
    let dc_before = pool_stats(&backend).driver_calls;
    let ref_out_repeat = engine_a.forward(&mut ctx, &x_input, 0)?;
    let steady_driver_calls_delta = pool_stats(&backend).driver_calls.saturating_sub(dc_before);
    if steady_driver_calls_delta != 0 {
        failures.push(format!(
            "steady_driver_calls_delta = {steady_driver_calls_delta} != 0"
        ));
    }
    if cosine(&ref_out, &ref_out_repeat) < 0.999999 {
        failures.push("full-residency repeat output differed".to_string());
    }

    // 2. H1 + H4: In-process external VRAM reporting + active-stage downward ceiling hold & lift.
    report_inproc_external_vram_bytes(device_ord as i32, 512 * MIB);
    let out_inproc = engine_a.forward(&mut ctx, &x_input, 0)?;
    let inproc_hook_preserved_resident_blocks = engine_a.streamer.num_resident();
    report_inproc_external_vram_bytes(device_ord as i32, 0);
    if inproc_hook_preserved_resident_blocks != NUM_BLOCKS {
        failures.push(format!(
            "H4 in-process VRAM hook caused false external shrink: resident={} != {}",
            inproc_hook_preserved_resident_blocks, NUM_BLOCKS
        ));
    }
    if cosine(&ref_out, &out_inproc) < 0.99999 {
        failures.push("H4 pass cosine < 0.99999".to_string());
    }

    // Clamp budget mid-stage to force partial block-tail streaming (`52 MiB` blocks > `32 MiB`
    // arena page -> each block keeps its `20 MiB` prefix resident while streaming its `32 MiB` tail
    // through a `64 MiB` ring) + `stage_ceiling` latch.
    let single_block_cap = engine_a.streamer.block_caps_bytes()[0];
    let pre_stream_non_weight = backend
        .allocated_vram_bytes()
        .saturating_sub(pool_stats(&backend).held_for(PoolUse::Weights));
    let stream_budget = pre_stream_non_weight + 64 * MIB + single_block_cap * 3;
    backend.set_budget_bytes(stream_budget);
    let out_streamed = engine_a.forward(&mut ctx, &x_input, 0)?;
    let pst_stream = pool_stats(&backend);
    let streamed_weights_bytes = pst_stream.held_for(PoolUse::Weights);
    let streamed_ring_bytes = pst_stream.held_for(PoolUse::WeightRing);
    let stage_ceiling_shrunk_weights_bytes = streamed_weights_bytes + streamed_ring_bytes;
    let cos_streamed_vs_full = cosine(&ref_out, &out_streamed);
    if !(streamed_weights_bytes < full_weights_bytes && streamed_ring_bytes > 0) {
        failures.push(format!(
            "expected partial block-tail streaming (weights < {full_weights_bytes} and ring > 0), got weights={streamed_weights_bytes}, ring={streamed_ring_bytes}"
        ));
    }
    if cos_streamed_vs_full < 0.99999 {
        failures.push(format!(
            "streamed vs full cosine {cos_streamed_vs_full:.6} < 0.99999"
        ));
    }

    // Restore full budget WITHOUT switching stages: H1 `stage_ceiling` must hold (no upward bounce).
    backend.set_budget_bytes(full_budget);
    let _ = engine_a.forward(&mut ctx, &x_input, 0)?;
    let pst_held = pool_stats(&backend);
    let stage_ceiling_held_weights_bytes =
        pst_held.held_for(PoolUse::Weights) + pst_held.held_for(PoolUse::WeightRing);
    if stage_ceiling_held_weights_bytes > stage_ceiling_shrunk_weights_bytes {
        failures.push(format!(
            "H1 stage_ceiling bounced upward mid-stage: {stage_ceiling_held_weights_bytes} > {stage_ceiling_shrunk_weights_bytes}"
        ));
    }

    // Park and resume (stage switch): `stage_ceiling` resets and residency expands back to all blocks.
    engine_a.streamer.park_to_pinned_host()?;
    engine_a.streamer.resume_from_pinned_host(32 * MIB)?;
    let _ = engine_a.forward(&mut ctx, &x_input, 0)?;
    let stage_ceiling_lifted_blocks = engine_a.streamer.num_resident();
    if stage_ceiling_lifted_blocks != NUM_BLOCKS {
        failures.push(format!(
            "H1 stage_ceiling did not lift after stage switch: got {stage_ceiling_lifted_blocks}, expected {NUM_BLOCKS}"
        ));
    }

    // 3. H2 OpPaging check (`avail < single_block_cap` -> operation-by-operation streaming).
    // Park -> set tight budget (`44 MiB < 52 MiB` single block) -> run so `WeightArena` resumes into `by_op`.
    engine_a.streamer.park_to_pinned_host()?;
    let parked_used = backend.allocated_vram_bytes();
    let by_op_avail = 44 * MIB;
    let op_paging_budget = parked_used + stem_caps_bytes + 64 * MIB + by_op_avail + 8 * MIB;
    backend.set_budget_bytes(op_paging_budget);
    let out_op_paging = engine_a.forward(&mut ctx, &x_input, 0)?;
    let pst_op = pool_stats(&backend);
    let op_paging_weights_bytes = pst_op.held_for(PoolUse::Weights);
    let op_paging_ring_bytes = pst_op.held_for(PoolUse::WeightRing);
    let cos_op_paging_vs_full = cosine(&ref_out, &out_op_paging);
    if !(op_paging_weights_bytes < streamed_weights_bytes && op_paging_ring_bytes > 0) {
        failures.push(format!(
            "expected OpPaging footprint < block streaming ({streamed_weights_bytes}), got weights={op_paging_weights_bytes}, ring={op_paging_ring_bytes}"
        ));
    }
    if cos_op_paging_vs_full < 0.99999 {
        failures.push(format!(
            "OpPaging vs full cosine {cos_op_paging_vs_full:.6} < 0.99999"
        ));
    }

    // 4. H3: Two-Tier HostRamPool (Tier-1 pin-unregister + Tier-2 EvictedToDisk + async decommit
    // flush) + 12-slot non-blocking unpinned H2D `stage_ring` verification.
    engine_a.streamer.park_to_pinned_host()?;
    backend.set_budget_bytes(full_budget);
    HostRamPool::global().reset_stats();
    // Cap host RAM pool to ~75% of one packed model so loading engine_b forces Tier-1 unregister
    // AND Tier-2 disk eviction of parked engine_a's host blocks.
    let tight_host_cap = (ckpt_a_bytes * 3) / 4;
    HostRamPool::global().set_explicit_cap_bytes(Some(tight_host_cap));

    let mut engine_b = SyntheticEngine::load(&backend, &ckpt_b, "fast_gate_b")?;
    let _ = engine_b.forward(&mut ctx, &x_input, 0)?;
    engine_b.streamer.park_to_pinned_host()?;
    flush_async_host_decommits();

    // Stream engine_a under partial GPU budget so reloaded unpinned host blocks stream through
    // the 12-slot non-blocking `dk_memcpy_h2d_staged` circular ring.
    backend.set_budget_bytes(stream_budget);
    let out_reloaded = engine_a.forward(&mut ctx, &x_input, 0)?;
    flush_async_host_decommits();
    let hst = HostRamPool::global().stats();
    HostRamPool::global().set_explicit_cap_bytes(None);

    let cos_after_tier2_reload_and_unpinned_ring = cosine(&ref_out, &out_reloaded);
    if hst.tier2_evicted_bytes == 0 || hst.tier2_reloaded_bytes == 0 {
        failures.push(format!(
            "H3 Tier-2 disk eviction/reload did not trigger: evicted={}, reloaded={}",
            hst.tier2_evicted_bytes, hst.tier2_reloaded_bytes
        ));
    }
    if cos_after_tier2_reload_and_unpinned_ring < 0.99999 {
        failures.push(format!(
            "H3 post-reload unpinned stage_ring cosine {:.6} < 0.99999",
            cos_after_tier2_reload_and_unpinned_ring
        ));
    }

    // 5. Strict pool & WDDM spill audit + H6 < 30s runtime gate.
    let pst = pool_stats(&backend);
    let tel = backend.memory_telemetry();
    let unclassified_bytes = pst.held_for(PoolUse::Unclassified);
    let kernel_fallback_bytes = pst.kernel_fallback_bytes;
    let cutlass_fallback_bytes = cutlass_fallback_workspace_bytes();

    if pst.refused != 0 {
        failures.push(format!("pool refused = {} != 0", pst.refused));
    }
    if unclassified_bytes != 0 {
        failures.push(format!("unclassified_bytes = {unclassified_bytes} != 0"));
    }
    if kernel_fallback_bytes != 0 {
        failures.push(format!(
            "kernel_fallback_bytes = {kernel_fallback_bytes} != 0"
        ));
    }
    if cutlass_fallback_bytes != 0 {
        failures.push(format!(
            "cutlass_fallback_bytes = {cutlass_fallback_bytes} != 0"
        ));
    }
    if tel.nonlocal_spill_bytes != 0 {
        failures.push(format!(
            "nonlocal_spill_bytes = {} != 0",
            tel.nonlocal_spill_bytes
        ));
    }

    let elapsed_s = t0.elapsed().as_secs_f64();
    let max_allowed_elapsed_s = 30.0;
    if elapsed_s >= max_allowed_elapsed_s {
        failures.push(format!(
            "H6 runtime budget exceeded: {elapsed_s:.2}s >= {max_allowed_elapsed_s:.1}s"
        ));
    }

    Ok(FastFoundationDevReceipt {
        passed: failures.is_empty(),
        elapsed_s,
        max_allowed_elapsed_s,
        os: std::env::consts::OS,
        wddm_mode,
        compiled_with_static_cuda,
        dynamic_driver_autoload_active,
        stem_attached,
        stem_caps_bytes,
        auto_row_tile_scratch_bytes,
        full_resident_blocks,
        full_weights_bytes,
        streamed_weights_bytes,
        streamed_ring_bytes,
        op_paging_weights_bytes,
        op_paging_ring_bytes,
        cos_streamed_vs_full,
        cos_op_paging_vs_full,
        inproc_hook_preserved_resident_blocks,
        stage_ceiling_shrunk_weights_bytes,
        stage_ceiling_held_weights_bytes,
        stage_ceiling_lifted_blocks,
        tier1_unregistered_bytes: hst.tier1_unregistered_bytes,
        tier2_evicted_bytes: hst.tier2_evicted_bytes,
        tier2_reloaded_bytes: hst.tier2_reloaded_bytes,
        cos_after_tier2_reload_and_unpinned_ring,
        steady_driver_calls_delta,
        pool_refused: pst.refused,
        unclassified_bytes,
        kernel_fallback_bytes,
        cutlass_fallback_bytes,
        nonlocal_spill_bytes: tel.nonlocal_spill_bytes,
        failures,
    })
}
