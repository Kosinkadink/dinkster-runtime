//! Comprehensive Model, 3D VAE, Text Encoder, & ControlNet Parity and Latency Suite (`dinkster-cli bench-models`).
//!
//! Benchmarks and verifies numerical parity against latest ComfyUI across real checkpoints:
//! 1. `ClipTokenizer` + `ClipTextEngine` (`CLIP-L` & `CLIP-G` `final_hidden`, `penultimate_hidden`, `pooled`, `projected_pooled`).
//! 2. `T5FastTokenizer` / embedded `SpieceUnigramTokenizer` + `T5EncoderEngine` (`T5-XXL` & `UMT5-XXL`).
//! 3. `NextDiTEngine` (`Z-Image` & `OmniGen2`).
//! 4. `FluxEngine` `Chroma` (`Approximator` strided modulation).
//! 5. `QwenImageEngine` (`Qwen-Image` 1-byte/param `FP8 E4M3` Tensor Core).
//! 6. `WanEngine` `VACE` (`wan2.1_vace_1.3B_fp16`) & `WanVaeEngine` (`Wan 2.1 VAE` & `Wan 2.2 VAE` `encode` & `decode`).
//! 7. Unified zero-copy `ControlNet` runners (`UnetControlNetEngine`, `QwenImageControlNetEngine`, `FluxControlNetEngine`).
//! 8. End-to-end pure-Rust prompt-to-pixels pipeline with `ParkableStage` zero-fragmentation VMM transitions.

use crate::compute_metrics;
use anyhow::{Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_models::{
    autoencoder_kl::AutoencoderKlEngine,
    controlnet::{FluxControlNetEngine, QwenImageControlNetEngine, UnetControlNetEngine},
    flux::FluxEngine,
    nextdit::NextDiTEngine,
    qwen_image::QwenImageEngine,
    text_encoders::{ClipTextEngine, ClipTokenizer, T5EncoderEngine, T5FastTokenizer},
    unet::ConvUNetEngine,
    wan::WanEngine,
    wan_vae::WanVaeEngine,
};
use dinkster_nn::orchestrator::ParkableStage;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn read_f32_bin(path: &Path) -> Result<Vec<f32>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read reference f32 bin {}", path.display()))?;
    let mut out = vec![0.0f32; bytes.len() / 4];
    out.copy_from_slice(bytemuck::cast_slice(&bytes));
    Ok(out)
}

fn read_u32_bin(path: &Path) -> Result<Vec<u32>> {
    let bytes = std::fs::read(path)
        .with_context(|| format!("Failed to read reference u32 bin {}", path.display()))?;
    let mut out = vec![0u32; bytes.len() / 4];
    out.copy_from_slice(bytemuck::cast_slice(&bytes));
    Ok(out)
}

pub fn run_bench_models(
    models_dir: &Path,
    ref_dir: Option<&Path>,
    only: Option<&str>,
    out_json: &Path,
) -> Result<()> {
    let want = |name: &str| -> bool {
        match only {
            Some(f) if !f.is_empty() => name.contains(f),
            _ => true,
        }
    };
    if let Some(parent) = out_json.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let comfy_timings: BTreeMap<String, f64> = if let Some(rd) = ref_dir {
        let tj = rd.join("comfy_timings.json");
        if tj.exists() {
            serde_json::from_str(&std::fs::read_to_string(&tj)?)?
        } else {
            BTreeMap::new()
        }
    } else {
        BTreeMap::new()
    };

    let mut report: BTreeMap<String, Value> = BTreeMap::new();
    let sample_prompt = "A cinematic wide shot of an astronaut walking through a glowing neon forest at night.";

    // ========================================================================
    // 1. CLIP-L & CLIP-G (`ClipTokenizer` + `ClipTextEngine`)
    // ========================================================================
    let clip_tok = ClipTokenizer::auto_discover()?;
    let clip_l_path = models_dir.join("clip/ComfyUIOld-relocated/clip_l.safetensors");
    if want("clip_l") && clip_l_path.exists() {
        println!("[bench-models] 1/11 Verifying CLIP-L ({})...", clip_l_path.display());
        let be = CudaBackend::new(8usize << 30)?;
        let mut eng = ClipTextEngine::load(&be, &clip_l_path)?;
        let chunks = clip_tok.tokenize_chunks(sample_prompt, true, 77);
        let rust_ids: Vec<u32> = chunks[0].iter().map(|&(t, _)| t).collect();

        // Warmup + timed x10
        let _ = eng.encode_ids(&rust_ids, 1, 77)?;
        let t0 = Instant::now();
        let mut out = eng.encode_ids(&rust_ids, 1, 77)?;
        for _ in 1..10 {
            out = eng.encode_ids(&rust_ids, 1, 77)?;
        }
        let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let vmm_mib = be.peak_vram_bytes() as f64 / 1048576.0;

        let mut entry = json!({
            "rust_ms": rust_ms,
            "peak_vmm_mib": vmm_mib,
            "hidden_size": eng.hidden_size(),
        });
        if let Some(rd) = ref_dir {
            if rd.join("clip_l_ids.u32").exists() {
                let ref_ids = read_u32_bin(&rd.join("clip_l_ids.u32"))?;
                let tok_exact = rust_ids == ref_ids;
                let out_ref_ids = eng.encode_ids(&ref_ids, 1, ref_ids.len())?;
                let m_final = compute_metrics(
                    &read_f32_bin(&rd.join("clip_l_final.f32"))?,
                    &out_ref_ids.final_hidden_f32,
                );
                let m_penult = compute_metrics(
                    &read_f32_bin(&rd.join("clip_l_penult.f32"))?,
                    &out_ref_ids.penultimate_hidden_f32,
                );
                let m_pooled = compute_metrics(
                    &read_f32_bin(&rd.join("clip_l_pooled.f32"))?,
                    &out_ref_ids.pooled_f32,
                );
                let comfy_ms = comfy_timings.get("clip_l_ms").copied().unwrap_or(0.0);
                println!(
                    "  CLIP-L: tok_exact={tok_exact}, final_cos={:.6}, penult_cos={:.6}, pooled_cos={:.6}, rust={:.2}ms vs comfy={:.2}ms",
                    m_final.cosine_sim, m_penult.cosine_sim, m_pooled.cosine_sim, rust_ms, comfy_ms
                );
                entry["tokenizer_exact_match"] = json!(tok_exact);
                entry["comfy_ms"] = json!(comfy_ms);
                entry["speedup_vs_comfy"] = json!(if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 });
                entry["final_hidden_parity"] = serde_json::to_value(&m_final)?;
                entry["penultimate_hidden_parity"] = serde_json::to_value(&m_penult)?;
                entry["pooled_parity"] = serde_json::to_value(&m_pooled)?;
            }
        }
        let _ = out;
        report.insert("clip_l".into(), entry);
    }

    let clip_g_path = models_dir.join("text_encoders/clip_g_hidream.safetensors");
    if want("clip_g") && clip_g_path.exists() {
        println!("[bench-models] 2/11 Verifying CLIP-G ({})...", clip_g_path.display());
        let be = CudaBackend::new(8usize << 30)?;
        let mut eng = ClipTextEngine::load(&be, &clip_g_path)?;
        let chunks = clip_tok.tokenize_chunks(sample_prompt, false, 77);
        let rust_ids: Vec<u32> = chunks[0].iter().map(|&(t, _)| t).collect();

        let _ = eng.encode_ids(&rust_ids, 1, 77)?;
        let t0 = Instant::now();
        let mut out = eng.encode_ids(&rust_ids, 1, 77)?;
        for _ in 1..10 {
            out = eng.encode_ids(&rust_ids, 1, 77)?;
        }
        let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 10.0;
        let vmm_mib = be.peak_vram_bytes() as f64 / 1048576.0;

        let mut entry = json!({
            "rust_ms": rust_ms,
            "peak_vmm_mib": vmm_mib,
            "hidden_size": eng.hidden_size(),
            "max_positions": eng.max_positions(),
        });
        if let Some(rd) = ref_dir {
            if rd.join("clip_g_ids.u32").exists() {
                let ref_ids = read_u32_bin(&rd.join("clip_g_ids.u32"))?;
                let tok_exact = rust_ids == ref_ids;
                let out_ref = eng.encode_ids(&ref_ids, 1, ref_ids.len())?;
                let m_penult = compute_metrics(
                    &read_f32_bin(&rd.join("clip_g_penult.f32"))?,
                    &out_ref.penultimate_hidden_f32,
                );
                let m_proj = compute_metrics(
                    &read_f32_bin(&rd.join("clip_g_proj_pooled.f32"))?,
                    out_ref.projected_pooled_f32.as_ref().unwrap(),
                );
                let comfy_ms = comfy_timings.get("clip_g_ms").copied().unwrap_or(0.0);
                println!(
                    "  CLIP-G: tok_exact={tok_exact}, penult_cos={:.6}, proj_pooled_cos={:.6}, rust={:.2}ms vs comfy={:.2}ms",
                    m_penult.cosine_sim, m_proj.cosine_sim, rust_ms, comfy_ms
                );
                entry["tokenizer_exact_match"] = json!(tok_exact);
                entry["comfy_ms"] = json!(comfy_ms);
                entry["speedup_vs_comfy"] = json!(if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 });
                entry["penultimate_hidden_parity"] = serde_json::to_value(&m_penult)?;
                entry["projected_pooled_parity"] = serde_json::to_value(&m_proj)?;
            }
        }
        let _ = out;
        report.insert("clip_g".into(), entry);
    }

    // ========================================================================
    // 2. T5-XXL & UMT5-XXL (`T5FastTokenizer` / `SpieceUnigramTokenizer` + `T5EncoderEngine`)
    // ========================================================================
    let t5_path = models_dir.join("clip/ComfyUIOld-relocated/t5xxl_fp16.safetensors");
    if want("t5_xxl") && t5_path.exists() {
        println!("[bench-models] 3/11 Verifying T5-XXL ({})...", t5_path.display());
        let be = CudaBackend::new(16usize << 30)?;
        let mut eng = T5EncoderEngine::open(&be, &t5_path)?;
        let t5_tok = T5FastTokenizer::auto_discover()?;
        let (weighted, _) = t5_tok.tokenize_comfy(sample_prompt, 256)?;
        let rust_ids: Vec<u32> = weighted.iter().map(|&(t, _)| t).collect();

        let _ = eng.encode_ids(&rust_ids, 1, 256)?;
        let t0 = Instant::now();
        let mut out = eng.encode_ids(&rust_ids, 1, 256)?;
        for _ in 1..5 {
            out = eng.encode_ids(&rust_ids, 1, 256)?;
        }
        let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        let vmm_gib = be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

        let mut entry = json!({
            "rust_ms": rust_ms,
            "peak_vmm_gib": vmm_gib,
        });
        if let Some(rd) = ref_dir {
            if rd.join("t5xxl_ids.u32").exists() {
                let ref_ids = read_u32_bin(&rd.join("t5xxl_ids.u32"))?;
                let tok_exact = rust_ids == ref_ids;
                let out_ref = eng.encode_ids(&ref_ids, 1, ref_ids.len())?;
                let m = compute_metrics(
                    &read_f32_bin(&rd.join("t5xxl_hidden.f32"))?,
                    &out_ref.hidden_states_f32,
                );
                let comfy_ms = comfy_timings.get("t5xxl_ms").copied().unwrap_or(0.0);
                println!(
                    "  T5-XXL: tok_exact={tok_exact}, cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms (VMM={:.2} GiB)",
                    m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, vmm_gib
                );
                entry["tokenizer_exact_match"] = json!(tok_exact);
                entry["comfy_ms"] = json!(comfy_ms);
                entry["speedup_vs_comfy"] = json!(if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 });
                entry["parity"] = serde_json::to_value(&m)?;
            }
        }
        let _ = out;
        report.insert("t5_xxl".into(), entry);
    }

    let umt5_path = models_dir.join("text_encoders/umt5_xxl_fp16.safetensors");
    if want("umt5_xxl") && umt5_path.exists() {
        println!("[bench-models] 4/11 Verifying UMT5-XXL + embedded spiece_model ({})...", umt5_path.display());
        let be = CudaBackend::new(16usize << 30)?;
        let mut eng = T5EncoderEngine::open(&be, &umt5_path)?;
        let (weighted, valid_len) = eng
            .embedded_spiece()
            .context("UMT5 checkpoint missing embedded spiece_model")?
            .tokenize_comfy(sample_prompt, 512);
        let rust_ids: Vec<u32> = weighted.iter().map(|&(t, _)| t).collect();

        let _ = eng.encode_ids(&rust_ids, 1, 512)?;
        let t0 = Instant::now();
        let mut out = eng.encode_ids(&rust_ids, 1, 512)?;
        for _ in 1..5 {
            out = eng.encode_ids(&rust_ids, 1, 512)?;
        }
        let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
        let vmm_gib = be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

        let mut entry = json!({
            "rust_ms": rust_ms,
            "peak_vmm_gib": vmm_gib,
            "valid_len": valid_len,
        });
        if let Some(rd) = ref_dir {
            if rd.join("umt5_ids.u32").exists() {
                let ref_ids = read_u32_bin(&rd.join("umt5_ids.u32"))?;
                let tok_exact = rust_ids == ref_ids;
                let out_ref = eng.encode_ids(&ref_ids, 1, ref_ids.len())?;
                let m = compute_metrics(
                    &read_f32_bin(&rd.join("umt5_hidden.f32"))?,
                    &out_ref.hidden_states_f32,
                );
                let comfy_ms = comfy_timings.get("umt5_ms").copied().unwrap_or(0.0);
                println!(
                    "  UMT5-XXL: spiece_exact={tok_exact}, cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms (VMM={:.2} GiB, saved 2.1GB embed!)",
                    m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, vmm_gib
                );
                entry["spiece_exact_match"] = json!(tok_exact);
                entry["comfy_ms"] = json!(comfy_ms);
                entry["speedup_vs_comfy"] = json!(if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 });
                entry["parity"] = serde_json::to_value(&m)?;
            }
        }
        let _ = out;
        report.insert("umt5_xxl".into(), entry);
    }

    // ========================================================================
    // 3. NextDiT (`Z-Image` & `OmniGen2`)
    // ========================================================================
    if let Some(rd) = ref_dir {
        let zimg_path = models_dir.join("diffusion_models/z_image_bf16.safetensors");
        if want("z_image") && zimg_path.exists() && rd.join("z_image_x.f32").exists() {
            println!("[bench-models] 5/11 Verifying NextDiT Z-Image ({})...", zimg_path.display());
            let be = CudaBackend::new(24usize << 30)?;
            let mut eng = NextDiTEngine::load(&be, &zimg_path)?;
            let x = read_f32_bin(&rd.join("z_image_x.f32"))?;
            let ctx = read_f32_bin(&rd.join("z_image_ctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("z_image_out.f32"))?;
            let ts = [0.65f32];
            let lat_h = 64usize;
            let lat_w = 64usize;
            let s_cap = 64usize;

            let stream = be.compute_stream();
            let x_bf16: Vec<half::bf16> = x.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let ctx_bf16: Vec<half::bf16> = ctx.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
            let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
            let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
            x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
            ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
            be.sync_compute()?;

            unsafe {
                eng.forward_device(
                    x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                    &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                )?;
                eng.forward_device(
                    x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                    &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                )?;
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                unsafe {
                    eng.forward_device(
                        x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                        &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                    )?;
                }
            }
            be.sync_compute()?;
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let out = out_vmm.download_vec::<f32>(0, x.len())?;
            let vmm_gib = be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("z_image_ms").copied().unwrap_or(0.0);
            println!(
                "  Z-Image (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x), VMM={:.2} GiB",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6), vmm_gib
            );
            report.insert(
                "z_image".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "peak_vmm_gib": vmm_gib,
                    "parity": m,
                }),
            );
        }

        let omni_path =
            models_dir.join("diffusion_models/ComfyUIOld-relocated/omnigen2_fp16.safetensors");
        if want("omnigen2") && omni_path.exists() && rd.join("omnigen2_x.f32").exists() {
            println!("[bench-models] 6/11 Verifying NextDiT OmniGen2 ({})...", omni_path.display());
            let be = CudaBackend::new(24usize << 30)?;
            let mut eng = NextDiTEngine::load(&be, &omni_path)?;
            let x = read_f32_bin(&rd.join("omnigen2_x.f32"))?;
            let ctx = read_f32_bin(&rd.join("omnigen2_ctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("omnigen2_out.f32"))?;
            let ts = [0.65f32];
            let lat_h = 64usize;
            let lat_w = 64usize;
            let s_cap = 64usize;

            let stream = be.compute_stream();
            let x_bf16: Vec<half::bf16> = x.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let ctx_bf16: Vec<half::bf16> = ctx.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
            let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
            let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
            x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
            ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
            be.sync_compute()?;

            unsafe {
                eng.forward_device(
                    x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                    &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                )?;
                eng.forward_device(
                    x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                    &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                )?;
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                unsafe {
                    eng.forward_device(
                        x_vmm.as_ptr(), 1, 16, lat_h, lat_w, DType::BF16,
                        &ts, ctx_vmm.as_ptr(), 1, s_cap, out_vmm.ptr_offset(0), DType::F32,
                    )?;
                }
            }
            be.sync_compute()?;
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let out = out_vmm.download_vec::<f32>(0, x.len())?;
            let vmm_gib = be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("omnigen2_ms").copied().unwrap_or(0.0);
            println!(
                "  OmniGen2 (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x), VMM={:.2} GiB",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6), vmm_gib
            );
            report.insert(
                "omnigen2".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "peak_vmm_gib": vmm_gib,
                    "parity": m,
                }),
            );
        }

        // ====================================================================
        // 4. FluxEngine on Chroma (`Chroma1-HD.safetensors`)
        // ====================================================================
        let chroma_path = models_dir.join("diffusion_models/Chroma1-HD.safetensors");
        if want("chroma") && chroma_path.exists() && rd.join("chroma_x.f32").exists() {
            println!("[bench-models] 7/11 Verifying Chroma on FluxEngine ({})...", chroma_path.display());
            let be = CudaBackend::new(32usize << 30)?;
            let mut eng = FluxEngine::load(&be, &chroma_path)?;
            let x = read_f32_bin(&rd.join("chroma_x.f32"))?;
            let ctx = read_f32_bin(&rd.join("chroma_ctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("chroma_out.f32"))?;
            let ts = [0.65f32];
            let g = [0.0f32];

            let stream = be.compute_stream();
            let x_bf16: Vec<half::bf16> = x.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let ctx_bf16: Vec<half::bf16> = ctx.iter().map(|&v| half::bf16::from_f32(v)).collect();
            let x_vmm = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
            let ctx_vmm = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
            let out_vmm = VmmAllocation::alloc(&be, x.len() * 4)?;
            x_vmm.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), stream)?;
            ctx_vmm.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), stream)?;
            be.sync_compute()?;

            unsafe {
                eng.forward_device(
                    x_vmm.as_ptr(), DType::BF16, &ts, ctx_vmm.as_ptr(), 128,
                    std::ptr::null(), Some(&g), out_vmm.ptr_offset(0), DType::F32, 1, 64, 64,
                )?;
                eng.forward_device(
                    x_vmm.as_ptr(), DType::BF16, &ts, ctx_vmm.as_ptr(), 128,
                    std::ptr::null(), Some(&g), out_vmm.ptr_offset(0), DType::F32, 1, 64, 64,
                )?;
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..5 {
                unsafe {
                    eng.forward_device(
                        x_vmm.as_ptr(), DType::BF16, &ts, ctx_vmm.as_ptr(), 128,
                        std::ptr::null(), Some(&g), out_vmm.ptr_offset(0), DType::F32, 1, 64, 64,
                    )?;
                }
            }
            be.sync_compute()?;
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let out = out_vmm.download_vec::<f32>(0, x.len())?;
            let vmm_gib = be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("chroma_ms").copied().unwrap_or(0.0);
            println!(
                "  Chroma (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x), VMM={:.2} GiB",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6), vmm_gib
            );
            report.insert(
                "chroma".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "peak_vmm_gib": vmm_gib,
                    "parity": m,
                }),
            );
        }

        // ====================================================================
        // 5. Qwen-Image FP8 (`qwen_image_2512_fp8_e4m3fn.safetensors`) + Qwen-Image ControlNet
        // ====================================================================
        let qi_path = models_dir.join("diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors");
        if want("qwen_image") && qi_path.exists() && rd.join("qwen_image_x.f32").exists() {
            println!("[bench-models] 8/11 Verifying Qwen-Image FP8 + InstantX ControlNet...");
            let be = CudaBackend::new(36usize << 30)?;
            let mut eng = QwenImageEngine::load(&be, &qi_path)?;
            let x = read_f32_bin(&rd.join("qwen_image_x.f32"))?;
            let ctx = read_f32_bin(&rd.join("qwen_image_ctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("qwen_image_out.f32"))?;
            let ts = [0.65f32];

            let _ = eng.forward_host_f32(&x, &ts, &ctx, 128, 1, 64, 64)?;
            let _ = eng.forward_host_f32(&x, &ts, &ctx, 128, 1, 64, 64)?;
            let t0 = Instant::now();
            let mut out = eng.forward_host_f32(&x, &ts, &ctx, 128, 1, 64, 64)?;
            for _ in 1..5 {
                out = eng.forward_host_f32(&x, &ts, &ctx, 128, 1, 64, 64)?;
            }
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let base_vmm_gib = eng.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("qwen_image_ms").copied().unwrap_or(0.0);
            println!(
                "  Qwen-Image FP8 (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x), VMM={:.2} GiB (1-byte/param FP8!)",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6), base_vmm_gib
            );
            report.insert(
                "qwen_image_fp8".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "resident_vmm_gib": base_vmm_gib,
                    "num_resident_blocks": eng.num_resident_blocks(),
                    "parity": m,
                }),
            );

            let qi_cn_path = models_dir.join(
                "controlnet/ComfyUIOld-relocated/Qwen-Image-InstantX-ControlNet-Union.safetensors",
            );
            if qi_cn_path.exists() && rd.join("qwen_image_cn_hint.f32").exists() {
                let mut cn = QwenImageControlNetEngine::load(&be, &qi_cn_path)?;
                let hint = read_f32_bin(&rd.join("qwen_image_cn_hint.f32"))?;
                let ref_cn_out = read_f32_bin(&rd.join("qwen_image_cn_out.f32"))?;
                let _ = cn.forward_and_run_qwen_image_host_f32(
                    &mut eng, 0.8, &x, &hint, &ts, &ctx, 128, 1, 64, 64,
                )?;
                let t_cn = Instant::now();
                let cn_out = cn.forward_and_run_qwen_image_host_f32(
                    &mut eng, 0.8, &x, &hint, &ts, &ctx, 128, 1, 64, 64,
                )?;
                let cn_ms = t_cn.elapsed().as_secs_f64() * 1000.0;
                let m_cn = compute_metrics(&ref_cn_out, &cn_out);
                let comfy_cn_ms = comfy_timings.get("qwen_image_cn_ms").copied().unwrap_or(0.0);
                println!(
                    "  Qwen-Image + ControlNet-Union: cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x)",
                    m_cn.cosine_sim, m_cn.sqnr_db, cn_ms, comfy_cn_ms, comfy_cn_ms / cn_ms.max(1e-6)
                );
                report.insert(
                    "qwen_image_controlnet".into(),
                    json!({
                        "rust_ms": cn_ms,
                        "comfy_ms": comfy_cn_ms,
                        "speedup_vs_comfy": if cn_ms > 0.0 { comfy_cn_ms / cn_ms } else { 0.0 },
                        "parity": m_cn,
                    }),
                );
            }
        }

        // ====================================================================
        // 6. Wan VACE (`wan2.1_vace_1.3B_fp16.safetensors`) & Causal 3D `WanVaeEngine` (2.1 & 2.2)
        // ====================================================================
        let vace_path = models_dir.join("diffusion_models/wan2.1_vace_1.3B_fp16.safetensors");
        if want("wan_vace") && vace_path.exists() && rd.join("wan_vace_x.f32").exists() {
            println!("[bench-models] 9/11 Verifying Wan 2.1 VACE + Wan 2.1/2.2 3D VAEs...");
            let be = CudaBackend::new(16usize << 30)?;
            let mut eng = WanEngine::load(&be, &vace_path)?;
            let x = read_f32_bin(&rd.join("wan_vace_x.f32"))?;
            let ctx = read_f32_bin(&rd.join("wan_vace_ctx.f32"))?;
            let vctx = read_f32_bin(&rd.join("wan_vace_vctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("wan_vace_out.f32"))?;
            let ts = [650.0f32];
            let vscale = [1.0f32];

            let _ = eng.forward_vace_host_f32(&x, &ts, &ctx, 1, 128, &vctx, &vscale, 1, 5, 32, 32)?;
            let t0 = Instant::now();
            let mut out =
                eng.forward_vace_host_f32(&x, &ts, &ctx, 1, 128, &vctx, &vscale, 1, 5, 32, 32)?;
            for _ in 1..5 {
                out = eng.forward_vace_host_f32(
                    &x, &ts, &ctx, 1, 128, &vctx, &vscale, 1, 5, 32, 32,
                )?;
            }
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("wan_vace_ms").copied().unwrap_or(0.0);
            println!(
                "  Wan 2.1 VACE 1.3B: cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x)",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6)
            );
            report.insert(
                "wan_vace".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "parity": m,
                }),
            );
        }

        for (tag, fname, t_lat, h_lat, w_lat) in [
            ("wan21_vae", "vae/Wan2_1_VAE_bf16.safetensors", 3usize, 16usize, 16usize),
            ("wan22_vae", "vae/wan2.2_vae.safetensors", 3usize, 8usize, 8usize),
        ] {
            let vp = models_dir.join(fname);
            if want(tag) && vp.exists() && rd.join(format!("{tag}_z.f32")).exists() {
                let be = CudaBackend::new(12usize << 30)?;
                let mut vae = WanVaeEngine::load(&be, &vp)?;
                let z = read_f32_bin(&rd.join(format!("{tag}_z.f32")))?;
                let ref_dec = read_f32_bin(&rd.join(format!("{tag}_dec.f32")))?;
                let vid_in = read_f32_bin(&rd.join(format!("{tag}_vid_in.f32")))?;
                let ref_enc = read_f32_bin(&rd.join(format!("{tag}_enc.f32")))?;

                let t_vid = 1 + 4 * (t_lat - 1);
                let h_vid = h_lat * 8 * vae.patch_size();
                let w_vid = w_lat * 8 * vae.patch_size();

                let stream = be.compute_stream();
                let z_bf16: Vec<half::bf16> = z.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let vid_bf16: Vec<half::bf16> = vid_in.iter().map(|&v| half::bf16::from_f32(v)).collect();
                let z_vmm = VmmAllocation::alloc(&be, z_bf16.len() * 2)?;
                let dec_out_vmm = VmmAllocation::alloc(&be, ref_dec.len() * 4)?;
                let vid_vmm = VmmAllocation::alloc(&be, vid_bf16.len() * 2)?;
                let enc_out_vmm = VmmAllocation::alloc(&be, ref_enc.len() * 4)?;
                z_vmm.copy_from_host_async(0, bytemuck::cast_slice(&z_bf16), stream)?;
                vid_vmm.copy_from_host_async(0, bytemuck::cast_slice(&vid_bf16), stream)?;
                be.sync_compute()?;

                unsafe {
                    vae.decode_device(
                        z_vmm.as_ptr(), DType::BF16, dec_out_vmm.ptr_offset(0), DType::F32,
                        1, t_lat, h_lat, w_lat,
                    )?;
                }
                be.sync_compute()?;
                let td = Instant::now();
                for _ in 0..3 {
                    unsafe {
                        vae.decode_device(
                            z_vmm.as_ptr(), DType::BF16, dec_out_vmm.ptr_offset(0), DType::F32,
                            1, t_lat, h_lat, w_lat,
                        )?;
                    }
                }
                be.sync_compute()?;
                let dec_ms = td.elapsed().as_secs_f64() * 1000.0 / 3.0;
                let dec = dec_out_vmm.download_vec::<f32>(0, ref_dec.len())?;
                let m_dec = compute_metrics(&ref_dec, &dec);

                unsafe {
                    vae.encode_device(
                        vid_vmm.as_ptr(), DType::BF16, enc_out_vmm.ptr_offset(0), DType::F32,
                        1, t_vid, h_vid, w_vid,
                    )?;
                }
                be.sync_compute()?;
                let te = Instant::now();
                for _ in 0..3 {
                    unsafe {
                        vae.encode_device(
                            vid_vmm.as_ptr(), DType::BF16, enc_out_vmm.ptr_offset(0), DType::F32,
                            1, t_vid, h_vid, w_vid,
                        )?;
                    }
                }
                be.sync_compute()?;
                let enc_ms = te.elapsed().as_secs_f64() * 1000.0 / 3.0;
                let enc = enc_out_vmm.download_vec::<f32>(0, ref_enc.len())?;
                let m_enc = compute_metrics(&ref_enc, &enc);

                let comfy_dec_ms = comfy_timings
                    .get(&format!("{tag}_dec_ms"))
                    .copied()
                    .unwrap_or(0.0);
                let comfy_enc_ms = comfy_timings
                    .get(&format!("{tag}_enc_ms"))
                    .copied()
                    .unwrap_or(0.0);
                println!(
                    "  {tag}: decode cos={:.6} ({:.2}ms vs {:.2}ms, {:.2}x) | encode cos={:.6} ({:.2}ms vs {:.2}ms, {:.2}x)",
                    m_dec.cosine_sim, dec_ms, comfy_dec_ms, comfy_dec_ms / dec_ms.max(1e-6),
                    m_enc.cosine_sim, enc_ms, comfy_enc_ms, comfy_enc_ms / enc_ms.max(1e-6),
                );
                report.insert(
                    tag.into(),
                    json!({
                        "decode_rust_ms": dec_ms,
                        "decode_comfy_ms": comfy_dec_ms,
                        "decode_speedup_vs_comfy": if dec_ms > 0.0 { comfy_dec_ms / dec_ms } else { 0.0 },
                        "decode_parity": m_dec,
                        "encode_rust_ms": enc_ms,
                        "encode_comfy_ms": comfy_enc_ms,
                        "encode_speedup_vs_comfy": if enc_ms > 0.0 { comfy_enc_ms / enc_ms } else { 0.0 },
                        "encode_parity": m_enc,
                    }),
                );
            }
        }

        // ====================================================================
        // 7. SD1.5 UNet + ControlNet & Flux.1-dev + InstantX ControlNet
        // ====================================================================
        let sd15_ckpt = models_dir.join("checkpoints/DreamShaper_8_pruned.safetensors");
        let sd15_cn = models_dir
            .join("controlnet/ComfyUIOld-relocated/control_v11p_sd15_scribble_fp16.safetensors");
        if want("sd15_cn") && sd15_ckpt.exists() && sd15_cn.exists() && rd.join("sd15_cn_x.f32").exists() {
            println!("[bench-models] 10/11 Verifying ConvUNet + UnetControlNet & Flux + FluxControlNet...");
            let be = CudaBackend::new(12usize << 30)?;
            let mut unet = ConvUNetEngine::load(&be, &sd15_ckpt)?;
            let mut cn = UnetControlNetEngine::load(&be, &sd15_cn)?;
            let x = read_f32_bin(&rd.join("sd15_cn_x.f32"))?;
            let hint = read_f32_bin(&rd.join("sd15_cn_hint.f32"))?;
            let ctx = read_f32_bin(&rd.join("sd15_cn_ctx.f32"))?;
            let ref_out = read_f32_bin(&rd.join("sd15_cn_out.f32"))?;
            let ts = [500.0f32];

            let _ = cn.forward_and_run_unet_host_f32(
                &mut unet, 0.85, &x, &hint, 1, &ts, &ctx, 1, 77, None, 1, 64, 64,
            )?;
            let t0 = Instant::now();
            let mut out = cn.forward_and_run_unet_host_f32(
                &mut unet, 0.85, &x, &hint, 1, &ts, &ctx, 1, 77, None, 1, 64, 64,
            )?;
            for _ in 1..5 {
                out = cn.forward_and_run_unet_host_f32(
                    &mut unet, 0.85, &x, &hint, 1, &ts, &ctx, 1, 77, None, 1, 64, 64,
                )?;
            }
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0 / 5.0;
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("sd15_cn_ms").copied().unwrap_or(0.0);
            println!(
                "  SD1.5 UNet + ControlNet (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x)",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6)
            );
            report.insert(
                "unet_controlnet_sd15".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "parity": m,
                }),
            );
        }

        let flux_ckpt = models_dir.join("diffusion_models/flux1-dev.safetensors");
        let flux_cn =
            models_dir.join("controlnet/ComfyUIOld-relocated/diffusion_pytorch_model.safetensors");
        if want("flux_cn") && flux_ckpt.exists() && flux_cn.exists() && rd.join("flux_cn_x.f32").exists() {
            let be = CudaBackend::new(36usize << 30)?;
            let mut flux = FluxEngine::load(&be, &flux_ckpt)?;
            let mut cn = FluxControlNetEngine::load(&be, &flux_cn)?;
            let x = read_f32_bin(&rd.join("flux_cn_x.f32"))?;
            let hint = read_f32_bin(&rd.join("flux_cn_hint.f32"))?;
            let ctx = read_f32_bin(&rd.join("flux_cn_ctx.f32"))?;
            let y = read_f32_bin(&rd.join("flux_cn_y.f32"))?;
            let ref_out = read_f32_bin(&rd.join("flux_cn_out.f32"))?;
            let ts = [0.65f32];
            let g = [3.5f32];

            let _ = cn.forward_and_run_flux_host_f32(
                &mut flux, 0.75, &x, &hint, &ts, Some(&g), &ctx, 128, &y, None, 1, 64, 64,
            )?;
            let t0 = Instant::now();
            let out = cn.forward_and_run_flux_host_f32(
                &mut flux, 0.75, &x, &hint, &ts, Some(&g), &ctx, 128, &y, None, 1, 64, 64,
            )?;
            let rust_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let m = compute_metrics(&ref_out, &out);
            let comfy_ms = comfy_timings.get("flux_cn_ms").copied().unwrap_or(0.0);
            println!(
                "  Flux.1-dev + InstantX ControlNet (512x512): cos={:.6}, sqnr={:.2}dB, rust={:.2}ms vs comfy={:.2}ms ({:.2}x)",
                m.cosine_sim, m.sqnr_db, rust_ms, comfy_ms, comfy_ms / rust_ms.max(1e-6)
            );
            report.insert(
                "flux_controlnet".into(),
                json!({
                    "rust_ms": rust_ms,
                    "comfy_ms": comfy_ms,
                    "speedup_vs_comfy": if rust_ms > 0.0 { comfy_ms / rust_ms } else { 0.0 },
                    "parity": m,
                }),
            );
        }
    }

    // ========================================================================
    // 8. Pure-Rust Prompt -> TextEncoder -> UNet -> VAE Pixels with `ParkableStage` Zero-Residual VMM
    // ========================================================================
    let sd15_ckpt = models_dir.join("checkpoints/DreamShaper_8_pruned.safetensors");
    if want("prompt_to_pixels") && sd15_ckpt.exists() {
        println!("[bench-models] 11/11 Verifying pure-Rust prompt-to-pixels multi-stage VMM parking...");
        let be = CudaBackend::new(8usize << 30)?;
        let mut te = ClipTextEngine::load(&be, &sd15_ckpt)?;
        let mut unet = ConvUNetEngine::load(&be, &sd15_ckpt)?;
        let mut vae = AutoencoderKlEngine::load(&be, &sd15_ckpt)?;

        // Park UNet and VAE while TextEncoder runs (`0` bytes occupied by inactive stages!)
        unet.park_to_host()?;
        vae.park_to_host()?;
        let vmm_during_te = be.allocated_vram_bytes();
        let cond = te.encode_prompt(&clip_tok, sample_prompt, true)?;
        let uncond = te.encode_prompt(&clip_tok, "", true)?;
        te.park_to_host()?;
        let vmm_all_parked = be.allocated_vram_bytes();

        // Resume UNet for 4-step Euler denoising
        unet.resume_on_gpu(256 << 20)?;
        let vmm_during_unet = be.allocated_vram_bytes();
        let mut lat = vec![0.0f32; 4 * 64 * 64];
        for (i, v) in lat.iter_mut().enumerate() {
            *v = (((i * 2654435761) % 10000) as f32 / 5000.0 - 1.0) * 14.6146;
        }
        let mut cat_ctx = Vec::with_capacity(2 * 77 * 768);
        cat_ctx.extend_from_slice(&uncond.final_hidden_f32);
        cat_ctx.extend_from_slice(&cond.final_hidden_f32);
        let sigmas = [14.6146f32, 6.4745, 2.6875, 0.8442, 0.0];
        let t_steps = [999.0f32, 749.0, 499.0, 249.0];
        let mut x_in_2b = vec![0.0f32; 2 * 4 * 64 * 64];
        let t_pipe = Instant::now();
        for step in 0..4 {
            let s_cur = sigmas[step];
            let s_next = sigmas[step + 1];
            let c_in = 1.0 / (s_cur * s_cur + 1.0).sqrt();
            for k in 0..(4 * 64 * 64) {
                let scaled = lat[k] * c_in;
                x_in_2b[k] = scaled;
                x_in_2b[4 * 64 * 64 + k] = scaled;
            }
            let eps_2b = unet.forward_host_f32(
                &x_in_2b,
                &[t_steps[step], t_steps[step]],
                &cat_ctx,
                2,
                77,
                None,
                2,
                64,
                64,
            )?;
            let cfg = 7.5f32;
            for k in 0..(4 * 64 * 64) {
                let eu = eps_2b[k];
                let ec = eps_2b[4 * 64 * 64 + k];
                let d = eu + cfg * (ec - eu);
                lat[k] += (s_next - s_cur) * d;
            }
        }
        unet.park_to_host()?;

        // Resume VAE for RGB decode (`lat / 0.18215`)
        vae.resume_on_gpu(256 << 20)?;
        let vmm_during_vae = be.allocated_vram_bytes();
        for v in &mut lat {
            *v /= 0.18215;
        }
        let rgb = vae.decode_nchw_f32(&lat, 1, 64, 64)?;
        vae.park_to_host()?;
        let pipe_ms = t_pipe.elapsed().as_secs_f64() * 1000.0;
        let vmm_end_parked = be.allocated_vram_bytes();
        let all_finite = rgb.iter().all(|v| v.is_finite());

        println!(
            "  Prompt-to-Pixels (512x512, 4-step CFG): finite={all_finite}, wall={:.2}ms, VMM(te={:.1}MiB, parked={}B, unet={:.1}MiB, vae={:.1}MiB, end={}B)",
            pipe_ms,
            vmm_during_te as f64 / 1048576.0,
            vmm_all_parked,
            vmm_during_unet as f64 / 1048576.0,
            vmm_during_vae as f64 / 1048576.0,
            vmm_end_parked,
        );
        report.insert(
            "pure_rust_prompt_to_pixels".into(),
            json!({
                "all_finite": all_finite,
                "rgb_elems": rgb.len(),
                "denoise_plus_vae_ms": pipe_ms,
                "vmm_during_te_bytes": vmm_during_te,
                "vmm_all_parked_bytes": vmm_all_parked,
                "vmm_during_unet_bytes": vmm_during_unet,
                "vmm_during_vae_bytes": vmm_during_vae,
                "vmm_end_parked_bytes": vmm_end_parked,
            }),
        );
    }

    std::fs::write(out_json, serde_json::to_string_pretty(&report)?)?;
    println!("[bench-models] Saved complete verification summary -> {}", out_json.display());
    Ok(())
}
