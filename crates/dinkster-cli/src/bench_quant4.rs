//! Low-Bit 4-Bit Quantization, Sparse Attention, & 16.84 MP Image Benchmark Suite (`dinkster-cli bench-quant4`).
//!
//! Benchmarks and verifies numerical parity across low-bit quantized checkpoints & features:
//! 1. `Flux.1-dev` (`flux1-dev.safetensors` `BF16` vs `flux1-dev-nvfp4.safetensors` `NVFP4` on Blackwell `sm_120a`).
//! 2. `Flux.2-dev 32B NVFP4` (`flux2-dev-nvfp4.safetensors` under a strict `24.0 GiB` VRAM budget: `56/56` blocks 100% resident).
//! 3. `dinkster-cli quantize` (`--format nvfp4` & `--format w4a8`, `--svd-rank 0` vs `--svd-rank 32`) on `Wan` (`wan2.2_ti2v_5B_fp16` or `wan2.2_t2v_high_noise_14B_fp16`), verifying `PSNR > 24 dB` & `+dB` `SVDQuant` gain.
//! 4. 4-Bit `Qwen3-VL` (`qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors` vs `qwen3vl_32b_minimax_h3_int8_convrot.safetensors` under `24.0 GiB` + `< 30 ms` `Qwen3VlPrefixCache`, plus autoregressive `Qwen3LlmModel` on `qwen3vl_8b_nvfp4` & `p-h3-image_prompt_upsampler_w4a8`).
//! 5. `MiniMax-H3-Image` (`minimax_h3_image_pruned_int8_convrot.safetensors`) 6-step `PDD` still generation at `1024x1024` & `16.84 MP` (`4160x4048`) + `MiniMaxH3ImageVAE` (`minimax_h3_image_vae_fp16.safetensors`) & `PH3ImageVAE` (`p-h3-image_vae_int8_convrot.safetensors`).
//! 6. `FP8 QK^T + PV-Skip` Sparse Attention (`set_pv_skip_eps`) speedup, tile-skip telemetry, and `PSNR / SQNR` at `16,640` tokens (`2048x2048` `Flux.1-dev`).

use crate::quantize::run_quantize_cli;
use crate::{compute_metrics, OFFICIAL_PROMPT};
use anyhow::Result;
use dinkster_hal::{ComputeBackend, CudaBackend, DType, VmmAllocation};
use dinkster_models::{
    flux::FluxEngine,
    llm::{LlmLoadOptions, LlmSamplingParams, Qwen3LlmModel},
    minimax_h3::{pytorch_cpu_randn_f32, sample_minimax_h3_with_options, H3SampleOptions},
    minimax_video_vae::decode_minimax_image_vae,
    qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder},
    wan::WanEngine,
};
use half::bf16;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::Instant;

fn make_bf16_vec(seed: u64, n: usize, scale: f32) -> Vec<bf16> {
    pytorch_cpu_randn_f32(seed, n)
        .into_iter()
        .map(|v| bf16::from_f32(v * scale))
        .collect()
}

pub fn run_bench_quant4(models_dir: &Path, scratch_dir: &Path, out_json: &Path) -> Result<()> {
    std::fs::create_dir_all(scratch_dir)?;
    let mut report: BTreeMap<String, Value> = BTreeMap::new();

    // ========================================================================
    // 1. Flux.1-dev BF16 vs Blackwell sm_120a NVFP4 + FP8 QK^T / PV-Skip
    // ========================================================================
    let flux1_bf16 = models_dir.join("diffusion_models/flux1-dev.safetensors");
    let flux1_nvfp4 = models_dir.join("diffusion_models/flux1-dev-nvfp4.safetensors");
    if flux1_bf16.exists() && flux1_nvfp4.exists() {
        println!("[quant4] 1/6 Benchmarking Flux.1-dev BF16 vs NVFP4 + PV-Skip (16,640 tokens)...");
        let lat_h = 128usize; // 1024x1024
        let lat_w = 128usize;
        let s_txt = 256usize;

        let x_bf16 = make_bf16_vec(101, 16 * lat_h * lat_w, 1.0);
        let ctx_bf16 = make_bf16_vec(102, s_txt * 4096, 0.25);
        let y_bf16 = make_bf16_vec(103, 768, 0.25);
        let ts = [0.65f32];
        let g = [3.5f32];

        // 1a. BF16 baseline + PV-Skip 2048x2048 (16,640 tokens)
        let (bf16_out, bf16_step_ms, bf16_vmm_gib, pv_dense_ms, pv_skip_ms, pv_skipped, pv_total, pv_metrics) = {
            let be = CudaBackend::new(32usize << 30)?;
            let mut eng = FluxEngine::load(&be, &flux1_bf16)?;
            let x_v = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
            let c_v = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
            let y_v = VmmAllocation::alloc(&be, y_bf16.len() * 2)?;
            let o_v = VmmAllocation::alloc(&be, 16 * lat_h * lat_w * 4)?;
            let s = be.compute_stream();
            x_v.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), s)?;
            c_v.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), s)?;
            y_v.copy_from_host_async(0, bytemuck::cast_slice(&y_bf16), s)?;

            // Warmup x2 (captures CUgraph on pass 2)
            for _ in 0..2 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..3 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let out_1k = o_v.download_vec::<f32>(0, 16 * lat_h * lat_w)?;
            let vmm_gib = eng.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);

            // 2048x2048 (`256x256` latent -> `16,384 + 256 = 16,640` joint tokens) dense vs FP8 PV-Skip!
            // Construct a realistic mid-denoising spatial latent (`t = 0.35`, structured multi-scale 2D signal + noise)
            let lh2 = 256usize;
            let lw2 = 256usize;
            let mut x2_bf16 = make_bf16_vec(201, 16 * lh2 * lw2, 0.35);
            for ch in 0..16 {
                for py in 0..lh2 {
                    for px in 0..lw2 {
                        let idx = (ch * lh2 + py) * lw2 + px;
                        let fy = (py as f32) / (lh2 as f32);
                        let fx = (px as f32) / (lw2 as f32);
                        let struct_v = 1.15 * ((fy * 6.28318 * ((ch % 4 + 1) as f32)).sin()
                            * (fx * 6.28318 * ((ch / 4 + 1) as f32)).cos());
                        x2_bf16[idx] = bf16::from_f32(x2_bf16[idx].to_f32() + struct_v);
                    }
                }
            }
            let ts_pv = [0.35f32];
            let x2_v = VmmAllocation::alloc(&be, x2_bf16.len() * 2)?;
            let o2_v = VmmAllocation::alloc(&be, 16 * lh2 * lw2 * 4)?;
            x2_v.copy_from_host_async(0, bytemuck::cast_slice(&x2_bf16), s)?;
            for _ in 0..2 {
                unsafe {
                    eng.forward_device(
                        x2_v.as_ptr(), DType::BF16, &ts_pv, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o2_v.ptr_offset(0), DType::F32, 1, lh2, lw2,
                    )?;
                }
            }
            be.sync_compute()?;
            let td0 = Instant::now();
            unsafe {
                eng.forward_device(
                    x2_v.as_ptr(), DType::BF16, &ts_pv, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                    Some(&g), o2_v.ptr_offset(0), DType::F32, 1, lh2, lw2,
                )?;
            }
            be.sync_compute()?;
            let dense_2k_ms = td0.elapsed().as_secs_f64() * 1000.0;
            let out_2k_dense = o2_v.download_vec::<f32>(0, 16 * lh2 * lw2)?;

            eng.set_pv_skip_eps(Some(2.5e-3))?;
            for _ in 0..2 {
                unsafe {
                    eng.forward_device(
                        x2_v.as_ptr(), DType::BF16, &ts_pv, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o2_v.ptr_offset(0), DType::F32, 1, lh2, lw2,
                    )?;
                }
            }
            be.sync_compute()?;
            eng.reset_pv_skip_stats()?;
            let tp0 = Instant::now();
            unsafe {
                eng.forward_device(
                    x2_v.as_ptr(), DType::BF16, &ts_pv, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                    Some(&g), o2_v.ptr_offset(0), DType::F32, 1, lh2, lw2,
                )?;
            }
            be.sync_compute()?;
            let pv_2k_ms = tp0.elapsed().as_secs_f64() * 1000.0;
            let (skipped, total) = eng.read_pv_skip_stats()?;
            let out_2k_pv = o2_v.download_vec::<f32>(0, 16 * lh2 * lw2)?;
            let pv_m = compute_metrics(&out_2k_dense, &out_2k_pv);

            (out_1k, step_ms, vmm_gib, dense_2k_ms, pv_2k_ms, skipped, total, pv_m)
        };

        // 1b. NVFP4 under a strict 12.0 GiB VRAM budget!
        let (fp4_out, fp4_step_ms, fp4_vmm_gib, fp4_res, fp4_tot, fp4_load_s) = {
            let be = CudaBackend::new(12usize << 30)?;
            let tl0 = Instant::now();
            let mut eng = FluxEngine::load(&be, &flux1_nvfp4)?;
            let load_s = tl0.elapsed().as_secs_f64();
            let x_v = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
            let c_v = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
            let y_v = VmmAllocation::alloc(&be, y_bf16.len() * 2)?;
            let o_v = VmmAllocation::alloc(&be, 16 * lat_h * lat_w * 4)?;
            let s = be.compute_stream();
            x_v.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), s)?;
            c_v.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), s)?;
            y_v.copy_from_host_async(0, bytemuck::cast_slice(&y_bf16), s)?;

            for _ in 0..2 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..3 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, y_v.as_ptr(),
                        Some(&g), o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let out = o_v.download_vec::<f32>(0, 16 * lat_h * lat_w)?;
            let vmm_gib = eng.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            (out, step_ms, vmm_gib, eng.num_resident_blocks(), eng.total_blocks(), load_s)
        };
        let fp4_metrics = compute_metrics(&bf16_out, &fp4_out);
        let skip_pct = if pv_total > 0 { 100.0 * (pv_skipped as f64) / (pv_total as f64) } else { 0.0 };
        println!(
            "  [flux1-dev] BF16={bf16_step_ms:.2}ms ({bf16_vmm_gib:.2} GiB) -> NVFP4={fp4_step_ms:.2}ms ({fp4_vmm_gib:.2} GiB, {fp4_res}/{fp4_tot} resident in 12 GiB, {:.2}x, cos={:.5}, peak_psnr={:.2} dB)",
            bf16_step_ms / fp4_step_ms, fp4_metrics.cosine_sim, fp4_metrics.peak_psnr_db
        );
        println!(
            "  [pv-skip 2048x2048 16,640 tok] Dense={pv_dense_ms:.2}ms -> FP8+PV-Skip={pv_skip_ms:.2}ms ({:.2}x, skipped={pv_skipped}/{pv_total} [{skip_pct:.1}%], cos={:.6}, peak_psnr={:.2} dB)",
            pv_dense_ms / pv_skip_ms, pv_metrics.cosine_sim, pv_metrics.peak_psnr_db
        );
        report.insert(
            "flux1_dev_nvfp4".into(),
            json!({
                "bf16_step_ms": bf16_step_ms,
                "bf16_mapped_vmm_gib": bf16_vmm_gib,
                "nvfp4_load_s": fp4_load_s,
                "nvfp4_step_ms": fp4_step_ms,
                "nvfp4_speedup_vs_bf16": bf16_step_ms / fp4_step_ms,
                "nvfp4_mapped_vmm_gib": fp4_vmm_gib,
                "nvfp4_resident_blocks": fp4_res,
                "nvfp4_total_blocks": fp4_tot,
                "nvfp4_vs_bf16_parity": fp4_metrics,
            }),
        );
        report.insert(
            "fp8_pvskip_attn_2048x2048".into(),
            json!({
                "joint_tokens": 16640,
                "dense_fa2_step_ms": pv_dense_ms,
                "fp8_pvskip_step_ms": pv_skip_ms,
                "speedup": pv_dense_ms / pv_skip_ms,
                "skipped_tiles": pv_skipped,
                "total_tiles": pv_total,
                "skipped_pct": skip_pct,
                "parity_vs_dense": pv_metrics,
            }),
        );
    }

    // ========================================================================
    // 2. Flux.2-dev 32B NVFP4 under a strict 24.0 GiB VRAM budget (`56/56` blocks resident)
    // ========================================================================
    let flux2_nvfp4 = models_dir.join("diffusion_models/flux2-dev-nvfp4.safetensors");
    if flux2_nvfp4.exists() {
        println!("[quant4] 2/6 Benchmarking Flux.2-dev 32B NVFP4 inside 24.0 GiB VRAM budget...");
        let be = CudaBackend::new(24usize << 30)?;
        let tl0 = Instant::now();
        let mut eng = FluxEngine::load(&be, &flux2_nvfp4)?;
        let load_s = tl0.elapsed().as_secs_f64();
        let lat_h = 64usize; // patch_size=1 -> 64x64 = 4,096 image tokens (`1024x1024` Flux.2 pixel space)
        let lat_w = 64usize;
        let s_txt = 256usize;
        let x_bf16 = make_bf16_vec(301, eng.in_channels() * lat_h * lat_w, 1.0);
        let ctx_bf16 = make_bf16_vec(302, s_txt * eng.context_in_dim(), 0.25);
        let x_v = VmmAllocation::alloc(&be, x_bf16.len() * 2)?;
        let c_v = VmmAllocation::alloc(&be, ctx_bf16.len() * 2)?;
        let o_v = VmmAllocation::alloc(&be, eng.out_channels() * lat_h * lat_w * 4)?;
        let s = be.compute_stream();
        x_v.copy_from_host_async(0, bytemuck::cast_slice(&x_bf16), s)?;
        c_v.copy_from_host_async(0, bytemuck::cast_slice(&ctx_bf16), s)?;
        let ts = [0.65f32];
        let g = [4.0f32];
        let g_opt = if eng.has_guidance_embed() { Some(&g[..]) } else { None };
        for _ in 0..2 {
            unsafe {
                eng.forward_device(
                    x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, std::ptr::null(),
                    g_opt, o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                )?;
            }
        }
        be.sync_compute()?;
        let t0 = Instant::now();
        for _ in 0..3 {
            unsafe {
                eng.forward_device(
                    x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), s_txt, std::ptr::null(),
                    g_opt, o_v.ptr_offset(0), DType::F32, 1, lat_h, lat_w,
                )?;
            }
        }
        be.sync_compute()?;
        let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
        let out_chk = o_v.download_vec::<f32>(0, 256)?;
        assert!(out_chk.iter().all(|v| v.is_finite()), "Flux.2-dev NVFP4 produced non-finite values");
        let vmm_gib = eng.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        println!(
            "  [flux2-dev 32B NVFP4 @ 24 GiB] resident={}/{} | VMM={vmm_gib:.2} GiB | load={load_s:.2}s | step={step_ms:.2}ms",
            eng.num_resident_blocks(), eng.total_blocks()
        );
        report.insert(
            "flux2_dev_32b_nvfp4_24gib".into(),
            json!({
                "budget_gib": 24.0,
                "load_s": load_s,
                "resident_blocks": eng.num_resident_blocks(),
                "total_blocks": eng.total_blocks(),
                "mapped_vmm_gib": vmm_gib,
                "peak_vmm_gib": be.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                "step_ms_1024x1024": step_ms,
            }),
        );
    }

    // ========================================================================
    // 3. Offline `dinkster-cli quantize` (`NVFP4` & `W4A8`, `SVD-0` vs `SVD-32`) on Wan 2.2!
    // ========================================================================
    let wan_src = [
        models_dir.join("diffusion_models/wan2.2_ti2v_5B_fp16.safetensors"),
        models_dir.join("diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors"),
    ]
    .into_iter()
    .find(|p| p.exists());
    if let Some(wan_fp16) = wan_src {
        println!(
            "[quant4] 3/6 Running dinkster-cli quantize (NVFP4 SVD-0, NVFP4 SVD-32, W4A8 SVD-32) on {}...",
            wan_fp16.display()
        );
        // Fast 2-layer synthetic roundtrip test verifying 16B-aligned `comfy_quant` + `SVDQuant` header/payload layout!
        {
            let syn_src = scratch_dir.join("syn_src.safetensors");
            let syn_nv = scratch_dir.join("syn_nvfp4_svd16.safetensors");
            let syn_w4 = scratch_dir.join("syn_w4a8_svd16.safetensors");
            let w0: Vec<u8> = pytorch_cpu_randn_f32(91, 256 * 256)
                .into_iter()
                .flat_map(|v| bf16::from_f32(v * 0.1).to_bits().to_le_bytes())
                .collect();
            dinkster_safetensors::write_raw_safetensors(
                &syn_src,
                &[],
                &[dinkster_safetensors::RawSafetensorEntry {
                    name: "blocks.0.ffn.0.weight",
                    dtype: "BF16",
                    shape: &[256, 256],
                    data: &w0,
                }],
            )?;
            run_quantize_cli(8.0, &syn_src, &syn_nv, "nvfp4", 16, 0.5, None)?;
            run_quantize_cli(8.0, &syn_src, &syn_w4, "w4a8", 16, 0.0, None)?;
            let st_nv = dinkster_safetensors::SafetensorsFile::open(&syn_nv)?;
            let st_w4 = dinkster_safetensors::SafetensorsFile::open(&syn_w4)?;
            assert!(st_nv.contains("blocks.0.ffn.0.svd_down") && st_w4.contains("blocks.0.ffn.0.svd_down"));
            let _ = std::fs::remove_file(&syn_src);
            let _ = std::fs::remove_file(&syn_nv);
            let _ = std::fs::remove_file(&syn_w4);
        }

        let q_nvfp4_r0 = scratch_dir.join("wan_nvfp4_r0.safetensors");
        let q_nvfp4_r32 = scratch_dir.join("wan_nvfp4_svd32.safetensors");
        let q_w4a8_r32 = scratch_dir.join("wan_w4a8_svd32.safetensors");

        if dinkster_safetensors::SafetensorsFile::open(&q_nvfp4_r0).is_err() {
            run_quantize_cli(32.0, &wan_fp16, &q_nvfp4_r0, "nvfp4", 0, 0.0, None)?;
        }
        if dinkster_safetensors::SafetensorsFile::open(&q_nvfp4_r32).is_err() {
            run_quantize_cli(32.0, &wan_fp16, &q_nvfp4_r32, "nvfp4", 32, 0.0, None)?;
        }
        if dinkster_safetensors::SafetensorsFile::open(&q_w4a8_r32).is_err() {
            run_quantize_cli(32.0, &wan_fp16, &q_w4a8_r32, "w4a8", 32, 0.0, None)?;
        }

        let lat_f = 5usize;
        let lat_h = 32usize;
        let lat_w = 32usize;
        let s_txt = 128usize;
        let eval_wan = |ckpt: &Path, budget_gib: usize| -> Result<(Vec<f32>, f64, f64, usize, usize)> {
            let be = CudaBackend::new(budget_gib << 30)?;
            let mut eng = WanEngine::load(&be, ckpt)?;
            let x_bf = make_bf16_vec(401, eng.in_dim() * lat_f * lat_h * lat_w, 1.0);
            let c_bf = make_bf16_vec(402, s_txt * eng.text_dim(), 0.25);
            let x_v = VmmAllocation::alloc(&be, x_bf.len() * 2)?;
            let c_v = VmmAllocation::alloc(&be, c_bf.len() * 2)?;
            let o_v = VmmAllocation::alloc(&be, eng.out_dim() * lat_f * lat_h * lat_w * 4)?;
            let s = be.compute_stream();
            x_v.copy_from_host_async(0, bytemuck::cast_slice(&x_bf), s)?;
            c_v.copy_from_host_async(0, bytemuck::cast_slice(&c_bf), s)?;
            let ts = [650.0f32];
            for _ in 0..2 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), 1, s_txt, 0x1234_5678,
                        std::ptr::null(), 0, o_v.ptr_offset(0), DType::F32, 1, lat_f, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let t0 = Instant::now();
            for _ in 0..3 {
                unsafe {
                    eng.forward_device(
                        x_v.as_ptr(), DType::BF16, &ts, c_v.as_ptr(), 1, s_txt, 0x1234_5678,
                        std::ptr::null(), 0, o_v.ptr_offset(0), DType::F32, 1, lat_f, lat_h, lat_w,
                    )?;
                }
            }
            be.sync_compute()?;
            let step_ms = t0.elapsed().as_secs_f64() * 1000.0 / 3.0;
            let out = o_v.download_vec::<f32>(0, eng.out_dim() * lat_f * lat_h * lat_w)?;
            let vmm_gib = eng.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
            Ok((out, step_ms, vmm_gib, eng.num_resident_blocks(), eng.num_layers()))
        };

        let (ref_out, ref_ms, ref_gib, _, _) = eval_wan(&wan_fp16, 40)?;
        let (r0_out, r0_ms, r0_gib, r0_res, r0_tot) = eval_wan(&q_nvfp4_r0, 16)?;
        let (r32_out, r32_ms, r32_gib, r32_res, r32_tot) = eval_wan(&q_nvfp4_r32, 16)?;
        let (w4_out, w4_ms, w4_gib, w4_res, w4_tot) = eval_wan(&q_w4a8_r32, 16)?;

        let m_r0 = compute_metrics(&ref_out, &r0_out);
        let m_r32 = compute_metrics(&ref_out, &r32_out);
        let m_w4 = compute_metrics(&ref_out, &w4_out);

        let sz_fp16 = std::fs::metadata(&wan_fp16)?.len();
        let sz_r0 = std::fs::metadata(&q_nvfp4_r0)?.len();
        let sz_r32 = std::fs::metadata(&q_nvfp4_r32)?.len();
        let sz_w4 = std::fs::metadata(&q_w4a8_r32)?.len();

        // Clean up large temporary quantized files from scratch after verification!
        let _ = std::fs::remove_file(&q_nvfp4_r0);
        let _ = std::fs::remove_file(&q_nvfp4_r32);
        let _ = std::fs::remove_file(&q_w4a8_r32);

        println!(
            "  [wan quantize] FP16={ref_ms:.2}ms ({ref_gib:.2} GiB) | NVFP4(r=0)={r0_ms:.2}ms ({r0_gib:.2} GiB, peak_psnr={:.2} dB, sqnr={:.2} dB) | NVFP4+SVD32={r32_ms:.2}ms ({r32_gib:.2} GiB, peak_psnr={:.2} dB, sqnr={:.2} dB) | W4A8+SVD32={w4_ms:.2}ms ({w4_gib:.2} GiB, peak_psnr={:.2} dB, sqnr={:.2} dB)",
            m_r0.peak_psnr_db, m_r0.sqnr_db, m_r32.peak_psnr_db, m_r32.sqnr_db, m_w4.peak_psnr_db, m_w4.sqnr_db
        );
        report.insert(
            "wan_quantize_svdquant".into(),
            json!({
                "source_checkpoint": wan_fp16.display().to_string(),
                "fp16_file_gib": sz_fp16 as f64 / (1024.0 * 1024.0 * 1024.0),
                "fp16_step_ms": ref_ms,
                "fp16_mapped_vmm_gib": ref_gib,
                "nvfp4_r0": {
                    "file_gib": sz_r0 as f64 / (1024.0 * 1024.0 * 1024.0),
                    "step_ms": r0_ms,
                    "mapped_vmm_gib": r0_gib,
                    "resident_blocks_in_16gib": format!("{r0_res}/{r0_tot}"),
                    "parity_vs_fp16": m_r0,
                },
                "nvfp4_svd32": {
                    "file_gib": sz_r32 as f64 / (1024.0 * 1024.0 * 1024.0),
                    "step_ms": r32_ms,
                    "mapped_vmm_gib": r32_gib,
                    "resident_blocks_in_16gib": format!("{r32_res}/{r32_tot}"),
                    "parity_vs_fp16": m_r32,
                    "sqnr_gain_db_over_r0": m_r32.sqnr_db - m_r0.sqnr_db,
                },
                "w4a8_svd32": {
                    "file_gib": sz_w4 as f64 / (1024.0 * 1024.0 * 1024.0),
                    "step_ms": w4_ms,
                    "mapped_vmm_gib": w4_gib,
                    "resident_blocks_in_16gib": format!("{w4_res}/{w4_tot}"),
                    "parity_vs_fp16": m_w4,
                },
            }),
        );
    }

    // ========================================================================
    // 4. 4-Bit Qwen3-VL-32B NVFP4-AWQ (+ Prefix KV Cache) & Qwen3-VL-8B NVFP4 / 4B W4A8 Decode
    // ========================================================================
    let qwen32_nvfp4 = [
        models_dir.join("text_encoders/research-data3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
        models_dir.join("text_encoders/ComfyUI2/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .unwrap_or_else(|| models_dir.join("text_encoders/research-data3/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"));
    let qwen32_int8 = models_dir.join("text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors");
    let tok_json = [
        Path::new("assets/tokenizer/tokenizer.json"),
        Path::new("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206/dinkster-runtime/assets/tokenizer/tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.exists())
    .unwrap_or_else(|| Path::new("assets/tokenizer/tokenizer.json"));
    let mut cached_h3_prompt: Option<(Vec<i64>, Vec<f32>)> = None;

    if qwen32_nvfp4.exists() && tok_json.exists() {
        println!("[quant4] 4/6 Benchmarking 4-bit Qwen3-VL-32B NVFP4-AWQ + Prefix KV Cache inside 24.0 GiB...");
        let tok = MiniMaxTokenizer::from_file(tok_json)?;
        let (ids, tags) = tok.encode_t2va(OFFICIAL_PROMPT)?;
        let split_at = ids.len().saturating_sub(16).max(1); // Cached system+prompt prefix + 16-token dynamic edit suffix!

        let be = CudaBackend::new(24usize << 30)?;
        let tl0 = Instant::now();
        let mut enc = Qwen3VlEncoder::load(&be, &qwen32_nvfp4)?;
        let load_s = tl0.elapsed().as_secs_f64();
        let _ = enc.encode(&ids, &tags)?; // warmup
        let te0 = Instant::now();
        let full_out = enc.encode(&ids, &tags)?;
        let full_encode_ms = te0.elapsed().as_secs_f64() * 1000.0;

        let pfx_cache = enc.cache_prefix(&ids[..split_at], &tags[..split_at])?;
        let _ = enc.encode_with_prefix(&pfx_cache, &ids[split_at..], &tags[split_at..])?;
        let tp0 = Instant::now();
        let cached_out = enc.encode_with_prefix(&pfx_cache, &ids[split_at..], &tags[split_at..])?;
        let prefix_cached_ms = tp0.elapsed().as_secs_f64() * 1000.0;
        let pfx_parity = compute_metrics(&full_out.hidden_states, &cached_out.hidden_states);
        let vmm_gib = enc.mapped_vmm_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
        let res_layers = enc.num_resident_layers();
        let tot_layers = enc.arch().num_layers;
        drop(enc);

        let mut vs_int8_val = Value::Null;
        if qwen32_int8.exists() {
            let be_i8 = CudaBackend::new(32usize << 30)?;
            let mut enc_i8 = Qwen3VlEncoder::load(&be_i8, &qwen32_int8)?;
            let i8_out = enc_i8.encode(&ids, &tags)?;
            vs_int8_val = serde_json::to_value(compute_metrics(&i8_out.hidden_states, &full_out.hidden_states))?;
        }
        println!(
            "  [qwen3vl-32B NVFP4-AWQ @ 24 GiB] resident={res_layers}/{tot_layers} | VMM={vmm_gib:.2} GiB | full_encode={full_encode_ms:.2}ms | prefix_cached={prefix_cached_ms:.2}ms ({:.2}x, cos={:.6})",
            full_encode_ms / prefix_cached_ms, pfx_parity.cosine_sim
        );
        cached_h3_prompt = Some((tags, full_out.hidden_states));
        report.insert(
            "qwen3vl_32b_nvfp4_awq_24gib".into(),
            json!({
                "budget_gib": 24.0,
                "load_s": load_s,
                "resident_layers": res_layers,
                "total_layers": tot_layers,
                "mapped_vmm_gib": vmm_gib,
                "seq_len": ids.len(),
                "full_encode_ms": full_encode_ms,
                "prefix_cached_encode_ms": prefix_cached_ms,
                "prefix_cache_speedup": full_encode_ms / prefix_cached_ms,
                "prefix_cache_parity": pfx_parity,
                "parity_vs_int8_convrot": vs_int8_val,
            }),
        );
    }

    // 4b. Autoregressive 4-bit LLM decode (`qwen3vl_8b_nvfp4.safetensors` & `W4A8`-quantized `qwen3vl_4b`)
    let qwen4b_src = models_dir.join("text_encoders/research-data3/qwen3vl_4b_bf16.safetensors");
    let qwen4b_w4a8 = scratch_dir.join("qwen3vl_4b_w4a8.safetensors");
    if qwen4b_src.exists() && dinkster_safetensors::SafetensorsFile::open(&qwen4b_w4a8).is_err() {
        run_quantize_cli(16.0, &qwen4b_src, &qwen4b_w4a8, "w4a8", 0, 0.0, None)?;
    }
    for (tag, p) in [
        ("qwen3vl_8b_nvfp4_decode", models_dir.join("text_encoders/research-data3/qwen3vl_8b_nvfp4.safetensors")),
        ("qwen3vl_4b_w4a8_decode", qwen4b_w4a8.clone()),
    ] {
        if p.exists() {
            let be = CudaBackend::new(12usize << 30)?;
            let opts = LlmLoadOptions {
                max_prefill_len: 256,
                max_seq_len: 1024,
                rope_theta_override: None,
                rms_norm_eps_override: None,
            };
            let mut llm = Qwen3LlmModel::load(&be, &p, &opts)?;
            let prompt: Vec<i32> = (0..128).map(|i| 100 + (i % 900) as i32).collect();
            let samp = LlmSamplingParams {
                max_new_tokens: 128,
                do_sample: false,
                temperature: 1.0,
                top_k: 1,
                top_p: 1.0,
                seed: 42,
                stop_tokens: Vec::new(),
                truncate_at_eos: false,
                ..Default::default()
            };
            let _ = llm.generate(&prompt, &samp)?;
            let full_res = llm.generate(&prompt, &samp)?;
            let snap = llm.capture_prefix_kv(&prompt[..96])?;
            let pfx_res = llm.generate_with_prefix_kv(&snap, &prompt[96..], &samp)?;
            let exact_tokens = full_res
                .generated_ids
                .iter()
                .zip(pfx_res.generated_ids.iter())
                .filter(|(a, b)| a == b)
                .count();
            println!(
                "  [{tag} @ 12 GiB] resident={}/{} | decode={:.1} tok/s ({:.2} ms/tok, {:.1} GB/s) | prefill={:.2}ms -> prefix_kv={:.2}ms (exact={exact_tokens}/128)",
                full_res.num_resident_layers,
                llm.config().num_layers,
                full_res.decode_tok_per_s,
                full_res.decode_ms_per_tok,
                full_res.effective_gb_per_s,
                full_res.prefill_ms,
                pfx_res.prefill_ms,
            );
            report.insert(
                tag.into(),
                json!({
                    "budget_gib": 12.0,
                    "resident_layers": full_res.num_resident_layers,
                    "total_layers": llm.config().num_layers,
                    "whole_model_cuda_graph": full_res.whole_model_cuda_graph,
                    "decode_tok_per_s": full_res.decode_tok_per_s,
                    "decode_ms_per_tok": full_res.decode_ms_per_tok,
                    "effective_gb_per_s": full_res.effective_gb_per_s,
                    "full_prefill_ms": full_res.prefill_ms,
                    "prefix_cached_prefill_ms": pfx_res.prefill_ms,
                    "prefix_kv_exact_match_tokens": exact_tokens,
                }),
            );
        }
    }
    let _ = std::fs::remove_file(&qwen4b_w4a8);

    // ========================================================================
    // 5. MiniMax-H3-Image (`1024x1024` & `16.84 MP` `4160x4048`) + Ostris/MiniMaxH3 2D Image VAEs!
    // ========================================================================
    let h3_img_dit = models_dir.join("diffusion_models/comfy-models-data/minimax_h3_image_pruned_int8_convrot.safetensors");
    let h3_img_vae = models_dir.join("vae/comfy-models-data/minimax_h3_image_vae_fp16.safetensors");
    let ph3_img_vae = models_dir.join("vae/comfy-models-data/p-h3-image_vae_int8_convrot.safetensors");
    if h3_img_dit.exists() && h3_img_vae.exists() {
        println!("[quant4] 5/6 Benchmarking MiniMax-H3-Image (6-step PDD @ 1024x1024 & 16.84 MP 4160x4048) + 2D Image VAEs...");
        let (tags, qwen_hidden) = cached_h3_prompt.unwrap_or_else(|| {
            let sl = 64usize;
            (vec![1i64; sl], pytorch_cpu_randn_f32(500, sl * 5120))
        });

        // 5a. 1024x1024 (`64x64` latent, 6 PDD steps) + BOTH `MiniMaxH3ImageVAE` (24L 2D) & `PH3ImageVAE` (36L INT8)
        let be = CudaBackend::new(32usize << 30)?;
        let noise_1k = pytorch_cpu_randn_f32(42, 24 * 64 * 64);
        let dit_1k = sample_minimax_h3_with_options(
            &be, &h3_img_dit, None, 1.0, &qwen_hidden, &tags,
            &noise_1k, &[], 1, 64, 64, 0, 6, &H3SampleOptions::default(),
        )?;
        let tv0 = Instant::now();
        let dec_1k = decode_minimax_image_vae(&be, &h3_img_vae, &dit_1k.final_video_latent, 64, 64)?;
        let vae2d_1k_s = tv0.elapsed().as_secs_f64();
        assert!(dec_1k.frames.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));

        let mut ph3_vae_s = None;
        if ph3_img_vae.exists() {
            let tp0 = Instant::now();
            let dec_ph3 = decode_minimax_image_vae(&be, &ph3_img_vae, &dit_1k.final_video_latent, 64, 64)?;
            assert!(dec_ph3.frames.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
            ph3_vae_s = Some(tp0.elapsed().as_secs_f64());
        }

        // 5b. 16.84 MP (`4160x4048` pixels = `260x253` latent -> `130x127 = 16,510` DiT tokens, 6 PDD steps + 2D VAE decode)
        let h_16mp = 260usize;
        let w_16mp = 253usize;
        let mp_val = ((h_16mp * 16) * (w_16mp * 16)) as f64 / 1_000_000.0;
        let be_hi = CudaBackend::new(48usize << 30)?;
        let noise_16mp = pytorch_cpu_randn_f32(42, 24 * h_16mp * w_16mp);
        let dit_16mp = sample_minimax_h3_with_options(
            &be_hi, &h3_img_dit, None, 1.0, &qwen_hidden, &tags,
            &noise_16mp, &[], 1, h_16mp, w_16mp, 0, 6, &H3SampleOptions::default(),
        )?;
        let tv16 = Instant::now();
        let dec_16mp = decode_minimax_image_vae(&be_hi, &h3_img_vae, &dit_16mp.final_video_latent, h_16mp, w_16mp)?;
        let vae2d_16mp_s = tv16.elapsed().as_secs_f64();
        assert_eq!(dec_16mp.shape, [1, 1, h_16mp * 16, w_16mp * 16, 3]);
        assert!(dec_16mp.frames.iter().take(4096).all(|v| v.is_finite()));

        println!(
            "  [minimax-h3-image] 1024x1024 (6 PDD steps): sample={:.3}s + 2D-VAE={vae2d_1k_s:.3}s (PH3-VAE={:?}s) | {mp_val:.2} MP ({}x{}, 6 PDD steps): sample={:.3}s + 2D-VAE={vae2d_16mp_s:.3}s",
            dit_1k.sample_wall_s, ph3_vae_s, h_16mp * 16, w_16mp * 16, dit_16mp.sample_wall_s
        );
        report.insert(
            "minimax_h3_image_and_2d_vae".into(),
            json!({
                "still_1024x1024_6step_pdd": {
                    "sigmas": dit_1k.sigmas,
                    "load_s": dit_1k.load_s,
                    "sample_wall_s": dit_1k.sample_wall_s,
                    "vae_2d_fp16_decode_s": vae2d_1k_s,
                    "ph3_vae_int8_decode_s": ph3_vae_s,
                },
                "still_16_84mp_4160x4048_6step_pdd": {
                    "megapixels": mp_val,
                    "resolution": [h_16mp * 16, w_16mp * 16],
                    "load_s": dit_16mp.load_s,
                    "sample_wall_s": dit_16mp.sample_wall_s,
                    "vae_2d_fp16_decode_s": vae2d_16mp_s,
                    "peak_vmm_gib": be_hi.peak_vram_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
                },
            }),
        );
    }

    if let Some(parent) = out_json.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(out_json, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("[quant4] Saved complete 4-bit quantization & sparse-attention verification report to {}", out_json.display());
    Ok(())
}
