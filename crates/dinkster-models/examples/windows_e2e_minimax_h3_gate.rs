//! Pure-Rust zero-PyTorch cross-platform verification gate for Foundation Item 5:
//! End-to-End Windows Native WDDM (`D3DKMT`) + Active RDP / Display Budget Contraction +
//! WSL2 Native `ext4` (`/dev/dxg`) + Consumer `32 GiB` Host-RAM `HostRamPool` Validation
//! on the full 4-piece `MiniMax-H3` workflow (`Qwen3-VL 32B INT8 TE` + `MiniMax-H3 Pruned INT8 DiT`
//! + `MiniMax Audio VAE` + `MiniMax Video VAE`).
//!
//! Parity gates (aligned with comfy-vibe-station#2332):
//! 1. **Per-Piece Cross-OS / Cross-SM Accuracy Gate (`cos >= 0.9995` on every piece)**:
//!    Evaluates every neural network piece (`Qwen3-VL 32B INT8 TE`, `Token Refiner`,
//!    `MiniMax-H3 INT8 DiT` single-step primary & secondary velocity, `Audio VAE` decode, and
//!    `Video VAE` decode) starting from the exact Linux reference input state and requires
//!    `cos >= 0.9995` on all 6 checks across both prompts.
//! 2. **Same-GPU 8-Step Chained Streaming & Contraction Invariance Gate (`cos >= 0.9995`)**:
//!    Requires the full 8-step chained 4-piece outputs (`te_hidden`, `refined_text`,
//!    `video_latent`, `audio_latent`, `audio_waveform`, `video_frames`) under `15.0 GiB`,
//!    `8.0 GiB`, `3.1 GiB` (`OpPaging`), `256 MiB` RDP spike, `~13 GiB` heavy external WDDM
//!    contraction, and post-contraction elastic recovery to match that GPU's `whole_card` 8-step
//!    outputs with `cos >= 0.9995` (while also recording 8-step chained cross-SM trajectory
//!    cosines vs Linux Blackwell as reported telemetry).

use anyhow::{bail, Context, Result};
use dinkster_hal::{ComputeBackend, CudaBackend, HostRamPool, PoolUse};
use dinkster_kernels::AttentionPrecisionPolicy;
use dinkster_models::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3Model, AUDIO_SCALE, SHIFT_AUDIO, SHIFT_VIDEO,
};
use dinkster_models::minimax_video_vae::MiniMaxVideoVaeDecoder;
use dinkster_models::qwen3_vl::Qwen3VlEncoder;
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::{pool_stats, ExecutionContext};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
};
use serde::Serialize;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

const VIDEO_CHANNELS: usize = 24;
const AUDIO_CHANNELS: usize = 32;
const GIB: usize = 1 << 30;
const MIB: usize = 1 << 20;
const REF_MAGIC: &[u8; 8] = b"DKE2ERF2";

#[derive(Serialize, Clone)]
struct StageTelemetrySnapshot {
    stage: String,
    wddm_mode: String,
    is_integrated: bool,
    is_tcc: bool,
    local_budget_bytes: usize,
    local_usage_bytes: usize,
    nonlocal_budget_bytes: usize,
    nonlocal_spill_bytes: usize,
    free_hardware_vram_bytes: usize,
    pinned_host_bytes: usize,
    pinned_quota_bytes: usize,
    weights_bytes: usize,
    weight_ring_bytes: usize,
    workspace_bytes: usize,
    library_bytes: usize,
    unclassified_bytes: usize,
    allocated_vram_bytes: usize,
    peak_vram_bytes: usize,
    budget_vram_bytes: usize,
    driver_calls: u64,
    refused: u64,
    reclaimed_bytes: u64,
    kernel_fallback_bytes: u64,
    host_held_bytes: usize,
    host_peak_held_bytes: usize,
    os_total_ram_bytes: usize,
    os_avail_ram_bytes: usize,
    tier1_unregistered_bytes: usize,
    tier2_evicted_bytes: usize,
    tier2_reloaded_bytes: usize,
    tier2_eviction_events: usize,
    tier2_reload_events: usize,
    process_rss_bytes: usize,
}

fn read_process_rss_bytes() -> usize {
    #[cfg(target_os = "linux")]
    {
        if let Ok(txt) = std::fs::read_to_string("/proc/self/status") {
            for line in txt.lines() {
                if let Some(rest) = line.strip_prefix("VmRSS:") {
                    if let Some(kb_str) = rest.split_whitespace().next() {
                        if let Ok(kb) = kb_str.parse::<usize>() {
                            return kb * 1024;
                        }
                    }
                }
            }
        }
        0
    }
    #[cfg(target_os = "windows")]
    {
        #[repr(C)]
        struct ProcessMemoryCounters {
            cb: u32,
            page_fault_count: u32,
            peak_working_set_size: usize,
            working_set_size: usize,
            quota_peak_paged_pool_usage: usize,
            quota_paged_pool_usage: usize,
            quota_peak_non_paged_pool_usage: usize,
            quota_non_paged_pool_usage: usize,
            pagefile_usage: usize,
            peak_pagefile_usage: usize,
        }
        extern "system" {
            fn GetCurrentProcess() -> *mut std::ffi::c_void;
            fn K32GetProcessMemoryInfo(
                process: *mut std::ffi::c_void,
                ppsmem_counters: *mut ProcessMemoryCounters,
                cb: u32,
            ) -> i32;
        }
        let mut pmc = ProcessMemoryCounters {
            cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
            page_fault_count: 0,
            peak_working_set_size: 0,
            working_set_size: 0,
            quota_peak_paged_pool_usage: 0,
            quota_paged_pool_usage: 0,
            quota_peak_non_paged_pool_usage: 0,
            quota_non_paged_pool_usage: 0,
            pagefile_usage: 0,
            peak_pagefile_usage: 0,
        };
        let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut pmc, pmc.cb) };
        if ok != 0 {
            pmc.working_set_size
        } else {
            0
        }
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        0
    }
}

fn query_session_info() -> serde_json::Value {
    let session_name = std::env::var("SESSIONNAME").unwrap_or_default();
    #[cfg(target_os = "windows")]
    let is_rdp_remote_session = {
        #[link(name = "user32")]
        extern "system" {
            fn GetSystemMetrics(n_index: i32) -> i32;
        }
        unsafe { GetSystemMetrics(0x1000) != 0 }
    };
    #[cfg(not(target_os = "windows"))]
    let is_rdp_remote_session = false;

    let is_wsl2 = Path::new("/dev/dxg").exists();
    serde_json::json!({
        "os": std::env::consts::OS,
        "arch": std::env::consts::ARCH,
        "is_wsl2": is_wsl2,
        "session_name": session_name,
        "is_rdp_remote_session": is_rdp_remote_session,
    })
}

fn snapshot_stage(be: &CudaBackend, stage: &str) -> StageTelemetrySnapshot {
    let st = pool_stats(be);
    let tel = be.memory_telemetry();
    let hst = HostRamPool::global().stats();
    StageTelemetrySnapshot {
        stage: stage.to_string(),
        wddm_mode: tel.wddm_mode.as_str().to_string(),
        is_integrated: tel.is_integrated,
        is_tcc: tel.is_tcc,
        local_budget_bytes: tel.local_budget_bytes,
        local_usage_bytes: tel.local_usage_bytes,
        nonlocal_budget_bytes: tel.nonlocal_budget_bytes,
        nonlocal_spill_bytes: tel.nonlocal_spill_bytes,
        free_hardware_vram_bytes: tel.free_hardware_vram_bytes,
        pinned_host_bytes: tel.pinned_host_bytes,
        pinned_quota_bytes: tel.pinned_quota_bytes,
        weights_bytes: st.held_for(PoolUse::Weights),
        weight_ring_bytes: st.held_for(PoolUse::WeightRing),
        workspace_bytes: st.held_for(PoolUse::Workspace),
        library_bytes: st.held_for(PoolUse::Library),
        unclassified_bytes: st.held_for(PoolUse::Unclassified),
        allocated_vram_bytes: be.allocated_vram_bytes(),
        peak_vram_bytes: be.peak_vram_bytes(),
        budget_vram_bytes: be.vram_budget_bytes(),
        driver_calls: st.driver_calls,
        refused: st.refused,
        reclaimed_bytes: st.reclaimed_bytes,
        kernel_fallback_bytes: st.kernel_fallback_bytes,
        host_held_bytes: hst.held_host_bytes,
        host_peak_held_bytes: hst.peak_held_host_bytes,
        os_total_ram_bytes: hst.os_total_ram_bytes,
        os_avail_ram_bytes: hst.os_avail_ram_bytes,
        tier1_unregistered_bytes: hst.tier1_unregistered_bytes,
        tier2_evicted_bytes: hst.tier2_evicted_bytes,
        tier2_reloaded_bytes: hst.tier2_reloaded_bytes,
        tier2_eviction_events: hst.tier2_eviction_events,
        tier2_reload_events: hst.tier2_reload_events,
        process_rss_bytes: read_process_rss_bytes(),
    }
}

fn cosine_and_max_diff(a: &[f32], b: &[f32]) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "vector length mismatch in cosine check");
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_diff = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        let d = (xf - yf).abs();
        if d > max_diff {
            max_diff = d;
        }
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-30);
    (dot / denom, max_diff)
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

fn f32_to_bf16_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 2);
    for &x in v {
        out.extend_from_slice(&half::bf16::from_f32(x).to_bits().to_le_bytes());
    }
    out
}

struct Checkpoints {
    qwen: PathBuf,
    dit: PathBuf,
    audio_vae: PathBuf,
    video_vae: PathBuf,
}

fn find_first_existing(models_dir: &Path, rels: &[&str]) -> Result<PathBuf> {
    for rel in rels {
        let p = models_dir.join(rel);
        if p.exists() {
            return Ok(p);
        }
    }
    bail!("None of {:?} found under {}", rels, models_dir.display())
}

fn resolve_checkpoints(models_dir: &Path) -> Result<Checkpoints> {
    Ok(Checkpoints {
        qwen: find_first_existing(
            models_dir,
            &[
                "text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "text_encoders/ComfyUIOld-relocated/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            ],
        )?,
        dit: find_first_existing(
            models_dir,
            &[
                "diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
            ],
        )?,
        audio_vae: find_first_existing(
            models_dir,
            &[
                "vae/minimax_h3_audio_vae_fp32.safetensors",
                "vae/ComfyUI2/minimax_h3_audio_vae_fp32.safetensors",
            ],
        )?,
        video_vae: find_first_existing(
            models_dir,
            &[
                "vae/minimax_h3_video_vae_fp16.safetensors",
                "vae/ComfyUIOld-relocated/minimax_h3_video_vae_fp16.safetensors",
            ],
        )?,
    })
}

fn build_sigmas_for_ckpt(dit_ckpt: &Path, steps: usize) -> Result<Vec<f32>> {
    let st = SafetensorsFile::open(dit_ckpt)?;
    Ok(match parse_h3_pdd_sigmas(&st) {
        Some(pdd) => pdd_simple_scheduler_sigmas(&pdd, steps),
        None => simple_scheduler_sigmas(steps),
    })
}

#[derive(Clone)]
struct PromptOutputs {
    te_hidden: Vec<f32>,
    refined_f32: Vec<f32>,
    step0_vel_v: Vec<f32>,
    step0_vel_a: Vec<f32>,
    video_latent: Vec<f32>,
    audio_latent: Vec<f32>,
    audio_waveform: Vec<f32>,
    video_frames: Vec<f32>,
}

struct ReferenceBundle {
    steps: usize,
    prompts: [PromptOutputs; 2],
}

fn write_f32_vec(w: &mut impl Write, v: &[f32]) -> Result<()> {
    w.write_all(&(v.len() as u64).to_le_bytes())?;
    for &x in v {
        w.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32_vec(r: &mut impl Read) -> Result<Vec<f32>> {
    let mut len_b = [0u8; 8];
    r.read_exact(&mut len_b)?;
    let n = u64::from_le_bytes(len_b) as usize;
    let mut raw = vec![0u8; n * 4];
    r.read_exact(&mut raw)?;
    Ok(raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn save_reference_bundle(path: &Path, b: &ReferenceBundle) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let f = std::fs::File::create(path)?;
    let mut w = std::io::BufWriter::new(f);
    w.write_all(REF_MAGIC)?;
    w.write_all(&(b.steps as u64).to_le_bytes())?;
    for p in &b.prompts {
        write_f32_vec(&mut w, &p.te_hidden)?;
        write_f32_vec(&mut w, &p.refined_f32)?;
        write_f32_vec(&mut w, &p.step0_vel_v)?;
        write_f32_vec(&mut w, &p.step0_vel_a)?;
        write_f32_vec(&mut w, &p.video_latent)?;
        write_f32_vec(&mut w, &p.audio_latent)?;
        write_f32_vec(&mut w, &p.audio_waveform)?;
        write_f32_vec(&mut w, &p.video_frames)?;
    }
    w.flush()?;
    Ok(())
}

fn load_reference_bundle(path: &Path) -> Result<ReferenceBundle> {
    let f = std::fs::File::open(path)
        .with_context(|| format!("opening reference file {}", path.display()))?;
    let mut r = BufReader::new(f);
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    if &magic != REF_MAGIC {
        bail!("Invalid reference file magic in {}", path.display());
    }
    let mut steps_b = [0u8; 8];
    r.read_exact(&mut steps_b)?;
    let steps = u64::from_le_bytes(steps_b) as usize;
    let read_one = |r: &mut BufReader<std::fs::File>| -> Result<PromptOutputs> {
        Ok(PromptOutputs {
            te_hidden: read_f32_vec(r)?,
            refined_f32: read_f32_vec(r)?,
            step0_vel_v: read_f32_vec(r)?,
            step0_vel_a: read_f32_vec(r)?,
            video_latent: read_f32_vec(r)?,
            audio_latent: read_f32_vec(r)?,
            audio_waveform: read_f32_vec(r)?,
            video_frames: read_f32_vec(r)?,
        })
    };
    let p0 = read_one(&mut r)?;
    let p1 = read_one(&mut r)?;
    Ok(ReferenceBundle {
        steps,
        prompts: [p0, p1],
    })
}

struct StepCond<'a> {
    refined_bf16: &'a [u8],
    token_tags: &'a [i64],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
    cond: &'a H3Conditioning,
    attn: &'a AttentionConfig,
}

struct InstrumentedDitEval<'a> {
    model: &'a MiniMaxH3Model,
    ctx: &'a mut ExecutionContext,
    steady_start_step: usize,
    steady_non_resize_driver_calls: u64,
    peak_nonlocal_spill_bytes: usize,
    step_ms: Vec<f64>,
    step0_vel: Option<(Vec<f32>, Vec<f32>)>,
}

impl<'a> DiffusionVelocityModel for InstrumentedDitEval<'a> {
    type Cond<'c> = StepCond<'c>;
    fn num_resident_blocks(&self) -> usize {
        self.model.num_resident_blocks()
    }
    fn load_seconds(&self) -> f64 {
        self.model.load_seconds()
    }
    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let st_before = pool_stats(self.ctx.backend());
        let weights_before =
            st_before.held_for(PoolUse::Weights) + st_before.held_for(PoolUse::WeightRing);
        let t0 = Instant::now();
        let out = self.model.forward_raw_velocity_with_context(
            self.ctx,
            c.refined_bf16,
            c.token_tags,
            x_primary,
            x_secondary,
            c.vid_t,
            c.lat_h,
            c.lat_w,
            c.aud_t,
            sigma,
            c.cond,
            c.attn,
        )?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.step_ms.push(elapsed_ms);
        if step_idx >= self.steady_start_step {
            let st_after = pool_stats(self.ctx.backend());
            let weights_after =
                st_after.held_for(PoolUse::Weights) + st_after.held_for(PoolUse::WeightRing);
            // Any step whose WeightArena did not elastically resize in response to external
            // WDDM desktop VRAM movement must make zero CUDA driver memory calls.
            if weights_after == weights_before {
                self.steady_non_resize_driver_calls +=
                    st_after.driver_calls.saturating_sub(st_before.driver_calls);
            }
        }
        if step_idx == 0 && self.step0_vel.is_none() {
            self.step0_vel = Some((out.0.clone(), out.1.clone()));
        }
        let spill = self.ctx.backend().memory_telemetry().nonlocal_spill_bytes;
        if spill > self.peak_nonlocal_spill_bytes {
            self.peak_nonlocal_spill_bytes = spill;
        }
        Ok(out)
    }
}

fn default_guider() -> CFGGuider<'static> {
    CFGGuider {
        cfg_scale: 1.0,
        sampler: SamplerKind::ResMultistep,
        attention_policy: AttentionPrecisionPolicy::AutoExact,
        secondary_mapping: SecondaryStreamMapping::ShiftedCarry {
            primary_shift: SHIFT_VIDEO,
            secondary_shift: SHIFT_AUDIO,
            latent_scale: AUDIO_SCALE,
        },
        cache_shift_hint: SHIFT_VIDEO as f64,
        ..Default::default()
    }
}

struct PromptInput {
    tokens: Vec<i64>,
    tags: Vec<i64>,
    noise_v: Vec<f32>,
    noise_a: Vec<f32>,
}

fn build_two_prompts(v_elems: usize, a_elems: usize) -> [PromptInput; 2] {
    let tok0 = vec![
        151644i64, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
    ];
    let tags0 = vec![1i64; tok0.len()];
    let tok1 = vec![
        151644i64, 8948, 198, 32, 42224, 3097, 8139, 439, 264, 6539, 26812, 3112, 315, 3428, 323,
        10602, 448, 11874, 21167, 13,
    ];
    let tags1 = vec![1i64; tok1.len()];
    [
        PromptInput {
            tokens: tok0,
            tags: tags0,
            noise_v: pytorch_cpu_randn_f32(42, v_elems),
            noise_a: pytorch_cpu_randn_f32(4200, a_elems),
        },
        PromptInput {
            tokens: tok1,
            tags: tags1,
            noise_v: pytorch_cpu_randn_f32(77, v_elems),
            noise_a: pytorch_cpu_randn_f32(7700, a_elems),
        },
    ]
}

struct SinglePromptExecReport {
    outputs: PromptOutputs,
    te_ms: f64,
    dit_total_ms: f64,
    dit_steady_step_median_ms: f64,
    audio_vae_ms: f64,
    video_vae_ms: f64,
    total_ms: f64,
    dit_resident_blocks_after: usize,
    dit_steady_driver_calls_delta: u64,
    peak_nonlocal_spill_bytes: usize,
    snapshots: Vec<StageTelemetrySnapshot>,
}

fn run_one_prompt(
    be: &CudaBackend,
    qwen: &Qwen3VlEncoder,
    dit: &MiniMaxH3Model,
    avae: &MiniMaxAudioVaeDecoder,
    vvae: &MiniMaxVideoVaeDecoder,
    ctx: &mut ExecutionContext,
    inp: &PromptInput,
    sigmas: &[f32],
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
) -> Result<SinglePromptExecReport> {
    let t_total = Instant::now();
    let mut snapshots = Vec::with_capacity(4);
    let mut peak_spill = 0usize;

    let t_te = Instant::now();
    let enc = qwen.encode_with_context(ctx, &inp.tokens, &inp.tags)?;
    let refined_bf16 =
        dit.refine_text_embeds_with_context(ctx, &enc.hidden_states, inp.tokens.len())?;
    let te_ms = t_te.elapsed().as_secs_f64() * 1e3;
    let snap_te = snapshot_stage(be, "after_te");
    peak_spill = peak_spill.max(snap_te.nonlocal_spill_bytes);
    snapshots.push(snap_te);

    let attn = AttentionConfig::default();
    let cond = H3Conditioning::default();
    let sc = StepCond {
        refined_bf16: &refined_bf16,
        token_tags: &inp.tags,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        cond: &cond,
        attn: &attn,
    };
    let geo = LatentGeometry {
        primary_channels: VIDEO_CHANNELS,
        vid_f: vid_t,
        vid_h: lat_h,
        vid_w: lat_w,
        secondary_channels: AUDIO_CHANNELS,
        secondary_spatial_per_t: 2,
        aud_t,
    };
    // WeightArena's 2-lookahead auto-tuner runs warm+measure on whole lookahead (steps 0..1)
    // and warm+measure on short lookahead (steps 2..3), applying its final retune() on entry
    // to step 4 when any block streams; post-autotune steady state begins at step 5.
    let steady_start = sigmas.len().saturating_sub(2).min(5);
    let mut ev = InstrumentedDitEval {
        model: dit,
        ctx,
        steady_start_step: steady_start,
        steady_non_resize_driver_calls: 0,
        peak_nonlocal_spill_bytes: 0,
        step_ms: Vec::new(),
        step0_vel: None,
    };
    let t_dit = Instant::now();
    let gres = default_guider().sample(
        &mut ev,
        &sc,
        None,
        &inp.noise_v,
        &inp.noise_a,
        sigmas,
        &geo,
    )?;
    let dit_total_ms = t_dit.elapsed().as_secs_f64() * 1e3;
    let dit_steady_driver_calls_delta = ev.steady_non_resize_driver_calls;
    let dit_res_blocks = dit.num_resident_blocks();
    peak_spill = peak_spill.max(ev.peak_nonlocal_spill_bytes);
    let (step0_vel_v, step0_vel_a) = ev
        .step0_vel
        .unwrap_or_else(|| (Vec::new(), Vec::new()));
    let mut steady_steps = if ev.step_ms.len() > 2 {
        ev.step_ms[2..].to_vec()
    } else {
        ev.step_ms.clone()
    };
    steady_steps.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let dit_steady_step_median_ms = if steady_steps.is_empty() {
        0.0
    } else {
        steady_steps[steady_steps.len() / 2]
    };
    let snap_dit = snapshot_stage(be, "after_dit");
    peak_spill = peak_spill.max(snap_dit.nonlocal_spill_bytes);
    snapshots.push(snap_dit);

    let t_avae = Instant::now();
    let aud_waveform = avae
        .decode_with_context(ctx, &gres.final_audio_latent, aud_t)?
        .waveform;
    let audio_vae_ms = t_avae.elapsed().as_secs_f64() * 1e3;
    let snap_avae = snapshot_stage(be, "after_audio_vae");
    peak_spill = peak_spill.max(snap_avae.nonlocal_spill_bytes);
    snapshots.push(snap_avae);

    let t_vvae = Instant::now();
    let vid_frames = vvae
        .decode_with_context(ctx, &gres.final_video_latent, vid_t, lat_h, lat_w)?
        .frames;
    let video_vae_ms = t_vvae.elapsed().as_secs_f64() * 1e3;
    let snap_vvae = snapshot_stage(be, "after_video_vae");
    peak_spill = peak_spill.max(snap_vvae.nonlocal_spill_bytes);
    snapshots.push(snap_vvae);

    let total_ms = t_total.elapsed().as_secs_f64() * 1e3;
    Ok(SinglePromptExecReport {
        outputs: PromptOutputs {
            te_hidden: enc.hidden_states,
            refined_f32: bf16_bytes_to_f32(&refined_bf16),
            step0_vel_v,
            step0_vel_a,
            video_latent: gres.final_video_latent,
            audio_latent: gres.final_audio_latent,
            audio_waveform: aud_waveform,
            video_frames: vid_frames,
        },
        te_ms,
        dit_total_ms,
        dit_steady_step_median_ms,
        audio_vae_ms,
        video_vae_ms,
        total_ms,
        dit_resident_blocks_after: dit_res_blocks,
        dit_steady_driver_calls_delta,
        peak_nonlocal_spill_bytes: peak_spill,
        snapshots,
    })
}

/// Evaluates every single piece from the exact Linux reference input tensor so each neural
/// network (`TE`, `Token Refiner`, `DiT` single-step velocity, `Audio VAE`, `Video VAE`) is
/// verified without multi-step ODE error amplification across SM generations.
fn eval_isolated_per_piece_parity(
    qwen: &Qwen3VlEncoder,
    dit: &MiniMaxH3Model,
    avae: &MiniMaxAudioVaeDecoder,
    vvae: &MiniMaxVideoVaeDecoder,
    ctx: &mut ExecutionContext,
    inp: &PromptInput,
    r: &PromptOutputs,
    sigma0: f32,
    vid_t: usize,
    lat_h: usize,
    lat_w: usize,
    aud_t: usize,
) -> Result<serde_json::Value> {
    let enc = qwen.encode_with_context(ctx, &inp.tokens, &inp.tags)?;
    let (te_cos, te_max) = cosine_and_max_diff(&enc.hidden_states, &r.te_hidden);

    let ref_from_linux_te =
        dit.refine_text_embeds_with_context(ctx, &r.te_hidden, inp.tokens.len())?;
    let ref_f32 = bf16_bytes_to_f32(&ref_from_linux_te);
    let (ref_cos, ref_max) = cosine_and_max_diff(&ref_f32, &r.refined_f32);

    let linux_refined_bf16 = f32_to_bf16_bytes(&r.refined_f32);
    // Match CFGGuider's step-0 input scaling (noise * sigma0 for video and audio * AUDIO_SCALE).
    let x_v0: Vec<f32> = inp.noise_v.iter().map(|&n| n * sigma0).collect();
    let aud_sigma0 = {
        let t_lin = sigma0 / (SHIFT_VIDEO - (SHIFT_VIDEO - 1.0) * sigma0).max(1e-8);
        (SHIFT_AUDIO * t_lin) / (1.0 + (SHIFT_AUDIO - 1.0) * t_lin)
    };
    let x_a0: Vec<f32> = inp
        .noise_a
        .iter()
        .map(|&n| n * aud_sigma0 * AUDIO_SCALE)
        .collect();
    // Wait: let's evaluate step 0 through `default_guider().sample(..., &[sigma0, 0.0])`?
    // Even cleaner: `r.step0_vel_v` and `r.step0_vel_a` in `run_one_prompt` were captured directly
    // from `forward_step_velocity` at `step_idx == 0`! Calling `default_guider().sample` for 1 step
    // (`&[sigma0, 0.0]`) passes the exact same `x_primary, x_secondary, sigma` into `forward_step_velocity`!
    let _ = (x_v0, x_a0);
    let attn = AttentionConfig::default();
    let cond = H3Conditioning::default();
    let sc = StepCond {
        refined_bf16: &linux_refined_bf16,
        token_tags: &inp.tags,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
        cond: &cond,
        attn: &attn,
    };
    let geo = LatentGeometry {
        primary_channels: VIDEO_CHANNELS,
        vid_f: vid_t,
        vid_h: lat_h,
        vid_w: lat_w,
        secondary_channels: AUDIO_CHANNELS,
        secondary_spatial_per_t: 2,
        aud_t,
    };
    let mut ev = InstrumentedDitEval {
        model: dit,
        ctx,
        steady_start_step: 99,
        steady_non_resize_driver_calls: 0,
        peak_nonlocal_spill_bytes: 0,
        step_ms: Vec::new(),
        step0_vel: None,
    };
    let _ = default_guider().sample(
        &mut ev,
        &sc,
        None,
        &inp.noise_v,
        &inp.noise_a,
        &[sigma0, 0.0],
        &geo,
    )?;
    let (cand_vv, cand_va) = ev.step0_vel.unwrap();
    let (vv_cos, vv_max) = cosine_and_max_diff(&cand_vv, &r.step0_vel_v);
    let (va_cos, va_max) = cosine_and_max_diff(&cand_va, &r.step0_vel_a);

    let cand_aud = avae
        .decode_with_context(ctx, &r.audio_latent, aud_t)?
        .waveform;
    let (aw_cos, aw_max) = cosine_and_max_diff(&cand_aud, &r.audio_waveform);

    let cand_vid = vvae
        .decode_with_context(ctx, &r.video_latent, vid_t, lat_h, lat_w)?
        .frames;
    let (vf_cos, vf_max) = cosine_and_max_diff(&cand_vid, &r.video_frames);

    let min_cos = te_cos
        .min(ref_cos)
        .min(vv_cos)
        .min(va_cos)
        .min(aw_cos)
        .min(vf_cos);
    Ok(serde_json::json!({
        "te_hidden_cos": te_cos,
        "te_hidden_max_abs": te_max,
        "refiner_from_ref_te_cos": ref_cos,
        "refiner_from_ref_te_max_abs": ref_max,
        "dit_step0_video_vel_cos": vv_cos,
        "dit_step0_video_vel_max_abs": vv_max,
        "dit_step0_audio_vel_cos": va_cos,
        "dit_step0_audio_vel_max_abs": va_max,
        "audio_vae_from_ref_latent_cos": aw_cos,
        "audio_vae_from_ref_latent_max_abs": aw_max,
        "video_vae_from_ref_latent_cos": vf_cos,
        "video_vae_from_ref_latent_max_abs": vf_max,
        "min_cos": min_cos,
    }))
}

fn compare_chained_outputs(cand: &PromptOutputs, r: &PromptOutputs) -> serde_json::Value {
    let (te_cos, te_max) = cosine_and_max_diff(&cand.te_hidden, &r.te_hidden);
    let (ref_cos, ref_max) = cosine_and_max_diff(&cand.refined_f32, &r.refined_f32);
    let (vv_cos, vv_max) = cosine_and_max_diff(&cand.step0_vel_v, &r.step0_vel_v);
    let (va_cos, va_max) = cosine_and_max_diff(&cand.step0_vel_a, &r.step0_vel_a);
    let (vl_cos, vl_max) = cosine_and_max_diff(&cand.video_latent, &r.video_latent);
    let (al_cos, al_max) = cosine_and_max_diff(&cand.audio_latent, &r.audio_latent);
    let (aw_cos, aw_max) = cosine_and_max_diff(&cand.audio_waveform, &r.audio_waveform);
    let (vf_cos, vf_max) = cosine_and_max_diff(&cand.video_frames, &r.video_frames);
    serde_json::json!({
        "te_hidden_cos": te_cos,
        "te_hidden_max_abs": te_max,
        "refined_text_cos": ref_cos,
        "refined_text_max_abs": ref_max,
        "step0_video_vel_cos": vv_cos,
        "step0_video_vel_max_abs": vv_max,
        "step0_audio_vel_cos": va_cos,
        "step0_audio_vel_max_abs": va_max,
        "video_latent_cos": vl_cos,
        "video_latent_max_abs": vl_max,
        "audio_latent_cos": al_cos,
        "audio_latent_max_abs": al_max,
        "audio_waveform_cos": aw_cos,
        "audio_waveform_max_abs": aw_max,
        "video_frames_cos": vf_cos,
        "video_frames_max_abs": vf_max,
        "min_cos": te_cos.min(ref_cos).min(vv_cos).min(va_cos).min(vl_cos).min(al_cos).min(aw_cos).min(vf_cos),
    })
}

struct ExternalThief {
    child: std::process::Child,
}

impl ExternalThief {
    fn spawn(py: &str, script: &str, hold_bytes: usize) -> Result<(Self, String)> {
        let mut child = Command::new(py)
            .arg(script)
            .arg(hold_bytes.to_string())
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .with_context(|| format!("spawning external VRAM thief {py} {script} {hold_bytes}"))?;
        let stdout = child.stdout.take().context("taking thief stdout")?;
        let mut reader = BufReader::new(stdout);
        let mut line = String::new();
        reader.read_line(&mut line)?;
        if !line.trim_start().starts_with("READY") {
            let _ = child.kill();
            let _ = child.wait();
            bail!("external VRAM thief failed to report READY: {line:?}");
        }
        Ok((Self { child }, line.trim().to_string()))
    }

    fn release(mut self) {
        drop(self.child.stdin.take());
        let _ = self.child.wait();
        // Give Windows WDDM VidMm a brief beat to retire the exited process's page tables.
        std::thread::sleep(std::time::Duration::from_millis(250));
    }
}

fn run_export_ref(models_dir: &Path, ref_file: &Path, steps: usize) -> Result<()> {
    let ckpts = resolve_checkpoints(models_dir)?;
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;
    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let prompts = build_two_prompts(v_elems, a_elems);

    let be = CudaBackend::new_on_device(0, usize::MAX)?;
    let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
    let mut dit = MiniMaxH3Model::load(
        &be,
        &ckpts.dit,
        None,
        1.0,
        4096,
        256,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    dit.prehoist_sigmas(&sigmas)?;
    let avae = MiniMaxAudioVaeDecoder::load(&be, &ckpts.audio_vae)?;
    let vvae = MiniMaxVideoVaeDecoder::load(&be, &ckpts.video_vae)?;
    let mut ctx = ExecutionContext::new_lane(&be)?;

    let r0 = run_one_prompt(
        &be,
        &qwen,
        &dit,
        &avae,
        &vvae,
        &mut ctx,
        &prompts[0],
        &sigmas,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
    )?;
    let r1 = run_one_prompt(
        &be,
        &qwen,
        &dit,
        &avae,
        &vvae,
        &mut ctx,
        &prompts[1],
        &sigmas,
        vid_t,
        lat_h,
        lat_w,
        aud_t,
    )?;
    let bundle = ReferenceBundle {
        steps,
        prompts: [r0.outputs, r1.outputs],
    };
    save_reference_bundle(ref_file, &bundle)?;
    eprintln!(
        "Exported Linux 2-prompt 4-piece reference ({} steps) to {}",
        steps,
        ref_file.display()
    );
    Ok(())
}

fn run_suite(
    models_dir: &Path,
    ref_file: &Path,
    steps_override: Option<usize>,
    thief_py: Option<&str>,
    thief_script: Option<&str>,
) -> Result<serde_json::Value> {
    let ref_bundle = load_reference_bundle(ref_file)?;
    let steps = steps_override.unwrap_or(ref_bundle.steps);
    if steps != ref_bundle.steps {
        bail!(
            "steps mismatch: requested {} vs reference {}",
            steps,
            ref_bundle.steps
        );
    }
    let ckpts = resolve_checkpoints(models_dir)?;
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;
    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let prompts = build_two_prompts(v_elems, a_elems);

    let mut failures: Vec<String> = Vec::new();
    let mut tier_reports = Vec::new();
    let mut per_piece_linux_parity = serde_json::Value::Null;
    let mut whole_card_baseline: Option<[PromptOutputs; 2]> = None;

    // Part 1: 4-Piece Zero-PyTorch Native Workflow across whole_card, 15.0 GiB, 8.0 GiB, 3.1 GiB
    let tiers: [(&str, usize); 4] = [
        ("whole_card", usize::MAX),
        ("15.0_gib", 15 * GIB),
        ("8.0_gib", 8 * GIB),
        ("3.1_gib", (31 * GIB) / 10),
    ];

    for (tier_name, budget_bytes) in tiers {
        HostRamPool::global().reset_stats();
        let t_load = Instant::now();
        let be = CudaBackend::new_on_device(0, budget_bytes)?;
        let init_tel = be.memory_telemetry();
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit,
            None,
            1.0,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
            0,
        )?;
        dit.prehoist_sigmas(&sigmas)?;
        let avae = MiniMaxAudioVaeDecoder::load(&be, &ckpts.audio_vae)?;
        let vvae = MiniMaxVideoVaeDecoder::load(&be, &ckpts.video_vae)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let load_s = t_load.elapsed().as_secs_f64();

        if tier_name == "whole_card" {
            let pp0 = eval_isolated_per_piece_parity(
                &qwen,
                &dit,
                &avae,
                &vvae,
                &mut ctx,
                &prompts[0],
                &ref_bundle.prompts[0],
                sigmas[0],
                vid_t,
                lat_h,
                lat_w,
                aud_t,
            )?;
            let pp1 = eval_isolated_per_piece_parity(
                &qwen,
                &dit,
                &avae,
                &vvae,
                &mut ctx,
                &prompts[1],
                &ref_bundle.prompts[1],
                sigmas[0],
                vid_t,
                lat_h,
                lat_w,
                aud_t,
            )?;
            let pp_min0 = pp0["min_cos"].as_f64().unwrap_or(0.0);
            let pp_min1 = pp1["min_cos"].as_f64().unwrap_or(0.0);
            eprintln!(
                "[per-piece vs Linux ref] prompt0 min_cos={pp_min0:.6} | prompt1 min_cos={pp_min1:.6}"
            );
            if pp_min0 < 0.9995 {
                failures.push(format!(
                    "isolated per-piece vs Linux ref prompt0: min_cos = {pp_min0:.6} < 0.9995 ({pp0})"
                ));
            }
            if pp_min1 < 0.9995 {
                failures.push(format!(
                    "isolated per-piece vs Linux ref prompt1: min_cos = {pp_min1:.6} < 0.9995 ({pp1})"
                ));
            }
            per_piece_linux_parity = serde_json::json!({
                "prompt0": pp0,
                "prompt1": pp1,
            });
            HostRamPool::global().reset_stats();
        }

        let p0 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[0],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;
        let p1 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[1],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;

        if whole_card_baseline.is_none() {
            whole_card_baseline = Some([p0.outputs.clone(), p1.outputs.clone()]);
        }
        let wc_base = whole_card_baseline.as_ref().unwrap();

        let same_gpu_cmp0 = compare_chained_outputs(&p0.outputs, &wc_base[0]);
        let same_gpu_cmp1 = compare_chained_outputs(&p1.outputs, &wc_base[1]);
        let same_min0 = same_gpu_cmp0["min_cos"].as_f64().unwrap_or(0.0);
        let same_min1 = same_gpu_cmp1["min_cos"].as_f64().unwrap_or(0.0);

        let linux_chained_cmp0 = compare_chained_outputs(&p0.outputs, &ref_bundle.prompts[0]);
        let linux_chained_cmp1 = compare_chained_outputs(&p1.outputs, &ref_bundle.prompts[1]);

        let end_snap = snapshot_stage(&be, "tier_end");
        let peak_spill = p0
            .peak_nonlocal_spill_bytes
            .max(p1.peak_nonlocal_spill_bytes)
            .max(end_snap.nonlocal_spill_bytes);

        if peak_spill != 0 {
            failures.push(format!(
                "tier {tier_name}: peak_nonlocal_spill_bytes = {peak_spill} != 0"
            ));
        }
        if end_snap.refused != 0 {
            failures.push(format!(
                "tier {tier_name}: pool refused = {} != 0",
                end_snap.refused
            ));
        }
        if end_snap.unclassified_bytes != 0 {
            failures.push(format!(
                "tier {tier_name}: unclassified_bytes = {} != 0",
                end_snap.unclassified_bytes
            ));
        }
        if end_snap.kernel_fallback_bytes != 0 {
            failures.push(format!(
                "tier {tier_name}: kernel_fallback_bytes = {} != 0",
                end_snap.kernel_fallback_bytes
            ));
        }
        if p1.dit_steady_driver_calls_delta != 0 {
            failures.push(format!(
                "tier {tier_name}: prompt1 dit_steady_driver_calls_delta = {} != 0",
                p1.dit_steady_driver_calls_delta
            ));
        }
        if same_min0 < 0.9995 {
            failures.push(format!(
                "tier {tier_name}: prompt0 streaming_vs_whole_card min_cos = {same_min0:.6} < 0.9995"
            ));
        }
        if same_min1 < 0.9995 {
            failures.push(format!(
                "tier {tier_name}: prompt1 streaming_vs_whole_card min_cos = {same_min1:.6} < 0.9995"
            ));
        }

        eprintln!(
            "[tier {tier_name}] load={load_s:.2}s | p0={:.2}s (vs_wc_cos={same_min0:.6}) | p1={:.2}s (dit_step={:.1}ms, vs_wc_cos={same_min1:.6}) | spill={peak_spill}B | refused={} | steady_drv_delta={} | host_evicted={:.2}GiB",
            p0.total_ms / 1e3,
            p1.total_ms / 1e3,
            p1.dit_steady_step_median_ms,
            end_snap.refused,
            p1.dit_steady_driver_calls_delta,
            end_snap.tier2_evicted_bytes as f64 / (GIB as f64),
        );

        tier_reports.push(serde_json::json!({
            "tier": tier_name,
            "requested_budget_bytes": if budget_bytes == usize::MAX { 0 } else { budget_bytes },
            "effective_budget_bytes": be.vram_budget_bytes(),
            "wddm_mode": init_tel.wddm_mode.as_str(),
            "load_seconds": load_s,
            "peak_nonlocal_spill_bytes": peak_spill,
            "prompt0": {
                "total_ms": p0.total_ms,
                "te_ms": p0.te_ms,
                "dit_total_ms": p0.dit_total_ms,
                "dit_steady_step_median_ms": p0.dit_steady_step_median_ms,
                "audio_vae_ms": p0.audio_vae_ms,
                "video_vae_ms": p0.video_vae_ms,
                "dit_resident_blocks": p0.dit_resident_blocks_after,
                "dit_steady_driver_calls_delta": p0.dit_steady_driver_calls_delta,
                "streaming_invariance_vs_whole_card": same_gpu_cmp0,
                "chained_trajectory_vs_linux_blackwell_info": linux_chained_cmp0,
                "stage_snapshots": p0.snapshots,
            },
            "prompt1": {
                "total_ms": p1.total_ms,
                "te_ms": p1.te_ms,
                "dit_total_ms": p1.dit_total_ms,
                "dit_steady_step_median_ms": p1.dit_steady_step_median_ms,
                "audio_vae_ms": p1.audio_vae_ms,
                "video_vae_ms": p1.video_vae_ms,
                "dit_resident_blocks": p1.dit_resident_blocks_after,
                "dit_steady_driver_calls_delta": p1.dit_steady_driver_calls_delta,
                "streaming_invariance_vs_whole_card": same_gpu_cmp1,
                "chained_trajectory_vs_linux_blackwell_info": linux_chained_cmp1,
                "stage_snapshots": p1.snapshots,
            },
            "end_snapshot": end_snap,
        }));
    }

    let wc_base = whole_card_baseline.as_ref().unwrap();

    // Part 2: Active Windows RDP / Display Cushion (256 MiB) + Large External WDDM Budget
    // Contraction (~12+ GiB external reservation) + Elastic Re-Promotion Test
    let mut contraction_report = serde_json::Value::Null;
    if let (Some(py), Some(script)) = (thief_py, thief_script) {
        HostRamPool::global().reset_stats();
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit,
            None,
            1.0,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
            0,
        )?;
        dit.prehoist_sigmas(&sigmas)?;
        let avae = MiniMaxAudioVaeDecoder::load(&be, &ckpts.audio_vae)?;
        let vvae = MiniMaxVideoVaeDecoder::load(&be, &ckpts.video_vae)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;

        // Warm baseline prompt 0 at whole_card
        let base_p0 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[0],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;
        let base_dit_res = base_p0.dit_resident_blocks_after;

        // 2a. 256 MiB RDP connect / DWM display buffer spike (fits inside 384 MiB WDDM headroom)
        let rdp_spike_bytes = 256 * MIB;
        let (thief_rdp, rdp_ready) = ExternalThief::spawn(py, script, rdp_spike_bytes)?;
        let idle_rdp_spill = be.memory_telemetry().nonlocal_spill_bytes;
        let rdp_p1 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[1],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;
        thief_rdp.release();
        let rdp_cmp = compare_chained_outputs(&rdp_p1.outputs, &wc_base[1]);
        let rdp_min_cos = rdp_cmp["min_cos"].as_f64().unwrap_or(0.0);
        if idle_rdp_spill != 0 || rdp_p1.peak_nonlocal_spill_bytes != 0 {
            failures.push(format!(
                "rdp_256mib_spike: nonlocal_spill idle={} active={} (expected 0)",
                idle_rdp_spill, rdp_p1.peak_nonlocal_spill_bytes
            ));
        }
        if rdp_min_cos < 0.9995 {
            failures.push(format!(
                "rdp_256mib_spike: vs_whole_card min_cos = {rdp_min_cos:.6} < 0.9995"
            ));
        }

        // 2b. Massive External WDDM Budget Contraction: leave ~10.0 GiB on card so 19.5 GiB DiT
        // and 25.3 GiB TE MUST dynamically demote their resident prefixes into VmmRing streaming
        // without spilling into NonLocal shared memory during execution.
        let card_budget = be
            .memory_telemetry()
            .local_budget_bytes
            .max(be.vram_budget_bytes());
        let heavy_theft_bytes = card_budget.saturating_sub(10 * GIB).max(8 * GIB);
        let (thief_heavy, heavy_ready) = ExternalThief::spawn(py, script, heavy_theft_bytes)?;
        let idle_while_thief_faulted_nonlocal_bytes = be.memory_telemetry().nonlocal_spill_bytes;
        let heavy_p1 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[1],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;
        let demoted_dit_res = heavy_p1.dit_resident_blocks_after;
        thief_heavy.release();

        let heavy_cmp = compare_chained_outputs(&heavy_p1.outputs, &wc_base[1]);
        let heavy_min_cos = heavy_cmp["min_cos"].as_f64().unwrap_or(0.0);
        if heavy_p1.peak_nonlocal_spill_bytes != 0 {
            failures.push(format!(
                "heavy_contraction: active_peak_nonlocal_spill_bytes = {} != 0",
                heavy_p1.peak_nonlocal_spill_bytes
            ));
        }
        if demoted_dit_res >= base_dit_res {
            failures.push(format!(
                "heavy_contraction: expected DiT resident demotion ({demoted_dit_res} >= {base_dit_res})"
            ));
        }
        if heavy_min_cos < 0.9995 {
            failures.push(format!(
                "heavy_contraction: vs_whole_card min_cos = {heavy_min_cos:.6} < 0.9995"
            ));
        }

        // 2c. Elastic Re-Promotion after external VRAM pressure ends
        let recov_p1 = run_one_prompt(
            &be,
            &qwen,
            &dit,
            &avae,
            &vvae,
            &mut ctx,
            &prompts[1],
            &sigmas,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
        )?;
        let recovered_dit_res = recov_p1.dit_resident_blocks_after;
        let recov_cmp = compare_chained_outputs(&recov_p1.outputs, &wc_base[1]);
        let recov_min_cos = recov_cmp["min_cos"].as_f64().unwrap_or(0.0);
        let end_c_snap = snapshot_stage(&be, "contraction_end");

        if recov_p1.peak_nonlocal_spill_bytes != 0 {
            failures.push(format!(
                "elastic_recovery: peak_nonlocal_spill_bytes = {} != 0",
                recov_p1.peak_nonlocal_spill_bytes
            ));
        }
        if recovered_dit_res <= demoted_dit_res {
            failures.push(format!(
                "elastic_recovery: expected DiT re-promotion ({recovered_dit_res} <= {demoted_dit_res})"
            ));
        }
        if end_c_snap.refused != 0 {
            failures.push(format!(
                "contraction_suite: pool refused = {} != 0",
                end_c_snap.refused
            ));
        }
        if recov_min_cos < 0.9995 {
            failures.push(format!(
                "elastic_recovery: vs_whole_card min_cos = {recov_min_cos:.6} < 0.9995"
            ));
        }

        eprintln!(
            "[contraction] base_res={base_dit_res} -> demoted_res={demoted_dit_res} (theft={:.2}GiB, active_spill={}B, vs_wc_cos={heavy_min_cos:.6}) -> recovered_res={recovered_dit_res} (vs_wc_cos={recov_min_cos:.6}, refused={})",
            heavy_theft_bytes as f64 / (GIB as f64),
            heavy_p1.peak_nonlocal_spill_bytes,
            end_c_snap.refused,
        );

        contraction_report = serde_json::json!({
            "baseline_dit_resident_blocks": base_dit_res,
            "rdp_256mib_spike": {
                "spike_bytes": rdp_spike_bytes,
                "thief_ready": rdp_ready,
                "idle_nonlocal_spill_bytes": idle_rdp_spill,
                "active_peak_nonlocal_spill_bytes": rdp_p1.peak_nonlocal_spill_bytes,
                "total_ms": rdp_p1.total_ms,
                "dit_steady_step_median_ms": rdp_p1.dit_steady_step_median_ms,
                "streaming_invariance_vs_whole_card": rdp_cmp,
            },
            "heavy_external_vram_contraction": {
                "theft_bytes": heavy_theft_bytes,
                "thief_ready": heavy_ready,
                "idle_while_thief_faulted_nonlocal_bytes": idle_while_thief_faulted_nonlocal_bytes,
                "active_peak_nonlocal_spill_bytes": heavy_p1.peak_nonlocal_spill_bytes,
                "demoted_dit_resident_blocks": demoted_dit_res,
                "total_ms": heavy_p1.total_ms,
                "dit_steady_step_median_ms": heavy_p1.dit_steady_step_median_ms,
                "streaming_invariance_vs_whole_card": heavy_cmp,
                "stage_snapshots": heavy_p1.snapshots,
            },
            "elastic_recovery": {
                "recovered_dit_resident_blocks": recovered_dit_res,
                "active_peak_nonlocal_spill_bytes": recov_p1.peak_nonlocal_spill_bytes,
                "total_ms": recov_p1.total_ms,
                "dit_steady_step_median_ms": recov_p1.dit_steady_step_median_ms,
                "streaming_invariance_vs_whole_card": recov_cmp,
            },
            "end_snapshot": end_c_snap,
        });
    }

    Ok(serde_json::json!({
        "passed": failures.is_empty(),
        "failures": failures,
        "session_info": query_session_info(),
        "steps": steps,
        "isolated_per_piece_parity_vs_linux_ref": per_piece_linux_parity,
        "tiers": tier_reports,
        "rdp_and_wddm_contraction": contraction_report,
    }))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut mode = String::new();
    let mut models_dir = PathBuf::new();
    let mut ref_file = PathBuf::new();
    let mut steps: Option<usize> = None;
    let mut thief_py: Option<String> = None;
    let mut thief_script: Option<String> = None;
    let mut out_json: Option<PathBuf> = None;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args[i].clone();
            }
            "--models-dir" => {
                i += 1;
                models_dir = PathBuf::from(&args[i]);
            }
            "--ref-file" => {
                i += 1;
                ref_file = PathBuf::from(&args[i]);
            }
            "--steps" => {
                i += 1;
                steps = Some(args[i].parse()?);
            }
            "--thief-python" => {
                i += 1;
                thief_py = Some(args[i].clone());
            }
            "--thief-script" => {
                i += 1;
                thief_script = Some(args[i].clone());
            }
            "--out" => {
                i += 1;
                out_json = Some(PathBuf::from(&args[i]));
            }
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }

    match mode.as_str() {
        "export-ref" => {
            if models_dir.as_os_str().is_empty() || ref_file.as_os_str().is_empty() {
                bail!("--mode export-ref requires --models-dir and --ref-file");
            }
            run_export_ref(&models_dir, &ref_file, steps.unwrap_or(8))
        }
        "run-suite" => {
            if models_dir.as_os_str().is_empty() || ref_file.as_os_str().is_empty() {
                bail!("--mode run-suite requires --models-dir and --ref-file");
            }
            let rep = run_suite(
                &models_dir,
                &ref_file,
                steps,
                thief_py.as_deref(),
                thief_script.as_deref(),
            )?;
            let txt = serde_json::to_string_pretty(&rep)? + "\n";
            if let Some(p) = out_json {
                if let Some(parent) = p.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                std::fs::write(&p, &txt)?;
            } else {
                print!("{txt}");
            }
            if !rep["passed"].as_bool().unwrap_or(false) {
                bail!("windows_e2e_minimax_h3_gate failed: {:?}", rep["failures"]);
            }
            Ok(())
        }
        _ => bail!("Expected --mode export-ref or --mode run-suite"),
    }
}
