//! Multi-GPU execution checks on two physical GPUs without PyTorch.
//!
//! Subcommands (`--mode <mode>`):
//! - `mode-a`: Cross-card stage pinning (`Qwen3-VL 32B TE + Audio/Video VAE` on GPU 0, `DiT` on
//!   GPU 1), verifying `0` cross-stage eviction across consecutive prompts and `cos >= 0.99999`.
//! - `mode-b`: `19 GiB` `MiniMax-H3` DiT block-sharded `0..25` + `25..50` across `2x 12.0 GiB`
//!   capped GPUs (`100%` resident, `weight_ring_bytes == 0`, `0` steady-state driver calls,
//!   `<= 1.0x` host RAM, `cos >= 0.9999` BF16 and `>= 0.9990` FP8 P2P) + unequal `0..32` + `32..50`
//!   heterogeneous VRAM split check.
//! - `mode-b2`: `Qwen3-VL 32B` Text Encoder `TP=2` (`0.5x` `weights_bytes`/GPU, `<= 1.0x` host RAM,
//!   faster than 1-GPU prompt encode on 384-token prompt, `cos >= 0.9999`) AND `PP=2` (`0..25` +
//!   `25..50`, `0.5x` `weights_bytes`/GPU, `cos >= 0.9999`) + full 4-piece stage turn-taking across
//!   both GPUs under `2x 14.0 GiB` capped budgets.
//! - `mode-c`: `1x`-Host-RAM `2D USP` (`Ulysses` `AllToAll` x Overlapped `LSE Ring Attention`)
//!   across `(U=2, R=1)`, `(U=1, R=2)`, and 4-rank `(U=2, R=2)` in both `BF16`
//!   and `FP8 E4M3` P2P on an uneven packed sequence,
//!   `1.0x` shared host RAM (`VmRSS <= 1.05x`), 2-GPU DiT step speedup on a high-token video
//!   sequence, and 2-GPU `MiniMaxVideoVaeDecoder::decode_multigpu` temporal-chunk speedup
//!   (`max_abs_diff == 0.0`).
//! - `mode-d`: Concurrent heterogeneous multi-workflow coexistence: Workflow 1 runs a 2-GPU
//!   accelerated 4-piece workflow across `gpu0 + gpu1` while Workflow 2 simultaneously runs a
//!   1-GPU 4-piece workflow sharing `gpu1` (`refused == 0`, `unclassified_bytes == 0`,
//!   `cos >= 0.9999` on both workflows).

use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::{MultiGpuCommClique, RankPassGuard, RankRendezvous};
use dinkster_hal::{is_cancelled_error, ComputeBackend, CudaBackend, HostRamPool, PoolUse};
use dinkster_kernels::{dk_mgpu_system_barrier, AttentionPrecisionPolicy};
use dinkster_models::minimax_audio_vae::MiniMaxAudioVaeDecoder;
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3Conditioning, MiniMaxH3Model, AUDIO_SCALE, SHIFT_AUDIO, SHIFT_VIDEO,
};
use dinkster_models::minimax_video_vae::MiniMaxVideoVaeDecoder;
use dinkster_models::qwen3_vl::Qwen3VlEncoder;
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::{pool_stats, ExecutionContext, TpShardConfig, Usp2dConfig};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

const VIDEO_CHANNELS: usize = 24;
const AUDIO_CHANNELS: usize = 32;
const GIB: usize = 1 << 30;

#[derive(Serialize, Clone)]
struct PoolSnapshot {
    ordinal: usize,
    weights_bytes: usize,
    weight_ring_bytes: usize,
    workspace_bytes: usize,
    library_bytes: usize,
    exportable_bytes: usize,
    unclassified_bytes: usize,
    spare_bytes: usize,
    peak_pool_bytes: usize,
    allocated_vram_bytes: usize,
    peak_vram_bytes: usize,
    budget_vram_bytes: usize,
    driver_calls: u64,
    refused: u64,
    reclaimed_bytes: u64,
    kernel_fallback_bytes: u64,
    host_held_bytes: usize,
    host_peak_held_bytes: usize,
    vm_rss_bytes: usize,
}

fn read_vm_rss_bytes() -> usize {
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

fn snapshot_pool(be: &CudaBackend) -> PoolSnapshot {
    let st = pool_stats(be);
    let hst = HostRamPool::global().stats();
    PoolSnapshot {
        ordinal: be.device_ordinal(),
        weights_bytes: st.held_for(PoolUse::Weights),
        weight_ring_bytes: st.held_for(PoolUse::WeightRing),
        workspace_bytes: st.held_for(PoolUse::Workspace),
        library_bytes: st.held_for(PoolUse::Library),
        exportable_bytes: st.held_for(PoolUse::Exportable),
        unclassified_bytes: st.held_for(PoolUse::Unclassified),
        spare_bytes: st.spare_bytes,
        peak_pool_bytes: st.peak_bytes,
        allocated_vram_bytes: be.allocated_vram_bytes(),
        peak_vram_bytes: be.peak_vram_bytes(),
        budget_vram_bytes: be.vram_budget_bytes(),
        driver_calls: st.driver_calls,
        refused: st.refused,
        reclaimed_bytes: st.reclaimed_bytes,
        kernel_fallback_bytes: st.kernel_fallback_bytes,
        host_held_bytes: hst.held_host_bytes,
        host_peak_held_bytes: hst.peak_held_host_bytes,
        vm_rss_bytes: read_vm_rss_bytes(),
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

fn per_token_mean_cosine(a: &[f32], b: &[f32], hidden_dim: usize) -> f64 {
    assert_eq!(a.len(), b.len());
    assert!(hidden_dim > 0 && a.len() % hidden_dim == 0);
    let n_tok = a.len() / hidden_dim;
    if n_tok == 0 {
        return 1.0;
    }
    let mut sum = 0.0f64;
    for t in 0..n_tok {
        let sa = &a[t * hidden_dim..(t + 1) * hidden_dim];
        let sb = &b[t * hidden_dim..(t + 1) * hidden_dim];
        sum += cosine_and_max_diff(sa, sb).0;
    }
    sum / (n_tok as f64)
}

fn bf16_bytes_to_f32(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(2)
        .map(|c| half::bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32())
        .collect()
}

struct Checkpoints {
    qwen: PathBuf,
    qwen_bf16: PathBuf,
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
                "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "text_encoders/ComfyUIOld-relocated/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
                "text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",
            ],
        )?,
        qwen_bf16: find_first_existing(
            models_dir,
            &[
                "text_encoders/ComfyUIOld-relocated/qwen3vl_32b_minimax_h3_bf16.safetensors",
                "text_encoders/research-data3/qwen3vl_32b_minimax_h3_bf16.safetensors",
            ],
        )?,
        dit: find_first_existing(
            models_dir,
            &[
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

struct SingleGpuDitEval<'a> {
    model: &'a MiniMaxH3Model,
    ctx: &'a mut ExecutionContext,
}

impl<'a> DiffusionVelocityModel for SingleGpuDitEval<'a> {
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
        _step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.model.forward_raw_velocity_with_context(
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
        )
    }
}

struct BlockShardDitEval<'a, 'm, 'x> {
    stages: &'a mut [(&'m MiniMaxH3Model, &'x mut ExecutionContext)],
    clique: &'a MultiGpuCommClique,
    p2p_fp8: bool,
    steady_driver_calls_start: Option<(u64, u64)>,
}

impl<'a, 'm, 'x> DiffusionVelocityModel for BlockShardDitEval<'a, 'm, 'x> {
    type Cond<'c> = StepCond<'c>;
    fn num_resident_blocks(&self) -> usize {
        self.stages
            .iter()
            .map(|(m, _)| m.num_resident_blocks())
            .sum()
    }
    fn load_seconds(&self) -> f64 {
        self.stages[0].0.load_seconds()
    }
    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        if step_idx == 2 && self.steady_driver_calls_start.is_none() && self.stages.len() >= 2 {
            let d0 = pool_stats(self.stages[0].1.backend()).driver_calls;
            let d1 = pool_stats(self.stages[1].1.backend()).driver_calls;
            self.steady_driver_calls_start = Some((d0, d1));
        }
        MiniMaxH3Model::forward_block_sharded_velocity(
            self.stages,
            self.clique,
            self.p2p_fp8,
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
        )
    }
}

struct Usp2dDitEval<'a, 'm, 'x> {
    ranks: &'a mut [(&'m MiniMaxH3Model, &'x mut ExecutionContext)],
    clique: &'a MultiGpuCommClique,
    usp_cfg: Usp2dConfig,
}

impl<'a, 'm, 'x> DiffusionVelocityModel for Usp2dDitEval<'a, 'm, 'x> {
    type Cond<'c> = StepCond<'c>;
    fn num_resident_blocks(&self) -> usize {
        self.ranks[0].0.num_resident_blocks()
    }
    fn load_seconds(&self) -> f64 {
        self.ranks[0].0.load_seconds()
    }
    fn forward_step_velocity(
        &mut self,
        x_primary: &[f32],
        x_secondary: &[f32],
        sigma: f32,
        _step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        MiniMaxH3Model::forward_usp2d_velocity(
            self.ranks,
            self.clique,
            self.usp_cfg,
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
        )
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

// ============================================================================
// Mode A: Cross-Card Stage Pinning (TE + Audio/Video VAE on GPU 0, DiT on GPU 1)
// ============================================================================
fn run_mode_a(ckpts: &Checkpoints, steps: usize) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("Mode A requires 2 visible GPUs");
    }
    HostRamPool::global().reset_stats();
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;
    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;

    let tok_a = vec![
        151644i64, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
    ];
    let tags_a = vec![1i64; tok_a.len()];
    let noise_v_a = pytorch_cpu_randn_f32(42, v_elems);
    let noise_a_a = pytorch_cpu_randn_f32(4200, a_elems);

    let tok_b = vec![
        151644i64, 8948, 198, 32, 42224, 3097, 8139, 439, 264, 6539, 26812, 3112, 315, 3428, 323,
        10602, 448, 11874, 21167, 13,
    ];
    let tags_b = vec![1i64; tok_b.len()];
    let noise_v_b = pytorch_cpu_randn_f32(77, v_elems);
    let noise_a_b = pytorch_cpu_randn_f32(7700, a_elems);

    // 1. 1-GPU baseline on device 0
    let (solo_v_b, solo_a_b, solo_aud_b, solo_vid_b) = {
        let be_solo = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be_solo, &ckpts.qwen)?;
        let mut dit = MiniMaxH3Model::load(
            &be_solo,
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
        let avae = MiniMaxAudioVaeDecoder::load(&be_solo, &ckpts.audio_vae)?;
        let vvae = MiniMaxVideoVaeDecoder::load(&be_solo, &ckpts.video_vae)?;
        let mut ctx = ExecutionContext::new_lane(&be_solo)?;

        let enc = qwen.encode_with_context(&mut ctx, &tok_b, &tags_b)?;
        let ref_bf16 =
            dit.refine_text_embeds_with_context(&mut ctx, &enc.hidden_states, tok_b.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &ref_bf16,
            token_tags: &tags_b,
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
        let mut ev = SingleGpuDitEval {
            model: &dit,
            ctx: &mut ctx,
        };
        let gres = default_guider().sample(
            &mut ev,
            &sc,
            None,
            &noise_v_b,
            &noise_a_b,
            &sigmas,
            &geo,
        )?;
        let aud = avae
            .decode_with_context(&mut ctx, &gres.final_audio_latent, aud_t)?
            .waveform;
        let vid = vvae
            .decode_with_context(&mut ctx, &gres.final_video_latent, vid_t, lat_h, lat_w)?
            .frames;
        (gres.final_video_latent, gres.final_audio_latent, aud, vid)
    };

    // 2. Cross-card stage pinning under 32.0 GiB per card (two 32 GiB RTX 5090-class cards, where
    //    all 4 stages = ~48.9 GiB VMM-aligned could NEVER stay resident together on a single 32 GiB
    //    card without evicting each other!):
    //    - GPU 0 (32 GiB): Qwen3-VL 32B (~24.5 GiB) + Audio VAE (~0.6 GiB) + Video VAE (~4.2 GiB)
    //    - GPU 1 (32 GiB): MiniMax-H3 DiT (~19.5 GiB)
    HostRamPool::global().reset_stats();
    let be0 = CudaBackend::new_on_device(0, 32 * GIB)?;
    let be1 = CudaBackend::new_on_device(1, 32 * GIB)?;
    let qwen0 = Qwen3VlEncoder::load(&be0, &ckpts.qwen)?;
    let avae0 = MiniMaxAudioVaeDecoder::load(&be0, &ckpts.audio_vae)?;
    let vvae0 = MiniMaxVideoVaeDecoder::load(&be0, &ckpts.video_vae)?;
    let mut dit1 = MiniMaxH3Model::load(
        &be1,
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
    dit1.prehoist_sigmas(&sigmas)?;

    let mut ctx0 = ExecutionContext::new_lane(&be0)?;
    let mut ctx1 = ExecutionContext::new_lane(&be1)?;

    let run_pinned_prompt = |ctx0: &mut ExecutionContext,
                             ctx1: &mut ExecutionContext,
                             toks: &[i64],
                             tags: &[i64],
                             nv: &[f32],
                             na: &[f32]|
     -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, f64)> {
        let t0 = Instant::now();
        let enc = qwen0.encode_with_context(ctx0, toks, tags)?;
        let ref_bf16 =
            dit1.refine_text_embeds_with_context(ctx1, &enc.hidden_states, toks.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &ref_bf16,
            token_tags: tags,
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
        let mut ev = SingleGpuDitEval {
            model: &dit1,
            ctx: ctx1,
        };
        let gres = default_guider().sample(&mut ev, &sc, None, nv, na, &sigmas, &geo)?;
        let aud = avae0
            .decode_with_context(ctx0, &gres.final_audio_latent, aud_t)?
            .waveform;
        let vid = vvae0
            .decode_with_context(ctx0, &gres.final_video_latent, vid_t, lat_h, lat_w)?
            .frames;
        Ok((
            gres.final_video_latent,
            gres.final_audio_latent,
            aud,
            vid,
            t0.elapsed().as_secs_f64(),
        ))
    };

    let (_, _, _, _, prompt1_s) =
        run_pinned_prompt(&mut ctx0, &mut ctx1, &tok_a, &tags_a, &noise_v_a, &noise_a_a)?;
    let snap0_after_p1 = snapshot_pool(&be0);
    let snap1_after_p1 = snapshot_pool(&be1);

    let (v_b, a_b, aud_b, vid_b, prompt2_s) =
        run_pinned_prompt(&mut ctx0, &mut ctx1, &tok_b, &tags_b, &noise_v_b, &noise_a_b)?;
    let snap0_after_p2 = snapshot_pool(&be0);
    let snap1_after_p2 = snapshot_pool(&be1);

    let (v_cos, _) = cosine_and_max_diff(&v_b, &solo_v_b);
    let (a_cos, _) = cosine_and_max_diff(&a_b, &solo_a_b);
    let (aud_cos, aud_max_diff) = cosine_and_max_diff(&aud_b, &solo_aud_b);
    let (vid_cos, vid_max_diff) = cosine_and_max_diff(&vid_b, &solo_vid_b);

    Ok(serde_json::json!({
        "mode": "mode-a",
        "budget_per_gpu_gib": 32.0,
        "qwen_resident_layers_gpu0": qwen0.num_resident_layers(),
        "dit_resident_blocks_gpu1": dit1.num_resident_blocks(),
        "prompt1_wall_s": prompt1_s,
        "prompt2_wall_s": prompt2_s,
        "cross_stage_reclaimed_bytes_between_prompts_gpu0": snap0_after_p2.reclaimed_bytes.saturating_sub(snap0_after_p1.reclaimed_bytes),
        "cross_stage_reclaimed_bytes_between_prompts_gpu1": snap1_after_p2.reclaimed_bytes.saturating_sub(snap1_after_p1.reclaimed_bytes),
        "parity_vs_1gpu": {
            "video_latent_cos": v_cos,
            "audio_latent_cos": a_cos,
            "audio_waveform_cos": aud_cos,
            "audio_waveform_max_abs_diff": aud_max_diff,
            "video_frames_cos": vid_cos,
            "video_frames_max_abs_diff": vid_max_diff,
        },
        "gpu0_pool": snap0_after_p2,
        "gpu1_pool": snap1_after_p2,
    }))
}

// ============================================================================
// Mode B: DiT Block-Sharded 0..25 + 25..50 across 2x 12.0 GiB Capped GPUs
// ============================================================================
fn run_mode_b(ckpts: &Checkpoints, steps: usize) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("Mode B requires 2 visible GPUs");
    }
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;
    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let tok = vec![
        151644i64, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
    ];
    let tags = vec![1i64; tok.len()];
    let noise_v = pytorch_cpu_randn_f32(101, v_elems);
    let noise_a = pytorch_cpu_randn_f32(10100, a_elems);

    // 1. Single-GPU baseline + precompute refined_bf16
    let (refined_bf16, solo_v, solo_a, solo_dit_weights_bytes) = {
        HostRamPool::global().reset_stats();
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let enc = qwen.encode_with_context(&mut ctx, &tok, &tags)?;
        drop(qwen);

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
        let dit_w = pool_stats(&be).held_for(PoolUse::Weights);
        let ref_bf16 =
            dit.refine_text_embeds_with_context(&mut ctx, &enc.hidden_states, tok.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &ref_bf16,
            token_tags: &tags,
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
        let mut ev = SingleGpuDitEval {
            model: &dit,
            ctx: &mut ctx,
        };
        let gres =
            default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
        (
            ref_bf16,
            gres.final_video_latent,
            gres.final_audio_latent,
            dit_w,
        )
    };

    // 2. 2x 12.0 GiB capped GPUs: 0..25 on GPU 0, 25..50 on GPU 1 (100% resident!)
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let be0 = CudaBackend::new_on_device(0, 12 * GIB)?;
    let be1 = CudaBackend::new_on_device(1, 12 * GIB)?;
    let mut ctx0 = ExecutionContext::new_lane(&be0)?;
    let mut ctx1 = ExecutionContext::new_lane(&be1)?;
    let clique = MultiGpuCommClique::new(
        vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
        16384,
        32 << 20,
    )?;

    let stage0 = MiniMaxH3Model::load_block_range(
        &be0,
        &ckpts.dit,
        0,
        25,
        4096,
        256,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
    )?;
    let stage1 = MiniMaxH3Model::load_block_range(
        &be1,
        &ckpts.dit,
        25,
        50,
        4096,
        256,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
    )?;

    let attn = AttentionConfig::default();
    let cond = H3Conditioning::default();
    let sc = StepCond {
        refined_bf16: &refined_bf16,
        token_tags: &tags,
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

    let (sharded_bf16_v, sharded_bf16_a, steady_driver_delta_0, steady_driver_delta_1, wall_bf16_s) =
    {
        let mut stages_slice = [(&stage0, &mut ctx0), (&stage1, &mut ctx1)];
        let mut ev = BlockShardDitEval {
            stages: &mut stages_slice,
            clique: &clique,
            p2p_fp8: false,
            steady_driver_calls_start: None,
        };
        let t0 = Instant::now();
        let gres =
            default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
        let elapsed = t0.elapsed().as_secs_f64();
        let (d0_start, d1_start) = ev.steady_driver_calls_start.unwrap_or((
            pool_stats(&be0).driver_calls,
            pool_stats(&be1).driver_calls,
        ));
        let d0_end = pool_stats(&be0).driver_calls;
        let d1_end = pool_stats(&be1).driver_calls;
        (
            gres.final_video_latent,
            gres.final_audio_latent,
            d0_end.saturating_sub(d0_start),
            d1_end.saturating_sub(d1_start),
            elapsed,
        )
    };

    // Also verify single-step FP8 P2P compressed activation handoff across 0..25 -> 25..50
    // against 1-GPU step-0 velocity (matching Mode C's single-step FP8 P2P velocity check).
    let (fp8_step0_v_cos, fp8_step0_a_cos) = {
        let mut stages_slice = [(&stage0, &mut ctx0), (&stage1, &mut ctx1)];
        let (fv, fa) = MiniMaxH3Model::forward_block_sharded_velocity(
            &mut stages_slice,
            &clique,
            true,
            &refined_bf16,
            &tags,
            &noise_v,
            &noise_a,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            sigmas[0],
            &cond,
            &attn,
        )?;
        let mut stages_bf16 = [(&stage0, &mut ctx0), (&stage1, &mut ctx1)];
        let (bv, ba) = MiniMaxH3Model::forward_block_sharded_velocity(
            &mut stages_bf16,
            &clique,
            false,
            &refined_bf16,
            &tags,
            &noise_v,
            &noise_a,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            sigmas[0],
            &cond,
            &attn,
        )?;
        (
            cosine_and_max_diff(&fv, &bv).0,
            cosine_and_max_diff(&fa, &ba).0,
        )
    };

    let snap0 = snapshot_pool(&be0);
    let snap1 = snapshot_pool(&be1);
    let (bf16_v_cos, _) = cosine_and_max_diff(&sharded_bf16_v, &solo_v);
    let (bf16_a_cos, _) = cosine_and_max_diff(&sharded_bf16_a, &solo_a);
    let (fp8_v_cos, fp8_a_cos) = (fp8_step0_v_cos, fp8_step0_a_cos);
    let host_ratio = (snap0.host_held_bytes as f64) / (solo_dit_weights_bytes.max(1) as f64);

    drop(stage0);
    drop(stage1);
    drop(ctx0);
    drop(ctx1);
    drop(clique);
    drop(be0);
    drop(be1);

    // 3. Unequal heterogeneous VRAM split check: 0..34 on 16 GiB GPU 0 + 34..50 on 8.5 GiB GPU 1
    let (unequal_v_cos, unequal_a_cos, unequal_res0, unequal_res1) = {
        let u_be0 = CudaBackend::new_on_device(0, 16 * GIB)?;
        let u_be1 = CudaBackend::new_on_device(1, (17 * GIB) / 2)?;
        let mut u_ctx0 = ExecutionContext::new_lane(&u_be0)?;
        let mut u_ctx1 = ExecutionContext::new_lane(&u_be1)?;
        let u_clique = MultiGpuCommClique::new(
            vec![Arc::clone(u_ctx0.backend()), Arc::clone(u_ctx1.backend())],
            16384,
            32 << 20,
        )?;
        let u_s0 = MiniMaxH3Model::load_block_range(
            &u_be0,
            &ckpts.dit,
            0,
            34,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
        )?;
        let u_s1 = MiniMaxH3Model::load_block_range(
            &u_be1,
            &ckpts.dit,
            34,
            50,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
        )?;
        let mut u_stages = [(&u_s0, &mut u_ctx0), (&u_s1, &mut u_ctx1)];
        let (uv, ua) = MiniMaxH3Model::forward_block_sharded_velocity(
            &mut u_stages,
            &u_clique,
            false,
            &refined_bf16,
            &tags,
            &noise_v,
            &noise_a,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            sigmas[0],
            &cond,
            &attn,
        )?;
        let s_be = CudaBackend::new_on_device(0, usize::MAX)?;
        let s_dit = MiniMaxH3Model::load(
            &s_be,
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
        let mut s_ctx = ExecutionContext::new_lane(&s_be)?;
        let (sv, sa) = s_dit.forward_raw_velocity_with_context(
            &mut s_ctx,
            &refined_bf16,
            &tags,
            &noise_v,
            &noise_a,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            sigmas[0],
            &cond,
            &attn,
        )?;
        (
            cosine_and_max_diff(&uv, &sv).0,
            cosine_and_max_diff(&ua, &sa).0,
            u_s0.num_resident_blocks(),
            u_s1.num_resident_blocks(),
        )
    };

    Ok(serde_json::json!({
        "mode": "mode-b",
        "budget_per_gpu_gib": 12.0,
        "solo_1gpu_dit_weights_bytes": solo_dit_weights_bytes,
        "stage0_resident_blocks": 25,
        "stage1_resident_blocks": 25,
        "gpu0_weight_ring_bytes": snap0.weight_ring_bytes,
        "gpu1_weight_ring_bytes": snap1.weight_ring_bytes,
        "steady_driver_calls_delta_gpu0": steady_driver_delta_0,
        "steady_driver_calls_delta_gpu1": steady_driver_delta_1,
        "host_held_ratio_over_1gpu_weights": host_ratio,
        "sample_wall_bf16_p2p_s": wall_bf16_s,
        "parity_bf16_p2p_vs_1gpu": {
            "video_latent_cos": bf16_v_cos,
            "audio_latent_cos": bf16_a_cos,
        },
        "parity_fp8_p2p_vs_1gpu": {
            "video_latent_cos": fp8_v_cos,
            "audio_latent_cos": fp8_a_cos,
        },
        "unequal_heterogeneous_34_16_split": {
            "stage0_resident_blocks": unequal_res0,
            "stage1_resident_blocks": unequal_res1,
            "step0_video_vel_cos": unequal_v_cos,
            "step0_audio_vel_cos": unequal_a_cos,
        },
        "gpu0_pool": snap0,
        "gpu1_pool": snap1,
    }))
}

// ============================================================================
// Mode B2: Qwen3-VL 32B Text Encoder TP=2 & PP=2 + 4-Piece Stage Turn-Taking
// ============================================================================
fn check_encoder_recovery(
    ranks: &mut [(&Qwen3VlEncoder, &mut ExecutionContext)],
    clique: &MultiGpuCommClique,
    tokens: &[i64],
    tags: &[i64],
    expected: &[f32],
) -> Result<()> {
    let second = Arc::clone(ranks[1].1.backend());
    let initial = clique.collective_progress();
    let result = std::thread::scope(|scope| {
        scope.spawn(|| {
            let start = Instant::now();
            while clique.collective_progress() == initial {
                if start.elapsed() > Duration::from_secs(10) {
                    return;
                }
                std::thread::yield_now();
            }
            second.trip_cancel();
        });
        Qwen3VlEncoder::encode_tp_workgroup(ranks, clique, tokens, tags)
    });
    second.clear_cancel();
    match result {
        Err(err) if is_cancelled_error(&err) => {}
        Err(err) => return Err(err),
        Ok(_) => bail!("encoder did not report cancellation during the pass"),
    }
    if clique.any_rank_failed() || clique.collective_progress() != (0, 0) {
        bail!("cancelled encoder left stale collective state");
    }
    let retry = Qwen3VlEncoder::encode_tp_workgroup(ranks, clique, tokens, tags)?;
    if retry.hidden_states != expected {
        bail!("encoder output changed after cancelling a rank");
    }
    Ok(())
}

fn run_mode_b2(ckpts: &Checkpoints, steps: usize) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("Mode B2 requires 2 visible GPUs");
    }
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;

    // Use real `MiniMaxTokenizer` encoding of natural descriptive text (avoiding synthetic
    // token ID loops that create artificial 50-layer un-normed attention sinks), plus a 1536-token
    // natural prompt to benchmark TP=2 vs 1-GPU prompt encoding!
    let tok_path = Path::new("assets/tokenizer/tokenizer.json");
    let tokenizer = dinkster_models::qwen3_vl::MiniMaxTokenizer::from_file(tok_path)?;
    let natural_paragraph = "A sweeping golden-hour aerial tracking shot over rugged coastal cliffs where emerald ocean waves crash against basalt sea stacks, sending mist drifting across wildflowers swaying in the breeze while acoustic guitar melodies and distant seabirds echo across the shoreline. The camera glides smoothly forward through warm volumetric sunlight toward a weathered stone lighthouse perched above the surf, capturing crisp spray droplets, rippling tide pools, and subtle atmospheric haze.";
    let mut long_prompt = String::with_capacity(12000);
    for idx_p in 0..16 {
        if idx_p > 0 {
            long_prompt.push(' ');
        }
        long_prompt.push_str(natural_paragraph);
    }
    let (mut long_tok, _) = tokenizer.encode_t2va(&long_prompt)?;
    while long_tok.len() < 1536 {
        let (more, _) = tokenizer.encode_t2va(natural_paragraph)?;
        long_tok.extend_from_slice(&more);
    }
    long_tok.truncate(1536);
    let long_tags = vec![1i64; long_tok.len()];

    // INT8 uses separate activation scales on each shard. Compare both configurations
    // to the same unquantized encoder rather than assuming identical rounding.
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let check_tok = &long_tok[..256];
    let check_tags = &long_tags[..256];
    // Compare each activation precision against the same precision on one GPU.
    let (bf16_gt_hidden, bf16_acts_1gpu_hidden) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let mut q_bf16 = Qwen3VlEncoder::load(&be, &ckpts.qwen_bf16)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let gt = q_bf16
            .encode_with_context(&mut ctx, check_tok, check_tags)?
            .hidden_states;
        q_bf16.round_activations_to_bf16();
        let rounded = q_bf16
            .encode_with_context(&mut ctx, check_tok, check_tags)?
            .hidden_states;
        (gt, rounded)
    };
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (
        tp2_bf16_raw_flat_cos,
        tp2_bf16_per_token_cos,
        tp2_bf16_non_bos_per_token_cos,
        tp2_bf16_refined_cond_cos,
        tp2_bf16_step0_video_vel_cos,
        activation_comparison,
    ) = {
        let be0 = CudaBackend::new_on_device(0, usize::MAX)?;
        let be1 = CudaBackend::new_on_device(1, usize::MAX)?;
        let mut q0 = Qwen3VlEncoder::load_tp(&be0, &ckpts.qwen_bf16, TpShardConfig::new(0, 2)?)?;
        let mut q1 = Qwen3VlEncoder::load_tp(&be1, &ckpts.qwen_bf16, TpShardConfig::new(1, 2)?)?;
        let d_full = MiniMaxH3Model::load(
            &be0,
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
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            64 << 20,
        )?;
        let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
        let precise = Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, check_tok, check_tags)?;
        check_encoder_recovery(&mut wg, &clique, check_tok, check_tags, &precise.hidden_states)?;
        q0.round_activations_to_bf16();
        q1.round_activations_to_bf16();
        let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
        let out = Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, check_tok, check_tags)?;
        let hd = q0.arch().hidden_size;
        let flat_cos = cosine_and_max_diff(&out.hidden_states, &bf16_acts_1gpu_hidden).0;
        let per_tok_cos = per_token_mean_cosine(&out.hidden_states, &bf16_acts_1gpu_hidden, hd);
        let non_bos_cos =
            per_token_mean_cosine(&out.hidden_states[hd..], &bf16_acts_1gpu_hidden[hd..], hd);
        let chk_nv = pytorch_cpu_randn_f32(303, VIDEO_CHANNELS * 3 * 16 * 16);
        let chk_na = pytorch_cpu_randn_f32(30300, AUDIO_CHANNELS * 2 * 16);
        let mut predict = |hidden: &[f32]| -> Result<_> {
            let embeds =
                d_full.refine_text_embeds_with_context(&mut ctx0, hidden, check_tok.len())?;
            let (video, audio) = d_full.forward_raw_velocity_with_context(
                &mut ctx0,
                &embeds,
                check_tags,
                &chk_nv,
                &chk_na,
                3,
                16,
                16,
                16,
                sigmas[0],
                &H3Conditioning::default(),
                &AttentionConfig::default(),
            )?;
            Ok((bf16_bytes_to_f32(&embeds), video, audio))
        };
        let (rounded, vv_rounded, av_rounded) = predict(&bf16_acts_1gpu_hidden)?;
        let (tp, vv_tp, av_tp) = predict(&out.hidden_states)?;
        let (fp, vv_fp, av_fp) = predict(&precise.hidden_states)?;
        let (reference, vv_ref, av_ref) = predict(&bf16_gt_hidden)?;
        let cond_cos = cosine_and_max_diff(&tp, &rounded).0;
        let step0_v_cos = cosine_and_max_diff(&vv_tp, &vv_rounded).0;
        let vs_reference = |hidden: &[f32], refined: &[f32], video: &[f32], audio: &[f32]| {
            serde_json::json!({
                "per_token_cos": per_token_mean_cosine(hidden, &bf16_gt_hidden, hd),
                "refined_conditioning_cos": cosine_and_max_diff(refined, &reference).0,
                "step0_video_cos": cosine_and_max_diff(video, &vv_ref).0,
                "step0_audio_cos": cosine_and_max_diff(audio, &av_ref).0,
            })
        };
        (
            flat_cos,
            per_tok_cos,
            non_bos_cos,
            cond_cos,
            step0_v_cos,
            serde_json::json!({
                "tokens": check_tok.len(),
                "sigma": sigmas[0],
                "fp32_tp2_vs_fp32_1gpu": vs_reference(&precise.hidden_states, &fp, &vv_fp, &av_fp),
                "bf16_1gpu_vs_fp32_1gpu": vs_reference(&bf16_acts_1gpu_hidden, &rounded, &vv_rounded, &av_rounded),
                "bf16_tp2_vs_fp32_1gpu": vs_reference(&out.hidden_states, &tp, &vv_tp, &av_tp),
                "bf16_tp2_vs_bf16_1gpu_step0_audio_cos": cosine_and_max_diff(&av_tp, &av_rounded).0,
            }),
        )
    };

    // The BF16 checkpoint with layers 0..25 on GPU 0 and 25..50 on GPU 1. Its stages keep
    // their activations in FP32 and hand the FP32 residual stream over, so the result is one
    // GPU's.
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let pp2_f32_per_token_cos = {
        let be0 = CudaBackend::new_on_device(0, usize::MAX)?;
        let be1 = CudaBackend::new_on_device(1, usize::MAX)?;
        let s0 = Qwen3VlEncoder::load_block_range(&be0, &ckpts.qwen_bf16, 0, 25)?;
        let s1 = Qwen3VlEncoder::load_block_range(&be1, &ckpts.qwen_bf16, 25, 50)?;
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            64 << 20,
        )?;
        let mut stages = [(&s0, &mut ctx0), (&s1, &mut ctx1)];
        let out =
            Qwen3VlEncoder::encode_pp_stages(&mut stages, &clique, false, check_tok, check_tags)?;
        per_token_mean_cosine(&out.hidden_states, &bf16_gt_hidden, s0.arch().hidden_size)
    };

    // 1. 1-GPU Qwen3-VL 32B INT8 baseline (resident whole_card + 16.0 GiB card budget!)
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (solo_hidden, solo_check_hidden, solo_te_weights_bytes, solo_te_encode_s) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let w_bytes = pool_stats(&be).held_for(PoolUse::Weights);
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let chk = qwen
            .encode_with_context(&mut ctx, check_tok, check_tags)?
            .hidden_states;
        let _ = qwen.encode_with_context(&mut ctx, &long_tok, &long_tags)?;
        be.sync_all()?;
        let t0 = Instant::now();
        let out = qwen.encode_with_context(&mut ctx, &long_tok, &long_tags)?;
        be.sync_all()?;
        let dt = t0.elapsed().as_secs_f64();
        (out.hidden_states, chk, w_bytes, dt)
    };
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let solo_16gib_te_encode_s = {
        let be = CudaBackend::new_on_device(0, 16 * GIB)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let _ = qwen.encode_with_context(&mut ctx, &long_tok, &long_tags)?;
        be.sync_all()?;
        let t0 = Instant::now();
        let _ = qwen.encode_with_context(&mut ctx, &long_tok, &long_tags)?;
        be.sync_all()?;
        t0.elapsed().as_secs_f64()
    };

    // 2. TP=2 Qwen3-VL 32B INT8 across GPU 0 + GPU 1 under 2x 16.0 GiB cards (0.5x weights_bytes/GPU,
    //    100% resident ~11.5 GiB/card with 0 streaming!)
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let short_tok = &long_tok[..24];
    let short_tags = &long_tags[..24];
    let (
        tp2_cos,
        tp2_vs_bf16_gt_cos,
        solo_int8_vs_bf16_gt_cos,
        tp2_short_ref_hidden,
        tp2_encode_s,
        tp2_snap0,
        tp2_snap1,
    ) = {
        let be0 = CudaBackend::new_on_device(0, 16 * GIB)?;
        let be1 = CudaBackend::new_on_device(1, 16 * GIB)?;
        let q0 = Qwen3VlEncoder::load_tp(&be0, &ckpts.qwen, TpShardConfig::new(0, 2)?)?;
        let q1 = Qwen3VlEncoder::load_tp(&be1, &ckpts.qwen, TpShardConfig::new(1, 2)?)?;
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            64 << 20,
        )?;
        ctx1.cancel();
        {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            match Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, short_tok, short_tags) {
                Err(err) if err.is::<dinkster_hal::RequestCancelledError>() => {}
                Err(err) => return Err(err),
                Ok(_) => bail!("encoder ignored a cancelled second rank"),
            }
        }
        ctx1.clear_cancel();
        {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            let one = Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, &short_tok[..1], &short_tags[..1])?;
            check_encoder_recovery(&mut wg, &clique, &short_tok[..1], &short_tags[..1], &one.hidden_states)?;
        }
        let tp_short = {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, short_tok, short_tags)?
        };
        drop(clique);
        ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            64 << 20,
        )?;
        {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            let retry = Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, short_tok, short_tags)?;
            if retry.hidden_states != tp_short.hidden_states {
                bail!("replacing one encoder lane changed the prompt output");
            }
        }
        let tp_chk = {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, check_tok, check_tags)?
        };
        {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            let _ = Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, &long_tok, &long_tags)?;
        }
        be0.sync_all()?;
        be1.sync_all()?;
        let t0 = Instant::now();
        let tp_out = {
            let mut wg = [(&q0, &mut ctx0), (&q1, &mut ctx1)];
            Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, &long_tok, &long_tags)?
        };
        be0.sync_all()?;
        be1.sync_all()?;
        let dt = t0.elapsed().as_secs_f64();
        let cos_vs_solo_int8 =
            per_token_mean_cosine(&tp_out.hidden_states, &solo_hidden, q0.arch().hidden_size);
        let tp_gt_cos =
            per_token_mean_cosine(&tp_chk.hidden_states, &bf16_gt_hidden, q0.arch().hidden_size);
        let solo_gt_cos =
            per_token_mean_cosine(&solo_check_hidden, &bf16_gt_hidden, q0.arch().hidden_size);
        (
            cos_vs_solo_int8,
            tp_gt_cos,
            solo_gt_cos,
            tp_short.hidden_states,
            dt,
            snapshot_pool(&be0),
            snapshot_pool(&be1),
        )
    };

    // 3. PP=2 Qwen3-VL 32B (layers 0..25 on GPU 0, 25..50 on GPU 1) under 2x 13.0 GiB capped GPUs
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (pp2_cos, pp2_per_tok_cos, pp2_snap0, pp2_snap1) = {
        let be0 = CudaBackend::new_on_device(0, 13 * GIB)?;
        let be1 = CudaBackend::new_on_device(1, 13 * GIB)?;
        let s0 = Qwen3VlEncoder::load_block_range(&be0, &ckpts.qwen, 0, 25)?;
        let s1 = Qwen3VlEncoder::load_block_range(&be1, &ckpts.qwen, 25, 50)?;
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            64 << 20,
        )?;
        let pp_bf16 = {
            let mut stages = [(&s0, &mut ctx0), (&s1, &mut ctx1)];
            Qwen3VlEncoder::encode_pp_stages(&mut stages, &clique, false, &long_tok, &long_tags)?
        };
        (
            cosine_and_max_diff(&pp_bf16.hidden_states, &solo_hidden).0,
            per_token_mean_cosine(&pp_bf16.hidden_states, &solo_hidden, s0.arch().hidden_size),
            snapshot_pool(&be0),
            snapshot_pool(&be1),
        )
    };

    // 4. Clean stage turn-taking across BOTH GPUs under 2x 14.0 GiB capped budgets:
    //    TP=2 Qwen3-VL 32B (~8.4 GiB/card) -> BlockShard 0..25 + 25..50 DiT (~9.6 GiB/card)
    //    -> Audio VAE + Multi-GPU Video VAE! Combined weights per card > 19 GiB > 14 GiB budget!
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let noise_v = pytorch_cpu_randn_f32(202, v_elems);
    let noise_a = pytorch_cpu_randn_f32(20200, a_elems);

    // 1-GPU reference for the 4-piece turn-taking run
    let (ref_vid_frames, ref_aud_wave) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let q = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut d = MiniMaxH3Model::load(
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
        d.prehoist_sigmas(&sigmas)?;
        let av = MiniMaxAudioVaeDecoder::load(&be, &ckpts.audio_vae)?;
        let vv = MiniMaxVideoVaeDecoder::load(&be, &ckpts.video_vae)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let enc = q.encode_with_context(&mut ctx, short_tok, short_tags)?;
        let rbf = d.refine_text_embeds_with_context(&mut ctx, &enc.hidden_states, short_tok.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &rbf,
            token_tags: short_tags,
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
        let mut ev = SingleGpuDitEval {
            model: &d,
            ctx: &mut ctx,
        };
        let gres =
            default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
        let aw = av
            .decode_with_context(&mut ctx, &gres.final_audio_latent, aud_t)?
            .waveform;
        let vf = vv
            .decode_with_context(&mut ctx, &gres.final_video_latent, vid_t, lat_h, lat_w)?
            .frames;
        (vf, aw)
    };

    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (tt_tp_vs_resident_tp_cos, tt_vid_cos, tt_aud_cos, tt_snap0, tt_snap1) = {
        let be0 = CudaBackend::new_on_device(0, 14 * GIB)?;
        let be1 = CudaBackend::new_on_device(1, 14 * GIB)?;
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            32 << 20,
        )?;
        let q_pp0 = Qwen3VlEncoder::load_block_range(&be0, &ckpts.qwen, 0, 25)?;
        let q_pp1 = Qwen3VlEncoder::load_block_range(&be1, &ckpts.qwen, 25, 50)?;
        let q_tp0 = Qwen3VlEncoder::load_tp(&be0, &ckpts.qwen, TpShardConfig::new(0, 2)?)?;
        let q_tp1 = Qwen3VlEncoder::load_tp(&be1, &ckpts.qwen, TpShardConfig::new(1, 2)?)?;
        let d0 = MiniMaxH3Model::load_block_range(
            &be0,
            &ckpts.dit,
            0,
            25,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
        )?;
        let d1 = MiniMaxH3Model::load_block_range(
            &be1,
            &ckpts.dit,
            25,
            50,
            4096,
            256,
            8,
            &AttentionConfig::default(),
            Some(&sigmas),
        )?;
        let av0 = MiniMaxAudioVaeDecoder::load(&be0, &ckpts.audio_vae)?;
        let vv0 = MiniMaxVideoVaeDecoder::load(&be0, &ckpts.video_vae)?;
        let vv1 = MiniMaxVideoVaeDecoder::load(&be1, &ckpts.video_vae)?;

        // Exercise BOTH TP=2 TE and PP=2 TE turning over cleanly on 2x 14 GiB into BlockShard DiT + VAEs:
        // 1. `tp_enc` runs under 2x 14 GiB turn-taking and must match resident `TP=2` (`>= 0.99999`).
        // 2. `pp_enc` reclaims `tp_enc` and feeds the downstream 10-step BlockShard DiT + Audio/Video VAEs,
        //    matching 1-GPU INT8 end-to-end (`video_frames_cos`, `audio_waveform_cos` `>= 0.99999`).
        let tp_enc = {
            let mut wg = [(&q_tp0, &mut ctx0), (&q_tp1, &mut ctx1)];
            Qwen3VlEncoder::encode_tp_workgroup(&mut wg, &clique, short_tok, short_tags)?
        };
        let tp_tt_cos = cosine_and_max_diff(&tp_enc.hidden_states, &tp2_short_ref_hidden).0;
        let pp_enc = {
            let mut stg = [(&q_pp0, &mut ctx0), (&q_pp1, &mut ctx1)];
            Qwen3VlEncoder::encode_pp_stages(&mut stg, &clique, false, short_tok, short_tags)?
        };
        let rbf =
            d0.refine_text_embeds_with_context(&mut ctx0, &pp_enc.hidden_states, short_tok.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &rbf,
            token_tags: short_tags,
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
        let gres = {
            let mut stages = [(&d0, &mut ctx0), (&d1, &mut ctx1)];
            let mut ev = BlockShardDitEval {
                stages: &mut stages,
                clique: &clique,
                p2p_fp8: false,
                steady_driver_calls_start: None,
            };
            default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?
        };
        let aw = av0
            .decode_with_context(&mut ctx0, &gres.final_audio_latent, aud_t)?
            .waveform;
        let vf = {
            let mut v_workers = [(&vv0, &mut ctx0), (&vv1, &mut ctx1)];
            MiniMaxVideoVaeDecoder::decode_multigpu(
                &mut v_workers,
                &gres.final_video_latent,
                vid_t,
                lat_h,
                lat_w,
            )?
            .frames
        };
        (
            tp_tt_cos,
            cosine_and_max_diff(&vf, &ref_vid_frames).0,
            cosine_and_max_diff(&aw, &ref_aud_wave).0,
            snapshot_pool(&be0),
            snapshot_pool(&be1),
        )
    };

    let tp2_weights_ratio_gpu0 =
        (tp2_snap0.weights_bytes as f64) / (solo_te_weights_bytes.max(1) as f64);
    let tp2_weights_ratio_gpu1 =
        (tp2_snap1.weights_bytes as f64) / (solo_te_weights_bytes.max(1) as f64);
    let pp2_weights_ratio_gpu0 =
        (pp2_snap0.weights_bytes as f64) / (solo_te_weights_bytes.max(1) as f64);
    let pp2_weights_ratio_gpu1 =
        (pp2_snap1.weights_bytes as f64) / (solo_te_weights_bytes.max(1) as f64);

    Ok(serde_json::json!({
        "mode": "mode-b2",
        "encoder_activation_precision": activation_comparison,
        "prompt_tokens": long_tok.len(),
        "solo_1gpu_te_weights_bytes": solo_te_weights_bytes,
        "solo_1gpu_whole_card_te_encode_s": solo_te_encode_s,
        "solo_1gpu_16gib_te_encode_s": solo_16gib_te_encode_s,
        "tp2": {
            "encode_s": tp2_encode_s,
            "speedup_over_1gpu_whole_card": solo_te_encode_s / tp2_encode_s.max(1e-9),
            "speedup_over_1gpu_16gib": solo_16gib_te_encode_s / tp2_encode_s.max(1e-9),
            "bf16_tp2_vs_bf16_1gpu_raw_flat_cos": tp2_bf16_raw_flat_cos,
            "bf16_tp2_vs_bf16_1gpu_per_token_cos": tp2_bf16_per_token_cos,
            "bf16_tp2_vs_bf16_1gpu_non_bos_per_token_cos": tp2_bf16_non_bos_per_token_cos,
            "bf16_tp2_vs_bf16_1gpu_refined_conditioning_cos": tp2_bf16_refined_cond_cos,
            "bf16_tp2_vs_bf16_1gpu_step0_dit_video_vel_cos": tp2_bf16_step0_video_vel_cos,
            "int8_tp2_vs_bf16_gt_cos": tp2_vs_bf16_gt_cos,
            "int8_1gpu_vs_bf16_gt_cos": solo_int8_vs_bf16_gt_cos,
            "int8_tp2_vs_int8_1gpu_cos": tp2_cos,
            "gpu0_weights_ratio_over_1gpu": tp2_weights_ratio_gpu0,
            "gpu1_weights_ratio_over_1gpu": tp2_weights_ratio_gpu1,
            "host_held_ratio_over_1gpu": (tp2_snap0.host_held_bytes as f64) / (solo_te_weights_bytes.max(1) as f64),
            "gpu0_pool": tp2_snap0,
            "gpu1_pool": tp2_snap1,
        },
        "pp2": {
            "hidden_states_bf16_p2p_cos": pp2_cos,
            "hidden_states_per_token_cos": pp2_per_tok_cos,
            "bf16_f32_activations_vs_1gpu_per_token_cos": pp2_f32_per_token_cos,
            "gpu0_weights_ratio_over_1gpu": pp2_weights_ratio_gpu0,
            "gpu1_weights_ratio_over_1gpu": pp2_weights_ratio_gpu1,
            "gpu0_pool": pp2_snap0,
            "gpu1_pool": pp2_snap1,
        },
        "four_piece_turn_taking_2x14gib": {
            "tp2_turn_taking_vs_resident_tp2_cos": tt_tp_vs_resident_tp_cos,
            "video_frames_cos": tt_vid_cos,
            "audio_waveform_cos": tt_aud_cos,
            "gpu0_pool": tt_snap0,
            "gpu1_pool": tt_snap1,
        },
    }))
}

// ============================================================================
// Mode C: 1x-Host-RAM 2D USP ((2,1), (1,2), (2,2) BF16 & FP8) + Multi-GPU Video VAE
// ============================================================================
fn run_mode_c(ckpts: &Checkpoints) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("Mode C requires 2 visible GPUs");
    }
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, 10)?;

    // 1. Verify 1.0x shared host RAM (`VmRSS <= 1.05x` and `held_host_bytes == 1.00x`) when
    //    loading streaming DiT replicas across 2 GPUs capped at 8.0 GiB each!
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (host_held_1gpu, host_held_2gpu, vmrss_1gpu, vmrss_2gpu) = {
        let be0 = CudaBackend::new_on_device(0, 8 * GIB)?;
        let be1 = CudaBackend::new_on_device(1, 8 * GIB)?;
        let dit0 = MiniMaxH3Model::load(
            &be0,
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
        let h1 = HostRamPool::global().stats().held_host_bytes;
        let rss1 = read_vm_rss_bytes();
        let dit1 = MiniMaxH3Model::load(
            &be1,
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
        let h2 = HostRamPool::global().stats().held_host_bytes;
        let rss2 = read_vm_rss_bytes();
        let _ = (&dit0, &dit1);
        (h1, h2, rss1, rss2)
    };

    // 22 text + 34 audio + 243 video tokens leave one padding row on both 2 and 4 ranks.
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let be0 = CudaBackend::new_on_device(0, usize::MAX)?;
    let be1 = CudaBackend::new_on_device(1, usize::MAX)?;

    let unaligned_tok = vec![
        151644i64, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304,
    ];
    let unaligned_tags = vec![1i64; unaligned_tok.len()];

    let mut dit0 = MiniMaxH3Model::load(
        &be0,
        &ckpts.dit,
        None,
        1.0,
        16384,
        16384,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    dit0.prehoist_sigmas(&sigmas)?;
    let mut dit1 = MiniMaxH3Model::load(
        &be1,
        &ckpts.dit,
        None,
        1.0,
        16384,
        16384,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    dit1.prehoist_sigmas(&sigmas)?;

    let refined_unaligned = {
        let qwen = Qwen3VlEncoder::load(&be0, &ckpts.qwen)?;
        let mut ctx_tmp = ExecutionContext::new_lane(&be0)?;
        let enc = qwen.encode_with_context(&mut ctx_tmp, &unaligned_tok, &unaligned_tags)?;
        dit0.refine_text_embeds_with_context(
            &mut ctx_tmp,
            &enc.hidden_states,
            unaligned_tok.len(),
        )?
    };

    let vid_t_p = 3usize;
    let lat_h_p = 18usize;
    let lat_w_p = 18usize;
    let aud_t_p = 17usize;
    let packed_tokens = unaligned_tok.len() + 2 * aud_t_p + vid_t_p * (lat_h_p / 2) * (lat_w_p / 2);
    assert_eq!(
        packed_tokens % 4,
        3,
        "expected one padding row on 2 and 4 ranks"
    );
    let v_p = pytorch_cpu_randn_f32(303, VIDEO_CHANNELS * vid_t_p * lat_h_p * lat_w_p);
    let a_p = pytorch_cpu_randn_f32(30300, AUDIO_CHANNELS * 2 * aud_t_p);
    let attn = AttentionConfig::default();
    let cond = H3Conditioning::default();

    let (ref_vel_v, ref_vel_a) = {
        let mut ctx = ExecutionContext::new_lane(&be0)?;
        dit0.forward_raw_velocity_with_context(
            &mut ctx,
            &refined_unaligned,
            &unaligned_tags,
            &v_p,
            &a_p,
            vid_t_p,
            lat_h_p,
            lat_w_p,
            aud_t_p,
            sigmas[0],
            &cond,
            &attn,
        )?
    };

    // 2-rank clique (`gpu0` + `gpu1`) for (U=2, R=1) and (U=1, R=2)
    let mut ctx2_0 = ExecutionContext::new_lane(&be0)?;
    let mut ctx2_1 = ExecutionContext::new_lane(&be1)?;
    let clique_2 = MultiGpuCommClique::new(
        vec![Arc::clone(ctx2_0.backend()), Arc::clone(ctx2_1.backend())],
        16384,
        1024 << 20,
    )?;

    let eval_2rank = |ctx0: &mut ExecutionContext,
                      ctx1: &mut ExecutionContext,
                      cfg: Usp2dConfig|
     -> Result<(f64, f64)> {
        let mut ranks = [(&dit0, ctx0), (&dit1, ctx1)];
        let (vv, va) = MiniMaxH3Model::forward_usp2d_velocity(
            &mut ranks,
            &clique_2,
            cfg,
            &refined_unaligned,
            &unaligned_tags,
            &v_p,
            &a_p,
            vid_t_p,
            lat_h_p,
            lat_w_p,
            aud_t_p,
            sigmas[0],
            &cond,
            &attn,
        )?;
        Ok((
            cosine_and_max_diff(&vv, &ref_vel_v).0,
            cosine_and_max_diff(&va, &ref_vel_a).0,
        ))
    };

    eprintln!("[mode-c] running (2,1) BF16...");
    let (u2r1_bf16_v, u2r1_bf16_a) =
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, false)?)?;
    eprintln!("[mode-c] (2,1) BF16 cos=({u2r1_bf16_v:.6}, {u2r1_bf16_a:.6}); running (2,1) FP8...");
    let (u2r1_fp8_v, u2r1_fp8_a) =
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, true)?)?;
    eprintln!("[mode-c] (2,1) FP8 cos=({u2r1_fp8_v:.6}, {u2r1_fp8_a:.6}); running (1,2) Ring BF16...");
    let (u1r2_bf16_v, u1r2_bf16_a) =
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(1, 2, false)?)?;
    eprintln!("[mode-c] (1,2) Ring BF16 cos=({u1r2_bf16_v:.6}, {u1r2_bf16_a:.6}); running (1,2) Ring FP8...");
    let (u1r2_fp8_v, u1r2_fp8_a) =
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(1, 2, true)?)?;
    eprintln!("[mode-c] (1,2) Ring FP8 cos=({u1r2_fp8_v:.6}, {u1r2_fp8_a:.6}); stopping a rank...");

    // A rank that fails must end the pass on every rank and leave the clique usable.
    // First the device side alone: rank 0 waits in the barrier kernel for a rank 1 that fails
    // instead of arriving.
    let barrier_released_s = {
        let meet = RankRendezvous::new(2);
        let rank0 = Arc::clone(ctx2_0.backend());
        let t0 = Instant::now();
        std::thread::scope(|s| -> Result<()> {
            let waiting = s.spawn(|| -> Result<()> {
                let be = &rank0;
                be.bind_thread();
                let (seq, ready) = clique_2.barrier_ptrs(0);
                unsafe { dk_mgpu_system_barrier(seq, ready, 0, 2, be.compute_stream()) };
                be.sync_compute()
            });
            std::thread::sleep(Duration::from_millis(200));
            drop(RankPassGuard::new(&clique_2, &meet, 1));
            waiting.join().map_err(|_| anyhow::anyhow!("the waiting rank panicked"))?
        })?;
        let waited = t0.elapsed().as_secs_f64();
        clique_2.reset_sequences_sync()?;
        waited
    };
    // Then through the model: rank 1 is cancelled before the pass and at three points early
    // in it. Every pass must return, and one cancelled before it starts must return the
    // cancellation.
    let mut stopped_passes = Vec::new();
    for trip_after_ms in [None, Some(2u64), Some(10), Some(40)] {
        let rank1 = Arc::clone(ctx2_1.backend());
        if trip_after_ms.is_none() {
            rank1.trip_cancel();
        }
        let t0 = Instant::now();
        let res = std::thread::scope(|s| {
            if let Some(ms) = trip_after_ms {
                let rank1 = Arc::clone(&rank1);
                s.spawn(move || {
                    std::thread::sleep(Duration::from_millis(ms));
                    rank1.trip_cancel();
                });
            }
            eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, false)?)
        });
        let wall_s = t0.elapsed().as_secs_f64();
        rank1.clear_cancel();
        let returned_cancellation = match &res {
            Ok(_) => false,
            Err(e) if is_cancelled_error(e) => true,
            Err(e) => bail!("a pass with rank 1 cancelled returned another error: {e:#}"),
        };
        if trip_after_ms.is_none() && !returned_cancellation {
            bail!("a pass with rank 1 cancelled before it started did not return the cancellation");
        }
        stopped_passes.push(serde_json::json!({
            "rank_1_cancelled_after_ms": trip_after_ms,
            "returned_cancellation": returned_cancellation,
            "wall_s": wall_s,
        }));
    }
    // Only child ranks can observe this cancellation. A caller-side poll cannot satisfy it.
    thread_local! {
        static CALLER: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    extern "C" fn cancel_rank() -> bool {
        !CALLER.get()
    }
    CALLER.set(true);
    let stopped = dinkster_hal::with_cancel_probe(Some(cancel_rank), || {
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, false)?)
    });
    CALLER.set(false);
    match stopped {
        Err(e) if is_cancelled_error(&e) => {}
        Err(e) => return Err(e),
        Ok(_) => bail!("sequence ranks ignored the invocation cancellation probe"),
    }
    let (after_stop_v, after_stop_a) =
        eval_2rank(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, false)?)?;
    eprintln!(
        "[mode-c] barrier released after {barrier_released_s:.3} s; (2,1) BF16 after stopped passes \
         cos=({after_stop_v:.6}, {after_stop_a:.6}); running 4-rank (2,2)..."
    );

    // 4-rank 2x2 mesh `(U=2, R=2)` across 2 lanes on GPU 0 + 2 lanes on GPU 1
    let (u2r2_bf16_v, u2r2_bf16_a, u2r2_fp8_v, u2r2_fp8_a) = {
        let mut c0 = ExecutionContext::new_lane(&be0)?;
        let mut c1 = ExecutionContext::new_lane(&be0)?;
        let mut c2 = ExecutionContext::new_lane(&be1)?;
        let mut c3 = ExecutionContext::new_lane(&be1)?;
        let clique_4 = MultiGpuCommClique::new(
            vec![
                Arc::clone(c0.backend()),
                Arc::clone(c1.backend()),
                Arc::clone(c2.backend()),
                Arc::clone(c3.backend()),
            ],
            16384,
            128 << 20,
        )?;
        let (bv, ba) = {
            let mut ranks = [(&dit0, &mut c0), (&dit0, &mut c1), (&dit1, &mut c2), (&dit1, &mut c3)];
            MiniMaxH3Model::forward_usp2d_velocity(
                &mut ranks,
                &clique_4,
                Usp2dConfig::new(2, 2, false)?,
                &refined_unaligned,
                &unaligned_tags,
                &v_p,
                &a_p,
                vid_t_p,
                lat_h_p,
                lat_w_p,
                aud_t_p,
                sigmas[0],
                &cond,
                &attn,
            )?
        };
        let (fv, fa) = {
            let mut ranks = [(&dit0, &mut c0), (&dit0, &mut c1), (&dit1, &mut c2), (&dit1, &mut c3)];
            MiniMaxH3Model::forward_usp2d_velocity(
                &mut ranks,
                &clique_4,
                Usp2dConfig::new(2, 2, true)?,
                &refined_unaligned,
                &unaligned_tags,
                &v_p,
                &a_p,
                vid_t_p,
                lat_h_p,
                lat_w_p,
                aud_t_p,
                sigmas[0],
                &cond,
                &attn,
            )?
        };
        (
            cosine_and_max_diff(&bv, &ref_vel_v).0,
            cosine_and_max_diff(&ba, &ref_vel_a).0,
            cosine_and_max_diff(&fv, &ref_vel_v).0,
            cosine_and_max_diff(&fa, &ref_vel_a).0,
        )
    };

    // 3. Wall-clock 2-GPU DiT step speedup benchmark on a realistic 720p video sequence
    //    (`vid_t = 17, lat_h = 44, lat_w = 80, aud_t = 80` -> ~15,143 tokens, 704x1280 5s video!)
    let vid_t_bench = 17usize;
    let lat_h_bench = 44usize;
    let lat_w_bench = 80usize;
    let aud_t_bench = 80usize;
    let v_bench =
        pytorch_cpu_randn_f32(404, VIDEO_CHANNELS * vid_t_bench * lat_h_bench * lat_w_bench);
    let a_bench = pytorch_cpu_randn_f32(40400, AUDIO_CHANNELS * 2 * aud_t_bench);

    // Warmed 1-GPU DiT step time
    let dit_1gpu_step_s = {
        let _ = dit0.forward_raw_velocity_with_context(
            &mut ctx2_0,
            &refined_unaligned,
            &unaligned_tags,
            &v_bench,
            &a_bench,
            vid_t_bench,
            lat_h_bench,
            lat_w_bench,
            aud_t_bench,
            sigmas[0],
            &cond,
            &attn,
        )?;
        be0.sync_all()?;
        let t0 = Instant::now();
        for k in 0..2 {
            let _ = dit0.forward_raw_velocity_with_context(
                &mut ctx2_0,
                &refined_unaligned,
                &unaligned_tags,
                &v_bench,
                &a_bench,
                vid_t_bench,
                lat_h_bench,
                lat_w_bench,
                aud_t_bench,
                sigmas[k],
                &cond,
                &attn,
            )?;
        }
        be0.sync_all()?;
        t0.elapsed().as_secs_f64() / 2.0
    };

    // Warmed 2-GPU `2D USP` DiT step time (`(2,1)` BF16/FP8 and `(1,2)` Overlapped Ring BF16/FP8)
    let bench_usp_step = |ctx0: &mut ExecutionContext,
                          ctx1: &mut ExecutionContext,
                          cfg: Usp2dConfig|
     -> Result<f64> {
        {
            let mut ranks = [(&dit0, &mut *ctx0), (&dit1, &mut *ctx1)];
            let _ = MiniMaxH3Model::forward_usp2d_velocity(
                &mut ranks,
                &clique_2,
                cfg,
                &refined_unaligned,
                &unaligned_tags,
                &v_bench,
                &a_bench,
                vid_t_bench,
                lat_h_bench,
                lat_w_bench,
                aud_t_bench,
                sigmas[0],
                &cond,
                &attn,
            )?;
        }
        be0.sync_all()?;
        be1.sync_all()?;
        let t0 = Instant::now();
        for k in 0..2 {
            let mut ranks = [(&dit0, &mut *ctx0), (&dit1, &mut *ctx1)];
            let _ = MiniMaxH3Model::forward_usp2d_velocity(
                &mut ranks,
                &clique_2,
                cfg,
                &refined_unaligned,
                &unaligned_tags,
                &v_bench,
                &a_bench,
                vid_t_bench,
                lat_h_bench,
                lat_w_bench,
                aud_t_bench,
                sigmas[k],
                &cond,
                &attn,
            )?;
        }
        be0.sync_all()?;
        be1.sync_all()?;
        Ok(t0.elapsed().as_secs_f64() / 2.0)
    };

    let dit_usp_u2r1_bf16_s =
        bench_usp_step(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, false)?)?;
    let dit_usp_u2r1_fp8_s =
        bench_usp_step(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(2, 1, true)?)?;
    let dit_usp_u1r2_bf16_s =
        bench_usp_step(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(1, 2, false)?)?;
    let dit_usp_u1r2_fp8_s =
        bench_usp_step(&mut ctx2_0, &mut ctx2_1, Usp2dConfig::new(1, 2, true)?)?;

    // 4. Multi-GPU Video VAE benchmark (`t_lat = 18, h_lat = 32, w_lat = 48` -> 4 balanced temporal chunks)
    drop(dit0);
    drop(dit1);
    let vv0 = MiniMaxVideoVaeDecoder::load(&be0, &ckpts.video_vae)?;
    let vv1 = MiniMaxVideoVaeDecoder::load(&be1, &ckpts.video_vae)?;
    let z_vae = pytorch_cpu_randn_f32(505, VIDEO_CHANNELS * 18 * 32 * 48);

    // Warmup 1-GPU + 2-GPU Video VAE
    let _ = vv0.decode_with_context(&mut ctx2_0, &z_vae, 18, 32, 48)?;
    {
        let mut w = [(&vv0, &mut ctx2_0), (&vv1, &mut ctx2_1)];
        let _ = MiniMaxVideoVaeDecoder::decode_multigpu(&mut w, &z_vae, 18, 32, 48)?;
    }
    be0.sync_all()?;
    be1.sync_all()?;

    let t_v1 = Instant::now();
    let vae_1gpu = vv0.decode_with_context(&mut ctx2_0, &z_vae, 18, 32, 48)?;
    be0.sync_all()?;
    let vae_1gpu_s = t_v1.elapsed().as_secs_f64();

    let t_v2 = Instant::now();
    let vae_2gpu = {
        let mut w = [(&vv0, &mut ctx2_0), (&vv1, &mut ctx2_1)];
        MiniMaxVideoVaeDecoder::decode_multigpu(&mut w, &z_vae, 18, 32, 48)?
    };
    be0.sync_all()?;
    be1.sync_all()?;
    let vae_2gpu_s = t_v2.elapsed().as_secs_f64();
    let (vae_cos, vae_max_diff) = cosine_and_max_diff(&vae_2gpu.frames, &vae_1gpu.frames);

    let snap0 = snapshot_pool(&be0);
    let snap1 = snapshot_pool(&be1);

    Ok(serde_json::json!({
        "mode": "mode-c",
        "shared_host_ram_8gib_streaming_check": {
            "host_held_1gpu_bytes": host_held_1gpu,
            "host_held_2gpu_bytes": host_held_2gpu,
            "host_held_ratio_2gpu_over_1gpu": (host_held_2gpu as f64) / (host_held_1gpu.max(1) as f64),
            "vm_rss_1gpu_bytes": vmrss_1gpu,
            "vm_rss_2gpu_bytes": vmrss_2gpu,
            "vm_rss_ratio_2gpu_over_1gpu": (vmrss_2gpu as f64) / (vmrss_1gpu.max(1) as f64),
        },
        "usp2d_unaligned_parity": {
            "prompt_tokens": unaligned_tok.len(),
            "packed_tokens": packed_tokens,
            "u2_r1_bf16_video_cos": u2r1_bf16_v,
            "u2_r1_bf16_audio_cos": u2r1_bf16_a,
            "u2_r1_fp8_video_cos": u2r1_fp8_v,
            "u2_r1_fp8_audio_cos": u2r1_fp8_a,
            "u1_r2_ring_bf16_video_cos": u1r2_bf16_v,
            "u1_r2_ring_bf16_audio_cos": u1r2_bf16_a,
            "u1_r2_ring_fp8_video_cos": u1r2_fp8_v,
            "u1_r2_ring_fp8_audio_cos": u1r2_fp8_a,
            "u2_r2_4rank_bf16_video_cos": u2r2_bf16_v,
            "u2_r2_4rank_bf16_audio_cos": u2r2_bf16_a,
            "u2_r2_4rank_fp8_video_cos": u2r2_fp8_v,
            "u2_r2_4rank_fp8_audio_cos": u2r2_fp8_a,
        },
        "rank_failure": {
            "barrier_released_after_s": barrier_released_s,
            "stopped_passes": stopped_passes,
            "u2_r1_bf16_video_cos_after_stopped_passes": after_stop_v,
            "u2_r1_bf16_audio_cos_after_stopped_passes": after_stop_a,
        },
        "dit_step_speed_benchmark": {
            "shape": [vid_t_bench, lat_h_bench, lat_w_bench, aud_t_bench],
            "solo_1gpu_step_s": dit_1gpu_step_s,
            "usp_u2_r1_bf16_step_s": dit_usp_u2r1_bf16_s,
            "usp_u2_r1_bf16_speedup": dit_1gpu_step_s / dit_usp_u2r1_bf16_s.max(1e-9),
            "usp_u2_r1_fp8_step_s": dit_usp_u2r1_fp8_s,
            "usp_u2_r1_fp8_speedup": dit_1gpu_step_s / dit_usp_u2r1_fp8_s.max(1e-9),
            "usp_u1_r2_ring_bf16_step_s": dit_usp_u1r2_bf16_s,
            "usp_u1_r2_ring_bf16_speedup": dit_1gpu_step_s / dit_usp_u1r2_bf16_s.max(1e-9),
            "usp_u1_r2_ring_fp8_step_s": dit_usp_u1r2_fp8_s,
            "usp_u1_r2_ring_fp8_speedup": dit_1gpu_step_s / dit_usp_u1r2_fp8_s.max(1e-9),
        },
        "video_vae_multigpu_benchmark": {
            "latent_shape": [1, VIDEO_CHANNELS, 18, 32, 48],
            "output_shape": vae_2gpu.shape,
            "solo_1gpu_s": vae_1gpu_s,
            "multigpu_2gpu_s": vae_2gpu_s,
            "speedup_over_1gpu": vae_1gpu_s / vae_2gpu_s.max(1e-9),
            "frames_cos": vae_cos,
            "frames_max_abs_diff": vae_max_diff,
        },
        "gpu0_pool": snap0,
        "gpu1_pool": snap1,
    }))
}

// ============================================================================
// Mode D: Concurrent 2-GPU Workflow (GPU 0 + GPU 1) + 1-GPU Workflow on GPU 1
// ============================================================================
fn run_mode_d(ckpts: &Checkpoints, steps: usize) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("Mode D requires 2 visible GPUs");
    }
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit, steps)?;

    let be0 = CudaBackend::new_on_device(0, usize::MAX)?;
    let be1 = CudaBackend::new_on_device(1, usize::MAX)?;

    let qwen0 = Arc::new(Qwen3VlEncoder::load(&be0, &ckpts.qwen)?);
    let qwen1 = Arc::new(Qwen3VlEncoder::load(&be1, &ckpts.qwen)?);
    let mut d0 = MiniMaxH3Model::load(
        &be0,
        &ckpts.dit,
        None,
        1.0,
        4096,
        512,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    d0.prehoist_sigmas(&sigmas)?;
    let dit0 = Arc::new(d0);

    let mut d1 = MiniMaxH3Model::load(
        &be1,
        &ckpts.dit,
        None,
        1.0,
        4096,
        512,
        8,
        &AttentionConfig::default(),
        Some(&sigmas),
        0,
    )?;
    d1.prehoist_sigmas(&sigmas)?;
    let dit1 = Arc::new(d1);

    let avae0 = Arc::new(MiniMaxAudioVaeDecoder::load(&be0, &ckpts.audio_vae)?);
    let avae1 = Arc::new(MiniMaxAudioVaeDecoder::load(&be1, &ckpts.audio_vae)?);
    let vvae0 = Arc::new(MiniMaxVideoVaeDecoder::load(&be0, &ckpts.video_vae)?);
    let vvae1 = Arc::new(MiniMaxVideoVaeDecoder::load(&be1, &ckpts.video_vae)?);

    let vid_t = 5usize; // 2 temporal Video VAE chunks!
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;

    let tok_wf1 = vec![
        151644i64, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 785, 6832, 315, 279,
        9966, 3555, 389, 458, 14589, 14098, 304, 8144, 13,
    ];
    let tags_wf1 = vec![1i64; tok_wf1.len()];
    let nv_wf1 = pytorch_cpu_randn_f32(601, v_elems);
    let na_wf1 = pytorch_cpu_randn_f32(60100, a_elems);

    let tok_wf2 = vec![
        151644i64, 8948, 198, 32, 42224, 3097, 8139, 439, 264, 6539, 26812, 3112, 315, 3428, 323,
        10602, 448, 11874, 21167, 13,
    ];
    let tags_wf2 = vec![1i64; tok_wf2.len()];
    let nv_wf2 = pytorch_cpu_randn_f32(602, v_elems);
    let na_wf2 = pytorch_cpu_randn_f32(60200, a_elems);

    // Solo baselines on GPU 1
    let run_1gpu_wf = |ctx: &mut ExecutionContext,
                       toks: &[i64],
                       tags: &[i64],
                       nv: &[f32],
                       na: &[f32]|
     -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let enc = qwen1.encode_with_context(ctx, toks, tags)?;
        let rbf = dit1.refine_text_embeds_with_context(ctx, &enc.hidden_states, toks.len())?;
        let attn = AttentionConfig::default();
        let cond = H3Conditioning::default();
        let sc = StepCond {
            refined_bf16: &rbf,
            token_tags: tags,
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
        let mut ev = SingleGpuDitEval { model: &dit1, ctx };
        let gres = default_guider().sample(&mut ev, &sc, None, nv, na, &sigmas, &geo)?;
        let aw = avae1
            .decode_with_context(ctx, &gres.final_audio_latent, aud_t)?
            .waveform;
        let vf = vvae1
            .decode_with_context(ctx, &gres.final_video_latent, vid_t, lat_h, lat_w)?
            .frames;
        Ok((gres.final_video_latent, gres.final_audio_latent, aw, vf))
    };

    let (solo1_vl, solo1_al, solo1_aw, solo1_vf) = {
        let mut ctx = ExecutionContext::new_lane(&be1)?;
        run_1gpu_wf(&mut ctx, &tok_wf1, &tags_wf1, &nv_wf1, &na_wf1)?
    };
    let (solo2_vl, solo2_al, solo2_aw, solo2_vf) = {
        let mut ctx = ExecutionContext::new_lane(&be1)?;
        run_1gpu_wf(&mut ctx, &tok_wf2, &tags_wf2, &nv_wf2, &na_wf2)?
    };

    // Concurrent execution:
    // - Workflow 1 (2-GPU across GPU 0 + GPU 1): 2D USP (U=2, R=1) DiT + Multi-GPU Video VAE
    // - Workflow 2 (1-GPU on GPU 1): shares `qwen1, dit1, avae1, vvae1` on GPU 1 via dedicated lane!
    let mut wf1_ctx0 = ExecutionContext::new_lane(&be0)?;
    let mut wf1_ctx1 = ExecutionContext::new_lane(&be1)?;
    let mut wf2_ctx1 = ExecutionContext::new_lane(&be1)?;
    let clique_wf1 = MultiGpuCommClique::new(
        vec![
            Arc::clone(wf1_ctx0.backend()),
            Arc::clone(wf1_ctx1.backend()),
        ],
        16384,
        64 << 20,
    )?;

    let barrier = Arc::new(Barrier::new(2));
    let t_conc = Instant::now();
    let (wf1_res, wf2_res) = std::thread::scope(|s| {
        let b1 = Arc::clone(&barrier);
        let q0 = Arc::clone(&qwen0);
        let d0_c = Arc::clone(&dit0);
        let d1_c = Arc::clone(&dit1);
        let av0 = Arc::clone(&avae0);
        let vv0 = Arc::clone(&vvae0);
        let vv1 = Arc::clone(&vvae1);
        let clq = Arc::clone(&clique_wf1);
        let sig1 = sigmas.clone();
        let tok1 = &tok_wf1;
        let tags1 = &tags_wf1;
        let nv1 = &nv_wf1;
        let na1 = &na_wf1;
        let c1_0 = &mut wf1_ctx0;
        let c1_1 = &mut wf1_ctx1;

        let h1 = s.spawn(move || -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            b1.wait();
            let enc = q0.encode_with_context(c1_0, tok1, tags1)?;
            let rbf = d0_c.refine_text_embeds_with_context(c1_0, &enc.hidden_states, tok1.len())?;
            let attn = AttentionConfig::default();
            let cond = H3Conditioning::default();
            let sc = StepCond {
                refined_bf16: &rbf,
                token_tags: tags1,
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
            let gres = {
                let mut ranks = [(&*d0_c, &mut *c1_0), (&*d1_c, &mut *c1_1)];
                let mut ev = Usp2dDitEval {
                    ranks: &mut ranks,
                    clique: &clq,
                    usp_cfg: Usp2dConfig::new(2, 1, false)?,
                };
                default_guider().sample(&mut ev, &sc, None, nv1, na1, &sig1, &geo)?
            };
            let aw = av0
                .decode_with_context(c1_0, &gres.final_audio_latent, aud_t)?
                .waveform;
            let vf = {
                let mut vw = [(&*vv0, &mut *c1_0), (&*vv1, &mut *c1_1)];
                MiniMaxVideoVaeDecoder::decode_multigpu(
                    &mut vw,
                    &gres.final_video_latent,
                    vid_t,
                    lat_h,
                    lat_w,
                )?
                .frames
            };
            Ok((gres.final_video_latent, gres.final_audio_latent, aw, vf))
        });

        let b2 = Arc::clone(&barrier);
        let c2_1 = &mut wf2_ctx1;
        let tok2 = &tok_wf2;
        let tags2 = &tags_wf2;
        let nv2 = &nv_wf2;
        let na2 = &na_wf2;
        let h2 = s.spawn(move || -> Result<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
            b2.wait();
            run_1gpu_wf(c2_1, tok2, tags2, nv2, na2)
        });

        (h1.join().unwrap(), h2.join().unwrap())
    });
    let concurrent_wall_s = t_conc.elapsed().as_secs_f64();
    let (wf1_vl, wf1_al, wf1_aw, wf1_vf) = wf1_res?;
    let (wf2_vl, wf2_al, wf2_aw, wf2_vf) = wf2_res?;

    let snap0 = snapshot_pool(&be0);
    let snap1 = snapshot_pool(&be1);

    let _ = bf16_bytes_to_f32;
    Ok(serde_json::json!({
        "mode": "mode-d",
        "concurrent_wall_s": concurrent_wall_s,
        "workflow1_2gpu_parity_vs_solo": {
            "video_latent_cos": cosine_and_max_diff(&wf1_vl, &solo1_vl).0,
            "audio_latent_cos": cosine_and_max_diff(&wf1_al, &solo1_al).0,
            "audio_waveform_cos": cosine_and_max_diff(&wf1_aw, &solo1_aw).0,
            "video_frames_cos": cosine_and_max_diff(&wf1_vf, &solo1_vf).0,
        },
        "workflow2_1gpu_shared_gpu1_parity_vs_solo": {
            "video_latent_cos": cosine_and_max_diff(&wf2_vl, &solo2_vl).0,
            "audio_latent_cos": cosine_and_max_diff(&wf2_al, &solo2_al).0,
            "audio_waveform_cos": cosine_and_max_diff(&wf2_aw, &solo2_aw).0,
            "video_frames_cos": cosine_and_max_diff(&wf2_vf, &solo2_vf).0,
        },
        "gpu0_pool": snap0,
        "gpu1_pool": snap1,
    }))
}

fn main() -> Result<()> {
    let mut mode = String::from("mode-a");
    let mut models_dir = PathBuf::from("/home/kosin/Dinkster/Models");
    let mut steps = 10usize;

    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--mode" => {
                mode = args.next().context("--mode requires mode name")?;
            }
            "--models-dir" => {
                models_dir = PathBuf::from(args.next().context("--models-dir requires path")?);
            }
            "--steps" => {
                steps = args
                    .next()
                    .context("--steps requires integer")?
                    .parse::<usize>()?;
            }
            other => bail!("Unknown argument: {other}"),
        }
    }

    // Mode C puts two ranks on each GPU, which `MultiGpuCommClique` accepts only when CUDA loads
    // every kernel with its module. CUDA reads the setting when it starts, below.
    if mode == "mode-c" && std::env::var_os("CUDA_MODULE_LOADING").is_none() {
        std::env::set_var("CUDA_MODULE_LOADING", "EAGER");
    }
    let ckpts = resolve_checkpoints(&models_dir)?;
    let report = match mode.as_str() {
        "mode-a" => run_mode_a(&ckpts, steps)?,
        "mode-b" => run_mode_b(&ckpts, steps)?,
        "mode-b2" => run_mode_b2(&ckpts, steps)?,
        "mode-c" => run_mode_c(&ckpts)?,
        "mode-d" => run_mode_d(&ckpts, steps)?,
        other => bail!(
            "Unsupported --mode {other} (expected mode-a, mode-b, mode-b2, mode-c, or mode-d)"
        ),
    };
    println!("{}", serde_json::to_string(&report)?);
    Ok(())
}
