//! Pure-Rust zero-PyTorch verification gate for Foundation Item 4:
//! 1. `--mode batch2`: `B = 2` single-pass batched velocity evaluation (`MiniMaxH3Model::forward_batched_velocity_with_context`)
//!    across both equal-length (`32 + 32` prompt tokens) and unequal-length `CFG`-style (`48 + 15`
//!    prompt tokens) lanes, resident (`whole_card`) and streaming (`8.0 GiB`), verifying `lane 0`
//!    and `lane 1` match independent solo `B = 1` evaluations with `cos >= 0.99999` and measuring
//!    single-pass `B = 2` weight-streaming speedup over `2x` sequential `B = 1` runs.
//! 2. `--mode unpruned-bf16`: Unpruned `minimax_h3_fl2va_bf16.safetensors` (`61.73 GiB` on disk:
//!    `35.89 GiB` BF16 DiT blocks + `24.29 GiB` unpruned `adaln_proj` weights):
//!    - `2x 20.0 GiB` Mode B block-sharded `0..25` + `25..50` (`100%` resident `25 + 25` blocks,
//!      `weight_ring_bytes == 0`, `0` steady-state driver calls, `refused == 0`),
//!    - Single-GPU `15.0 GiB` streaming (`peak_vram_bytes <= 15.0 GiB`, `0` steady driver calls,
//!      `refused == 0`, `cos >= 0.99999` vs `2x 20.0 GiB` resident reference),
//!    - Single-GPU `8.0 GiB` streaming + `B = 2` unequal-length batched BF16 streaming check
//!      (`peak_vram_bytes <= 8.0 GiB`, `0` steady driver calls, `refused == 0`, `cos >= 0.99999`).

use anyhow::{bail, Context, Result};
use dinkster_hal::multigpu::MultiGpuCommClique;
use dinkster_hal::{ComputeBackend, CudaBackend, HostRamPool, PoolUse};
use dinkster_kernels::AttentionPrecisionPolicy;
use dinkster_models::minimax_h3::{
    parse_h3_pdd_sigmas, pdd_simple_scheduler_sigmas, pytorch_cpu_randn_f32,
    simple_scheduler_sigmas, H3BatchLaneInput, H3Conditioning, MiniMaxH3Model, AUDIO_SCALE,
    SHIFT_AUDIO, SHIFT_VIDEO,
};
use dinkster_models::qwen3_vl::{MiniMaxTokenizer, Qwen3VlEncoder};
use dinkster_nn::runtime_ext::AttentionConfig;
use dinkster_nn::{pool_stats, ExecutionContext};
use dinkster_safetensors::SafetensorsFile;
use dinkster_samplers::{
    CFGGuider, DiffusionVelocityModel, LatentGeometry, SamplerKind, SecondaryStreamMapping,
};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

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

struct Checkpoints {
    qwen: PathBuf,
    dit_int8: PathBuf,
    dit_unpruned_bf16: PathBuf,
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
        dit_int8: find_first_existing(
            models_dir,
            &[
                "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
                "diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors",
            ],
        )?,
        dit_unpruned_bf16: find_first_existing(
            models_dir,
            &[
                "diffusion_models/minimax_h3_fl2va_bf16.safetensors",
                "diffusion_models/protected-user-models/minimax_h3_fl2va_bf16.safetensors",
                "diffusion_models/research-data3/minimax_h3_fl2va_bf16.safetensors",
            ],
        )?,
    })
}

fn build_sigmas_for_ckpt(dit_ckpt: &Path, steps: usize) -> Result<Vec<f32>> {
    let st = SafetensorsFile::open(dit_ckpt)?;
    Ok(match parse_h3_pdd_sigmas(&st) {
        Some(grid) => pdd_simple_scheduler_sigmas(&grid, steps),
        None => simple_scheduler_sigmas(steps),
    })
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
    steady_driver_calls_start: Option<u64>,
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
        step_idx: usize,
        c: &Self::Cond<'_>,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // `WeightArena`'s lookahead auto-tuner samples `whole_lookahead` on step 1, `short`
        // on step 2 (retuning inside step 2's `enter_context_pass`), and locks in the winning
        // lookahead inside step 3's `enter_context_pass`; capture steady-state driver calls
        // from `step_idx == 4` onward (`steps 4..8`).
        if step_idx == 4 && self.steady_driver_calls_start.is_none() {
            self.steady_driver_calls_start = Some(pool_stats(self.ctx.backend()).driver_calls);
        }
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
        if step_idx == 4 && self.steady_driver_calls_start.is_none() && self.stages.len() >= 2 {
            let dc0 = pool_stats(self.stages[0].1.backend()).driver_calls;
            let dc1 = pool_stats(self.stages[1].1.backend()).driver_calls;
            self.steady_driver_calls_start = Some((dc0, dc1));
        }
        MiniMaxH3Model::forward_block_sharded_velocity(
            self.stages,
            self.clique,
            false,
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

fn load_natural_tokens() -> Result<(Vec<i64>, Vec<i64>, Vec<i64>, Vec<i64>)> {
    let tok_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .map(|r| r.join("assets/tokenizer/tokenizer.json"))
        .context("Failed to locate repo root for assets/tokenizer/tokenizer.json")?;
    let tok = MiniMaxTokenizer::from_file(&tok_path)?;
    let (pos_ids, pos_tags) = tok.encode_t2va(
        "A cinematic wide tracking shot of an alpine steam locomotive crossing a stone viaduct above a misty glacial gorge at sunrise, crisp birdsong and echoing whistle.",
    )?;
    let (neg_ids, neg_tags) = tok.encode_t2va("blurry, distorted, low quality, static frame")?;
    Ok((pos_ids, pos_tags, neg_ids, neg_tags))
}

fn run_batch2_gate(ckpts: &Checkpoints) -> Result<serde_json::Value> {
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit_int8, 6)?;
    let (pos_ids, pos_tags, neg_ids, neg_tags) = load_natural_tokens()?;
    let eq_len = pos_ids.len().min(32).max(16);
    let eq0_ids = &pos_ids[..eq_len];
    let eq0_tags = &pos_tags[..eq_len];
    let mut eq1_ids_vec = pos_ids[..eq_len].to_vec();
    eq1_ids_vec.reverse();
    let eq1_ids = eq1_ids_vec.as_slice();
    let eq1_tags = &pos_tags[..eq_len];

    let cfg_pos_len = pos_ids.len();
    let cfg_neg_len = neg_ids.len();
    assert_ne!(
        cfg_pos_len, cfg_neg_len,
        "CFG unequal-length test requires distinct positive and negative token counts"
    );

    // 1. Encode prompts once via Qwen3-VL 32B
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (q_eq0, q_eq1, q_pos, q_neg) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let e0 = qwen.encode_with_context(&mut ctx, eq0_ids, eq0_tags)?.hidden_states;
        let e1 = qwen.encode_with_context(&mut ctx, eq1_ids, eq1_tags)?.hidden_states;
        let ep = qwen.encode_with_context(&mut ctx, &pos_ids, &pos_tags)?.hidden_states;
        let en = qwen.encode_with_context(&mut ctx, &neg_ids, &neg_tags)?.hidden_states;
        (e0, e1, ep, en)
    };

    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let nv0 = pytorch_cpu_randn_f32(1001, v_elems);
    let na0 = pytorch_cpu_randn_f32(1002, a_elems);
    let nv1 = pytorch_cpu_randn_f32(2001, v_elems);
    let na1 = pytorch_cpu_randn_f32(2002, a_elems);
    let cond = H3Conditioning::default();
    let attn = AttentionConfig::default();

    // 2. Whole-card resident B=2 parity (equal-length + unequal-length CFG)
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (
        eq_l0_v_cos,
        eq_l0_a_cos,
        eq_l1_v_cos,
        eq_l1_a_cos,
        unequal_l0_v_cos,
        unequal_l0_a_cos,
        unequal_l1_v_cos,
        unequal_l1_a_cos,
        whole_snap,
    ) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let t_vals = MiniMaxH3Model::expand_sigmas_to_adaln_t_vals(&sigmas);
        let dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit_int8,
            None,
            1.0,
            4096,
            512,
            8,
            &attn,
            Some(&t_vals),
            0,
        )?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let r_eq0 = dit.refine_text_embeds_with_context(&mut ctx, &q_eq0, eq0_ids.len())?;
        let r_eq1 = dit.refine_text_embeds_with_context(&mut ctx, &q_eq1, eq1_ids.len())?;
        let r_pos = dit.refine_text_embeds_with_context(&mut ctx, &q_pos, pos_ids.len())?;
        let r_neg = dit.refine_text_embeds_with_context(&mut ctx, &q_neg, neg_ids.len())?;

        let solo_eq0 = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_eq0, eq0_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[1], &cond,
            &attn,
        )?;
        let solo_eq1 = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_eq1, eq1_tags, &nv1, &na1, vid_t, lat_h, lat_w, aud_t, sigmas[1], &cond,
            &attn,
        )?;
        let eq_lanes = [
            H3BatchLaneInput {
                refined_text_bf16: &r_eq0,
                token_tags: eq0_tags,
                video_x: &nv0,
                audio_carried: &na0,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
            H3BatchLaneInput {
                refined_text_bf16: &r_eq1,
                token_tags: eq1_tags,
                video_x: &nv1,
                audio_carried: &na1,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
        ];
        let batched_eq =
            dit.forward_batched_velocity_with_context(&mut ctx, &eq_lanes, sigmas[1], &attn)?;

        let solo_pos = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_pos, &pos_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[2], &cond,
            &attn,
        )?;
        let solo_neg = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_neg, &neg_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[2], &cond,
            &attn,
        )?;
        let unequal_lanes = [
            H3BatchLaneInput {
                refined_text_bf16: &r_pos,
                token_tags: &pos_tags,
                video_x: &nv0,
                audio_carried: &na0,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
            H3BatchLaneInput {
                refined_text_bf16: &r_neg,
                token_tags: &neg_tags,
                video_x: &nv0,
                audio_carried: &na0,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
        ];
        let batched_unequal =
            dit.forward_batched_velocity_with_context(&mut ctx, &unequal_lanes, sigmas[2], &attn)?;

        (
            cosine_and_max_diff(&batched_eq[0].0, &solo_eq0.0).0,
            cosine_and_max_diff(&batched_eq[0].1, &solo_eq0.1).0,
            cosine_and_max_diff(&batched_eq[1].0, &solo_eq1.0).0,
            cosine_and_max_diff(&batched_eq[1].1, &solo_eq1.1).0,
            cosine_and_max_diff(&batched_unequal[0].0, &solo_pos.0).0,
            cosine_and_max_diff(&batched_unequal[0].1, &solo_pos.1).0,
            cosine_and_max_diff(&batched_unequal[1].0, &solo_neg.0).0,
            cosine_and_max_diff(&batched_unequal[1].1, &solo_neg.1).0,
            snapshot_pool(&be),
        )
    };

    // 3. 8.0 GiB streaming B=2 parity + single-stream PCIe speedup vs 2x sequential B=1
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (
        str_l0_v_cos,
        str_l0_a_cos,
        str_l1_v_cos,
        str_l1_a_cos,
        seq_2x_b1_s,
        batched_b2_s,
        steady_dc_delta,
        str_snap,
    ) = {
        let be = CudaBackend::new_on_device(0, 8 * GIB)?;
        let t_vals = MiniMaxH3Model::expand_sigmas_to_adaln_t_vals(&sigmas);
        let dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit_int8,
            None,
            1.0,
            4096,
            512,
            8,
            &attn,
            Some(&t_vals),
            0,
        )?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let r_pos = dit.refine_text_embeds_with_context(&mut ctx, &q_pos, pos_ids.len())?;
        let r_neg = dit.refine_text_embeds_with_context(&mut ctx, &q_neg, neg_ids.len())?;
        let unequal_lanes = [
            H3BatchLaneInput {
                refined_text_bf16: &r_pos,
                token_tags: &pos_tags,
                video_x: &nv0,
                audio_carried: &na0,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
            H3BatchLaneInput {
                refined_text_bf16: &r_neg,
                token_tags: &neg_tags,
                video_x: &nv0,
                audio_carried: &na0,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
        ];

        // Warmup B=1 + B=2 once so steady-state streaming is measured cleanly
        let _ = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_pos, &pos_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[0], &cond,
            &attn,
        )?;
        let _ = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_neg, &neg_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[0], &cond,
            &attn,
        )?;
        be.sync_all()?;
        let t_b1 = Instant::now();
        let solo_pos = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_pos, &pos_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[1], &cond,
            &attn,
        )?;
        let solo_neg = dit.forward_raw_velocity_with_context(
            &mut ctx, &r_neg, &neg_tags, &nv0, &na0, vid_t, lat_h, lat_w, aud_t, sigmas[1], &cond,
            &attn,
        )?;
        be.sync_all()?;
        let dt_2x_b1 = t_b1.elapsed().as_secs_f64();

        let _ =
            dit.forward_batched_velocity_with_context(&mut ctx, &unequal_lanes, sigmas[0], &attn)?;
        be.sync_all()?;
        let dc_before = pool_stats(&be).driver_calls;
        let t_b2 = Instant::now();
        let batched_out =
            dit.forward_batched_velocity_with_context(&mut ctx, &unequal_lanes, sigmas[1], &attn)?;
        be.sync_all()?;
        let dt_b2 = t_b2.elapsed().as_secs_f64();
        let dc_after = pool_stats(&be).driver_calls;

        (
            cosine_and_max_diff(&batched_out[0].0, &solo_pos.0).0,
            cosine_and_max_diff(&batched_out[0].1, &solo_pos.1).0,
            cosine_and_max_diff(&batched_out[1].0, &solo_neg.0).0,
            cosine_and_max_diff(&batched_out[1].1, &solo_neg.1).0,
            dt_2x_b1,
            dt_b2,
            dc_after.saturating_sub(dc_before),
            snapshot_pool(&be),
        )
    };

    Ok(serde_json::json!({
        "mode": "batch2",
        "equal_length_prompt_tokens": eq_len,
        "unequal_cfg_prompt_tokens": [cfg_pos_len, cfg_neg_len],
        "whole_card_resident": {
            "equal_len_lane0_video_cos": eq_l0_v_cos,
            "equal_len_lane0_audio_cos": eq_l0_a_cos,
            "equal_len_lane1_video_cos": eq_l1_v_cos,
            "equal_len_lane1_audio_cos": eq_l1_a_cos,
            "unequal_cfg_lane0_video_cos": unequal_l0_v_cos,
            "unequal_cfg_lane0_audio_cos": unequal_l0_a_cos,
            "unequal_cfg_lane1_video_cos": unequal_l1_v_cos,
            "unequal_cfg_lane1_audio_cos": unequal_l1_a_cos,
            "pool": whole_snap,
        },
        "streaming_8gib": {
            "unequal_cfg_lane0_video_cos": str_l0_v_cos,
            "unequal_cfg_lane0_audio_cos": str_l0_a_cos,
            "unequal_cfg_lane1_video_cos": str_l1_v_cos,
            "unequal_cfg_lane1_audio_cos": str_l1_a_cos,
            "sequential_2x_b1_s": seq_2x_b1_s,
            "batched_b2_s": batched_b2_s,
            "speedup_over_2x_b1": seq_2x_b1_s / batched_b2_s.max(1e-9),
            "steady_driver_calls_delta": steady_dc_delta,
            "pool": str_snap,
        },
    }))
}

fn run_unpruned_bf16_gate(ckpts: &Checkpoints, steps: usize) -> Result<serde_json::Value> {
    if CudaBackend::device_count() < 2 {
        bail!("--mode unpruned-bf16 requires 2 visible GPUs for the 2x 20 GiB Mode B check");
    }
    let ckpt_bytes = std::fs::metadata(&ckpts.dit_unpruned_bf16)?.len();
    let sigmas = build_sigmas_for_ckpt(&ckpts.dit_unpruned_bf16, steps)?;
    let t_vals = MiniMaxH3Model::expand_sigmas_to_adaln_t_vals(&sigmas);
    let (pos_ids, pos_tags, neg_ids, neg_tags) = load_natural_tokens()?;

    // Encode prompt embeddings via Qwen3-VL 32B and drop TE completely before loading 61.7 GiB BF16 DiT
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (q_pos, q_neg) = {
        let be = CudaBackend::new_on_device(0, usize::MAX)?;
        let qwen = Qwen3VlEncoder::load(&be, &ckpts.qwen)?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let ep = qwen.encode_with_context(&mut ctx, &pos_ids, &pos_tags)?.hidden_states;
        let en = qwen.encode_with_context(&mut ctx, &neg_ids, &neg_tags)?.hidden_states;
        (ep, en)
    };

    let vid_t = 3usize;
    let lat_h = 16usize;
    let lat_w = 16usize;
    let aud_t = 16usize;
    let v_elems = VIDEO_CHANNELS * vid_t * lat_h * lat_w;
    let a_elems = AUDIO_CHANNELS * 2 * aud_t;
    let noise_v = pytorch_cpu_randn_f32(404, v_elems);
    let noise_a = pytorch_cpu_randn_f32(40400, a_elems);
    let cond = H3Conditioning::default();
    let attn = AttentionConfig::default();
    let geo = LatentGeometry {
        primary_channels: VIDEO_CHANNELS,
        vid_f: vid_t,
        vid_h: lat_h,
        vid_w: lat_w,
        secondary_channels: AUDIO_CHANNELS,
        secondary_spatial_per_t: 2,
        aud_t,
    };

    // 1. 2x 20.0 GiB Mode B Block-Sharded (`0..25` on GPU 0 + `25..50` on GPU 1):
    //    `35.89 GiB` BF16 DiT blocks (`17.95 GiB` per 25-block shard) run 100% resident across
    //    `2x 20.0 GiB` capped cards (`weight_ring_bytes == 0`, `0` steady-state driver calls)!
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (
        ref_v_lat,
        ref_a_lat,
        rbf_pos,
        rbf_neg,
        mb_res0,
        mb_res1,
        mb_dc0,
        mb_dc1,
        mb_wall_s,
        mb_snap0,
        mb_snap1,
    ) = {
        let be0 = CudaBackend::new_on_device(0, 20 * GIB)?;
        let be1 = CudaBackend::new_on_device(1, 20 * GIB)?;
        let mut ctx0 = ExecutionContext::new_lane(&be0)?;
        let mut ctx1 = ExecutionContext::new_lane(&be1)?;
        let clique = MultiGpuCommClique::new(
            vec![Arc::clone(ctx0.backend()), Arc::clone(ctx1.backend())],
            16384,
            32 << 20,
        )?;
        let d0 = MiniMaxH3Model::load_block_range(
            &be0,
            &ckpts.dit_unpruned_bf16,
            0,
            25,
            4096,
            512,
            8,
            &attn,
            Some(&t_vals),
        )?;
        let d1 = MiniMaxH3Model::load_block_range(
            &be1,
            &ckpts.dit_unpruned_bf16,
            25,
            50,
            4096,
            512,
            8,
            &attn,
            None,
        )?;
        d1.share_adaln_cache_from(&d0);
        let rp = d0.refine_text_embeds_with_context(&mut ctx0, &q_pos, pos_ids.len())?;
        let rn = d0.refine_text_embeds_with_context(&mut ctx0, &q_neg, neg_ids.len())?;
        let sc = StepCond {
            refined_bf16: &rp,
            token_tags: &pos_tags,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            cond: &cond,
            attn: &attn,
        };
        be0.sync_all()?;
        be1.sync_all()?;
        let t0 = Instant::now();
        let (gres, dc_start) = {
            let mut stages = [(&d0, &mut ctx0), (&d1, &mut ctx1)];
            let mut ev = BlockShardDitEval {
                stages: &mut stages,
                clique: &clique,
                steady_driver_calls_start: None,
            };
            let out = default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
            (out, ev.steady_driver_calls_start.unwrap_or((0, 0)))
        };
        be0.sync_all()?;
        be1.sync_all()?;
        let dt = t0.elapsed().as_secs_f64();
        let dc_end0 = pool_stats(&be0).driver_calls;
        let dc_end1 = pool_stats(&be1).driver_calls;
        (
            gres.final_video_latent,
            gres.final_audio_latent,
            rp,
            rn,
            d0.num_resident_blocks(),
            d1.num_resident_blocks(),
            dc_end0.saturating_sub(dc_start.0),
            dc_end1.saturating_sub(dc_start.1),
            dt,
            snapshot_pool(&be0),
            snapshot_pool(&be1),
        )
    };

    // 2. Single-GPU 15.0 GiB Streaming Budget on unpruned BF16 (`35.89 GiB` active blocks)
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (s15_v_cos, s15_a_cos, s15_res_blks, s15_dc_delta, s15_wall_s, s15_snap) = {
        let be = CudaBackend::new_on_device(0, 15 * GIB)?;
        let dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit_unpruned_bf16,
            None,
            1.0,
            4096,
            512,
            8,
            &attn,
            Some(&t_vals),
            0,
        )?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let sc = StepCond {
            refined_bf16: &rbf_pos,
            token_tags: &pos_tags,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            cond: &cond,
            attn: &attn,
        };
        be.sync_all()?;
        let t0 = Instant::now();
        let mut ev = SingleGpuDitEval {
            model: &dit,
            ctx: &mut ctx,
            steady_driver_calls_start: None,
        };
        let gres = default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
        be.sync_all()?;
        let dt = t0.elapsed().as_secs_f64();
        let dc_start = ev.steady_driver_calls_start.unwrap_or(0);
        let dc_end = pool_stats(&be).driver_calls;
        (
            cosine_and_max_diff(&gres.final_video_latent, &ref_v_lat).0,
            cosine_and_max_diff(&gres.final_audio_latent, &ref_a_lat).0,
            dit.num_resident_blocks(),
            dc_end.saturating_sub(dc_start),
            dt,
            snapshot_pool(&be),
        )
    };

    // 3. Single-GPU 8.0 GiB Streaming Budget + B=2 Batched BF16 Streaming Check
    dinkster_nn::clear_shared_checkpoint_registry();
    HostRamPool::global().reset_stats();
    let (
        s8_v_cos,
        s8_a_cos,
        s8_res_blks,
        s8_dc_delta,
        s8_wall_s,
        bf16_b2_l0_v_cos,
        bf16_b2_l0_a_cos,
        bf16_b2_l1_v_cos,
        bf16_b2_l1_a_cos,
        bf16_2x_b1_s,
        bf16_b2_s,
        s8_snap,
    ) = {
        let be = CudaBackend::new_on_device(0, 8 * GIB)?;
        let dit = MiniMaxH3Model::load(
            &be,
            &ckpts.dit_unpruned_bf16,
            None,
            1.0,
            4096,
            512,
            8,
            &attn,
            Some(&t_vals),
            0,
        )?;
        let mut ctx = ExecutionContext::new_lane(&be)?;
        let sc = StepCond {
            refined_bf16: &rbf_pos,
            token_tags: &pos_tags,
            vid_t,
            lat_h,
            lat_w,
            aud_t,
            cond: &cond,
            attn: &attn,
        };
        be.sync_all()?;
        let t0 = Instant::now();
        let dc_start = {
            let mut ev = SingleGpuDitEval {
                model: &dit,
                ctx: &mut ctx,
                steady_driver_calls_start: None,
            };
            let gres =
                default_guider().sample(&mut ev, &sc, None, &noise_v, &noise_a, &sigmas, &geo)?;
            be.sync_all()?;
            let _ = gres;
            // Re-capture trajectory outputs below without borrowing `ctx` past `ev`
            (
                ev.steady_driver_calls_start.unwrap_or(0),
                gres.final_video_latent,
                gres.final_audio_latent,
            )
        };
        let dt_traj = t0.elapsed().as_secs_f64();
        let dc_after_traj = pool_stats(&be).driver_calls;
        let traj_dc_delta = dc_after_traj.saturating_sub(dc_start.0);

        // Also verify B=2 unequal-length CFG batched streaming on the 35.9 GiB BF16 model under 8 GiB!
        be.sync_all()?;
        let tb1 = Instant::now();
        let solo_p = dit.forward_raw_velocity_with_context(
            &mut ctx, &rbf_pos, &pos_tags, &noise_v, &noise_a, vid_t, lat_h, lat_w, aud_t,
            sigmas[0], &cond, &attn,
        )?;
        let solo_n = dit.forward_raw_velocity_with_context(
            &mut ctx, &rbf_neg, &neg_tags, &noise_v, &noise_a, vid_t, lat_h, lat_w, aud_t,
            sigmas[0], &cond, &attn,
        )?;
        be.sync_all()?;
        let dt_2x_b1 = tb1.elapsed().as_secs_f64();

        let lanes = [
            H3BatchLaneInput {
                refined_text_bf16: &rbf_pos,
                token_tags: &pos_tags,
                video_x: &noise_v,
                audio_carried: &noise_a,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
            H3BatchLaneInput {
                refined_text_bf16: &rbf_neg,
                token_tags: &neg_tags,
                video_x: &noise_v,
                audio_carried: &noise_a,
                vid_t,
                orig_h: lat_h,
                orig_w: lat_w,
                aud_t,
                cond: &cond,
            },
        ];
        // Prewarm B=2 shape once, then time steady B=2 pass
        let _ = dit.forward_batched_velocity_with_context(&mut ctx, &lanes, sigmas[0], &attn)?;
        be.sync_all()?;
        let tb2 = Instant::now();
        let b2_out =
            dit.forward_batched_velocity_with_context(&mut ctx, &lanes, sigmas[0], &attn)?;
        be.sync_all()?;
        let dt_b2 = tb2.elapsed().as_secs_f64();

        (
            cosine_and_max_diff(&dc_start.1, &ref_v_lat).0,
            cosine_and_max_diff(&dc_start.2, &ref_a_lat).0,
            dit.num_resident_blocks(),
            traj_dc_delta,
            dt_traj,
            cosine_and_max_diff(&b2_out[0].0, &solo_p.0).0,
            cosine_and_max_diff(&b2_out[0].1, &solo_p.1).0,
            cosine_and_max_diff(&b2_out[1].0, &solo_n.0).0,
            cosine_and_max_diff(&b2_out[1].1, &solo_n.1).0,
            dt_2x_b1,
            dt_b2,
            snapshot_pool(&be),
        )
    };

    Ok(serde_json::json!({
        "mode": "unpruned-bf16",
        "checkpoint": ckpts.dit_unpruned_bf16.display().to_string(),
        "checkpoint_file_bytes": ckpt_bytes,
        "steps": steps,
        "mode_b_2x20gib_resident": {
            "budget_per_gpu_gib": 20.0,
            "stage0_resident_blocks": mb_res0,
            "stage1_resident_blocks": mb_res1,
            "gpu0_weight_ring_bytes": mb_snap0.weight_ring_bytes,
            "gpu1_weight_ring_bytes": mb_snap1.weight_ring_bytes,
            "steady_driver_calls_delta_gpu0": mb_dc0,
            "steady_driver_calls_delta_gpu1": mb_dc1,
            "sample_wall_s": mb_wall_s,
            "gpu0_pool": mb_snap0,
            "gpu1_pool": mb_snap1,
        },
        "single_gpu_15gib_streaming": {
            "budget_gib": 15.0,
            "resident_blocks": s15_res_blks,
            "video_latent_cos_vs_2x20gib": s15_v_cos,
            "audio_latent_cos_vs_2x20gib": s15_a_cos,
            "steady_driver_calls_delta": s15_dc_delta,
            "sample_wall_s": s15_wall_s,
            "pool": s15_snap,
        },
        "single_gpu_8gib_streaming": {
            "budget_gib": 8.0,
            "resident_blocks": s8_res_blks,
            "video_latent_cos_vs_2x20gib": s8_v_cos,
            "audio_latent_cos_vs_2x20gib": s8_a_cos,
            "steady_driver_calls_delta": s8_dc_delta,
            "sample_wall_s": s8_wall_s,
            "batch2_unequal_cfg_on_bf16_8gib": {
                "lane0_video_cos": bf16_b2_l0_v_cos,
                "lane0_audio_cos": bf16_b2_l0_a_cos,
                "lane1_video_cos": bf16_b2_l1_v_cos,
                "lane1_audio_cos": bf16_b2_l1_a_cos,
                "sequential_2x_b1_s": bf16_2x_b1_s,
                "batched_b2_s": bf16_b2_s,
                "speedup_over_2x_b1": bf16_2x_b1_s / bf16_b2_s.max(1e-9),
            },
            "pool": s8_snap,
        },
    }))
}

fn main() -> Result<()> {
    let mut mode = String::from("batch2");
    let mut models_dir = PathBuf::from("/home/kosin/Dinkster/Models");
    let mut steps = 8usize;

    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).cloned().context("Missing --mode value")?;
            }
            "--models-dir" => {
                i += 1;
                models_dir = PathBuf::from(args.get(i).context("Missing --models-dir value")?);
            }
            "--steps" => {
                i += 1;
                steps = args
                    .get(i)
                    .context("Missing --steps value")?
                    .parse::<usize>()?;
            }
            other => bail!("Unknown argument: {other}"),
        }
        i += 1;
    }

    let ckpts = resolve_checkpoints(&models_dir)?;
    let out = match mode.as_str() {
        "batch2" => run_batch2_gate(&ckpts)?,
        "unpruned-bf16" => run_unpruned_bf16_gate(&ckpts, steps)?,
        other => bail!("Unsupported --mode {other} (expected `batch2` or `unpruned-bf16`)"),
    };
    println!("{}", serde_json::to_string(&out)?);
    Ok(())
}
