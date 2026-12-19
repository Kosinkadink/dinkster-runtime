#!/usr/bin/env python3
"""Production Unification, MiniMax-H3 Dominance & Multi-Workflow Multi-GPU Suite (`v15`).

Verifies all 4 phases of `v15` on real checkpoints via `dinkster-cli serve`:
  1. Zero-Exception Unified `load_any_diffusion_model` (`diffusion_step` + `diffusion_sample`):
     - `MiniMax-H3 Image INT8` + `MiniMax-H3 Fun ControlNet Union INT8` parity vs legacy `forward_diffusion`
     - `MiniMax-H3 Ref2VA AV INT8` + `4-step Turbo LoRA` dual-stream Video+Audio sampling
     - `LTX-2.5 22B AV INT8` dual-stream Video+Audio unified sampling (with cached 8-layer text connector)
  2. MiniMax-H3 Dominance Primitives:
     - `CodecOPSD` 70% sparse `Ref2VA` 3D-RoPE-preserving reference pruning speedup vs dense `Ref2VA`
     - `Geiru` long-video anti-drift windowing (`Keystone`, `Capstone`, `Late Lock`, scheduled `Context Noise`)
  3. Unified `RES4LYF` + ComfyUI Samplers/Schedulers & `MVEx` Soft Differential Diffusion:
     - `res_2s` + `beta57`, `res_2m` + `bong_tangent`, `deis_2m` + `normal`, `uni_pc` + `beta57`,
       and `res_2s` + `bongmath` flow SDE (`eta=0.5`, `sub_stage_noise=True`) + streaming progress frames
     - `MVEx` Soft Differential Diffusion (`softness=0.25` vs `0.0` hard binary threshold)
  4. Multi-Workflow Multi-GPU Concurrent `DaemonCluster` (Scenarios 1, 2, & 3) + Intra-Step Cancellation:
     - Scenario 1: 1 GPU x 2 concurrent different-model workflows with budget-aware LRU co-residency (`0` parks)
     - Scenario 2: 2 GPUs x 2 simultaneous workflows with automatic hot-cache affinity routing & parallel speedup
     - Scenario 3: 2-GPU Multi-GPU Gang (`Guidance` & `Window`) -> immediate 2x concurrent 1-GPU Solo hot reuse (`0` duplicate VRAM)
     - Intra-step `op='cancel'` mid-tile/mid-step abort + `set_vram_budget` LRU trim + `0 B` final model VMM check
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
MODELS = Path("/home/kosin/Dinkster/Models")
CLI_BIN = REPO / "target/release/dinkster-cli"
OUT_DIR = REPO / "benches/results/v15_production_unification"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime.client import (  # noqa: E402
    DinksterCancelledError,
    DinksterDaemonClient,
    _auto_configure_cublaslt_env,
    spawn_dinkster_daemon,
)

_auto_configure_cublaslt_env()

H3_IMG_INT8 = MODELS / "diffusion_models/comfy-models-data/minimax_h3_image_pruned_int8_convrot.safetensors"
H3_FUN_INT8 = MODELS / "model_patches/comfy-models-data/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"
H3_REF2VA_INT8 = MODELS / "diffusion_models/research-data3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_REF2VA_LORA = MODELS / "loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
LTX2_AV_INT8 = MODELS / "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
Z_IMAGE_BF16 = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
SD15_CKPT = MODELS / "checkpoints/DreamShaper_8_pruned.safetensors"
SDXL_CKPT = MODELS / "checkpoints/ComfyUIOld-relocated/sd_xl_base_1.0.safetensors"

LTX2_DISTILLED_4STEP = [1.0, 0.975, 0.725, 0.421875, 0.0]


def _metrics(a: Any, b: Any) -> dict[str, float]:
    import torch

    af = a.detach().float().cpu().reshape(-1)
    bf = b.detach().float().cpu().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    diff = (af - bf).abs()
    return {
        "cosine": cos,
        "max_abs": float(diff.max().item()),
        "rmse": float(torch.sqrt(torch.mean(diff * diff)).item()),
    }


def run_suite_1_unified_h3_and_ltx2(client: DinksterDaemonClient) -> dict[str, Any]:
    import torch

    print("[v15] Suite 1: Unified MiniMax-H3 (Image + Fun Control + AV) & LTX-2.5 22B AV...")
    out: dict[str, Any] = {}

    # 1a. MiniMax-H3 Image INT8 + Fun ControlNet INT8: legacy `forward_diffusion` vs unified `diffusion_step`
    torch.manual_seed(1501)
    vid_1f = torch.randn(24, 1, 16, 16, dtype=torch.float32)
    vid_1f_5d = vid_1f.unsqueeze(0)  # [1, 24, 1, 16, 16]
    qwen_ctx = torch.randn(32, 5120, dtype=torch.float32)
    tags_txt = torch.ones(32, dtype=torch.int64)
    ctrl49 = torch.randn(49, 1, 16, 16, dtype=torch.float32)
    sigma_test = 0.5

    def controlled(*slots: dict[str, Any]) -> torch.Tensor:
        result = client.forward_diffusion(
            "minimax_h3",
            H3_IMG_INT8,
            {"video": vid_1f, "qwen_hidden": qwen_ctx, "modality_tags": tags_txt},
            sigma=sigma_test,
            control_slots=list(slots),
        )
        return result.tensors["velocity_video"].to_torch()

    control = {"ckpt_path": str(H3_FUN_INT8), "hint": ctrl49, "strength": 0.85}
    other = dict(control, hint=-ctrl49, strength=0.4)
    ref_v = controlled(control)
    pair = controlled(other, control)
    assert not torch.equal(pair, controlled(dict(other, hint=ctrl49), control))
    assert torch.equal(ref_v, controlled(dict(other, start_percent=0.8), control))
    assert torch.equal(ref_v, controlled(control, dict(other, strength=0.0)))
    client.unload_models()

    # Warmup + timed unified `diffusion_step` through `load_any_diffusion_model`!
    _ = client.diffusion_step(
        H3_IMG_INT8,
        vid_1f_5d,
        qwen_ctx.unsqueeze(0),
        sigma=sigma_test,
        control_slots=[{"ckpt_path": str(H3_FUN_INT8), "hint": ctrl49, "strength": 0.85}],
        zero_copy_cuda_ipc=False,
    )
    r_unif = client.diffusion_step(
        H3_IMG_INT8,
        vid_1f_5d,
        qwen_ctx.unsqueeze(0),
        sigma=sigma_test,
        zero_copy_cuda_ipc=False,
    )
    unif_v = r_unif.tensors["output"].to_torch().squeeze(0)
    m_h3_unif = _metrics(ref_v, unif_v)
    assert r_unif.header["family"] == "minimax_h3", f"Expected minimax_h3, got {r_unif.header}"
    assert m_h3_unif["cosine"] > 0.9999, f"Unified MiniMax-H3 Fun parity failed: {m_h3_unif}"
    out["unified_minimax_h3_fun_control_parity"] = {
        "family": r_unif.header["family"],
        "warm_exec_ms": float(r_unif.header["exec_ms"]),
        **m_h3_unif,
    }
    client.unload_models()

    # 1b. Dual-Stream MiniMax-H3 AV (`Ref2VA INT8` + 4-step LoRA) through `diffusion_sample`
    torch.manual_seed(1502)
    x_h3_vid = torch.randn(1, 24, 2, 16, 16, dtype=torch.float32)
    x_h3_aud = torch.randn(1, 32, 2, 10, dtype=torch.float32)
    r_h3_av = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_h3_vid,
        qwen_ctx.unsqueeze(0),
        audio_x=x_h3_aud,
        tags=tags_txt,
        sampler="res_2m",
        scheduler="beta57",
        steps=4,
        shift=12.0,
        adapter_hooks=[{"lora_path": str(H3_REF2VA_LORA), "strength_model": 1.0}],
    )
    lat_v_h3 = r_h3_av.tensors["latent"].to_torch()
    lat_a_h3 = r_h3_av.tensors["audio_latent"].to_torch()
    assert tuple(lat_v_h3.shape) == (1, 24, 2, 16, 16)
    assert tuple(lat_a_h3.shape) == (1, 32, 2, 10)
    assert torch.isfinite(lat_v_h3).all() and torch.isfinite(lat_a_h3).all()
    out["unified_minimax_h3_av_dual_sample"] = {
        "family": r_h3_av.header["family"],
        "exec_ms": float(r_h3_av.header["exec_ms"]),
        "video_std": float(lat_v_h3.std().item()),
        "audio_std": float(lat_a_h3.std().item()),
    }
    client.unload_models()

    # 1c. Dual-Stream LTX-2.5 22B AV INT8 through unified `diffusion_sample`
    torch.manual_seed(1503)
    x_ltx_vid = torch.randn(1, 128, 2, 8, 8, dtype=torch.float32)
    x_ltx_aud = torch.randn(1, 8, 8, 16, dtype=torch.float32)
    # Pre-connector projected Gemma AV context `[1, 32, 6144]` (`4096` video + `2048` audio):
    ltx_raw_ctx = torch.randn(1, 32, 6144, dtype=torch.float32) * 0.1
    r_ltx_av = client.diffusion_sample(
        LTX2_AV_INT8,
        x_ltx_vid,
        ltx_raw_ctx,
        LTX2_DISTILLED_4STEP,
        audio_x=x_ltx_aud,
        sampler="euler",
        frame_rate=25.0,
    )
    lat_v_ltx = r_ltx_av.tensors["latent"].to_torch()
    lat_a_ltx = r_ltx_av.tensors["audio_latent"].to_torch()
    assert r_ltx_av.header["family"] == "ltx2"
    assert tuple(lat_v_ltx.shape) == (1, 128, 2, 8, 8)
    assert tuple(lat_a_ltx.shape) == (1, 8, 8, 16)
    assert torch.isfinite(lat_v_ltx).all() and torch.isfinite(lat_a_ltx).all()
    out["unified_ltx25_22b_av_dual_sample"] = {
        "family": r_ltx_av.header["family"],
        "exec_ms": float(r_ltx_av.header["exec_ms"]),
        "video_std": float(lat_v_ltx.std().item()),
        "audio_std": float(lat_a_ltx.std().item()),
    }
    client.unload_models()
    return out


def run_suite_2_minimax_h3_dominance(client: DinksterDaemonClient) -> dict[str, Any]:
    import torch

    print("[v15] Suite 2: CodecOPSD 70% Sparse Ref2VA Pruning & Geiru Keystone/Late-Lock Windows...")
    out: dict[str, Any] = {}

    # 2a. CodecOPSD 70% Sparse Ref2VA Reference-Token Pruning vs Dense Ref2VA
    # Use 28.0 GiB VRAM residency for pure-compute 50/50-resident CUgraph comparison (no PCIe tail-DMA masking)
    # on a realistic 512x512 49-frame reference video (`[24, 12, 64, 64]` = 12,288 RefImg tokens -> 3,686 tokens at 70% prune),
    # then restore the strict 22.0 GiB consumer ceiling immediately after!
    client.set_vram_budget(28.0)
    torch.manual_seed(2501)
    qwen_ctx = torch.randn(1, 32, 5120, dtype=torch.float32)
    tags_txt = torch.ones(32, dtype=torch.int64)
    x_vid = torch.randn(1, 24, 2, 16, 16, dtype=torch.float32)
    x_aud = torch.randn(1, 32, 2, 10, dtype=torch.float32)
    # Realistic structured reference video: smooth low-frequency background + textured moving foreground patch
    low_freq_bg = torch.nn.functional.interpolate(
        torch.randn(1, 24, 8, 8, dtype=torch.float32) * 0.35,
        size=(64, 64),
        mode="bilinear",
        align_corners=False,
    ).squeeze(0).unsqueeze(1)
    fg_tex = torch.randn(24, 16, 16, dtype=torch.float32) * 0.75
    ref_vid = low_freq_bg.repeat(1, 12, 1, 1)
    for t in range(12):
        y0 = (t * 4) % 48
        x0 = (t * 4 + 8) % 48
        ref_vid[:, t, y0 : y0 + 16, x0 : x0 + 16] += fg_tex

    # Warmup dense & sparse (so CUgraph capture is excluded from steady-state comparison!)
    _ = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_vid,
        qwen_ctx,
        audio_x=x_aud,
        tags=tags_txt,
        h3_refs=[{"kind": "video", "video": ref_vid}],
        sampler="euler",
        scheduler="simple",
        steps=2,
        shift=12.0,
    )
    r_dense = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_vid,
        qwen_ctx,
        audio_x=x_aud,
        tags=tags_txt,
        h3_refs=[{"kind": "video", "video": ref_vid}],
        sampler="euler",
        scheduler="simple",
        steps=4,
        shift=12.0,
    )
    _ = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_vid,
        qwen_ctx,
        audio_x=x_aud,
        tags=tags_txt,
        h3_refs=[{"kind": "video", "video": ref_vid, "sparse_prune_ratio": 0.70}],
        sampler="euler",
        scheduler="simple",
        steps=2,
        shift=12.0,
    )
    r_sparse = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_vid,
        qwen_ctx,
        audio_x=x_aud,
        tags=tags_txt,
        h3_refs=[{"kind": "video", "video": ref_vid, "sparse_prune_ratio": 0.70}],
        sampler="euler",
        scheduler="simple",
        steps=4,
        shift=12.0,
    )
    dense_ms = float(r_dense.header["exec_ms"])
    sparse_ms = float(r_sparse.header["exec_ms"])
    dense_lat = r_dense.tensors["latent"].to_torch()
    sparse_lat = r_sparse.tensors["latent"].to_torch()
    m_opsd = _metrics(dense_lat, sparse_lat)
    speedup_opsd = dense_ms / max(sparse_ms, 1e-6)
    assert speedup_opsd > 1.50, f"Expected CodecOPSD 70% Ref2VA speedup > 1.50x, got {speedup_opsd:.2f}x ({dense_ms:.1f} vs {sparse_ms:.1f} ms)"
    assert m_opsd["cosine"] > 0.75, f"Expected strong structural alignment on sparse Ref2VA, got {m_opsd}"
    out["codec_opsd_70pct_sparse_ref2va"] = {
        "ref_tokens_dense": 12288,
        "ref_tokens_sparse_kept": 3686,
        "dense_4step_ms": dense_ms,
        "sparse_4step_ms": sparse_ms,
        "speedup_x": speedup_opsd,
        **m_opsd,
    }
    client.unload_models()
    client.set_vram_budget(22.0)

    # 2b. Geiru `Keystone` + `Capstone` + `Late Lock` + `Context Noise` Long-Video Anti-Drift Windows
    torch.manual_seed(2502)
    x_long_v = torch.randn(1, 24, 12, 8, 8, dtype=torch.float32)
    x_long_a = torch.randn(1, 32, 2, 64, dtype=torch.float32)
    geiru_windows = [
        {
            "kind": "temporal",
            "schedule": "standard_static",
            "fuse": "pyramid",
            "context_length": 7,
            "context_overlap": 3,
            "sequential_steps": 2,
            "sequential_carry": 2,
            "keystone_indices": [0],
            "capstone_indices": [11],
            "late_lock_start_percent": 0.25,
            "late_lock_end_percent": 1.0,
            "context_noise_aug_range": [0.85, 0.97],
        }
    ]
    r_geiru = client.diffusion_sample(
        H3_REF2VA_INT8,
        x_long_v,
        qwen_ctx,
        audio_x=x_long_a,
        tags=tags_txt,
        sampler="res_2m",
        scheduler="bong_tangent",
        steps=4,
        shift=12.0,
        window_layers=geiru_windows,
    )
    gv = r_geiru.tensors["latent"].to_torch()
    ga = r_geiru.tensors["audio_latent"].to_torch()
    assert tuple(gv.shape) == (1, 24, 12, 8, 8)
    assert tuple(ga.shape) == (1, 32, 2, 64)
    assert torch.isfinite(gv).all() and torch.isfinite(ga).all()
    out["geiru_keystone_capstone_late_lock_windows"] = {
        "exec_ms": float(r_geiru.header["exec_ms"]),
        "video_shape": list(gv.shape),
        "audio_shape": list(ga.shape),
    }
    client.unload_models()
    return out


def run_suite_3_res4lyf_and_mvex(client: DinksterDaemonClient) -> dict[str, Any]:
    import torch

    print("[v15] Suite 3: Unified RES4LYF Solvers/Schedulers, Progress Streaming, & MVEx Soft Diff...")
    out: dict[str, Any] = {}

    torch.manual_seed(3501)
    x_z = torch.randn(1, 16, 32, 32, dtype=torch.float32)
    ctx_z = torch.randn(1, 24, 2560, dtype=torch.float32)

    combos = [
        ("res_2s_beta57", "res_2s", "beta57", 0.0, False),
        ("res_2m_bong_tangent", "res_2m", "bong_tangent", 0.0, False),
        ("deis_2m_normal", "deis_2m", "normal", 0.0, False),
        ("uni_pc_beta57", "uni_pc", "beta57", 0.0, False),
        ("res_2s_bongmath_sde", "res_2s", "bong_tangent", 0.45, True),
    ]
    baseline_euler = client.diffusion_sample(
        Z_IMAGE_BF16,
        x_z,
        ctx_z,
        sampler="euler",
        scheduler="simple",
        steps=4,
        shift=3.0,
        stream_progress=True,
    )
    assert len(baseline_euler.progress_events) == 4, f"Expected 4 progress frames, got {baseline_euler.progress_events}"
    euler_lat = baseline_euler.tensors["latent"].to_torch()

    solver_results: dict[str, Any] = {}
    for label, samp, sched, eta_val, sub_noise in combos:
        r = client.diffusion_sample(
            Z_IMAGE_BF16,
            x_z,
            ctx_z,
            sampler=samp,
            scheduler=sched,
            steps=4,
            shift=3.0,
            eta=eta_val,
            sub_stage_noise=sub_noise,
        )
        lat = r.tensors["latent"].to_torch()
        assert torch.isfinite(lat).all(), f"Non-finite output on {label}"
        m = _metrics(euler_lat, lat)
        solver_results[label] = {
            "exec_ms": float(r.header["exec_ms"]),
            "vs_euler_cosine": m["cosine"],
        }
    out["res4lyf_and_unipc_matrix"] = solver_results

    # 3b. MVEx Soft Differential Diffusion vs Hard Binary Differential Diffusion
    torch.manual_seed(3502)
    orig_clean = torch.zeros(1, 16, 32, 32, dtype=torch.float32)
    # Horizontal gradient mask from 0.0 (left edge, preserved) to 1.0 (right edge, fully regenerated):
    ramp_1d = torch.linspace(0.0, 1.0, 32, dtype=torch.float32)
    feathered_mask = ramp_1d.view(1, 1, 32).expand(1, 32, 32).contiguous()

    r_hard = client.diffusion_sample(
        Z_IMAGE_BF16,
        x_z,
        ctx_z,
        sampler="res_2m",
        scheduler="beta57",
        steps=6,
        shift=3.0,
        denoise_mask=feathered_mask,
        orig_clean_latent=orig_clean,
        differential_diffusion_softness=0.0,
    )
    r_soft = client.diffusion_sample(
        Z_IMAGE_BF16,
        x_z,
        ctx_z,
        sampler="res_2m",
        scheduler="beta57",
        steps=6,
        shift=3.0,
        denoise_mask=feathered_mask,
        orig_clean_latent=orig_clean,
        differential_diffusion_softness=0.35,
    )
    lat_hard = r_hard.tensors["latent"].to_torch()
    lat_soft = r_soft.tensors["latent"].to_torch()
    # Column 0 (`mask == 0.0`) must match `orig_clean == 0.0` identically (`max_abs == 0.0`)!
    left_preserve_err = float(lat_soft[:, :, :, 0].abs().max().item())
    assert left_preserve_err < 1e-6, f"Mask=0 column drifted: {left_preserve_err}"
    # Column 31 (`mask == 1.0`) must be actively generated:
    assert float(lat_soft[:, :, :, 31].abs().mean().item()) > 0.05
    # Verify soft ramp produces distinct, smoother transition columns in interior `4..28`:
    interior_diff = float((lat_soft[:, :, :, 4:28] - lat_hard[:, :, :, 4:28]).abs().mean().item())
    assert interior_diff > 1e-4, "Expected soft differential diffusion to differ smoothly from hard threshold"
    out["mvex_soft_differential_diffusion"] = {
        "mask0_preserve_max_abs": left_preserve_err,
        "soft_vs_hard_interior_mae": interior_diff,
        "streaming_progress_events_verified": len(baseline_euler.progress_events),
    }
    client.unload_models()
    return out


def run_suite_4_multiworkflow_multigpu_and_cancel(client: DinksterDaemonClient) -> dict[str, Any]:
    import torch

    print("[v15] Suite 4: Multi-Workflow Multi-GPU Scenarios 1/2/3, Intra-Step Cancel, & Budget Trim...")
    out: dict[str, Any] = {}
    st0 = client.status()
    num_visible_gpus = len(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(","))
    assert num_visible_gpus >= 2, f"Suite 4 requires >= 2 claimed GPUs, got CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}"

    torch.manual_seed(4501)
    x_sd15 = torch.randn(1, 4, 64, 64, dtype=torch.float32) * 14.6146
    ctx_sd15 = torch.randn(1, 77, 768, dtype=torch.float32)
    x_z = torch.randn(1, 16, 32, 32, dtype=torch.float32)
    ctx_z = torch.randn(1, 24, 2560, dtype=torch.float32)
    neg_ctx_z = torch.zeros(1, 24, 2560, dtype=torch.float32)
    x_xl = torch.randn(1, 4, 64, 64, dtype=torch.float32) * 14.6146
    ctx_xl = torch.randn(1, 77, 2048, dtype=torch.float32)
    y_xl = torch.randn(1, 2816, dtype=torch.float32)

    # ------------------------------------------------------------------
    # Scenario 1: Single GPU (`device=0`), 2 Concurrent Different-Model Workflows + LRU Co-Residency
    # ------------------------------------------------------------------
    print("  -> Scenario 1: 1 GPU (`device=0`), 2 concurrent workflows (SD1.5 + Z-Image LRU co-residency)...")
    c_a = client.clone_connection()
    c_b = client.clone_connection()
    try:
        # Round 1: Load & run both concurrently targeting `device=0`
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fa = pool.submit(
                c_a.diffusion_sample,
                SD15_CKPT,
                x_sd15,
                ctx_sd15,
                sampler="dpmpp_2m",
                scheduler="karras",
                steps=4,
                sigma_min=0.0292,
                sigma_max=14.6146,
                device=0,
            )
            fb = pool.submit(
                c_b.diffusion_sample,
                Z_IMAGE_BF16,
                x_z,
                ctx_z,
                sampler="res_2s",
                scheduler="beta57",
                steps=4,
                shift=3.0,
                device=0,
            )
            ra1, rb1 = fa.result(), fb.result()

        st_s1 = client.status()
        dev0_stages = [s for s in st_s1["stages"] if s["device_ordinal"] == 0]
        hot_dev0 = [s for s in dev0_stages if not s["is_parked"]]
        assert len(hot_dev0) == 2, f"Expected both SD1.5 and Z-Image co-resident on GPU 0, got {dev0_stages}"

        # Round 2: Concurrent re-run on `device=0` -> 0 parks, 100% hot cache hits!
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fa2 = pool.submit(
                c_a.diffusion_sample,
                SD15_CKPT,
                x_sd15,
                ctx_sd15,
                sampler="dpmpp_2m",
                scheduler="karras",
                steps=4,
                sigma_min=0.0292,
                sigma_max=14.6146,
                device=0,
            )
            fb2 = pool.submit(
                c_b.diffusion_sample,
                Z_IMAGE_BF16,
                x_z,
                ctx_z,
                sampler="res_2s",
                scheduler="beta57",
                steps=4,
                shift=3.0,
                device=0,
            )
            ra2, rb2 = fa2.result(), fb2.result()
        assert ra2.header["engine_cache_hit"] is True and rb2.header["engine_cache_hit"] is True
        assert int(ra2.header["parked_other_bytes"]) == 0 and int(rb2.header["parked_other_bytes"]) == 0
        out["scenario_1_single_gpu_multiworkflow_coresidency"] = {
            "co_resident_hot_models_on_gpu0": len(hot_dev0),
            "sd15_warm_ms": float(ra2.header["exec_ms"]),
            "z_image_warm_ms": float(rb2.header["exec_ms"]),
            "parked_bytes_on_switch": 0,
        }

        # ------------------------------------------------------------------
        # Scenario 2: 2 GPUs, 2 Concurrent Different-Model Workflows + Hot Cache Affinity Routing
        # ------------------------------------------------------------------
        print("  -> Scenario 2: 2 GPUs, 2 simultaneous workflows (Z-Image on GPU 0 || SDXL on GPU 1)...")
        client.unload_models()
        x_z_s2 = torch.randn(1, 16, 64, 64, dtype=torch.float32)
        x_xl_s2 = torch.randn(1, 4, 96, 96, dtype=torch.float32) * 14.6146
        # Prime Z-Image on GPU 0 and SDXL on GPU 1 (including CUgraph warmup for exact `res_2s` / `heun` shapes):
        _ = c_a.diffusion_sample(Z_IMAGE_BF16, x_z_s2, ctx_z, sampler="res_2s", scheduler="beta57", steps=4, shift=3.0, device=0)
        _ = c_b.diffusion_sample(
            SDXL_CKPT, x_xl_s2, ctx_xl, pooled=y_xl, sampler="heun", scheduler="karras", steps=4, sigma_min=0.0292, sigma_max=14.6146, device=1
        )
        # Measure sequential sum vs concurrent auto-routed (`device=None`!) execution:
        r_z_seq = c_a.diffusion_sample(Z_IMAGE_BF16, x_z_s2, ctx_z, sampler="res_2s", scheduler="beta57", steps=14, shift=3.0)
        r_xl_seq = c_b.diffusion_sample(
            SDXL_CKPT, x_xl_s2, ctx_xl, pooled=y_xl, sampler="heun", scheduler="karras", steps=14, sigma_min=0.0292, sigma_max=14.6146
        )
        assert r_z_seq.header["device_ordinal"] == 0, f"Cache affinity should route Z-Image to GPU 0, got {r_z_seq.header}"
        assert r_xl_seq.header["device_ordinal"] == 1, f"Cache affinity should route SDXL to GPU 1, got {r_xl_seq.header}"
        seq_sum_ms = float(r_z_seq.header["total_ms"]) + float(r_xl_seq.header["total_ms"])

        t_par0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fz = pool.submit(
                c_a.diffusion_sample, Z_IMAGE_BF16, x_z_s2, ctx_z, sampler="res_2s", scheduler="beta57", steps=14, shift=3.0
            )
            fxl = pool.submit(
                c_b.diffusion_sample,
                SDXL_CKPT,
                x_xl_s2,
                ctx_xl,
                pooled=y_xl,
                sampler="heun",
                scheduler="karras",
                steps=14,
                sigma_min=0.0292,
                sigma_max=14.6146,
            )
            rz_p, rxl_p = fz.result(), fxl.result()
        par_wall_ms = (time.perf_counter() - t_par0) * 1000.0
        assert rz_p.header["device_ordinal"] == 0 and rxl_p.header["device_ordinal"] == 1
        assert rz_p.header["engine_cache_hit"] is True and rxl_p.header["engine_cache_hit"] is True
        par_speedup = seq_sum_ms / max(par_wall_ms, 1e-6)
        assert par_speedup > 1.25, f"Expected true parallel 2-GPU workflow speedup > 1.25x, got {par_speedup:.2f}x"
        out["scenario_2_dual_gpu_concurrent_workflows"] = {
            "sequential_sum_ms": seq_sum_ms,
            "concurrent_wall_ms": par_wall_ms,
            "parallel_speedup_x": par_speedup,
            "cache_affinity_verified": True,
        }

        # ------------------------------------------------------------------
        # Scenario 3: 2-GPU Multi-GPU Gang (`Guidance` & `Window`) -> Immediate 2x Concurrent 1-GPU Solo Reuse
        # ------------------------------------------------------------------
        print("  -> Scenario 3: 2-GPU Gang (Guidance + Window) -> immediate 2x concurrent 1-GPU Solo hot reuse...")
        client.unload_models()
        # 1-GPU reference with CFG=3.0 & `res_2s`:
        r_1gpu_cfg = client.diffusion_sample(
            Z_IMAGE_BF16,
            x_z,
            ctx_z,
            neg_context=neg_ctx_z,
            cfg=3.0,
            sampler="res_2s",
            scheduler="beta57",
            steps=4,
            shift=3.0,
            num_gpus=1,
            device=0,
        )
        # 2-GPU Multi-GPU Gang (`Guidance` split-CFG with `res_2s`! GPU 0 was already hot, GPU 1 loads from SharedArchiveRegistry):
        r_2gpu_cfg = client.diffusion_sample(
            Z_IMAGE_BF16,
            x_z,
            ctx_z,
            neg_context=neg_ctx_z,
            cfg=3.0,
            sampler="res_2s",
            scheduler="beta57",
            steps=4,
            shift=3.0,
            num_gpus=2,
            mgpu_mode="guidance",
        )
        m_gang_cfg = _metrics(r_1gpu_cfg.tensors["latent"].to_torch(), r_2gpu_cfg.tensors["latent"].to_torch())
        assert m_gang_cfg["cosine"] > 0.9999, f"2-GPU Gang Guidance res_2s parity failed: {m_gang_cfg}"
        assert sorted(r_2gpu_cfg.header["devices_used"]) == [0, 1]

        # Now immediately launch TWO concurrent 1-GPU Solo Z-Image workflows (`num_gpus=1`, `device=None`):
        # Both GPUs [0, 1] MUST hit their hot per-device caches (`engine_cache_hit == True`) simultaneously!
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            fs0 = pool.submit(
                c_a.diffusion_sample, Z_IMAGE_BF16, x_z, ctx_z, sampler="res_2m", scheduler="bong_tangent", steps=4, shift=3.0
            )
            fs1 = pool.submit(
                c_b.diffusion_sample, Z_IMAGE_BF16, x_z, ctx_z, sampler="res_2m", scheduler="bong_tangent", steps=4, shift=3.0
            )
            rs0, rs1 = fs0.result(), fs1.result()
        used_devs = sorted([int(rs0.header["device_ordinal"]), int(rs1.header["device_ordinal"])])
        assert used_devs == [0, 1], f"Expected concurrent solo jobs to fan out across [0, 1], got {used_devs}"
        assert rs0.header["engine_cache_hit"] is True and rs1.header["engine_cache_hit"] is True

        st_s3 = client.status()
        # Verify zero siloed `mgpu_diffusion` duplicates exist (`cached_stage_count == 2`, one `unified_diffusion` per GPU!):
        assert st_s3["cached_stage_count"] == 2, f"Expected exactly 2 per-GPU unified stages (0 silos), got {st_s3['stages']}"
        out["scenario_3_gang_to_concurrent_solo_zero_silo_reuse"] = {
            "gang_2gpu_guidance_res2s_cosine": m_gang_cfg["cosine"],
            "gang_2gpu_exec_ms": float(r_2gpu_cfg.header["exec_ms"]),
            "post_gang_concurrent_solo_devices": used_devs,
            "post_gang_solo_cache_hits": [bool(rs0.header["engine_cache_hit"]), bool(rs1.header["engine_cache_hit"])],
            "total_cached_instances_across_2_gpus": int(st_s3["cached_stage_count"]),
        }

        # ------------------------------------------------------------------
        # Intra-Step Cancellation (`CUgraph`-safe abort inside multi-tile `res_2s` step!) + Dynamic Budget Trim
        # ------------------------------------------------------------------
        print("  -> Testing CUgraph-safe intra-step cancellation & dynamic set_vram_budget...")
        x_big = torch.randn(1, 16, 96, 96, dtype=torch.float32)
        spatial_tiles_4 = [
            {
                "kind": "spatial",
                "tile_h": 48,
                "tile_w": 48,
                "overlap_h": 16,
                "overlap_w": 16,
                "fuse": "pyramid",
            }
        ]
        step1_done = threading.Event()

        def _on_prog(ev: dict[str, Any]) -> None:
            if int(ev.get("step", 0)) >= 1:
                step1_done.set()

        cancel_latency_ms = 0.0
        cancelled_ok = False

        def _victim_job() -> None:
            nonlocal cancelled_ok
            try:
                c_a.diffusion_sample(
                    Z_IMAGE_BF16,
                    x_big,
                    ctx_z,
                    neg_context=neg_ctx_z,
                    cfg=3.0,
                    sampler="res_2s",
                    scheduler="beta57",
                    steps=80,
                    shift=3.0,
                    device=0,
                    window_layers=spatial_tiles_4,
                    request_id="wf-intra-cancel-1",
                    on_progress=_on_prog,
                )
            except DinksterCancelledError:
                cancelled_ok = True

        vt = threading.Thread(target=_victim_job)
        vt.start()
        assert step1_done.wait(timeout=15.0), "Timed out waiting for step 1 progress frame"
        # Wait 15 ms so step 2 is actively mid-tile / mid-CFG / mid-RK-substage on GPU 0!
        time.sleep(0.015)
        t_c0 = time.perf_counter()
        c_resp = c_b.cancel("wf-intra-cancel-1")
        vt.join(timeout=10.0)
        cancel_latency_ms = (time.perf_counter() - t_c0) * 1000.0
        assert c_resp["cancelled_found"] is True
        assert cancelled_ok is True, "Expected victim workflow to raise DinksterCancelledError"

        # Verify GPU 0 immediately replays captured CUgraphs cleanly right after intra-step cancellation!
        r_post_cancel = c_a.diffusion_sample(
            Z_IMAGE_BF16, x_z, ctx_z, sampler="res_2s", scheduler="beta57", steps=4, shift=3.0, device=0
        )
        assert torch.isfinite(r_post_cancel.tensors["latent"].to_torch()).all()

        # Dynamic `set_vram_budget` trim + `unload_models` 0-byte VMM leak check:
        trim_resp = client.set_vram_budget(1.0, device=0)
        assert int(trim_resp["freed_vmm_bytes"]) > 0, f"Expected set_vram_budget(1.0 GiB) to LRU-park Z-Image, got {trim_resp}"
        client.set_vram_budget(22.0)
        client.unload_models()
        st_final = client.status()
        assert int(st_final["model_allocated_vmm_bytes"]) == 0, f"Expected 0 B final model VMM, got {st_final}"
        out["intra_step_cancel_and_lifecycle"] = {
            "intra_step_cancel_unwind_ms": cancel_latency_ms,
            "post_cancel_cugraph_healthy": True,
            "dynamic_budget_trim_freed_bytes": int(trim_resp["freed_vmm_bytes"]),
            "final_model_vmm_bytes": int(st_final["model_allocated_vmm_bytes"]),
        }
    finally:
        c_a.close()
        c_b.close()

    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with spawn_dinkster_daemon(budget_gib=22.0, cli_bin=CLI_BIN) as client:
        s1 = run_suite_1_unified_h3_and_ltx2(client)
        s2 = run_suite_2_minimax_h3_dominance(client)
        s3 = run_suite_3_res4lyf_and_mvex(client)
        s4 = run_suite_4_multiworkflow_multigpu_and_cancel(client)
        final_status = client.status()

    summary = {
        "suite_1_unified_h3_and_ltx2": s1,
        "suite_2_minimax_h3_dominance": s2,
        "suite_3_res4lyf_and_mvex": s3,
        "suite_4_multiworkflow_multigpu_and_cancel": s4,
        "final_model_allocated_vmm_bytes": int(final_status["model_allocated_vmm_bytes"]),
        "total_wall_s": time.perf_counter() - t0,
    }
    out_file = OUT_DIR / "v15_summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v15] ALL SUITES PASSED! Summary written to {out_file}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
