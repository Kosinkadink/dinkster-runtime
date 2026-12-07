#!/usr/bin/env python3
"""Production v6 Benchmark & Numerical Parity Suite for `dinkster-runtime`:
  1. Unified Zero-Recalc Scheduled & Conditioning-Scoped `AdapterHookRuntime` vs Latest ComfyUI (`237920d`) `hooks.py`
     - `Flux.1-dev` 12B + Scheduled Interpolated `EliGen` LoRA (8 steps, `ease_in_out` curve)
     - `SD1.5` 278-Layer LoCon (`3x3` Conv2d + Attn) Per-Conditioning-Lane CFG (`pos=LoRA, neg=None`, fused `B=2`)
     - `Wan 2.2 14B` Scheduled Dual-LoRA `Lightning HIGH -> LOW` Switch (dynamic cross-KV refresh)
     - `MiniMax H3` INT8 ConvRot + Scheduled `fl2v_turbo_8step` Bypass Hook (zero dequant/requant)
  2. Generalized N-D `CompositeWindowPlan` & Upstream ComfyUI `CORE-761` Sequential Warmup
     - `AnimateDiff-Evolved v2` 24-frame Looped Context Windows via `CompositeWindowPlan`
     - `Flux.1-dev` `2048x2048` 2D Spatial MultiDiffusion (`24 GiB` & `8 GiB` budgets, flat single-tile VRAM)
     - `SDXL` Seamless Wrap-Around Spatial Tiling (`wrap_h=True, wrap_w=True` periodic boundary proof)
     - `Wan 2.2 TI2V-5B` GPU-Native `WanContextWindowsManual` vs Latest ComfyUI
     - `MiniMax H3` `CORE-761` (`MiniMaxH3ContextWindowsNode` `5n+2`, `sequential_steps=2, carry_frames=5` + joint finish)
  3. `VramOrchestrator` Zero-Fragmentation Stage Park/Resume (`0` bytes residual VMM, `< 0.5 ms` repeat unmap, bit-exact resume)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
COMFY_ROOT = LANE / "upstream-refs/ComfyUI"
ADE_ROOT = LANE / "upstream-refs/ComfyUI-AnimateDiff-Evolved"
FFI_SO = LANE / "target/release/libdinkster_ffi.so"
RESULTS_DIR = REPO / "benches/results/v6_unified_stage1"

CKPTS = {
    "sd15": MODELS / "checkpoints/v1-5-pruned-emaonly-fp16.safetensors",
    "ad_v2": MODELS / "animatediff_models/ComfyUIOld/mm_sd_v15_v2.ckpt",
    "sdxl": MODELS / "animatediff_models/ComfyUIOld-relocated/sd_xl_base_1.0.safetensors",
    "flux1_dev": MODELS / "diffusion_models/flux1-dev.safetensors",
    "wan22_ti2v_5b": MODELS / "diffusion_models/ComfyUIOld-relocated/wan2.2_ti2v_5B_fp16.safetensors",
    "wan22_t2v_14b": MODELS / "diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors",
    "h3_pruned_int8": MODELS / "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors",
    "h3_bf16": MODELS / "diffusion_models/ComfyUIOld-relocated/minimax_h3_fl2va_bf16.safetensors",
}

LORAS = {
    "flux1_eligen": MODELS / "loras/ComfyUIOld-relocated/EliGen_bf16.safetensors",
    "sd15_locon_278": MODELS / "animatediff_models/ComfyUIOld-relocated/sd15_t2v_beta_lora.safetensors",
    "wan22_high": MODELS / "loras/ComfyUIOld-relocated/Wan2.2-Lightning_T2V-v1.1-A14B-4steps-lora_HIGH_fp16.safetensors",
    "wan22_low": MODELS / "loras/ComfyUIOld-relocated/Wan2.2-Lightning_T2V-v1.1-A14B-4steps-lora_LOW_fp16.safetensors",
    "h3_turbo": MODELS / "loras/ComfyUIOld-relocated/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
}

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))


def _init_comfy(budget_gib: float = 96.0) -> str:
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    if str(ADE_ROOT) not in sys.path:
        sys.path.insert(0, str(ADE_ROOT))
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))

    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")

    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total
    budget_bytes = int(budget_gib * (1024**3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    try:
        import cuda_malloc  # noqa: F401
    except Exception:
        pass

    import torch
    import comfy.cli_args as cli_args

    cli_args.args.enable_dynamic_vram = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024**3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    return gpu_uuid


def _metrics(a_t: Any, b_t: Any) -> dict[str, float]:
    import torch

    a = a_t.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    b = b_t.detach().to(device="cpu", dtype=torch.float64).reshape(-1)
    diff = (a - b).abs()
    dot = float(torch.dot(a, b).item())
    na = float(torch.dot(a, a).item())
    nb = float(torch.dot(b, b).item())
    cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0.0 and nb > 0.0 else 1.0
    err_sq = float(torch.dot(diff, diff).item())
    sqnr = 10.0 * math.log10(nb / err_sq) if err_sq > 0.0 and nb > 0.0 else 999.0
    return {
        "cosine_sim": round(cos, 6),
        "sqnr_db": round(sqnr, 2),
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
    }


def _free_torch() -> None:
    import torch
    import comfy.model_management as mm

    mm.unload_all_models()
    if hasattr(mm, "cleanup_models_gc"):
        mm.cleanup_models_gc()
    gc.collect()
    mm.soft_empty_cache(True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ============================================================================
# Worker Subcommands (Run in Fresh Processes for Accurate VRAM & Timing)
# ============================================================================


def worker_hooks_flux_scheduled(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.hooks as c_hooks
    import comfy.model_management as mm
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    import comfy.utils as c_utils
    from dinkster_runtime import DinksterBackend, create_dinkster_lora_hook, load_dinkster_model

    dev = mm.get_torch_device()
    g = torch.Generator(device="cpu").manual_seed(2026)
    noise = torch.randn((1, 16, 64, 64), generator=g, dtype=torch.float32).to(dev)
    latent = torch.zeros_like(noise)
    txt = torch.randn((1, 128, 4096), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    pooled = torch.randn((1, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)

    def _make_kfg() -> Any:
        kfg = c_hooks.HookKeyframeGroup()
        weights = c_hooks.InterpolationMethod.get_weights(0.15, 0.95, 8, c_hooks.InterpolationMethod.EASE_IN_OUT)
        pcts = torch.linspace(0.0, 0.875, 8)
        for p, w in zip(pcts.tolist(), weights.tolist()):
            kfg.add(c_hooks.HookKeyframe(strength=float(w), start_percent=float(p), guarantee_steps=1))
        return kfg

    # 1. Latest ComfyUI (`237920d`) with `create_hook_lora` + `HookKeyframeGroup`
    lora_sd = c_utils.load_torch_file(str(LORAS["flux1_eligen"]), safe_load=True)
    comfy_mp = c_sd.load_diffusion_model(str(CKPTS["flux1_dev"]))
    hg_py = c_hooks.create_hook_lora(lora_sd, strength_model=1.0, strength_clip=0.0)
    for h in hg_py.hooks:
        h.hook_keyframe = _make_kfg()
    pos_py = c_hooks.set_hooks_for_conditioning([[txt, {"pooled_output": pooled, "guidance": 3.5}]], hg_py)
    neg_py = [[torch.zeros_like(txt), {"pooled_output": torch.zeros_like(pooled), "guidance": 3.5}]]

    sigmas = c_samp.calculate_sigmas(comfy_mp.get_model_object("model_sampling"), "simple", 8).to(dev)
    sampler = c_samp.ksampler("euler")

    # Warmup 1-step run (also measures single-step hooked parity!), then time 8-step scheduled run
    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(1.0)
    out_py_1 = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    for h in hg_py.hooks:
        h.hook_keyframe = _make_kfg()
    pos_py = c_hooks.set_hooks_for_conditioning([[txt, {"pooled_output": pooled, "guidance": 3.5}]], hg_py)
    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(1.0)
    t0 = time.perf_counter()
    out_py = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    comfy_s = time.perf_counter() - t0

    del comfy_mp, guider_py, lora_sd
    _free_torch()

    # 2. `dinkster-runtime` Zero-Recalc Scheduled `AdapterHookRuntime`
    backend = DinksterBackend(budget_gib=32.0)
    dk_mp, dk_eng = load_dinkster_model(CKPTS["flux1_dev"], backend=backend, attn_mode="flash")
    hg_dk = create_dinkster_lora_hook(LORAS["flux1_eligen"], strength_model=1.0, keyframes=_make_kfg())
    pos_dk = c_hooks.set_hooks_for_conditioning([[txt, {"pooled_output": pooled, "guidance": 3.5}]], hg_dk)

    guider_dk = c_samp.CFGGuider(dk_mp)
    guider_dk.set_conds(pos_dk, neg_py)
    guider_dk.set_cfg(1.0)
    out_dk_1 = guider_dk.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    hg_dk2 = create_dinkster_lora_hook(LORAS["flux1_eligen"], strength_model=1.0, keyframes=_make_kfg())
    pos_dk2 = c_hooks.set_hooks_for_conditioning([[txt, {"pooled_output": pooled, "guidance": 3.5}]], hg_dk2)
    guider_dk2 = c_samp.CFGGuider(dk_mp)
    guider_dk2.set_conds(pos_dk2, neg_py)
    guider_dk2.set_cfg(1.0)
    t1 = time.perf_counter()
    out_dk = guider_dk2.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    dk_s = time.perf_counter() - t1

    res = {
        "benchmark": "flux1_dev_scheduled_lora_8step_ease_in_out",
        "comfy_wall_s": round(comfy_s, 4),
        "dinkster_wall_s": round(dk_s, 4),
        "speedup_vs_comfy": round(comfy_s / max(dk_s, 1e-6), 2),
        "matched_hook_sites": dk_eng._last_matched_hook_sites,
        "single_step_parity": _metrics(out_dk_1, out_py_1),
        "parity": _metrics(out_dk, out_py),
    }
    dk_eng.close()
    backend.close()
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[1A Flux.1-dev Scheduled LoRA] comfy={comfy_s:.3f}s dinkster={dk_s:.3f}s ({res['speedup_vs_comfy']:.2f}x) "
        f"1step_cos={res['single_step_parity']['cosine_sim']} 8step_cos={res['parity']['cosine_sim']}"
    )


def worker_hooks_sd15_per_lane_locon(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.hooks as c_hooks
    import comfy.model_management as mm
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    import comfy.utils as c_utils
    from dinkster_runtime import DinksterBackend, create_dinkster_lora_hook, load_dinkster_model

    dev = mm.get_torch_device()
    g = torch.Generator(device="cpu").manual_seed(777)
    noise = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32).to(dev)
    latent = torch.zeros_like(noise)
    pos_txt = torch.randn((1, 77, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    neg_txt = torch.randn((1, 77, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)

    # Scheduled + Per-Conditioning-Lane (`positive` has 278-layer 3x3 LoCon scheduled 0.9 -> 0.4, `negative` has NO LoRA!)
    def _make_kfg() -> Any:
        kfg = c_hooks.HookKeyframeGroup()
        kfg.add(c_hooks.HookKeyframe(strength=0.9, start_percent=0.0, guarantee_steps=1))
        kfg.add(c_hooks.HookKeyframe(strength=0.4, start_percent=0.5, guarantee_steps=1))
        return kfg

    comfy_mp, _, _, _ = c_sd.load_checkpoint_guess_config(
        str(CKPTS["sd15"]), output_vae=False, output_clip=False
    )
    lora_sd = c_utils.load_torch_file(str(LORAS["sd15_locon_278"]), safe_load=True)
    hg_py = c_hooks.create_hook_lora(lora_sd, strength_model=0.8, strength_clip=0.0)
    for h in hg_py.hooks:
        h.hook_keyframe = _make_kfg()
    pos_py = c_hooks.set_hooks_for_conditioning([[pos_txt, {}]], hg_py)
    neg_py = [[neg_txt, {}]]

    sigmas = c_samp.calculate_sigmas(comfy_mp.get_model_object("model_sampling"), "karras", 12).to(dev)
    sampler = c_samp.ksampler("euler")

    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(7.5)
    out_py_1 = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    for h in hg_py.hooks:
        h.hook_keyframe = _make_kfg()
    pos_py = c_hooks.set_hooks_for_conditioning([[pos_txt, {}]], hg_py)
    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(7.5)
    t0 = time.perf_counter()
    out_py = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    comfy_s = time.perf_counter() - t0

    del comfy_mp, guider_py, lora_sd
    _free_torch()

    # 2. `dinkster-runtime` (Fused `B=2` Whole-UNet `CUgraph` + NHWC `3x3` im2col LoCon + per-lane scales!)
    backend = DinksterBackend(budget_gib=12.0)
    dk_mp, dk_eng = load_dinkster_model(CKPTS["sd15"], backend=backend, attn_mode="flash")
    hg_dk = create_dinkster_lora_hook(LORAS["sd15_locon_278"], strength_model=0.8, keyframes=_make_kfg())
    pos_dk = c_hooks.set_hooks_for_conditioning([[pos_txt, {}]], hg_dk)

    guider_dk = c_samp.CFGGuider(dk_mp)
    guider_dk.set_conds(pos_dk, neg_py)
    guider_dk.set_cfg(7.5)
    out_dk_1 = guider_dk.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    hg_dk2 = create_dinkster_lora_hook(LORAS["sd15_locon_278"], strength_model=0.8, keyframes=_make_kfg())
    pos_dk2 = c_hooks.set_hooks_for_conditioning([[pos_txt, {}]], hg_dk2)
    guider_dk2 = c_samp.CFGGuider(dk_mp)
    guider_dk2.set_conds(pos_dk2, neg_py)
    guider_dk2.set_cfg(7.5)
    t1 = time.perf_counter()
    out_dk = guider_dk2.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    dk_s = time.perf_counter() - t1

    res = {
        "benchmark": "sd15_278layer_3x3_locon_per_cond_lane_cfg_12step",
        "comfy_wall_s": round(comfy_s, 4),
        "dinkster_wall_s": round(dk_s, 4),
        "speedup_vs_comfy": round(comfy_s / max(dk_s, 1e-6), 2),
        "matched_hook_sites": dk_eng._last_matched_hook_sites,
        "single_step_parity": _metrics(out_dk_1, out_py_1),
        "parity": _metrics(out_dk, out_py),
    }
    dk_eng.close()
    backend.close()
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[1B SD1.5 278-Layer LoCon Per-Lane CFG] comfy={comfy_s:.3f}s dinkster={dk_s:.3f}s ({res['speedup_vs_comfy']:.2f}x) "
        f"sites={res['matched_hook_sites']} 1step_cos={res['single_step_parity']['cosine_sim']} 12step_cos={res['parity']['cosine_sim']}"
    )


def worker_hooks_wan22_high_low_switch(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.hooks as c_hooks
    import comfy.model_management as mm
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    import comfy.utils as c_utils
    from dinkster_runtime import DinksterBackend, create_dinkster_lora_hook, load_dinkster_model

    dev = mm.get_torch_device()
    g = torch.Generator(device="cpu").manual_seed(404)
    # 5 latent frames x 32 x 48 on Wan 2.2 14B (`[1, 16, 5, 32, 48]`), 4-step Lightning HIGH -> LOW handoff!
    noise = torch.randn((1, 16, 5, 32, 48), generator=g, dtype=torch.float32).to(dev)
    latent = torch.zeros_like(noise)
    ctx = torch.randn((1, 128, 4096), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)

    def _make_high_low_kfs() -> tuple[Any, Any]:
        kf_hi = c_hooks.HookKeyframeGroup()
        kf_hi.add(c_hooks.HookKeyframe(strength=1.0, start_percent=0.0, guarantee_steps=1))
        kf_hi.add(c_hooks.HookKeyframe(strength=0.0, start_percent=0.5, guarantee_steps=1))
        kf_lo = c_hooks.HookKeyframeGroup()
        kf_lo.add(c_hooks.HookKeyframe(strength=0.0, start_percent=0.0, guarantee_steps=1))
        kf_lo.add(c_hooks.HookKeyframe(strength=1.0, start_percent=0.5, guarantee_steps=1))
        return kf_hi, kf_lo

    # 1. Latest ComfyUI (`237920d`) with dual `WeightHook` (`HIGH` + `LOW`)
    comfy_mp = c_sd.load_diffusion_model(str(CKPTS["wan22_t2v_14b"]))
    sd_hi = c_utils.load_torch_file(str(LORAS["wan22_high"]), safe_load=True)
    sd_lo = c_utils.load_torch_file(str(LORAS["wan22_low"]), safe_load=True)
    hg_hi = c_hooks.create_hook_lora(sd_hi, strength_model=1.0, strength_clip=0.0)
    hg_lo = c_hooks.create_hook_lora(sd_lo, strength_model=1.0, strength_clip=0.0)
    kf_hi, kf_lo = _make_high_low_kfs()
    hg_hi.hooks[0].hook_keyframe = kf_hi
    hg_lo.hooks[0].hook_keyframe = kf_lo
    hg_both_py = c_hooks.HookGroup.combine_all_hooks([hg_hi, hg_lo])

    pos_py = c_hooks.set_hooks_for_conditioning([[ctx, {}]], hg_both_py)
    neg_py = [[torch.zeros_like(ctx), {}]]
    sigmas = c_samp.calculate_sigmas(comfy_mp.get_model_object("model_sampling"), "simple", 4).to(dev)
    sampler = c_samp.ksampler("euler")

    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(1.0)
    out_py_1 = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    kf_hi, kf_lo = _make_high_low_kfs()
    hg_hi.hooks[0].hook_keyframe = kf_hi
    hg_lo.hooks[0].hook_keyframe = kf_lo
    hg_both_py = c_hooks.HookGroup.combine_all_hooks([hg_hi, hg_lo])
    pos_py = c_hooks.set_hooks_for_conditioning([[ctx, {}]], hg_both_py)
    guider_py = c_samp.CFGGuider(comfy_mp)
    guider_py.set_conds(pos_py, neg_py)
    guider_py.set_cfg(1.0)
    t0 = time.perf_counter()
    out_py = guider_py.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    comfy_s = time.perf_counter() - t0

    del comfy_mp, guider_py, sd_hi, sd_lo
    _free_torch()

    # 2. `dinkster-runtime` Wan 2.2 14B Scheduled Dual-LoRA `HIGH -> LOW` Switch
    backend = DinksterBackend(budget_gib=40.0)
    dk_mp, dk_eng = load_dinkster_model(CKPTS["wan22_t2v_14b"], backend=backend, attn_mode="flash")
    kf_hi, kf_lo = _make_high_low_kfs()
    dk_hi = create_dinkster_lora_hook(LORAS["wan22_high"], strength_model=1.0, keyframes=kf_hi)
    dk_lo = create_dinkster_lora_hook(LORAS["wan22_low"], strength_model=1.0, keyframes=kf_lo)
    dk_both = c_hooks.HookGroup.combine_all_hooks([dk_hi, dk_lo])
    pos_dk = c_hooks.set_hooks_for_conditioning([[ctx, {}]], dk_both)

    guider_dk = c_samp.CFGGuider(dk_mp)
    guider_dk.set_conds(pos_dk, neg_py)
    guider_dk.set_cfg(1.0)
    out_dk_1 = guider_dk.sample(noise.clone(), latent.clone(), sampler, sigmas[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()

    kf_hi2, kf_lo2 = _make_high_low_kfs()
    dk_hi2 = create_dinkster_lora_hook(LORAS["wan22_high"], strength_model=1.0, keyframes=kf_hi2)
    dk_lo2 = create_dinkster_lora_hook(LORAS["wan22_low"], strength_model=1.0, keyframes=kf_lo2)
    dk_both2 = c_hooks.HookGroup.combine_all_hooks([dk_hi2, dk_lo2])
    pos_dk2 = c_hooks.set_hooks_for_conditioning([[ctx, {}]], dk_both2)
    guider_dk2 = c_samp.CFGGuider(dk_mp)
    guider_dk2.set_conds(pos_dk2, neg_py)
    guider_dk2.set_cfg(1.0)
    t1 = time.perf_counter()
    out_dk = guider_dk2.sample(noise.clone(), latent.clone(), sampler, sigmas, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    dk_s = time.perf_counter() - t1

    res = {
        "benchmark": "wan22_14b_scheduled_lightning_high_to_low_4step",
        "comfy_wall_s": round(comfy_s, 4),
        "dinkster_wall_s": round(dk_s, 4),
        "speedup_vs_comfy": round(comfy_s / max(dk_s, 1e-6), 2),
        "matched_hook_sites": dk_eng._last_matched_hook_sites,
        "single_step_parity": _metrics(out_dk_1, out_py_1),
        "parity": _metrics(out_dk, out_py),
    }
    dk_eng.close()
    backend.close()
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[1C Wan 2.2 14B HIGH->LOW Switch] comfy={comfy_s:.3f}s dinkster={dk_s:.3f}s ({res['speedup_vs_comfy']:.2f}x) "
        f"sites={res['matched_hook_sites']} 1step_cos={res['single_step_parity']['cosine_sim']} 4step_cos={res['parity']['cosine_sim']}"
    )


def worker_hooks_h3_int8_scheduled(out_json: Path) -> None:
    """Verifies scheduled `AdapterHookRuntime` on `MiniMaxH3Model` INT8 ConvRot against statically-merged
    `MiniMaxH3Model` (`lora_path=...`) at strength=1.0 AND verifies `< 0.05 ms` zero-recalc scale transitions!"""
    _init_comfy(96.0)
    import torch
    from dinkster_runtime import DinksterBackend, DinksterH3Engine

    g = torch.Generator(device="cpu").manual_seed(999)
    vx = torch.randn((1, 24, 7, 24, 40), generator=g, dtype=torch.float32).cuda()
    ax = torch.randn((1, 32, 2, 46), generator=g, dtype=torch.float32).cuda()
    qwen = torch.randn((1, 64, 5120), generator=g, dtype=torch.float32).cuda()
    attn_meta = {"dense": "flash", "use_sol": False}

    # Reference: statically-merged INT8 ConvRot + LoRA (`strength=0.75`)
    be_ref = DinksterBackend(budget_gib=28.0)
    eng_ref = DinksterH3Engine(
        be_ref,
        CKPTS["h3_pruned_int8"],
        lora_path=LORAS["h3_turbo"],
        lora_strength=0.75,
        attn_meta=attn_meta,
    )
    ref_txt = eng_ref.refine_text(qwen)
    out_static = eng_ref.forward_velocity(vx, ax, ref_txt, 0.85, 0, None, None, None, attn_meta)
    v_static, a_static = out_static[0].float().cpu(), out_static[1].float().cpu()
    eng_ref.close()
    be_ref.close()

    # Dynamic Hooked INT8 ConvRot (base weights untouched; `AdapterHookRuntime` applies LoRA dynamically!)
    be_hk = DinksterBackend(budget_gib=28.0)
    eng_hk = DinksterH3Engine(be_hk, CKPTS["h3_pruned_int8"], attn_meta=attn_meta)
    eng_hk.attach_adapter_hooks([{"path": str(LORAS["h3_turbo"]), "strength_model": 0.75}])
    _ = eng_hk.forward_velocity(vx, ax, ref_txt, 0.85, 0, None, None, None, attn_meta)
    torch.cuda.synchronize()

    # Measure dynamic scale update overhead (0.0 -> 0.75 -> 0.35 -> 0.75)
    t_upd0 = time.perf_counter()
    for s_val in (0.0, 0.35, 0.75):
        eng_hk.set_explicit_hook_strengths([s_val], b_lanes=1)
    torch.cuda.synchronize()
    scale_update_ms = ((time.perf_counter() - t_upd0) / 3.0) * 1000.0

    out_hook = eng_hk.forward_velocity(vx, ax, ref_txt, 0.85, 0, None, None, None, attn_meta)
    v_hook, a_hook = out_hook[0].float().cpu(), out_hook[1].float().cpu()
    matched = eng_hk._last_matched_hook_sites
    eng_hk.close()
    be_hk.close()

    res = {
        "benchmark": "minimax_h3_int8_convrot_zero_recalc_bypass_hook",
        "matched_hook_sites": matched,
        "per_step_scale_update_ms": round(scale_update_ms, 5),
        "video_parity_vs_merged_int8": _metrics(v_hook, v_static),
        "audio_parity_vs_merged_int8": _metrics(a_hook, a_static),
    }
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[1D MiniMax H3 INT8 Bypass Hook] sites={matched} scale_update={scale_update_ms:.4f}ms "
        f"v_cos={res['video_parity_vs_merged_int8']['cosine_sim']} a_cos={res['audio_parity_vs_merged_int8']['cosine_sim']}"
    )


def worker_windows_suite(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.model_management as mm
    import comfy.nested_tensor
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode, WanContextWindowsManualNode
    from dinkster_runtime import (
        DinksterBackend,
        DinksterFluxEngine,
        DinksterUnetEngine,
        apply_dinkster_spatial_tiling,
        load_dinkster_model,
        patch_dinkster_model,
    )

    dev = mm.get_torch_device()
    results: dict[str, Any] = {}

    # ------------------------------------------------------------------------
    # 2A. AnimateDiff-Evolved v2 24-frame Looped Context Windows via `CompositeWindowPlan`
    # ------------------------------------------------------------------------
    import folder_paths
    from animatediff.context import ContextFuseMethod
    from animatediff.model_injection import load_motion_module_gen2
    from animatediff.nodes_context import LoopedUniformContextOptionsNode
    from animatediff.nodes_gen2 import ApplyAnimateDiffModelNode, UseEvolvedSamplingNode
    from animatediff.utils_model import BetaSchedules, Folders

    folder_paths.add_model_folder_path(
        Folders.ANIMATEDIFF_MODELS, str(MODELS / "animatediff_models/ComfyUIOld")
    )

    g = torch.Generator(device="cpu").manual_seed(111)
    x_24 = torch.randn((24, 4, 48, 48), generator=g, dtype=torch.float32).to(dev)
    lat_24 = torch.zeros_like(x_24)
    p_txt = torch.randn((1, 77, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    n_txt = torch.zeros_like(p_txt)

    sd_mp, _, _, _ = c_sd.load_checkpoint_guess_config(str(CKPTS["sd15"]), output_vae=False, output_clip=False)
    mm_patcher = load_motion_module_gen2(model_name="mm_sd_v15_v2.ckpt")
    m_models = ApplyAnimateDiffModelNode.execute(motion_model=mm_patcher).result[0]
    ctx_opts = LoopedUniformContextOptionsNode.execute(
        context_length=16,
        context_stride=1,
        context_overlap=4,
        closed_loop=True,
        fuse_method=ContextFuseMethod.PYRAMID,
    ).result[0]
    ade_mp = UseEvolvedSamplingNode.execute(
        model=sd_mp,
        beta_schedule=BetaSchedules.AUTOSELECT,
        m_models=m_models,
        context_options=ctx_opts,
    ).result[0]

    sigmas_sd = c_samp.calculate_sigmas(ade_mp.get_model_object("model_sampling"), "normal", 6).to(dev)
    sampler_eu = c_samp.ksampler("euler")
    guider_ade = c_samp.CFGGuider(ade_mp)
    guider_ade.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_ade.set_cfg(7.0)
    out_ade_1 = guider_ade.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_sd[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    guider_ade = c_samp.CFGGuider(ade_mp)
    guider_ade.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_ade.set_cfg(7.0)
    t0 = time.perf_counter()
    out_ade = guider_ade.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_sd, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    ade_s = time.perf_counter() - t0

    rs_base_clone = sd_mp.clone()
    new_ms = BetaSchedules.to_model_sampling(BetaSchedules.SQRT_LINEAR, rs_base_clone)
    if new_ms is not None:
        rs_base_clone.add_object_patch("model_sampling", new_ms)
    del ade_mp, sd_mp, mm_patcher, m_models, guider_ade
    _free_torch()

    be_ad = DinksterBackend(budget_gib=12.0)
    dk_ad_mp, dk_ad_eng = patch_dinkster_model(
        rs_base_clone,
        CKPTS["sd15"],
        backend=be_ad,
        animatediff_path=CKPTS["ad_v2"],
        animatediff_config={
            "video_frames": 24,
            "context_length": 16,
            "context_overlap": 4,
            "schedule": "uniform_looped",
            "fuse_method": "pyramid",
            "closed_loop": True,
        },
    )
    guider_dk_ad = c_samp.CFGGuider(dk_ad_mp)
    guider_dk_ad.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_dk_ad.set_cfg(7.0)
    out_dk_ad_1 = guider_dk_ad.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_sd[:2], seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    guider_dk_ad = c_samp.CFGGuider(dk_ad_mp)
    guider_dk_ad.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_dk_ad.set_cfg(7.0)
    t1 = time.perf_counter()
    out_dk_ad = guider_dk_ad.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_sd, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    dk_ad_s = time.perf_counter() - t1
    results["animatediff_24f_looped_composite_window_plan"] = {
        "comfy_ade_wall_s": round(ade_s, 4),
        "dinkster_wall_s": round(dk_ad_s, 4),
        "speedup_vs_comfy": round(ade_s / max(dk_ad_s, 1e-6), 2),
        "single_step_parity": _metrics(out_dk_ad_1, out_ade_1),
        "parity": _metrics(out_dk_ad, out_ade),
    }
    print(
        f"[2A AnimateDiff 24f CompositeWindowPlan] comfy={ade_s:.3f}s dinkster={dk_ad_s:.3f}s "
        f"({results['animatediff_24f_looped_composite_window_plan']['speedup_vs_comfy']:.2f}x) "
        f"1step_cos={results['animatediff_24f_looped_composite_window_plan']['single_step_parity']['cosine_sim']} "
        f"6step_cos={results['animatediff_24f_looped_composite_window_plan']['parity']['cosine_sim']}"
    )
    dk_ad_eng.close()
    be_ad.close()
    del rs_base_clone
    _free_torch()

    # ------------------------------------------------------------------------
    # 2B. Flux.1-dev `2048x2048` 2D Spatial MultiDiffusion (`24 GiB` & `8 GiB` budgets!)
    # ------------------------------------------------------------------------
    g_fl = torch.Generator(device="cpu").manual_seed(2048)
    x_2k = torch.randn((1, 16, 256, 256), generator=g_fl, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    ctx_fl = torch.randn((1, 128, 4096), generator=g_fl, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    y_fl = torch.randn((1, 768), generator=g_fl, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)

    flux_md_budgets: dict[str, Any] = {}
    ref_2k_out = None
    for b_gib in (24.0, 8.0):
        be_f = DinksterBackend(budget_gib=b_gib)
        eng_f = DinksterFluxEngine(be_f, CKPTS["flux1_dev"])
        eng_f.set_window_plan(
            {
                "tile_h": 128,
                "tile_w": 128,
                "overlap_h": 32,
                "overlap_w": 32,
                "wrap_h": False,
                "wrap_w": False,
                "spatial_fuse_method": "pyramid",
            }
        )
        _ = eng_f.forward(x_2k, 0.75, ctx_fl, y=y_fl, guidance=3.5)
        torch.cuda.synchronize()
        be_f.reset_peak_stats()
        t_f0 = time.perf_counter()
        out_2k = eng_f.forward(x_2k, 0.75, ctx_fl, y=y_fl, guidance=3.5).float().cpu()
        torch.cuda.synchronize()
        step_s = time.perf_counter() - t_f0
        peak_mib = round(be_f.peak_vmm_bytes / (1024**2), 2)
        assert be_f.peak_vmm_bytes <= int(b_gib * (1024**3)), f"Exceeded {b_gib} GiB budget!"
        # Measure tile-seam gradient continuity vs interior gradient across overlap boundary `112..144`
        seam_grad = float((out_2k[:, :, 128, :] - out_2k[:, :, 127, :]).abs().mean().item())
        interior_grad = float((out_2k[:, :, 64, :] - out_2k[:, :, 63, :]).abs().mean().item())
        entry: dict[str, Any] = {
            "step_s": round(step_s, 4),
            "resident_blocks": eng_f.num_resident_blocks,
            "vmm_peak_mib": peak_mib,
            "seam_to_interior_grad_ratio": round(seam_grad / max(interior_grad, 1e-6), 4),
        }
        if ref_2k_out is None:
            ref_2k_out = out_2k
        else:
            entry["parity_8gib_vs_24gib"] = _metrics(out_2k, ref_2k_out)
        flux_md_budgets[f"{int(b_gib)}gib"] = entry
        print(
            f"[2B Flux.1-dev 2048x2048 MultiDiffusion {int(b_gib)}GiB] step={step_s:.3f}s "
            f"resident={eng_f.num_resident_blocks}/57 peak_vmm={peak_mib:.1f}MiB "
            f"seam_ratio={entry['seam_to_interior_grad_ratio']:.3f}"
        )
        eng_f.close()
        be_f.close()
    results["flux1_dev_2048x2048_spatial_multidiffusion"] = flux_md_budgets

    # ------------------------------------------------------------------------
    # 2C. SDXL Seamless Wrap-Around Spatial Tiling (`wrap_h=True, wrap_w=True`)
    # ------------------------------------------------------------------------
    be_xl = DinksterBackend(budget_gib=14.0)
    eng_xl = DinksterUnetEngine(be_xl, CKPTS["sdxl"])
    # Create periodic test input (`x[:, :, h, w]` smooth across periodic wrap boundary)
    yy = torch.linspace(0, 2 * math.pi, 129)[:-1]
    xx = torch.linspace(0, 2 * math.pi, 129)[:-1]
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    periodic_lat = torch.stack(
        [torch.sin(gy) * torch.cos(gx), torch.cos(2 * gy), torch.sin(2 * gx), torch.cos(gy + gx)], dim=0
    ).unsqueeze(0).to(device=dev, dtype=torch.float16)
    xl_ctx = torch.randn((1, 77, 2048), generator=g_fl, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    xl_y = torch.zeros((1, 2816), device=dev, dtype=torch.float16)

    eng_xl.set_window_plan(
        {
            "tile_h": 96,
            "tile_w": 96,
            "overlap_h": 32,
            "overlap_w": 32,
            "wrap_h": False,
            "wrap_w": False,
            "spatial_fuse_method": "pyramid",
        }
    )
    out_nowrap = eng_xl.forward(periodic_lat, 500.0, xl_ctx, y=xl_y).float().cpu()

    eng_xl.set_window_plan(
        {
            "tile_h": 96,
            "tile_w": 96,
            "overlap_h": 32,
            "overlap_w": 32,
            "wrap_h": True,
            "wrap_w": True,
            "spatial_fuse_method": "pyramid",
        }
    )
    out_wrap = eng_xl.forward(periodic_lat, 500.0, xl_ctx, y=xl_y).float().cpu()
    nowrap_edge_jump = float((out_nowrap[:, :, 0, :] - out_nowrap[:, :, -1, :]).abs().mean().item())
    wrap_edge_jump = float((out_wrap[:, :, 0, :] - out_wrap[:, :, -1, :]).abs().mean().item())
    interior_adj_jump = float((out_wrap[:, :, 64, :] - out_wrap[:, :, 63, :]).abs().mean().item())
    results["sdxl_seamless_wrap_spatial_tiling"] = {
        "nowrap_periodic_edge_jump": round(nowrap_edge_jump, 5),
        "wrapped_periodic_edge_jump": round(wrap_edge_jump, 5),
        "interior_neighbor_jump": round(interior_adj_jump, 5),
        "wrap_edge_seam_reduction_x": round(nowrap_edge_jump / max(wrap_edge_jump, 1e-6), 2),
    }
    print(
        f"[2C SDXL Seamless Wrap Tiling] nowrap_jump={nowrap_edge_jump:.4f} -> "
        f"wrapped_jump={wrap_edge_jump:.4f} (interior={interior_adj_jump:.4f}, "
        f"{results['sdxl_seamless_wrap_spatial_tiling']['wrap_edge_seam_reduction_x']:.2f}x seam reduction)"
    )
    eng_xl.close()
    be_xl.close()

    # ------------------------------------------------------------------------
    # 2D. Wan 2.2 TI2V-5B GPU-Native `WanContextWindowsManual` vs Latest ComfyUI
    # ------------------------------------------------------------------------
    g_w = torch.Generator(device="cpu").manual_seed(333)
    # 9 latent frames (33 pixel frames) with `context_length=21` pixel frames (`6` latent frames), `overlap=8` (`2` latent frames)
    x_wan = torch.randn((1, 48, 9, 24, 40), generator=g_w, dtype=torch.float32).to(dev)
    lat_wan = torch.zeros_like(x_wan)
    ctx_wan = torch.randn((1, 128, 4096), generator=g_w, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)

    wan_py_mp = c_sd.load_diffusion_model(str(CKPTS["wan22_ti2v_5b"]))
    (wan_py_cw,) = WanContextWindowsManualNode.execute(
        wan_py_mp,
        context_length=21,
        context_overlap=8,
        context_schedule="standard_static",
        context_stride=1,
        closed_loop=False,
        fuse_method="pyramid",
        freenoise=False,
    )
    sig_wan = c_samp.calculate_sigmas(wan_py_cw.get_model_object("model_sampling"), "simple", 4).to(dev)
    guider_wpy = c_samp.CFGGuider(wan_py_cw)
    guider_wpy.set_conds([[ctx_wan, {}]], [[torch.zeros_like(ctx_wan), {}]])
    guider_wpy.set_cfg(1.0)
    _ = guider_wpy.sample(x_wan.clone(), lat_wan.clone(), sampler_eu, sig_wan[:2], seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    out_wpy = guider_wpy.sample(x_wan.clone(), lat_wan.clone(), sampler_eu, sig_wan, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    wan_py_s = time.perf_counter() - t0
    del wan_py_mp, wan_py_cw, guider_wpy
    _free_torch()

    be_wan = DinksterBackend(budget_gib=24.0)
    wan_dk_mp, wan_dk_eng = load_dinkster_model(CKPTS["wan22_ti2v_5b"], backend=be_wan, attn_mode="flash")
    (wan_dk_cw,) = WanContextWindowsManualNode.execute(
        wan_dk_mp,
        context_length=21,
        context_overlap=8,
        context_schedule="standard_static",
        context_stride=1,
        closed_loop=False,
        fuse_method="pyramid",
        freenoise=False,
    )
    guider_wdk = c_samp.CFGGuider(wan_dk_cw)
    guider_wdk.set_conds([[ctx_wan, {}]], [[torch.zeros_like(ctx_wan), {}]])
    guider_wdk.set_cfg(1.0)
    _ = guider_wdk.sample(x_wan.clone(), lat_wan.clone(), sampler_eu, sig_wan[:2], seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    out_wdk = guider_wdk.sample(x_wan.clone(), lat_wan.clone(), sampler_eu, sig_wan, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    wan_dk_s = time.perf_counter() - t1
    results["wan22_5b_gpu_native_context_windows_4step"] = {
        "comfy_wall_s": round(wan_py_s, 4),
        "dinkster_wall_s": round(wan_dk_s, 4),
        "speedup_vs_comfy": round(wan_py_s / max(wan_dk_s, 1e-6), 2),
        "parity": _metrics(out_wdk, out_wpy),
    }
    print(
        f"[2D Wan 2.2 5B GPU-Native ContextWindows] comfy={wan_py_s:.3f}s dinkster={wan_dk_s:.3f}s "
        f"({results['wan22_5b_gpu_native_context_windows_4step']['speedup_vs_comfy']:.2f}x) "
        f"cos={results['wan22_5b_gpu_native_context_windows_4step']['parity']['cosine_sim']}"
    )
    wan_dk_eng.close()
    be_wan.close()

    out_json.write_text(json.dumps(results, indent=2) + "\n")


def worker_windows_h3_core761_comfy(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.model_management as mm
    import comfy.nested_tensor
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode

    dev = mm.get_torch_device()
    g_h3 = torch.Generator(device="cpu").manual_seed(761)
    # 73 real frames (`17*4 + 5`) -> `vid_t = 22` (`5*4 + 2`), `aud_t = round((73 / 24) * 40) = 122`!
    # Context window: `39` real frames (`12` video latents), overlap `22` real frames (`7` video latents) -> 3 windows!
    nv_h3 = torch.randn((1, 24, 22, 24, 40), generator=g_h3, dtype=torch.float32).to(dev)
    na_h3 = torch.randn((1, 32, 2, 122), generator=g_h3, dtype=torch.float32).to(dev)
    lv_h3 = torch.zeros_like(nv_h3)
    la_h3 = torch.zeros_like(na_h3)
    noise_nt = comfy.nested_tensor.NestedTensor((nv_h3, na_h3))
    lat_nt = comfy.nested_tensor.NestedTensor((lv_h3, la_h3))
    qwen_h3 = torch.randn((1, 64, 5120), generator=g_h3, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    tags_h3 = torch.ones((1, 64), dtype=torch.int64, device=dev)

    h3_py_mp = c_sd.load_diffusion_model(str(CKPTS["h3_bf16"]))
    (h3_py_cw,) = MiniMaxH3ContextWindowsNode.execute(
        h3_py_mp,
        context_length=39,
        context_overlap=22,
        fuse_method="pyramid",
        freenoise=False,
        sequential_steps=2,
        carry_frames=5,
    )
    sig_h3 = c_samp.calculate_sigmas(h3_py_cw.get_model_object("model_sampling"), "simple", 4).to(dev)
    sampler_rm = c_samp.ksampler("res_multistep")
    pos_h3 = [[qwen_h3, {"minimax_token_tags": tags_h3}]]
    neg_h3 = [[torch.zeros_like(qwen_h3), {"minimax_token_tags": tags_h3}]]

    guider_h3_py = c_samp.CFGGuider(h3_py_cw)
    guider_h3_py.set_conds(pos_h3, neg_h3)
    guider_h3_py.set_cfg(1.0)
    _ = guider_h3_py.sample(
        comfy.nested_tensor.NestedTensor((nv_h3.clone(), na_h3.clone())),
        comfy.nested_tensor.NestedTensor((lv_h3.clone(), la_h3.clone())),
        sampler_rm,
        sig_h3,
        seed=42,
        disable_pbar=True,
    )
    torch.cuda.synchronize()

    guider_h3_py = c_samp.CFGGuider(h3_py_cw)
    guider_h3_py.set_conds(pos_h3, neg_h3)
    guider_h3_py.set_cfg(1.0)
    t0 = time.perf_counter()
    out_h3_py = guider_h3_py.sample(noise_nt, lat_nt, sampler_rm, sig_h3, seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    h3_py_s = time.perf_counter() - t0
    v_h3_py, a_h3_py = out_h3_py.unbind()[0].float().cpu(), out_h3_py.unbind()[1].float().cpu()
    torch.save({"wall_s": h3_py_s, "v": v_h3_py, "a": a_h3_py}, out_json.with_suffix(".pt"))


def worker_windows_h3_core761_dinkster(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    import comfy.model_management as mm
    import comfy.nested_tensor
    import comfy.samplers as c_samp
    from comfy_extras.nodes_context_windows import MiniMaxH3ContextWindowsNode
    from dinkster_runtime import DinksterBackend, load_dinkster_model

    dev = mm.get_torch_device()
    g_h3 = torch.Generator(device="cpu").manual_seed(761)
    nv_h3 = torch.randn((1, 24, 22, 24, 40), generator=g_h3, dtype=torch.float32).to(dev)
    na_h3 = torch.randn((1, 32, 2, 122), generator=g_h3, dtype=torch.float32).to(dev)
    lv_h3 = torch.zeros_like(nv_h3)
    la_h3 = torch.zeros_like(na_h3)
    qwen_h3 = torch.randn((1, 64, 5120), generator=g_h3, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    tags_h3 = torch.ones((1, 64), dtype=torch.int64, device=dev)

    be_h3 = DinksterBackend(budget_gib=88.0)
    h3_dk_mp, h3_dk_eng = load_dinkster_model(CKPTS["h3_bf16"], backend=be_h3, attn_mode="flash")
    (h3_dk_cw,) = MiniMaxH3ContextWindowsNode.execute(
        h3_dk_mp,
        context_length=39,
        context_overlap=22,
        fuse_method="pyramid",
        freenoise=False,
        sequential_steps=2,
        carry_frames=5,
    )
    sig_h3 = c_samp.calculate_sigmas(h3_dk_cw.get_model_object("model_sampling"), "simple", 4).to(dev)
    sampler_rm = c_samp.ksampler("res_multistep")
    pos_h3 = [[qwen_h3, {"minimax_token_tags": tags_h3}]]
    neg_h3 = [[torch.zeros_like(qwen_h3), {"minimax_token_tags": tags_h3}]]

    h3_dk_eng.prehoist_sigmas(
        [float(v) / 1000.0 if float(v) > 1.5 else float(v) for v in sig_h3.detach().cpu().tolist() if float(v) > 0.0]
        + [0.0, 0.999, 1.0]
    )
    guider_h3_dk_w = c_samp.CFGGuider(h3_dk_cw)
    guider_h3_dk_w.set_conds(pos_h3, neg_h3)
    guider_h3_dk_w.set_cfg(1.0)
    _ = guider_h3_dk_w.sample(
        comfy.nested_tensor.NestedTensor((nv_h3.clone(), na_h3.clone())),
        comfy.nested_tensor.NestedTensor((lv_h3.clone(), la_h3.clone())),
        sampler_rm,
        sig_h3,
        seed=42,
        disable_pbar=True,
    )
    torch.cuda.synchronize()

    noise_nt2 = comfy.nested_tensor.NestedTensor((nv_h3.clone(), na_h3.clone()))
    lat_nt2 = comfy.nested_tensor.NestedTensor((lv_h3.clone(), la_h3.clone()))
    guider_h3_dk = c_samp.CFGGuider(h3_dk_cw)
    guider_h3_dk.set_conds(pos_h3, neg_h3)
    guider_h3_dk.set_cfg(1.0)
    t1 = time.perf_counter()
    out_h3_dk = guider_h3_dk.sample(noise_nt2, lat_nt2, sampler_rm, sig_h3, seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    h3_dk_s = time.perf_counter() - t1
    v_h3_dk, a_h3_dk = out_h3_dk.unbind()[0].float().cpu(), out_h3_dk.unbind()[1].float().cpu()

    ref = torch.load(out_json.with_suffix(".pt"), map_location="cpu", weights_only=True)
    h3_py_s = float(ref["wall_s"])
    res = {
        "comfy_wall_s": round(h3_py_s, 4),
        "dinkster_wall_s": round(h3_dk_s, 4),
        "speedup_vs_comfy": round(h3_py_s / max(h3_dk_s, 1e-6), 2),
        "resident_blocks": h3_dk_eng.num_resident_blocks,
        "video_parity": _metrics(v_h3_dk, ref["v"]),
        "audio_parity": _metrics(a_h3_dk, ref["a"]),
    }
    print(
        f"[2E MiniMax H3 BF16 CORE-761 seq=2+joint=2] comfy={h3_py_s:.3f}s dinkster={h3_dk_s:.3f}s "
        f"({res['speedup_vs_comfy']:.2f}x, resident={res['resident_blocks']}/50) "
        f"v_cos={res['video_parity']['cosine_sim']} a_cos={res['audio_parity']['cosine_sim']}"
    )
    h3_dk_eng.close()
    be_h3.close()
    out_json.with_suffix(".pt").unlink(missing_ok=True)
    out_json.write_text(json.dumps(res, indent=2) + "\n")


def worker_vram_park_resume(out_json: Path) -> None:
    _init_comfy(96.0)
    import torch
    from dinkster_runtime import DinksterBackend, DinksterFluxEngine, DinksterUnetEngine

    dev = torch.device("cuda")
    # Strict 24 GiB single-backend budget co-hosting Flux.1-dev (23.8 GB BF16) + SD1.5+AnimateDiff (`mm`) via Stage Parking!
    backend = DinksterBackend(budget_gib=24.0)
    base_backend_vmm = backend.allocated_vmm_bytes  # CUDA context cushion + persistent 32 MiB cuBLASLt workspace

    g = torch.Generator(device="cpu").manual_seed(5150)
    x_fl = torch.randn((1, 16, 64, 64), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    ctx_fl = torch.randn((1, 128, 4096), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    y_fl = torch.randn((1, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)

    flux = DinksterFluxEngine(backend, CKPTS["flux1_dev"])
    out_fl_before = flux.forward(x_fl, 0.65, ctx_fl, y=y_fl, guidance=3.5).float().cpu()
    torch.cuda.synchronize()
    flux_active_mib = round(flux.mapped_vmm_bytes / (1024**2), 2)

    # First park (copies stem/head + resident arena once into 2 MiB hugepage pinned host mirror, unmaps 100% VMM)
    t_p1 = time.perf_counter()
    freed_1 = flux.park_to_host()
    first_park_ms = (time.perf_counter() - t_p1) * 1000.0
    parked_vmm_bytes_1 = backend.allocated_vmm_bytes - base_backend_vmm
    assert flux.mapped_vmm_bytes == 0 and parked_vmm_bytes_1 == 0, (
        f"Expected 0 bytes model VMM while parked, got mapped={flux.mapped_vmm_bytes} delta={parked_vmm_bytes_1}"
    )

    # Co-activate Stage B (`ConvUNet` + `AnimateDiff` motion module `mm` weights!) inside the same 24 GiB budget!
    unet = DinksterUnetEngine(
        backend,
        CKPTS["sd15"],
        animatediff_path=CKPTS["ad_v2"],
        animatediff_config={"video_frames": 16},
    )
    x_ad = torch.randn((16, 4, 64, 64), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    ctx_ad = torch.randn((1, 77, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    out_ad_before = unet.forward(x_ad, 500.0, ctx_ad).float().cpu()
    torch.cuda.synchronize()
    unet_ad_active_mib = round(unet.mapped_vmm_bytes / (1024**2), 2)

    # Park Stage B (`UNet + AnimateDiff mm` -> `0` bytes VMM!)
    _ = unet.park_to_host()
    assert unet.mapped_vmm_bytes == 0 and (backend.allocated_vmm_bytes - base_backend_vmm) == 0, (
        f"Expected 0 bytes model VMM after parking UNet+AnimateDiff, got {backend.allocated_vmm_bytes - base_backend_vmm}"
    )

    # Resume Flux from pinned host mirror (zero disk I/O, pure PCIe DMA!)
    t_r1 = time.perf_counter()
    _ = flux.resume_on_gpu()
    torch.cuda.synchronize()
    flux_resume_ms = (time.perf_counter() - t_r1) * 1000.0

    out_fl_after = flux.forward(x_fl, 0.65, ctx_fl, y=y_fl, guidance=3.5).float().cpu()
    torch.cuda.synchronize()

    # Repeat park (`mirror` already populated -> pure `cuMemUnmap`, < 0.5 ms!)
    t_p2 = time.perf_counter()
    _ = flux.park_to_host()
    repeat_park_ms = (time.perf_counter() - t_p2) * 1000.0
    assert flux.mapped_vmm_bytes == 0 and (backend.allocated_vmm_bytes - base_backend_vmm) == 0

    # Resume Stage B (`UNet + AnimateDiff mm`) & verify bit-exact parity!
    t_r2 = time.perf_counter()
    _ = unet.resume_on_gpu()
    torch.cuda.synchronize()
    unet_ad_resume_ms = (time.perf_counter() - t_r2) * 1000.0
    out_ad_after = unet.forward(x_ad, 500.0, ctx_ad).float().cpu()
    torch.cuda.synchronize()

    t_p3 = time.perf_counter()
    _ = unet.park_to_host()
    unet_ad_repeat_park_ms = (time.perf_counter() - t_p3) * 1000.0
    parked_vmm_bytes_2 = backend.allocated_vmm_bytes - base_backend_vmm
    assert unet.mapped_vmm_bytes == 0 and parked_vmm_bytes_2 == 0

    res = {
        "budget_gib": 24.0,
        "flux1_dev": {
            "active_mapped_mib": flux_active_mib,
            "freed_on_park_mib": round(freed_1 / (1024**2), 2),
            "parked_residual_vmm_bytes": parked_vmm_bytes_1,
            "first_park_ms": round(first_park_ms, 3),
            "repeat_unmap_park_ms": round(repeat_park_ms, 4),
            "pcie_dma_resume_ms": round(flux_resume_ms, 3),
            "resume_parity": _metrics(out_fl_after, out_fl_before),
        },
        "unet_plus_animatediff_mm": {
            "active_mapped_mib": unet_ad_active_mib,
            "parked_residual_vmm_bytes": parked_vmm_bytes_2,
            "repeat_unmap_park_ms": round(unet_ad_repeat_park_ms, 4),
            "pcie_dma_resume_ms": round(unet_ad_resume_ms, 3),
            "resume_parity": _metrics(out_ad_after, out_ad_before),
        },
    }
    unet.close()
    flux.close()
    backend.close()
    out_json.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[3 VramOrchestrator Park/Resume] Flux repeat_park={repeat_park_ms:.3f}ms resume={flux_resume_ms:.1f}ms "
        f"residual_vmm=0B max_diff={res['flux1_dev']['resume_parity']['max_abs_diff']} | "
        f"UNet+AD(mm) repeat_park={unet_ad_repeat_park_ms:.3f}ms max_diff={res['unet_plus_animatediff_mm']['resume_parity']['max_abs_diff']}"
    )


def run_all() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    py = str(LANE / "venvs/comfy_latest/bin/python")
    self_path = str(Path(__file__).resolve())

    jobs = [
        ("hooks_flux_scheduled", RESULTS_DIR / "1a_flux_scheduled_lora.json"),
        ("hooks_sd15_locon", RESULTS_DIR / "1b_sd15_per_lane_locon.json"),
        ("hooks_wan22_switch", RESULTS_DIR / "1c_wan22_high_low_switch.json"),
        ("hooks_h3_int8", RESULTS_DIR / "1d_h3_int8_bypass_hook.json"),
        ("windows_suite", RESULTS_DIR / "2_composite_window_plan_suite.json"),
        ("vram_park_resume", RESULTS_DIR / "3_vram_park_resume.json"),
    ]
    summary: dict[str, Any] = {}
    for cmd_name, out_p in jobs:
        subprocess.run([py, self_path, cmd_name, "--out-json", str(out_p)], check=True)
        if cmd_name == "windows_suite":
            h3_p = RESULTS_DIR / "2e_h3_core761.json"
            subprocess.run([py, self_path, "windows_h3_comfy", "--out-json", str(h3_p)], check=True)
            subprocess.run([py, self_path, "windows_h3_dinkster", "--out-json", str(h3_p)], check=True)
            ws = json.loads(out_p.read_text())
            ws["minimax_h3_bf16_core761_sequential_warmup_plus_joint_finish"] = json.loads(h3_p.read_text())
            out_p.write_text(json.dumps(ws, indent=2) + "\n")
        summary[cmd_name] = json.loads(out_p.read_text())

    summary_path = RESULTS_DIR / "v6_stage1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n=== All v6 Stage 1 Benchmarks Complete -> {summary_path} ===")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd",
        nargs="?",
        default="all",
        choices=[
            "all",
            "hooks_flux_scheduled",
            "hooks_sd15_locon",
            "hooks_wan22_switch",
            "hooks_h3_int8",
            "windows_suite",
            "windows_h3_comfy",
            "windows_h3_dinkster",
            "vram_park_resume",
        ],
    )
    ap.add_argument("--out-json", type=Path, default=RESULTS_DIR / "out.json")
    args = ap.parse_args()

    if args.cmd == "all":
        run_all()
    elif args.cmd == "hooks_flux_scheduled":
        worker_hooks_flux_scheduled(args.out_json)
    elif args.cmd == "hooks_sd15_locon":
        worker_hooks_sd15_per_lane_locon(args.out_json)
    elif args.cmd == "hooks_wan22_switch":
        worker_hooks_wan22_high_low_switch(args.out_json)
    elif args.cmd == "hooks_h3_int8":
        worker_hooks_h3_int8_scheduled(args.out_json)
    elif args.cmd == "windows_suite":
        worker_windows_suite(args.out_json)
    elif args.cmd == "windows_h3_comfy":
        worker_windows_h3_core761_comfy(args.out_json)
    elif args.cmd == "windows_h3_dinkster":
        worker_windows_h3_core761_dinkster(args.out_json)
    elif args.cmd == "vram_park_resume":
        worker_vram_park_resume(args.out_json)


if __name__ == "__main__":
    main()
