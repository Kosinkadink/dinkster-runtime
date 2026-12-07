#!/usr/bin/env python3
"""Production-grade v5 UNet + AnimateDiff-Evolved + Flux (1 & 2) + Wan (2.1 & 2.2)
Parity & Multi-Budget (96 GiB / 24 GiB / 8 GiB) Benchmark Suite for `dinkster-runtime`.

Compares `dinkster-runtime` (both Zero-Copy Python `ModelPatcher` Bridge and Standalone Rust CLI)
directly against ComfyUI / `dinkster-inference` + `Kosinkadink/ComfyUI-AnimateDiff-Evolved`.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
COMFY_ROOT = LANE / "upstream-refs/ComfyUI"
ADE_ROOT = LANE / "upstream-refs/ComfyUI-AnimateDiff-Evolved"
CLI_BIN = LANE / "target/release/dinkster-cli"
FFI_SO = LANE / "target/release/libdinkster_ffi.so"
RESULTS_DIR = REPO / "benches/results/v5_unet_dit"

CKPTS = {
    "sd15_st": MODELS / "checkpoints/v1-5-pruned-emaonly-fp16.safetensors",
    "sd15_ckpt": MODELS / "checkpoints/Anything-V3.0-pruned.ckpt",
    "sd15_vae_st": MODELS / "vae/vae-ft-mse-840000-ema-pruned.safetensors",
    "sd15_vae_pt": MODELS / "vae/final-pruned.vae.pt",
    "ad_v2_ckpt": MODELS / "animatediff_models/ComfyUIOld/mm_sd_v15_v2.ckpt",
    "ad_v3_ckpt": MODELS / "animatediff_models/ComfyUIOld/v3_sd15_mm.ckpt",
    "ad_sdxl_ckpt": MODELS / "animatediff_models/ComfyUIOld/mm_sdxl_v10_beta.ckpt",
    "ad_hotshot_pth": MODELS / "animatediff_models/ComfyUIOld/hotshotxl_mm_v1.pth",
    "sdxl_base": MODELS / "animatediff_models/ComfyUIOld-relocated/sd_xl_base_1.0.safetensors",
    "sdxl_vae": MODELS / "vae/sdxl_vae.safetensors",
    "flux1_schnell": MODELS / "diffusion_models/flux1-schnell.safetensors",
    "flux1_dev": MODELS / "diffusion_models/flux1-dev.safetensors",
    "flux2_klein_4b": MODELS / "diffusion_models/ComfyUIOld-relocated/flux-2-klein-4b.safetensors",
    "flux2_dev": MODELS / "diffusion_models/flux2-dev.safetensors",
    "wan22_ti2v_5b": MODELS / "diffusion_models/ComfyUIOld-relocated/wan2.2_ti2v_5B_fp16.safetensors",
    "wan22_t2v_14b": MODELS / "diffusion_models/wan2.2_t2v_high_noise_14B_fp16.safetensors",
    "wan21_t2v_14b": MODELS / "diffusion_models/data--model-artifacts/wan2.1_t2v_14B_bf16.safetensors",
}

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))


def _setup_comfy_paths() -> None:
    os.environ["TQDM_DISABLE"] = "1"
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    if str(ADE_ROOT) not in sys.path:
        sys.path.insert(0, str(ADE_ROOT))
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))


class NvmlMonitor:
    def __init__(self, gpu_uuid: str) -> None:
        import pynvml

        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.baseline_used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.total_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).total
        self.peak_used = self.baseline_used
        self._stop = False
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop:
            used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
            with self._lock:
                if used > self.peak_used:
                    self.peak_used = used
            time.sleep(0.005)

    def stop_delta_mib(self) -> float:
        self._stop = True
        self._thread.join(timeout=1.0)
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            if used > self.peak_used:
                self.peak_used = used
        return round((self.peak_used - self.baseline_used) / (1024**2), 2)


def _init_comfy_budget(budget_gib: float) -> tuple[str, int]:
    _setup_comfy_paths()
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total
    budget_bytes = int(budget_gib * (1024**3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    # Enable `cuda_malloc` (`cudaMallocAsync`) BEFORE `import torch`, matching latest `ComfyUI/main.py`!
    try:
        import cuda_malloc  # noqa: F401
    except Exception:
        pass

    try:
        import comfy_aimdo.control

        comfy_aimdo.control.init(
            simple_vram_headroom=headroom_bytes if headroom_bytes > 0 else None,
            nvml_pressure=True,
        )
    except Exception:
        pass

    import torch
    import comfy.cli_args as cli_args

    cli_args.args.enable_dynamic_vram = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024**3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    return gpu_uuid, budget_bytes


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
    mse = err_sq / max(1, int(a.numel()))
    psnr01 = 10.0 * math.log10(1.0 / mse) if mse > 0.0 else 999.0
    return {
        "cosine_sim": round(cos, 6),
        "sqnr_db": round(sqnr, 2),
        "psnr_01_db": round(psnr01, 2),
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
    }


def _free_torch() -> None:
    import torch
    import comfy.model_management as mm

    mm.unload_all_models()
    if hasattr(mm, "cleanup_models_gc"):
        mm.cleanup_models_gc()
    if hasattr(mm, "cleanup_models"):
        mm.cleanup_models()
    gc.collect()
    mm.soft_empty_cache(True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


# ============================================================================
# Phase A: Comprehensive Numerical Parity Suite
# ============================================================================


def run_parity_suite(out_json: Path) -> None:
    _init_comfy_budget(96.0)
    import torch
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import folder_paths
    from dinkster_runtime import (
        DinksterBackend,
        DinksterFluxEngine,
        DinksterUnetEngine,
        DinksterVaeEngine,
        DinksterWanEngine,
        patch_dinkster_model,
    )

    dev = mm.get_torch_device()
    report: dict[str, Any] = {}

    # ------------------------------------------------------------------------
    # A1. AutoencoderKL Parity (.safetensors, legacy .pt, embedded .ckpt, SDXL)
    # ------------------------------------------------------------------------
    print("=== [A1] AutoencoderKL Parity (.safetensors / .pt / .ckpt / SDXL) ===", flush=True)
    g = torch.Generator(device="cpu").manual_seed(1234)
    z_sd15 = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16)
    img_in = (torch.rand((1, 3, 256, 256), generator=g, dtype=torch.float32) * 2.0 - 1.0).to(device=dev)

    vae_results: dict[str, Any] = {}
    for tag, path in [
        ("sd15_vae_safetensors", CKPTS["sd15_vae_st"]),
        ("sd15_vae_legacy_pt", CKPTS["sd15_vae_pt"]),
        ("sdxl_vae_safetensors", CKPTS["sdxl_vae"]),
    ]:
        sd = comfy.utils.load_torch_file(str(path), safe_load=True)
        py_vae = comfy.sd.VAE(sd=sd, dtype=torch.bfloat16)
        py_vae.first_stage_model.to(dev)
        with torch.no_grad():
            py_dec = py_vae.first_stage_model.decode(z_sd15).float().cpu()
            py_enc = py_vae.first_stage_model.encode(img_in.to(torch.bfloat16))
            if isinstance(py_enc, torch.Tensor):
                py_enc_m = py_enc[:, :4].float().cpu()
            else:
                py_enc_m = py_enc[0].float().cpu()
        del py_vae, sd
        _free_torch()

        be = DinksterBackend(budget_gib=8.0)
        rs_vae = DinksterVaeEngine(be, path)
        rs_dec = rs_vae.decode(z_sd15).float().cpu()
        rs_enc = rs_vae.encode(img_in.float().cpu()).float().cpu()
        m_dec = _metrics(rs_dec, py_dec)
        m_enc = _metrics(rs_enc, py_enc_m)
        print(f"  {tag}: decode cos={m_dec['cosine_sim']} PSNR={m_dec['psnr_01_db']} dB | encode cos={m_enc['cosine_sim']}", flush=True)
        vae_results[tag] = {"decode": m_dec, "encode": m_enc}
        rs_vae.close()
        be.close()

    # Also test embedded `first_stage_model.*` directly from `Anything-V3.0-pruned.ckpt`!
    _, _, ckpt_vae, _ = comfy.sd.load_checkpoint_guess_config(
        str(CKPTS["sd15_ckpt"]), output_vae=True, output_clip=False
    )
    ckpt_vae.first_stage_model.to(device=dev, dtype=torch.bfloat16)
    with torch.no_grad():
        py_ckpt_dec = ckpt_vae.first_stage_model.decode(z_sd15).float().cpu()
    del ckpt_vae
    _free_torch()
    be = DinksterBackend(budget_gib=8.0)
    rs_ckpt_vae = DinksterVaeEngine(be, CKPTS["sd15_ckpt"])
    rs_ckpt_dec = rs_ckpt_vae.decode(z_sd15).float().cpu()
    m_ckpt_dec = _metrics(rs_ckpt_dec, py_ckpt_dec)
    print(f"  anything_v3_embedded_ckpt_vae: decode cos={m_ckpt_dec['cosine_sim']} PSNR={m_ckpt_dec['psnr_01_db']} dB", flush=True)
    vae_results["anything_v3_embedded_ckpt_vae"] = {"decode": m_ckpt_dec}
    rs_ckpt_vae.close()
    be.close()
    report["autoencoder_kl"] = vae_results

    # ------------------------------------------------------------------------
    # A2. SD1.5 ConvUNet Parity (.safetensors & legacy .ckpt + 20-step E2E CFG=7.0)
    # ------------------------------------------------------------------------
    print("=== [A2] SD1.5 ConvUNet Parity (.safetensors & .ckpt) ===", flush=True)
    sd15_results: dict[str, Any] = {}
    g = torch.Generator(device="cpu").manual_seed(2026)
    x_sd15 = torch.randn((2, 4, 64, 64), generator=g, dtype=torch.float32)
    ctx_sd15 = torch.randn((2, 77, 768), generator=g, dtype=torch.float32) * 0.35
    noise_e2e = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32)
    pos_cond = [[ctx_sd15[0:1], {}]]
    neg_cond = [[ctx_sd15[1:2], {}]]

    for tag, path in [
        ("sd15_safetensors", CKPTS["sd15_st"]),
        ("anything_v3_legacy_ckpt", CKPTS["sd15_ckpt"]),
    ]:
        mp, _, _, _ = comfy.sd.load_checkpoint_guess_config(
            str(path), output_vae=False, output_clip=False
        )
        mm.load_models_gpu([mp])
        dm = mp.model.diffusion_model
        with torch.no_grad():
            x_d = x_sd15.to(device=dev, dtype=mp.model.get_dtype_inference())
            c_d = ctx_sd15.to(device=dev, dtype=mp.model.get_dtype_inference())
            t_d = torch.tensor([850.0, 850.0], device=dev, dtype=torch.float32)
            py_step = dm(x_d, t_d, context=c_d).float().cpu()

        # 20-step E2E KSampler via CFGGuider on PyTorch
        sampler = comfy.samplers.ksampler("euler")
        sigmas = comfy.samplers.calculate_sigmas(mp.model.model_sampling, "normal", 20).cpu()
        guider_py = comfy.samplers.CFGGuider(mp)
        guider_py.set_conds(pos_cond, neg_cond)
        guider_py.set_cfg(7.0)
        py_lat_20 = guider_py.sample(
            noise_e2e.clone(), torch.zeros_like(noise_e2e), sampler, sigmas, seed=42, disable_pbar=True
        ).float().cpu()

        # Now patch the exact same ModelPatcher onto `dinkster-runtime`!
        be = DinksterBackend(budget_gib=12.0)
        patched_mp, rs_unet = patch_dinkster_model(mp, path, backend=be)
        rs_step = rs_unet.forward(
            x_sd15.to(device=dev, dtype=torch.bfloat16),
            torch.tensor([850.0, 850.0], device=dev, dtype=torch.float32),
            ctx_sd15.to(device=dev, dtype=torch.bfloat16),
        ).float().cpu()

        guider_rs = comfy.samplers.CFGGuider(patched_mp)
        guider_rs.set_conds(pos_cond, neg_cond)
        guider_rs.set_cfg(7.0)
        rs_lat_20 = guider_rs.sample(
            noise_e2e.clone(), torch.zeros_like(noise_e2e), sampler, sigmas, seed=42, disable_pbar=True
        ).float().cpu()

        m_s = _metrics(rs_step, py_step)
        m_20 = _metrics(rs_lat_20, py_lat_20)
        print(f"  {tag}: single_step cos={m_s['cosine_sim']} SQNR={m_s['sqnr_db']} dB | 20-step CFG=7 cos={m_20['cosine_sim']} SQNR={m_20['sqnr_db']} dB", flush=True)
        sd15_results[tag] = {"single_step": m_s, "e2e_20step_cfg7": m_20}

        rs_unet.close()
        be.close()
        del dm, mp, patched_mp, guider_py, guider_rs
        _free_torch()
    report["sd15_unet"] = sd15_results

    # ------------------------------------------------------------------------
    # A3. Native AnimateDiff-Evolved Parity vs Kosinkadink/ComfyUI-AnimateDiff-Evolved
    #     (16-frame v2 & v3 + 24-frame Sliding Temporal Context Window Pyramid)
    # ------------------------------------------------------------------------
    print("=== [A3] Native AnimateDiff-Evolved Parity vs ComfyUI-AnimateDiff-Evolved ===", flush=True)
    from animatediff.utils_model import Folders, BetaSchedules
    from animatediff.model_injection import load_motion_module_gen2
    from animatediff.nodes_gen2 import ApplyAnimateDiffModelNode, UseEvolvedSamplingNode
    from animatediff.nodes_context import StandardUniformContextOptionsNode
    from animatediff.context import ContextFuseMethod

    folder_paths.add_model_folder_path(
        Folders.ANIMATEDIFF_MODELS, str(MODELS / "animatediff_models/ComfyUIOld")
    )
    ad_results: dict[str, Any] = {}

    base_mp, _, _, _ = comfy.sd.load_checkpoint_guess_config(
        str(CKPTS["sd15_st"]), output_vae=False, output_clip=False
    )

    for ad_tag, mm_name, mm_path, n_frames, ctx_len in [
        ("ad_v2_16f", "mm_sd_v15_v2.ckpt", CKPTS["ad_v2_ckpt"], 16, 0),
        ("ad_v3_16f", "v3_sd15_mm.ckpt", CKPTS["ad_v3_ckpt"], 16, 0),
        ("ad_v2_24f_sliding_ctx16_ov4_pyramid", "mm_sd_v15_v2.ckpt", CKPTS["ad_v2_ckpt"], 24, 16),
    ]:
        g_ad = torch.Generator(device="cpu").manual_seed(3333 + n_frames)
        noise_ad = torch.randn((n_frames, 4, 48, 48), generator=g_ad, dtype=torch.float32)

        mm_patcher = load_motion_module_gen2(model_name=mm_name)
        m_models = ApplyAnimateDiffModelNode.execute(motion_model=mm_patcher).result[0]
        ctx_opts = None
        if ctx_len > 0:
            ctx_opts = StandardUniformContextOptionsNode.execute(
                context_length=ctx_len,
                context_stride=1,
                context_overlap=4,
                fuse_method=ContextFuseMethod.PYRAMID,
            ).result[0]
        ad_py_mp = UseEvolvedSamplingNode.execute(
            model=base_mp,
            beta_schedule=BetaSchedules.AUTOSELECT,
            m_models=m_models,
            context_options=ctx_opts,
        ).result[0]

        sampler = comfy.samplers.ksampler("euler")
        sigmas_8 = comfy.samplers.calculate_sigmas(
            ad_py_mp.get_model_object("model_sampling"), "normal", 8
        ).cpu()
        sigmas_1 = sigmas_8[:2]
        guider_py1 = comfy.samplers.CFGGuider(ad_py_mp)
        guider_py1.set_conds(pos_cond, neg_cond)
        guider_py1.set_cfg(7.0)
        py_ad_1 = guider_py1.sample(
            noise_ad.clone(), torch.zeros_like(noise_ad), sampler, sigmas_1, seed=77, disable_pbar=True
        ).float().cpu()

        guider_py = comfy.samplers.CFGGuider(ad_py_mp)
        guider_py.set_conds(pos_cond, neg_cond)
        guider_py.set_cfg(7.0)
        py_ad_lat = guider_py.sample(
            noise_ad.clone(), torch.zeros_like(noise_ad), sampler, sigmas_8, seed=77, disable_pbar=True
        ).float().cpu()
        del ad_py_mp, mm_patcher, m_models, guider_py, guider_py1
        _free_torch()

        # Patch fresh clone of `base_mp` (with identical autoselected beta_schedule!) onto `dinkster-runtime`
        rs_base_clone = base_mp.clone()
        # Match AnimateDiff-Evolved autoselected `sqrt_linear (AnimateDiff)` model_sampling for exact apples-to-apples schedule!
        new_ms = BetaSchedules.to_model_sampling(BetaSchedules.SQRT_LINEAR, rs_base_clone)
        if new_ms is not None:
            rs_base_clone.add_object_patch("model_sampling", new_ms)

        be = DinksterBackend(budget_gib=16.0)
        ad_cfg = {
            "video_frames": n_frames,
            "effect_multival": 1.0,
            "scale_multival": 1.0,
            "context_length": ctx_len,
            "context_stride": 1,
            "context_overlap": 4,
            "schedule": "uniform_standard",
            "fuse_method": "pyramid",
            "closed_loop": False,
        }
        patched_ad_mp, rs_ad_unet = patch_dinkster_model(
            rs_base_clone,
            CKPTS["sd15_st"],
            backend=be,
            animatediff_path=mm_path,
            animatediff_config=ad_cfg,
        )
        sigmas_rs = comfy.samplers.calculate_sigmas(
            patched_ad_mp.get_model_object("model_sampling"), "normal", 8
        ).cpu()
        guider_rs1 = comfy.samplers.CFGGuider(patched_ad_mp)
        guider_rs1.set_conds(pos_cond, neg_cond)
        guider_rs1.set_cfg(7.0)
        rs_ad_1 = guider_rs1.sample(
            noise_ad.clone(), torch.zeros_like(noise_ad), sampler, sigmas_rs[:2], seed=77, disable_pbar=True
        ).float().cpu()

        guider_rs = comfy.samplers.CFGGuider(patched_ad_mp)
        guider_rs.set_conds(pos_cond, neg_cond)
        guider_rs.set_cfg(7.0)
        rs_ad_lat = guider_rs.sample(
            noise_ad.clone(), torch.zeros_like(noise_ad), sampler, sigmas_rs, seed=77, disable_pbar=True
        ).float().cpu()

        m_ad1 = _metrics(rs_ad_1, py_ad_1)
        m_ad = _metrics(rs_ad_lat, py_ad_lat)
        print(
            f"  {ad_tag}: 1-step cos={m_ad1['cosine_sim']} SQNR={m_ad1['sqnr_db']} dB | "
            f"8-step CFG=7 cos={m_ad['cosine_sim']} SQNR={m_ad['sqnr_db']} dB max_abs={m_ad['max_abs_diff']}",
            flush=True,
        )
        ad_results[ad_tag] = {"single_step_cfg7": m_ad1, "e2e_8step_cfg7": m_ad}

        rs_ad_unet.close()
        be.close()
        del patched_ad_mp, rs_base_clone, guider_rs, guider_rs1
        _free_torch()

    del base_mp
    _free_torch()
    report["animatediff_evolved"] = ad_results

    # ------------------------------------------------------------------------
    # A4. SDXL ConvUNet Parity (1024x1024, adm_in_channels=2816, single-step & 12-step CFG=7 + HotshotXL .pth load check)
    # ------------------------------------------------------------------------
    print("=== [A4] SDXL ConvUNet Parity (1024x1024 + HotshotXL .pth) ===", flush=True)
    sdxl_mp, _, _, _ = comfy.sd.load_checkpoint_guess_config(
        str(CKPTS["sdxl_base"]), output_vae=False, output_clip=False
    )
    mm.load_models_gpu([sdxl_mp])
    g_xl = torch.Generator(device="cpu").manual_seed(4040)
    x_xl = torch.randn((2, 4, 128, 128), generator=g_xl, dtype=torch.float32)
    ctx_xl = torch.randn((2, 77, 2048), generator=g_xl, dtype=torch.float32) * 0.35
    adm_xl = torch.randn((2, 2816), generator=g_xl, dtype=torch.float32) * 0.35
    with torch.no_grad():
        dt_xl = sdxl_mp.model.get_dtype_inference()
        py_xl_step = sdxl_mp.model.diffusion_model(
            x_xl.to(device=dev, dtype=dt_xl),
            torch.tensor([700.0, 700.0], device=dev, dtype=torch.float32),
            context=ctx_xl.to(device=dev, dtype=dt_xl),
            y=adm_xl.to(device=dev, dtype=dt_xl),
        ).float().cpu()

    noise_xl = torch.randn((1, 4, 128, 128), generator=g_xl, dtype=torch.float32)
    pos_xl = [[ctx_xl[0:1], {"pooled_output": adm_xl[0:1, :1280], "width": 1024, "height": 1024, "crop_w": 0, "crop_h": 0, "target_width": 1024, "target_height": 1024}]]
    neg_xl = [[ctx_xl[1:2], {"pooled_output": adm_xl[1:2, :1280], "width": 1024, "height": 1024, "crop_w": 0, "crop_h": 0, "target_width": 1024, "target_height": 1024}]]
    sampler = comfy.samplers.ksampler("euler")
    sigmas_xl = comfy.samplers.calculate_sigmas(sdxl_mp.model.model_sampling, "normal", 12).cpu()
    guider_xl_py = comfy.samplers.CFGGuider(sdxl_mp)
    guider_xl_py.set_conds(pos_xl, neg_xl)
    guider_xl_py.set_cfg(7.0)
    py_xl_12 = guider_xl_py.sample(
        noise_xl.clone(), torch.zeros_like(noise_xl), sampler, sigmas_xl, seed=99, disable_pbar=True
    ).float().cpu()

    be = DinksterBackend(budget_gib=16.0)
    patched_xl, rs_xl_unet = patch_dinkster_model(sdxl_mp, CKPTS["sdxl_base"], backend=be)
    rs_xl_step = rs_xl_unet.forward(
        x_xl.to(device=dev, dtype=torch.bfloat16),
        torch.tensor([700.0, 700.0], device=dev, dtype=torch.float32),
        ctx_xl.to(device=dev, dtype=torch.bfloat16),
        y=adm_xl.to(device=dev, dtype=torch.bfloat16),
    ).float().cpu()

    guider_xl_rs = comfy.samplers.CFGGuider(patched_xl)
    guider_xl_rs.set_conds(pos_xl, neg_xl)
    guider_xl_rs.set_cfg(7.0)
    rs_xl_12 = guider_xl_rs.sample(
        noise_xl.clone(), torch.zeros_like(noise_xl), sampler, sigmas_xl, seed=99, disable_pbar=True
    ).float().cpu()

    # Also verify HotshotXL (.pth) attaches & runs cleanly on SDXL!
    rs_xl_unet.attach_animatediff(CKPTS["ad_hotshot_pth"], video_frames=8)
    hs_out = rs_xl_unet.forward(
        torch.randn((8, 4, 32, 32), generator=g_xl, dtype=torch.float32).to(device=dev, dtype=torch.bfloat16),
        torch.tensor([500.0], device=dev, dtype=torch.float32),
        ctx_xl[0:1].to(device=dev, dtype=torch.bfloat16),
        y=adm_xl[0:1].expand(8, -1).to(device=dev, dtype=torch.bfloat16),
    )
    hotshot_finite = bool(torch.isfinite(hs_out).all().item())

    m_xl_s = _metrics(rs_xl_step, py_xl_step)
    m_xl_12 = _metrics(rs_xl_12, py_xl_12)
    print(f"  SDXL 1024x1024: single_step cos={m_xl_s['cosine_sim']} SQNR={m_xl_s['sqnr_db']} dB | 12-step CFG=7 cos={m_xl_12['cosine_sim']} SQNR={m_xl_12['sqnr_db']} dB | HotshotXL(.pth) finite={hotshot_finite}", flush=True)
    report["sdxl_unet"] = {
        "single_step": m_xl_s,
        "e2e_12step_cfg7": m_xl_12,
        "hotshotxl_pth_finite": hotshot_finite,
    }
    rs_xl_unet.close()
    be.close()
    del sdxl_mp, patched_xl
    _free_torch()

    # ------------------------------------------------------------------------
    # A5. Flux MMDiT Parity (Flux.1-schnell 1024x1024 + Flux.1-dev w/ guidance + Flux.2-Klein 4B!)
    # ------------------------------------------------------------------------
    print("=== [A5] Flux MMDiT Parity (Flux.1-schnell, Flux.1-dev, Flux.2-Klein 4B) ===", flush=True)
    flux_results: dict[str, Any] = {}
    g_fl = torch.Generator(device="cpu").manual_seed(5050)

    # 5a. Flux.1-schnell single-step + 4-step E2E 1024x1024
    fl_mp = comfy.sd.load_diffusion_model(str(CKPTS["flux1_schnell"]))
    mm.load_models_gpu([fl_mp])
    x_fl = torch.randn((1, 16, 128, 128), generator=g_fl, dtype=torch.float32)
    ctx_fl = torch.randn((1, 256, 4096), generator=g_fl, dtype=torch.float32) * 0.25
    y_fl = torch.randn((1, 768), generator=g_fl, dtype=torch.float32) * 0.25
    with torch.no_grad():
        dt_fl = fl_mp.model.get_dtype_inference()
        py_fl_step = fl_mp.model.diffusion_model(
            x_fl.to(device=dev, dtype=dt_fl),
            torch.tensor([0.75], device=dev, dtype=torch.float32),
            context=ctx_fl.to(device=dev, dtype=dt_fl),
            y=y_fl.to(device=dev, dtype=dt_fl),
        ).float().cpu()

    pos_fl = [[ctx_fl, {"pooled_output": y_fl}]]
    neg_fl = [[torch.zeros_like(ctx_fl), {"pooled_output": torch.zeros_like(y_fl)}]]
    sigmas_fl = comfy.samplers.calculate_sigmas(fl_mp.model.model_sampling, "simple", 4).cpu()
    guider_fl_py = comfy.samplers.CFGGuider(fl_mp)
    guider_fl_py.set_conds(pos_fl, neg_fl)
    guider_fl_py.set_cfg(1.0)
    py_fl_4 = guider_fl_py.sample(
        x_fl.clone(), torch.zeros_like(x_fl), sampler, sigmas_fl, seed=55, disable_pbar=True
    ).float().cpu()

    be = DinksterBackend(budget_gib=32.0)
    patched_fl, rs_fl = patch_dinkster_model(fl_mp, CKPTS["flux1_schnell"], backend=be)
    rs_fl_step = rs_fl.forward(
        x_fl.to(device=dev, dtype=torch.bfloat16),
        torch.tensor([0.75], device=dev, dtype=torch.float32),
        ctx_fl.to(device=dev, dtype=torch.bfloat16),
        y=y_fl.to(device=dev, dtype=torch.bfloat16),
    ).float().cpu()
    guider_fl_rs = comfy.samplers.CFGGuider(patched_fl)
    guider_fl_rs.set_conds(pos_fl, neg_fl)
    guider_fl_rs.set_cfg(1.0)
    rs_fl_4 = guider_fl_rs.sample(
        x_fl.clone(), torch.zeros_like(x_fl), sampler, sigmas_fl, seed=55, disable_pbar=True
    ).float().cpu()

    m_fl_s = _metrics(rs_fl_step, py_fl_step)
    m_fl_4 = _metrics(rs_fl_4, py_fl_4)
    print(f"  flux1_schnell 1024x1024: single_step cos={m_fl_s['cosine_sim']} SQNR={m_fl_s['sqnr_db']} dB | 4-step E2E cos={m_fl_4['cosine_sim']} SQNR={m_fl_4['sqnr_db']} dB", flush=True)
    flux_results["flux1_schnell"] = {"single_step": m_fl_s, "e2e_4step": m_fl_4}
    rs_fl.close()
    be.close()
    del fl_mp, patched_fl
    _free_torch()

    # 5b. Flux.1-dev single-step with `guidance = 3.5`
    fld_mp = comfy.sd.load_diffusion_model(str(CKPTS["flux1_dev"]))
    mm.load_models_gpu([fld_mp])
    x_fld = torch.randn((1, 16, 64, 64), generator=g_fl, dtype=torch.float32)
    with torch.no_grad():
        dt_fld = fld_mp.model.get_dtype_inference()
        py_fld_step = fld_mp.model.diffusion_model(
            x_fld.to(device=dev, dtype=dt_fld),
            torch.tensor([0.62], device=dev, dtype=torch.float32),
            context=ctx_fl.to(device=dev, dtype=dt_fld),
            y=y_fl.to(device=dev, dtype=dt_fld),
            guidance=torch.tensor([3.5], device=dev, dtype=torch.float32),
        ).float().cpu()
    del fld_mp
    _free_torch()
    be = DinksterBackend(budget_gib=32.0)
    rs_fld = DinksterFluxEngine(be, CKPTS["flux1_dev"])
    rs_fld_step = rs_fld.forward(
        x_fld.to(device=dev, dtype=torch.bfloat16),
        torch.tensor([0.62], device=dev, dtype=torch.float32),
        ctx_fl.to(device=dev, dtype=torch.bfloat16),
        y=y_fl.to(device=dev, dtype=torch.bfloat16),
        guidance=torch.tensor([3.5], device=dev, dtype=torch.float32),
    ).float().cpu()
    m_fld = _metrics(rs_fld_step, py_fld_step)
    print(f"  flux1_dev (guidance=3.5): single_step cos={m_fld['cosine_sim']} SQNR={m_fld['sqnr_db']} dB", flush=True)
    flux_results["flux1_dev"] = {"single_step": m_fld}
    rs_fld.close()
    be.close()

    # 5c. Flux.2-Klein 4B (4D EmbedND + global_modulation + SiLUActivation!)
    if CKPTS["flux2_klein_4b"].exists():
        fl2_mp = comfy.sd.load_diffusion_model(str(CKPTS["flux2_klein_4b"]))
        mm.load_models_gpu([fl2_mp])
        dm2 = fl2_mp.model.diffusion_model
        c2_in = int(dm2.in_channels // (dm2.patch_size * dm2.patch_size))
        ctx2_dim = int(dm2.params.context_in_dim)
        x_fl2 = torch.randn((1, c2_in, 32, 32), generator=g_fl, dtype=torch.float32)
        ctx_fl2 = torch.randn((1, 128, ctx2_dim), generator=g_fl, dtype=torch.float32) * 0.25
        g2 = torch.tensor([3.5], device=dev, dtype=torch.float32) if dm2.params.guidance_embed else None
        with torch.no_grad():
            dt2 = fl2_mp.model.get_dtype_inference()
            py_fl2_step = dm2(
                x_fl2.to(device=dev, dtype=dt2),
                torch.tensor([0.55], device=dev, dtype=torch.float32),
                context=ctx_fl2.to(device=dev, dtype=dt2),
                y=None,
                guidance=g2,
            ).float().cpu()
        del dm2, fl2_mp
        _free_torch()

        be = DinksterBackend(budget_gib=16.0)
        rs_fl2 = DinksterFluxEngine(be, CKPTS["flux2_klein_4b"])
        rs_fl2_step = rs_fl2.forward(
            x_fl2.to(device=dev, dtype=torch.bfloat16),
            torch.tensor([0.55], device=dev, dtype=torch.float32),
            ctx_fl2.to(device=dev, dtype=torch.bfloat16),
            y=None,
            guidance=g2,
        ).float().cpu()
        m_fl2 = _metrics(rs_fl2_step, py_fl2_step)
        print(f"  flux2_klein_4b: single_step cos={m_fl2['cosine_sim']} SQNR={m_fl2['sqnr_db']} dB", flush=True)
        flux_results["flux2_klein_4b"] = {"single_step": m_fl2}
        rs_fl2.close()
        be.close()

    # 5d. Flux.2-dev 32B (hidden_size=6144, 48 heads of 128, 4D EmbedND + global_modulation + SiLUActivation!)
    if CKPTS["flux2_dev"].exists():
        fl2d_mp = comfy.sd.load_diffusion_model(str(CKPTS["flux2_dev"]))
        mm.load_models_gpu([fl2d_mp])
        dm2d = fl2d_mp.model.diffusion_model
        c2d_in = int(dm2d.in_channels // (dm2d.patch_size * dm2d.patch_size))
        ctx2d_dim = int(dm2d.params.context_in_dim)
        x_fl2d = torch.randn((1, c2d_in, 32, 32), generator=g_fl, dtype=torch.float32)
        ctx_fl2d = torch.randn((1, 128, ctx2d_dim), generator=g_fl, dtype=torch.float32) * 0.25
        g2d = torch.tensor([3.5], device=dev, dtype=torch.float32) if dm2d.params.guidance_embed else None
        with torch.no_grad():
            dt2d = fl2d_mp.model.get_dtype_inference()
            py_fl2d_step = dm2d(
                x_fl2d.to(device=dev, dtype=dt2d),
                torch.tensor([0.55], device=dev, dtype=torch.float32),
                context=ctx_fl2d.to(device=dev, dtype=dt2d),
                y=None,
                guidance=g2d,
            ).float().cpu()
        del dm2d, fl2d_mp
        _free_torch()

        be = DinksterBackend(budget_gib=80.0)
        rs_fl2d = DinksterFluxEngine(be, CKPTS["flux2_dev"])
        rs_fl2d_step = rs_fl2d.forward(
            x_fl2d.to(device=dev, dtype=torch.bfloat16),
            torch.tensor([0.55], device=dev, dtype=torch.float32),
            ctx_fl2d.to(device=dev, dtype=torch.bfloat16),
            y=None,
            guidance=g2d,
        ).float().cpu()
        m_fl2d = _metrics(rs_fl2d_step, py_fl2d_step)
        print(f"  flux2_dev_32b: single_step cos={m_fl2d['cosine_sim']} SQNR={m_fl2d['sqnr_db']} dB", flush=True)
        flux_results["flux2_dev_32b"] = {"single_step": m_fl2d}
        rs_fl2d.close()
        be.close()
    report["flux_mmdit"] = flux_results

    # ------------------------------------------------------------------------
    # A6. Wan Cross-Attn Video DiT Parity (Wan 2.2 TI2V 5B uniform + per-frame [B, L] & Wan 2.1 T2V 14B!)
    # ------------------------------------------------------------------------
    print("=== [A6] Wan Cross-Attn Video DiT Parity (Wan 2.2 TI2V 5B & Wan 2.1 T2V 14B) ===", flush=True)
    wan_results: dict[str, Any] = {}
    g_w = torch.Generator(device="cpu").manual_seed(6060)

    # 6a. Wan 2.2 TI2V 5B (48 channels, uniform [B] AND per-frame [B, F] timesteps + 6-step CFG=5 E2E)
    w22_mp = comfy.sd.load_diffusion_model(str(CKPTS["wan22_ti2v_5b"]))
    mm.load_models_gpu([w22_mp])
    dm_w22 = w22_mp.model.diffusion_model
    w22_in = int(dm_w22.in_dim)
    x_w22 = torch.randn((1, w22_in, 5, 32, 32), generator=g_w, dtype=torch.float32)
    ctx_w22 = torch.randn((1, 128, int(dm_w22.text_dim)), generator=g_w, dtype=torch.float32) * 0.25
    t_unif = torch.tensor([750.0], device=dev, dtype=torch.float32)
    t_per_frame = torch.tensor([[0.0, 750.0, 750.0, 750.0, 750.0]], device=dev, dtype=torch.float32)
    with torch.no_grad():
        dt_w22 = w22_mp.model.get_dtype_inference()
        py_w22_unif = dm_w22(
            x_w22.to(device=dev, dtype=dt_w22),
            t_unif,
            context=ctx_w22.to(device=dev, dtype=dt_w22),
        ).float().cpu()
        py_w22_pf = dm_w22(
            x_w22.to(device=dev, dtype=dt_w22),
            t_per_frame,
            context=ctx_w22.to(device=dev, dtype=dt_w22),
        ).float().cpu()

    pos_w22 = [[ctx_w22, {}]]
    neg_w22 = [[torch.zeros_like(ctx_w22), {}]]
    sigmas_w22 = comfy.samplers.calculate_sigmas(w22_mp.model.model_sampling, "simple", 6).cpu()
    guider_w22_py = comfy.samplers.CFGGuider(w22_mp)
    guider_w22_py.set_conds(pos_w22, neg_w22)
    guider_w22_py.set_cfg(5.0)
    py_w22_6 = guider_w22_py.sample(
        x_w22.clone(), torch.zeros_like(x_w22), sampler, sigmas_w22, seed=66, disable_pbar=True
    ).float().cpu()

    be = DinksterBackend(budget_gib=24.0)
    patched_w22, rs_w22 = patch_dinkster_model(w22_mp, CKPTS["wan22_ti2v_5b"], backend=be)
    rs_w22_unif = rs_w22.forward(
        x_w22.to(device=dev, dtype=torch.bfloat16),
        t_unif,
        ctx_w22.to(device=dev, dtype=torch.bfloat16),
    ).float().cpu()
    rs_w22_pf = rs_w22.forward(
        x_w22.to(device=dev, dtype=torch.bfloat16),
        t_per_frame,
        ctx_w22.to(device=dev, dtype=torch.bfloat16),
    ).float().cpu()

    guider_w22_rs = comfy.samplers.CFGGuider(patched_w22)
    guider_w22_rs.set_conds(pos_w22, neg_w22)
    guider_w22_rs.set_cfg(5.0)
    rs_w22_6 = guider_w22_rs.sample(
        x_w22.clone(), torch.zeros_like(x_w22), sampler, sigmas_w22, seed=66, disable_pbar=True
    ).float().cpu()

    m_w22_u = _metrics(rs_w22_unif, py_w22_unif)
    m_w22_p = _metrics(rs_w22_pf, py_w22_pf)
    m_w22_6 = _metrics(rs_w22_6, py_w22_6)
    print(
        f"  wan2.2_ti2v_5B: uniform cos={m_w22_u['cosine_sim']} SQNR={m_w22_u['sqnr_db']} dB | "
        f"per_frame[B,L] cos={m_w22_p['cosine_sim']} SQNR={m_w22_p['sqnr_db']} dB | "
        f"6-step CFG=5 cos={m_w22_6['cosine_sim']} SQNR={m_w22_6['sqnr_db']} dB",
        flush=True,
    )
    wan_results["wan22_ti2v_5b"] = {
        "single_step_uniform": m_w22_u,
        "single_step_per_frame_ti2v": m_w22_p,
        "e2e_6step_cfg5": m_w22_6,
    }
    rs_w22.close()
    be.close()
    del dm_w22, w22_mp, patched_w22, guider_w22_py, guider_w22_rs
    _free_torch()

    # 6b. Wan 2.2 T2V 14B (modern Wan 2.2 14B high-noise expert) & Wan 2.1 T2V 14B single-step parity
    for w14_tag, w14_path in [
        ("wan22_t2v_14b", CKPTS["wan22_t2v_14b"]),
        ("wan21_t2v_14b", CKPTS["wan21_t2v_14b"]),
    ]:
        w21_mp = comfy.sd.load_diffusion_model(str(w14_path))
        mm.load_models_gpu([w21_mp])
        dm_w21 = w21_mp.model.diffusion_model
        x_w21 = torch.randn((1, int(dm_w21.in_dim), 3, 24, 24), generator=g_w, dtype=torch.float32)
        ctx_w21 = torch.randn((1, 128, int(dm_w21.text_dim)), generator=g_w, dtype=torch.float32) * 0.25
        with torch.no_grad():
            dt_w21 = w21_mp.model.get_dtype_inference()
            py_w21_step = dm_w21(
                x_w21.to(device=dev, dtype=dt_w21),
                torch.tensor([800.0], device=dev, dtype=torch.float32),
                context=ctx_w21.to(device=dev, dtype=dt_w21),
            ).float().cpu()
        del dm_w21, w21_mp
        _free_torch()

        be = DinksterBackend(budget_gib=48.0)
        rs_w21 = DinksterWanEngine(be, w14_path)
        rs_w21_step = rs_w21.forward(
            x_w21.to(device=dev, dtype=torch.bfloat16),
            torch.tensor([800.0], device=dev, dtype=torch.float32),
            ctx_w21.to(device=dev, dtype=torch.bfloat16),
        ).float().cpu()
        m_w21 = _metrics(rs_w21_step, py_w21_step)
        print(f"  {w14_tag}: single_step cos={m_w21['cosine_sim']} SQNR={m_w21['sqnr_db']} dB", flush=True)
        wan_results[w14_tag] = {"single_step": m_w21}
        rs_w21.close()
        be.close()
    report["wan_dit"] = wan_results

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"=== Parity report written to {out_json} ===", flush=True)


# ============================================================================
# Phase B: Isolated Fresh-Subprocess Speed & NVML VRAM Workers
# ============================================================================


def worker_bench_case(args: argparse.Namespace) -> None:
    gpu_uuid, _ = _init_comfy_budget(args.budget_gib)
    import torch
    import comfy.model_management as mm
    import comfy.samplers
    import comfy.sd
    import comfy.utils
    import folder_paths
    from dinkster_runtime import (
        DinksterBackend,
        DinksterVaeEngine,
        load_dinkster_model,
        patch_dinkster_model,
    )

    dev = mm.get_torch_device()
    mon = NvmlMonitor(gpu_uuid)
    g = torch.Generator(device="cpu").manual_seed(20261207)

    case = args.case
    mode = args.mode  # "comfy_py" | "rust_bridge"
    res: dict[str, Any] = {
        "case": case,
        "mode": mode,
        "budget_gib": args.budget_gib,
        "gpu_uuid": gpu_uuid,
    }

    try:
        t_wall0 = time.perf_counter()

        if case in ("sd15_st_512", "sd15_ckpt_512"):
            ckpt_p = CKPTS["sd15_st"] if case == "sd15_st_512" else CKPTS["sd15_ckpt"]
            vae_p = CKPTS["sd15_vae_st"] if case == "sd15_st_512" else CKPTS["sd15_ckpt"]
            ctx = torch.randn((2, 77, 768), generator=g, dtype=torch.float32) * 0.35
            pos = [[ctx[0:1], {}]]
            neg = [[ctx[1:2], {}]]
            noise = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32)

            t_l0 = time.perf_counter()
            be = None
            rs_vae = None
            py_vae = None
            if mode == "rust_bridge":
                be = DinksterBackend(budget_gib=args.budget_gib)
                mp, engine = load_dinkster_model(ckpt_p, backend=be)
                engine._ensure_loaded()
                rs_vae = DinksterVaeEngine(be, vae_p)
            else:
                mp, _, py_vae, _ = comfy.sd.load_checkpoint_guess_config(
                    str(ckpt_p), output_vae=(case == "sd15_ckpt_512"), output_clip=False
                )
                if py_vae is None:
                    py_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(vae_p), safe_load=True))
                mm.load_models_gpu([mp])
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_l0

            sampler = comfy.samplers.ksampler("euler")
            sigmas = comfy.samplers.calculate_sigmas(
                mp.get_model_object("model_sampling"), "normal", 20
            ).cpu()
            guider = comfy.samplers.CFGGuider(mp)
            guider.set_conds(pos, neg)
            guider.set_cfg(7.0)

            step_times: list[float] = []
            last_t = [time.perf_counter()]

            def _cb(step: int, x0: Any, x: Any, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append((now - last_t[0]) * 1000.0)
                last_t[0] = now

            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            last_t[0] = t_d0
            lat = guider.sample(
                noise, torch.zeros_like(noise), sampler, sigmas, callback=_cb, seed=42, disable_pbar=True
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t_d0

            t_v0 = time.perf_counter()
            if mode == "rust_bridge":
                _ = rs_vae.decode_comfy_bhwc_01(mp.model.process_latent_out(lat.to(dev)))
            else:
                _ = py_vae.decode(mp.model.process_latent_out(lat))
            torch.cuda.synchronize()
            vae_ms = (time.perf_counter() - t_v0) * 1000.0

            total_s = time.perf_counter() - t_wall0
            warm_ms = sum(step_times[2:]) / max(1, len(step_times[2:]))
            res.update({
                "status": "ok",
                "load_s": round(load_s, 4),
                "denoise_s": round(denoise_s, 4),
                "warm_step_ms": round(warm_ms, 2),
                "vae_decode_ms": round(vae_ms, 2),
                "total_wall_s": round(total_s, 4),
            })
            if rs_vae is not None:
                rs_vae.close()
            if be is not None:
                be.close()

        elif case in ("sd15_ad_v2_16f", "sd15_ad_v2_32f_ctx16"):
            from animatediff.utils_model import Folders, BetaSchedules
            from animatediff.model_injection import load_motion_module_gen2
            from animatediff.nodes_gen2 import ApplyAnimateDiffModelNode, UseEvolvedSamplingNode
            from animatediff.nodes_context import StandardUniformContextOptionsNode
            from animatediff.context import ContextFuseMethod

            folder_paths.add_model_folder_path(
                Folders.ANIMATEDIFF_MODELS, str(MODELS / "animatediff_models/ComfyUIOld")
            )
            n_frames = 16 if case == "sd15_ad_v2_16f" else 32
            ctx_len = 0 if case == "sd15_ad_v2_16f" else 16
            ctx = torch.randn((2, 77, 768), generator=g, dtype=torch.float32) * 0.35
            pos = [[ctx[0:1], {}]]
            neg = [[ctx[1:2], {}]]
            noise = torch.randn((n_frames, 4, 64, 64), generator=g, dtype=torch.float32)

            t_l0 = time.perf_counter()
            be = None
            if mode == "comfy_py":
                mp, _, _, _ = comfy.sd.load_checkpoint_guess_config(
                    str(CKPTS["sd15_st"]), output_vae=False, output_clip=False
                )
                mm_patcher = load_motion_module_gen2(model_name="mm_sd_v15_v2.ckpt")
                m_models = ApplyAnimateDiffModelNode.execute(motion_model=mm_patcher).result[0]
                ctx_opts = None
                if ctx_len > 0:
                    ctx_opts = StandardUniformContextOptionsNode.execute(
                        context_length=ctx_len,
                        context_stride=1,
                        context_overlap=4,
                        fuse_method=ContextFuseMethod.PYRAMID,
                    ).result[0]
                mp = UseEvolvedSamplingNode.execute(
                    model=mp,
                    beta_schedule=BetaSchedules.AUTOSELECT,
                    m_models=m_models,
                    context_options=ctx_opts,
                ).result[0]
                mm.load_models_gpu([mp])
            else:
                be = DinksterBackend(budget_gib=args.budget_gib)
                mp, engine = load_dinkster_model(
                    CKPTS["sd15_st"],
                    backend=be,
                    animatediff_path=CKPTS["ad_v2_ckpt"],
                    animatediff_config={
                        "video_frames": n_frames,
                        "effect_multival": 1.0,
                        "scale_multival": 1.0,
                        "context_length": ctx_len,
                        "context_stride": 1,
                        "context_overlap": 4,
                        "schedule": "uniform_standard",
                        "fuse_method": "pyramid",
                        "closed_loop": False,
                    },
                )
                new_ms = BetaSchedules.to_model_sampling(BetaSchedules.SQRT_LINEAR, mp)
                if new_ms is not None:
                    mp.add_object_patch("model_sampling", new_ms)
                engine._ensure_loaded()
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_l0

            sampler = comfy.samplers.ksampler("euler")
            sigmas = comfy.samplers.calculate_sigmas(
                mp.get_model_object("model_sampling"), "normal", 20
            ).cpu()
            guider = comfy.samplers.CFGGuider(mp)
            guider.set_conds(pos, neg)
            guider.set_cfg(7.0)

            step_times = []
            last_t = [time.perf_counter()]

            def _cb_ad(step: int, x0: Any, x: Any, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append((now - last_t[0]) * 1000.0)
                last_t[0] = now

            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            last_t[0] = t_d0
            _ = guider.sample(
                noise, torch.zeros_like(noise), sampler, sigmas, callback=_cb_ad, seed=42, disable_pbar=True
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t_d0
            total_s = time.perf_counter() - t_wall0
            warm_ms = sum(step_times[2:]) / max(1, len(step_times[2:]))
            res.update({
                "status": "ok",
                "load_s": round(load_s, 4),
                "denoise_s": round(denoise_s, 4),
                "warm_step_ms": round(warm_ms, 2),
                "total_wall_s": round(total_s, 4),
            })
            if be is not None:
                be.close()

        elif case == "sdxl_1024":
            ctx = torch.randn((2, 77, 2048), generator=g, dtype=torch.float32) * 0.35
            adm = torch.randn((2, 1280), generator=g, dtype=torch.float32) * 0.35
            meta = {"width": 1024, "height": 1024, "crop_w": 0, "crop_h": 0, "target_width": 1024, "target_height": 1024}
            pos = [[ctx[0:1], {"pooled_output": adm[0:1], **meta}]]
            neg = [[ctx[1:2], {"pooled_output": adm[1:2], **meta}]]
            noise = torch.randn((1, 4, 128, 128), generator=g, dtype=torch.float32)

            t_l0 = time.perf_counter()
            be = None
            rs_vae = None
            py_vae = None
            if mode == "rust_bridge":
                be = DinksterBackend(budget_gib=args.budget_gib)
                mp, engine = load_dinkster_model(CKPTS["sdxl_base"], backend=be)
                engine._ensure_loaded()
                rs_vae = DinksterVaeEngine(be, CKPTS["sdxl_vae"])
            else:
                mp, _, _, _ = comfy.sd.load_checkpoint_guess_config(
                    str(CKPTS["sdxl_base"]), output_vae=False, output_clip=False
                )
                py_vae = comfy.sd.VAE(sd=comfy.utils.load_torch_file(str(CKPTS["sdxl_vae"]), safe_load=True))
                mm.load_models_gpu([mp])
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_l0

            sampler = comfy.samplers.ksampler("euler")
            sigmas = comfy.samplers.calculate_sigmas(
                mp.get_model_object("model_sampling"), "normal", 20
            ).cpu()
            guider = comfy.samplers.CFGGuider(mp)
            guider.set_conds(pos, neg)
            guider.set_cfg(7.0)

            step_times = []
            last_t = [time.perf_counter()]

            def _cb_xl(step: int, x0: Any, x: Any, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append((now - last_t[0]) * 1000.0)
                last_t[0] = now

            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            last_t[0] = t_d0
            lat = guider.sample(
                noise, torch.zeros_like(noise), sampler, sigmas, callback=_cb_xl, seed=42, disable_pbar=True
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t_d0

            t_v0 = time.perf_counter()
            if mode == "rust_bridge":
                _ = rs_vae.decode_comfy_bhwc_01(mp.model.process_latent_out(lat.to(dev)))
            else:
                _ = py_vae.decode(mp.model.process_latent_out(lat))
            torch.cuda.synchronize()
            vae_ms = (time.perf_counter() - t_v0) * 1000.0

            total_s = time.perf_counter() - t_wall0
            warm_ms = sum(step_times[2:]) / max(1, len(step_times[2:]))
            res.update({
                "status": "ok",
                "load_s": round(load_s, 4),
                "denoise_s": round(denoise_s, 4),
                "warm_step_ms": round(warm_ms, 2),
                "vae_decode_ms": round(vae_ms, 2),
                "total_wall_s": round(total_s, 4),
            })
            if rs_vae is not None:
                rs_vae.close()
            if be is not None:
                be.close()

        elif case in ("flux1_schnell_1024_4s", "flux1_dev_1024_12s", "flux2_klein_4b_1024_8s", "flux2_dev_32b_1024_8s"):
            if "flux2_klein" in case:
                ckpt_p = CKPTS["flux2_klein_4b"]
                steps = 8
            elif "flux2_dev" in case:
                ckpt_p = CKPTS["flux2_dev"]
                steps = 8
            elif "schnell" in case:
                ckpt_p = CKPTS["flux1_schnell"]
                steps = 4
            else:
                ckpt_p = CKPTS["flux1_dev"]
                steps = 12

            t_l0 = time.perf_counter()
            be = None
            engine = None
            if mode == "rust_bridge":
                be = DinksterBackend(budget_gib=args.budget_gib)
                mp, engine = load_dinkster_model(ckpt_p, backend=be)
                engine._ensure_loaded()
            else:
                mp = comfy.sd.load_diffusion_model(str(ckpt_p))
                mm.load_models_gpu([mp])
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_l0

            dm_fl = mp.model.diffusion_model
            c_fl_in = int(dm_fl.in_channels // (dm_fl.patch_size * dm_fl.patch_size))
            p_sz = int(dm_fl.patch_size)
            ctx_dim_fl = int(dm_fl.params.context_in_dim)
            vec_dim_fl = dm_fl.params.vec_in_dim
            has_guid = bool(dm_fl.params.guidance_embed)

            lat_hw = 64 if p_sz == 1 else 128
            noise = torch.randn((1, c_fl_in, lat_hw, lat_hw), generator=g, dtype=torch.float32)
            ctx = torch.randn((1, 256, ctx_dim_fl), generator=g, dtype=torch.float32) * 0.25
            cond_d: dict[str, Any] = {}
            neg_d: dict[str, Any] = {}
            if vec_dim_fl is not None:
                y = torch.randn((1, int(vec_dim_fl)), generator=g, dtype=torch.float32) * 0.25
                cond_d["pooled_output"] = y
                neg_d["pooled_output"] = torch.zeros_like(y)
            if has_guid:
                cond_d["guidance"] = 3.5
            pos = [[ctx, cond_d]]
            neg = [[torch.zeros_like(ctx), neg_d]]

            sampler = comfy.samplers.ksampler("euler")
            sigmas = comfy.samplers.calculate_sigmas(mp.model.model_sampling, "simple", steps).cpu()
            guider = comfy.samplers.CFGGuider(mp)
            guider.set_conds(pos, neg)
            guider.set_cfg(1.0)

            step_times = []
            last_t = [time.perf_counter()]

            def _cb_fl(step: int, x0: Any, x: Any, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append((now - last_t[0]) * 1000.0)
                last_t[0] = now

            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            last_t[0] = t_d0
            _ = guider.sample(
                noise, torch.zeros_like(noise), sampler, sigmas, callback=_cb_fl, seed=42, disable_pbar=True
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t_d0
            total_s = time.perf_counter() - t_wall0
            warm_ms = sum(step_times[1:]) / max(1, len(step_times[1:]))
            res.update({
                "status": "ok",
                "load_s": round(load_s, 4),
                "denoise_s": round(denoise_s, 4),
                "warm_step_ms": round(warm_ms, 2),
                "total_wall_s": round(total_s, 4),
                "resident_blocks": int(engine.num_resident_blocks) if engine is not None else -1,
            })
            if be is not None:
                be.close()

        elif case in ("wan22_5b_8s", "wan22_14b_6s", "wan21_14b_6s"):
            if case == "wan22_5b_8s":
                ckpt_p = CKPTS["wan22_ti2v_5b"]
                steps = 8
                in_ch = 48
                lat_f, lat_h, lat_w = (5, 32, 32)
            elif case == "wan22_14b_6s":
                ckpt_p = CKPTS["wan22_t2v_14b"]
                steps = 6
                in_ch = 16
                lat_f, lat_h, lat_w = (5, 30, 52)
            else:
                ckpt_p = CKPTS["wan21_t2v_14b"]
                steps = 6
                in_ch = 16
                lat_f, lat_h, lat_w = (5, 30, 52)
            noise = torch.randn((1, in_ch, lat_f, lat_h, lat_w), generator=g, dtype=torch.float32)
            ctx = torch.randn((1, 256, 4096), generator=g, dtype=torch.float32) * 0.25
            pos = [[ctx, {}]]
            neg = [[torch.zeros_like(ctx), {}]]

            t_l0 = time.perf_counter()
            be = None
            engine = None
            if mode == "rust_bridge":
                be = DinksterBackend(budget_gib=args.budget_gib)
                mp, engine = load_dinkster_model(ckpt_p, backend=be)
                engine._ensure_loaded()
            else:
                mp = comfy.sd.load_diffusion_model(str(ckpt_p))
                mm.load_models_gpu([mp])
            torch.cuda.synchronize()
            load_s = time.perf_counter() - t_l0

            sampler = comfy.samplers.ksampler("euler")
            sigmas = comfy.samplers.calculate_sigmas(mp.model.model_sampling, "simple", steps).cpu()
            guider = comfy.samplers.CFGGuider(mp)
            guider.set_conds(pos, neg)
            guider.set_cfg(5.0)

            step_times = []
            last_t = [time.perf_counter()]

            def _cb_wan(step: int, x0: Any, x: Any, total_steps: int) -> None:
                torch.cuda.synchronize()
                now = time.perf_counter()
                step_times.append((now - last_t[0]) * 1000.0)
                last_t[0] = now

            torch.cuda.synchronize()
            t_d0 = time.perf_counter()
            last_t[0] = t_d0
            _ = guider.sample(
                noise, torch.zeros_like(noise), sampler, sigmas, callback=_cb_wan, seed=42, disable_pbar=True
            )
            torch.cuda.synchronize()
            denoise_s = time.perf_counter() - t_d0
            total_s = time.perf_counter() - t_wall0
            warm_ms = sum(step_times[1:]) / max(1, len(step_times[1:]))
            res.update({
                "status": "ok",
                "load_s": round(load_s, 4),
                "denoise_s": round(denoise_s, 4),
                "warm_step_ms": round(warm_ms, 2),
                "total_wall_s": round(total_s, 4),
                "resident_blocks": int(engine.num_resident_blocks) if engine is not None else -1,
            })
            if be is not None:
                be.close()
        else:
            raise ValueError(f"Unknown benchmark case {case!r}")

    except Exception as exc:
        res["status"] = "error"
        res["error"] = f"{type(exc).__name__}: {exc}"

    res["nvml_peak_delta_mib"] = mon.stop_delta_mib()
    res["torch_peak_alloc_mib"] = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
    out_p = Path(args.out_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(
        f"[bench] case={case} mode={mode} budget={args.budget_gib}GiB status={res['status']} "
        f"load={res.get('load_s', 0):.2f}s denoise={res.get('denoise_s', 0):.2f}s "
        f"warm={res.get('warm_step_ms', 0):.1f}ms total={res.get('total_wall_s', 0):.2f}s "
        f"nvml={res['nvml_peak_delta_mib']:.1f}MiB",
        flush=True,
    )


def run_bench_matrix(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    py_exe = sys.executable
    script_p = str(Path(__file__).resolve())

    matrix: list[tuple[str, float]] = [
        ("flux2_klein_4b_1024_8s", 24.0),
        ("flux2_klein_4b_1024_8s", 8.0),
        ("flux2_dev_32b_1024_8s", 96.0),
        ("flux2_dev_32b_1024_8s", 24.0),
        ("flux1_schnell_1024_4s", 96.0),
        ("flux1_dev_1024_12s", 96.0),
        ("flux1_dev_1024_12s", 24.0),
        ("flux1_dev_1024_12s", 8.0),
        ("wan22_5b_8s", 24.0),
        ("wan22_5b_8s", 8.0),
        ("wan22_14b_6s", 96.0),
        ("wan22_14b_6s", 24.0),
        ("wan22_14b_6s", 8.0),
        ("sdxl_1024", 24.0),
        ("sdxl_1024", 8.0),
        ("sd15_st_512", 24.0),
        ("sd15_ckpt_512", 24.0),
        ("sd15_ad_v2_16f", 24.0),
        ("sd15_ad_v2_32f_ctx16", 24.0),
        ("sd15_ad_v2_32f_ctx16", 8.0),
    ]

    all_rows: list[dict[str, Any]] = []
    for case, budget in matrix:
        for mode in ("comfy_py", "rust_bridge"):
            row_json = out_dir / f"{case}_{int(budget)}gib_{mode}.json"
            cmd = [
                py_exe,
                script_p,
                "worker-bench",
                "--case",
                case,
                "--mode",
                mode,
                "--budget-gib",
                str(budget),
                "--out-json",
                str(row_json),
            ]
            subprocess.run(cmd, check=False)
            if row_json.exists():
                all_rows.append(json.loads(row_json.read_text()))

    # Also run pure-Rust standalone CLI workers across representative families for zero-Python baseline!
    cli_cases = [
        (
            "cli_sd15_512",
            [
                str(CLI_BIN),
                "bench-unet",
                "--budget-gib",
                "24",
                "--ckpt-path",
                str(CKPTS["sd15_st"]),
                "--vae-path",
                str(CKPTS["sd15_vae_st"]),
                "--steps",
                "20",
                "--batch-n",
                "2",
                "--lat-h",
                "64",
                "--lat-w",
                "64",
                "--out-json",
                str(out_dir / "cli_sd15_512_24gib.json"),
            ],
            out_dir / "cli_sd15_512_24gib.json",
        ),
        (
            "cli_sdxl_1024",
            [
                str(CLI_BIN),
                "bench-unet",
                "--budget-gib",
                "24",
                "--ckpt-path",
                str(CKPTS["sdxl_base"]),
                "--vae-path",
                str(CKPTS["sdxl_vae"]),
                "--steps",
                "20",
                "--batch-n",
                "2",
                "--lat-h",
                "128",
                "--lat-w",
                "128",
                "--out-json",
                str(out_dir / "cli_sdxl_1024_24gib.json"),
            ],
            out_dir / "cli_sdxl_1024_24gib.json",
        ),
        (
            "cli_flux1_dev_96gib",
            [
                str(CLI_BIN),
                "bench-flux",
                "--budget-gib",
                "96",
                "--ckpt-path",
                str(CKPTS["flux1_dev"]),
                "--steps",
                "12",
                "--batch-b",
                "1",
                "--lat-h",
                "128",
                "--lat-w",
                "128",
                "--s-txt",
                "256",
                "--out-json",
                str(out_dir / "cli_flux1_dev_96gib.json"),
            ],
            out_dir / "cli_flux1_dev_96gib.json",
        ),
        (
            "cli_flux2_klein_24gib",
            [
                str(CLI_BIN),
                "bench-flux",
                "--budget-gib",
                "24",
                "--ckpt-path",
                str(CKPTS["flux2_klein_4b"]),
                "--steps",
                "8",
                "--batch-b",
                "1",
                "--lat-h",
                "64",
                "--lat-w",
                "64",
                "--s-txt",
                "512",
                "--out-json",
                str(out_dir / "cli_flux2_klein_24gib.json"),
            ],
            out_dir / "cli_flux2_klein_24gib.json",
        ),
        (
            "cli_flux2_dev_96gib",
            [
                str(CLI_BIN),
                "bench-flux",
                "--budget-gib",
                "96",
                "--ckpt-path",
                str(CKPTS["flux2_dev"]),
                "--steps",
                "8",
                "--batch-b",
                "1",
                "--lat-h",
                "64",
                "--lat-w",
                "64",
                "--s-txt",
                "512",
                "--out-json",
                str(out_dir / "cli_flux2_dev_96gib.json"),
            ],
            out_dir / "cli_flux2_dev_96gib.json",
        ),
        (
            "cli_wan22_14b_96gib",
            [
                str(CLI_BIN),
                "bench-wan",
                "--budget-gib",
                "96",
                "--ckpt-path",
                str(CKPTS["wan22_t2v_14b"]),
                "--steps",
                "6",
                "--batch-b",
                "2",
                "--lat-f",
                "5",
                "--lat-h",
                "30",
                "--lat-w",
                "52",
                "--s-txt",
                "256",
                "--out-json",
                str(out_dir / "cli_wan22_14b_96gib.json"),
            ],
            out_dir / "cli_wan22_14b_96gib.json",
        ),
        (
            "cli_wan21_14b_96gib",
            [
                str(CLI_BIN),
                "bench-wan",
                "--budget-gib",
                "96",
                "--ckpt-path",
                str(CKPTS["wan21_t2v_14b"]),
                "--steps",
                "6",
                "--batch-b",
                "2",
                "--lat-f",
                "5",
                "--lat-h",
                "30",
                "--lat-w",
                "52",
                "--s-txt",
                "256",
                "--out-json",
                str(out_dir / "cli_wan21_14b_96gib.json"),
            ],
            out_dir / "cli_wan21_14b_96gib.json",
        ),
    ]
    for tag, cmd, jp in cli_cases:
        subprocess.run(cmd, check=False)
        if jp.exists():
            d = json.loads(jp.read_text())
            d["cli_tag"] = tag
            all_rows.append(d)

    summary_p = out_dir / "v5_bench_summary.json"
    summary_p.write_text(json.dumps(all_rows, indent=2) + "\n")
    print(f"=== Benchmark summary written to {summary_p} ===", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="sub", required=True)

    p_par = sub.add_parser("parity")
    p_par.add_argument("--out-json", default=str(RESULTS_DIR / "v5_parity_report.json"))

    p_wb = sub.add_parser("worker-bench")
    p_wb.add_argument("--case", required=True)
    p_wb.add_argument("--mode", required=True, choices=["comfy_py", "rust_bridge"])
    p_wb.add_argument("--budget-gib", type=float, required=True)
    p_wb.add_argument("--out-json", required=True)

    p_bm = sub.add_parser("bench-matrix")
    p_bm.add_argument("--out-dir", default=str(RESULTS_DIR))

    args = parser.parse_args()
    if args.sub == "parity":
        run_parity_suite(Path(args.out_json))
    elif args.sub == "worker-bench":
        worker_bench_case(args)
    elif args.sub == "bench-matrix":
        run_bench_matrix(Path(args.out_dir))


if __name__ == "__main__":
    main()
