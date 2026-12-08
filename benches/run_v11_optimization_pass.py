#!/usr/bin/env python3
"""Foundational Shared-Primitive Optimization Pass Benchmark & Parity Suite (`v11`).

Verifies numerical parity and steady-state GPU latency against latest ComfyUI (`237920d`)
across all targeted model families after the shared-primitive optimization pass:
  1. `cuBLASLt` Top-16 Heuristic Autotuning + Dynamic CUDA 13 `libcublasLt` Auto-Upgrade in `dinkster-hal` (`hal.cu`)
  2. Bandwidth- vs Compute-Aware Zero-`im2col` Tensor Core `mma.m16n8k16` Implicit-GEMM 2D (`NHWC`) & Causal 3D (`NTHWC`) Convolutions
  3. 4-Warp (`128`-thread) Fused In-Place & Dual-Stream `QKV` `QK-RMSNorm` + `2x2` RoPE, Mid/Inter-Block Residual+Modulate Fusion, & Occupancy-Aware `64x64` FA2 Dispatch
  4. `AnimateDiff` Vectorized `uint4` Fused `LayerNorm + BFSC->BSFC + PE`, `BSFC->BFSC + Residual Add`,
     2-Pass `FP64`-Accumulated Vectorized `GroupNorm`, and Bank-Conflict-Free Vectorized `fa2_short_seq_wmma_bf16_kernel`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
COMFY_ROOT = LANE / "upstream-refs/ComfyUI"
ADE_ROOT = LANE / "upstream-refs/ComfyUI-AnimateDiff-Evolved"
FFI_SO = REPO / "target/release/libdinkster_ffi.so"
CLI_BIN = REPO / "target/release/dinkster-cli"
V9_BASELINE_JSON = REPO / "benches/results/v9_models_te_vae/v9_summary.json"
V6_BASELINE_JSON = REPO / "benches/results/v6_unified_stage1/2_composite_window_plan_suite.json"
V5_AD_COMFY_JSON = REPO / "benches/results/v5_unet_dit/sd15_ad_v2_16f_24gib_comfy_py.json"
V5_AD_RUST_JSON = REPO / "benches/results/v5_unet_dit/sd15_ad_v2_16f_24gib_rust_bridge.json"
OUT_JSON = REPO / "benches/results/v11_opt_pass/v11_summary.json"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime.client import _auto_configure_cublaslt_env

_auto_configure_cublaslt_env()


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


def _write_f32(path: Path, t: Any) -> None:
    import torch

    arr = t.detach().to(device="cpu", dtype=torch.float32).contiguous()
    path.write_bytes(arr.numpy().tobytes())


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


def worker_gen_comfy_refs(ref_dir: Path) -> None:
    """Run latest ComfyUI (`237920d`) in a dedicated process to produce exact reference outputs and warm GPU timings."""
    _init_comfy(96.0)
    import torch
    import comfy.controlnet as c_cn
    import comfy.model_management as mm
    import comfy.sd as c_sd
    import comfy.utils as c_utils

    dev = mm.get_torch_device()
    ref_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}

    with torch.inference_mode():
        # 1. NextDiT Z-Image (`z_image_bf16.safetensors`)
        zimg_path = MODELS / "diffusion_models/z_image_bf16.safetensors"
        print("[comfy-ref] 1/7 Benchmarking ComfyUI NextDiT Z-Image...", flush=True)
        mp = c_sd.load_diffusion_model(str(zimg_path))
        mm.load_models_gpu([mp])
        dm = mp.model.diffusion_model
        cap_dim = int(dm.cap_embedder[1].in_features)
        g = torch.Generator(device="cpu").manual_seed(101)
        x = torch.randn((1, 16, 64, 64), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        ctx = torch.randn((1, 64, cap_dim), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        ts = torch.tensor([0.65], device=dev, dtype=torch.bfloat16)
        _ = dm(x, timesteps=ts, context=ctx, num_tokens=64)
        _ = dm(x, timesteps=ts, context=ctx, num_tokens=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            out = dm(x, timesteps=ts, context=ctx, num_tokens=64)
        torch.cuda.synchronize()
        timings["z_image_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
        _write_f32(ref_dir / "z_image_x.f32", x)
        _write_f32(ref_dir / "z_image_ctx.f32", ctx)
        _write_f32(ref_dir / "z_image_out.f32", out)
        del mp, dm, x, ctx, out
        _free_torch()

        # 2. NextDiT OmniGen2 (`omnigen2_fp16.safetensors`)
        omni_path = MODELS / "diffusion_models/ComfyUIOld-relocated/omnigen2_fp16.safetensors"
        print("[comfy-ref] 2/7 Benchmarking ComfyUI NextDiT OmniGen2...", flush=True)
        mp = c_sd.load_diffusion_model(str(omni_path))
        mm.load_models_gpu([mp])
        dm = mp.model.diffusion_model
        cap_dim = int(dm.time_caption_embed.caption_embedder[1].in_features)
        dt = next(dm.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(102)
        x_bf16 = torch.randn((1, 16, 64, 64), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        ctx_bf16 = torch.randn((1, 64, cap_dim), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        x_in = x_bf16.to(dtype=dt)
        ctx_in = ctx_bf16.to(dtype=dt)
        ts = torch.tensor([0.65], device=dev, dtype=dt)
        _ = dm(x_in, timesteps=ts, context=ctx_in, num_tokens=64)
        _ = dm(x_in, timesteps=ts, context=ctx_in, num_tokens=64)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            out = dm(x_in, timesteps=ts, context=ctx_in, num_tokens=64)
        torch.cuda.synchronize()
        timings["omnigen2_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
        _write_f32(ref_dir / "omnigen2_x.f32", x_bf16)
        _write_f32(ref_dir / "omnigen2_ctx.f32", ctx_bf16)
        _write_f32(ref_dir / "omnigen2_out.f32", out)
        del mp, dm, x_bf16, ctx_bf16, x_in, ctx_in, out
        _free_torch()

        # 3. Chroma (`Chroma1-HD.safetensors`)
        chroma_path = MODELS / "diffusion_models/Chroma1-HD.safetensors"
        print("[comfy-ref] 3/7 Benchmarking ComfyUI Chroma1-HD...", flush=True)
        mp = c_sd.load_diffusion_model(str(chroma_path))
        mm.load_models_gpu([mp])
        dm = mp.model.diffusion_model
        dt = next(dm.parameters()).dtype
        g = torch.Generator(device="cpu").manual_seed(103)
        x = torch.randn((1, 16, 64, 64), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16).to(dtype=dt)
        ctx = torch.randn((1, 128, 4096), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16).to(dtype=dt)
        ts = torch.tensor([0.65], device=dev, dtype=dt)
        guid = torch.tensor([0.0], device=dev, dtype=dt)
        _ = dm(x, timestep=ts, context=ctx, guidance=guid)
        _ = dm(x, timestep=ts, context=ctx, guidance=guid)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            out = dm(x, timestep=ts, context=ctx, guidance=guid)
        torch.cuda.synchronize()
        timings["chroma_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
        _write_f32(ref_dir / "chroma_x.f32", x)
        _write_f32(ref_dir / "chroma_ctx.f32", ctx)
        _write_f32(ref_dir / "chroma_out.f32", out)
        del mp, dm, x, ctx, out
        _free_torch()

        # 4. Qwen-Image FP8 (`qwen_image_2512_fp8_e4m3fn.safetensors`)
        qi_path = MODELS / "diffusion_models/qwen_image_2512_fp8_e4m3fn.safetensors"
        print("[comfy-ref] 4/7 Benchmarking ComfyUI Qwen-Image FP8...", flush=True)
        mp = c_sd.load_diffusion_model(str(qi_path))
        mm.load_models_gpu([mp])
        dm = mp.model.diffusion_model
        g = torch.Generator(device="cpu").manual_seed(104)
        x = torch.randn((1, 16, 1, 64, 64), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        ctx = torch.randn((1, 128, 3584), generator=g, dtype=torch.float32).to(dev, dtype=torch.bfloat16)
        ts = torch.tensor([0.65], device=dev, dtype=torch.bfloat16)
        _ = dm(x, timestep=ts, context=ctx)
        _ = dm(x, timestep=ts, context=ctx)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            out = dm(x, timestep=ts, context=ctx)
        torch.cuda.synchronize()
        timings["qwen_image_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
        _write_f32(ref_dir / "qwen_image_x.f32", x.squeeze(2))
        _write_f32(ref_dir / "qwen_image_ctx.f32", ctx)
        _write_f32(ref_dir / "qwen_image_out.f32", out.squeeze(2))
        del mp, dm, x, ctx, out
        _free_torch()

        # 5 & 6. Wan 2.1 VAE & Wan 2.2 VAE (`decode` & `encode`)
        for idx, (tag, fname, z_ch, t_lat, h_lat, w_lat, patch_s) in enumerate(
            [
                ("wan21_vae", "vae/Wan2_1_VAE_bf16.safetensors", 16, 3, 16, 16, 1),
                ("wan22_vae", "vae/wan2.2_vae.safetensors", 48, 3, 8, 8, 2),
            ],
            start=5,
        ):
            vp = MODELS / fname
            print(f"[comfy-ref] {idx}/7 Benchmarking ComfyUI {tag}...", flush=True)
            sd = c_utils.load_torch_file(str(vp))
            vae = c_sd.VAE(sd=sd)
            fsm = vae.first_stage_model.to(device=dev, dtype=torch.bfloat16).eval()
            t_vid = 1 + 4 * (t_lat - 1)
            h_vid = h_lat * 8 * patch_s
            w_vid = w_lat * 8 * patch_s
            g = torch.Generator(device="cpu").manual_seed(110 + idx)
            z = (torch.randn((1, z_ch, t_lat, h_lat, w_lat), generator=g, dtype=torch.float32) * 0.5).to(
                dev, dtype=torch.bfloat16
            )
            vid = (torch.rand((1, 3, t_vid, h_vid, w_vid), generator=g, dtype=torch.float32) * 2.0 - 1.0).to(
                dev, dtype=torch.bfloat16
            )

            _ = fsm.decode(z)
            torch.cuda.synchronize()
            td = time.perf_counter()
            for _ in range(3):
                dec = fsm.decode(z)
            torch.cuda.synchronize()
            timings[f"{tag}_dec_ms"] = (time.perf_counter() - td) * 1000.0 / 3.0

            _ = fsm.encode(vid)
            torch.cuda.synchronize()
            te = time.perf_counter()
            for _ in range(3):
                enc = fsm.encode(vid)
            torch.cuda.synchronize()
            timings[f"{tag}_enc_ms"] = (time.perf_counter() - te) * 1000.0 / 3.0

            _write_f32(ref_dir / f"{tag}_z.f32", z)
            _write_f32(ref_dir / f"{tag}_dec.f32", dec)
            _write_f32(ref_dir / f"{tag}_vid_in.f32", vid)
            _write_f32(ref_dir / f"{tag}_enc.f32", enc)
            del sd, vae, fsm, z, vid, dec, enc
            _free_torch()

        # 7. SD1.5 UNet + ControlNet (`DreamShaper_8_pruned.safetensors` + `control_v11p_sd15_scribble_fp16.safetensors`)
        print("[comfy-ref] 7/7 Benchmarking ComfyUI SD1.5 UNet + ControlNet...", flush=True)
        sd15_ckpt = MODELS / "checkpoints/DreamShaper_8_pruned.safetensors"
        sd15_cn = MODELS / "controlnet/ComfyUIOld-relocated/control_v11p_sd15_scribble_fp16.safetensors"
        sd_mp, _, _, _ = c_sd.load_checkpoint_guess_config(str(sd15_ckpt), output_vae=False, output_clip=False)
        cn_obj = c_cn.load_controlnet(str(sd15_cn))
        mm.load_models_gpu([sd_mp])
        dm = sd_mp.model.diffusion_model
        dt = next(dm.parameters()).dtype
        cn_model = cn_obj.control_model.to(device=dev, dtype=dt).eval()
        g = torch.Generator(device="cpu").manual_seed(120)
        x_f32 = torch.randn((1, 4, 64, 64), generator=g, dtype=torch.float32)
        hint_f32 = torch.rand((1, 3, 512, 512), generator=g, dtype=torch.float32)
        ctx_f32 = torch.randn((1, 77, 768), generator=g, dtype=torch.float32)
        x = x_f32.to(dev, dtype=dt)
        hint = hint_f32.to(dev, dtype=dt)
        ctx = ctx_f32.to(dev, dtype=dt)
        ts = torch.tensor([500.0], device=dev, dtype=dt)

        cn_obj.set_cond_hint(hint, 0.85)

        def _run_sd15_cn() -> Any:
            ctrl_raw = cn_model(x=x, hint=hint, timesteps=ts, context=ctx)
            ctrl_dict = cn_obj.control_merge(ctrl_raw, None, output_dtype=None)
            return dm(x, timesteps=ts, context=ctx, control=ctrl_dict)

        _ = _run_sd15_cn()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(5):
            out = _run_sd15_cn()
        torch.cuda.synchronize()
        timings["sd15_cn_ms"] = (time.perf_counter() - t0) * 1000.0 / 5.0
        _write_f32(ref_dir / "sd15_cn_x.f32", x_f32)
        _write_f32(ref_dir / "sd15_cn_hint.f32", hint_f32)
        _write_f32(ref_dir / "sd15_cn_ctx.f32", ctx_f32)
        _write_f32(ref_dir / "sd15_cn_out.f32", out)
        del sd_mp, cn_obj, cn_model, dm
        _free_torch()

    (ref_dir / "comfy_timings.json").write_text(json.dumps(timings, indent=2))
    print(f"[comfy-ref] Wrote ComfyUI timings + reference tensors -> {ref_dir}", flush=True)


def worker_animatediff_bench(out_json: Path) -> None:
    """Benchmark AnimateDiff-Evolved v2 against latest ComfyUI (`237920d`) for both:
      - 24-frame Looped Context Windows (`CompositeWindowPlan`, 6-step Euler CFG, 384x384)
      - 16-frame Single-Window Steady-State Step (`warm_step_ms`, 512x512, CFG=7.5)
    """
    _init_comfy(96.0)
    import torch
    import comfy.model_management as mm
    import comfy.samplers as c_samp
    import comfy.sd as c_sd
    import folder_paths
    from animatediff.context import ContextFuseMethod
    from animatediff.model_injection import load_motion_module_gen2
    from animatediff.nodes_context import LoopedUniformContextOptionsNode
    from animatediff.nodes_gen2 import ApplyAnimateDiffModelNode, UseEvolvedSamplingNode
    from animatediff.utils_model import BetaSchedules, Folders
    from dinkster_runtime import DinksterBackend, patch_dinkster_model

    folder_paths.add_model_folder_path(
        Folders.ANIMATEDIFF_MODELS, str(MODELS / "animatediff_models/ComfyUIOld")
    )
    dev = mm.get_torch_device()
    sd15_path = MODELS / "checkpoints/v1-5-pruned-emaonly-fp16.safetensors"
    ad_v2_path = MODELS / "animatediff_models/ComfyUIOld/mm_sd_v15_v2.ckpt"
    res: dict[str, Any] = {}

    # ------------------------------------------------------------------
    # Part A: 24-frame Looped Context Windows (`CompositeWindowPlan`)
    # ------------------------------------------------------------------
    print("[animatediff] Part A: 24-frame Looped Context Windows (384x384, 6-step CFG)...", flush=True)
    g = torch.Generator(device="cpu").manual_seed(111)
    x_24 = torch.randn((24, 4, 48, 48), generator=g, dtype=torch.float32).to(dev)
    lat_24 = torch.zeros_like(x_24)
    p_txt = torch.randn((1, 77, 768), generator=g, dtype=torch.float32).to(device=dev, dtype=torch.float16)
    n_txt = torch.zeros_like(p_txt)

    sd_mp, _, _, _ = c_sd.load_checkpoint_guess_config(str(sd15_path), output_vae=False, output_clip=False)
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

    sigmas_6 = c_samp.calculate_sigmas(ade_mp.get_model_object("model_sampling"), "normal", 6).to(dev)
    sampler_eu = c_samp.ksampler("euler")
    guider_ade = c_samp.CFGGuider(ade_mp)
    guider_ade.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_ade.set_cfg(7.0)
    out_ade_1 = guider_ade.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6[:2], seed=42, disable_pbar=True).float().cpu()
    # Warm 2 steps so cuDNN / caching allocator is warmed fairly
    _ = guider_ade.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6[:3], seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    guider_ade = c_samp.CFGGuider(ade_mp)
    guider_ade.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_ade.set_cfg(7.0)
    t0 = time.perf_counter()
    out_ade = guider_ade.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    ade_24f_s = time.perf_counter() - t0

    rs_base_clone = sd_mp.clone()
    new_ms = BetaSchedules.to_model_sampling(BetaSchedules.SQRT_LINEAR, rs_base_clone)
    if new_ms is not None:
        rs_base_clone.add_object_patch("model_sampling", new_ms)
    del ade_mp, sd_mp, mm_patcher, m_models, guider_ade
    _free_torch()

    be_ad = DinksterBackend(budget_gib=12.0)
    dk_ad_mp, dk_ad_eng = patch_dinkster_model(
        rs_base_clone,
        sd15_path,
        backend=be_ad,
        animatediff_path=ad_v2_path,
        animatediff_config={
            "video_frames": 24,
            "context_length": 16,
            "context_overlap": 4,
            "schedule": "uniform_looped",
            "fuse_method": "pyramid",
            "closed_loop": True,
        },
    )
    guider_dk = c_samp.CFGGuider(dk_ad_mp)
    guider_dk.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_dk.set_cfg(7.0)
    out_dk_1 = guider_dk.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6[:2], seed=42, disable_pbar=True).float().cpu()
    # Second warmup step captures Whole-UNet CudaGraph after cuBLASLt autotuning
    _ = guider_dk.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6[:3], seed=42, disable_pbar=True)
    torch.cuda.synchronize()
    guider_dk = c_samp.CFGGuider(dk_ad_mp)
    guider_dk.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider_dk.set_cfg(7.0)
    t1 = time.perf_counter()
    out_dk = guider_dk.sample(x_24.clone(), lat_24.clone(), sampler_eu, sigmas_6, seed=42, disable_pbar=True).float().cpu()
    torch.cuda.synchronize()
    dk_24f_s = time.perf_counter() - t1

    res["animatediff_24f_looped_384x384_6step"] = {
        "comfy_wall_s": round(ade_24f_s, 4),
        "dinkster_wall_s": round(dk_24f_s, 4),
        "speedup_vs_comfy": round(ade_24f_s / max(dk_24f_s, 1e-6), 3),
        "single_step_parity": _metrics(out_dk_1, out_ade_1),
        "six_step_parity": _metrics(out_dk, out_ade),
    }
    print(
        f"  [AnimateDiff 24f Looped] comfy={ade_24f_s:.3f}s vs dinkster={dk_24f_s:.3f}s "
        f"({ade_24f_s / max(dk_24f_s, 1e-6):.2f}x), 1step_cos={res['animatediff_24f_looped_384x384_6step']['single_step_parity']['cosine_sim']}",
        flush=True,
    )
    dk_ad_eng.close()
    be_ad.close()
    del rs_base_clone
    _free_torch()

    # ------------------------------------------------------------------
    # Part B: 16-frame 512x512 Single-Window Steady-State Step (`warm_step_ms`)
    # ------------------------------------------------------------------
    print("[animatediff] Part B: 16-frame 512x512 Steady-State CFG Step...", flush=True)
    g16 = torch.Generator(device="cpu").manual_seed(222)
    x_16 = torch.randn((16, 4, 64, 64), generator=g16, dtype=torch.float32).to(dev)
    lat_16 = torch.zeros_like(x_16)

    sd_mp, _, _, _ = c_sd.load_checkpoint_guess_config(str(sd15_path), output_vae=False, output_clip=False)
    mm_patcher = load_motion_module_gen2(model_name="mm_sd_v15_v2.ckpt")
    m_models = ApplyAnimateDiffModelNode.execute(motion_model=mm_patcher).result[0]
    ade16_mp = UseEvolvedSamplingNode.execute(
        model=sd_mp,
        beta_schedule=BetaSchedules.AUTOSELECT,
        m_models=m_models,
    ).result[0]
    sigmas_8 = c_samp.calculate_sigmas(ade16_mp.get_model_object("model_sampling"), "normal", 8).to(dev)
    guider16_c = c_samp.CFGGuider(ade16_mp)
    guider16_c.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider16_c.set_cfg(7.5)
    out16_c1 = guider16_c.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8[:2], seed=7, disable_pbar=True).float().cpu()
    _ = guider16_c.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8[:3], seed=7, disable_pbar=True)
    torch.cuda.synchronize()
    tc0 = time.perf_counter()
    _ = guider16_c.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8, seed=7, disable_pbar=True)
    torch.cuda.synchronize()
    comfy_16f_step_ms = (time.perf_counter() - tc0) * 1000.0 / 8.0

    rs16_clone = sd_mp.clone()
    new_ms16 = BetaSchedules.to_model_sampling(BetaSchedules.SQRT_LINEAR, rs16_clone)
    if new_ms16 is not None:
        rs16_clone.add_object_patch("model_sampling", new_ms16)
    del ade16_mp, sd_mp, mm_patcher, m_models, guider16_c
    _free_torch()

    be16 = DinksterBackend(budget_gib=16.0)
    dk16_mp, dk16_eng = patch_dinkster_model(
        rs16_clone,
        sd15_path,
        backend=be16,
        animatediff_path=ad_v2_path,
        animatediff_config={"video_frames": 16},
    )
    guider16_d = c_samp.CFGGuider(dk16_mp)
    guider16_d.set_conds([[p_txt, {}]], [[n_txt, {}]])
    guider16_d.set_cfg(7.5)
    out16_d1 = guider16_d.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8[:2], seed=7, disable_pbar=True).float().cpu()
    _ = guider16_d.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8[:3], seed=7, disable_pbar=True)
    torch.cuda.synchronize()
    td0 = time.perf_counter()
    _ = guider16_d.sample(x_16.clone(), lat_16.clone(), sampler_eu, sigmas_8, seed=7, disable_pbar=True)
    torch.cuda.synchronize()
    dink_16f_step_ms = (time.perf_counter() - td0) * 1000.0 / 8.0

    res["animatediff_16f_512x512_steady_step"] = {
        "comfy_step_ms": round(comfy_16f_step_ms, 2),
        "dinkster_step_ms": round(dink_16f_step_ms, 2),
        "speedup_vs_comfy": round(comfy_16f_step_ms / max(dink_16f_step_ms, 1e-6), 3),
        "single_step_parity": _metrics(out16_d1, out16_c1),
    }
    print(
        f"  [AnimateDiff 16f 512x512] comfy={comfy_16f_step_ms:.2f}ms/step vs dinkster={dink_16f_step_ms:.2f}ms/step "
        f"({comfy_16f_step_ms / max(dink_16f_step_ms, 1e-6):.2f}x), 1step_cos={res['animatediff_16f_512x512_steady_step']['single_step_parity']['cosine_sim']}",
        flush=True,
    )
    dk16_eng.close()
    be16.close()
    del rs16_clone
    _free_torch()

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=["comfy_refs", "animatediff"], default=None)
    ap.add_argument("--ref-dir", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, default=OUT_JSON)
    args = ap.parse_args()

    if args.worker == "comfy_refs":
        assert args.ref_dir is not None
        worker_gen_comfy_refs(args.ref_dir)
        return
    if args.worker == "animatediff":
        worker_animatediff_bench(args.out_json)
        return

    with tempfile.TemporaryDirectory(prefix="dk_v11_refs_") as tmp_s:
        ref_dir = Path(tmp_s)
        bench_models_json = ref_dir / "bench_models_v11.json"
        ad_json = ref_dir / "animatediff_v11.json"

        # 1. Generate ComfyUI (`237920d`) reference tensors + warm timings in isolated Python process
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "comfy_refs", "--ref-dir", str(ref_dir)],
            check=True,
        )

        # 2. Run pure-Rust `dinkster-cli bench-models` in isolated process against exact ComfyUI refs
        subprocess.run(
            [
                str(CLI_BIN),
                "bench-models",
                "--models-dir",
                str(MODELS),
                "--comfy-ref-dir",
                str(ref_dir),
                "--out-json",
                str(bench_models_json),
            ],
            check=True,
        )

        # 3. Run AnimateDiff-Evolved v2 benchmark + parity in isolated process
        subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--worker", "animatediff", "--out-json", str(ad_json)],
            check=True,
        )

        bm = json.loads(bench_models_json.read_text())
        ad = json.loads(ad_json.read_text())

    v9_prev = json.loads(V9_BASELINE_JSON.read_text()) if V9_BASELINE_JSON.exists() else {}
    v6_prev = json.loads(V6_BASELINE_JSON.read_text()) if V6_BASELINE_JSON.exists() else {}
    v5_ad_c = json.loads(V5_AD_COMFY_JSON.read_text()) if V5_AD_COMFY_JSON.exists() else {}
    v5_ad_r = json.loads(V5_AD_RUST_JSON.read_text()) if V5_AD_RUST_JSON.exists() else {}

    summary = {
        "bench_models": bm,
        "animatediff": ad,
        "before_vs_after": {
            "z_image": {
                "before_rust_ms": v9_prev.get("z_image", {}).get("rust_ms"),
                "before_speedup": v9_prev.get("z_image", {}).get("speedup_vs_comfy"),
                "after_rust_ms": bm.get("z_image", {}).get("rust_ms"),
                "after_comfy_ms": bm.get("z_image", {}).get("comfy_ms"),
                "after_speedup": bm.get("z_image", {}).get("speedup_vs_comfy"),
                "cosine_sim": bm.get("z_image", {}).get("parity", {}).get("cosine_sim"),
            },
            "omnigen2": {
                "before_rust_ms": v9_prev.get("omnigen2", {}).get("rust_ms"),
                "before_speedup": v9_prev.get("omnigen2", {}).get("speedup_vs_comfy"),
                "after_rust_ms": bm.get("omnigen2", {}).get("rust_ms"),
                "after_comfy_ms": bm.get("omnigen2", {}).get("comfy_ms"),
                "after_speedup": bm.get("omnigen2", {}).get("speedup_vs_comfy"),
                "cosine_sim": bm.get("omnigen2", {}).get("parity", {}).get("cosine_sim"),
            },
            "chroma": {
                "before_rust_ms": v9_prev.get("chroma", {}).get("rust_ms"),
                "before_speedup": v9_prev.get("chroma", {}).get("speedup_vs_comfy"),
                "after_rust_ms": bm.get("chroma", {}).get("rust_ms"),
                "after_comfy_ms": bm.get("chroma", {}).get("comfy_ms"),
                "after_speedup": bm.get("chroma", {}).get("speedup_vs_comfy"),
                "cosine_sim": bm.get("chroma", {}).get("parity", {}).get("cosine_sim"),
            },
            "wan21_vae_decode": {
                "before_rust_ms": v9_prev.get("wan21_vae", {}).get("decode_rust_ms"),
                "before_speedup": v9_prev.get("wan21_vae", {}).get("decode_speedup_vs_comfy"),
                "after_rust_ms": bm.get("wan21_vae", {}).get("decode_rust_ms"),
                "after_comfy_ms": bm.get("wan21_vae", {}).get("decode_comfy_ms"),
                "after_speedup": bm.get("wan21_vae", {}).get("decode_speedup_vs_comfy"),
                "cosine_sim": bm.get("wan21_vae", {}).get("decode_parity", {}).get("cosine_sim"),
            },
            "wan21_vae_encode": {
                "before_rust_ms": v9_prev.get("wan21_vae", {}).get("encode_rust_ms"),
                "before_speedup": v9_prev.get("wan21_vae", {}).get("encode_speedup_vs_comfy"),
                "after_rust_ms": bm.get("wan21_vae", {}).get("encode_rust_ms"),
                "after_comfy_ms": bm.get("wan21_vae", {}).get("encode_comfy_ms"),
                "after_speedup": bm.get("wan21_vae", {}).get("encode_speedup_vs_comfy"),
                "cosine_sim": bm.get("wan21_vae", {}).get("encode_parity", {}).get("cosine_sim"),
            },
            "wan22_vae_decode": {
                "before_rust_ms": v9_prev.get("wan22_vae", {}).get("decode_rust_ms"),
                "before_speedup": v9_prev.get("wan22_vae", {}).get("decode_speedup_vs_comfy"),
                "after_rust_ms": bm.get("wan22_vae", {}).get("decode_rust_ms"),
                "after_comfy_ms": bm.get("wan22_vae", {}).get("decode_comfy_ms"),
                "after_speedup": bm.get("wan22_vae", {}).get("decode_speedup_vs_comfy"),
                "cosine_sim": bm.get("wan22_vae", {}).get("decode_parity", {}).get("cosine_sim"),
            },
            "wan22_vae_encode": {
                "before_rust_ms": v9_prev.get("wan22_vae", {}).get("encode_rust_ms"),
                "before_speedup": v9_prev.get("wan22_vae", {}).get("encode_speedup_vs_comfy"),
                "after_rust_ms": bm.get("wan22_vae", {}).get("encode_rust_ms"),
                "after_comfy_ms": bm.get("wan22_vae", {}).get("encode_comfy_ms"),
                "after_speedup": bm.get("wan22_vae", {}).get("encode_speedup_vs_comfy"),
                "cosine_sim": bm.get("wan22_vae", {}).get("encode_parity", {}).get("cosine_sim"),
            },
            "animatediff_24f_looped": {
                "before_dinkster_s": v6_prev.get("animatediff_24f_looped_composite_window_plan", {}).get("dinkster_wall_s"),
                "before_speedup": v6_prev.get("animatediff_24f_looped_composite_window_plan", {}).get("speedup_vs_comfy"),
                "after_dinkster_s": ad.get("animatediff_24f_looped_384x384_6step", {}).get("dinkster_wall_s"),
                "after_comfy_s": ad.get("animatediff_24f_looped_384x384_6step", {}).get("comfy_wall_s"),
                "after_speedup": ad.get("animatediff_24f_looped_384x384_6step", {}).get("speedup_vs_comfy"),
                "single_step_cos": ad.get("animatediff_24f_looped_384x384_6step", {}).get("single_step_parity", {}).get("cosine_sim"),
            },
            "animatediff_16f_512_step": {
                "before_dinkster_ms": v5_ad_r.get("warm_step_ms"),
                "before_comfy_ms": v5_ad_c.get("warm_step_ms"),
                "after_dinkster_ms": ad.get("animatediff_16f_512x512_steady_step", {}).get("dinkster_step_ms"),
                "after_comfy_ms": ad.get("animatediff_16f_512x512_steady_step", {}).get("comfy_step_ms"),
                "after_speedup": ad.get("animatediff_16f_512x512_steady_step", {}).get("speedup_vs_comfy"),
                "single_step_cos": ad.get("animatediff_16f_512x512_steady_step", {}).get("single_step_parity", {}).get("cosine_sim"),
            },
            "qwen_image_fp8": {
                "before_rust_ms": v9_prev.get("qwen_image_fp8", {}).get("rust_ms"),
                "before_speedup": v9_prev.get("qwen_image_fp8", {}).get("speedup_vs_comfy"),
                "after_rust_ms": bm.get("qwen_image_fp8", {}).get("rust_ms"),
                "after_comfy_ms": bm.get("qwen_image_fp8", {}).get("comfy_ms"),
                "after_speedup": bm.get("qwen_image_fp8", {}).get("speedup_vs_comfy"),
                "cosine_sim": bm.get("qwen_image_fp8", {}).get("parity", {}).get("cosine_sim"),
            },
            "unet_controlnet_sd15": {
                "before_rust_ms": v9_prev.get("unet_controlnet_sd15", {}).get("rust_ms"),
                "before_speedup": v9_prev.get("unet_controlnet_sd15", {}).get("speedup_vs_comfy"),
                "after_rust_ms": bm.get("unet_controlnet_sd15", {}).get("rust_ms"),
                "after_comfy_ms": bm.get("unet_controlnet_sd15", {}).get("comfy_ms"),
                "after_speedup": bm.get("unet_controlnet_sd15", {}).get("speedup_vs_comfy"),
                "cosine_sim": bm.get("unet_controlnet_sd15", {}).get("parity", {}).get("cosine_sim"),
            },
        },
    }

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2))
    print("\n================ v11 Optimization Pass Summary ================", flush=True)
    print(json.dumps(summary["before_vs_after"], indent=2), flush=True)


if __name__ == "__main__":
    main()
