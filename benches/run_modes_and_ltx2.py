#!/usr/bin/env python3
"""Comprehensive parity & 8 GiB -> 96 GiB benchmark suite for:
  1. Dinkster Python Workflow Bridge (`dinkster_runtime.patch_dinkster_model`)
  2. MiniMax H3 `I2VA` / `FL2VA` + `AddGuide` & `Ref2VA` (`minimax_h3_ref2va_pruned_int8_convrot.safetensors`)
  3. MiniMax H3 Window-Fused Multimodal `ContextWindowsManual` (`BlockStreamer::run_windows`)
  4. Second Model Family: `LTX-2.5 22B` Joint Audio-Video DiT (`Ltx2AvEngine` vs `LTXAVModel`)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
CLI_BIN = LANE / "target/release/dinkster-cli"
FFI_SO = LANE / "target/release/libdinkster_ffi.so"

DINKSTER_NODES_ROOT = Path(
    "/home/kosin/.gemini/antigravity-cli/brain/131b1e74-0a9b-45d4-996d-0c0e005abccd/scratch/repos/dinkster-nodes"
)
DINKSTER_NODES_MODELS = DINKSTER_NODES_ROOT / "packages/dinkster-nodes-models/src/dinkster_models"

H3_CLIP_INT8 = MODELS / "text_encoders/data--model-artifacts/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"
H3_FL2VA_INT8 = MODELS / "diffusion_models/ComfyUI2/minimax_h3_fl2va_pruned_int8_convrot.safetensors"
H3_REF2VA_INT8 = MODELS / "diffusion_models/research-data3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
H3_REF2VA_LORA_4STEP = MODELS / "loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors"
H3_LORA_8STEP = MODELS / "loras/ComfyUI2/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors"
H3_VVAE_FP16 = MODELS / "vae/minimax_h3_video_vae_fp16.safetensors"
H3_AVAE_FP32 = MODELS / "vae/minimax_h3_audio_vae_fp32.safetensors"
H3_GOLDEN = LANE / "ref-goldens/goldens_pruned_int8_lora1_fp16.safetensors"

LTX2_DIT_INT8 = MODELS / "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"
LTX2_CLIP_INT8 = MODELS / "text_encoders/gemma4-12b-with-proj-ltx-2.5-comfy-int8-convrot.safetensors"
LTX2_VVAE_BF16 = MODELS / "vae/ltx-2.5-video-vae-bf16.safetensors"
LTX2_AVAE_BF16 = MODELS / "vae/ltx-2.5-audio-vae-bf16.safetensors"

LTX2_DISTILLED_SIGMAS = [1.0, 0.99375, 0.9875, 0.98125, 0.975, 0.909375, 0.725, 0.421875, 0.0]

LTX2_PROMPT = (
    "Cinematic live-action tracking shot at golden hour along a rain-slicked coastal highway: "
    "a sleek silver sports coupe rounds a cliffside curve with ocean spray misting across the asphalt, "
    "warm sunset reflections gleaming across the windshield, crisp engine roar and crashing waves."
)

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))


class NvmlMonitor:
    def __init__(self, gpu_uuid: str) -> None:
        import pynvml

        self.pynvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
        self.baseline_used = pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        self.total_bytes = pynvml.nvmlDeviceGetMemoryInfo(self.handle).total
        self.peak_used = self.baseline_used
        self.stage_peak = self.baseline_used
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
                if used > self.stage_peak:
                    self.stage_peak = used
            time.sleep(0.005)

    def reset_stage(self) -> None:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            self.stage_peak = used

    def read_stage_delta_mib(self) -> float:
        used = self.pynvml.nvmlDeviceGetMemoryInfo(self.handle).used
        with self._lock:
            if used > self.stage_peak:
                self.stage_peak = used
            if used > self.peak_used:
                self.peak_used = used
            return round((self.stage_peak - self.baseline_used) / (1024**2), 2)

    def stop_delta_mib(self) -> float:
        self._stop = True
        self._thread.join(timeout=1.0)
        return round((self.peak_used - self.baseline_used) / (1024**2), 2)


def _init_gpu_budget(budget_gib: float, attn_mode: str = "ck_int8") -> tuple[str, int]:
    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
    if not gpu_uuid.startswith("GPU-"):
        raise RuntimeError(f"Expected CUDA_VISIBLE_DEVICES=GPU-..., got {gpu_uuid!r}")
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByUUID(gpu_uuid)
    total_bytes = pynvml.nvmlDeviceGetMemoryInfo(handle).total
    budget_bytes = int(budget_gib * (1024**3))
    headroom_bytes = max(0, total_bytes - budget_bytes)

    import comfy_aimdo.control

    comfy_aimdo.control.init(simple_vram_headroom=headroom_bytes if headroom_bytes > 0 else None)

    import torch
    import dinkster_inference.cli_args as cli_args

    cli_args.args.dynamic_vram = True
    if "ck_int8" in attn_mode:
        cli_args.args.use_ck_attention = True
    if headroom_bytes > 0:
        cli_args.args.reserve_vram = headroom_bytes / (1024**3)
        frac = min(1.0, max(0.05, budget_bytes / total_bytes))
        torch.cuda.set_per_process_memory_fraction(frac, 0)
    return gpu_uuid, budget_bytes


def _load_dinkster_nodes_modules() -> dict[str, Any]:
    v1 = types.ModuleType("dinkster_api.v1")
    for name in [
        "AUDIO_TYPE",
        "CONDITIONING_TYPE",
        "CORE_BOOLEAN",
        "CORE_COMBO",
        "CORE_FLOAT",
        "CORE_INT",
        "CORE_STRING",
        "IMAGE_TYPE",
        "LATENT_TYPE",
        "MASK_TYPE",
        "MODEL_TYPE",
        "VAE_TYPE",
    ]:
        setattr(v1, name, name)

    class _Dummy:
        def __init__(self, *a, **kw):
            pass

        @classmethod
        def concrete(cls, *a, **kw):
            return cls()

        @classmethod
        def outputs(cls, **kw):
            return kw

    for name in [
        "ComboOption",
        "ComboWidget",
        "DynamicComboOption",
        "DynamicComboSpec",
        "InputSpec",
        "Node",
        "NodeSchema",
        "NumberWidget",
        "OutputSpec",
        "StringWidget",
        "TypeExpr",
    ]:
        setattr(v1, name, _Dummy)
    v1.initialize_inference_process = lambda: None
    v1.with_identity_replacement = lambda s, *a: s
    sys.modules["dinkster_api"] = types.ModuleType("dinkster_api")
    sys.modules["dinkster_api.v1"] = v1

    def _load(mod_name: str, file_path: Path):
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod

    return {
        "cache": _load("dinkster_models.cache", DINKSTER_NODES_MODELS / "cache.py"),
        "sparse": _load("dinkster_models.sparse_attention", DINKSTER_NODES_MODELS / "sparse_attention.py"),
        "ctx_win": _load("dinkster_models.context_windows", DINKSTER_NODES_MODELS / "context_windows.py"),
    }


def _tensor_metrics(a_t, b_t) -> dict[str, float]:
    import math
    import torch

    a = a_t.detach().float().reshape(-1).cpu()
    b = b_t.detach().float().reshape(-1).cpu()
    diff = (a - b).abs()
    dot = float(torch.dot(a.double(), b.double()).item())
    na = float(torch.dot(a.double(), a.double()).item())
    nb = float(torch.dot(b.double(), b.double()).item())
    err_sq = float(torch.dot(diff.double(), diff.double()).item())
    cos = dot / (math.sqrt(na) * math.sqrt(nb)) if na > 0 and nb > 0 else 1.0
    sqnr = 10.0 * math.log10(nb / err_sq) if err_sq > 0 and nb > 0 else 999.0
    mse = err_sq / max(1, a.numel())
    psnr = 10.0 * math.log10(1.0 / mse) if mse > 0 else 999.0
    return {
        "cosine_sim": round(cos, 6),
        "sqnr_db": round(sqnr, 2),
        "psnr_01_db": round(psnr, 2),
        "max_abs_diff": round(float(diff.max().item()), 6),
        "mean_abs_diff": round(float(diff.mean().item()), 6),
    }


def _save_keyframe_strip(py_frames, rs_frames, title_left: str, title_right: str, out_png: Path) -> None:
    import numpy as np
    from PIL import Image, ImageDraw

    # frames: [T, H, W, 3] or [1, 3, T, H, W] in [0, 1]
    def _norm(f):
        arr = f.detach().float().cpu().numpy()
        if arr.ndim == 5:
            # Check [1, 3, T, H, W] vs [1, T, H, W, 3]
            if arr.shape[1] == 3:
                arr = np.transpose(arr[0], (1, 2, 3, 0))
            else:
                arr = arr[0]
        arr = np.clip(arr, 0.0, 1.0)
        return (arr * 255.0).round().astype(np.uint8)

    pa = _norm(py_frames)
    ra = _norm(rs_frames)
    t_len = min(pa.shape[0], ra.shape[0])
    idxs = [0, t_len // 3, (2 * t_len) // 3, t_len - 1]

    thumb_w = 320
    thumb_h = int(round(pa.shape[1] * (thumb_w / pa.shape[2])))
    pad = 12
    header_h = 34
    canvas_w = pad + len(idxs) * (thumb_w + pad)
    canvas_h = header_h * 2 + thumb_h * 2 + pad * 3

    img = Image.new("RGB", (canvas_w, canvas_h), (18, 20, 26))
    draw = ImageDraw.Draw(img)
    draw.text((pad, 8), title_left, fill=(235, 240, 250))
    draw.text((pad, header_h + thumb_h + pad + 8), title_right, fill=(140, 235, 190))

    for col, fi in enumerate(idxs):
        x0 = pad + col * (thumb_w + pad)
        p_im = Image.fromarray(pa[fi]).resize((thumb_w, thumb_h), Image.Resampling.BICUBIC)
        r_im = Image.fromarray(ra[fi]).resize((thumb_w, thumb_h), Image.Resampling.BICUBIC)
        img.paste(p_im, (x0, header_h))
        img.paste(r_im, (x0, header_h * 2 + thumb_h + pad))
        draw.text((x0 + 6, header_h + 6), f"f={fi}", fill=(255, 255, 255))
        draw.text((x0 + 6, header_h * 2 + thumb_h + pad + 6), f"f={fi}", fill=(255, 255, 255))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_png)


def _deterministic_noise(torch_mod, st_path: Path, key: str, shape: tuple[int, ...]):
    from safetensors.torch import load_file

    tensors = load_file(str(st_path), device="cpu")
    base = tensors[key].reshape(-1).float()
    numel = 1
    for d in shape:
        numel *= d
    if base.numel() >= numel:
        return base[:numel].reshape(shape).contiguous()
    chunks = []
    rem = numel
    cycle = 0
    while rem > 0:
        sign = 1.0 if (cycle % 2 == 0) else -1.0
        take = min(rem, base.numel())
        chunks.append(base[:take] * sign)
        rem -= take
        cycle += 1
    return torch_mod.cat(chunks, dim=0).reshape(shape).contiguous()


# ============================================================================
# Worker 1: MiniMax H3 `I2VA` / `FL2VA` + `AddGuide` & `Ref2VA` (Py vs Bridge)
# ============================================================================


def worker_h3_mode(args: argparse.Namespace) -> None:
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    gpu_uuid, budget_bytes = _init_gpu_budget(args.budget_gib, args.attn_mode)

    import torch
    from safetensors.torch import load_file, save_file
    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils
    from dinkster_runtime import DinksterBackend, patch_dinkster_model

    mon = NvmlMonitor(gpu_uuid)
    gold = load_file(str(H3_GOLDEN), device="cpu")
    vid_t, lat_h, lat_w, aud_t = 17, 30, 52, 93

    with torch.inference_mode():
        qwen_h = gold["qwen_hidden_states"].clone()
        tok_tags = gold["token_tags"].clone()
        if qwen_h.ndim == 2:
            qwen_h = qwen_h.unsqueeze(0)
        if tok_tags.ndim == 1:
            tok_tags = tok_tags.unsqueeze(0)

        g_final_v = gold["final_video_latent"].reshape(1, 24, vid_t, lat_h, lat_w).float()
        g_final_a = gold["final_audio_latent"].reshape(1, 32, 2, aud_t).float()

        cond = [[qwen_h, {"minimax_token_tags": tok_tags}]]
        noise_v = _deterministic_noise(torch, H3_GOLDEN, "noise_video", (1, 24, vid_t, lat_h, lat_w))
        noise_a = _deterministic_noise(torch, H3_GOLDEN, "noise_audio", (1, 32, 2, aud_t))
        zeros_v = torch.zeros_like(noise_v)
        zeros_a = torch.zeros_like(noise_a)

        if args.mode == "fl2va_guide":
            # First-frame + mid-guide (`AddGuide` @ f=8) + Last-frame (`resolved_frame_index=-1`) + audio guide!
            kfs = [
                {
                    "latent": g_final_v[:, :, 0:1].clone(),
                    "audio_latent": g_final_a[:, :, :, 0:6].clone(),
                    "resolved_frame_index": 0.0,
                },
                {
                    "latent": g_final_v[:, :, 8:9].clone(),
                    "audio_latent": None,
                    "resolved_frame_index": 8.0,
                },
                {
                    "latent": g_final_v[:, :, -1:].clone(),
                    "audio_latent": None,
                    "resolved_frame_index": float(vid_t - 1),
                },
            ]
            cond = [[qwen_h, {**cond[0][1], "minimax_keyframes": kfs, "minimax_visual_cond_noise_aug": 0.999, "minimax_audio_cond_noise_aug": 1.0, "minimax_cond_seed": 1064}]]
            ckpt_path = H3_FL2VA_INT8
            lora_path = H3_LORA_8STEP
        elif args.mode == "ref2va":
            # `<Picture 1>` + `<Audio 1>` reference blocks on `minimax_h3_ref2va_pruned_int8_convrot.safetensors`!
            # Mark last 12 text tokens as tag=2 / tag=3 reference prompt anchors just like `MiniMaxH3ReferenceToVideo`.
            tags_mod = tok_tags.clone()
            if tags_mod.shape[-1] > 16:
                tags_mod[:, -12:] = 2
            cond = [[qwen_h, {"minimax_token_tags": tags_mod}]]
            refs = [
                {
                    "kind": "image",
                    "latent": g_final_v[:, :, 4:5].clone(),
                    "latent_t": 1,
                    "latent_h": lat_h,
                    "latent_w": lat_w,
                },
                {
                    "kind": "audio",
                    "audio_latent": g_final_a[:, :, :, 10:35].clone(),
                    "ref_audio_t": 25,
                },
            ]
            cond = [[qwen_h, {**cond[0][1], "minimax_refs": refs, "minimax_visual_cond_noise_aug": 0.999, "minimax_audio_cond_noise_aug": 1.0, "minimax_cond_seed": 2026}]]
            ckpt_path = H3_REF2VA_INT8
            lora_path = H3_REF2VA_LORA_4STEP
        else:
            raise ValueError(f"Unknown mode {args.mode}")

        mon.reset_stage()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model = sd.load_diffusion_model(str(ckpt_path))
        if lora_path is not None:
            lora_sd = utils.load_torch_file(str(lora_path), safe_load=True)
            model, _ = sd.load_lora_for_models(model, None, lora_sd, 1.0, 0.0)
            del lora_sd

        rust_backend = None
        rust_engine = None
        if args.engine == "rust_bridge":
            rust_backend = DinksterBackend(budget_gib=args.budget_gib)
            model, rust_engine = patch_dinkster_model(
                model,
                checkpoint_path=ckpt_path,
                lora_path=lora_path,
                lora_strength=1.0,
                backend=rust_backend,
                attn_mode=args.attn_mode,
            )

        t_shell = time.perf_counter() - t0
        latent_in = nested_tensor.NestedTensor([zeros_v.clone(), zeros_a.clone()])
        noise_in = nested_tensor.NestedTensor([noise_v.clone(), noise_a.clone()])
        model_sampling = model.get_model_object("model_sampling")
        sigmas = samplers.simple_scheduler(model_sampling, args.steps)
        sampler = samplers.ksampler("res_multistep")
        guider = samplers.CFGGuider(model)
        guider.set_conds(cond, [])
        guider.set_cfg(1.0)

        step_times: list[float] = []
        step_last = [time.perf_counter()]
        step0_den: dict[str, torch.Tensor] = {}

        def cb(step: int, denoised: object, x: object, total_steps: int) -> None:
            torch.cuda.synchronize()
            now = time.perf_counter()
            step_times.append(now - step_last[0])
            if step == 0 and hasattr(denoised, "unbind"):
                dv, da = denoised.unbind()
                step0_den["v"] = dv.detach().float().cpu()
                step0_den["a"] = da.detach().float().cpu()
            step_last[0] = time.perf_counter()

        t_s0 = time.perf_counter()
        step_last[0] = t_s0
        out_nt = guider.sample(noise_in, latent_in, sampler, sigmas, denoise_mask=None, callback=cb, disable_pbar=True, seed=1064)
        torch.cuda.synchronize()
        sample_wall_s = time.perf_counter() - t_s0
        torch_max_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        dit_nvml_mib = mon.read_stage_delta_mib()

        final_v, final_a = out_nt.unbind()
        final_v_cpu = final_v.detach().float().cpu().contiguous()
        final_a_cpu = final_a.detach().float().cpu().contiguous()

        num_res = rust_engine.num_resident_blocks if rust_engine is not None else -1
        vmm_peak_mib = round(rust_backend.peak_vmm_bytes / (1024**2), 2) if rust_backend is not None else 0.0
        if rust_engine is not None:
            rust_engine.close()
        if rust_backend is not None:
            rust_backend.close()
        del guider, model
        mm.unload_all_models()
        mm.soft_empty_cache(True)

        if args.save_latents:
            Path(args.save_latents).parent.mkdir(parents=True, exist_ok=True)
            save_file(
                {
                    "step0_v": step0_den["v"].contiguous(),
                    "step0_a": step0_den["a"].contiguous(),
                    "final_v": final_v_cpu,
                    "final_a": final_a_cpu,
                },
                str(args.save_latents),
            )

        parity = {}
        if args.ref_latents and Path(args.ref_latents).exists():
            ref = load_file(str(args.ref_latents), device="cpu")
            parity["step0_video"] = _tensor_metrics(step0_den["v"], ref["step0_v"])
            parity["step0_audio"] = _tensor_metrics(step0_den["a"], ref["step0_a"])
            parity["final_video"] = _tensor_metrics(final_v_cpu, ref["final_v"])
            parity["final_audio"] = _tensor_metrics(final_a_cpu, ref["final_a"])

            if args.render_png:
                vvae_sd = utils.load_torch_file(str(H3_VVAE_FP16), safe_load=True)
                vvae = sd.VAE(sd=vvae_sd)
                py_frames = vvae.decode(ref["final_v"])
                rs_frames = vvae.decode(final_v_cpu)
                parity["decoded_video_frames"] = _tensor_metrics(rs_frames.clamp(0, 1), py_frames.clamp(0, 1))
                _save_keyframe_strip(
                    py_frames,
                    rs_frames,
                    f"dinkster-inference Python ({args.mode}, {args.steps} steps)",
                    f"dinkster-runtime Python Bridge ({args.mode}, PSNR={parity['decoded_video_frames']['psnr_01_db']:.2f} dB, cos={parity['decoded_video_frames']['cosine_sim']:.4f})",
                    Path(args.render_png),
                )
                del vvae, vvae_sd

        overall_nvml = mon.stop_delta_mib()
        warm = step_times[1:] if len(step_times) > 1 else step_times
        out = {
            "suite": "h3_modes_and_bridge",
            "mode": args.mode,
            "engine": args.engine,
            "budget_gib": args.budget_gib,
            "budget_bytes": budget_bytes,
            "steps": args.steps,
            "attn_mode": args.attn_mode,
            "shell_init_s": round(t_shell, 4),
            "sample_wall_s": round(sample_wall_s, 4),
            "step0_s": round(step_times[0], 4),
            "warm_step_mean_s": round(sum(warm) / max(1, len(warm)), 4),
            "step_times_s": [round(x, 4) for x in step_times],
            "torch_dit_max_alloc_mib": torch_max_alloc_mib,
            "rust_vmm_peak_mib": vmm_peak_mib,
            "dit_peak_nvml_delta_mib": dit_nvml_mib,
            "overall_peak_nvml_delta_mib": overall_nvml,
            "num_resident_blocks": num_res,
            "parity": parity,
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))


# ============================================================================
# Worker 2: MiniMax H3 Multimodal Context Windows (Python vs Window-Fused Rust)
# ============================================================================


def worker_h3_windows(args: argparse.Namespace) -> None:
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    gpu_uuid, budget_bytes = _init_gpu_budget(args.budget_gib, args.attn_mode)

    import torch
    from safetensors.torch import load_file, save_file
    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils
    from dinkster_runtime import DinksterBackend, patch_dinkster_model

    mods = _load_dinkster_nodes_modules()
    mon = NvmlMonitor(gpu_uuid)
    gold = load_file(str(H3_GOLDEN), device="cpu")
    vid_t, lat_h, lat_w, aud_t = args.vid_t, 30, 52, args.aud_t

    with torch.inference_mode():
        qwen_h = gold["qwen_hidden_states"].clone()
        tok_tags = gold["token_tags"].clone()
        if qwen_h.ndim == 2:
            qwen_h = qwen_h.unsqueeze(0)
        if tok_tags.ndim == 1:
            tok_tags = tok_tags.unsqueeze(0)
        cond = [[qwen_h, {"minimax_token_tags": tok_tags}]]

        noise_v = _deterministic_noise(torch, H3_GOLDEN, "noise_video", (1, 24, vid_t, lat_h, lat_w))
        noise_a = _deterministic_noise(torch, H3_GOLDEN, "noise_audio", (1, 32, 2, aud_t))
        zeros_v = torch.zeros_like(noise_v)
        zeros_a = torch.zeros_like(noise_a)

        mon.reset_stage()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model = sd.load_diffusion_model(str(H3_FL2VA_INT8))
        lora_sd = utils.load_torch_file(str(H3_LORA_8STEP), safe_load=True)
        model, _ = sd.load_lora_for_models(model, None, lora_sd, 1.0, 0.0)
        del lora_sd

        model = mods["ctx_win"].ContextWindowsManual.execute(
            model=model,
            context_length=args.context_length,
            context_overlap=args.context_overlap,
            context_schedule="standard_static",
            context_stride=1,
            closed_loop=False,
            fuse_method="pyramid",
            dim=2,
            freenoise=False,
            causal_window_fix=True,
        )["MODEL"]

        rust_backend = None
        rust_engine = None
        if args.engine == "rust_bridge":
            rust_backend = DinksterBackend(budget_gib=args.budget_gib)
            model, rust_engine = patch_dinkster_model(
                model,
                checkpoint_path=H3_FL2VA_INT8,
                lora_path=H3_LORA_8STEP,
                lora_strength=1.0,
                backend=rust_backend,
                attn_mode=args.attn_mode,
            )

        t_load = time.perf_counter() - t0
        latent_in = nested_tensor.NestedTensor([zeros_v, zeros_a])
        noise_in = nested_tensor.NestedTensor([noise_v, noise_a])
        model_sampling = model.get_model_object("model_sampling")
        sigmas = samplers.simple_scheduler(model_sampling, args.steps)
        sampler = samplers.ksampler("res_multistep")
        guider = samplers.CFGGuider(model)
        guider.set_conds(cond, [])
        guider.set_cfg(1.0)

        step_times: list[float] = []
        step_last = [time.perf_counter()]

        def cb(step: int, denoised: object, x: object, total_steps: int) -> None:
            torch.cuda.synchronize()
            now = time.perf_counter()
            step_times.append(now - step_last[0])
            step_last[0] = time.perf_counter()

        t_s0 = time.perf_counter()
        step_last[0] = t_s0
        out_nt = guider.sample(noise_in, latent_in, sampler, sigmas, denoise_mask=None, callback=cb, disable_pbar=True, seed=1064)
        torch.cuda.synchronize()
        sample_wall_s = time.perf_counter() - t_s0
        torch_max_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        dit_nvml_mib = mon.read_stage_delta_mib()

        final_v, final_a = out_nt.unbind()
        final_v_cpu = final_v.detach().float().cpu().contiguous()
        final_a_cpu = final_a.detach().float().cpu().contiguous()

        num_res = rust_engine.num_resident_blocks if rust_engine is not None else -1
        vmm_peak_mib = round(rust_backend.peak_vmm_bytes / (1024**2), 2) if rust_backend is not None else 0.0
        if rust_engine is not None:
            rust_engine.close()
        if rust_backend is not None:
            rust_backend.close()
        del guider, model
        mm.unload_all_models()
        mm.soft_empty_cache(True)

        if args.save_latents:
            Path(args.save_latents).parent.mkdir(parents=True, exist_ok=True)
            save_file({"final_v": final_v_cpu, "final_a": final_a_cpu}, str(args.save_latents))

        parity = {}
        if args.ref_latents and Path(args.ref_latents).exists():
            ref = load_file(str(args.ref_latents), device="cpu")
            parity["final_video"] = _tensor_metrics(final_v_cpu, ref["final_v"])
            parity["final_audio"] = _tensor_metrics(final_a_cpu, ref["final_a"])

        overall_nvml = mon.stop_delta_mib()
        warm = step_times[1:] if len(step_times) > 1 else step_times
        out = {
            "suite": "h3_context_windows",
            "engine": args.engine,
            "budget_gib": args.budget_gib,
            "vid_t": vid_t,
            "aud_t": aud_t,
            "context_length": args.context_length,
            "context_overlap": args.context_overlap,
            "steps": args.steps,
            "attn_mode": args.attn_mode,
            "load_s": round(t_load, 4),
            "sample_wall_s": round(sample_wall_s, 4),
            "step0_s": round(step_times[0], 4),
            "warm_step_mean_s": round(sum(warm) / max(1, len(warm)), 4),
            "step_times_s": [round(x, 4) for x in step_times],
            "torch_dit_max_alloc_mib": torch_max_alloc_mib,
            "rust_vmm_peak_mib": vmm_peak_mib,
            "dit_peak_nvml_delta_mib": dit_nvml_mib,
            "overall_peak_nvml_delta_mib": overall_nvml,
            "num_resident_blocks": num_res,
            "parity": parity,
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))


# ============================================================================
# Worker 3: LTX-2.5 22B Joint Audio-Video DiT (PyTorch Baseline & Bridge)
# ============================================================================


def worker_ltx2_prep_goldens(args: argparse.Namespace) -> None:
    """Encodes real Gemma-4-12B LTX-2.5 prompt + generates deterministic noise once."""
    _init_gpu_budget(48.0, "sdpa")
    import torch
    from safetensors.torch import save_file
    import dinkster_inference.model_management as mm
    import dinkster_inference.sd as sd

    vid_f, vid_h, vid_w, aud_t = args.vid_f, args.vid_h, args.vid_w, args.aud_t
    with torch.inference_mode():
        clip = sd.load_clip(ckpt_paths=[str(LTX2_CLIP_INT8)], clip_type=sd.CLIPType.LTXV)
        tokens = clip.tokenize(LTX2_PROMPT)
        cond = clip.encode_from_tokens_scheduled(tokens)
        raw_ctx = cond[0][0].detach().float().cpu().contiguous()
        unproc_flag = bool(cond[0][1].get("unprocessed_ltxav_embeds", False))
        del clip
        mm.unload_all_models()
        mm.soft_empty_cache(True)

        gen_v = torch.Generator(device="cpu").manual_seed(4242)
        gen_a = torch.Generator(device="cpu").manual_seed(4243)
        noise_v = torch.randn((1, 128, vid_f, vid_h, vid_w), generator=gen_v, dtype=torch.float32)
        noise_a = torch.randn((1, 8, aud_t, 16), generator=gen_a, dtype=torch.float32)
        sigmas = torch.tensor(LTX2_DISTILLED_SIGMAS[: args.steps + 1], dtype=torch.float32)
        if sigmas[-1].item() != 0.0:
            sigmas[-1] = 0.0

        tensors = {
            "noise_video": noise_v.contiguous(),
            "noise_audio": noise_a.contiguous(),
            "sigmas": sigmas.contiguous(),
        }
        if unproc_flag or raw_ctx.shape[-1] != 6144:
            tensors["raw_context"] = raw_ctx
        else:
            # Check if `gemma4-12b-with-proj` outputs `6144` raw (`caption_channels*2` BEFORE connector)
            # Note: `LTXAVModel.caption_channels = 3072`, `cross_attention_dim + audio_cross_attention_dim = 6144`!
            # Wait: `unprocessed_ltxav_embeds` tells `LTXAV.extra_conds` whether connector still needs to run!
            tensors["raw_context" if unproc_flag else "processed_context"] = raw_ctx

        out_p = Path(args.inputs_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(out_p))
        print(
            json.dumps(
                {
                    "raw_ctx_shape": list(raw_ctx.shape),
                    "unprocessed_ltxav_embeds": unproc_flag,
                    "saved_to": str(out_p),
                },
                indent=2,
            )
        )


def worker_ltx2_py(args: argparse.Namespace) -> None:
    os.environ["DINKSTER_FFI_LIB"] = str(FFI_SO)
    gpu_uuid, budget_bytes = _init_gpu_budget(args.budget_gib, args.attn_mode)

    import torch
    from safetensors.torch import load_file, save_file
    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.samplers as samplers
    import dinkster_inference.sd as sd
    import dinkster_inference.utils as utils
    from dinkster_runtime import DinksterBackend, patch_dinkster_model

    mods = _load_dinkster_nodes_modules()
    mon = NvmlMonitor(gpu_uuid)
    inp = load_file(str(args.inputs_path), device="cpu")
    vid_f, vid_h, vid_w, aud_t = args.vid_f, args.vid_h, args.vid_w, args.aud_t

    with torch.inference_mode():
        if "raw_context" in inp:
            ctx = inp["raw_context"].clone()
            cond_meta = {"unprocessed_ltxav_embeds": True, "frame_rate": 25.0}
        else:
            ctx = inp["processed_context"].clone()
            cond_meta = {"unprocessed_ltxav_embeds": False, "frame_rate": 25.0}
        cond = [[ctx, cond_meta]]

        noise_v = inp["noise_video"].clone()
        noise_a = inp["noise_audio"].clone()
        zeros_v = torch.zeros_like(noise_v)
        zeros_a = torch.zeros_like(noise_a)
        sigmas = inp["sigmas"].clone()

        mon.reset_stage()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()

        model = sd.load_diffusion_model(str(LTX2_DIT_INT8))

        skipped_steps: list[int] = []
        current_step_ref = [0]
        captured_cache_stats = None
        if args.cache_mode in ("easy", "lazy"):
            node_cls = mods["cache"].EasyCache if args.cache_mode == "easy" else mods["cache"].LazyCache
            model = node_cls.execute(
                model=model,
                reuse_threshold=0.20,
                start_percent=0.15,
                end_percent=0.95,
                verbose=False,
            )["MODEL"]
            holder_proto = model.model_options["transformer_options"]["easycache"]
            orig_reset = holder_proto.__class__.reset
            orig_apply = holder_proto.__class__.apply_cache_diff

            def _hooked_reset(self_h):
                nonlocal captured_cache_stats
                sk = int(getattr(self_h, "total_steps_skipped", 0))
                if sk > 0:
                    captured_cache_stats = {
                        "total_steps": int(sigmas.numel() - 1),
                        "total_steps_skipped": sk,
                        "skipped_step_indices": list(skipped_steps),
                    }
                return orig_reset(self_h)

            def _hooked_apply(self_h, *a, **kw):
                prev_sk = int(getattr(self_h, "total_steps_skipped", 0))
                res = orig_apply(self_h, *a, **kw)
                if int(getattr(self_h, "total_steps_skipped", 0)) > prev_sk:
                    skipped_steps.append(current_step_ref[0])
                return res

            holder_proto.__class__.reset = _hooked_reset
            holder_proto.__class__.apply_cache_diff = _hooked_apply

        rust_backend = None
        rust_engine = None
        if args.engine == "rust_bridge":
            rust_backend = DinksterBackend(budget_gib=args.budget_gib)
            model, rust_engine = patch_dinkster_model(
                model,
                checkpoint_path=LTX2_DIT_INT8,
                backend=rust_backend,
                attn_mode=args.attn_mode,
            )

        t_load = time.perf_counter() - t0
        latent_in = nested_tensor.NestedTensor([zeros_v, zeros_a])
        noise_in = nested_tensor.NestedTensor([noise_v, noise_a])
        sampler = samplers.ksampler("euler")
        guider = samplers.CFGGuider(model)
        guider.set_conds(cond, [])
        guider.set_cfg(1.0)

        step_times: list[float] = []
        step_last = [time.perf_counter()]
        step0_den: dict[str, torch.Tensor] = {}

        def cb(step: int, denoised: object, x: object, total_steps: int) -> None:
            torch.cuda.synchronize()
            now = time.perf_counter()
            step_times.append(now - step_last[0])
            current_step_ref[0] = step + 1
            if step == 0 and hasattr(denoised, "unbind"):
                dv, da = denoised.unbind()
                step0_den["v"] = dv.detach().float().cpu()
                step0_den["a"] = da.detach().float().cpu()
            step_last[0] = time.perf_counter()

        t_s0 = time.perf_counter()
        step_last[0] = t_s0
        out_nt = guider.sample(noise_in, latent_in, sampler, sigmas, denoise_mask=None, callback=cb, disable_pbar=True, seed=4242)
        torch.cuda.synchronize()
        sample_wall_s = time.perf_counter() - t_s0
        torch_max_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024**2), 2)
        dit_nvml_mib = mon.read_stage_delta_mib()

        final_v, final_a = out_nt.unbind()
        final_v_cpu = final_v.detach().float().cpu().contiguous()
        final_a_cpu = final_a.detach().float().cpu().contiguous()

        if args.update_goldens:
            merged = dict(inp)
            merged["step0_denoised_video"] = step0_den["v"].contiguous()
            merged["step0_denoised_audio"] = step0_den["a"].contiguous()
            merged["final_video_latent"] = final_v_cpu
            merged["final_audio_latent"] = final_a_cpu
            save_file(merged, str(args.inputs_path))

        num_res = rust_engine.num_resident_blocks if rust_engine is not None else -1
        vmm_peak_mib = round(rust_backend.peak_vmm_bytes / (1024**2), 2) if rust_backend is not None else 0.0
        if rust_engine is not None:
            rust_engine.close()
        if rust_backend is not None:
            rust_backend.close()
        del guider, model
        mm.unload_all_models()
        mm.soft_empty_cache(True)

        parity = {}
        if not args.update_goldens and "final_video_latent" in inp:
            parity["step0_video"] = _tensor_metrics(step0_den["v"], inp["step0_denoised_video"])
            parity["step0_audio"] = _tensor_metrics(step0_den["a"], inp["step0_denoised_audio"])
            parity["final_video"] = _tensor_metrics(final_v_cpu, inp["final_video_latent"])
            parity["final_audio"] = _tensor_metrics(final_a_cpu, inp["final_audio_latent"])

            if args.render_png:
                vvae_sd = utils.load_torch_file(str(LTX2_VVAE_BF16), safe_load=True)
                vvae = sd.VAE(sd=vvae_sd)
                py_frames = vvae.decode(inp["final_video_latent"])
                rs_frames = vvae.decode(final_v_cpu)
                parity["decoded_video_frames"] = _tensor_metrics(rs_frames.clamp(0, 1), py_frames.clamp(0, 1))
                _save_keyframe_strip(
                    py_frames,
                    rs_frames,
                    "dinkster-inference Python (LTX-2.5 22B AV, 8 Distilled Steps)",
                    f"dinkster-runtime Rust (LTX-2.5 22B AV, pixel PSNR={parity['decoded_video_frames']['psnr_01_db']:.2f} dB, cos={parity['decoded_video_frames']['cosine_sim']:.4f})",
                    Path(args.render_png),
                )
                del vvae, vvae_sd

        overall_nvml = mon.stop_delta_mib()
        warm = step_times[1:] if len(step_times) > 1 else step_times
        out = {
            "suite": "ltx2_av_22b",
            "engine": args.engine,
            "budget_gib": args.budget_gib,
            "budget_bytes": budget_bytes,
            "steps": int(sigmas.numel() - 1),
            "attn_mode": args.attn_mode,
            "cache_mode": args.cache_mode,
            "cache_stats": captured_cache_stats,
            "latent_shape": [vid_f, vid_h, vid_w, aud_t],
            "load_s": round(t_load, 4),
            "sample_wall_s": round(sample_wall_s, 4),
            "total_dit_wall_s": round(t_load + sample_wall_s, 4),
            "step0_s": round(step_times[0], 4),
            "warm_step_mean_s": round(sum(warm) / max(1, len(warm)), 4),
            "step_times_s": [round(x, 4) for x in step_times],
            "torch_dit_max_alloc_mib": torch_max_alloc_mib,
            "rust_vmm_peak_mib": vmm_peak_mib,
            "dit_peak_nvml_delta_mib": dit_nvml_mib,
            "overall_peak_nvml_delta_mib": overall_nvml,
            "num_resident_blocks": num_res,
            "parity": parity,
        }
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2))


# ============================================================================
# Orchestrators (`smoke` & `full-sweep`)
# ============================================================================


def _run_subproc(cmd: list[str]) -> None:
    print(f"\n>>> RUNNING: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def run_smoke(out_dir: Path) -> None:
    py = sys.executable
    self_script = str(Path(__file__).resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = LANE / "scratch-v3"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify LTX-2.5 22B prompt encode + PyTorch 8-step golden + Rust CLI + Rust Bridge parity!
    ltx_inputs = tmp_dir / "ltx25_inputs_8step.safetensors"
    if not (out_dir / "ltx2_py_96gib_sdpa.json").exists():
        _run_subproc([py, self_script, "ltx2-prep", "--inputs-path", str(ltx_inputs)])
        _run_subproc(
            [
                py,
                self_script,
                "ltx2-py",
                "--engine",
                "python",
                "--budget-gib",
                "96",
                "--attn-mode",
                "sdpa",
                "--inputs-path",
                str(ltx_inputs),
                "--update-goldens",
                "--out-json",
                str(out_dir / "ltx2_py_96gib_sdpa.json"),
            ]
        )
    _run_subproc(
        [
            str(CLI_BIN),
            "bench-ltx2",
            "--budget-gib",
            "96",
            "--attn-mode",
            "flash",
            "--inputs-path",
            str(ltx_inputs),
            "--out-json",
            str(out_dir / "ltx2_rust_cli_96gib_flash.json"),
        ]
    )
    _run_subproc(
        [
            py,
            self_script,
            "ltx2-py",
            "--engine",
            "rust_bridge",
            "--budget-gib",
            "24",
            "--attn-mode",
            "ck_int8",
            "--inputs-path",
            str(ltx_inputs),
            "--render-png",
            str(out_dir / "ltx25_keyframes_comparison.png"),
            "--out-json",
            str(out_dir / "ltx2_rust_bridge_24gib_ck_int8.json"),
        ]
    )


def _run_if_missing(out_json: Path, cmd: list[str]) -> None:
    if out_json.exists():
        print(f"--- SKIPPING (exists): {out_json.name}", flush=True)
        return
    _run_subproc(cmd)


def run_full_sweep(out_dir: Path) -> None:
    py = sys.executable
    self_script = str(Path(__file__).resolve())
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = LANE / "scratch-v3"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    ltx_inputs = tmp_dir / "ltx25_inputs_8step.safetensors"

    # --- Suite A: H3 `FL2VA + AddGuide` & `Ref2VA` (Python vs Zero-VRAM Python Bridge @ 24 GiB & 8 GiB) ---
    for mode in ["fl2va_guide", "ref2va"]:
        steps = "8" if mode == "fl2va_guide" else "4"
        ref_lat = tmp_dir / f"h3_{mode}_py_ref.safetensors"
        j24_py = out_dir / f"h3_{mode}_py_24gib.json"
        _run_if_missing(
            j24_py,
            [
                py,
                self_script,
                "h3-mode",
                "--mode",
                mode,
                "--engine",
                "python",
                "--budget-gib",
                "24",
                "--attn-mode",
                "ck_int8",
                "--steps",
                steps,
                "--save-latents",
                str(ref_lat),
                "--out-json",
                str(j24_py),
            ],
        )
        j24_rs = out_dir / f"h3_{mode}_rust_bridge_24gib.json"
        _run_if_missing(
            j24_rs,
            [
                py,
                self_script,
                "h3-mode",
                "--mode",
                mode,
                "--engine",
                "rust_bridge",
                "--budget-gib",
                "24",
                "--attn-mode",
                "ck_int8",
                "--steps",
                steps,
                "--ref-latents",
                str(ref_lat),
                "--render-png",
                str(out_dir / f"h3_{mode}_keyframes.png"),
                "--out-json",
                str(j24_rs),
            ],
        )
        for eng in ["python", "rust_bridge"]:
            j8 = out_dir / f"h3_{mode}_{eng}_8gib.json"
            _run_if_missing(
                j8,
                [
                    py,
                    self_script,
                    "h3-mode",
                    "--mode",
                    mode,
                    "--engine",
                    eng,
                    "--budget-gib",
                    "8",
                    "--attn-mode",
                    "ck_int8",
                    "--steps",
                    steps,
                    "--ref-latents",
                    str(ref_lat),
                    "--out-json",
                    str(j8),
                ],
            )

    # --- Suite B: H3 Multimodal Context Windows (`vid_t=33, aud_t=181, ctx=17, ov=8` -> 3 windows/step) ---
    win_ref = tmp_dir / "h3_win_py_ref.safetensors"
    for budget in [96, 24, 8]:
        save_args = ["--save-latents", str(win_ref)] if budget == 96 else ["--ref-latents", str(win_ref)]
        j_py = out_dir / f"h3_ctxwin_py_{budget}gib.json"
        _run_if_missing(
            j_py,
            [
                py,
                self_script,
                "h3-windows",
                "--engine",
                "python",
                "--budget-gib",
                str(budget),
                "--attn-mode",
                "ck_int8",
                "--steps",
                "8",
                *save_args,
                "--out-json",
                str(j_py),
            ],
        )
        j_br = out_dir / f"h3_ctxwin_rust_bridge_{budget}gib.json"
        _run_if_missing(
            j_br,
            [
                py,
                self_script,
                "h3-windows",
                "--engine",
                "rust_bridge",
                "--budget-gib",
                str(budget),
                "--attn-mode",
                "ck_int8",
                "--steps",
                "8",
                "--ref-latents",
                str(win_ref),
                "--out-json",
                str(j_br),
            ],
        )
        j_cli = out_dir / f"h3_ctxwin_rust_cli_{budget}gib.json"
        _run_if_missing(
            j_cli,
            [
                str(CLI_BIN),
                "bench-worker",
                "--budget-gib",
                str(budget),
                "--dit-variant",
                "pruned_int8",
                "--use-lora",
                "--steps",
                "8",
                "--vid-t",
                "33",
                "--lat-h",
                "30",
                "--lat-w",
                "52",
                "--aud-t",
                "181",
                "--attn-mode",
                "ck_int8",
                "--context-length",
                "17",
                "--context-overlap",
                "8",
                "--skip-vae",
                "--golden-noise-path",
                str(H3_GOLDEN),
                "--out-json",
                str(j_cli),
            ],
        )

    # --- Suite C: LTX-2.5 22B Joint Audio-Video DiT Across 96 GiB, 24 GiB, 8 GiB ---
    for budget in [96, 24, 8]:
        for attn_py, attn_rs in [("sdpa", "flash"), ("ck_int8", "ck_int8")]:
            py_json = out_dir / f"ltx2_py_{budget}gib_{attn_py}.json"
            if not py_json.exists():
                _run_subproc(
                    [
                        py,
                        self_script,
                        "ltx2-py",
                        "--engine",
                        "python",
                        "--budget-gib",
                        str(budget),
                        "--attn-mode",
                        attn_py,
                        "--inputs-path",
                        str(ltx_inputs),
                        "--out-json",
                        str(py_json),
                    ]
                )
            rs_json = out_dir / f"ltx2_rust_cli_{budget}gib_{attn_rs}.json"
            if not rs_json.exists():
                _run_subproc(
                    [
                        str(CLI_BIN),
                        "bench-ltx2",
                        "--budget-gib",
                        str(budget),
                        "--attn-mode",
                        attn_rs,
                        "--inputs-path",
                        str(ltx_inputs),
                        "--out-json",
                        str(rs_json),
                    ]
                )

    # Also record LTX-2.5 22B Python Bridge at 24 GiB (with decoded pixel PSNR) & 8 GiB!
    _run_subproc(
        [
            py,
            self_script,
            "ltx2-py",
            "--engine",
            "rust_bridge",
            "--budget-gib",
            "24",
            "--attn-mode",
            "ck_int8",
            "--inputs-path",
            str(ltx_inputs),
            "--render-png",
            str(out_dir / "ltx25_keyframes_comparison.png"),
            "--out-json",
            str(out_dir / "ltx2_rust_bridge_24gib_ck_int8.json"),
        ]
    )
    _run_subproc(
        [
            py,
            self_script,
            "ltx2-py",
            "--engine",
            "rust_bridge",
            "--budget-gib",
            "8",
            "--attn-mode",
            "ck_int8",
            "--inputs-path",
            str(ltx_inputs),
            "--out-json",
            str(out_dir / "ltx2_rust_bridge_8gib_ck_int8.json"),
        ]
    )


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    p_hm = sub.add_parser("h3-mode")
    p_hm.add_argument("--mode", choices=["fl2va_guide", "ref2va"], required=True)
    p_hm.add_argument("--engine", choices=["python", "rust_bridge"], required=True)
    p_hm.add_argument("--budget-gib", type=float, default=24.0)
    p_hm.add_argument("--steps", type=int, default=8)
    p_hm.add_argument("--attn-mode", default="ck_int8")
    p_hm.add_argument("--save-latents", default="")
    p_hm.add_argument("--ref-latents", default="")
    p_hm.add_argument("--render-png", default="")
    p_hm.add_argument("--out-json", required=True)

    p_hw = sub.add_parser("h3-windows")
    p_hw.add_argument("--engine", choices=["python", "rust_bridge"], required=True)
    p_hw.add_argument("--budget-gib", type=float, default=24.0)
    p_hw.add_argument("--vid-t", type=int, default=33)
    p_hw.add_argument("--aud-t", type=int, default=181)
    p_hw.add_argument("--context-length", type=int, default=17)
    p_hw.add_argument("--context-overlap", type=int, default=8)
    p_hw.add_argument("--steps", type=int, default=8)
    p_hw.add_argument("--attn-mode", default="ck_int8")
    p_hw.add_argument("--save-latents", default="")
    p_hw.add_argument("--ref-latents", default="")
    p_hw.add_argument("--out-json", required=True)

    p_lp = sub.add_parser("ltx2-prep")
    p_lp.add_argument("--inputs-path", required=True)
    p_lp.add_argument("--steps", type=int, default=8)
    p_lp.add_argument("--vid-f", type=int, default=17)
    p_lp.add_argument("--vid-h", type=int, default=16)
    p_lp.add_argument("--vid-w", type=int, default=24)
    p_lp.add_argument("--aud-t", type=int, default=136)

    p_ly = sub.add_parser("ltx2-py")
    p_ly.add_argument("--engine", choices=["python", "rust_bridge"], required=True)
    p_ly.add_argument("--budget-gib", type=float, default=24.0)
    p_ly.add_argument("--attn-mode", default="ck_int8")
    p_ly.add_argument("--cache-mode", default="none")
    p_ly.add_argument("--inputs-path", required=True)
    p_ly.add_argument("--vid-f", type=int, default=17)
    p_ly.add_argument("--vid-h", type=int, default=16)
    p_ly.add_argument("--vid-w", type=int, default=24)
    p_ly.add_argument("--aud-t", type=int, default=136)
    p_ly.add_argument("--update-goldens", action="store_true")
    p_ly.add_argument("--render-png", default="")
    p_ly.add_argument("--out-json", required=True)

    p_sm = sub.add_parser("smoke")
    p_sm.add_argument("--out-dir", required=True)

    p_fs = sub.add_parser("full-sweep")
    p_fs.add_argument("--out-dir", required=True)

    args = p.parse_args()
    if args.cmd == "h3-mode":
        worker_h3_mode(args)
    elif args.cmd == "h3-windows":
        worker_h3_windows(args)
    elif args.cmd == "ltx2-prep":
        worker_ltx2_prep_goldens(args)
    elif args.cmd == "ltx2-py":
        worker_ltx2_py(args)
    elif args.cmd == "smoke":
        run_smoke(Path(args.out_dir))
    elif args.cmd == "full-sweep":
        run_full_sweep(Path(args.out_dir))


if __name__ == "__main__":
    main()
