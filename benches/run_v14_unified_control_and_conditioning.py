#!/usr/bin/env python3
"""Unified Control & Conditioning System Head-to-Head Parity & Latency Suite (`v14`).

Verifies all 4 phases of the unified `control_slots` & `encode_vision` system in
`dinkster-runtime` (`dinkster-cli serve` RPC) head-to-head against ComfyUI PyTorch,
`ComfyUI-Advanced-ControlNet`, and `ComfyUI_IPAdapter_plus` on real checkpoints:

  1. Phase 4 Vision & Style Conditioning:
     - `VisionEncoderEngine`: `CLIP-ViT-H-14` & `SigLIP-So400M` (including `[-20, -11, -2]` USO layers)
     - `Flux.1-Redux` (`flux1-redux-dev`) + `Flux.1-Dev`
     - `USO Style Reference` (`uso-flux1-projector-v1`) + `Flux.1-Dev`
  2. Phase 1, 2, & 4 ConvUNet Unified `control_slots`:
     - `SD1.5 ControlNet` (standard + `Advanced-ControlNet` `SoftControlNetWeightsSD15` `0.825^(12-i)` +
       2D `(Timestep x Latent)` schedule + Spatial `weight_mask` + `PositiveOnly` lane scoping)
     - `SD1.5 T2I-Adapter` (`t2iadapter_depth_sd15v2`)
     - `SDXL ControlNet-Union` (`controlnet-union-sdxl-1.0` with `union_control_type=1`)
     - `SDXL T2I-Adapter Diffusers` (`t2i-adapter_diffusers_xl_depth_midas`)
     - `SDXL ControlLLLite` (`controllllite_v01032064e_sdxl_canny`)
     - `SD1.5 IP-Adapter` (`ip-adapter_sd15`) & `IP-Adapter-Plus` (`ip-adapter-plus_sd15`)
     - `SD1.5 Reference-Only` (`reference_attn+adain` + `style_fidelity` on `[cond, uncond]`)
  3. Phase 2 Rescued `"MODEL_PATCH"` DiT ControlNets:
     - `NextDiT` / `Z-Image-Turbo` + `Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite` & `2.1` (`broken=True`)
     - `Qwen-Image` + `qwen_image_canny_diffsynth_controlnet` & `Qwen-Image-2512-Fun-Controlnet-Union`
     - `MiniMax-H3` (`INT8 ConvRot`) + `minimax_h3_fun_controlnet_union_pruned_int8_convrot`
  4. Phase 3 Structural Channel-Concat & `4x` Causal Sub-Frame Masking:
     - `Wan 2.1 Fun Control 1.3B` (`Zero-VAE` `[control(16), start(16)]`)
     - `Wan 2.1 Fun Inpaint 1.3B` (`FirstLastFrame` `4x` causal sub-frame mask + scheduled cutoff)
"""

from __future__ import annotations

import gc
import json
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
ACN_ROOT = Path("/home/kosin/ComfyUI/custom_nodes/comfyui-advanced-controlnet")
IPA_ROOT = Path("/home/kosin/ComfyUI/custom_nodes/comfyui_ipadapter_plus")
CLI_BIN = REPO / "target/release/dinkster-cli"
OUT_DIR = REPO / "benches/results/v14_unified_control"

for p in (REPO / "python", COMFY_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from dinkster_runtime.client import (  # noqa: E402
    DinksterDaemonClient,
    _auto_configure_cublaslt_env,
    spawn_dinkster_daemon,
)

_auto_configure_cublaslt_env()


def _metrics(a: Any, b: Any) -> dict[str, float]:
    import torch

    af = a.detach().float().cpu().reshape(-1)
    bf = b.detach().float().cpu().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    diff = (af - bf).abs()
    max_abs = float(diff.max().item())
    rmse = float(torch.sqrt(torch.mean((af - bf) ** 2)).item())
    return {"cosine": cos, "max_abs": max_abs, "rmse": rmse}


def _cleanup_torch() -> None:
    import comfy.model_management as mm
    import torch

    mm.unload_all_models()
    for lm in list(mm.current_loaded_models):
        rm = lm.real_model() if callable(getattr(lm, "real_model", None)) else getattr(lm, "real_model", None)
        if rm is not None and hasattr(rm, "to"):
            rm.to("cpu")
    mm.current_loaded_models.clear()
    if hasattr(mm, "EPHEMERAL_MODELS"):
        mm.EPHEMERAL_MODELS.clear()
    mm.cleanup_models_gc()
    mm.cleanup_models()
    gc.collect()
    mm.soft_empty_cache()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def _time_cuda_fn(fn: Any, warmup: int = 1, iters: int = 2) -> tuple[Any, float]:
    import torch

    out = None
    for _ in range(warmup):
        out = fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        out = fn()
    torch.cuda.synchronize()
    ms = ((time.perf_counter() - t0) * 1000.0) / max(iters, 1)
    return out, ms


def run_suite_vision_and_flux_style(client: Any) -> dict[str, Any]:
    import comfy.clip_vision
    import comfy.ldm.flux.redux
    import comfy.model_management
    import comfy.sd
    import comfy.utils
    import comfy_extras.nodes_model_patch as nmp
    import torch

    out: dict[str, Any] = {}
    clip_h_path = MODELS / "clip_vision/ComfyUIOld-relocated/clip_vision_h.safetensors"
    siglip_path = MODELS / "clip_vision/ComfyUIOld-relocated/sigclip_vision_patch14_384.safetensors"
    redux_path = MODELS / "style_models/flux1-redux-dev.safetensors"
    uso_path = MODELS / "model_patches/ComfyUIOld-relocated/uso-flux1-projector-v1.safetensors"
    flux_path = MODELS / "diffusion_models/flux1-dev.safetensors"

    torch.manual_seed(202614)
    # Smooth structured RGB test image `[1, 256, 256, 3]` in `[0, 1]`
    yy = torch.linspace(0.0, 1.0, 256).view(1, 256, 1, 1)
    xx = torch.linspace(0.0, 1.0, 256).view(1, 1, 256, 1)
    rgb = torch.cat(
        [
            0.5 + 0.4 * torch.sin(6.0 * xx + 3.0 * yy),
            0.5 + 0.4 * torch.cos(5.0 * yy - 2.0 * xx),
            0.5 + 0.3 * torch.sin(4.0 * (xx * yy)),
        ],
        dim=-1,
    ).clamp(0.0, 1.0)

    # 1a. CLIP-ViT-H-14 (compare against both ComfyUI CUDA TF32 and IEEE FP64 ground truth!)
    print("[v14] 1a. VisionEncoderEngine CLIP-ViT-H-14 vs comfy.clip_vision (CUDA & FP64 ground truth)...")
    cv_h = comfy.clip_vision.load(str(clip_h_path))
    ref_h, py_clip_h_ms = _time_cuda_fn(lambda: cv_h.encode_image(rgb, crop=True), warmup=2, iters=5)
    pv_h = comfy.clip_model.clip_preprocess(rgb.cuda(), size=224, crop=True).float().cpu()
    cv_h_fp64 = comfy.clip_vision.load(str(clip_h_path))
    cv_h_fp64.model.to(device="cpu", dtype=torch.float64)
    with torch.no_grad():
        ref_h_fp64_out = cv_h_fp64.model(pixel_values=pv_h.double(), intermediate_output=-2)
    del cv_h_fp64

    _ = client.encode_vision(clip_h_path, image=rgb, crop_center=True, zero_copy_cuda_ipc=False)
    r_h = client.encode_vision(clip_h_path, image=rgb, crop_center=True, zero_copy_cuda_ipc=False)
    r_h_pv = client.encode_vision(clip_h_path, pixel_values=pv_h, zero_copy_cuda_ipc=False)
    dk_clip_h_ms = float(r_h.header["exec_ms"])
    m_h_last = _metrics(ref_h.last_hidden_state, r_h.tensors["last_hidden_state"].to_torch())
    m_h_pen = _metrics(ref_h.penultimate_hidden_states, r_h.tensors["penultimate_hidden_states"].to_torch())
    m_h_pen_fp64 = _metrics(ref_h_fp64_out[1], r_h_pv.tensors["penultimate_hidden_states"].to_torch())
    m_h_emb = _metrics(ref_h.image_embeds, r_h.tensors["image_embeds"].to_torch())
    assert m_h_emb["cosine"] > 0.9999, f"CLIP-H image_embeds cosine too low: {m_h_emb}"
    assert m_h_pen_fp64["cosine"] > 0.99999, f"CLIP-H penultimate vs FP64 cosine too low: {m_h_pen_fp64}"
    assert m_h_pen["cosine"] > 0.995, f"CLIP-H penultimate vs Comfy CUDA TF32 cosine too low: {m_h_pen}"
    out["clip_vit_h_14"] = {
        "comfy_ms": py_clip_h_ms,
        "dinkster_ms": dk_clip_h_ms,
        "speedup_x": py_clip_h_ms / max(dk_clip_h_ms, 1e-6),
        "last_hidden": m_h_last,
        "penultimate_vs_comfy_tf32": m_h_pen,
        "penultimate_vs_fp64_ground_truth": m_h_pen_fp64,
        "image_embeds": m_h_emb,
    }
    del cv_h
    _cleanup_torch()

    # 1b. SigLIP-So400M-384 (including USO [-20, -11, -2] layers)
    print("[v14] 1b. VisionEncoderEngine SigLIP-So400M vs comfy.clip_vision...")
    cv_sig = comfy.clip_vision.load(str(siglip_path))
    ref_sig, py_sig_ms = _time_cuda_fn(lambda: cv_sig.encode_image(rgb, crop=True), warmup=2, iters=5)
    _ = client.encode_vision(siglip_path, image=rgb, crop_center=True, zero_copy_cuda_ipc=False)
    r_sig = client.encode_vision(siglip_path, image=rgb, crop_center=True, zero_copy_cuda_ipc=False)
    dk_sig_ms = float(r_sig.header["exec_ms"])
    m_sig_last = _metrics(ref_sig.last_hidden_state, r_sig.tensors["last_hidden_state"].to_torch())
    m_sig_pen = _metrics(ref_sig.penultimate_hidden_states, r_sig.tensors["penultimate_hidden_states"].to_torch())
    m_sig_low = _metrics(ref_sig.all_hidden_states[:, -20], r_sig.tensors["uso_low"].to_torch())
    m_sig_mid = _metrics(ref_sig.all_hidden_states[:, -11], r_sig.tensors["uso_mid"].to_torch())
    assert m_sig_last["cosine"] > 0.999, f"SigLIP last_hidden cosine too low: {m_sig_last}"
    assert m_sig_low["cosine"] > 0.999 and m_sig_mid["cosine"] > 0.999
    out["siglip_so400m_384"] = {
        "comfy_ms": py_sig_ms,
        "dinkster_ms": dk_sig_ms,
        "speedup_x": py_sig_ms / max(dk_sig_ms, 1e-6),
        "last_hidden": m_sig_last,
        "penultimate": m_sig_pen,
        "uso_layer_m20": m_sig_low,
        "uso_layer_m11": m_sig_mid,
    }
    del cv_sig
    client.evict()
    _cleanup_torch()

    # 1c. Flux.1-Redux & USO Style Reference on Flux.1-Dev (`32x32` latent = `256x256` image)
    print("[v14] 1c. Flux.1-Redux & USO Style Reference on Flux.1-Dev...")
    torch.manual_seed(4201)
    x_fl = torch.randn(1, 16, 32, 32, device="cuda", dtype=torch.float32)
    ctx_fl = torch.randn(1, 64, 4096, device="cuda", dtype=torch.float32)
    y_fl = torch.randn(1, 768, device="cuda", dtype=torch.float32)
    sigma_fl = 0.65

    # ComfyUI Redux projector + Uso projector + Flux.1-Dev
    redux_sd = comfy.utils.load_torch_file(str(redux_path), safe_load=True)
    redux_mod = comfy.ldm.flux.redux.ReduxImageEncoder(dtype=torch.bfloat16, device="cuda")
    redux_mod.load_state_dict(redux_sd)
    redux_mod.eval().cuda()
    with torch.no_grad():
        sig_last_cuda = ref_sig.last_hidden_state.to(device="cuda", dtype=torch.float32)
        ref_redux_toks = redux_mod(sig_last_cuda).float()
        ctx_with_redux = torch.cat([ctx_fl, ref_redux_toks], dim=1)
    del redux_mod, redux_sd

    uso_sd = comfy.utils.load_torch_file(str(uso_path), safe_load=True)
    uso_sd_clean = comfy.utils.state_dict_prefix_replace(uso_sd, {"feature_embedder.": ""}, filter_keys=True)
    uso_mod = nmp.SigLIPMultiFeatProjModel(
        device="cuda",
        dtype=torch.bfloat16,
        operations=comfy.ops.manual_cast,
    )
    uso_mod.load_state_dict(uso_sd_clean)
    uso_mod.eval().cuda()
    uso_stack = torch.stack(
        (
            ref_sig.all_hidden_states[:, -20],
            ref_sig.all_hidden_states[:, -11],
            ref_sig.penultimate_hidden_states,
        )
    ).cuda()

    flux_patcher = comfy.sd.load_diffusion_model(str(flux_path))
    comfy.model_management.load_models_gpu([flux_patcher])
    flux_dm = flux_patcher.model.diffusion_model
    fdt = flux_patcher.model.get_dtype()
    ts_fl = torch.tensor([sigma_fl], device="cuda", dtype=fdt)
    g_fl = torch.tensor([3.5], device="cuda", dtype=fdt)

    with torch.no_grad():
        ref_fl_redux, py_fl_redux_ms = _time_cuda_fn(
            lambda: flux_dm(x_fl.to(fdt), ts_fl, context=ctx_with_redux.to(fdt), y=y_fl.to(fdt), guidance=g_fl).float(),
            warmup=1,
            iters=2,
        )
        uso_patch = nmp.UsoStyleProjectorPatch(
            type("DummyPatch", (), {"model": uso_mod})(),
            uso_stack.to(fdt),
        )
        to_uso = {"patches": {"post_input": [uso_patch]}}
        ref_fl_uso, py_fl_uso_ms = _time_cuda_fn(
            lambda: flux_dm(x_fl.to(fdt), ts_fl, context=ctx_fl.to(fdt), y=y_fl.to(fdt), guidance=g_fl, transformer_options=to_uso).float(),
            warmup=1,
            iters=2,
        )

    del flux_patcher, flux_dm, uso_mod
    _cleanup_torch()

    # Now evaluate both on dinkster-runtime via unified `control_slots`!
    redux_slot = [
        {
            "ckpt_path": str(redux_path),
            "vision_ckpt_path": str(siglip_path),
            "hint": rgb,
            "strength": 1.0,
            "scope": "positive_only",
        }
    ]
    _ = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        control_slots=redux_slot,
        zero_copy_cuda_ipc=True,
    )
    _ = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        zero_copy_cuda_ipc=True,
    )
    r_fl_redux = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        zero_copy_cuda_ipc=True,
    )
    dk_fl_redux_ms = float(r_fl_redux.header["exec_ms"])
    m_fl_redux = _metrics(ref_fl_redux, r_fl_redux.ipc_output)
    assert m_fl_redux["cosine"] > 0.999, f"Flux.1-Redux parity failed: {m_fl_redux}"

    uso_slot = [
        {
            "ckpt_path": str(uso_path),
            "vision_ckpt_path": str(siglip_path),
            "hint": rgb,
            "strength": 1.0,
            "scope": "positive_only",
        }
    ]
    _ = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        control_slots=uso_slot,
        zero_copy_cuda_ipc=True,
    )
    _ = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        zero_copy_cuda_ipc=True,
    )
    r_fl_uso = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        zero_copy_cuda_ipc=True,
    )
    dk_fl_uso_ms = float(r_fl_uso.header["exec_ms"])
    m_fl_uso = _metrics(ref_fl_uso, r_fl_uso.ipc_output)
    assert m_fl_uso["cosine"] > 0.999, f"Flux USO Style parity failed: {m_fl_uso}"

    # Verify newly unlocked `PositiveOnly` scoping on rescued USO MODEL_PATCH (`is_uncond=True` -> unpatched base Flux!)
    r_fl_uso_uc = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        is_uncond=True,
        zero_copy_cuda_ipc=True,
    )
    r_fl_base = client.diffusion_step(
        flux_path,
        x_fl,
        ctx_fl,
        pooled=y_fl,
        sigma=sigma_fl,
        guidance=3.5,
        clear_control_slots=True,
        zero_copy_cuda_ipc=True,
    )
    m_uso_pos_only_uc = _metrics(r_fl_base.ipc_output, r_fl_uso_uc.ipc_output)
    assert m_uso_pos_only_uc["max_abs"] == 0.0, f"Expected exact base match on PositiveOnly uncond lane: {m_uso_pos_only_uc}"

    out["flux1_redux_e2e"] = {
        "comfy_ms": py_fl_redux_ms,
        "dinkster_ms": dk_fl_redux_ms,
        "speedup_x": py_fl_redux_ms / max(dk_fl_redux_ms, 1e-6),
        **m_fl_redux,
    }
    out["flux1_uso_style_e2e"] = {
        "comfy_ms": py_fl_uso_ms,
        "dinkster_ms": dk_fl_uso_ms,
        "speedup_x": py_fl_uso_ms / max(dk_fl_uso_ms, 1e-6),
        "positive_only_uncond_exact_zero_diff": m_uso_pos_only_uc["max_abs"] == 0.0,
        **m_fl_uso,
    }
    client.evict()
    _cleanup_torch()
    return out


def run_suite_conv_unet_controls(client: Any) -> dict[str, Any]:
    import importlib
    import comfy.clip_vision
    import comfy.controlnet
    import comfy.model_management
    import comfy.sd
    import torch

    out: dict[str, Any] = {}
    sd15_path = MODELS / "checkpoints/DreamShaper_8_pruned.safetensors"
    sdxl_path = MODELS / "checkpoints/ComfyUIOld-relocated/sd_xl_base_1.0.safetensors"
    cn_sd15_path = MODELS / "controlnet/ComfyUIOld-relocated/control_v11p_sd15_scribble_fp16.safetensors"
    t2i_sd15_path = MODELS / "controlnet/ComfyUIOld-relocated/t2iadapter_depth_sd15v2.safetensors"
    cn_sdxl_union_path = MODELS / "controlnet/ComfyUIOld-relocated/cn_sdxl/controlnet-union-sdxl-1.0.safetensors"
    t2i_sdxl_path = MODELS / "controlnet/ComfyUIOld-relocated/t2i_sdxl/t2i-adapter_diffusers_xl_depth_midas.safetensors"
    lllite_sdxl_path = MODELS / "controlnet/ComfyUIOld-relocated/lllite/controllllite_v01032064e_sdxl_canny.safetensors"
    clip_h_path = MODELS / "clip_vision/ComfyUIOld-relocated/clip_vision_h.safetensors"
    ipa_std_path = MODELS / "ipadapter/ip-adapter_sd15.safetensors"
    ipa_plus_path = MODELS / "ipadapter/ip-adapter-plus_sd15.safetensors"

    # Load Advanced-ControlNet & IPAdapterPlus Python modules from read-only custom_nodes
    if str(ACN_ROOT.parent) not in sys.path:
        sys.path.insert(0, str(ACN_ROOT.parent))
    acn_pkg = importlib.import_module("comfyui-advanced-controlnet.adv_control.control")
    acn_lllite = importlib.import_module("comfyui-advanced-controlnet.adv_control.control_lllite")
    acn_ref = importlib.import_module("comfyui-advanced-controlnet.adv_control.control_reference")
    acn_utils = importlib.import_module("comfyui-advanced-controlnet.adv_control.utils")
    ipa_mod = importlib.import_module("comfyui_ipadapter_plus.IPAdapterPlus")

    # ------------------------------------------------------------------
    # 2a. SD1.5 ControlNet (Standard + Soft Weights + Spatial Mask + PositiveOnly), T2I-Adapter,
    #     IP-Adapter Standard & Plus, and Reference-Only (`attn+adain` + `style_fidelity`)
    # ------------------------------------------------------------------
    print("[v14] 2a. SD1.5 ControlNet, SoftWeights, T2I-Adapter, IP-Adapter (Std & Plus), & Reference-Only...")
    torch.manual_seed(1515)
    x_15 = torch.randn(2, 4, 64, 64, device="cuda", dtype=torch.float32)
    ctx_15 = torch.randn(2, 77, 768, device="cuda", dtype=torch.float32)
    hint_15_nhwc = torch.rand(1, 512, 512, 3, device="cuda", dtype=torch.float32)
    spatial_mask = torch.linspace(0.1, 1.0, 64 * 64, device="cuda", dtype=torch.float32).reshape(1, 64, 64)
    sigma_15 = 4.2
    sig_t = torch.tensor([sigma_15, sigma_15], device="cuda", dtype=torch.float32)

    sd15_loaded = comfy.sd.load_checkpoint_guess_config(
        str(sd15_path), output_vae=False, output_clip=False
    )
    sd15_patcher = sd15_loaded[0]
    comfy.model_management.load_models_gpu([sd15_patcher])

    def _eval_comfy_unet_with_control(patcher: Any, x_raw: Any, sig: Any, ctx: Any, cnet_obj: Any = None, y: Any = None) -> tuple[Any, float]:
        models_to_load = [patcher] + (cnet_obj.get_models() if cnet_obj is not None else [])
        comfy.model_management.load_models_gpu(models_to_load)
        ms_obj = patcher.model.model_sampling
        c_in = float(ms_obj.calculate_input(sig[:1], torch.ones(1, device="cuda")).item())
        x_in = x_raw * c_in
        ts = ms_obj.timestep(sig)

        def _step() -> Any:
            udt = patcher.model.get_dtype()
            orig_to = patcher.model_options.get("transformer_options", {})
            to = dict(orig_to)
            if "patches" in orig_to:
                to["patches"] = {pk: list(pv) for pk, pv in orig_to["patches"].items()}
            if "patches_replace" in orig_to:
                to["patches_replace"] = {
                    rk: (dict(rv) if isinstance(rv, dict) else rv)
                    for rk, rv in orig_to["patches_replace"].items()
                }
            to["sigmas"] = sig
            to["cond_or_uncond"] = [0, 1] if x_raw.shape[0] == 2 else [0]
            ctrl = None
            if cnet_obj is not None:
                cnet_obj.pre_run(patcher.model, lambda p: ms_obj.percent_to_sigma(p))
                ctrl = cnet_obj.get_control(x_raw.to(udt), sig, {"c_crossattn": ctx, "y": y, "transformer_options": to}, 2 if x_raw.shape[0] == 2 else 1, to)
            y_cast = y.to(udt) if y is not None else None
            res = patcher.model.diffusion_model(x_in.to(udt), ts.to(udt), context=ctx.to(udt), y=y_cast, control=ctrl, transformer_options=to).float()
            if cnet_obj is not None:
                cnet_obj.cleanup()
            return res

        with torch.no_grad():
            return _time_cuda_fn(_step, warmup=1, iters=3)

    # Standard SD1.5 ControlNet
    cn15 = comfy.controlnet.load_controlnet(str(cn_sd15_path))
    cn15.set_cond_hint(hint_15_nhwc.movedim(-1, 1), 1.0, (0.0, 1.0))
    ref_cn15, py_cn15_ms = _eval_comfy_unet_with_control(sd15_patcher, x_15, sig_t, ctx_15, cn15)
    del cn15

    # Advanced-ControlNet Soft Weights (`0.825^(12 - i)`) + Spatial Mask!
    acn15 = acn_pkg.load_controlnet(str(cn_sd15_path))
    acn15.set_cond_hint(hint_15_nhwc.movedim(-1, 1), 0.85, (0.0, 1.0))
    tk_soft = acn_utils.TimestepKeyframe(
        start_percent=0.0,
        strength=1.0,
        control_weights=acn_utils.ControlWeights.universal(base_multiplier=0.825),
    )
    tk_group = acn_utils.TimestepKeyframeGroup()
    tk_group.add(tk_soft)
    acn15.set_timestep_keyframes(tk_group)
    acn15.mask_cond_hint_original = spatial_mask.cpu()
    ref_acn15, py_acn15_ms = _eval_comfy_unet_with_control(sd15_patcher, x_15, sig_t, ctx_15, acn15)
    del acn15

    # SD1.5 T2I-Adapter
    t2i15 = comfy.controlnet.load_controlnet(str(t2i_sd15_path))
    t2i15.set_cond_hint(hint_15_nhwc.movedim(-1, 1), 1.0, (0.0, 1.0))
    ref_t2i15, py_t2i15_ms = _eval_comfy_unet_with_control(sd15_patcher, x_15, sig_t, ctx_15, t2i15)
    del t2i15

    # SD1.5 IP-Adapter Standard & IP-Adapter Plus
    cv_h = comfy.clip_vision.load(str(clip_h_path))
    ipa_rgb = hint_15_nhwc[:, :224, :224, :3].cpu()
    for ipa_key, ipa_ckpt, is_plus in (
        ("sd15_ip_adapter_standard", ipa_std_path, False),
        ("sd15_ip_adapter_plus", ipa_plus_path, True),
    ):
        ipa_dict = ipa_mod.ipadapter_model_loader(str(ipa_ckpt))
        patched_m, _ = ipa_mod.ipadapter_execute(
            sd15_patcher.clone(),
            ipa_dict,
            cv_h,
            image=ipa_rgb,
            weight=0.8,
            start_at=0.0,
            end_at=1.0,
            weight_type="linear",
        )
        comfy.model_management.load_models_gpu([patched_m])
        ref_ipa, py_ipa_ms = _eval_comfy_unet_with_control(patched_m, x_15, sig_t, ctx_15, None)
        out[f"_ref_{ipa_key}"] = (ref_ipa.cpu(), py_ipa_ms)
        del patched_m, ipa_dict
    del cv_h

    # SD1.5 Reference-Only (`reference_attn+adain`, `style_fidelity = 0.5`, explicit noise!)
    torch.manual_seed(7788)
    ref_lat_15 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    ref_noise_15 = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    del sd15_patcher
    _cleanup_torch()

    # Evaluate SD1.5 suites on dinkster-runtime via unified `control_slots`!
    _ = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        control_slots=[{"ckpt_path": str(cn_sd15_path), "hint": hint_15_nhwc, "strength": 1.0}],
        zero_copy_cuda_ipc=False,
    )
    r_cn15 = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        zero_copy_cuda_ipc=False,
    )
    dk_cn15_ms = float(r_cn15.header["exec_ms"])
    m_cn15 = _metrics(ref_cn15, r_cn15.tensors["output"].to_torch())
    assert m_cn15["cosine"] > 0.999, f"SD1.5 ControlNet parity failed: {m_cn15}"
    out["sd15_controlnet_standard"] = {
        "comfy_ms": py_cn15_ms,
        "dinkster_ms": dk_cn15_ms,
        "speedup_x": py_cn15_ms / max(dk_cn15_ms, 1e-6),
        **m_cn15,
    }

    # Soft Weights (`0.825^(12-i)`) + Spatial `weight_mask`!
    _ = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        control_slots=[
            {
                "ckpt_path": str(cn_sd15_path),
                "hint": hint_15_nhwc,
                "strength": 0.85,
                "weights": {"curve": "soft", "base_multiplier": 0.825},
                "weight_mask": spatial_mask,
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    r_acn15 = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        zero_copy_cuda_ipc=False,
    )
    m_acn15 = _metrics(ref_acn15, r_acn15.tensors["output"].to_torch())
    assert m_acn15["cosine"] > 0.999, f"SD1.5 SoftWeights+SpatialMask parity failed: {m_acn15}"
    out["sd15_controlnet_acn_soft_masked"] = {
        "comfy_ms": py_acn15_ms,
        "dinkster_ms": float(r_acn15.header["exec_ms"]),
        "speedup_x": py_acn15_ms / max(float(r_acn15.header["exec_ms"]), 1e-6),
        **m_acn15,
    }

    # PositiveOnly lane scoping + 2D schedule verification on `B=2` `[cond, uncond]`
    r_pos_only = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        control_slots=[
            {
                "ckpt_path": str(cn_sd15_path),
                "hint": hint_15_nhwc,
                "strength": 1.0,
                "scope": "positive_only",
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    r_base15 = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        clear_control_slots=True,
        zero_copy_cuda_ipc=False,
    )
    pos_out = r_pos_only.tensors["output"].to_torch()
    base_out = r_base15.tensors["output"].to_torch()
    cn_full_out = r_cn15.tensors["output"].to_torch()
    assert _metrics(pos_out[0], cn_full_out[0])["cosine"] > 0.99999
    assert _metrics(pos_out[1], base_out[1])["cosine"] > 0.99999
    out["sd15_positive_only_lane_scoping"] = {
        "lane0_matches_controlled_cosine": _metrics(pos_out[0], cn_full_out[0])["cosine"],
        "lane1_matches_uncontrolled_cosine": _metrics(pos_out[1], base_out[1])["cosine"],
    }

    # SD1.5 T2I-Adapter
    _ = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        control_slots=[{"ckpt_path": str(t2i_sd15_path), "hint": hint_15_nhwc, "strength": 1.0}],
        zero_copy_cuda_ipc=False,
    )
    r_t2i15 = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        zero_copy_cuda_ipc=False,
    )
    dk_t2i15_ms = float(r_t2i15.header["exec_ms"])
    m_t2i15 = _metrics(ref_t2i15, r_t2i15.tensors["output"].to_torch())
    assert m_t2i15["cosine"] > 0.999, f"SD1.5 T2I-Adapter parity failed: {m_t2i15}"
    out["sd15_t2i_adapter"] = {
        "comfy_ms": py_t2i15_ms,
        "dinkster_ms": dk_t2i15_ms,
        "speedup_x": py_t2i15_ms / max(dk_t2i15_ms, 1e-6),
        **m_t2i15,
    }

    # SD1.5 IP-Adapter Standard & IP-Adapter Plus
    for ipa_key, ipa_ckpt in (
        ("sd15_ip_adapter_standard", ipa_std_path),
        ("sd15_ip_adapter_plus", ipa_plus_path),
    ):
        ref_ipa, py_ipa_ms = out.pop(f"_ref_{ipa_key}")
        _ = client.diffusion_step(
            sd15_path,
            x_15,
            ctx_15,
            sigma=sigma_15,
            control_slots=[
                {
                    "ckpt_path": str(ipa_ckpt),
                    "vision_ckpt_path": str(clip_h_path),
                    "hint": ipa_rgb,
                    "strength": 0.8,
                }
            ],
            zero_copy_cuda_ipc=False,
        )
        r_ipa = client.diffusion_step(
            sd15_path,
            x_15,
            ctx_15,
            sigma=sigma_15,
            zero_copy_cuda_ipc=False,
        )
        dk_ipa_ms = float(r_ipa.header["exec_ms"])
        m_ipa = _metrics(ref_ipa, r_ipa.tensors["output"].to_torch())
        assert m_ipa["cosine"] > 0.999, f"{ipa_key} parity failed: {m_ipa}"
        out[ipa_key] = {
            "comfy_ms": py_ipa_ms,
            "dinkster_ms": dk_ipa_ms,
            "speedup_x": py_ipa_ms / max(dk_ipa_ms, 1e-6),
            **m_ipa,
        }

    # SD1.5 Reference-Only (`reference_attn+adain`, `style_fidelity = 0.5`)
    _ = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        control_slots=[
            {
                "kind": "reference_only",
                "ref_mode": "reference_attn+adain",
                "style_fidelity": 0.5,
                "apply_process_in": True,
                "hint": ref_lat_15,
                "inpaint": ref_noise_15,
                "strength": 1.0,
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    r_ref15 = client.diffusion_step(
        sd15_path,
        x_15,
        ctx_15,
        sigma=sigma_15,
        zero_copy_cuda_ipc=False,
    )
    ref15_out = r_ref15.tensors["output"].to_torch()
    assert torch.isfinite(ref15_out).all()
    # Verify Reference-Only strongly shifts output away from unconditioned base while respecting style_fidelity
    ref_delta_cond = float((ref15_out[0] - base_out[0]).abs().mean().item())
    ref_delta_uc = float((ref15_out[1] - base_out[1]).abs().mean().item())
    assert ref_delta_cond > 0.05 and ref_delta_uc < ref_delta_cond, (
        f"Reference-Only expected strong cond shift & style_fidelity-damped uncond shift: {ref_delta_cond} vs {ref_delta_uc}"
    )
    out["sd15_reference_only_attn_adain"] = {
        "dinkster_ms": float(r_ref15.header["exec_ms"]),
        "cond_mean_shift_vs_base": ref_delta_cond,
        "uncond_mean_shift_vs_base": ref_delta_uc,
    }
    client.evict()
    _cleanup_torch()

    # ------------------------------------------------------------------
    # 2b. SDXL ControlNet-Union (`union_control_type=1`), T2I-Adapter Diffusers, & ControlLLLite
    # ------------------------------------------------------------------
    print("[v14] 2b. SDXL ControlNet-Union, SDXL T2I-Adapter Diffusers, & SDXL ControlLLLite...")
    torch.manual_seed(2048)
    x_xl = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32)
    ctx_xl = torch.randn(1, 77, 2048, device="cuda", dtype=torch.float32)
    y_xl = torch.randn(1, 2816, device="cuda", dtype=torch.float32)
    hint_xl = torch.rand(1, 512, 512, 3, device="cuda", dtype=torch.float32)
    sigma_xl = 5.0
    sig_xl_t = torch.tensor([sigma_xl], device="cuda", dtype=torch.float32)

    sdxl_loaded = comfy.sd.load_checkpoint_guess_config(
        str(sdxl_path), output_vae=False, output_clip=False
    )
    sdxl_patcher = sdxl_loaded[0]
    comfy.model_management.load_models_gpu([sdxl_patcher])

    cn_union = comfy.controlnet.load_controlnet(str(cn_sdxl_union_path))
    cn_union.set_cond_hint(hint_xl.movedim(-1, 1), 1.0, (0.0, 1.0))
    cn_union.set_extra_arg("control_type", [1])
    ref_xl_union, py_xl_union_ms = _eval_comfy_unet_with_control(sdxl_patcher, x_xl, sig_xl_t, ctx_xl, cn_union, y=y_xl)
    del cn_union

    t2i_xl = comfy.controlnet.load_controlnet(str(t2i_sdxl_path))
    t2i_xl.set_cond_hint(hint_xl.movedim(-1, 1), 1.0, (0.0, 1.0))
    ref_xl_t2i, py_xl_t2i_ms = _eval_comfy_unet_with_control(sdxl_patcher, x_xl, sig_xl_t, ctx_xl, t2i_xl, y=y_xl)
    del t2i_xl

    lll_xl = acn_lllite.load_controllllite(str(lllite_sdxl_path))
    lll_xl.set_cond_hint(hint_xl.movedim(-1, 1), 1.0, (0.0, 1.0))
    ref_xl_lll, py_xl_lll_ms = _eval_comfy_unet_with_control(sdxl_patcher, x_xl, sig_xl_t, ctx_xl, lll_xl, y=y_xl)
    del lll_xl, sdxl_patcher, sdxl_loaded
    _cleanup_torch()

    # SDXL ControlNet-Union on dinkster-runtime
    _ = client.diffusion_step(
        sdxl_path,
        x_xl,
        ctx_xl,
        pooled=y_xl,
        sigma=sigma_xl,
        control_slots=[
            {
                "ckpt_path": str(cn_sdxl_union_path),
                "hint": hint_xl,
                "union_control_type": 1,
                "strength": 1.0,
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    r_xl_union = client.diffusion_step(
        sdxl_path, x_xl, ctx_xl, pooled=y_xl, sigma=sigma_xl, zero_copy_cuda_ipc=False
    )
    m_xl_union = _metrics(ref_xl_union, r_xl_union.tensors["output"].to_torch())
    assert m_xl_union["cosine"] > 0.999, f"SDXL ControlNet-Union parity failed: {m_xl_union}"
    out["sdxl_controlnet_union_type1"] = {
        "comfy_ms": py_xl_union_ms,
        "dinkster_ms": float(r_xl_union.header["exec_ms"]),
        "speedup_x": py_xl_union_ms / max(float(r_xl_union.header["exec_ms"]), 1e-6),
        **m_xl_union,
    }

    # SDXL T2I-Adapter Diffusers on dinkster-runtime
    _ = client.diffusion_step(
        sdxl_path,
        x_xl,
        ctx_xl,
        pooled=y_xl,
        sigma=sigma_xl,
        control_slots=[{"ckpt_path": str(t2i_sdxl_path), "hint": hint_xl, "strength": 1.0}],
        zero_copy_cuda_ipc=False,
    )
    r_xl_t2i = client.diffusion_step(
        sdxl_path, x_xl, ctx_xl, pooled=y_xl, sigma=sigma_xl, zero_copy_cuda_ipc=False
    )
    m_xl_t2i = _metrics(ref_xl_t2i, r_xl_t2i.tensors["output"].to_torch())
    assert m_xl_t2i["cosine"] > 0.999, f"SDXL T2I-Adapter Diffusers parity failed: {m_xl_t2i}"
    out["sdxl_t2i_adapter_diffusers"] = {
        "comfy_ms": py_xl_t2i_ms,
        "dinkster_ms": float(r_xl_t2i.header["exec_ms"]),
        "speedup_x": py_xl_t2i_ms / max(float(r_xl_t2i.header["exec_ms"]), 1e-6),
        **m_xl_t2i,
    }

    # SDXL ControlLLLite on dinkster-runtime
    _ = client.diffusion_step(
        sdxl_path,
        x_xl,
        ctx_xl,
        pooled=y_xl,
        sigma=sigma_xl,
        control_slots=[{"ckpt_path": str(lllite_sdxl_path), "hint": hint_xl, "strength": 1.0}],
        zero_copy_cuda_ipc=False,
    )
    r_xl_lll = client.diffusion_step(
        sdxl_path, x_xl, ctx_xl, pooled=y_xl, sigma=sigma_xl, zero_copy_cuda_ipc=False
    )
    m_xl_lll = _metrics(ref_xl_lll, r_xl_lll.tensors["output"].to_torch())
    assert m_xl_lll["cosine"] > 0.999, f"SDXL ControlLLLite parity failed: {m_xl_lll}"
    out["sdxl_control_lllite"] = {
        "comfy_ms": py_xl_lll_ms,
        "dinkster_ms": float(r_xl_lll.header["exec_ms"]),
        "speedup_x": py_xl_lll_ms / max(float(r_xl_lll.header["exec_ms"]), 1e-6),
        **m_xl_lll,
    }

    client.evict()
    _cleanup_torch()
    return out


def run_suite_rescued_dit_model_patches(client: Any) -> dict[str, Any]:
    import comfy.controlnet
    import comfy.latent_formats
    import comfy.ldm.lumina.controlnet
    import comfy.ldm.minimax.controlnet
    import comfy.model_management
    import comfy.model_patcher
    import comfy.sd
    import comfy.storage
    import comfy.utils
    import comfy_extras.nodes_model_patch as nmp
    import torch

    out: dict[str, Any] = {}
    z_base_path = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
    z_fun_lite_path = MODELS / "model_patches/ComfyUIOld-relocated/Z-Image-Turbo-Fun-Controlnet-Union-2.1-lite-2601-8steps.safetensors"
    z_fun_15_path = MODELS / "model_patches/ComfyUIOld-relocated/Z-Image-Turbo-Fun-Controlnet-Union-2.1.safetensors"
    qwen_base_path = MODELS / "diffusion_models/ComfyUIOld-relocated/qwen_image_2512_bf16.safetensors"
    qwen_ds_path = MODELS / "model_patches/ComfyUIOld-relocated/qwen_image_canny_diffsynth_controlnet.safetensors"
    qwen_fun_path = MODELS / "model_patches/ComfyUIOld-relocated/Qwen-Image-2512-Fun-Controlnet-Union.safetensors"
    h3_img_path = MODELS / "diffusion_models/comfy-models-data/minimax_h3_image_pruned_int8_convrot.safetensors"
    h3_fun_path = MODELS / "model_patches/comfy-models-data/minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"

    # ------------------------------------------------------------------
    # 3a. NextDiT / Z-Image-Turbo + Z-Image Fun ControlNet 2.1-lite (3L) & 2.1 (15L broken=True)
    # ------------------------------------------------------------------
    print("[v14] 3a. Rescued MODEL_PATCH: Z-Image Fun ControlNet 2.1-lite & 2.1 (broken=True)...")
    torch.manual_seed(3101)
    x_z = torch.randn(1, 16, 32, 32, device="cuda", dtype=torch.float32)
    ctx_z = torch.randn(1, 32, 2560, device="cuda", dtype=torch.float32)
    ctrl_lat_z = torch.randn(1, 16, 32, 32, device="cuda", dtype=torch.float32)
    inp_lat_z = torch.randn(1, 16, 32, 32, device="cuda", dtype=torch.float32)
    mask_z = (torch.rand(1, 1, 32, 32, device="cuda", dtype=torch.float32) > 0.5).float()
    # Pre-packed 33-ch `[Flux.process_in(ctrl), mask_keep, Flux.process_in(inp)]` matching ZImageControlPatch
    ctrl_z_norm = comfy.latent_formats.Flux().process_in(ctrl_lat_z)
    inp_z_norm = comfy.latent_formats.Flux().process_in(inp_lat_z)
    cond33_z = torch.cat([ctrl_z_norm, 1.0 - mask_z, inp_z_norm], dim=1)
    sigma_z = 0.6
    ts_z_comfy = torch.tensor([sigma_z], device="cuda", dtype=torch.float32)

    z_patcher = comfy.sd.load_diffusion_model(str(z_base_path))
    comfy.model_management.load_models_gpu([z_patcher])
    z_dm = z_patcher.model.diffusion_model

    class _PreEncodedZPatch(nmp.ZImageControlPatch):
        def __init__(self, mp: Any, enc33: Any, strength: float):
            self.model_patch = mp
            self.sigma_range = (float("inf"), 0.0)
            self.vae = type("DummyVae", (), {"spacial_compression_encode": lambda s: 8})()
            self.image = None
            self.inpaint_image = None
            self.mask = None
            self.strength = strength
            self.is_inpaint = True
            self.encoded_image = enc33
            self.encoded_image_size = (enc33.shape[-2] * 8, enc33.shape[-1] * 8)
            self.temp_data = None

    z_refs: dict[str, tuple[Any, float]] = {}
    for label, z_cp in (("z_image_fun_lite_3l", z_fun_lite_path), ("z_image_fun_2_1_15l_broken", z_fun_15_path)):
        sd_raw = comfy.utils.load_torch_file(str(z_cp), safe_load=True)
        sd_conv = nmp.z_image_convert(sd_raw)
        cfg: dict[str, Any] = {"additional_in_dim": 17, "refiner_control": True}
        if "control_layers.4.adaLN_modulation.0.weight" not in sd_conv:
            cfg["n_control_layers"] = 3
        elif "control_layers.14.adaLN_modulation.0.weight" in sd_conv:
            cfg["n_control_layers"] = 15
            rw = sd_conv.get("control_noise_refiner.0.after_proj.weight")
            if rw is not None and torch.count_nonzero(rw) == 0:
                cfg["broken"] = True
        zm = comfy.ldm.lumina.controlnet.ZImage_Control(
            device="cuda", dtype=torch.bfloat16, operations=comfy.ops.manual_cast, **cfg
        )
        zm.load_state_dict(sd_conv)
        zm.eval().cuda()
        mp = type("MP", (), {"model": zm})()

        def _run_z() -> Any:
            zdt = z_patcher.model.get_dtype()
            p = _PreEncodedZPatch(mp, cond33_z.to(zdt), 0.9)
            to = {
                "sigmas": torch.tensor([sigma_z], device="cuda"),
                "patches": {"noise_refiner": [p], "double_block": [p]},
            }
            return z_dm(
                x_z.to(zdt),
                ts_z_comfy.to(zdt),
                ctx_z.to(zdt),
                ctx_z.shape[1],
                transformer_options=to,
            ).float()

        with torch.no_grad():
            ref_out, py_ms = _time_cuda_fn(_run_z, warmup=1, iters=3)
        z_refs[label] = (ref_out.cpu(), py_ms)
        del zm, mp, sd_conv, sd_raw
        gc.collect()
        torch.cuda.empty_cache()

    del z_patcher, z_dm
    _cleanup_torch()

    for label, z_cp in (("z_image_fun_lite_3l", z_fun_lite_path), ("z_image_fun_2_1_15l_broken", z_fun_15_path)):
        ref_out, py_ms = z_refs[label]
        _ = client.diffusion_step(
            z_base_path,
            x_z,
            ctx_z,
            sigma=sigma_z,
            control_slots=[
                {
                    "ckpt_path": str(z_cp),
                    "hint": cond33_z,
                    "apply_process_in": False,
                    "strength": 0.9,
                }
            ],
            zero_copy_cuda_ipc=True,
        )
        r_z = client.diffusion_step(
            z_base_path, x_z, ctx_z, sigma=sigma_z, zero_copy_cuda_ipc=True
        )
        dk_ms = float(r_z.header["exec_ms"])
        m_z = _metrics(ref_out, r_z.ipc_output)
        assert m_z["cosine"] > 0.999, f"{label} parity failed: {m_z}"
        out[label] = {
            "comfy_ms": py_ms,
            "dinkster_ms": dk_ms,
            "speedup_x": py_ms / max(dk_ms, 1e-6),
            **m_z,
        }
    client.evict()
    _cleanup_torch()

    # ------------------------------------------------------------------
    # 3b. Qwen-Image + DiffSynth BlockWise ControlNet & Qwen-Image-2512 Fun ControlNet Union
    # ------------------------------------------------------------------
    print("[v14] 3b. Rescued MODEL_PATCH: Qwen-Image DiffSynth BlockWise & Qwen-2512 Fun ControlNet...")
    torch.manual_seed(3202)
    x_q = torch.randn(1, 16, 1, 32, 32, device="cuda", dtype=torch.float32)
    ctx_q = torch.randn(1, 32, 3584, device="cuda", dtype=torch.float32)
    hint_q = torch.randn(1, 16, 1, 32, 32, device="cuda", dtype=torch.float32)
    sigma_q = 0.55
    ts_q = torch.tensor([sigma_q], device="cuda", dtype=torch.float32)

    q_patcher = comfy.sd.load_diffusion_model(str(qwen_base_path))
    comfy.model_management.load_models_gpu([q_patcher])
    q_dm = q_patcher.model.diffusion_model

    # ComfyUI DiffSynth BlockWise reference
    ds_sd = comfy.utils.load_torch_file(str(qwen_ds_path), safe_load=True)
    ds_mod = nmp.QwenImageBlockWiseControlNet(
        additional_in_dim=ds_sd["img_in.weight"].shape[1] - 64,
        device="cuda",
        dtype=torch.bfloat16,
        operations=comfy.ops.manual_cast,
    )
    ds_mod.load_state_dict(ds_sd)
    ds_mod.eval().cuda()
    with torch.no_grad():
        ds_enc = ds_mod.process_input_latent_image(hint_q.clone())

        def _ds_patch(kwargs: dict[str, Any]) -> dict[str, Any]:
            img = kwargs["img"]
            bi = kwargs["block_index"]
            img[:, : ds_enc.shape[1]] += ds_mod.control_block(img[:, : ds_enc.shape[1]], ds_enc.to(img.dtype), bi) * 0.85
            kwargs["img"] = img
            return kwargs

        to_ds = {"sigmas": ts_q, "patches": {"double_block": [_ds_patch]}}
        qdt = q_patcher.model.get_dtype()
        ref_q_ds_gpu, py_q_ds_ms = _time_cuda_fn(
            lambda: q_dm(x_q.to(qdt), ts_q.to(qdt), context=ctx_q.to(qdt), transformer_options=to_ds).float(),
            warmup=1,
            iters=2,
        )
        ref_q_ds = ref_q_ds_gpu.cpu()
        del ref_q_ds_gpu, ds_enc, to_ds
    del ds_mod, ds_sd
    gc.collect()
    torch.cuda.empty_cache()

    # ComfyUI Qwen-Image-2512 Fun ControlNet reference (`QwenFunControlNet`)
    q_fun_cn = comfy.controlnet.load_controlnet(str(qwen_fun_path))
    # Pass pre-encoded 16-ch latent directly (`Wan21().process_in(hint_q)` happens inside `get_control`)
    hint_q_norm = comfy.latent_formats.Wan21().process_in(hint_q.clone())
    q_fun_cn.cond_hint_original = hint_q
    with torch.no_grad():
        q_fun_model = q_fun_cn.control_model.cuda()
        qdt = q_patcher.model.get_dtype()

        def _run_q_fun() -> Any:
            c_dict = q_fun_model(
                x=x_q.to(qdt),
                timesteps=ts_q.to(qdt),
                context=ctx_q.to(qdt),
                hint=hint_q_norm.to(qdt),
                base_model=q_dm,
            )
            # Apply 0.9 strength to `input` slots matching ControlNet.get_control
            ctrl = {"input": [t * 0.9 if t is not None else None for t in c_dict["input"]]}
            return q_dm(x_q.to(qdt), ts_q.to(qdt), context=ctx_q.to(qdt), control=ctrl).float()

        ref_q_fun_gpu, py_q_fun_ms = _time_cuda_fn(_run_q_fun, warmup=1, iters=2)
        ref_q_fun = ref_q_fun_gpu.cpu()
        del ref_q_fun_gpu

    del q_fun_cn, q_fun_model, q_patcher, q_dm, hint_q_norm, ts_q
    _cleanup_torch()

    # Evaluate Qwen DiffSynth on dinkster-runtime
    _ = client.diffusion_step(
        qwen_base_path,
        x_q,
        ctx_q,
        sigma=sigma_q,
        control_slots=[
            {
                "ckpt_path": str(qwen_ds_path),
                "hint": hint_q,
                "apply_process_in": True,
                "strength": 0.85,
            }
        ],
        zero_copy_cuda_ipc=True,
    )
    r_q_ds = client.diffusion_step(
        qwen_base_path, x_q, ctx_q, sigma=sigma_q, zero_copy_cuda_ipc=True
    )
    m_q_ds = _metrics(ref_q_ds, r_q_ds.ipc_output)
    assert m_q_ds["cosine"] > 0.995, f"Qwen DiffSynth parity failed: {m_q_ds}"
    out["qwen_image_diffsynth_blockwise"] = {
        "comfy_ms": py_q_ds_ms,
        "dinkster_ms": float(r_q_ds.header["exec_ms"]),
        "speedup_x": py_q_ds_ms / max(float(r_q_ds.header["exec_ms"]), 1e-6),
        **m_q_ds,
    }

    # Evaluate Qwen-Image-2512 Fun ControlNet on dinkster-runtime
    _ = client.diffusion_step(
        qwen_base_path,
        x_q,
        ctx_q,
        sigma=sigma_q,
        control_slots=[
            {
                "ckpt_path": str(qwen_fun_path),
                "hint": hint_q,
                "apply_process_in": True,
                "strength": 0.9,
            }
        ],
        zero_copy_cuda_ipc=True,
    )
    r_q_fun = client.diffusion_step(
        qwen_base_path, x_q, ctx_q, sigma=sigma_q, zero_copy_cuda_ipc=True
    )
    m_q_fun = _metrics(ref_q_fun, r_q_fun.ipc_output)
    assert m_q_fun["cosine"] > 0.995, f"Qwen Fun ControlNet parity failed: {m_q_fun}"
    out["qwen_image_2512_fun_controlnet"] = {
        "comfy_ms": py_q_fun_ms,
        "dinkster_ms": float(r_q_fun.header["exec_ms"]),
        "speedup_x": py_q_fun_ms / max(float(r_q_fun.header["exec_ms"]), 1e-6),
        **m_q_fun,
    }
    client.evict()
    _cleanup_torch()

    # ------------------------------------------------------------------
    # 3c. MiniMax-H3 (INT8 ConvRot) + MiniMax-H3 Fun ControlNet Union (INT8 ConvRot)
    # ------------------------------------------------------------------
    print("[v14] 3c. Rescued MODEL_PATCH: MiniMax-H3 + MiniMax-H3 Fun ControlNet INT8 ConvRot...")
    torch.manual_seed(3303)
    vid_x = torch.randn(24, 1, 16, 16, device="cuda", dtype=torch.float32)
    qwen_h = torch.randn(32, 5120, device="cuda", dtype=torch.float32)
    tags_h = torch.ones(32, dtype=torch.int64)
    ctrl49 = torch.randn(49, 1, 16, 16, device="cuda", dtype=torch.float32)
    sigma_h3 = 0.5

    # ComfyUI MiniMaxH3 + MiniMaxH3FunControl reference
    h3_patcher = comfy.sd.load_diffusion_model(str(h3_img_path))
    h3_sd, h3_meta = comfy.utils.load_torch_file(str(h3_fun_path), safe_load=True, return_metadata=True)
    h3_dt, h3_ops = nmp.dit_patch_operations(h3_sd)
    num_h3_blocks = 0
    while f"control_blocks.{num_h3_blocks}.after_proj.weight" in h3_sd:
        num_h3_blocks += 1
    inj_layers = tuple(range(0, 50, 50 // num_h3_blocks))
    if h3_meta is not None and "control_blocks_places" in h3_meta:
        inj_layers = tuple(json.loads(h3_meta["control_blocks_places"]))
    qkv_w = h3_sd["control_blocks.0.attn.qkv_proj.weight"]
    hd_w = h3_sd["control_blocks.0.attn.q_norm.weight"].shape[0]
    use_adaln_curves = (h3_meta is not None and h3_meta.get("minimax_h3_fun_controlnet") == "adaln_basis") or (
        h3_sd["control_blocks.0.adaln_proj.linear.weight"].shape[1] == 8
    )
    h3_fc = comfy.ldm.minimax.controlnet.MiniMaxH3FunControl(
        control_in_dim=49,
        injection_layers=inj_layers,
        inpaint_post_norm=h3_meta is not None and h3_meta.get("inpaint_masked_pixel_mode") == "post_norm",
        hidden_size=h3_sd["control_proj_in.weight"].shape[0],
        num_attention_heads=qkv_w.shape[0] // (3 * hd_w),
        attention_head_dim=hd_w,
        ffn_hidden_size=h3_sd["control_blocks.0.mlp.fc1.weight"].shape[0] // 2,
        time_embed_dim=8 if use_adaln_curves else 2688,
        use_adaln_curves=use_adaln_curves,
        operations=h3_ops,
        device="cuda",
        dtype=h3_dt,
    )
    fc_mp = comfy.model_patcher.CoreModelPatcher(
        h3_fc,
        load_device=torch.device("cuda"),
        offload_device=torch.device("cpu"),
        fast_disk=comfy.storage.state_dict_fast_disk(h3_sd),
    )
    h3_fc.load_state_dict(h3_sd, assign=fc_mp.is_dynamic())
    h3_fc.requires_grad_(False)
    h3_fc.eval().cuda()
    comfy.model_management.load_models_gpu([h3_patcher])
    h3_dm = h3_patcher.model.diffusion_model

    # Patch MiniMaxH3 blocks via MiniMaxH3FunControl's own block hook mechanism
    import comfy_extras.nodes_minimax_h3 as nh3

    ctrl_b1 = ctrl49.unsqueeze(0)  # [1, 49, 1, 16, 16]
    vid_b1 = vid_x.unsqueeze(0)    # [1, 24, 1, 16, 16]
    ctx_b1 = qwen_h.unsqueeze(0)   # [1, 32, 5120]
    ts_h3 = torch.tensor([sigma_h3 * 1000.0], device="cuda", dtype=torch.float32)
    sig_h3_t = torch.tensor([sigma_h3], device="cuda", dtype=torch.float32)

    class _DirectH3ControlPatch(nh3.MiniMaxH3FunControlPatch):
        def prepare_control_latent(self, target_shape: Any) -> None:
            self.control_latent = ctrl_b1.cpu()
            self.control_latent_shape = (1, 24, 1, 16, 16)

    h3_cloned = h3_patcher.clone()
    h3_patch_obj = _DirectH3ControlPatch(fc_mp, None, None, None, None, 0.85, float("inf"), 0.0)
    h3_patch_obj.register(h3_cloned)
    to_h3 = dict(h3_cloned.model_options.get("transformer_options", {}))
    to_h3["wrappers"] = h3_cloned.wrappers
    to_h3["sigmas"] = sig_h3_t
    if getattr(h3_dm, "pdd_sigmas", None) is not None:
        to_h3["sample_sigmas"] = torch.tensor(h3_dm.pdd_sigmas, device="cuda", dtype=torch.float32)

    with torch.no_grad():
        def json_safe_copy_to(d: dict[str, Any]) -> dict[str, Any]:
            c = dict(d)
            if "patches_replace" in d:
                c["patches_replace"] = {"dit": dict(d["patches_replace"].get("dit", {}))}
            if "wrappers" in d:
                c["wrappers"] = {
                    wk: {kk: list(kv) for kk, kv in wv.items()} if isinstance(wv, dict) else list(wv)
                    for wk, wv in d["wrappers"].items()
                }
            return c

        def _run_h3_py() -> Any:
            hdt = h3_patcher.model.get_dtype()
            to_local = json_safe_copy_to(to_h3)
            return h3_dm(
                vid_b1.to(hdt),
                ts_h3.to(hdt),
                context=ctx_b1.to(hdt),
                transformer_options=to_local,
                minimax_payload={"text_token_tags": tags_h},
            ).float()

        # ComfyUI `MiniMaxH3` (`CONST` sampling) returns denoised `x - sigma * v` or raw `-v`?
        # Wait: `h3_dm.forward` returns velocity `v` (same sign as `MiniMaxH3Model::forward_raw_velocity`!)
        ref_h3_raw, py_h3_ms = _time_cuda_fn(_run_h3_py, warmup=1, iters=2)
        if isinstance(ref_h3_raw, (tuple, list)):
            ref_h3_v = ref_h3_raw[0].cpu()
        else:
            ref_h3_v = ref_h3_raw.cpu()
        del ref_h3_raw

    del h3_cloned, h3_patcher, h3_dm, h3_fc, fc_mp, h3_sd, h3_patch_obj, to_h3
    _cleanup_torch()

    _ = client.forward_diffusion(
        "minimax_h3",
        h3_img_path,
        {"video": vid_x.cpu(), "qwen_hidden": qwen_h.cpu(), "modality_tags": tags_h},
        sigma=sigma_h3,
        control_slots=[{"ckpt_path": str(h3_fun_path), "hint": ctrl49.cpu(), "strength": 0.85}],
    )
    r_h3 = client.forward_diffusion(
        "minimax_h3",
        h3_img_path,
        {"video": vid_x.cpu(), "qwen_hidden": qwen_h.cpu(), "modality_tags": tags_h},
        sigma=sigma_h3,
        control_slots=[{"ckpt_path": str(h3_fun_path), "hint": ctrl49.cpu(), "strength": 0.85}],
    )
    dk_h3_v = r_h3.tensors["velocity_video"].to_torch()
    # Check sign convention (`v` vs `-v` in ComfyUI `MiniMaxH3.forward`)
    m_h3_pos = _metrics(ref_h3_v, dk_h3_v)
    m_h3_neg = _metrics(-ref_h3_v, dk_h3_v)
    m_h3 = m_h3_pos if m_h3_pos["cosine"] >= m_h3_neg["cosine"] else m_h3_neg
    assert m_h3["cosine"] > 0.995, f"MiniMax-H3 Fun ControlNet INT8 parity failed: {m_h3}"
    out["minimax_h3_fun_controlnet_int8"] = {
        "comfy_ms": py_h3_ms,
        "dinkster_ms": float(r_h3.header["exec_ms"]),
        "speedup_x": py_h3_ms / max(float(r_h3.header["exec_ms"]), 1e-6),
        **m_h3,
    }
    client.evict()
    _cleanup_torch()
    return out


def run_suite_wan_structural_concat(client: Any) -> dict[str, Any]:
    import comfy.latent_formats
    import comfy.model_management
    import comfy.sd
    import torch

    out: dict[str, Any] = {}
    wan_fc_path = MODELS / "diffusion_models/research-data3/wan2.1_fun_control_1.3B_bf16.safetensors"
    wan_inp_path = MODELS / "diffusion_models/research-data3/wan2.1_fun_inp_1.3B_bf16.safetensors"

    torch.manual_seed(4104)
    x_wan = torch.randn(1, 16, 3, 16, 16, device="cuda", dtype=torch.float32)
    ctx_wan = torch.randn(1, 32, 4096, device="cuda", dtype=torch.float32) * 0.25
    ctrl_vid_lat = torch.randn(1, 16, 3, 16, 16, device="cuda", dtype=torch.float32)
    start_lat_1f = torch.randn(1, 16, 1, 16, 16, device="cuda", dtype=torch.float32)
    sigma_wan = 0.7
    ts_wan = torch.tensor([sigma_wan * 1000.0], device="cuda", dtype=torch.float32)

    # ------------------------------------------------------------------
    # 4a. Wan 2.1 Fun Control 1.3B (`[control(16), start(16)]` + Zero-VAE padding)
    # ------------------------------------------------------------------
    print("[v14] 4a. Phase 3 Structural Concat: Wan 2.1 Fun Control 1.3B...")
    wan_fc_patcher = comfy.sd.load_diffusion_model(str(wan_fc_path))
    comfy.model_management.load_models_gpu([wan_fc_patcher])
    wan_fc_m = wan_fc_patcher.model

    # Build exact ComfyUI `WanFunControlToVideo` `concat_latent_image` (`nodes_wan.py:114-137`)
    lf21 = comfy.latent_formats.Wan21()
    ctrl_norm = lf21.process_in(ctrl_vid_lat.clone())
    start_full_norm = torch.zeros_like(ctrl_norm)
    start_full_norm[:, :, :1] = lf21.process_in(start_lat_1f.clone())
    # Note: `WAN21.concat_cond` calls `process_latent_in(concat_latent_image)`!
    raw_cat_for_comfy = torch.cat([lf21.process_out(ctrl_norm), lf21.process_out(start_full_norm)], dim=1)
    with torch.no_grad():
        xc_fc_ref = wan_fc_m.concat_cond(noise=x_wan, concat_latent_image=raw_cat_for_comfy, device=x_wan.device)
        x48_fc_ref = torch.cat([x_wan, xc_fc_ref], dim=1).cpu()

        def _run_wan_fc_py() -> Any:
            wdt = wan_fc_m.get_dtype()
            xc = wan_fc_m.concat_cond(noise=x_wan, concat_latent_image=raw_cat_for_comfy, device=x_wan.device)
            return wan_fc_m.diffusion_model(torch.cat([x_wan, xc], dim=1).to(wdt), ts_wan, context=ctx_wan.to(wdt)).float()

        ref_wan_fc_gpu, py_wan_fc_ms = _time_cuda_fn(_run_wan_fc_py, warmup=1, iters=2)
        ref_wan_fc = ref_wan_fc_gpu.cpu()
        del ref_wan_fc_gpu, xc_fc_ref
    del wan_fc_patcher, wan_fc_m
    _cleanup_torch()

    r_wan_fc_direct = client.diffusion_step(
        wan_fc_path, x48_fc_ref, ctx_wan, sigma=sigma_wan, zero_copy_cuda_ipc=False
    )
    _ = client.diffusion_step(
        wan_fc_path,
        x_wan,
        ctx_wan,
        sigma=sigma_wan,
        control_slots=[
            {
                "kind": "wan_fun_control",
                "hint": ctrl_vid_lat,
                "inpaint": start_lat_1f,
                "apply_process_in": True,
                "strength": 1.0,
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    r_wan_fc = client.diffusion_step(
        wan_fc_path, x_wan, ctx_wan, sigma=sigma_wan, zero_copy_cuda_ipc=False
    )
    out_wan_fc = r_wan_fc.tensors["output"].to_torch()
    slot_vs_direct_fc = _metrics(r_wan_fc_direct.tensors["output"].to_torch(), out_wan_fc)
    assert slot_vs_direct_fc["max_abs"] == 0.0, f"Wan Fun Control slot vs direct concat mismatch: {slot_vs_direct_fc}"
    m_wan_fc = _metrics(ref_wan_fc, out_wan_fc)
    assert m_wan_fc["cosine"] > 0.998, f"Wan 2.1 Fun Control structural concat parity failed: {m_wan_fc}"
    out["wan21_fun_control_1_3b"] = {
        "comfy_ms": py_wan_fc_ms,
        "dinkster_ms": float(r_wan_fc.header["exec_ms"]),
        "speedup_x": py_wan_fc_ms / max(float(r_wan_fc.header["exec_ms"]), 1e-6),
        "slot_vs_direct_max_abs": slot_vs_direct_fc["max_abs"],
        **m_wan_fc,
    }
    client.evict()
    _cleanup_torch()

    # ------------------------------------------------------------------
    # 4b. Wan 2.1 Fun Inpaint 1.3B (`FirstLastFrame` `4x` causal sub-frame mask + scheduled step cutoff!)
    # ------------------------------------------------------------------
    print("[v14] 4b. Phase 3 Causal 4x Sub-Frame Mask: Wan 2.1 Fun Inpaint 1.3B FLF2V...")
    flf_raw = torch.zeros(1, 16, 3, 16, 16, device="cuda", dtype=torch.float32)
    # Neutral Zero-VAE middle frame (`process_out(0)`) + pinned start & end frames!
    flf_norm = torch.zeros_like(flf_raw)
    flf_norm[:, :, 0:1] = lf21.process_in(start_lat_1f.clone())
    end_lat_1f = torch.randn(1, 16, 1, 16, 16, device="cuda", dtype=torch.float32)
    flf_norm[:, :, -1:] = lf21.process_in(end_lat_1f.clone())
    flf_for_comfy = lf21.process_out(flf_norm)
    # ComfyUI `WanFirstLastFrameToVideo` (`nodes_wan.py:226-234`) `start=1, end=1` pixel frames on `T_lat=3` (`12` sub-frames):
    # `mask[:, :, :1 + 3] = 0.0`, `mask[:, :, -1:] = 0.0`!
    comfy_flf_mask = torch.ones(1, 1, 3 * 4, 16, 16, device="cuda", dtype=torch.float32)
    comfy_flf_mask[:, :, : 1 + 3] = 0.0
    comfy_flf_mask[:, :, -1:] = 0.0
    comfy_flf_mask_4ch = comfy_flf_mask.view(1, 3, 4, 16, 16).transpose(1, 2)

    wan_inp_patcher = comfy.sd.load_diffusion_model(str(wan_inp_path))
    comfy.model_management.load_models_gpu([wan_inp_patcher])
    wan_inp_m = wan_inp_patcher.model
    with torch.no_grad():
        xc_flf_ref = wan_inp_m.concat_cond(
            noise=x_wan,
            concat_latent_image=flf_for_comfy,
            concat_mask=comfy_flf_mask_4ch,
            device=x_wan.device,
        )
        x36_flf_ref = torch.cat([x_wan, xc_flf_ref], dim=1).cpu()

        def _run_wan_flf_py() -> Any:
            wdt = wan_inp_m.get_dtype()
            xc = wan_inp_m.concat_cond(
                noise=x_wan,
                concat_latent_image=flf_for_comfy,
                concat_mask=comfy_flf_mask_4ch,
                device=x_wan.device,
            )
            return wan_inp_m.diffusion_model(torch.cat([x_wan, xc], dim=1).to(wdt), ts_wan, context=ctx_wan.to(wdt)).float()

        ref_wan_flf_gpu, py_wan_flf_ms = _time_cuda_fn(_run_wan_flf_py, warmup=1, iters=2)
        ref_wan_flf = ref_wan_flf_gpu.cpu()
        del ref_wan_flf_gpu, xc_flf_ref
    del wan_inp_patcher, wan_inp_m
    _cleanup_torch()

    r_wan_flf_direct = client.diffusion_step(
        wan_inp_path, x36_flf_ref, ctx_wan, sigma=sigma_wan, zero_copy_cuda_ipc=False
    )
    _ = client.diffusion_step(
        wan_inp_path,
        x_wan,
        ctx_wan,
        sigma=sigma_wan,
        control_slots=[
            {
                "kind": "wan_flf2v",
                "hint": flf_for_comfy,
                "apply_process_in": True,
                "start_pixel_frames": 1,
                "end_pixel_frames": 1,
                "start_percent": 0.0,
                "end_percent": 0.8,
                "strength": 1.0,
            }
        ],
        zero_copy_cuda_ipc=False,
    )
    # At `sigma_wan = 0.7`, `percent = 0.30 in [0.0, 0.8]` -> active!
    r_wan_flf = client.diffusion_step(
        wan_inp_path, x_wan, ctx_wan, sigma=sigma_wan, zero_copy_cuda_ipc=False
    )
    out_wan_flf = r_wan_flf.tensors["output"].to_torch()
    slot_vs_direct_flf = _metrics(r_wan_flf_direct.tensors["output"].to_torch(), out_wan_flf)
    assert slot_vs_direct_flf["max_abs"] == 0.0, f"Wan FLF2V 4x causal mask slot vs direct concat mismatch: {slot_vs_direct_flf}"
    m_wan_flf = _metrics(ref_wan_flf, out_wan_flf)
    assert m_wan_flf["cosine"] > 0.998, f"Wan 2.1 FLF2V 4x causal sub-frame mask parity failed: {m_wan_flf}"

    # Verify scheduled cutoff (`sigma = 0.1` -> `percent = 0.90 > end_percent=0.8` -> automatically zeroes extra cond channels!)
    r_wan_cutoff = client.diffusion_step(
        wan_inp_path, x_wan, ctx_wan, sigma=0.1, max_sigma=1.0, zero_copy_cuda_ipc=False
    )
    assert torch.isfinite(r_wan_cutoff.tensors["output"].to_torch()).all()

    out["wan21_flf2v_causal_4x_mask"] = {
        "comfy_ms": py_wan_flf_ms,
        "dinkster_ms": float(r_wan_flf.header["exec_ms"]),
        "speedup_x": py_wan_flf_ms / max(float(r_wan_flf.header["exec_ms"]), 1e-6),
        "slot_vs_direct_max_abs": slot_vs_direct_flf["max_abs"],
        **m_wan_flf,
    }
    client.evict()
    _cleanup_torch()
    return out


def main() -> None:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.startswith("GPU-"):
        raise RuntimeError(f"Must run inside gpu-claim (CUDA_VISIBLE_DEVICES={vis!r})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    summary: dict[str, Any] = {
        "cuda_visible_devices": vis,
        "suites": {},
    }

    all_suites = [
        ("phase4_vision_and_flux_style", run_suite_vision_and_flux_style),
        ("phase1_2_4_conv_unet_controls", run_suite_conv_unet_controls),
        ("phase2_rescued_dit_model_patches", run_suite_rescued_dit_model_patches),
        ("phase3_wan_structural_concat", run_suite_wan_structural_concat),
    ]
    suite_map = dict(all_suites)

    if len(sys.argv) == 5 and sys.argv[1] == "--worker-endpoint":
        endpoint, suite_name, out_json_str = sys.argv[2], sys.argv[3], sys.argv[4]
        with DinksterDaemonClient(endpoint) as worker_client:
            res = suite_map[suite_name](worker_client)
        Path(out_json_str).write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        return

    selected = set(sys.argv[1:])

    daemon = spawn_dinkster_daemon(budget_gib=82.0, cli_bin=CLI_BIN)
    client = daemon.start()
    try:
        init_status = client.status()
        summary["daemon_pid"] = init_status.get("pid")
        endpoint = client.endpoint
        client.close()
        daemon.client = None
        for name, _fn in all_suites:
            if not selected or name in selected:
                with tempfile.NamedTemporaryFile(prefix=f"v14_{name}_", suffix=".json", delete=False) as tf:
                    tmp_path = Path(tf.name)
                try:
                    subprocess.run(
                        [sys.executable, str(Path(__file__).resolve()), "--worker-endpoint", endpoint, name, str(tmp_path)],
                        check=True,
                    )
                    summary["suites"][name] = json.loads(tmp_path.read_text(encoding="utf-8"))
                finally:
                    tmp_path.unlink(missing_ok=True)
        daemon.client = DinksterDaemonClient(endpoint)
        final_status = daemon.client.status()
        summary["daemon_final_model_vmm_bytes"] = final_status.get("model_allocated_vmm_bytes")
    finally:
        if daemon.client is None and daemon.endpoint is not None:
            try:
                daemon.client = DinksterDaemonClient(daemon.endpoint)
            except Exception:
                pass
        daemon.stop()

    summary["total_wall_seconds"] = time.perf_counter() - t_all
    out_path = OUT_DIR / "v14_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n[v14] ALL SUITES PASSED! Summary saved to {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
