#!/usr/bin/env python3
"""Unified Shared Seams Verification & Benchmark Suite (`v12`).

Verifies both shared architecture seams end-to-end on real checkpoints via the generic
`dinkster-cli serve` RPC (`diffusion_step` & `diffusion_sample`) and zero-copy `CUDA IPC`:
  1. Zero-Copy `CUDA IPC` (`cudaIpcMemHandle_t`) & Sub-Allocated Slice Handle Deduplication
  2. Native `.gguf` (`flux1-dev-Q8_0.gguf` vs `flux1-dev.safetensors` BF16 reference)
  3. Blackwell `MXFP8` (`Wan22_Bernini_HIGH_mxfp8.safetensors` vs ComfyUI `comfy_kitchen` `MXFP8`)
  4. `.scale_weight` `FP8` + Heterogeneous `MixedSiblings` (`Chroma1-HD` `.scale_weight` & `fp8mixed`,
     `z_image_turbo_nvfp4`, `qwen_image_edit_2511_fp8mixed`, and `DreamShaper_8` `ConvUNet`)
  5. Blanket 2-GPU `UniversalMultiGpuEngine` (`Guidance` split-CFG & `Window` Spatial MultiDiffusion
     on `NextDiT` `z_image_turbo_bf16.safetensors` with zero family-specific Multi-GPU wrapper code)
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

LANE = Path("/mnt/data2/agent-lanes/dinkster-infer-rs-minimax-h3-20261206")
REPO = LANE / "dinkster-runtime"
MODELS = Path("/home/kosin/Dinkster/Models")
COMFY_ROOT = LANE / "upstream-refs/ComfyUI"
CLI_BIN = REPO / "target/release/dinkster-cli"
OUT_DIR = REPO / "benches/results/v12_unified_seams"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime.client import (  # noqa: E402
    WireTensor,
    _auto_configure_cublaslt_env,
    spawn_dinkster_daemon,
)

_auto_configure_cublaslt_env()


def _cos_and_diff(a: Any, b: Any) -> tuple[float, float]:
    import torch

    af = a.detach().float().cpu().reshape(-1)
    bf = b.detach().float().cpu().reshape(-1)
    cos = float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())
    max_diff = float((af - bf).abs().max().item())
    return cos, max_diff


def run_single_gpu_suites(budget_gib: float = 82.0) -> dict[str, Any]:
    import torch

    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not vis.startswith("GPU-"):
        raise RuntimeError(f"Must run inside gpu-claim (CUDA_VISIBLE_DEVICES={vis!r})")

    results: dict[str, Any] = {
        "cuda_visible_devices": vis,
        "budget_gib": budget_gib,
    }

    z_nvfp4 = MODELS / "diffusion_models/z_image_turbo_nvfp4.safetensors"
    z_bf16 = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
    flux_gguf = MODELS / "diffusion_models/flux1-dev-Q8_0.gguf"
    flux_bf16 = MODELS / "diffusion_models/flux1-dev.safetensors"
    wan_mxfp8 = MODELS / "diffusion_models/Wan22_Bernini_HIGH_mxfp8.safetensors"
    chroma_svd_fp8 = (
        MODELS
        / "diffusion_models/Chroma1-HD-fp8_scaled_rev2_learned_topp0.25_k16-2688_svd.safetensors"
    )
    chroma_fp8mixed = MODELS / "diffusion_models/Chroma1-HD-fp8mixed.safetensors"
    chroma_bf16 = MODELS / "diffusion_models/Chroma1-HD.safetensors"
    qwen_fp8mixed = MODELS / "diffusion_models/qwen_image_edit_2511_fp8mixed.safetensors"
    qwen_bf16 = MODELS / "diffusion_models/qwen_image_edit_2511_bf16.safetensors"
    sd15_unet = MODELS / "checkpoints/DreamShaper_8_pruned.safetensors"

    with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
        # ------------------------------------------------------------------
        # 1. Zero-Copy CUDA IPC + Sub-Allocated Slice Deduplication + NextDiT NVFP4
        # ------------------------------------------------------------------
        print("[v12] Suite 1: Zero-Copy CUDA IPC + NextDiT NVFP4 MixedSiblings...")
        torch.manual_seed(1234)
        x_nd = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float32)
        ctx_nd = torch.randn(1, 48, 2560, device="cuda", dtype=torch.float32)

        r_inband = client.diffusion_step(
            z_nvfp4,
            x_nd,
            ctx_nd,
            sigma=0.6,
            zero_copy_cuda_ipc=False,
        )
        out_inband = r_inband.tensors["output"].to_torch()

        # Warm & measure zero-copy CUDA IPC (`0` wire payload bytes in & out!)
        r_ipc_warm = client.diffusion_step(
            z_nvfp4,
            x_nd,
            ctx_nd,
            sigma=0.6,
            zero_copy_cuda_ipc=True,
        )
        t0 = time.perf_counter()
        r_ipc = client.diffusion_step(
            z_nvfp4,
            x_nd,
            ctx_nd,
            sigma=0.6,
            zero_copy_cuda_ipc=True,
        )
        ipc_wall_ms = (time.perf_counter() - t0) * 1000.0
        out_ipc = r_ipc.ipc_output
        cos_ipc, diff_ipc = _cos_and_diff(out_inband, out_ipc)
        assert r_ipc.request_payload_bytes == 0, f"expected 0 req bytes, got {r_ipc.request_payload_bytes}"
        assert r_ipc.response_payload_bytes == 0, f"expected 0 resp bytes, got {r_ipc.response_payload_bytes}"
        assert r_ipc.header["zero_copy_cuda_ipc_in"] is True
        assert r_ipc.header["zero_copy_cuda_ipc_out"] is True
        assert diff_ipc == 0.0, f"expected bit-exact 0.0 diff for CUDA IPC, got {diff_ipc}"

        # Sub-allocated slice views sharing a single cudaMalloc base handle (BF16 in & out!)
        slab = torch.randn(4, 16, 64, 64, device="cuda", dtype=torch.bfloat16)
        x_slice = slab[1:2]
        out_slice = slab[3:4]
        wt_x_slice = WireTensor.from_cuda_ipc("x", x_slice)
        wt_out_slice = WireTensor.from_cuda_ipc("ipc_output", out_slice, sync_stream=False)
        assert wt_x_slice.cuda_ipc_handle_hex == wt_out_slice.cuda_ipc_handle_hex
        assert wt_x_slice.ipc_offset_bytes != wt_out_slice.ipc_offset_bytes
        r_slice = client.diffusion_step(
            z_nvfp4,
            wt_x_slice,
            ctx_nd,
            sigma=0.6,
            zero_copy_cuda_ipc=True,
            ipc_output=out_slice,
        )
        r_slice_ref = client.diffusion_step(
            z_nvfp4,
            x_slice.float().contiguous(),
            ctx_nd,
            sigma=0.6,
            zero_copy_cuda_ipc=False,
        )
        cos_slice, diff_slice = _cos_and_diff(out_slice, r_slice_ref.tensors["output"].to_torch())
        assert cos_slice > 0.99999, f"BF16 sliced IPC cos={cos_slice}"

        # Compare z_image_turbo_nvfp4 vs z_image_turbo_bf16
        nvfp4_vmm = int(r_ipc.header["allocated_vmm_bytes"])
        r_z_bf16 = client.diffusion_step(z_bf16, x_nd, ctx_nd, sigma=0.6, zero_copy_cuda_ipc=True)
        z_bf16_vmm = int(r_z_bf16.header["allocated_vmm_bytes"])
        cos_z_nvfp4, _ = _cos_and_diff(out_ipc, r_z_bf16.ipc_output)

        results["cuda_ipc_and_nextdit_nvfp4"] = {
            "family": r_ipc.header["family"],
            "request_payload_bytes": r_ipc.request_payload_bytes,
            "response_payload_bytes": r_ipc.response_payload_bytes,
            "inband_vs_ipc_cosine": cos_ipc,
            "inband_vs_ipc_max_abs_diff": diff_ipc,
            "bf16_same_slab_slice_cosine": cos_slice,
            "bf16_same_slab_slice_max_diff": diff_slice,
            "unique_ipc_handles_for_same_slab": r_slice.header["unique_ipc_handles_opened"],
            "nvfp4_exec_ms": float(r_ipc.header["exec_ms"]),
            "nvfp4_ipc_roundtrip_ms": ipc_wall_ms,
            "nvfp4_allocated_vmm_gib": nvfp4_vmm / (1024**3),
            "bf16_allocated_vmm_gib": z_bf16_vmm / (1024**3),
            "nvfp4_vs_bf16_cosine": cos_z_nvfp4,
        }
        print("  ->", json.dumps(results["cuda_ipc_and_nextdit_nvfp4"], indent=2))
        client.evict()

        # ------------------------------------------------------------------
        # 2. Native .gguf End-to-End: flux1-dev-Q8_0.gguf vs flux1-dev.safetensors
        # ------------------------------------------------------------------
        print("[v12] Suite 2: Native GGUF flux1-dev-Q8_0.gguf vs flux1-dev.safetensors...")
        torch.manual_seed(2026)
        x_fl = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float32)
        ctx_fl = torch.randn(1, 128, 4096, device="cuda", dtype=torch.float32)
        y_fl = torch.randn(1, 768, device="cuda", dtype=torch.float32)

        r_gguf_cold = client.diffusion_step(
            flux_gguf,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        # Warm CUgraph / step timing
        _ = client.diffusion_step(
            flux_gguf,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        r_gguf = client.diffusion_step(
            flux_gguf,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        out_gguf = r_gguf.ipc_output.clone()
        gguf_vmm = int(r_gguf.header["allocated_vmm_bytes"])
        client.evict()

        r_fl_bf16 = client.diffusion_step(
            flux_bf16,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        _ = client.diffusion_step(
            flux_bf16,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        r_fl_bf16_warm = client.diffusion_step(
            flux_bf16,
            x_fl,
            ctx_fl,
            pooled=y_fl,
            guidance=3.5,
            sigma=0.75,
            zero_copy_cuda_ipc=True,
        )
        fl_bf16_vmm = int(r_fl_bf16_warm.header["allocated_vmm_bytes"])
        cos_gguf, diff_gguf = _cos_and_diff(out_gguf, r_fl_bf16_warm.ipc_output)
        assert cos_gguf > 0.999, f"Flux1 GGUF Q8_0 vs BF16 cos={cos_gguf}"

        results["flux1_gguf_q8_0"] = {
            "family": r_gguf.header["family"],
            "cold_load_and_step_ms": float(r_gguf_cold.header["total_ms"]),
            "warm_step_exec_ms": float(r_gguf.header["exec_ms"]),
            "bf16_warm_step_exec_ms": float(r_fl_bf16_warm.header["exec_ms"]),
            "gguf_allocated_vmm_gib": gguf_vmm / (1024**3),
            "bf16_allocated_vmm_gib": fl_bf16_vmm / (1024**3),
            "vmm_savings_ratio": fl_bf16_vmm / max(gguf_vmm, 1),
            "cosine_vs_bf16": cos_gguf,
            "max_abs_diff_vs_bf16": diff_gguf,
        }
        print("  ->", json.dumps(results["flux1_gguf_q8_0"], indent=2))
        client.evict()

        # ------------------------------------------------------------------
        # 3. Chroma (.scale_weight FP8-SVD & FP8-Mixed) + Qwen-Image FP8-Mixed + ConvUNet
        # ------------------------------------------------------------------
        print("[v12] Suite 3: Chroma (.scale_weight & fp8mixed), Qwen-Image fp8mixed, ConvUNet...")
        torch.manual_seed(3030)
        x_ch = torch.randn(1, 16, 64, 64, device="cuda", dtype=torch.float32)
        ctx_ch = torch.randn(1, 77, 4096, device="cuda", dtype=torch.float32)

        r_ch_svd = client.diffusion_step(chroma_svd_fp8, x_ch, ctx_ch, sigma=0.7, zero_copy_cuda_ipc=True)
        out_ch_svd = r_ch_svd.ipc_output.clone()
        ch_svd_vmm = int(r_ch_svd.header["allocated_vmm_bytes"])
        client.evict()

        r_ch_mix = client.diffusion_step(chroma_fp8mixed, x_ch, ctx_ch, sigma=0.7, zero_copy_cuda_ipc=True)
        out_ch_mix = r_ch_mix.ipc_output.clone()
        ch_mix_vmm = int(r_ch_mix.header["allocated_vmm_bytes"])
        client.evict()

        r_ch_bf16 = client.diffusion_step(chroma_bf16, x_ch, ctx_ch, sigma=0.7, zero_copy_cuda_ipc=True)
        out_ch_bf16 = r_ch_bf16.ipc_output.clone()
        ch_bf16_vmm = int(r_ch_bf16.header["allocated_vmm_bytes"])
        client.evict()

        cos_ch_svd, _ = _cos_and_diff(out_ch_svd, out_ch_bf16)
        cos_ch_mix, _ = _cos_and_diff(out_ch_mix, out_ch_bf16)
        assert cos_ch_svd > 0.99, f"Chroma scale_weight cos={cos_ch_svd}"
        assert cos_ch_mix > 0.995, f"Chroma fp8mixed cos={cos_ch_mix}"

        # Qwen-Image 20B fp8mixed (heterogeneous MixedSiblings with distinct per-sibling input_scale!)
        torch.manual_seed(4040)
        x_qw = torch.randn(1, 16, 48, 48, device="cuda", dtype=torch.float32)
        ctx_qw = torch.randn(1, 32, 3584, device="cuda", dtype=torch.float32)
        r_qw_mix = client.diffusion_step(qwen_fp8mixed, x_qw, ctx_qw, sigma=0.65, zero_copy_cuda_ipc=True)
        _ = client.diffusion_step(qwen_fp8mixed, x_qw, ctx_qw, sigma=0.65, zero_copy_cuda_ipc=True)
        r_qw_mix_warm = client.diffusion_step(qwen_fp8mixed, x_qw, ctx_qw, sigma=0.65, zero_copy_cuda_ipc=True)
        out_qw_mix = r_qw_mix_warm.ipc_output.clone()
        qw_mix_vmm = int(r_qw_mix_warm.header["allocated_vmm_bytes"])
        client.evict()

        r_qw_bf16 = client.diffusion_step(qwen_bf16, x_qw, ctx_qw, sigma=0.65, zero_copy_cuda_ipc=True)
        qw_bf16_vmm = int(r_qw_bf16.header["allocated_vmm_bytes"])
        cos_qw_mix, _ = _cos_and_diff(out_qw_mix, r_qw_bf16.ipc_output)
        assert cos_qw_mix > 0.995, f"Qwen-Image fp8mixed vs BF16 cos={cos_qw_mix}"
        client.evict()

        # ConvUNet (SD1.5 DreamShaper_8) via generic diffusion_step & diffusion_sample
        torch.manual_seed(5050)
        x_sd = torch.randn(1, 4, 64, 64, device="cuda", dtype=torch.float32) * 14.6146
        ctx_sd = torch.randn(1, 77, 768, device="cuda", dtype=torch.float32) * 0.2
        neg_sd = torch.zeros(1, 77, 768, device="cuda", dtype=torch.float32)
        r_sd_sample = client.diffusion_sample(
            sd15_unet,
            x_sd,
            ctx_sd,
            [14.6146, 6.4, 2.1, 0.0],
            neg_context=neg_sd,
            cfg=7.0,
            sampler="euler",
            zero_copy_cuda_ipc=True,
        )
        assert r_sd_sample.header["family"] == "conv_unet"
        assert torch.isfinite(r_sd_sample.ipc_output).all()
        client.evict()

        results["mixed_quant_and_families"] = {
            "chroma_scale_weight_vs_bf16_cosine": cos_ch_svd,
            "chroma_scale_weight_vmm_gib": ch_svd_vmm / (1024**3),
            "chroma_fp8mixed_vs_bf16_cosine": cos_ch_mix,
            "chroma_fp8mixed_vmm_gib": ch_mix_vmm / (1024**3),
            "chroma_bf16_vmm_gib": ch_bf16_vmm / (1024**3),
            "qwen_image_fp8mixed_vs_bf16_cosine": cos_qw_mix,
            "qwen_image_fp8mixed_exec_ms": float(r_qw_mix_warm.header["exec_ms"]),
            "qwen_image_fp8mixed_vmm_gib": qw_mix_vmm / (1024**3),
            "qwen_image_bf16_vmm_gib": qw_bf16_vmm / (1024**3),
            "conv_unet_generic_sample_ms": float(r_sd_sample.header["exec_ms"]),
        }
        print("  ->", json.dumps(results["mixed_quant_and_families"], indent=2))

        # ------------------------------------------------------------------
        # 4. Blackwell MXFP8 End-to-End: Wan22_Bernini_HIGH_mxfp8.safetensors
        # ------------------------------------------------------------------
        print("[v12] Suite 4: Blackwell MXFP8 Wan22_Bernini_HIGH_mxfp8 vs ComfyUI comfy_kitchen...")
        torch.manual_seed(6060)
        x_wan = torch.randn(1, 16, 5, 32, 32, device="cuda", dtype=torch.float32)
        ctx_wan = torch.randn(1, 64, 4096, device="cuda", dtype=torch.float32)

        _ = client.diffusion_step(wan_mxfp8, x_wan, ctx_wan, sigma=0.65, zero_copy_cuda_ipc=True)
        _ = client.diffusion_step(wan_mxfp8, x_wan, ctx_wan, sigma=0.65, zero_copy_cuda_ipc=True)
        r_wan_mx = client.diffusion_step(wan_mxfp8, x_wan, ctx_wan, sigma=0.65, zero_copy_cuda_ipc=True)
        out_wan_rust = r_wan_mx.ipc_output.detach().float().cpu().clone()
        wan_mx_vmm = int(r_wan_mx.header["allocated_vmm_bytes"])
        wan_mx_rust_ms = float(r_wan_mx.header["exec_ms"])
        client.evict()

    # Run upstream ComfyUI on the exact same Wan22_Bernini_HIGH_mxfp8 checkpoint & inputs!
    if str(COMFY_ROOT) not in sys.path:
        sys.path.insert(0, str(COMFY_ROOT))
    import comfy.model_management as mm
    import comfy.sd

    patcher = comfy.sd.load_diffusion_model(str(wan_mxfp8))
    mm.load_models_gpu([patcher])
    dm = patcher.model.diffusion_model
    m_dt = patcher.model.get_dtype()
    if m_dt not in (torch.float16, torch.bfloat16):
        m_dt = torch.bfloat16
    x_wan_c = x_wan.to(m_dt)
    ctx_wan_c = ctx_wan.to(m_dt)
    t_wan = torch.tensor([0.65 * 1000.0], device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        _ = dm(x_wan_c, t_wan, context=ctx_wan_c)
        torch.cuda.synchronize()
        t_c0 = time.perf_counter()
        out_wan_comfy = dm(x_wan_c, t_wan, context=ctx_wan_c).detach().float().cpu()
        torch.cuda.synchronize()
        wan_mx_comfy_ms = (time.perf_counter() - t_c0) * 1000.0

    cos_wan_mx, diff_wan_mx = _cos_and_diff(out_wan_rust, out_wan_comfy)
    assert cos_wan_mx > 0.9985, f"Wan22 MXFP8 Rust vs ComfyUI cos={cos_wan_mx}"
    results["wan22_mxfp8_vs_comfyui"] = {
        "family": "wan",
        "rust_warm_step_ms": wan_mx_rust_ms,
        "comfyui_warm_step_ms": wan_mx_comfy_ms,
        "speedup_vs_comfyui": wan_mx_comfy_ms / max(wan_mx_rust_ms, 1e-6),
        "rust_allocated_vmm_gib": wan_mx_vmm / (1024**3),
        "cosine_vs_comfyui_comfy_kitchen": cos_wan_mx,
        "max_abs_diff_vs_comfyui": diff_wan_mx,
    }
    print("  ->", json.dumps(results["wan22_mxfp8_vs_comfyui"], indent=2))

    del dm, patcher
    gc.collect()
    torch.cuda.empty_cache()
    return results


def run_two_gpu_suite(budget_gib: float = 48.0) -> dict[str, Any]:
    import torch

    vis = [u.strip() for u in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if u.strip()]
    if len(vis) < 2:
        raise RuntimeError(f"Expected >= 2 GPUs in CUDA_VISIBLE_DEVICES, got {vis!r}")

    z_bf16 = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
    sigmas = [1.0, 0.75, 0.50, 0.25, 0.0]

    with spawn_dinkster_daemon(budget_gib=budget_gib, cli_bin=CLI_BIN) as client:
        print(f"[v12] Suite 5: Blanket 2-GPU UniversalMultiGpuEngine on NextDiT ({vis})...")
        torch.manual_seed(7777)
        x_cfg = torch.randn(1, 16, 128, 128, dtype=torch.float32)
        pos_ctx = torch.randn(1, 64, 2560, dtype=torch.float32)
        neg_ctx = torch.randn(1, 64, 2560, dtype=torch.float32)

        # Warm 1-GPU & 2-GPU Guidance (split-CFG across 2 GPUs!)
        _ = client.diffusion_sample(
            z_bf16, x_cfg, pos_ctx, sigmas, neg_context=neg_ctx, cfg=4.0, num_gpus=1
        )
        r_1gpu_cfg = client.diffusion_sample(
            z_bf16, x_cfg, pos_ctx, sigmas, neg_context=neg_ctx, cfg=4.0, num_gpus=1
        )

        _ = client.diffusion_sample(
            z_bf16,
            x_cfg,
            pos_ctx,
            sigmas,
            neg_context=neg_ctx,
            cfg=4.0,
            num_gpus=2,
            mgpu_mode="guidance",
        )
        r_2gpu_cfg = client.diffusion_sample(
            z_bf16,
            x_cfg,
            pos_ctx,
            sigmas,
            neg_context=neg_ctx,
            cfg=4.0,
            num_gpus=2,
            mgpu_mode="guidance",
        )
        cos_cfg, diff_cfg = _cos_and_diff(
            r_1gpu_cfg.tensors["latent"].to_torch(),
            r_2gpu_cfg.tensors["latent"].to_torch(),
        )
        assert cos_cfg > 0.99999, f"NextDiT 2-GPU Guidance vs 1-GPU cos={cos_cfg}"

        # Spatial 2D MultiDiffusion Window scatter-gather (2x2 = 4 tiles across 2 GPUs!)
        x_win = torch.randn(1, 16, 160, 160, dtype=torch.float32)
        win_layers = [
            {
                "kind": "spatial_2d",
                "tile_h": 96,
                "tile_w": 96,
                "overlap_h": 32,
                "overlap_w": 32,
                "fuse": "pyramid",
            }
        ]
        sigmas_win = [1.0, 0.66, 0.33, 0.0]
        _ = client.diffusion_sample(
            z_bf16,
            x_win,
            pos_ctx,
            sigmas_win,
            cfg=1.0,
            num_gpus=1,
            window_layers=win_layers,
        )
        r_1gpu_win = client.diffusion_sample(
            z_bf16,
            x_win,
            pos_ctx,
            sigmas_win,
            cfg=1.0,
            num_gpus=1,
            window_layers=win_layers,
        )

        _ = client.diffusion_sample(
            z_bf16,
            x_win,
            pos_ctx,
            sigmas_win,
            cfg=1.0,
            num_gpus=2,
            mgpu_mode="window",
            window_layers=win_layers,
        )
        r_2gpu_win = client.diffusion_sample(
            z_bf16,
            x_win,
            pos_ctx,
            sigmas_win,
            cfg=1.0,
            num_gpus=2,
            mgpu_mode="window",
            window_layers=win_layers,
        )
        cos_win, diff_win = _cos_and_diff(
            r_1gpu_win.tensors["latent"].to_torch(),
            r_2gpu_win.tensors["latent"].to_torch(),
        )
        assert cos_win > 0.9999, f"NextDiT 2-GPU Window vs 1-GPU cos={cos_win}"

        out = {
            "cuda_visible_devices": vis,
            "family": r_2gpu_cfg.header["family"],
            "guidance_split_cfg": {
                "steps": 4,
                "latent_shape": [1, 16, 128, 128],
                "1gpu_exec_ms": float(r_1gpu_cfg.header["exec_ms"]),
                "2gpu_exec_ms": float(r_2gpu_cfg.header["exec_ms"]),
                "speedup_2gpu_vs_1gpu": float(r_1gpu_cfg.header["exec_ms"])
                / max(float(r_2gpu_cfg.header["exec_ms"]), 1e-6),
                "cosine_2gpu_vs_1gpu": cos_cfg,
                "max_abs_diff": diff_cfg,
            },
            "window_spatial_multidiffusion": {
                "steps": 3,
                "latent_shape": [1, 16, 160, 160],
                "num_tiles": 4,
                "1gpu_exec_ms": float(r_1gpu_win.header["exec_ms"]),
                "2gpu_exec_ms": float(r_2gpu_win.header["exec_ms"]),
                "speedup_2gpu_vs_1gpu": float(r_1gpu_win.header["exec_ms"])
                / max(float(r_2gpu_win.header["exec_ms"]), 1e-6),
                "cosine_2gpu_vs_1gpu": cos_win,
                "max_abs_diff": diff_win,
            },
        }
        print("  ->", json.dumps(out, indent=2))
        return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["single", "mgpu2"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "single":
        res = run_single_gpu_suites()
    else:
        res = run_two_gpu_suite()
    args.out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"[v12] Saved {args.mode} results to {args.out}")


if __name__ == "__main__":
    main()
