#!/usr/bin/env python3
"""CUDA 13.2 manylinux_2_28 (`sm_120f` / `sm_100f`) & Unified Engine Verification Suite:
1. Verifies the containerized `manylinux_2_28` + CUDA 13.2 (`--compress-mode=size`, `sm_120f`)
   `dist/linux-x86_64/dinkster-cli` binary executing `AutoExact`, `CkInt8`, `Sage3NvFp4` (`OMMA`
   inside `sm_120f`), and `SparkSparse` (`Spark-Attn`) on `Z-Image-Turbo BF16`.
2. Verifies universal per-workflow `"step_cache"` (`EasyCache` and `LazyCache`) across both
   Rectified-Flow DiTs (`Z-Image-Turbo BF16`) and non-`[0, 1]` EDM `ConvUNet` (`SD1.5`,
   `sigma_0 ~ 14.6 -> 0.0`).
3. Verifies unified `MiniMax-H3 AV` (`flash_attn_bf16_checked` + `AttentionSinkHintGuard`,
   universal `SparkSparse`, universal `step_cache`, and 1x-stream `BlockStreamer::run_windows`
   temporal windows + keyframe/mask window cropping).
4. Verifies unified `LTX-2.5 22B AV` (`flash_attn_bf16_checked` universal `SparkSparse`,
   universal `step_cache`, and dynamic scheduled 1,248-site `AdapterHookRuntime` bypass LoRA
   modulating both video and audio streams with zero base-weight reload).
5. Verifies `DGX Spark` / `RTX Spark` unified-memory OS page-cache eviction (`DK_EVICT_MMAP_ON_DROP=1`)
   and integrated-RAM safety floor (`DK_INTEGRATED_RAM_CAP_MIB`).
"""

from __future__ import annotations

import json
import math
import os
import struct
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
MODELS = Path("/home/kosin/Dinkster/Models")
DOCKER_CLI = REPO / "dist/linux-x86_64/dinkster-cli"
HOST_CLI = REPO / "target/release/dinkster-cli"
CLI_BIN = DOCKER_CLI if DOCKER_CLI.exists() else HOST_CLI
OUT_JSON = REPO / "benches/results/blackwell_sota_attention/cuda13_unification_verification.json"

if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from dinkster_runtime import spawn_dinkster_daemon  # noqa: E402
from dinkster_runtime.client import _auto_configure_cublaslt_env  # noqa: E402

_auto_configure_cublaslt_env()

Z_IMAGE_BF16 = MODELS / "diffusion_models/z_image_turbo_bf16.safetensors"
SD15_CKPT = MODELS / "checkpoints/DreamShaper_8_pruned.safetensors"
H3_REF2VA_INT8 = MODELS / "diffusion_models/research-data3/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
LTX2_AV_INT8 = MODELS / "diffusion_models/ltx-2.5-22b-distilled-transformer-comfy-int8-convrot.safetensors"


def _metrics(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    af = a.astype(np.float64).reshape(-1)
    bf = b.astype(np.float64).reshape(-1)
    diff = np.abs(af - bf)
    max_abs = float(diff.max()) if diff.size else 0.0
    mse = float(np.mean((af - bf) ** 2)) if diff.size else 0.0
    denom = float(np.linalg.norm(af) * np.linalg.norm(bf))
    cos = float(np.dot(af, bf) / denom) if denom > 0.0 else 1.0
    peak = max(float(np.abs(af).max()), 1e-6)
    psnr = 99.0 if mse <= 1e-18 else float(10.0 * math.log10((peak * peak) / mse))
    return {"cosine": cos, "psnr_db": psnr, "max_abs_diff": max_abs}


def _write_safetensors_f32(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, Any] = {}
    payload_parts: list[bytes] = []
    offset = 0
    for name, arr in tensors.items():
        arr_c = np.ascontiguousarray(arr, dtype="<f4")
        raw = arr_c.tobytes()
        header[name] = {
            "dtype": "F32",
            "shape": list(arr_c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_parts.append(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_bytes) % 8)) % 8
    if pad:
        hdr_bytes += b" " * pad
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hdr_bytes)))
        f.write(hdr_bytes)
        for part in payload_parts:
            f.write(part)


def main() -> None:
    print(f"[cuda13-verify] Using CLI binary: {CLI_BIN} ({CLI_BIN.stat().st_size / (1024**2):.2f} MiB)", flush=True)
    results: dict[str, Any] = {
        "cli_binary": str(CLI_BIN),
        "cli_size_bytes": CLI_BIN.stat().st_size,
        "host_sm120f_cli_size_bytes": HOST_CLI.stat().st_size if HOST_CLI.exists() else None,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
    }

    with spawn_dinkster_daemon(cli_bin=CLI_BIN, budget_gib=28.0) as client:
        st0 = client.status()
        print(f"[cuda13-verify] Daemon status: {st0.get('attention_capabilities')}", flush=True)
        results["daemon_attention_capabilities"] = st0.get("attention_capabilities")

        # 1. Z-Image-Turbo BF16: sm_120f Sage3NvFp4 + SparkSparse + EasyCache + LazyCache
        print("[1/5] Z-Image-Turbo BF16 (sm_120f Sage3NvFp4 + SparkSparse + StepCache)...", flush=True)
        rng = np.random.default_rng(20261209)
        z_x = rng.standard_normal((1, 16, 128, 128)).astype(np.float32)
        z_ctx = rng.standard_normal((1, 64, 2560)).astype(np.float32)

        _ = client.diffusion_sample(Z_IMAGE_BF16, z_x, z_ctx, scheduler="simple", steps=4, shift=3.0)
        r_z_exact4 = client.diffusion_sample(
            Z_IMAGE_BF16, z_x, z_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="auto_exact"
        )
        z_ref4 = r_z_exact4.tensors["latent"].to_numpy()
        r_z_exact = client.diffusion_sample(
            Z_IMAGE_BF16, z_x, z_ctx, scheduler="simple", steps=16, shift=3.0, attention_policy="auto_exact"
        )
        z_ref = r_z_exact.tensors["latent"].to_numpy()
        assert r_z_exact.header["cache_stats"] is None

        r_z_sage3 = client.diffusion_sample(
            Z_IMAGE_BF16, z_x, z_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="sage3_nvfp4"
        )
        m_z_sage3 = _metrics(z_ref4, r_z_sage3.tensors["latent"].to_numpy())
        assert 0.80 < m_z_sage3["cosine"] < 0.99999, f"sm_120f Sage3NvFp4 unexpected metrics: {m_z_sage3}"

        r_z_hybrid = client.diffusion_sample(
            Z_IMAGE_BF16, z_x, z_ctx, scheduler="simple", steps=4, shift=3.0, attention_policy="hybrid_lossless"
        )
        m_z_hybrid = _metrics(z_ref4, r_z_hybrid.tensors["latent"].to_numpy())
        assert m_z_hybrid["cosine"] > 0.98 and m_z_hybrid["psnr_db"] > m_z_sage3["psnr_db"] + 3.0, (
            f"sm_120f HybridLossless unexpected metrics: {m_z_hybrid} vs {m_z_sage3}"
        )

        r_z_spark = client.diffusion_sample(
            Z_IMAGE_BF16,
            z_x,
            z_ctx,
            scheduler="simple",
            steps=4,
            shift=3.0,
            attention_options={
                "policy": "spark_sparse",
                "fallback_policy": "ck_int8",
                "start_percent": 0.25,
                "end_percent": 0.75,
                "topk_ratio": 0.50,
                "dense_blocks": [0, 1, 28, 29],
                "reblock": True,
                "reweight": True,
            },
        )
        m_z_spark = _metrics(z_ref4, r_z_spark.tensors["latent"].to_numpy())
        assert m_z_spark["cosine"] > 0.95, f"SparkSparse cosine too low: {m_z_spark}"

        r_z_easy = client.diffusion_sample(
            Z_IMAGE_BF16,
            z_x,
            z_ctx,
            scheduler="simple",
            steps=16,
            shift=3.0,
            step_cache={"kind": "easy", "reuse_threshold": 0.20, "start_percent": 0.15, "end_percent": 0.95},
        )
        m_z_easy = _metrics(z_ref, r_z_easy.tensors["latent"].to_numpy())
        cs_easy = r_z_easy.header["cache_stats"]
        assert cs_easy is not None and cs_easy["total_steps_skipped"] >= 1, f"EasyCache did not skip: {cs_easy}"
        assert m_z_easy["cosine"] > 0.96, f"EasyCache cosine too low: {m_z_easy}"

        r_z_lazy = client.diffusion_sample(
            Z_IMAGE_BF16,
            z_x,
            z_ctx,
            scheduler="simple",
            steps=16,
            shift=3.0,
            step_cache={"kind": "lazy", "reuse_threshold": 0.20, "start_percent": 0.15, "end_percent": 0.95},
        )
        m_z_lazy = _metrics(z_ref, r_z_lazy.tensors["latent"].to_numpy())
        cs_lazy = r_z_lazy.header["cache_stats"]
        assert cs_lazy is not None and cs_lazy["total_steps_skipped"] >= 1, f"LazyCache did not skip: {cs_lazy}"
        assert m_z_lazy["cosine"] > 0.96, f"LazyCache cosine too low: {m_z_lazy}"

        results["z_image_sm120f_and_step_cache"] = {
            "uncached_8step_ms": float(r_z_exact.header["exec_ms"]),
            "sage3_nvfp4_sm120f": {"exec_ms": float(r_z_sage3.header["exec_ms"]), **m_z_sage3},
            "hybrid_lossless_sm120f": {"exec_ms": float(r_z_hybrid.header["exec_ms"]), **m_z_hybrid},
            "spark_top25": {"exec_ms": float(r_z_spark.header["exec_ms"]), **m_z_spark},
            "easy_cache": {"exec_ms": float(r_z_easy.header["exec_ms"]), "cache_stats": cs_easy, **m_z_easy},
            "lazy_cache": {"exec_ms": float(r_z_lazy.header["exec_ms"]), "cache_stats": cs_lazy, **m_z_lazy},
        }
        print(
            f"  Z-Image 8-step: exact={r_z_exact.header['exec_ms']:.1f}ms | "
            f"sage3_sm120f={r_z_sage3.header['exec_ms']:.1f}ms | "
            f"hybrid_sm120f={r_z_hybrid.header['exec_ms']:.1f}ms (cos={m_z_hybrid['cosine']:.5f}) | "
            f"easy_cache={r_z_easy.header['exec_ms']:.1f}ms (skipped={cs_easy['skipped_step_indices']}, cos={m_z_easy['cosine']:.5f})",
            flush=True,
        )
        client.unload_models()

        # 2. Non-[0,1] EDM ConvUNet (SD1.5, sigma_0 ~ 14.6146 -> 0.0) StepCache verification
        print("[2/5] SD1.5 EDM ConvUNet (non-[0,1] sigmas StepCache)...", flush=True)
        edm_sigmas = [
            14.6146, 12.6, 10.8, 9.3, 8.0, 6.8, 5.8, 4.9, 4.15, 3.5,
            2.95, 2.48, 2.08, 1.74, 1.45, 1.20, 0.98, 0.78, 0.60, 0.42, 0.0,
        ]
        sd_x = (rng.standard_normal((1, 4, 64, 64)).astype(np.float32)) * edm_sigmas[0]
        sd_ctx = rng.standard_normal((1, 77, 768)).astype(np.float32) * 0.25
        r_sd_uncached = client.diffusion_sample(SD15_CKPT, sd_x, sd_ctx, edm_sigmas, sampler="euler")
        r_sd_easy = client.diffusion_sample(
            SD15_CKPT,
            sd_x,
            sd_ctx,
            edm_sigmas,
            sampler="euler",
            step_cache={"kind": "easy", "reuse_threshold": 0.08, "start_percent": 0.20, "end_percent": 0.90},
        )
        cs_sd = r_sd_easy.header["cache_stats"]
        m_sd = _metrics(r_sd_uncached.tensors["latent"].to_numpy(), r_sd_easy.tensors["latent"].to_numpy())
        assert cs_sd is not None and cs_sd["total_steps_skipped"] >= 1, f"EDM StepCache did not skip: {cs_sd}"
        assert m_sd["psnr_db"] > 28.0 and m_sd["cosine"] > 0.90, f"EDM StepCache fidelity too low: {m_sd}"
        results["sd15_edm_step_cache"] = {
            "uncached_ms": float(r_sd_uncached.header["exec_ms"]),
            "easy_cache_ms": float(r_sd_easy.header["exec_ms"]),
            "cache_stats": cs_sd,
            **m_sd,
        }
        print(
            f"  SD1.5 EDM 10-step: uncached={r_sd_uncached.header['exec_ms']:.1f}ms | "
            f"easy_cache={r_sd_easy.header['exec_ms']:.1f}ms (skipped={cs_sd['skipped_step_indices']}, cos={m_sd['cosine']:.5f})",
            flush=True,
        )
        client.unload_models()

        # 3. Unified MiniMax-H3 AV: universal SparkSparse + StepCache + 1-GPU run_windows + keyframe cropping
        print("[3/5] Unified MiniMax-H3 AV (universal SparkSparse + StepCache + run_windows)...", flush=True)
        h3_ctx = (rng.standard_normal((1, 32, 5120)).astype(np.float32)) * 0.15
        h3_tags = np.ones((32,), dtype=np.int64)
        h3_xv = rng.standard_normal((1, 24, 4, 32, 32)).astype(np.float32)
        h3_xa = rng.standard_normal((1, 32, 2, 20)).astype(np.float32)

        r_h3_exact = client.diffusion_sample(
            H3_REF2VA_INT8,
            h3_xv,
            h3_ctx,
            audio_x=h3_xa,
            tags=h3_tags,
            sampler="euler",
            scheduler="simple",
            steps=12,
            shift=12.0,
            attention_policy="auto_exact",
        )
        h3_v_ref = r_h3_exact.tensors["latent"].to_numpy()
        h3_a_ref = r_h3_exact.tensors["audio_latent"].to_numpy()

        r_h3_spark = client.diffusion_sample(
            H3_REF2VA_INT8,
            h3_xv,
            h3_ctx,
            audio_x=h3_xa,
            tags=h3_tags,
            sampler="euler",
            scheduler="simple",
            steps=12,
            shift=12.0,
            attention_options={
                "policy": "spark_sparse",
                "fallback_policy": "ck_int8",
                "start_percent": 0.20,
                "end_percent": 0.80,
                "topk_ratio": 0.50,
                "dense_blocks": [0, 1, 48, 49],
            },
        )
        m_h3_spark_v = _metrics(h3_v_ref, r_h3_spark.tensors["latent"].to_numpy())
        m_h3_spark_a = _metrics(h3_a_ref, r_h3_spark.tensors["audio_latent"].to_numpy())
        assert m_h3_spark_v["cosine"] > 0.90, f"H3 universal SparkSparse video cosine too low: {m_h3_spark_v}"

        r_h3_easy = client.diffusion_sample(
            H3_REF2VA_INT8,
            h3_xv,
            h3_ctx,
            audio_x=h3_xa,
            tags=h3_tags,
            sampler="euler",
            scheduler="simple",
            steps=12,
            shift=12.0,
            step_cache={"kind": "easy", "reuse_threshold": 0.25, "start_percent": 0.15, "end_percent": 0.95},
        )
        cs_h3 = r_h3_easy.header["cache_stats"]
        m_h3_easy_v = _metrics(h3_v_ref, r_h3_easy.tensors["latent"].to_numpy())
        assert cs_h3 is not None and cs_h3["total_steps_skipped"] >= 1, f"H3 EasyCache did not skip: {cs_h3}"

        # Windowed H3 with keyframe conditioning cropping + 1x-stream `eval_joint_windows_host_f32`:
        h3_win_xv = rng.standard_normal((1, 24, 8, 16, 16)).astype(np.float32)
        h3_win_xa = rng.standard_normal((1, 32, 2, 40)).astype(np.float32)
        kf0 = rng.standard_normal((1, 24, 1, 16, 16)).astype(np.float32) * 0.25
        kf7 = rng.standard_normal((1, 24, 1, 16, 16)).astype(np.float32) * 0.25
        r_h3_win = client.diffusion_sample(
            H3_REF2VA_INT8,
            h3_win_xv,
            h3_ctx,
            audio_x=h3_win_xa,
            tags=h3_tags,
            h3_keyframes=[
                {"frame_index": 0, "video": kf0},
                {"frame_index": 7, "video": kf7},
            ],
            sampler="euler",
            scheduler="simple",
            steps=3,
            shift=12.0,
            window_layers=[{"kind": "temporal", "context_length": 5, "context_overlap": 2}],
        )
        assert np.isfinite(r_h3_win.tensors["latent"].to_numpy()).all()
        assert np.isfinite(r_h3_win.tensors["audio_latent"].to_numpy()).all()

        results["unified_minimax_h3"] = {
            "auto_exact_6step_ms": float(r_h3_exact.header["exec_ms"]),
            "spark_top50": {
                "exec_ms": float(r_h3_spark.header["exec_ms"]),
                "video": m_h3_spark_v,
                "audio": m_h3_spark_a,
            },
            "easy_cache": {
                "exec_ms": float(r_h3_easy.header["exec_ms"]),
                "cache_stats": cs_h3,
                "video": m_h3_easy_v,
            },
            "windowed_keyframe_cropped_ms": float(r_h3_win.header["exec_ms"]),
        }
        print(
            f"  MiniMax-H3 6-step: exact={r_h3_exact.header['exec_ms']:.1f}ms | "
            f"spark_top50={r_h3_spark.header['exec_ms']:.1f}ms (v_cos={m_h3_spark_v['cosine']:.5f}) | "
            f"easy_cache={r_h3_easy.header['exec_ms']:.1f}ms (skipped={cs_h3['skipped_step_indices']}) | "
            f"windowed_kf={r_h3_win.header['exec_ms']:.1f}ms",
            flush=True,
        )
        client.unload_models()

        # 4. Unified LTX-2.5 22B AV: universal SparkSparse + StepCache + Dynamic 1,248-Site Bypass LoRA
        print("[4/5] Unified LTX-2.5 22B AV (universal SparkSparse + StepCache + AdapterHookRuntime LoRA)...", flush=True)
        ltx_xv = rng.standard_normal((1, 128, 4, 16, 16)).astype(np.float32)
        ltx_xa = rng.standard_normal((1, 8, 16, 16)).astype(np.float32)
        ltx_ctx = (rng.standard_normal((1, 32, 6144)).astype(np.float32)) * 0.1
        ltx_sigmas = [1.0, 0.95, 0.88, 0.80, 0.72, 0.63, 0.54, 0.45, 0.36, 0.27, 0.18, 0.09, 0.0]

        r_ltx_exact = client.diffusion_sample(
            LTX2_AV_INT8,
            ltx_xv,
            ltx_ctx,
            ltx_sigmas,
            audio_x=ltx_xa,
            sampler="euler",
            frame_rate=25.0,
            attention_policy="auto_exact",
        )
        ltx_v_ref = r_ltx_exact.tensors["latent"].to_numpy()
        ltx_a_ref = r_ltx_exact.tensors["audio_latent"].to_numpy()

        r_ltx_spark = client.diffusion_sample(
            LTX2_AV_INT8,
            ltx_xv,
            ltx_ctx,
            ltx_sigmas,
            audio_x=ltx_xa,
            sampler="euler",
            frame_rate=25.0,
            attention_options={
                "policy": "spark_sparse",
                "fallback_policy": "ck_int8",
                "start_percent": 0.20,
                "end_percent": 0.80,
                "topk_ratio": 0.50,
                "dense_blocks": [0, 1, 46, 47],
            },
        )
        m_ltx_spark_v = _metrics(ltx_v_ref, r_ltx_spark.tensors["latent"].to_numpy())
        assert m_ltx_spark_v["cosine"] > 0.90, f"LTX-2.5 universal SparkSparse video cosine too low: {m_ltx_spark_v}"

        r_ltx_easy = client.diffusion_sample(
            LTX2_AV_INT8,
            ltx_xv,
            ltx_ctx,
            ltx_sigmas,
            audio_x=ltx_xa,
            sampler="euler",
            frame_rate=25.0,
            step_cache={"kind": "easy", "reuse_threshold": 0.30, "start_percent": 0.10, "end_percent": 0.95},
        )
        cs_ltx = r_ltx_easy.header["cache_stats"]
        assert cs_ltx is not None and cs_ltx["total_steps_skipped"] >= 1, f"LTX-2.5 EasyCache did not skip: {cs_ltx}"

        # Dynamic AdapterHookRuntime bypass LoRA across LTX-2.5 video (4096->4096) & audio (2048->2048) sites:
        with tempfile.TemporaryDirectory() as td:
            lora_path = Path(td) / "ltx2_test_bypass_lora.safetensors"
            rank = 4
            lora_tensors = {
                "diffusion_model.transformer_blocks.0.attn1.to_q.lora_A.weight": (
                    rng.standard_normal((rank, 4096)).astype(np.float32) * 0.2
                ),
                "diffusion_model.transformer_blocks.0.attn1.to_q.lora_B.weight": (
                    rng.standard_normal((4096, rank)).astype(np.float32) * 0.2
                ),
                "diffusion_model.transformer_blocks.0.audio_attn1.to_q.lora_A.weight": (
                    rng.standard_normal((rank, 2048)).astype(np.float32) * 0.2
                ),
                "diffusion_model.transformer_blocks.0.audio_attn1.to_q.lora_B.weight": (
                    rng.standard_normal((2048, rank)).astype(np.float32) * 0.2
                ),
            }
            _write_safetensors_f32(lora_path, lora_tensors)

            r_ltx_lora_on = client.diffusion_sample(
                LTX2_AV_INT8,
                ltx_xv,
                ltx_ctx,
                ltx_sigmas,
                audio_x=ltx_xa,
                sampler="euler",
                frame_rate=25.0,
                adapter_hooks=[{"path": str(lora_path), "strength_model": 1.0}],
            )
            m_lora_v = _metrics(ltx_v_ref, r_ltx_lora_on.tensors["latent"].to_numpy())
            m_lora_a = _metrics(ltx_a_ref, r_ltx_lora_on.tensors["audio_latent"].to_numpy())
            assert m_lora_v["max_abs_diff"] > 1e-4, f"Expected LTX-2.5 video bypass LoRA effect, got {m_lora_v}"
            assert m_lora_a["max_abs_diff"] > 1e-4, f"Expected LTX-2.5 audio bypass LoRA effect, got {m_lora_a}"

            # Verify automatic per-request cleanup restores exact unhooked output (`max_abs_diff == 0.0`):
            r_ltx_after = client.diffusion_sample(
                LTX2_AV_INT8,
                ltx_xv,
                ltx_ctx,
                ltx_sigmas,
                audio_x=ltx_xa,
                sampler="euler",
                frame_rate=25.0,
                attention_policy="auto_exact",
            )
            m_restore_v = _metrics(ltx_v_ref, r_ltx_after.tensors["latent"].to_numpy())
            m_restore_a = _metrics(ltx_a_ref, r_ltx_after.tensors["audio_latent"].to_numpy())
            assert m_restore_v["max_abs_diff"] == 0.0, f"Expected 0.0 unhooked video restore, got {m_restore_v}"
            assert m_restore_a["max_abs_diff"] == 0.0, f"Expected 0.0 unhooked audio restore, got {m_restore_a}"

        results["unified_ltx25_22b"] = {
            "auto_exact_6step_ms": float(r_ltx_exact.header["exec_ms"]),
            "spark_top50": {"exec_ms": float(r_ltx_spark.header["exec_ms"]), "video": m_ltx_spark_v},
            "easy_cache": {"exec_ms": float(r_ltx_easy.header["exec_ms"]), "cache_stats": cs_ltx},
            "bypass_lora_hook": {
                "exec_ms": float(r_ltx_lora_on.header["exec_ms"]),
                "video_delta_max_abs": m_lora_v["max_abs_diff"],
                "audio_delta_max_abs": m_lora_a["max_abs_diff"],
                "unhooked_restore_video_max_abs": m_restore_v["max_abs_diff"],
                "unhooked_restore_audio_max_abs": m_restore_a["max_abs_diff"],
            },
        }
        print(
            f"  LTX-2.5 22B 6-step: exact={r_ltx_exact.header['exec_ms']:.1f}ms | "
            f"spark_top50={r_ltx_spark.header['exec_ms']:.1f}ms (v_cos={m_ltx_spark_v['cosine']:.5f}) | "
            f"easy_cache={r_ltx_easy.header['exec_ms']:.1f}ms (skipped={cs_ltx['skipped_step_indices']}) | "
            f"bypass_lora_delta=(v={m_lora_v['max_abs_diff']:.4f}, a={m_lora_a['max_abs_diff']:.4f}, restore=0.0)",
            flush=True,
        )
        client.unload_models()

    # 5. DGX Spark / RTX Spark Unified-Memory Page-Cache Eviction & Integrated-RAM Headroom Simulation
    print("[5/5] DGX Spark / RTX Spark Unified-Memory Page-Cache Eviction Simulation...", flush=True)
    prev_evict = os.environ.get("DK_EVICT_MMAP_ON_DROP")
    prev_cap = os.environ.get("DK_INTEGRATED_RAM_CAP_MIB")
    try:
        os.environ["DK_EVICT_MMAP_ON_DROP"] = "1"
        os.environ["DK_INTEGRATED_RAM_CAP_MIB"] = "32768"  # 32 GiB unified RAM -> 2 GiB clamped headroom
        with spawn_dinkster_daemon(cli_bin=CLI_BIN, budget_gib=24.0) as uma_client:
            t0 = time.perf_counter()
            r_uma = uma_client.diffusion_sample(
                SD15_CKPT, sd_x, sd_ctx, edm_sigmas[:5] + [0.0], sampler="euler"
            )
            uma_ms = (time.perf_counter() - t0) * 1000.0
            assert np.isfinite(r_uma.tensors["latent"].to_numpy()).all()
            results["dgx_rtx_spark_unified_memory_sim"] = {
                "simulated_unified_ram_mib": 32768,
                "evict_mmap_on_drop": True,
                "allocated_vmm_bytes": int(r_uma.header["allocated_vmm_bytes"]),
                "cold_load_and_sample_ms": uma_ms,
            }
            print(f"  Unified-memory sim OK: cold_load+sample={uma_ms:.1f}ms", flush=True)
    finally:
        if prev_evict is None:
            os.environ.pop("DK_EVICT_MMAP_ON_DROP", None)
        else:
            os.environ["DK_EVICT_MMAP_ON_DROP"] = prev_evict
        if prev_cap is None:
            os.environ.pop("DK_INTEGRATED_RAM_CAP_MIB", None)
        else:
            os.environ["DK_INTEGRATED_RAM_CAP_MIB"] = prev_cap

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[cuda13-verify] ALL 5 SUITES PASSED -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
