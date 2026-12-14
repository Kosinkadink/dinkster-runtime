#!/usr/bin/env python3
"""Verifies causal 3D conv3d (`128x128` 8-warp Tensor Core implicit-GEMM) parity and decode
latency on Wan 2.1 VAE (`z=16`) and Wan 2.2 VAE (`z=48, patch_size=2`) against stock ComfyUI
PyTorch/cuDNN `comfy.sd.VAE`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path


def git_head(path: Path) -> str:
    return (
        subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        .stdout.strip()
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", type=int, default=5)
    args = ap.parse_args()

    os.environ["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
    repo_root = Path(__file__).resolve().parent.parent.parent
    sys.path.insert(0, str(repo_root / "python"))
    sys.path.insert(0, str(Path(args.comfy_dir).resolve()))

    import torch
    import comfy.sd
    import comfy.utils
    from dinkster_runtime import DinksterBackend, DinksterWanVaeEngine

    models_dir = Path(args.models_dir).resolve()
    cases = [
        {
            "name": "wan21_vae_bf16",
            "ckpt": models_dir / "vae" / "Wan2_1_VAE_bf16.safetensors",
            "shape": [1, 16, 6, 60, 104],  # 21 frames at 832x480
            "cosine_floor": 0.9995,
        },
        {
            "name": "wan22_vae_bf16",
            "ckpt": models_dir / "vae" / "wan2.2_vae.safetensors",
            "shape": [1, 48, 6, 30, 52],   # 21 frames at 832x480 (patch_size=2)
            "cosine_floor": 0.9995,
        },
    ]

    backend = DinksterBackend(80.0)
    results: dict[str, dict] = {}
    failures: list[str] = []

    for case in cases:
        ckpt = case["ckpt"]
        shape = case["shape"]
        gen = torch.Generator(device="cpu").manual_seed(12345)
        z_cpu = torch.randn(shape, generator=gen, dtype=torch.float32)

        # 1. Stock ComfyUI PyTorch/cuDNN reference + timing
        sd, meta = comfy.utils.load_torch_file(str(ckpt), return_metadata=True)
        comfy_vae = comfy.sd.VAE(sd=sd, metadata=meta, dtype=torch.bfloat16, device=torch.device("cuda:0"))
        del sd
        comfy_vae.first_stage_model.to("cuda:0")
        z_bf16 = z_cpu.to(device="cuda:0", dtype=torch.bfloat16).contiguous()

        with torch.inference_mode():
            ref_out = comfy_vae.first_stage_model.decode(z_bf16).detach().float().cpu()
            torch.cuda.synchronize()
            torch_times_ms: list[float] = []
            for _ in range(args.runs):
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = comfy_vae.first_stage_model.decode(z_bf16)
                torch.cuda.synchronize()
                torch_times_ms.append((time.perf_counter() - t0) * 1000.0)

        del comfy_vae
        torch.cuda.empty_cache()

        # 2. DinksterWanVaeEngine (`implicit_conv.cu` 128x128 8-warp Tensor Core causal conv3d)
        eng = DinksterWanVaeEngine(backend, ckpt)
        rt_out = eng.decode(z_bf16).detach().float().cpu()
        torch.cuda.synchronize()
        rt_times_ms: list[float] = []
        for _ in range(args.runs):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = eng.decode(z_bf16)
            torch.cuda.synchronize()
            rt_times_ms.append((time.perf_counter() - t0) * 1000.0)
        eng.close()
        del eng
        torch.cuda.empty_cache()

        a = rt_out.flatten().double()
        b = ref_out.flatten().double()
        cos = float(torch.nn.functional.cosine_similarity(a, b, dim=0).item())
        rel_rms = float(((a - b).norm() / b.norm().clamp_min(1e-12)).item())
        torch_med = statistics.median(torch_times_ms)
        rt_med = statistics.median(rt_times_ms)

        if cos < case["cosine_floor"]:
            failures.append(f"{case['name']}: cosine {cos:.6f} < floor {case['cosine_floor']:.6f}")

        results[case["name"]] = {
            "checkpoint": ckpt.name,
            "latent_shape": shape,
            "output_shape": list(rt_out.shape),
            "cosine_similarity_vs_torch_cudnn": cos,
            "relative_rms_error": rel_rms,
            "torch_cudnn_median_ms": torch_med,
            "runtime_median_ms": rt_med,
            "speedup_vs_torch_cudnn": torch_med / max(rt_med, 1e-6),
            "torch_cudnn_runs_ms": torch_times_ms,
            "runtime_runs_ms": rt_times_ms,
        }
        print(
            f"{case['name']}: cos={cos:.6f}, rel_rms={rel_rms:.5f}, "
            f"torch_cudnn={torch_med:.1f} ms vs runtime={rt_med:.1f} ms ({torch_med / rt_med:.2f}x)",
            flush=True,
        )

    pool_raw = backend._lib.dk_backend_pool_stats if hasattr(backend._lib, "dk_backend_pool_stats") else None
    del pool_raw

    receipt = {
        "test": "Wan 2.1 and Wan 2.2 causal 3D Video VAE conv3d (128x128 8-warp Tensor Core implicit-GEMM) parity and decode latency",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": git_head(repo_root),
        "comfyui_commit": git_head(Path(args.comfy_dir)),
        "ffi_lib_sha256": hashlib.sha256(Path(args.ffi_lib).read_bytes()).hexdigest(),
        "cases": results,
        "failures": failures,
        "passed": len(failures) == 0,
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=2) + "\n")
    if failures:
        for f in failures:
            print("FAIL:", f, file=sys.stderr)
        sys.exit(1)
    print("PASSED ->", out_path, flush=True)


if __name__ == "__main__":
    main()
