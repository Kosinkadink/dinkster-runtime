#!/usr/bin/env python3
"""End-to-end check of MiniMax-H3 routed through `dinkster-inference` (`Part A.4`).

Verifies that `patch_dinkster_model` and `minimax_h3_comfy` (`route_minimax_h3_text_encoder`,
`route_minimax_h3_video_vae`, `route_minimax_h3_audio_vae`) resolve `dinkster_inference.*` host
modules when `ComfyUI` is absent from `sys.path`, run a full MiniMax-H3 text-to-video-with-audio
sampling + decode pipeline on one shared `PhysicalVmmPool` at both `whole_card` and `8 GiB`
device memory left, produce identical outputs across memory levels (`max_abs_difference == 0.0`),
and satisfy all pool invariants (`refused == 0`, `unclassified_bytes == 0`,
`kernel_fallback_bytes == 0`).
"""
from __future__ import annotations

import argparse
import atexit
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GIB = 1 << 30
HELD = ("weights_bytes", "weight_ring_bytes", "workspace_bytes", "library_bytes", "exportable_bytes", "unclassified_bytes", "spare_bytes")


def git_head(path: Path) -> str:
    return subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(8 << 20):
            h.update(chunk)
    return h.hexdigest()


def worker_run(
    inference_dir: str,
    models_dir: str,
    ffi_lib: str,
    steps: int,
    out_tensors_pt: str,
    out_json: str,
) -> None:
    os.environ["DINKSTER_FFI_LIB"] = ffi_lib
    # Put ONLY `dinkster_runtime` and `dinkster-inference` on `sys.path` (never stock `ComfyUI`).
    sys.path = [
        p
        for p in [str(REPO / "python"), str(Path(inference_dir).resolve())] + sys.path
        if "ComfyUI" not in p
    ]

    import torch
    import dinkster_inference.model_management as mm
    import dinkster_inference.nested_tensor as nested_tensor
    import dinkster_inference.sample as di_sample
    import dinkster_inference.samplers as di_samplers
    import dinkster_inference.sd as di_sd
    import dinkster_inference.utils as di_utils
    from dinkster_runtime.minimax_h3_comfy import (
        route_minimax_h3_audio_vae,
        route_minimax_h3_text_encoder,
        route_minimax_h3_video_vae,
    )
    from dinkster_runtime.patcher import _EngineResidency, _resolve_host_modules, patch_dinkster_model

    models = Path(models_dir).resolve()
    dit_ckpt = models / "diffusion_models" / "ComfyUI2" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    te_ckpt = models / "text_encoders" / "ComfyUI2" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    v_vae_ckpt = models / "vae" / "minimax_h3_video_vae_fp16.safetensors"
    a_vae_ckpt = models / "vae" / "minimax_h3_audio_vae_fp32.safetensors"

    # 1. Load models through `dinkster_inference.sd`
    raw_clip = di_sd.load_clip(
        ckpt_paths=[str(te_ckpt)],
        clip_type=di_sd.CLIPType.MINIMAX,
    )
    raw_model = di_sd.load_diffusion_model(str(dit_ckpt))
    v_sd, v_meta = di_utils.load_torch_file(str(v_vae_ckpt), return_metadata=True)
    a_sd, a_meta = di_utils.load_torch_file(str(a_vae_ckpt), return_metadata=True)
    raw_v_vae = di_sd.VAE(sd=v_sd, metadata=v_meta)
    raw_a_vae = di_sd.VAE(sd=a_sd, metadata=a_meta)

    patcher_mod_name = type(raw_model).__module__
    resolved_mm, resolved_pe, resolved_sh = _resolve_host_modules(raw_model)

    # 2. Route all 4 pieces through `dinkster-runtime`
    clip = route_minimax_h3_text_encoder(raw_clip, te_ckpt)
    model, dit_engine = patch_dinkster_model(raw_model, dit_ckpt, attn_mode="flash")
    video_vae = route_minimax_h3_video_vae(raw_v_vae, v_vae_ckpt)
    audio_vae = route_minimax_h3_audio_vae(raw_a_vae, a_vae_ckpt)
    backend = dit_engine.backend

    # 3. Encode prompt
    prompt_text = (
        "Vaporwave title sequence look: pink and blue gradient palette, chrome palm trees, "
        "lo-fi retro atmosphere. Audio: slow drum machine with soft synth bass."
    )
    tokens = clip.tokenize(prompt_text)
    cond = clip.encode_from_tokens_scheduled(tokens)
    pool_after_te = backend.pool_stats()

    # 4. Build initial joint AV latent matching MiniMaxH3ImageToVideo (512x320, 24 frames -> 1s)
    width, height, length = 512, 320, 24
    vid_t = ((length - 1) // 4) + 1
    lat_h, lat_w = height // 16, width // 16
    aud_t = max(1, round((length / 24.0) * (48000.0 / 1600.0)))
    v_empty = torch.zeros((1, 24, vid_t, lat_h, lat_w), dtype=torch.float32)
    a_empty = torch.zeros((1, 32, 2, aud_t), dtype=torch.float32)
    joint_latent = nested_tensor.NestedTensor((v_empty, a_empty))

    gen = torch.Generator(device="cpu").manual_seed(1)
    v_noise = torch.randn(v_empty.shape, generator=gen, dtype=torch.float32)
    a_noise = torch.randn(a_empty.shape, generator=gen, dtype=torch.float32)
    joint_noise = nested_tensor.NestedTensor((v_noise, a_noise))

    guider = di_samplers.CFGGuider(model)
    guider.set_conds(cond, [])
    guider.set_cfg(1.0)
    sampler = di_samplers.ksampler("res_multistep")
    sigmas = di_samplers.calculate_sigmas(model.get_model_object("model_sampling"), "simple", steps).cpu()

    t0 = time.perf_counter()
    with torch.inference_mode():
        sampled = guider.sample(
            joint_noise,
            joint_latent,
            sampler,
            sigmas,
            denoise_mask=None,
            callback=None,
            disable_pbar=True,
            seed=1,
        )
    torch.cuda.synchronize()
    sample_s = time.perf_counter() - t0
    pool_after_sample = backend.pool_stats()

    # 5. Decode video and audio through routed VAEs
    v_lat, a_lat = sampled.unbind()
    with torch.inference_mode():
        frames = video_vae.decode(v_lat)
        waveform = audio_vae.decode(a_lat).movedim(-1, 1)
    torch.cuda.synchronize()
    pool_end = backend.pool_stats()

    non_runtime_models = [
        type(getattr(ld.model, "model", ld.model)).__name__
        for ld in list(mm.current_loaded_models)
        if getattr(ld, "model", None) is not None and not isinstance(ld.model, _EngineResidency)
    ]

    torch.save(
        {
            "cond": cond[0][0].detach().float().cpu(),
            "v_lat": v_lat.detach().float().cpu(),
            "a_lat": a_lat.detach().float().cpu(),
            "frames": frames.detach().float().cpu(),
            "waveform": waveform.detach().float().cpu(),
        },
        out_tensors_pt,
    )

    Path(out_json).write_text(
        json.dumps(
            {
                "model_patcher_module": patcher_mod_name,
                "resolved_host_modules": [
                    resolved_mm.__name__,
                    resolved_pe.__name__,
                    resolved_sh.__name__,
                ],
                "shared_single_backend": (
                    clip._dinkster_runtime_engine.backend is backend
                    and video_vae._dinkster_runtime_engine.backend is backend
                    and audio_vae._dinkster_runtime_engine.backend is backend
                ),
                "num_resident_dit_blocks": dit_engine.num_resident_blocks,
                "sample_s": sample_s,
                "output_shapes": {
                    "conditioning": list(cond[0][0].shape),
                    "video_latent": list(v_lat.shape),
                    "audio_latent": list(a_lat.shape),
                    "frames": list(frames.shape),
                    "waveform": list(waveform.shape),
                },
                "finite_and_nonzero": {
                    k: bool(torch.isfinite(t).all().item() and t.abs().max().item() > 0.0)
                    for k, t in (
                        ("conditioning", cond[0][0]),
                        ("video_latent", v_lat),
                        ("audio_latent", a_lat),
                        ("frames", frames),
                        ("waveform", waveform),
                    )
                },
                "non_runtime_loaded_models": non_runtime_models,
                "pool_after_te": pool_after_te,
                "pool_after_sample": pool_after_sample,
                "pool_end": pool_end,
            },
            indent=1,
        )
        + "\n"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--inference-dir",
        default="/mnt/data2/agent-lanes/cuda-backend-neutral-20261210/dinkster-inference",
    )
    ap.add_argument("--models-dir", default="/home/kosin/Dinkster/Models")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--out-tensors", default="")
    args = ap.parse_args()

    if args.worker:
        worker_run(
            args.inference_dir,
            args.models_dir,
            args.ffi_lib,
            args.steps,
            args.out_tensors,
            args.out,
        )
        return

    import torch

    tmp = Path(tempfile.mkdtemp(prefix="dk_inference_route_"))
    # The workers' output tensors, about 70 MiB a run, are compared below and not kept.
    atexit.register(shutil.rmtree, tmp, ignore_errors=True)
    failures: list[str] = []

    def run_level(tag: str, left_gib: float | None):
        ballast = None
        if left_gib is not None:
            ballast = subprocess.Popen(
                [args.python, str(HERE / "ballast.py"), str(int(left_gib * GIB))],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            if not ballast.stdout.readline().startswith("ready"):
                raise RuntimeError(f"ballast failed to start for {tag}")
        j_out = tmp / f"{tag}.json"
        t_out = tmp / f"{tag}.pt"
        cmd = [
            args.python,
            str(Path(__file__).resolve()),
            "--worker",
            "--inference-dir",
            args.inference_dir,
            "--models-dir",
            args.models_dir,
            "--ffi-lib",
            args.ffi_lib,
            "--steps",
            str(args.steps),
            "--out-tensors",
            str(t_out),
            "--out",
            str(j_out),
        ]
        try:
            print("+", shlex.join(cmd), f"(left_gib={left_gib})", flush=True)
            subprocess.run(cmd, check=True)
        finally:
            if ballast is not None:
                ballast.stdin.close()
                ballast.wait(timeout=15)
        return json.loads(j_out.read_text()), torch.load(t_out, map_location="cpu")

    whole_info, whole_tensors = run_level("whole_card", None)
    eight_info, eight_tensors = run_level("8gib_left", 8.0)

    for tag, info in (("whole_card", whole_info), ("8gib_left", eight_info)):
        if not info["model_patcher_module"].startswith("dinkster_inference."):
            failures.append(f"{tag}: model_patcher_module={info['model_patcher_module']}")
        if not all(m.startswith("dinkster_inference.") for m in info["resolved_host_modules"]):
            failures.append(f"{tag}: resolved_host_modules={info['resolved_host_modules']}")
        if not info["shared_single_backend"]:
            failures.append(f"{tag}: pieces did not share one DinksterBackend")
        if not all(info["finite_and_nonzero"].values()):
            failures.append(f"{tag}: invalid outputs {info['finite_and_nonzero']}")
        if info["non_runtime_loaded_models"]:
            failures.append(f"{tag}: non-runtime loaded models {info['non_runtime_loaded_models']}")
        samples = [info["pool_after_te"], info["pool_after_sample"], info["pool_end"]]
        if info["pool_end"]["refused"]:
            failures.append(f"{tag}: refused={info['pool_end']['refused']}")
        if info["pool_end"]["kernel_fallback_bytes"]:
            failures.append(f"{tag}: kernel_fallback_bytes={info['pool_end']['kernel_fallback_bytes']}")
        for s in samples:
            if s["unclassified_bytes"]:
                failures.append(f"{tag}: unclassified_bytes={s['unclassified_bytes']}")
        beside = {s["context_allocated_bytes"] - sum(s[k] for k in HELD) for s in samples}
        if len(beside) != 1:
            failures.append(f"{tag}: context overhead varied: {sorted(beside)}")

    if eight_info["num_resident_dit_blocks"] >= 48:
        failures.append(f"8gib_left did not stream DiT blocks ({eight_info['num_resident_dit_blocks']})")

    against_whole_card = {}
    for k in ("cond", "v_lat", "a_lat", "frames", "waveform"):
        diff = float((eight_tensors[k] - whole_tensors[k]).abs().max().item())
        eq = diff == 0.0
        against_whole_card[k] = {"equal": eq, "max_abs_difference": diff}
        if not eq:
            failures.append(f"8gib_left vs whole_card {k}: max_abs_diff={diff}")

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    receipt = {
        "test": "MiniMax-H3 end-to-end route through dinkster-inference on the device memory system",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "dinkster_runtime_commit": git_head(REPO),
        "dinkster_inference_commit": git_head(Path(args.inference_dir)),
        "ffi_lib_sha256": sha256_file(Path(args.ffi_lib)),
        "levels": {
            "whole_card": whole_info,
            "8gib_left": eight_info,
        },
        "against_whole_card": against_whole_card,
        "failures": failures,
        "passed": not failures,
    }
    out_path.write_text(json.dumps(receipt, indent=1) + "\n")
    for line in failures:
        print("FAIL:", line)
    print("PASSED" if not failures else f"FAILED ({len(failures)})", "->", out_path)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
