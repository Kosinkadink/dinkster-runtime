#!/usr/bin/env python3
"""MiniMax-H3 through `dinkster-cli serve` from a process that cannot import torch.

Encodes a prompt with the Qwen3-VL text encoder, evaluates the DiT twice on a video latent of
6 x 20 x 32 with audio, decodes the DiT's video and audio outputs twice each with the two VAE
decoders (18 frames of 512x320 and 24000 stereo samples), and encodes the prompt again, all
through the daemon. It does so once with the whole card and once with a device budget that
holds neither the text encoder nor the DiT whole, and checks that the outputs are finite, that
a repeated call returns the same bytes, that the small budget returns the same bytes as the
whole card, and that the daemon never held more device memory than its budget.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.modules["torch"] = None  # `import torch` now raises ImportError in this process

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "python"))

import numpy as np  # noqa: E402

import dinkster_runtime as dr  # noqa: E402

PROMPT = (
    "Vaporwave title sequence look: pink and blue gradient palette, chrome palm trees, "
    "lo-fi retro atmosphere. Audio: slow drum machine with soft synth bass."
)
STATUS_KEYS = ("budget_bytes", "allocated_vmm_bytes", "model_allocated_vmm_bytes", "peak_vmm_bytes")


def brief(status: dict) -> dict:
    out = {k: status.get(k) for k in STATUS_KEYS}
    out["stages"] = [{"kind": s.get("kind"), "is_parked": s.get("is_parked")} for s in status.get("stages", [])]
    return out


def run_level(cli: Path, models: Path, budget_gib: float) -> tuple[dict, dict]:
    te = models / "text_encoders" / "ComfyUI2" / "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"
    dit = models / "diffusion_models" / "ComfyUI2" / "minimax_h3_fl2va_pruned_int8_convrot.safetensors"
    video_vae = models / "vae" / "minimax_h3_video_vae_fp16.safetensors"
    audio_vae = models / "vae" / "minimax_h3_audio_vae_fp32.safetensors"
    rng = np.random.default_rng(1)
    video = rng.standard_normal((24, 6, 20, 32), dtype=np.float32)
    audio = rng.standard_normal((32, 2, 30), dtype=np.float32)
    info: dict = {"budget_gib": budget_gib}
    outs: dict = {}
    daemon = dr.DinksterDaemonProcess(budget_gib=budget_gib, cli_bin=cli)
    client = daemon.start()
    try:
        began = time.perf_counter()
        enc = client.encode_text("qwen3_vl", te, prompt=PROMPT)
        info["encode_s"] = time.perf_counter() - began
        outs["hidden"] = enc.tensors["hidden_states"].to_numpy()
        tags = enc.tensors["modality_tags"].to_numpy()
        info["after_encode"] = brief(client.status())
        for n in range(2):
            began = time.perf_counter()
            resp = client.forward_diffusion(
                "minimax_h3",
                dit,
                [
                    dr.WireTensor.from_array("video", video, stream="comfy.LATENT.video"),
                    dr.WireTensor.from_array("audio", audio, stream="comfy.LATENT.audio"),
                    dr.WireTensor.from_array("qwen_hidden", outs["hidden"], stream="comfy.CONDITIONING"),
                    dr.WireTensor.from_array("modality_tags", tags, stream="comfy.CONDITIONING"),
                ],
                sigma=0.65,
            )
            info[f"forward_{n}_s"] = time.perf_counter() - began
            outs[f"video_{n}"] = resp.streams["comfy.LATENT.video"].to_numpy()
            outs[f"audio_{n}"] = resp.streams["comfy.LATENT.audio"].to_numpy()
        info["after_forward"] = brief(client.status())
        for n in range(2):
            began = time.perf_counter()
            resp = client.vae_decode("minimax_video_vae", video_vae, outs["video_0"])
            info[f"decode_video_{n}_s"] = time.perf_counter() - began
            outs[f"frames_{n}"] = resp.streams["comfy.IMAGE"].to_numpy()
            began = time.perf_counter()
            resp = client.vae_decode("minimax_audio_vae", audio_vae, outs["audio_0"])
            info[f"decode_audio_{n}_s"] = time.perf_counter() - began
            outs[f"waveform_{n}"] = resp.streams["comfy.AUDIO"].to_numpy()
        info["decoded_shapes"] = {"frames": list(outs["frames_0"].shape), "waveform": list(outs["waveform_0"].shape)}
        info["after_decode"] = brief(client.status())
        began = time.perf_counter()
        again = client.encode_text("qwen3_vl", te, prompt=PROMPT)
        info["encode_again_s"] = time.perf_counter() - began
        outs["hidden_again"] = again.tensors["hidden_states"].to_numpy()
        info["after_encode_again"] = brief(client.status())
    finally:
        daemon.stop()
    return info, outs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cli", required=True, help="path to the dinkster-cli binary")
    ap.add_argument("--models-dir", default="/home/kosin/Dinkster/Models")
    ap.add_argument("--small-budget-gib", type=float, default=8.0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.environ.setdefault("DK_TOKENIZER_DIR", str(REPO / "assets" / "tokenizer"))

    failures: list[str] = []
    levels: dict = {}
    outputs: dict = {}
    small_tag = f"{args.small_budget_gib:g}_gib"
    for tag, budget in (("whole_card", 90.0), (small_tag, args.small_budget_gib)):
        info, outs = run_level(Path(args.cli), Path(args.models_dir), budget)
        info["finite_and_nonzero"] = {
            k: bool(np.isfinite(v).all() and np.abs(v).max() > 0) for k, v in outs.items()
        }
        info["repeated_call_max_abs_difference"] = {
            "video": float(np.abs(outs["video_1"] - outs["video_0"]).max()),
            "audio": float(np.abs(outs["audio_1"] - outs["audio_0"]).max()),
            "frames": float(np.abs(outs["frames_1"] - outs["frames_0"]).max()),
            "waveform": float(np.abs(outs["waveform_1"] - outs["waveform_0"]).max()),
            "hidden": float(np.abs(outs["hidden_again"] - outs["hidden"]).max()),
        }
        if not all(info["finite_and_nonzero"].values()):
            failures.append(f"{tag}: invalid outputs {info['finite_and_nonzero']}")
        if any(info["repeated_call_max_abs_difference"].values()):
            failures.append(f"{tag}: a repeated call differed {info['repeated_call_max_abs_difference']}")
        for when in ("after_encode", "after_forward", "after_decode", "after_encode_again"):
            if info[when]["peak_vmm_bytes"] > info[when]["budget_bytes"]:
                failures.append(f"{tag}: {when} peak device memory above the budget")
        levels[tag] = info
        outputs[tag] = outs
    against_whole_card = {
        k: float(np.abs(outputs[small_tag][k] - v).max()) for k, v in outputs["whole_card"].items()
    }
    if any(against_whole_card.values()):
        failures.append(f"{small_tag} differs from whole_card: {against_whole_card}")
    if sys.modules.get("torch") is not None:
        failures.append("torch was imported")

    head = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    receipt = {
        "test": "MiniMax-H3 text encoder, DiT and VAE decoders through dinkster-cli serve from a process without torch",
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": " ".join(sys.argv),
        "dinkster_runtime_commit": head,
        "levels": levels,
        "small_budget_against_whole_card_max_abs_difference": against_whole_card,
        "failures": failures,
        "passed": not failures,
    }
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(receipt, indent=1) + "\n")
    print(("PASSED" if not failures else "FAILED " + "; ".join(failures)), "->", out_path)
    sys.exit(0 if not failures else 1)


if __name__ == "__main__":
    main()
