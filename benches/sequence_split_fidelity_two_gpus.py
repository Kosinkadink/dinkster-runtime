"""Compare what MiniMax-H3 sequence splits produce on two CUDA devices with one device.

This measures fidelity only: how close the output of a requested Ulysses or Ring split
is to the same sample on one device. Whether the rank selection chooses a split is a
separate question, which `rank_selection_two_gpus.py` answers.

Each sample prints one JSON line with the digest of its video latent and, for a split,
its closeness to the one-device latent. The latents are written to `--out`, so a second
run can be compared with the first by `--against`: run the same script with another
build of the runtime to tell whether a change moved a split's output.

    CUDA_VISIBLE_DEVICES=<a>,<b> python benches/sequence_split_fidelity_two_gpus.py \
        --models ~/Models --conditioning <dir> --out after [--against before]

It uses only calls that the runtime had before and after the shared rank selection, so
both builds run it unchanged. `--conditioning` is the directory
`rank_selection_two_gpus.py` reads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import dinkster_runtime as runtime
import numpy as np

GIB = 1 << 30


def closeness(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return {
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
        "max_abs_diff": float(np.abs(x - y).max()),
        "relative_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True)
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--out", required=True, help="directory for the latents and results")
    parser.add_argument("--against", help="the --out directory of an earlier run")
    parser.add_argument("--model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--lora",
                        default="loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    parser.add_argument("--sizes", default="1280x720x17x93,640x384x17x93,1280x720x33x187",
                        type=lambda text: text.split(","),
                        help="width x height x latent frames x audio frames of each sample")
    parser.add_argument("--splits", default="sequence,ring,ring_fp8",
                        type=lambda text: text.split(","))
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    models, given, out = Path(args.models), Path(args.conditioning), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    text = memoryview(np.fromfile(given / "text.raw", "f").reshape(-1, 5120))
    tags = (given / "tags.raw").read_bytes()
    image = memoryview(np.fromfile(given / "image.raw", "f").reshape(1, 24, 1, 40, 40))
    capacity = runtime.cuda_device_capacity(0)
    backends = tuple(
        runtime.DinksterBackend(device_ordinal=ordinal, budget_gib=capacity / GIB)
        for ordinal in range(2)
    )
    engine = runtime.DinksterDiffusionSampler(
        models / args.model, backends=backends, adapters=[(models / args.lora, 1.0)]
    )
    results: list[dict[str, Any]] = []
    try:
        for size in args.sizes:
            width, height, frames, audio = (int(n) for n in size.split("x"))
            single: np.ndarray | None = None
            for split in ("single", *args.splits):
                ran: list[tuple[Any, ...]] = []
                video, _ = engine.sample_av(
                    text, None, positive_tags=tags, positive_images=(image,), frames=frames,
                    height=height // 16, width=width // 16, audio_frames=audio,
                    seed=args.seed, steps=args.steps, cfg=1.0, sampler="res_multistep",
                    attention="auto_exact", strategy="auto" if split == "single" else split,
                    granted_devices=1 if split == "single" else 2,
                    dispatch=lambda *seen, record_dispatch=ran.append: record_dispatch(seen),
                )
                latent = np.asarray(video).copy()
                # Either build reports the ranks and the split first, whatever follows.
                seen = ran[0][0] if len(ran[0]) == 1 else ran[0]
                record: dict[str, Any] = {
                    "size": size, "split": split, "ran": [seen[0], seen[1]],
                    "finite": bool(np.isfinite(latent).all()),
                    "sha256": hashlib.sha256(latent.tobytes()).hexdigest()[:16],
                }
                if split == "single":
                    single = latent
                elif single is not None:
                    record["against_one_device"] = closeness(latent, single)
                name = f"{size}-{split}.f32"
                latent.tofile(out / name)
                if args.against:
                    before = np.fromfile(Path(args.against) / name, "f").reshape(latent.shape)
                    record["against_earlier_run"] = {
                        "same_bytes": bool(np.array_equal(before, latent)),
                        **closeness(latent, before),
                    }
                results.append(record)
                print(json.dumps(record), flush=True)
    finally:
        engine.close()
        for backend in backends:
            backend.close()
    (out / "results.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
