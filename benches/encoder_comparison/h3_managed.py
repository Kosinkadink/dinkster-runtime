"""Run the MiniMax pack's native H3 text-to-video path for one prompt and several text
conditionings of it, on one CUDA device, every call under grants.

The handles are the node pack's own: `NativeClip` encodes, `_Model` with the LoRA
samples, `NativeVAE` decodes the video and the audio. Each of those calls is planned,
granted and executed the way a worker that manages memory runs it. The script plays
the worker with the engine's `plan_for_invocation` and `invocation_grants`.

For each case of `--cases` the prompt is encoded here, and the sample is then repeated
with each `--cond name=dir`: the same prompt's conditioning from another encoder, read
from `dir/minimax-<case>-<prompt>-cond.f32`. Only the text rows differ between those
samples: the model, seed, sampler and decoders are the same.

Each sample writes its latents (float32), its frames (uint8) and its waveform (float32)
under `--out`, named `managed-<case>-<conditioning>`, and the conditioning encoded here
is written to `--out/cond` under the name the other side reads.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cases", nargs="+", default=["qwen_511"])
    parser.add_argument("--prompt", type=int, default=3)
    parser.add_argument("--cond", action="append", default=[], metavar="NAME=DIR")
    parser.add_argument("--repeat", action="store_true",
                        help="sample the first case's own conditioning a second time")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--frames", type=int, default=17, help="latent frames")
    parser.add_argument("--audio", type=int, default=93, help="audio latent frames")
    parser.add_argument(
        "--model", default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument(
        "--lora", default="loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    parser.add_argument(
        "--encoder", default="text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors")
    args = parser.parse_args()

    import dinkster_runtime as runtime
    import torch
    from dinkster_api.v1 import InvocationView, LocalAssetRef
    from dinkster_memory.reservations import invocation_grants, plan_for_invocation
    from dinkster_minimax import native
    from dinkster_pack_helpers import native_memory
    from dinkster_values import EncodedLatentTensor, EncodedMultiStreamLatent

    assert runtime.cuda_visible_device_count() == 1, "Expected one visible CUDA device"

    class Files:
        """Grants the script's own files, as the host grants a local model file."""

        def resolve_local(self, binding: str) -> tuple[Path, Any]:
            status = os.stat(binding)
            return Path(binding), (status.st_size, status.st_mtime_ns)

        def reconcile_local(self, binding: str) -> None:
            return None

    def asset(path: Path) -> Any:
        resolver = cast(Any, Files())
        return LocalAssetRef(str(path), path.name, path.stat().st_size, path.name, resolver=resolver)

    granted_calls = {"count": 0}

    @contextmanager
    def worker_call(plan: Callable[..., Any], invocation: object) -> Iterator[None]:
        """One call as a worker that manages memory runs it: the handle plans it and the
        device it reserved is granted its free room."""
        with ExitStack() as holds, invocation_grants() as granted:
            requests = plan_for_invocation(plan, cast(InvocationView, invocation), holds)
            assert requests, "the call must be planned"
            for request in requests:
                if request.residency == "ram":
                    granted[request.residency] = request.nbytes
                    continue
                ordinal = int(request.residency.rsplit(":", 1)[1])
                held = request.reusable_bytes or 0
                granted[request.residency] = max(0, runtime.cuda_device_capacity(ordinal) - held)
            granted_calls["count"] += 1
            yield

    def planned(handle: object) -> SimpleNamespace:
        return SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: handle)

    weights = asset(args.models / args.model)
    layout = runtime.host_demand([{"kind": "minimax_h3.diffusion", "path": weights.local_path()}])
    model = native._Model(weights, 1, curve_pruned=not layout["schedule_total"])
    model = model.with_native_lora(asset(args.models / args.lora), 1.0)
    clip = native.NativeClip(asset(args.models / args.encoder), None)
    vaes = {"video": asset(args.models / "vae/minimax_h3_video_vae_fp16.safetensors"),
            "audio": asset(args.models / "vae/minimax_h3_audio_vae_fp32.safetensors")}
    video = [1, 24, args.frames, args.height // 16, args.width // 16]
    audio = [1, 32, 2, args.audio]
    shapes = {"video": video, "audio": audio}

    def empty(shape: list[int]) -> Any:
        return EncodedLatentTensor("float32", tuple(shape), bytes(4 * int(np.prod(shape))))

    others = dict(item.split("=", 1) for item in args.cond)
    cases = json.loads(args.prompts.read_text())["minimax"]
    (args.out / "cond").mkdir(parents=True, exist_ok=True)
    record: dict[str, Any] = {
        "side": "managed",
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "library": os.environ.get("DINKSTER_FFI_LIB"),
        "settings": {key: getattr(args, key) for key in
                     ("seed", "steps", "width", "height", "frames", "audio", "model", "lora",
                      "encoder", "prompt")},
        "samples": {},
    }

    logs: list[Any] = []

    def run(name: str, positive: object) -> None:
        call = SimpleNamespace(
            node_type="dinkster.sampling.k_sampler",
            inputs={
                "model": planned(model),
                "steps": SimpleNamespace(resolve=lambda: args.steps),
                "sampler_name": SimpleNamespace(resolve=lambda: "res_multistep"),
                "cfg": SimpleNamespace(resolve=lambda: 1.0),
                "latent_image": SimpleNamespace(meta={"stream_shapes": shapes}),
                "positive": SimpleNamespace(meta={}, resolve=lambda: positive),
            },
        )
        latent = EncodedMultiStreamLatent((("video", empty(video)), ("audio", empty(audio))))
        began = time.perf_counter()
        with worker_call(native_memory.plan_reservations, call), \
                mock.patch.object(native, "report_log", lambda level, message, *, data=None: logs.append(data)):
            sampled = model.sample_native(
                latent={"samples": latent}, positive=positive, negative=None, seed=args.seed,
                steps=args.steps, cfg=1.0, sampler="res_multistep")
        after = time.perf_counter()
        for role, tensor in sampled["samples"].streams:
            values = np.frombuffer(tensor.data, "f")
            assert np.isfinite(values).all() and list(tensor.shape) == shapes[role]
            values.tofile(args.out / f"{name}-{role}.f32")
        decoded: dict[str, Any] = {}
        for role, node in (("video", native._VIDEO_DECODE), ("audio", native._AUDIO_DECODE)):
            decode = SimpleNamespace(
                node_type=node,
                inputs={
                    "samples": SimpleNamespace(meta={"stream_shapes": shapes}),
                    "native_vae": SimpleNamespace(meta={}, resolve=lambda role=role: vaes[role]),
                },
            )
            with worker_call(native.plan_reservations, decode):
                decoded[role] = native.NativeVAE(vaes[role]).decode_native(sampled, role)
        ended = time.perf_counter()
        images = np.asarray(decoded["video"])
        wave = np.asarray(decoded["audio"]["waveform"])
        assert np.isfinite(images).all() and np.isfinite(wave).all()
        np.save(args.out / f"{name}-frames.npy", np.rint(images.clip(0, 1) * 255).astype(np.uint8))
        np.save(args.out / f"{name}-wave.npy", wave.astype(np.float32))
        record["samples"][name] = {
            "images": list(images.shape), "wave": list(wave.shape),
            "audio_sample_rate": decoded["audio"]["sample_rate"],
            "images_out_of_range": float(((images < 0) | (images > 1)).mean()),
            "sample_seconds": after - began, "decode_seconds": ended - after,
            "ran_on": logs[-1]["deviceOrdinals"], "split": logs[-1]["actualSplit"],
        }
        print(json.dumps({name: record["samples"][name]}), flush=True)

    for index, label in enumerate(args.cases):
        case = cases[label]
        tokens = clip.tokenize(case["prompts"][args.prompt])
        if "token_ids" in case:
            assert tokens == case["token_ids"][args.prompt], "tokens differ from stock"
        encode = SimpleNamespace(
            node_type="dinkster.conditioning.clip_text_encode", inputs={"clip": planned(clip)})
        with worker_call(native_memory.plan_reservations, encode):
            own = clip.encode_from_tokens_scheduled(tokens)
        if isinstance(own, list):
            rows = own[0][0].float().numpy()
        else:
            (binding,) = own.bindings
            rows = np.frombuffer(binding.data, "f").reshape(binding.shape)
        assert np.isfinite(rows).all()
        rows.tofile(args.out / "cond" / f"minimax-{label}-{args.prompt}-cond.f32")
        print(json.dumps({"case": label, "rows": list(rows.shape),
                          "conditioning": type(own).__name__}), flush=True)
        run(f"managed-{label}-own", own)
        if args.repeat and index == 0:
            run(f"managed-{label}-own-again", own)
        for name, folder in others.items():
            given = np.fromfile(f"{folder}/minimax-{label}-{args.prompt}-cond.f32", "f")
            given = torch.from_numpy(given.reshape(rows.shape).copy())
            run(f"managed-{label}-{name}", [[given, {"pooled_output": None}]])
    record["granted_calls"] = granted_calls["count"]
    (args.out / "managed.json").write_text(json.dumps(record, indent=1))


if __name__ == "__main__":
    main()
