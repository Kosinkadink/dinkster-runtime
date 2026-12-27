"""Sample with a model's sequence split over two GPUs under managed grants.

For MiniMax-H3, Flux.1, Wan and Qwen-Image, one sampler is loaded under a grant and
samples on one device. Later calls, each under a grant of its own that gives both devices
room for the whole model, divide the tokens of every prediction between the two devices:
with Ulysses (`sequence`, each device takes half the attention heads), with Ring (each
takes half the keys) and with Ring sending FP8, required and preferred, with the devices
in either order, and again after another split. Every output is compared with the
one-device output.

Ulysses with BF16 transfers has to equal one device byte for byte. Ring joins the parts
of each sum in another order and FP8 rounds what it sends, so a Ring output differs and
the difference grows from step to step: MiniMax-H3 has measured cosines of 0.97 to 0.99
after four steps. The bench records how close each Ring output is and fails only below
`RING_COSINE`, which catches a wrong split and is not a measure of quality. A sequence
split needs a direct link between the devices; without one a required split is refused
and this bench fails.

A checkpoint whose FP8 layers store no activation scale, as the `fp8_e4m3fn` files do,
gets no sequence split: each device would round activations by the tokens it holds. For
such a checkpoint every required sequence split has to be refused with that reason, and
every preferred one has to run without a sequence split and equal one device. A runtime
that runs the head split of such a checkpoint and reports that each GPU scales activations
by its own tokens is held to `RING_COSINE` for that call, not to equality.

Each call prints one JSON line: what the runtime reported it ran, what each rank maps on
its device, what the host holds of the sampler's weights, and the time of the sample and
of its steps.

    CUDA_VISIBLE_DEVICES=<a>,<b> python managed_sequence_two_gpus.py \
        --models ~/Models --conditioning <dir> --only flux1 --out sequence.json

`--conditioning` holds the raw float32 files `managed_weights_two_gpus.py` reads. Run
each model in a process of its own: a device that has served a grant refuses loads that
carry none.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

import dinkster_runtime as runtime
from dinkster_runtime.flux import DinksterFluxSampler
from dinkster_runtime.qwen_image import DinksterQwenImageSampler
from dinkster_runtime.wan import DinksterWanSampler

GIB = 1 << 30
MODELS = ("minimax_h3", "flux1", "wan", "qwen_image")
# The cosine with the one-device output below which a Ring sample counts as a wrong split.
RING_COSINE = 0.5
# What the runtime says of a checkpoint it gives no sequence split.
ROUNDS_BY_SHARE = "FP8 layers round activations by the tokens a GPU holds"
# What the runtime says of a head split it runs although each GPU rounds by its own tokens.
SCALES_BY_SHARE = "scales this checkpoint's FP8 activations by the tokens it holds"


class Timed:
    """One sample's dispatch and step times."""

    def __init__(self) -> None:
        self.plans: list[Any] = []
        self.marks: list[float] = []
        self.begin = time.perf_counter()

    def dispatch(self, plan: Any) -> None:
        self.plans.append(plan)

    def progress(self, step: int, total: int) -> None:
        self.marks.append(time.perf_counter() - self.begin)

    def record(self) -> dict[str, Any]:
        steps = [b - a for a, b in itertools.pairwise(self.marks)]
        return {
            "ran": [{"ranks": p.ranks, "split": p.split, "reason": p.reason} for p in self.plans],
            "seconds": round(time.perf_counter() - self.begin, 3),
            # The first step also places weights and builds kernels.
            "first_step_seconds": round(self.marks[0], 3) if self.marks else None,
            "step_seconds": round(statistics.median(steps), 4) if steps else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--conditioning", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--only", choices=MODELS)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--minimax-model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--flux-model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--wan-model", default="diffusion_models/wan2.1_t2v_14B_fp8_e4m3fn.safetensors")
    parser.add_argument("--qwen-image-model", default="diffusion_models/qwen_image_fp8_e4m3fn.safetensors")
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")

    steps = args.steps

    def raw(name: str, width: int) -> memoryview:
        return memoryview(np.fromfile(args.conditioning / name, "f").reshape(-1, width))

    def prompts(cfg: float, positive: memoryview, negative: memoryview) -> dict[str, Any]:
        return {"cfg": cfg, "positive": {"shape": list(positive.shape)},
                "negative": {"shape": list(negative.shape)}}

    # Each model: its sampler, checkpoint, declared weights, schedule, conditioning and
    # latent, and the call that samples it.
    def minimax_h3() -> tuple[Any, ...]:
        text, path = raw("plain.raw", 5120), args.models / args.minimax_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str) -> Any:
            video, audio = engine.sample_av(
                text, text, frames=17, height=45, width=80, audio_frames=93, seed=7,
                steps=steps, cfg=3.0, sampler="res_multistep", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
            )
            return np.concatenate([np.asarray(video).ravel(), np.asarray(audio).ravel()])

        weights = [{"kind": "minimax_h3.diffusion", "path": str(path), "adapters": [],
                    "controls": [], "windowed": False}]
        latent = {"video": [1, 24, 17, 45, 80], "audio": [1, 32, 2, 93]}
        return (runtime.DinksterDiffusionSampler, path, weights, (steps, "res_multistep"),
                prompts(3.0, text, text), latent, sample)

    def flux1() -> tuple[Any, ...]:
        text, negative = raw("flux_text.raw", 4096), raw("flux_text_negative.raw", 4096)
        pooled = memoryview(np.fromfile(args.conditioning / "flux_pooled.raw", "f"))
        pooled_negative = memoryview(np.fromfile(args.conditioning / "flux_pooled_negative.raw", "f"))
        path = args.models / args.flux_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str) -> Any:
            return engine.sample(
                (text, pooled, 3.5), (negative, pooled_negative, 3.5), height=128, width=128,
                seed=7, steps=steps, cfg=3.5, sampler="euler", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
            )

        return (DinksterFluxSampler, path, [{"kind": "flux1.diffusion", "path": str(path)}],
                (steps, "euler"), prompts(3.5, text, negative), [1, 16, 128, 128], sample)

    def wan() -> tuple[Any, ...]:
        text, negative = raw("wan_text.raw", 4096), raw("wan_text_negative.raw", 4096)
        path = args.models / args.wan_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str) -> Any:
            return engine.sample(
                text, negative, channels=16, frames=5, height=60, width=104, seed=7,
                steps=steps, cfg=6.0, shift=8.0, sampler="euler", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
            )

        return (DinksterWanSampler, path, [{"kind": "wan.diffusion", "path": str(path)}],
                (steps, "euler"), prompts(6.0, text, negative), [1, 16, 5, 60, 104], sample)

    def qwen_image() -> tuple[Any, ...]:
        text, negative = raw("qwen_image_text.raw", 3584), raw("qwen_image_text_negative.raw", 3584)
        path = args.models / args.qwen_image_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str) -> Any:
            return engine.sample(
                text, negative, height=128, width=128, seed=7, steps=steps, cfg=4.0,
                sampler="euler", backends=backends, strategy=strategy,
                dispatch=timed.dispatch, progress=timed.progress, grant=grant,
            )

        weights = [{"kind": "qwen_image.diffusion", "path": str(path)}]
        return (DinksterQwenImageSampler, path, weights, (steps, "euler"),
                prompts(4.0, text, negative), [1, 16, 128, 128], sample)

    models = {"minimax_h3": minimax_h3, "flux1": flux1, "wan": wan, "qwen_image": qwen_image}
    capacity = runtime.cuda_device_capacity(0)
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for name, model in models.items():
        if args.only not in (None, name):
            continue
        sampler, path, weights, schedule, conditioning, latent, sample = model()
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
        both, turned = (first, second), (second, first)
        # label, devices in rank order, strategy, what has to run, and whether the output
        # has to equal one device.
        calls = (
            ("one device", (first,), "auto", "single", True),
            ("head split", both, "require:sequence", "sequence", True),
            ("head split again", both, "exact:2:require:sequence", "sequence", True),
            ("head split, second device first", turned, "require:sequence", "sequence", True),
            ("ring", both, "require:ring", "ring", False),
            ("ring, FP8 transfers", both, "require:ring_fp8", "ring_fp8", False),
            ("head split after ring", both, "require:sequence", "sequence", True),
            ("head split preferred", both, "sequence", "sequence", True),
            ("ring preferred", both, "ring", "ring", False),
            ("split CFG after a sequence split", both, "auto", "guidance", True),
            ("one device again", (first,), "auto", "single", True),
        )
        engine: Any = None
        reference: np.ndarray | None = None
        try:
            for label, assigned, strategy, expected, equal in calls:
                # A rank at rest holds nothing the next call's devices have to make room for.
                for rank in range(0 if engine is None else len(engine.backends)):
                    engine.park_rank(rank)
                loaded = () if engine is None else (engine,)
                record: dict[str, Any] = {
                    "model": name, "call": label, "strategy": strategy,
                    "devices": [backend.device_ordinal for backend in assigned],
                }
                with runtime.managed_grant(
                    weights, models=loaded, factors=loaded, ranks=len(assigned),
                    schedule=schedule, conditioning=conditioning, latent=latent,
                ) as grant:
                    for backend in assigned:
                        grant.assign(backend, capacity)
                    if engine is None:
                        engine = sampler(path, backends=assigned[:1], grant=grant)
                    engine.ensure_backends(assigned, grant)
                    grant.loaded(engine)
                    timed = Timed()
                    try:
                        out = np.asarray(sample(engine, assigned, timed, grant, strategy)).ravel().copy()
                    except Exception as error:  # noqa: BLE001 - a refused call is a result
                        out = None
                        record["error"] = str(error)
                    record |= timed.record()
                    record["weight_ranges"] = [list(r) for r in engine.weight_ranges()]
                    record["mapped_gib_by_rank"] = [
                        round(b / GIB, 2) for b in engine.mapped_bytes_by_rank()
                    ]
                    record["sampler_host_weight_gib"] = round(
                        runtime.host_weight_bytes_by_model([engine])[0] / GIB, 3
                    )
                ran = record["ran"][-1]["split"] if record["ran"] else None
                # The checkpoint gets no sequence split: a required one is refused and
                # a preferred one runs the sample another way, which equals one device.
                said = [record.get("error", "")] + [p["reason"] for p in record["ran"]]
                declined = any(ROUNDS_BY_SHARE in reason for reason in said)
                record["sequence_split_declined"] = declined
                # A reported head split may differ from one device and may equal it, on a
                # device that multiplies FP8 layers at full precision.
                noticed = any(SCALES_BY_SHARE in reason for reason in said)
                record["rounds_by_share"] = noticed
                if declined:
                    equal, expected = True, ran if out is not None else None
                if out is None and declined:
                    ran = None
                elif out is None:
                    failures.append(f"{name}: {label} failed with {record.get('error')}")
                else:
                    reference = out if reference is None else reference
                    x, y = out.astype(np.float64), reference.astype(np.float64)
                    record["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()[:16]
                    record["equals_one_device"] = bool(np.array_equal(out, reference))
                    record["cosine"] = float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))
                    record["relative_l2"] = float(np.linalg.norm(x - y) / np.linalg.norm(y))
                    record["max_abs_difference"] = float(np.abs(x - y).max())
                    record["max_abs_value"] = float(np.abs(y).max())
                    if not np.all(np.isfinite(out)):
                        failures.append(f"{name}: {label} is not finite")
                    elif not noticed and equal != record["equals_one_device"]:
                        # Ring cannot give the bytes of one device unless it did not run.
                        differs = "differs from" if equal else "equals"
                        failures.append(f"{name}: {label} {differs} one device")
                    elif record["cosine"] < RING_COSINE:
                        failures.append(f"{name}: {label} has cosine {record['cosine']:.4f}")
                results.append(record)
                print(json.dumps(record), flush=True)
                if ran != expected:
                    failures.append(f"{name}: {label} ran {ran}, expected {expected}")
                if record["weight_ranges"]:
                    failures.append(f"{name}: {label} left ranges of a weights split")
        finally:
            if engine is not None:
                engine.close()
            first.close()
            second.close()
    args.out.write_text(json.dumps(results, indent=1))
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
