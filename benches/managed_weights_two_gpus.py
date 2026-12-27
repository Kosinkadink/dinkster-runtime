"""Sample with a model's weights split over two GPUs under managed grants.

For MiniMax-H3, Flux.1, Wan and Qwen-Image, one sampler is loaded under a grant and
samples on one device with room for the whole model. Later calls, each under a grant of
its own that assigns each device a byte limit, sample with the `weights` strategy over
both devices: by room, by requested shares, with the devices in either order, with
limits too small for any cut, and again with another split. A preference for `weights`
under limits too small for any cut has to run split CFG instead, which is also what
`sampling_ranks` has to plan from those limits. Required shares have to run their own cut or
fail, and preferred shares have to say when the devices' memory moved it. Every output
is compared with the one-device output.

Each call prints one JSON line: what the runtime reported it ran, the blocks each device
ran (`weight_ranges`), what each rank maps on its device, what the host holds of the
sampler's weights, and the time of the sample and of its steps.

    CUDA_VISIBLE_DEVICES=<a>,<b> python managed_weights_two_gpus.py \
        --models ~/Models --conditioning <dir> --only flux1 --out weights.json

`--conditioning` holds raw float32 files, read for the models that run: `plain.raw`,
`[tokens, 5120]` MiniMax-H3 prompt rows; `flux_text.raw`, `flux_pooled.raw`,
`flux_text_negative.raw` and `flux_pooled_negative.raw`, the `[rows, 4096]` T5 states
and `[768]` pooled vectors of a Flux.1 prompt and its negative; `wan_text.raw` and
`wan_text_negative.raw`, `[rows, 4096]` UMT5 states; and `qwen_image_text.raw` and
`qwen_image_text_negative.raw`, `[rows, 3584]` Qwen2.5-VL states. Run each model in a
process of its own: a device that has served a grant refuses loads that carry none.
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
# What a device may hold, in GiB: in the rows with even limits, as the smaller and the
# larger of two unequal limits, and a limit under which no cut holds the model.
LIMITS_GIB = {
    "minimax_h3": (13.0, 10.0, 16.0, 6.0),
    "flux1": (13.0, 10.0, 16.0, 6.0),
    "wan": (12.0, 9.0, 15.0, 4.0),
    "qwen_image": (12.0, 9.0, 15.0, 5.0),
}
# What the runtime says of shares whose cut the devices' memory moved, and of required
# shares a device cannot hold.
MOVED = "the shares ask for"
UNHELD = "required share of the weights"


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
    parser.add_argument("--only", choices=tuple(LIMITS_GIB))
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
        limit, small, large, short = (int(gib * GIB) for gib in LIMITS_GIB[name])
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
        both, turned = (first, second), (second, first)
        # label, devices in rank order, their limits, strategy, what has to run, and
        # whether the ranks keep their devices from the call before. Three fifths of the
        # blocks fit the larger limit, and three quarters do not fit the smaller.
        calls = (
            ("one device, whole", (first,), (capacity,), "auto", "single", False),
            ("one device, limited", (first,), (limit,), "auto", "single", False),
            ("weights", both, (limit, limit), "require:weights", "weights", False),
            ("weights again", both, (limit, limit), "require:weights", "weights", True),
            ("weights, shares 1:3", both, (small, large), "exact:2:weights:1,3", "weights", False),
            ("weights, shares 3:1", both, (large, small), "weights:3,1", "weights", False),
            ("weights, second device first", turned, (limit, limit), "require:weights", "weights",
             False),
            ("weights, small first", both, (small, large), "require:weights", "weights", False),
            ("weights, required shares 3:2", both, (large, large), "require:weights:3,2", "weights",
             False),
            ("weights, required shares 3:1, small first", both, (small, large),
             "require:weights:3,1", None, False),
            ("weights, shares 3:1, small first", both, (small, large), "weights:3,1", "weights",
             False),
            ("weights required, too little", both, (short, short), "require:weights", None, False),
            ("weights preferred, too little", both, (short, short), "weights", "guidance", False),
            ("split CFG after weights", both, (capacity, capacity), "auto", "guidance", False),
            ("one device, whole again", (first,), (capacity,), "auto", "single", False),
        )
        engine: Any = None
        reference: np.ndarray | None = None
        try:
            for label, assigned, limits, strategy, expected, keeps in calls:
                if engine is not None and not keeps:
                    # A rank at rest holds nothing a later call's smaller limit refuses.
                    for rank in range(len(engine.backends)):
                        engine.park_rank(rank)
                loaded = () if engine is None else (engine,)
                record: dict[str, Any] = {
                    "model": name, "call": label, "strategy": strategy,
                    "devices": [backend.device_ordinal for backend in assigned],
                    "limits_gib": [round(limit / GIB, 2) for limit in limits],
                }
                with runtime.managed_grant(
                    weights, models=loaded, factors=loaded, ranks=len(assigned),
                    schedule=schedule, conditioning=conditioning, latent=latent,
                ) as grant:
                    for backend, bytes_ in zip(assigned, limits):
                        grant.assign(backend, bytes_)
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
                if out is not None:
                    reference = out if reference is None else reference
                    record["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()[:16]
                    record["equals_one_device"] = bool(np.array_equal(out, reference))
                    record["max_abs_difference"] = float(np.max(np.abs(out - reference)))
                    record["max_abs_value"] = float(np.max(np.abs(reference)))
                results.append(record)
                print(json.dumps(record), flush=True)
                ran = record["ran"][-1]["split"] if record["ran"] else None
                if ran != expected or (out is None) != (expected is None):
                    failures.append(f"{name}: {label} ran {ran}, expected {expected}")
                if out is not None and not record["equals_one_device"]:
                    failures.append(f"{name}: {label} differs from one device")
                if expected == "weights" and len(record["weight_ranges"]) != len(assigned):
                    failures.append(f"{name}: {label} left ranges {record['weight_ranges']}")
                if expected != "weights" and record["weight_ranges"]:
                    failures.append(f"{name}: {label} left ranges of a split it did not run")
                if label == "weights preferred, too little":
                    shapes = list(latent.values()) if isinstance(latent, dict) else [latent]
                    planned = runtime.sampling_ranks(
                        weights, list(limits), schedule[0], conditioning["cfg"], shapes,
                        strategy=strategy,
                    ).split
                    if planned != ran:
                        failures.append(f"{name}: {label} planned {planned} and ran {ran}")
                # Required shares run their own cut or fail; a preference for shares that
                # do not fit says that its cut moved.
                moved = any(MOVED in plan["reason"] for plan in record["ran"])
                unfit = label == "weights, shares 3:1, small first"
                if (moved and "require:" in strategy) or (unfit and not moved):
                    failures.append(f"{name}: {label} reported {record['ran']}")
                if strategy == "require:weights:3,1" and UNHELD not in record.get("error", ""):
                    failures.append(f"{name}: {label} failed with {record.get('error')}")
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
