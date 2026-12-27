"""Sample with INT8 attention inside a sequence split over two GPUs.

For MiniMax-H3, Flux.1, Wan and Qwen-Image, one sampler is loaded under a grant and
samples the same work on one device, with Ring (each device takes half the keys), with
Ring sending FP8 keys and values (`ring_fp8`) and with a head split (`sequence`, each
device takes half the attention heads), each with exact attention and with INT8
attention (`ck_int8`) required by an attention schedule; Ring also with INT8 preferred,
and Ring and one device with the method named without a schedule, as a node names it.
Split CFG on both devices runs once, as what the two devices do without a sequence split.

Every call records what the sampler reported it ran and what the attention schedule
reported for self-attention: the rows of its report counted by requested method, what
ran, the kernel an exchange ran inside it, and the reason a method gave way. A call that
requires INT8 fails unless every self-attention row says INT8 ran. Each output is
compared with one device running exact attention, with one device running INT8, and
with the same split running exact attention: its cosine, relative L2 distance and
whether the bytes are equal.

A head split with INT8 runs whole attention for half the heads on each device, and INT8
rounds per head, so its self-attention equals one device running INT8 where the model
gives each device its rows in the order one device holds them. INT8 also rounds queries
in blocks of 32 rows, and a device's own attention, such as Wan's over its text, has
only that device's rows as queries: its blocks start at the device's first row, so the
whole sample equals one device only when every device holds a multiple of 32 rows.
Ring rounds each device's keys by themselves and joins the parts, so it is another
rounding of INT8 attention: the bench records how near it is and fails only below
`RING_COSINE`, which catches a wrong exchange and is not a measure of quality.

Without a direct link between the devices the required Ring calls pass keys and values
through host memory, which the sampler's dispatch reason says with a warning that it is
slow; each record keeps that as `through_host`, and a call that goes through host
memory without the warning fails. A head split is refused there, and a refused call is
recorded with its reason and is not a failure. On such a pair start with the smallest
work, `--only flux1 --steps 2`, and read its step times before running a larger model.

A split says what it ran for a method named without a schedule in the last dispatch
reason of its call, which each record keeps as `named`: that the method ran, that exact
attention replaced it and why, or how many calls did each. A Ring call that names the
method and says none of these fails.

    CUDA_VISIBLE_DEVICES=<a>,<b> python sequence_attention_two_gpus.py \
        --models ~/Models --conditioning <dir> --only minimax_h3 --out attention.json

`--conditioning` holds the raw float32 files `managed_weights_two_gpus.py` reads.
`--save <dir>` writes every output as `<model>-<call>.npy` for decoding. Run each model
in a process of its own: a device that has served a grant refuses loads that carry none.
`--limit-gib` grants each device that much instead of all of it, which shows on a large
card what a smaller one maps. Several limits, such as `2,23.4`, are one for each call
that runs, so a call can be refused memory before one that has enough. `--calls` runs
the calls at those places, in that order, so a call that does not return can be left out
of the next run.
"""

from __future__ import annotations

import argparse
import collections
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
# The cosine with one device running INT8 below which a split counts as a wrong exchange.
RING_COSINE = 0.5
REQUIRED = json.dumps({"dense": "ck_int8", "require": True})
PREFERRED = json.dumps({"dense": "ck_int8"})
# What the runtime says of a checkpoint it gives no sequence split.
ROUNDS_BY_SHARE = "FP8 layers round activations by the tokens a GPU holds"
# What the planner says of a split it does not offer the devices.
NO_LINK = "has no usable direct link"
THROUGH_HOST = "passes keys and values through host memory"
WARNING = "Warning: this is slower than a direct link"
# How a split begins what it says it ran for a method named without a schedule.
NAMED = "ck_int8 attention "


class Timed:
    """One sample's dispatch, attention report and step times."""

    def __init__(self) -> None:
        self.plans: list[Any] = []
        self.marks: list[float] = []
        self.rows: list[dict[str, Any]] = []
        self.begin = time.perf_counter()

    def dispatch(self, plan: Any) -> None:
        self.plans.append(plan)

    def progress(self, step: int, total: int) -> None:
        self.marks.append(time.perf_counter() - self.begin)

    def attention(self, report: str) -> None:
        self.rows = json.loads(report)

    def record(self) -> dict[str, Any]:
        steps = [b - a for a, b in itertools.pairwise(self.marks)]
        counted = collections.Counter(
            (row["site"], row["requested"], row["actual"], row.get("kernel"), row.get("reason"))
            for row in self.rows
        )
        fields = ("site", "requested", "actual", "kernel", "reason")
        return {
            "ran": [{"ranks": p.ranks, "split": p.split, "reason": p.reason} for p in self.plans],
            "attention": [dict(zip(fields, key), rows=rows) for key, rows in sorted(
                counted.items(), key=lambda item: json.dumps(item[0]))],
            "seconds": round(time.perf_counter() - self.begin, 3),
            # The first step also places weights and builds kernels.
            "first_step_seconds": round(self.marks[0], 3) if self.marks else None,
            "step_seconds": round(statistics.median(steps), 4) if steps else None,
        }


def compare(out: np.ndarray, other: np.ndarray) -> dict[str, Any]:
    x, y = out.astype(np.float64), other.astype(np.float64)
    return {
        "equal": bool(np.array_equal(out, other)),
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
        "relative_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--conditioning", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--only", choices=MODELS)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--limit-gib", help="the limit of each device's grant, or one for each call")
    parser.add_argument("--calls", help="places of the calls to run, in that order, such as 0,2")
    parser.add_argument("--minimax-model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--flux-model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--wan-model", default="diffusion_models/wan2.1_t2v_14B_fp8_e4m3fn.safetensors")
    parser.add_argument("--qwen-image-model", default="diffusion_models/qwen_image_fp8_e4m3fn.safetensors")
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)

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

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str,
                   **attention: Any) -> Any:
            video, audio = engine.sample_av(
                text, text, frames=17, height=45, width=80, audio_frames=93, seed=7,
                steps=steps, cfg=3.0, sampler="res_multistep", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
                **attention,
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

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str,
                   **attention: Any) -> Any:
            return engine.sample(
                (text, pooled, 3.5), (negative, pooled_negative, 3.5), height=128, width=128,
                seed=7, steps=steps, cfg=3.5, sampler="euler", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
                **attention,
            )

        return (DinksterFluxSampler, path, [{"kind": "flux1.diffusion", "path": str(path)}],
                (steps, "euler"), prompts(3.5, text, negative), [1, 16, 128, 128], sample)

    def wan() -> tuple[Any, ...]:
        text, negative = raw("wan_text.raw", 4096), raw("wan_text_negative.raw", 4096)
        path = args.models / args.wan_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str,
                   **attention: Any) -> Any:
            return engine.sample(
                text, negative, channels=16, frames=5, height=60, width=104, seed=7,
                steps=steps, cfg=6.0, shift=8.0, sampler="euler", backends=backends,
                strategy=strategy, dispatch=timed.dispatch, progress=timed.progress, grant=grant,
                **attention,
            )

        return (DinksterWanSampler, path, [{"kind": "wan.diffusion", "path": str(path)}],
                (steps, "euler"), prompts(6.0, text, negative), [1, 16, 5, 60, 104], sample)

    def qwen_image() -> tuple[Any, ...]:
        text, negative = raw("qwen_image_text.raw", 3584), raw("qwen_image_text_negative.raw", 3584)
        path = args.models / args.qwen_image_model

        def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str,
                   **attention: Any) -> Any:
            return engine.sample(
                text, negative, height=128, width=128, seed=7, steps=steps, cfg=4.0,
                sampler="euler", backends=backends, strategy=strategy,
                dispatch=timed.dispatch, progress=timed.progress, grant=grant,
                **attention,
            )

        weights = [{"kind": "qwen_image.diffusion", "path": str(path)}]
        return (DinksterQwenImageSampler, path, weights, (steps, "euler"),
                prompts(4.0, text, negative), [1, 16, 128, 128], sample)

    models = {"minimax_h3": minimax_h3, "flux1": flux1, "wan": wan, "qwen_image": qwen_image}
    capacity = runtime.cuda_device_capacity(0)
    given = [float(gib) for gib in args.limit_gib.split(",")] if args.limit_gib else []
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for name, model in models.items():
        if args.only not in (None, name):
            continue
        sampler, path, weights, schedule, conditioning, latent, sample = model()
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
        both = (first, second)
        # label, devices in rank order, strategy, what has to run, how the method is asked
        # for, and whether INT8 has to run in every self-attention.
        by_schedule = {"attention_schedule": REQUIRED}
        calls: list[tuple[str, Any, str, str, dict[str, Any], bool]] = [
            ("one device, exact", (first,), "auto", "single", {}, False),
            ("one device, INT8", (first,), "auto", "single", by_schedule, True),
            ("ring, exact", both, "require:ring", "ring", {}, False),
            ("ring, INT8", both, "require:ring", "ring", by_schedule, True),
            ("ring, INT8 preferred", both, "require:ring", "ring",
             {"attention_schedule": PREFERRED}, False),
            ("head split, exact", both, "require:sequence", "sequence", {}, False),
            ("head split, INT8", both, "require:sequence", "sequence", by_schedule, True),
            ("ring FP8, exact", both, "require:ring_fp8", "ring_fp8", {}, False),
            ("ring FP8, INT8", both, "require:ring_fp8", "ring_fp8", by_schedule, True),
            ("split CFG, exact", both, "auto", "guidance", {}, False),
        ]
        if name == "minimax_h3":
            # The method a node names, without a schedule and so without a report.
            by_name = {"attention": "ck_int8"}
            calls += [
                ("one device, INT8 by name", (first,), "auto", "single", by_name, False),
                ("ring, INT8 by name", both, "require:ring", "ring", by_name, False),
            ]
        if args.calls:
            calls = [calls[int(place)] for place in args.calls.split(",")]
        if len(given) not in (0, 1, len(calls)):
            raise SystemExit(f"{len(given)} limits for {len(calls)} calls")
        limits = [min(capacity, int(gib * GIB)) for gib in given] or [capacity]
        if len(limits) == 1:
            limits *= len(calls)
        engine: Any = None
        outputs: dict[str, np.ndarray] = {}
        try:
            for (label, assigned, strategy, expected, asked, int8), limit in zip(calls, limits):
                # A rank at rest holds nothing the next call's devices have to make room for.
                for rank in range(0 if engine is None else len(engine.backends)):
                    engine.park_rank(rank)
                loaded = () if engine is None else (engine,)
                record: dict[str, Any] = {
                    "model": name, "call": label, "strategy": strategy, "asked": asked,
                    "devices": [backend.device_ordinal for backend in assigned],
                    "limit_gib": round(limit / GIB, 2),
                }
                # A grant too small for the call can be refused when it is assigned or when
                # the devices are prepared, before the sample starts.
                timed = Timed()
                out = None
                try:
                    with runtime.managed_grant(
                        weights, models=loaded, factors=loaded, ranks=len(assigned),
                        schedule=schedule, conditioning=conditioning, latent=latent,
                    ) as grant:
                        for backend in assigned:
                            grant.assign(backend, limit)
                        if engine is None:
                            engine = sampler(path, backends=assigned[:1], grant=grant)
                        engine.ensure_backends(assigned, grant)
                        grant.loaded(engine)
                        attention = dict(asked)
                        if "attention_schedule" in asked:
                            attention["attention_report"] = timed.attention
                        try:
                            out = np.asarray(
                                sample(engine, assigned, timed, grant, strategy, **attention)
                            ).ravel().copy()
                        finally:
                            record["mapped_gib_by_rank"] = [
                                round(b / GIB, 2) for b in engine.mapped_bytes_by_rank()
                            ]
                except Exception as error:  # noqa: BLE001 - a refused call is a result
                    out = None
                    record["error"] = str(error)
                record |= timed.record()
                ran = record["ran"][-1]["split"] if record["ran"] else None
                said = [record.get("error", "")] + [p["reason"] for p in record["ran"]]
                # A required Ring names the missing link too, and runs through host memory.
                record["through_host"] = any(THROUGH_HOST in s for s in said)
                if any(THROUGH_HOST in s and WARNING not in s for s in said):
                    failures.append(f"{name}: {label} went through host memory without a warning")
                said = [s for s in said if THROUGH_HOST not in s]
                last = record["ran"][-1]["reason"] if record["ran"] else ""
                record["named"] = [part for part in last.split("; ") if part.startswith(NAMED)]
                # The checkpoint gets no sequence split, or the devices have no link for
                # the split asked for.
                record["declined"] = next(
                    (why for why in (ROUNDS_BY_SHARE, NO_LINK) if any(why in s for s in said)), None
                )
                if out is None:
                    if record["declined"] is None:
                        failures.append(f"{name}: {label} failed with {record.get('error')}")
                    results.append(record)
                    print(json.dumps(record), flush=True)
                    continue
                outputs[label] = out
                record["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()[:16]
                if args.save:
                    np.save(args.save / f"{name}-{label.replace(', ', '-').replace(' ', '_')}.npy", out)
                exchange = label.split(",")[0]
                for other in ("one device, exact", "one device, INT8", "ring, exact", "ring, INT8",
                              f"{exchange}, exact", f"{exchange}, INT8"):
                    if other != label and other in outputs:
                        record[f"against {other}"] = compare(out, outputs[other])
                self_rows = [row for row in record["attention"] if row["site"] == "self"]
                ran_int8 = bool(self_rows) and all(
                    "ck_int8" in (row["actual"], row["kernel"]) for row in self_rows
                )
                record["int8_in_every_self_attention"] = ran_int8
                if not np.all(np.isfinite(out)):
                    failures.append(f"{name}: {label} is not finite")
                elif int8 and not ran_int8:
                    failures.append(f"{name}: {label} did not run INT8 in every self-attention")
                elif "attention" in asked and ran == "ring" and not record["named"]:
                    failures.append(f"{name}: {label} does not say what ran for the named method")
                elif ran != expected and record["declined"] is None:
                    failures.append(f"{name}: {label} ran {ran}, expected {expected}")
                elif (near := record.get("against one device, INT8")) and near["cosine"] < RING_COSINE:
                    failures.append(f"{name}: {label} has cosine {near['cosine']:.4f} with INT8 on one device")
                results.append(record)
                print(json.dumps(record), flush=True)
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
