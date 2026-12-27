"""Check that a MiniMax-H3 sample under managed grants runs the split its plan chose.

Each call is planned with `sampling_ranks` from the byte limit of each device, then
sampled under a grant that assigns the planned devices those limits, with the same
strategy string. The split the sampler reports has to be the planned one: a preferred
head split (`sequence`) that the plan gives up for memory, on devices that are granted
alike less than the whole model, has to run as split CFG. With whole grants, and when
it is required, the head split runs. A call that hands the sampler a device its plan
left out, granted less than the other, has to run on the other alone, in whichever order
the two are handed over. The sampler has to report the places of the ranks that ran
among the devices it was handed and the reason its plan gave. Every output is compared
with one device.

A count (`exact:2:`) fixes the number of devices and not the split: a preferred head
split at low grants, and a preferred weights split on grants that together hold less
than the weights, have to run as split CFG on both devices with the plan's reason, also
when either device is granted less than the other. With `require:` such a weights split
has to be refused by the plan and by the sampler with the same reason, and nothing runs
in its place.

    CUDA_VISIBLE_DEVICES=<a>,<b> python planned_split_two_gpus.py \
        --models ~/Models --conditioning <dir> --out planned.json

With `--direct` the same sampler runs without grants on two devices opened at the low
limit, where a caller that passes both devices and asks for the head split gets it. Run
it in a process of its own: a device that has served a grant refuses loads that carry
none.

`--conditioning` holds `plain.raw`, `[tokens, 5120]` MiniMax-H3 prompt rows.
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

GIB = 1 << 30


class Timed:
    """One sample's dispatch and step times."""

    def __init__(self) -> None:
        self.plans: list[Any] = []
        self.marks: list[float] = []

    def dispatch(self, plan: Any) -> None:
        self.plans.append(plan)

    def progress(self, step: int, total: int) -> None:
        self.marks.append(time.perf_counter())

    def record(self) -> dict[str, Any]:
        steps = [b - a for a, b in itertools.pairwise(self.marks)]
        return {
            "ran": [{"ranks": p.ranks, "split": p.split, "reason": p.reason, "devices": list(p.devices)}
                    for p in self.plans],
            # The first step also places weights and builds kernels.
            "step_seconds": round(statistics.median(steps), 4) if steps else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--conditioning", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--direct", action="store_true")
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--low-gib", type=float, default=13.0, help="a limit below the whole model")
    parser.add_argument("--small-gib", type=float, default=8.0,
                        help="a limit two devices together hold less than the weights with")
    parser.add_argument("--model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    path, steps, cfg = args.models / args.model, args.steps, 3.0
    text = memoryview(np.fromfile(args.conditioning / "plain.raw", "f").reshape(-1, 5120))
    weights = [{"kind": "minimax_h3.diffusion", "path": str(path), "adapters": [],
                "controls": [], "windowed": False}]
    latent = {"video": [1, 24, 17, 45, 80], "audio": [1, 32, 2, 93]}
    capacity, low = runtime.cuda_device_capacity(0), int(args.low_gib * GIB)
    whole = runtime.host_demand(weights)["streamed"]
    small = int(args.small_gib * GIB)
    if low >= whole or 2 * small >= whole:
        raise SystemExit(f"--low-gib and twice --small-gib have to be below the whole model, {whole / GIB:.2f} GiB")

    def sample(engine: Any, backends: Any, timed: Timed, grant: Any, strategy: str) -> np.ndarray:
        video, audio = engine.sample_av(
            text, text, frames=17, height=45, width=80, audio_frames=93, seed=7, steps=steps,
            cfg=cfg, sampler="res_multistep", backends=backends, strategy=strategy,
            dispatch=timed.dispatch, progress=timed.progress, grant=grant,
        )
        return np.concatenate([np.asarray(video).ravel(), np.asarray(audio).ravel()])

    results: list[dict[str, Any]] = []
    failures: list[str] = []
    reference: np.ndarray | None = None

    def finish(record: dict[str, Any], out: np.ndarray, timed: Timed) -> None:
        nonlocal reference
        reference = out if reference is None else reference
        record |= timed.record()
        record["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()[:16]
        record["max_abs_difference"] = float(np.max(np.abs(out - reference)))
        record["max_abs_value"] = float(np.max(np.abs(reference)))
        results.append(record)
        print(json.dumps(record), flush=True)

    if args.direct:
        opened = [runtime.DinksterBackend(device_ordinal=o, budget_gib=low / GIB) for o in (0, 1)]
        engine = runtime.DinksterDiffusionSampler(path, backends=tuple(opened))
        try:
            for label, on, strategy, expected in (
                ("direct, one device", opened[:1], "auto", "single"),
                ("direct, both devices, head split asked for", opened, "sequence", "sequence"),
                ("direct, both devices", opened, "auto", "guidance"),
            ):
                timed = Timed()
                out = sample(engine, tuple(on), timed, None, strategy)
                record = {"call": label, "strategy": strategy, "limits_gib": [args.low_gib] * len(on)}
                finish(record, out, timed)
                if record["ran"][-1]["split"] != expected:
                    failures.append(f"{label} ran {record['ran']}, expected {expected}")
                if record["max_abs_difference"]:
                    failures.append(f"{label} differs from one device")
        finally:
            engine.close()
            for backend in opened:
                backend.close()
    else:
        both = [runtime.DinksterBackend(device_ordinal=o, budget_gib=capacity / GIB) for o in (0, 1)]
        # label, the limit of each device by its ordinal, strategy, the split the plan
        # has to choose, and the ordinals of the devices the sampler is handed, in rank
        # order, when it is handed every device instead of the planned ones.
        calls = (
            ("one device, whole", (capacity,), "auto", "single", None),
            ("head split required, low equal grants", (low, low), "require:sequence", "sequence", None),
            ("head split preferred, whole grants", (capacity, capacity), "sequence", "sequence", None),
            ("split CFG, low equal grants", (low, low), "auto", "guidance", None),
            ("head split preferred, low equal grants", (low, low), "sequence", "guidance", None),
            ("split CFG, low then whole grant, both devices handed over", (low, capacity), "auto",
             "single", (0, 1)),
            ("split CFG, whole then low grant, both devices handed over, second first",
             (capacity, low), "auto", "single", (1, 0)),
            ("head split preferred on exactly two, low equal grants", (low, low), "exact:2:sequence",
             "guidance", None),
            ("head split preferred on exactly two, low then whole grant", (low, capacity),
             "exact:2:sequence", "guidance", None),
            ("head split preferred on exactly two, whole then low grant", (capacity, low),
             "exact:2:sequence", "guidance", None),
            ("head split required on exactly two, low equal grants", (low, low),
             "exact:2:require:sequence", "sequence", None),
            ("weights split preferred on exactly two, grants below the weights", (small, small),
             "exact:2:weights", "guidance", None),
        )
        # A required split that cannot run: label, limits, strategy, and the reason both
        # the plan and the sampler have to give.
        refused = (
            ("weights split required on exactly two, grants below the weights", (small, small),
             "exact:2:require:weights", "memory grants together cannot hold the model's weights"),
        )
        engine: Any = None
        try:
            for label, limits, strategy, expected, handed in calls:
                if engine is not None:
                    # A rank at rest holds nothing a later call's smaller limit refuses.
                    for rank in range(len(engine.backends)):
                        engine.park_rank(rank)
                plan = runtime.sampling_ranks(
                    weights, list(limits), steps, cfg, list(latent.values()), strategy=strategy,
                )
                assigned = [both[ordinal] for ordinal in (handed or plan.devices)]
                record: dict[str, Any] = {
                    "call": label, "strategy": strategy,
                    "limits_gib": [round(limit / GIB, 2) for limit in limits],
                    "planned": {"devices": list(plan.devices), "split": plan.split, "reason": plan.reason},
                }
                loaded = () if engine is None else (engine,)
                with runtime.managed_grant(
                    weights, models=loaded, factors=loaded, ranks=len(assigned),
                    schedule=(steps, "res_multistep"),
                    conditioning={"cfg": cfg, "positive": {"shape": list(text.shape)},
                                  "negative": {"shape": list(text.shape)}},
                    latent=latent,
                ) as grant:
                    for backend in assigned:
                        grant.assign(backend, limits[backend.device_ordinal])
                    if engine is None:
                        engine = runtime.DinksterDiffusionSampler(path, backends=assigned[:1], grant=grant)
                    engine.ensure_backends(assigned, grant)
                    grant.loaded(engine)
                    timed = Timed()
                    out = sample(engine, tuple(assigned), timed, grant, strategy).copy()
                    record["mapped_gib_by_rank"] = [round(b / GIB, 2) for b in engine.mapped_bytes_by_rank()]
                finish(record, out, timed)
                ran = record["ran"][-1]["split"]
                if plan.split != expected:
                    failures.append(f"{label} planned {plan.split}, expected {expected}")
                if ran != plan.split:
                    failures.append(f"{label} planned {plan.split} and ran {ran}")
                # A rank that ran holds weights on its device; one left out holds none.
                mapped = [place for place, held in enumerate(record["mapped_gib_by_rank"]) if held]
                ran_on = [engine.backends[place].device_ordinal for place in mapped]
                if handed and ran_on != list(plan.devices):
                    failures.append(f"{label} planned devices {plan.devices} and ran on {ran_on}")
                # The sampler names the ranks that run by their places among the devices
                # it was handed, and a device in its reason by its ordinal, as the plan.
                told = record["ran"][-1]
                places = [list(handed or plan.devices).index(ordinal) for ordinal in plan.devices]
                if told["devices"] != places or told["reason"] != plan.reason:
                    failures.append(f"{label} planned {plan} and reported {told}")
                if record["max_abs_difference"]:
                    failures.append(f"{label} differs from one device")
            for label, limits, strategy, reason in refused:
                for rank in range(len(engine.backends)):
                    engine.park_rank(rank)
                record = {"call": label, "strategy": strategy,
                          "limits_gib": [round(limit / GIB, 2) for limit in limits]}
                try:
                    plan = runtime.sampling_ranks(
                        weights, list(limits), steps, cfg, list(latent.values()), strategy=strategy,
                    )
                    record["planned"] = {"devices": list(plan.devices), "split": plan.split}
                except RuntimeError as error:
                    record["plan_refused"] = str(error)
                with runtime.managed_grant(
                    weights, models=(engine,), factors=(engine,), ranks=len(both),
                    schedule=(steps, "res_multistep"),
                    conditioning={"cfg": cfg, "positive": {"shape": list(text.shape)},
                                  "negative": {"shape": list(text.shape)}},
                    latent=latent,
                ) as grant:
                    for backend in both:
                        grant.assign(backend, limits[backend.device_ordinal])
                    engine.ensure_backends(both, grant)
                    grant.loaded(engine)
                    timed = Timed()
                    try:
                        sample(engine, tuple(both), timed, grant, strategy)
                        record["ran"] = timed.record()["ran"]
                    except RuntimeError as error:
                        record["sample_refused"] = str(error)
                results.append(record)
                print(json.dumps(record), flush=True)
                for told in ("plan_refused", "sample_refused"):
                    if reason not in record.get(told, ""):
                        failures.append(f"{label}: expected {told} with '{reason}', got {record}")
                if timed.plans or timed.marks:
                    failures.append(f"{label}: reported {timed.plans} and ran {len(timed.marks)} steps")
        finally:
            if engine is not None:
                engine.close()
            for backend in both:
                backend.close()
    args.out.write_text(json.dumps(results, indent=1))
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
