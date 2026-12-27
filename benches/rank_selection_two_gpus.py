"""Check the runtime's rank selection against measured samples on two CUDA devices.

For MiniMax-H3 and Flux.1 this asks `sampling_ranks` what it would run under whole
and capped device budgets, then runs each split on two devices whether or not the
selection keeps it, and on the one device the selection chose first, so a kept split
that fails or is slower than one device, or one left out that is faster, shows in the
output. The sampler applies no budget rule of its own, which is what lets a split the
selection leaves out be timed here.

Run it with exactly two visible CUDA devices. Each sample prints one JSON line;
the last line is the summary, also written to `--out` with every sample.

    CUDA_VISIBLE_DEVICES=<a>,<b> python benches/rank_selection_two_gpus.py \
        --models ~/Models --conditioning <dir> --out results.json

`--conditioning` holds MiniMax-H3 inputs saved as raw float32: `text.raw`
([tokens, 5120] prompt rows with visual rows), `tags.raw` (one byte per row),
`image.raw` ([1, 24, 1, 40, 40] reference latent) and `plain.raw` (a text-only prompt).

`--pairs` lists the budgets of the two devices to run under, such as `whole:blocks`;
see `pair_budgets`.

`--parts` also takes two checks that are not timed. `managed` samples each family as a
worker that manages memory does, each call under its own grant, on both devices, on
each alone and in both orders; run it alone, because a device that has served a grant
refuses loads that carry none. `earlier` compares the exports that older callers use with the current ones.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import itertools
import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dinkster_runtime as runtime
import numpy as np
from dinkster_runtime.flux import DinksterFluxSampler, DinksterFluxTextEncoder

GIB = 1 << 30
SPLITS = ("auto", "sequence", "ring", "ring_fp8")


def emit(record: dict[str, Any]) -> dict[str, Any]:
    print(json.dumps(record), flush=True)
    return record


def closeness(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, y = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return {
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
        "max_abs_diff": float(np.abs(x - y).max()),
    }


class Timed:
    """One sample's dispatch, step times and output."""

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
        plan = self.plans[0]
        return {
            "ran": {"ranks": plan.ranks, "split": plan.split, "reason": plan.reason},
            "seconds": round(time.perf_counter() - self.begin, 3),
            # The first step also loads weights and builds kernels.
            "step_seconds": round(statistics.median(steps), 4) if steps else None,
        }


def planned(weights: list[dict[str, Any]], budgets: list[int], **call: Any) -> dict[str, Any]:
    plan = runtime.sampling_ranks(weights, budgets, **call)
    return {"ranks": plan.ranks, "devices": list(plan.devices), "split": plan.split,
            "reason": plan.reason}


def pair_budgets(pair: str, weights: list[dict[str, Any]], capacity: int) -> list[int]:
    """The two device budgets a pair such as `whole:blocks` or `whole:0.25` names.

    The names sit on each side of the layout sizes the selection compares. A number
    is that fraction of the bytes the model keeps resident.
    """
    demand = runtime.host_demand(weights)
    resident, block = demand["streamed"], demand["largest"]
    levels = {
        "whole": capacity,
        # Blocks stay mapped but not all of them, so the rank streams the rest.
        "blocks": (resident + block) // 2,
        # Less than one block.
        "part": block // 2,
    }
    budgets = [levels[name] if name in levels else int(float(name) * resident)
               for name in pair.split(":")]
    emit({"pair": pair, "budgets": budgets,
          "layout": {"resident": resident, "largest_block": block, "capacity": capacity}})
    return budgets


class Cases:
    """The samples of one model and what the selection chooses for each."""

    def __init__(self, name: str, weights: list[dict[str, Any]], cases: list[dict[str, Any]],
                 only: list[str], **plan_call: Any) -> None:
        self.name, self.weights, self.plan_call = name, weights, plan_call
        self.cases = [case for case in cases if not only or case["label"] in only]

    def record(self, pair: str, case: dict[str, Any], budgets: list[int]) -> dict[str, Any]:
        strategy = case.get("strategy", "auto")
        call = {**self.plan_call, "cfg": case["cfg"], "strategy": strategy}
        if "windows" in case:
            call["windows"] = case["windows"]
        choice = planned(self.weights, budgets, **call)
        return {
            "model": self.name, "pair": pair, "case": case["label"], "strategy": strategy,
            "cfg": case["cfg"], "budgets": budgets, "selection": choice,
            # Whether the selection runs the split this case times on both devices. A
            # sample that ran replaces this guess with the split it ran.
            "kept": choice["ranks"] == 2 and strategy in ("auto", choice["split"]),
        }


def on_devices(
    cases: Cases, pair: str, results: list[dict[str, Any]],
    body: Callable[[str, list[int], tuple[runtime.DinksterBackend, ...]], None],
) -> None:
    """Run `body` with both devices opened at the budgets of `pair`. When they cannot be
    opened or loaded, every case is recorded as failed and the next pair still runs."""
    budgets = pair_budgets(pair, cases.weights, runtime.cuda_device_capacity(0))
    backends: list[runtime.DinksterBackend] = []
    try:
        for ordinal, budget in enumerate(budgets):
            backends.append(runtime.DinksterBackend(device_ordinal=ordinal, budget_gib=budget / GIB))
        body(pair, budgets, tuple(backends))
    except (RuntimeError, MemoryError) as exc:
        error = f"{type(exc).__name__}: {exc}"[:400]
        for case in cases.cases:
            record = {**cases.record(pair, case, budgets), "granted": 2, "error": error}
            results.append(emit(record))
    finally:
        for backend in backends:
            backend.close()


def run_cases(
    cases: Cases, pair: str, budgets: list[int], backends: tuple[Any, ...], sample: Any,
    results: list[dict[str, Any]],
) -> None:
    """Time each case on one device and on two, whatever the selection chose. The one
    device is the first the selection chose, which is the one it runs alone when it
    leaves the other out."""
    for case in cases.cases:
        chosen = cases.record(pair, case, budgets)
        alone = chosen["selection"]["devices"][0]
        single: tuple[np.ndarray, float] | None = None
        for granted in (1, 2):
            record = {**chosen, "granted": granted}
            on = backends if granted == 2 else (backends[alone],)
            if granted == 1:
                record["device"] = alone
            try:
                # A short sample first, so that neither side pays loading in its step times.
                sample(case, on, 2, Timed())
                timed = Timed()
                out = np.asarray(sample(case, on, case["steps"], timed))
            except (RuntimeError, MemoryError) as exc:
                results.append(emit({**record, "error": f"{type(exc).__name__}: {exc}"[:400]}))
                continue
            record.update(timed.record())
            if granted == 2:
                # A request the model cannot run falls back to another split on both devices.
                choice = chosen["selection"]
                record["kept"] = choice["ranks"] == 2 and choice["split"] == record["ran"]["split"]
            record["finite"] = bool(np.isfinite(out).all())
            record["sha256"] = hashlib.sha256(out.tobytes()).hexdigest()[:16]
            if granted == 1:
                single = (out, record["step_seconds"])
            elif single is not None:
                record["against_one_device"] = closeness(out, single[0])
                record["speedup"] = round(single[1] / record["step_seconds"], 3)
            results.append(emit(record))


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Sort the two-device samples by whether the selection keeps their split and by
    whether the split ran faster than the one device the selection chose first."""
    groups: dict[str, list[Any]] = {
        "kept and faster": [], "left out and slower": [], "left out and failed": [],
        "kept but slower": [], "kept but failed": [], "left out but faster": [],
    }
    for record in results:
        if record.get("granted") != 2 or "kept" not in record:
            continue
        if "error" in record:
            outcome = "failed"
        elif record["ran"]["ranks"] == 1 or "speedup" not in record:
            # A sample with nothing to share runs on one device whatever it is granted.
            continue
        else:
            outcome = "faster" if record["speedup"] > 1.0 else "slower"
        kept = "kept" if record["kept"] else "left out"
        joiner = "and" if record["kept"] == (outcome == "faster") else "but"
        groups[f"{kept} {joiner} {outcome}"].append(
            [record["model"], record["pair"], record["case"], record.get("speedup")]
        )
    return {"summary": groups}


def minimax(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    models, given = Path(args.models), Path(args.conditioning)
    model = models / args.minimax_model
    lora = models / args.minimax_lora
    text = memoryview(np.fromfile(given / "text.raw", "f").reshape(-1, 5120))
    plain = memoryview(np.fromfile(given / "plain.raw", "f").reshape(-1, 5120))
    tags = (given / "tags.raw").read_bytes()
    image = memoryview(np.fromfile(given / "image.raw", "f").reshape(1, 24, 1, 40, 40))
    frames, height, width, audio = args.frames, args.height // 16, args.width // 16, args.audio
    weights = [{"kind": "minimax_h3.diffusion", "path": str(model), "adapters": [str(lora)],
                "controls": [], "windowed": False}]
    shapes = [[1, 24, frames, height, width], [1, 32, 2, audio]]
    windows = {"temporal": {"schedule": "standard_static", "freenoise": False,
                            "fuse_method": "pyramid", "context_length": args.window_frames,
                            "context_overlap": args.window_overlap, "context_stride": 1,
                            "closed_loop": False, "causal_window_fix": False},
               "sequential_steps": 0, "sequential_carry": 2}
    cases: list[dict[str, Any]] = [
        {"label": "cfg", "cfg": 3.0, "steps": args.steps},
        {"label": "ulysses", "cfg": 1.0, "steps": args.steps, "strategy": "sequence"},
        # With CFG a sequence request that cannot run falls back to split CFG on both
        # devices, which is how two devices without a direct link answer it.
        {"label": "ulysses_with_cfg", "cfg": 3.0, "steps": args.steps, "strategy": "sequence"},
        {"label": "ring", "cfg": 1.0, "steps": args.steps, "strategy": "ring"},
        {"label": "ring_fp8", "cfg": 1.0, "steps": args.steps, "strategy": "ring_fp8"},
        {"label": "windows", "cfg": 1.0, "steps": args.steps, "windows": windows},
        {"label": "one_prediction", "cfg": 1.0, "steps": args.steps},
    ]
    def run(pair: str, budgets: list[int], backends: tuple[runtime.DinksterBackend, ...]) -> None:
        engine = runtime.DinksterDiffusionSampler(model, backends=backends, adapters=[(lora, 1.0)])

        def sample(case: dict[str, Any], on: tuple[Any, ...], steps: int, timed: Timed) -> Any:
            video, _ = engine.sample_av(
                text, plain if case["cfg"] != 1 else None, positive_tags=tags,
                positive_images=(image,), frames=frames, height=height, width=width,
                audio_frames=audio, seed=42, steps=steps, cfg=case["cfg"],
                sampler="res_multistep", attention="auto_exact",
                strategy=case.get("strategy", "auto"), windows=case.get("windows"),
                backends=on, dispatch=timed.dispatch, progress=timed.progress,
            )
            return video

        try:
            run_cases(known, pair, budgets, backends, sample, results)
            emit({"mapped_bytes_by_rank": engine.mapped_bytes_by_rank(), "budgets": budgets})
        finally:
            engine.close()

    known = Cases(f"minimax_h3 {args.width}x{args.height}x{frames}", weights, cases, args.cases,
                  steps=args.steps, shapes=shapes)
    for pair in args.pairs:
        on_devices(known, pair, results, run)


_PROMPTS: list[tuple[Any, Any]] = []


def flux_prompts(args: argparse.Namespace) -> tuple[Any, Any]:
    """A positive and a negative Flux.1 prompt, encoded once on the first device."""
    if not _PROMPTS:
        _PROMPTS.append(_encode_flux_prompts(args))
    return _PROMPTS[0]


def _encode_flux_prompts(args: argparse.Namespace) -> tuple[Any, Any]:
    models = Path(args.models)
    backend = runtime.DinksterBackend(
        device_ordinal=0, budget_gib=runtime.cuda_device_capacity(0) / GIB
    )
    encoder = DinksterFluxTextEncoder(backend, models / args.clip_l, models / args.t5xxl)
    try:
        return (
            encoder.encode("a lighthouse on a cliff at dusk, waves breaking below"),
            encoder.encode("blurry, low quality"),
        )
    finally:
        encoder.close()
        backend.close()


class Small:
    """A short sample of one family on the backends it is given, under the grant of its
    call when it has one, for checks that compare outputs and do not time."""

    def __init__(self, name: str, sampler: Any, path: Path, weights: list[dict[str, Any]],
                 schedule: tuple[int, str], conditioning: dict[str, Any], latent: Any,
                 sample: Any) -> None:
        self.name, self.sampler, self.path, self.weights = name, sampler, path, weights
        # What a managed call declares of the sample: its steps and sampler, the prompts
        # it is given and the shape of the latent it starts from.
        self.schedule, self.conditioning, self.latent = schedule, conditioning, latent
        self.sample = sample


def small_samples(args: argparse.Namespace) -> list[Small]:
    models, given = Path(args.models), Path(args.conditioning)
    text = memoryview(np.fromfile(given / "plain.raw", "f").reshape(-1, 5120))
    positive, negative = flux_prompts(args)

    def minimax(engine: Any, backends: Any, timed: Timed, grant: Any = None) -> Any:
        video, _ = engine.sample_av(
            text, text, frames=5, height=24, width=40, audio_frames=31, seed=7,
            steps=4, cfg=3.0, sampler="res_multistep", backends=backends,
            dispatch=timed.dispatch, progress=timed.progress, grant=grant,
        )
        return video

    def flux1(engine: Any, backends: Any, timed: Timed, grant: Any = None) -> Any:
        return engine.sample(
            (*positive, 3.5), (*negative, 3.5), height=64, width=64, seed=7, steps=4,
            cfg=3.5, sampler="euler", backends=backends,
            dispatch=timed.dispatch, progress=timed.progress, grant=grant,
        )

    def given_text(cfg: float, positive: memoryview, negative: memoryview) -> dict[str, Any]:
        return {"cfg": cfg, "positive": {"shape": list(positive.shape)},
                "negative": {"shape": list(negative.shape)}}

    h3, dev = models / args.minimax_model, models / args.flux_model
    return [
        Small("minimax_h3", runtime.DinksterDiffusionSampler, h3,
              [{"kind": "minimax_h3.diffusion", "path": str(h3), "adapters": [],
                "controls": [], "windowed": False}],
              (4, "res_multistep"), given_text(3.0, text, text),
              {"video": [1, 24, 5, 24, 40], "audio": [1, 32, 2, 31]}, minimax),
        Small("flux1", DinksterFluxSampler, dev, [{"kind": "flux1.diffusion", "path": str(dev)}],
              (4, "euler"), given_text(3.5, positive[0], negative[0]), [1, 16, 64, 64], flux1),
    ]


def digest(out: np.ndarray) -> str:
    return hashlib.sha256(out.tobytes()).hexdigest()[:16]


def changing_devices(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """A resident engine of each family, loaded on one device, sampled on one device,
    then two, then one again."""
    capacity = runtime.cuda_device_capacity(0) / GIB
    for small in small_samples(args):
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity)
        engine = small.sampler(small.path, backends=(first,))
        record: dict[str, Any] = {"model": small.name, "case": "changing_devices", "runs": []}
        outputs = []
        try:
            for granted in (1, 2, 1):
                if granted == 2:
                    engine.ensure_backends((first, second))
                elif outputs:
                    record["parked_bytes"] = engine.park_rank(1)
                timed = Timed()
                on = (first, second)[:granted]
                outputs.append(np.asarray(small.sample(engine, on, timed)).copy())
                record["runs"].append({**timed.record(), "granted": granted,
                                       "sha256": digest(outputs[-1]),
                                       "mapped_bytes_by_rank": engine.mapped_bytes_by_rank()})
            record["one_device_repeats_exactly"] = bool(np.array_equal(outputs[0], outputs[2]))
            record["two_against_one"] = closeness(outputs[1], outputs[0])
        except RuntimeError as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:400]
        finally:
            engine.close()
            first.close()
            second.close()
        results.append(emit(record))


def managed_devices(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """A resident engine of each family under managed execution. Each sample is a call
    with a grant of its own that is assigned the devices the call may use: both, the
    first alone, both, the second alone, and both with the second as rank zero. A call
    that is assigned one device is refused the other, and once the last grant has
    closed the resident engine samples for no one, with that grant or with none.

    Run this part in a process of its own: a device that has served a grant refuses
    loads that carry none.
    """
    capacity = runtime.cuda_device_capacity(0)
    for small in small_samples(args):
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
        record: dict[str, Any] = {"model": small.name, "case": "managed_devices", "runs": []}
        engine: Any = None
        outputs = []
        try:
            for assigned in ((first, second), (first,), (first, second), (second,),
                             (second, first)):
                loaded = () if engine is None else (engine,)
                with runtime.managed_grant(
                    small.weights, models=loaded, factors=loaded, ranks=len(assigned),
                    schedule=small.schedule, conditioning=small.conditioning,
                    latent=small.latent,
                ) as grant:
                    for backend in assigned:
                        grant.assign(backend, capacity)
                    if engine is None:
                        engine = small.sampler(small.path, backends=assigned[:1], grant=grant)
                    engine.ensure_backends(assigned, grant)
                    grant.loaded(engine)
                    timed = Timed()
                    outputs.append(np.asarray(small.sample(engine, assigned, timed, grant)).copy())
                    run = {**timed.record(),
                           "assigned": [backend.device_ordinal for backend in assigned],
                           "sha256": digest(outputs[-1]), "host_required": grant.required,
                           "mapped_bytes_by_rank": engine.mapped_bytes_by_rank()}
                    if len(assigned) == 1:
                        try:
                            small.sample(engine, (first, second), Timed(), grant)
                            run["other_device"] = "sampled without being assigned"
                        except RuntimeError as exc:
                            run["other_device"] = f"refused: {exc}"[:300]
                    record["runs"].append(run)
            stale = {}
            for label, passed in (("with_the_closed_grant", grant), ("with_no_grant", None)):
                try:
                    small.sample(engine, (first, second), Timed(), passed)
                    stale[label] = "sampled after the grant closed"
                except RuntimeError as exc:
                    stale[label] = f"refused: {exc}"[:300]
            record["after_the_grant_closed"] = stale
            record["all_runs_equal"] = all(np.array_equal(out, outputs[0]) for out in outputs)
            record["least_alike"] = min(
                (closeness(out, outputs[0]) for out in outputs[1:]), key=lambda c: c["cosine"]
            )
        except (RuntimeError, MemoryError) as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"[:400]
        finally:
            if engine is not None:
                engine.close()
            first.close()
            second.close()
        results.append(emit(record))


class EarlierSampleExport:
    """The runtime library with the MiniMax-H3 sample routed through the export that
    reports a dispatch without its reason, as callers built before the reason do."""

    def __init__(self, lib: Any, seen: list[tuple[int, str]]) -> None:
        self._lib, self._seen = lib, seen

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lib, name)

    def dk_sample_conditioned_av_f32_with_events_v11(self, *call: Any) -> int:
        current = self._lib.dk_sample_conditioned_av_f32_with_events_v11
        earlier = self._lib.dk_sample_conditioned_av_f32_with_events_v10
        reported = ctypes.CFUNCTYPE(ctypes.c_bool, ctypes.c_size_t, ctypes.c_char_p)
        # The earlier export takes a count of the first ranks where the current one
        # takes the ranks by name.
        handle, ranks, count, *rest = call[:-1]
        if list(ranks) != list(range(count)):
            raise ValueError("The earlier export samples on the first ranks only")
        earlier.argtypes = [current.argtypes[0], ctypes.c_size_t, *current.argtypes[3:-1], reported]
        earlier.restype = current.restype

        def report(ranks: int, split: bytes) -> bool:
            self._seen.append((ranks, split.decode()))
            return True

        return earlier(handle, count, *rest, reported(report))


def earlier_exports(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """The exports that callers built before this selection use give what the current
    exports give: the MiniMax-H3 plan by latent sizes, the MiniMax-H3 sample whose
    dispatch has no reason, and the Flux.1 sample on one device."""
    from dinkster_runtime import flux as flux_binding
    from dinkster_runtime import patcher

    lib = patcher._get_ffi()
    capacity = runtime.cuda_device_capacity(0)
    minimax, flux1 = small_samples(args)
    record: dict[str, Any] = {"case": "earlier_exports"}

    size = ctypes.c_size_t
    plan = lib.dk_h3_sampling_ranks_v2
    plan.argtypes = [size, size, ctypes.c_float, ctypes.c_char_p, ctypes.c_bool,
                     ctypes.c_char_p, size, size, size, size]
    plan.restype = size
    windows = {"temporal": {"schedule": "standard_static", "fuse_method": "pyramid",
                            "context_length": 9, "context_overlap": 3}}
    plans = []
    for strategy, cfg, layers in (("auto", 3.0, {}), ("auto", 1.0, {}), ("sequence", 1.0, {}),
                                  ("ring", 1.0, {}), ("auto", 1.0, windows)):
        earlier = plan(2, 4, cfg, strategy.encode(), False, json.dumps(layers).encode(),
                       17, 45, 80, 93)
        current = runtime.sampling_ranks(
            minimax.weights, [capacity, capacity], 4, cfg,
            [[1, 24, 17, 45, 80], [1, 32, 2, 93]], windows=layers, strategy=strategy,
        )
        plans.append({"strategy": strategy, "cfg": cfg, "windows": bool(layers),
                      "earlier": earlier, "current": current.ranks})
    record["minimax_plans"] = plans
    record["minimax_plans_agree"] = all(p["earlier"] == p["current"] for p in plans)

    first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
    second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
    try:
        engine = minimax.sampler(minimax.path, backends=(first, second))
        try:
            timed = Timed()
            current_video = np.asarray(minimax.sample(engine, (first, second), timed)).copy()
            seen: list[tuple[int, str]] = []
            engine._lib = EarlierSampleExport(lib, seen)
            earlier_video = np.asarray(minimax.sample(engine, (first, second), Timed()))
            engine._lib = lib
            record["minimax_sample"] = {
                "current_dispatch": timed.record()["ran"], "earlier_dispatch": seen,
                "same_output": bool(np.array_equal(current_video, earlier_video)),
            }
        finally:
            engine._lib = lib
            engine.close()

        engine = flux1.sampler(flux1.path, backends=(first,))
        try:
            current_latent = np.asarray(flux1.sample(engine, (first,), Timed())).copy()
            sample = lib.dk_flux_sample_f32
            prompt = ctypes.POINTER(flux_binding._Prompt)
            floats = ctypes.POINTER(ctypes.c_float)
            sample.argtypes = [ctypes.c_void_p, ctypes.c_uint64, size, ctypes.c_float,
                               ctypes.c_char_p, prompt, prompt, size, size, floats, size,
                               patcher._CANCEL_PROBE, patcher._STEP_PROGRESS]
            sample.restype = ctypes.c_int32
            positive, negative = flux_prompts(args)

            def given(text: Any, pooled: Any) -> Any:
                rows, vector = patcher._f32_input(text), patcher._f32_input(pooled)
                return flux_binding._Prompt(rows, len(rows), vector, len(vector), 3.5)

            latent = (ctypes.c_float * (16 * 64 * 64))()
            status = sample(engine._handle, 7, 4, 3.5, b"euler", ctypes.byref(given(*positive)),
                            ctypes.byref(given(*negative)), 64, 64, latent, len(latent),
                            patcher._CANCEL_PROBE(), patcher._STEP_PROGRESS())
            record["flux_sample"] = {
                "status": status,
                "same_output": bool(np.array_equal(
                    current_latent, np.asarray(latent, dtype=np.float32).reshape(1, 16, 64, 64))),
            }
        finally:
            engine.close()
    finally:
        first.close()
        second.close()
    results.append(emit(record))


def flux(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    models = Path(args.models)
    model = models / args.flux_model
    weights = [{"kind": "flux1.diffusion", "path": str(model)}]
    side = args.flux_side // 8
    positive, negative = flux_prompts(args)
    cases: list[dict[str, Any]] = [
        {"label": "cfg", "cfg": 3.5, "steps": args.flux_steps},
        # A Ring request runs Ring on two devices with a direct link. Without one it
        # runs split CFG and says why.
        {"label": "ring", "cfg": 3.5, "steps": args.flux_steps, "strategy": "ring"},
        {"label": "one_prediction", "cfg": 1.0, "steps": args.flux_steps},
    ]
    def run(pair: str, budgets: list[int], backends: tuple[runtime.DinksterBackend, ...]) -> None:
        engine = DinksterFluxSampler(model, backends=backends)

        def sample(case: dict[str, Any], on: tuple[Any, ...], steps: int, timed: Timed) -> Any:
            return engine.sample(
                (*positive, 3.5), (*negative, 3.5), height=side, width=side, seed=42,
                steps=steps, cfg=case["cfg"], sampler="euler",
                strategy=case.get("strategy", "auto"), backends=on,
                dispatch=timed.dispatch, progress=timed.progress,
            )

        try:
            run_cases(known, pair, budgets, backends, sample, results)
            emit({"mapped_bytes_by_rank": engine.mapped_bytes_by_rank(), "budgets": budgets})
        finally:
            engine.close()

    known = Cases(f"flux1 {args.flux_side}px", weights, cases, args.cases,
                  steps=args.flux_steps, shapes=[[1, 16, side, side]])
    for pair in args.pairs:
        on_devices(known, pair, results, run)


def planning_cost(args: argparse.Namespace, results: list[dict[str, Any]]) -> None:
    """What one selection costs before any device is opened."""
    models = Path(args.models)
    weights = [{"kind": "flux1.diffusion", "path": str(models / args.flux_model)}]
    capacity = runtime.cuda_device_capacity(0)
    record: dict[str, Any] = {"case": "planning_cost"}
    # The device that holds the model runs the sample, whichever place it is offered in.
    less = runtime.host_demand(weights)["streamed"] // 2
    record["either_order"] = {
        "larger_first": planned(weights, [capacity, less], steps=20, cfg=3.5,
                                shapes=[[1, 16, 128, 128]]),
        "larger_second": planned(weights, [less, capacity], steps=20, cfg=3.5,
                                 shapes=[[1, 16, 128, 128]]),
    }
    for label, budgets in (("equal", [capacity, capacity]), ("unequal", [capacity, capacity // 4])):
        times = []
        for _ in range(20):
            begin = time.perf_counter()
            runtime.sampling_ranks(weights, budgets, 20, 3.5, [[1, 16, 128, 128]])
            times.append(time.perf_counter() - begin)
        record[f"{label}_budgets_ms"] = round(statistics.median(times) * 1e3, 3)
    results.append(emit(record))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", required=True)
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--parts", default="planning,changing,minimax,flux")
    parser.add_argument("--pairs", default="whole:whole,whole:blocks,blocks:blocks,blocks:whole,whole:0.25,whole:0.1,whole:part",
                        type=lambda text: text.split(","))
    parser.add_argument("--cases", default=[], type=lambda text: text.split(","),
                        help="run only the cases with these labels")
    parser.add_argument("--minimax-model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--minimax-lora",
                        default="loras/research-data3/minimax_h3_ref2v_turbo_4step_v0.1_comfyui_bf16.safetensors")
    parser.add_argument("--frames", type=int, default=17)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--audio", type=int, default=93)
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--window-frames", type=int, default=9)
    parser.add_argument("--window-overlap", type=int, default=3)
    parser.add_argument("--flux-model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--clip-l", default="text_encoders/clip_l.safetensors")
    parser.add_argument("--t5xxl", default="text_encoders/t5xxl_fp16.safetensors")
    parser.add_argument("--flux-side", type=int, default=1024)
    parser.add_argument("--flux-steps", type=int, default=8)
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    results: list[dict[str, Any]] = []
    parts = {"planning": planning_cost, "changing": changing_devices, "minimax": minimax,
             "flux": flux, "managed": managed_devices, "earlier": earlier_exports}
    for part in args.parts.split(","):
        parts[part](args, results)
    summary = summarize(results)
    emit(summary)
    Path(args.out).write_text(json.dumps({"results": results, **summary}, indent=1))


if __name__ == "__main__":
    main()
