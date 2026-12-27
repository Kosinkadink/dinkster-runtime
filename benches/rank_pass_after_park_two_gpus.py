"""Check that a MiniMax-H3 head split or Ring sample finishes after its ranks were parked.

Under managed grants a parked rank gives its weights back to the checkpoint, and the
next sample's first pass has to read them again. A rank that read them as its pass asked
for each block let go of the buffers it read through while its peer waited for it in a
kernel, and neither returned (Kosinkadink/comfy-vibe-station#2911). Each sequence below
samples on one sampler in the order named, parking every rank between samples, and has
to finish within `--limit` seconds. A sequence runs in a process of its own, so one that
does not finish is ended and the others still run.

    CUDA_VISIBLE_DEVICES=<a>,<b> python benches/rank_pass_after_park_two_gpus.py \
        --models ~/Models --conditioning <dir> --out after_park.json

A head split has to equal the one-device sample of its sequence byte for byte. Ring
exchanges keys and values in BF16, so its output is close and not equal: its cosine
with the one-device sample is recorded and has to be above 0.5, which a wrong split is
not. `--conditioning` holds `plain.raw`, `[tokens, 5120]` MiniMax-H3 prompt rows.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

GIB = 1 << 30
# The sequences, each a list of (label, devices that get the low limit, strategy, split).
# The first sample of each is the one-device reference.
ONE = ("one device, whole", None, "auto", "single")
SEQUENCES: dict[str, list[tuple[str, bool | None, str, str]]] = {
    "whole grants: one device, head split": [
        ONE, ("head split", False, "require:sequence", "sequence")],
    "low grants: one device, split CFG, head split": [
        ONE, ("split CFG", True, "auto", "guidance"),
        ("head split", True, "require:sequence", "sequence")],
    "whole grants: one device, ring": [
        ONE, ("ring", False, "require:ring", "ring")],
    "low grants: one device, split CFG, ring": [
        ONE, ("split CFG", True, "auto", "guidance"), ("ring", True, "require:ring", "ring")],
}


def run_sequence(args: argparse.Namespace) -> None:
    import numpy as np

    import dinkster_runtime as runtime

    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    path, steps, cfg = args.models / args.model, args.steps, 3.0
    text = memoryview(np.fromfile(args.conditioning / "plain.raw", "f").reshape(-1, 5120))
    weights = [{"kind": "minimax_h3.diffusion", "path": str(path), "adapters": [],
                "controls": [], "windowed": False}]
    latent = {"video": [1, 24, 17, 45, 80], "audio": [1, 32, 2, 93]}
    capacity, low = runtime.cuda_device_capacity(0), int(args.low_gib * GIB)
    if low >= runtime.host_demand(weights)["streamed"]:
        raise SystemExit("--low-gib has to be below the whole model")
    both = [runtime.DinksterBackend(device_ordinal=o, budget_gib=capacity / GIB) for o in (0, 1)]
    engine: Any = None
    reference: Any = None
    try:
        for label, limited, strategy, expected in SEQUENCES[args.sequence]:
            if engine is not None:
                for rank in range(len(engine.backends)):
                    engine.park_rank(rank)
            assigned = both[:1] if limited is None else both
            limit = low if limited else capacity
            plans: list[Any] = []
            marks: list[float] = []
            loaded = () if engine is None else (engine,)
            started = time.perf_counter()
            with runtime.managed_grant(
                weights, models=loaded, factors=loaded, ranks=len(assigned),
                schedule=(steps, "res_multistep"),
                conditioning={"cfg": cfg, "positive": {"shape": list(text.shape)},
                              "negative": {"shape": list(text.shape)}},
                latent=latent,
            ) as grant:
                for backend in assigned:
                    grant.assign(backend, limit)
                if engine is None:
                    engine = runtime.DinksterDiffusionSampler(path, backends=assigned[:1], grant=grant)
                engine.ensure_backends(assigned, grant)
                grant.loaded(engine)
                video, audio = engine.sample_av(
                    text, text, frames=17, height=45, width=80, audio_frames=93, seed=7,
                    steps=steps, cfg=cfg, sampler="res_multistep", backends=tuple(assigned),
                    strategy=strategy, dispatch=plans.append,
                    progress=lambda step, total: marks.append(time.perf_counter()), grant=grant,
                )
                out = np.concatenate([np.asarray(video).ravel(), np.asarray(audio).ravel()]).copy()
            reference = out if reference is None else reference
            x, y = out.astype(np.float64), reference.astype(np.float64)
            later = [b - a for a, b in itertools.pairwise(marks)]
            print(json.dumps({
                "sequence": args.sequence, "call": label, "strategy": strategy,
                "limits_gib": [round(limit / GIB, 2)] * len(assigned),
                "ran": plans[-1].split if plans else None, "expected": expected,
                # The first step also reads the weights the park gave back.
                "first_step_seconds": round(marks[0] - started, 3) if marks else None,
                "step_seconds": round(statistics.median(later), 4) if later else None,
                "sha256": hashlib.sha256(out.tobytes()).hexdigest()[:16],
                "equals_one_device": bool(np.array_equal(out, reference)),
                "finite": bool(np.isfinite(out).all()),
                "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
            }), flush=True)
    finally:
        if engine is not None:
            engine.close()
        for backend in both:
            backend.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--conditioning", required=True, type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--limit", type=float, default=240.0, help="seconds one sequence may take")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--low-gib", type=float, default=13.0, help="a limit below the whole model")
    parser.add_argument("--model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--sequence", choices=list(SEQUENCES), help="run this one sequence in this process")
    args = parser.parse_args()
    if args.sequence:
        run_sequence(args)
        return
    if args.out is None:
        parser.error("--out is required")
    records: list[dict[str, Any]] = []
    failures: list[str] = []
    for name, calls in SEQUENCES.items():
        command = [sys.executable, __file__, "--sequence", name, "--models", str(args.models),
                   "--conditioning", str(args.conditioning), "--steps", str(args.steps),
                   "--low-gib", str(args.low_gib), "--model", args.model]
        started = time.perf_counter()
        try:
            ran = subprocess.run(command, capture_output=True, text=True, timeout=args.limit)
            lines, error = ran.stdout, ran.stderr.strip().splitlines()[-1:] if ran.returncode else []
            finished = True
        except subprocess.TimeoutExpired as stopped:
            lines = stopped.stdout.decode() if isinstance(stopped.stdout, bytes) else stopped.stdout or ""
            error, finished = [], False
        done = [json.loads(line) for line in lines.splitlines() if line.startswith("{")]
        for record in done:
            print(json.dumps(record), flush=True)
            if record["ran"] != record["expected"]:
                failures.append(f"{name}: {record['call']} ran {record['ran']}")
            elif not record["finite"]:
                failures.append(f"{name}: {record['call']} is not finite")
            elif record["expected"] == "ring":
                if record["cosine"] < 0.5:
                    failures.append(f"{name}: ring has cosine {record['cosine']:.4f}")
            elif not record["equals_one_device"]:
                failures.append(f"{name}: {record['call']} differs from one device")
        summary = {"sequence": name, "finished": finished and len(done) == len(calls),
                   "seconds": round(time.perf_counter() - started, 1),
                   "calls_finished": len(done), "calls": len(calls), "error": error}
        print(json.dumps(summary), flush=True)
        records += [*done, summary]
        if not summary["finished"]:
            stopped_at = calls[len(done)][0] if len(done) < len(calls) else "its end"
            failures.append(
                f"{name}: {stopped_at} did not finish" if not finished
                else f"{name}: {stopped_at} failed: {' '.join(error)}")
    args.out.write_text(json.dumps(records, indent=1))
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
