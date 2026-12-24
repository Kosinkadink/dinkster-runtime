"""Add a second rank to a resident managed sampler and compare what it samples.

For MiniMax-H3 and Flux.1, one sampler is loaded under a grant on the first device and
samples there. A later call that is assigned both devices adds a replica on the second,
which the runtime lets join only if it shares the first rank's host weights and holds
what its family stated. The sampler then samples on both devices, on the replica alone,
on the first rank alone and on both with the replica as rank zero. Every output has to
equal the one-rank output.

Each call prints one JSON line. It records what the host holds before the call's ranks
are loaded, once they are loaded and after the sample: the bytes the runtime counts for
the sampler's host weights, the bytes its host pool holds and the anonymous memory of
the process. A replica with a host copy of its own would add that copy's size to them.

    CUDA_VISIBLE_DEVICES=<a>,<b> python managed_replica_two_gpus.py \
        --bench <runtime>/benches/rank_selection_two_gpus.py \
        --models ~/Models --conditioning <dir> --out replica.json

The samples are the short ones of the bench's managed part: their weights, schedules,
prompts and latents are read from `--bench`, and each sample passes its call's grant.
Run it in a process of its own: a device that has served a grant refuses loads that
carry none.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
from typing import Any

import numpy as np

import dinkster_runtime as runtime

GIB = 1 << 30


def anonymous_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("RssAnon:"):
            return int(line.split()[1]) * 1024
    raise RuntimeError("The process status has no RssAnon line")


def host(engine: Any, backend: Any) -> dict[str, int]:
    pool = backend.host_ram_pool_stats()
    return {
        "sampler_host_weight_bytes": runtime.host_weight_bytes_by_model([engine])[0],
        "pool_held_bytes": pool["held_host_bytes"],
        "process_anonymous_bytes": anonymous_bytes(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--bench", required=True, type=Path)
    parser.add_argument("--models", required=True)
    parser.add_argument("--conditioning", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--minimax-model",
                        default="diffusion_models/research-data3/minimax_h3_ref2va_int8_convrot.safetensors")
    parser.add_argument("--flux-model", default="diffusion_models/flux1-dev.safetensors")
    parser.add_argument("--clip-l", default="text_encoders/clip_l.safetensors")
    parser.add_argument("--t5xxl", default="text_encoders/t5xxl_fp16.safetensors")
    args = parser.parse_args()
    if runtime.cuda_visible_device_count() != 2:
        raise SystemExit("Expected exactly two visible CUDA devices")
    spec = importlib.util.spec_from_file_location("bench", args.bench)
    assert spec is not None and spec.loader is not None
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)

    given = Path(args.conditioning)
    text = memoryview(np.fromfile(given / "plain.raw", "f").reshape(-1, 5120))
    positive, negative = bench.flux_prompts(args)

    def minimax(engine: Any, backends: Any, timed: Any, grant: Any) -> Any:
        video, _ = engine.sample_av(
            text, text, frames=5, height=24, width=40, audio_frames=31, seed=7,
            steps=4, cfg=3.0, sampler="res_multistep", backends=backends,
            dispatch=timed.dispatch, progress=timed.progress, grant=grant,
        )
        return video

    def flux1(engine: Any, backends: Any, timed: Any, grant: Any) -> Any:
        return engine.sample(
            (*positive, 3.5), (*negative, 3.5), height=64, width=64, seed=7, steps=4,
            cfg=3.5, sampler="euler", backends=backends,
            dispatch=timed.dispatch, progress=timed.progress, grant=grant,
        )

    samples = {"minimax_h3": minimax, "flux1": flux1}
    capacity = runtime.cuda_device_capacity(0)
    results: list[dict[str, Any]] = []
    failures: list[str] = []
    for small in bench.small_samples(args):
        first = runtime.DinksterBackend(device_ordinal=0, budget_gib=capacity / GIB)
        second = runtime.DinksterBackend(device_ordinal=1, budget_gib=capacity / GIB)
        calls = (
            ("one rank", (first,)),
            ("replica joins", (first, second)),
            ("replica alone", (second,)),
            ("first rank alone", (first,)),
            ("both, replica as rank zero", (second, first)),
        )
        engine: Any = None
        outputs: list[np.ndarray] = []
        try:
            for label, assigned in calls:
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
                    record: dict[str, Any] = {
                        "model": small.name, "call": label,
                        "assigned": [backend.device_ordinal for backend in assigned],
                        "ranks_before": len(engine.backends),
                        "host_before": host(engine, first),
                    }
                    engine.ensure_backends(assigned, grant)
                    grant.loaded(engine)
                    record["host_loaded"] = host(engine, first)
                    timed = bench.Timed()
                    sample = samples[small.name]
                    outputs.append(np.asarray(sample(engine, assigned, timed, grant)).copy())
                    record |= {
                        "ranks_after": len(engine.backends),
                        "host_after": host(engine, first),
                        "host_required": grant.required,
                        "ran": timed.record()["ran"],
                        "mapped_bytes_by_rank": engine.mapped_bytes_by_rank(),
                        "sha256": hashlib.sha256(outputs[-1].tobytes()).hexdigest(),
                        "equals_one_rank": bool(np.array_equal(outputs[-1], outputs[0])),
                    }
                    results.append(record)
                    print(json.dumps(record), flush=True)
                    if not record["equals_one_rank"]:
                        failures.append(f"{small.name}: {label} differs from one rank")
                    joined = (record["ranks_before"], record["ranks_after"])
                    if label == "replica joins" and joined != (1, 2):
                        failures.append(f"{small.name}: ranks went {joined}, expected (1, 2)")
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
