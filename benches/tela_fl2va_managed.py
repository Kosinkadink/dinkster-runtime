"""Run paired FL2VA prompts against a managed checkpoint, optionally adding a replica."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

import dinkster_runtime as dk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("conditioning", type=Path, help="NPZ of orange and blue prompt embeddings")
    parser.add_argument("output", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--budget", type=int, required=True, help="GiB per device")
    parser.add_argument("--replica", action="store_true", help="Run the last prompt on a new replica")
    args = parser.parse_args()
    path = args.checkpoint.resolve()
    adapters = [(args.adapter.resolve(), 1.0)] if args.adapter else []
    weights = [dict(kind="minimax_h3.diffusion", path=str(path), controls=[], windowed=False,
                    adapters=[str(file) for file, _ in adapters])]
    print(json.dumps(dk.host_demand(weights)), flush=True)
    devices = [dk.DinksterBackend(args.budget, i) for i in range(2 if args.replica else 1)]
    latent = dict(video=[1, 24, 22, 82, 46], audio=[1, 32, 2, 122])
    sigmas = [1.0, .972973, .923077, .8, .571429, .333333, 0.0]
    engine = None
    result = {}
    try:
        with np.load(args.conditioning, allow_pickle=False) as inputs:
            for index, name in enumerate(("orange", "orange", "blue")):
                text = np.ascontiguousarray(inputs[name], dtype=np.float32)
                cond = dict(cfg=1., positive=dict(shape=list(text.shape)))
                loaded = (engine,) if engine else ()
                ranks = len(devices) if index == 2 else 1
                start = time.perf_counter()
                with dk.managed_grant(weights, models=loaded, factors=loaded, ranks=ranks,
                                      schedule=(6, "euler"), conditioning=cond, latent=latent) as grant:
                    for device in devices[:ranks]:
                        grant.assign(device, args.budget << 30)
                    if not engine:
                        engine = dk.DinksterDiffusionSampler(path, backends=(devices[0],),
                                                             adapters=adapters, grant=grant)
                    if ranks > 1:
                        engine.ensure_backends(devices, grant)
                    grant.loaded(engine)
                    ticks = [time.perf_counter()]
                    video, audio = engine.sample_av(
                        memoryview(text), None, frames=22, height=82, width=46, audio_frames=122,
                        seed=42, steps=6, cfg=1., sampler="euler", sigmas=sigmas, grant=grant,
                        backends=(devices[ranks - 1],), dispatch=print,
                        progress=lambda *_: ticks.append(time.perf_counter()),
                    )
                    print(json.dumps(dict(index=index, prompt=name, load=ticks[0] - start,
                                          sample=time.perf_counter() - ticks[0], steps=np.diff(ticks).tolist(),
                                          host=devices[0].host_ram_pool_stats(), mapped=engine.mapped_bytes_by_rank(),
                                          devices=[d.pool_residency() for d in devices[:ranks]])), flush=True)
                    for kind, values in (("video", video), ("audio", audio)):
                        array = np.array(values, copy=True)
                        if not np.isfinite(array).all():
                            raise ValueError(f"Non-finite {kind} in sample {index}")
                        result[f"{kind}_{index}"] = array
        np.savez(args.output, **result)
    finally:
        if engine:
            engine.close()


if __name__ == "__main__":
    main()
