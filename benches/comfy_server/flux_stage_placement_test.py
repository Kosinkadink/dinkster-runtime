#!/usr/bin/env python3
"""Check that Flux.1 dev text encoding, sampling and decoding return the same values at
every device budget.

Each budget runs the three stages of `dinkster_runtime.flux` in its own process. The first
budget is the reference. A later budget samples from the reference's text and decodes the
reference's latent, so a difference names the stage that made it, and every output must
equal the reference's value for value.

Equal outputs prove nothing where a budget placed a stage as the reference did. The receipt
has the device bytes each stage's model held when the stage ended, and its `coverage` says
of each stage whether a budget placed it differently (`changed_placement`) or every
comparison ran with the reference's placement (`equal_output_only`). The test fails when no
stage was compared across different placements; choose budgets until the stages under test
are `changed_placement`.

    flux_stage_placement_test.py --models-dir ~/Models --ffi-lib target/release/libdinkster_ffi.so \
        --budgets-gib 0,8 --out results/comfy_server/flux_stage_placement.json

A budget of `0` is the whole card.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import tempfile
from pathlib import Path

PROMPT = (
    "A red fox sitting on a mossy log in a misty pine forest at dawn, soft light through "
    "the trees, detailed fur, shallow depth of field."
)
# Each output and the stage whose model produced it.
OUTPUTS = {"text": "text", "pooled": "text", "latent": "sampling", "image": "decode"}


def run_budget(args: argparse.Namespace, budget: float, reference: str | None, out: str, facts) -> None:
    os.environ["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    import numpy as np

    import dinkster_runtime as rt

    models = Path(args.models_dir)
    backend = rt.DinksterBackend(
        budget_gib=budget or rt.cuda_device_capacity(args.device) / 2**30, device_ordinal=args.device
    )
    encoder = rt.DinksterFluxTextEncoder(
        backend, models / "text_encoders" / args.clip_l, models / "text_encoders" / args.t5
    )
    text, pooled = (np.asarray(v) for v in encoder.encode(PROMPT))
    placement = {"text": encoder.mapped_vmm_bytes}
    given = {"text": text, "pooled": pooled}
    if reference:
        with np.load(reference) as saved:
            given = {name: saved[name] for name in ("text", "pooled", "latent")}
    sampler = rt.DinksterFluxSampler(models / "diffusion_models" / args.checkpoint, backends=(backend,))
    side = args.side // 8
    latent = np.asarray(
        sampler.sample(
            (memoryview(given["text"]), memoryview(given["pooled"]), 3.5), None,
            height=side, width=side, seed=args.seed, steps=args.steps, cfg=1.0, sampler="euler",
        )
    )
    placement["sampling"] = sum(sampler.mapped_bytes_by_rank())
    vae = rt.DinksterFluxVae(backend, models / "vae" / args.vae)
    image = np.asarray(vae.decode(memoryview(given["latent"] if reference else latent)))
    placement["decode"] = vae.mapped_vmm_bytes
    facts["device_bytes"] = placement
    facts["refused"] = backend.pool_stats()["refused"]
    np.savez(out, text=text, pooled=pooled, latent=latent, image=image)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", required=True, help="directory with diffusion_models/, text_encoders/, vae/")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budgets-gib", default="0,8", help="comma separated; the first is the reference")
    ap.add_argument("--checkpoint", default="flux1-dev.safetensors")
    ap.add_argument("--clip-l", default="clip_l.safetensors")
    ap.add_argument("--t5", default="t5xxl_fp16.safetensors")
    ap.add_argument("--vae", default="ae.safetensors")
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1064)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()
    budgets = [float(v) for v in args.budgets_gib.split(",")]
    assert len(budgets) > 1, "Give a reference budget and at least one other"

    import numpy as np

    ctx = mp.get_context("spawn")
    receipt = {"checkpoint": args.checkpoint, "side": args.side, "steps": args.steps, "seed": args.seed, "budgets": {}}
    failures = []
    coverage = dict.fromkeys(OUTPUTS.values(), "equal_output_only")
    with tempfile.TemporaryDirectory() as tmp, ctx.Manager() as manager:
        reference = None
        placed = {}
        for budget in budgets:
            name = "whole card" if budget == 0 else f"{budget:g} GiB"
            out = str(Path(tmp) / f"{len(receipt['budgets'])}.npz")
            facts = manager.dict()
            child = ctx.Process(target=run_budget, args=(args, budget, reference, out, facts))
            child.start()
            child.join()
            assert child.exitcode == 0, f"The stages did not finish at {name}"
            row = dict(facts)
            if reference is None:
                reference, placed = out, row["device_bytes"]
            else:
                for stage, held in row["device_bytes"].items():
                    if held != placed[stage]:
                        coverage[stage] = "changed_placement"
                # Closed before the directory is removed: Windows keeps an open file.
                with np.load(reference) as expected, np.load(out) as found:
                    for output in OUTPUTS:
                        difference = np.abs(found[output] - expected[output])
                        row[output] = {
                            "equal": bool(np.array_equal(found[output], expected[output])),
                            "differing_values": int(np.count_nonzero(difference)),
                            "max_abs_difference": float(difference.max()),
                        }
                        print(f"{name}, {output}: {row[output]}", flush=True)
                        if not row[output]["equal"]:
                            failures.append(f"{output} at {name}")
            receipt["budgets"][name] = row
    if "changed_placement" not in coverage.values():
        failures.append("no budget placed a stage differently from the reference")
    receipt["coverage"] = coverage
    receipt["failures"] = failures
    print(f"coverage: {coverage}", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    assert not failures, "; ".join(failures)


if __name__ == "__main__":
    main()
