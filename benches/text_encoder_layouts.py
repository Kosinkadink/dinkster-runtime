"""Run a managed Qwen text encoder in each of its layouts and compare what it encodes
and how long it takes. With `--kind qwen3_llm.generation` the model generates text
instead, and the cases compare the tokens it picks.

The encoder is loaded under a grant of its own for each case and encodes the same
prompt several times:

- `resident`: whole on the first device, granted all of it;
- `offload`: whole on the first device, granted `--small-gib`, so it reads the layers
  that do not fit again in every pass;
- `pp`: a pipeline with a stage on each device, each granted `--small-gib`;
- `tp`: tensor parallel ranks, one on each device, each granted `--small-gib`.

The two splits need two visible CUDA devices and are left out on a machine with one.
Each case prints one JSON line with the seconds its load took, the milliseconds of each
encode (the first reads the weights), the bytes each part keeps on its device, what the
host holds for the encoder, what the runtime says the encoder runs as, and how its
hidden states compare with the `resident` ones. A first line records what
`text_encoder_ranks` chooses for each strategy on the devices at both grants.

    CUDA_VISIBLE_DEVICES=<a>,<b> python text_encoder_layouts.py \
        --checkpoint <qwen3vl text encoder>.safetensors --small-gib 8 --out layouts.json

`--kind qwen25_vl.text` runs the Qwen-Image text encoder, which is given a prompt
instead of token ids.

`--kind qwen3_llm.generation` loads the file as a language model that generates. Each
round picks `--new-tokens` tokens greedily after the same prompt, and a line records the
milliseconds of the prompt and of the new tokens apart. A `direct` case runs first, with
no grant on a backend of its own.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import dinkster_runtime as runtime

GIB = 1 << 30
PROMPT = "A red fox runs through fresh snow at dawn, its breath hanging in the cold air."
STRATEGIES = ("auto", "pp", "tp", "require:pp", "require:tp", "exact:2:auto")


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument(
        "--kind",
        default="qwen3_vl.text",
        choices=("qwen3_vl.text", "qwen25_vl.text", "qwen3_llm.generation"),
    )
    parser.add_argument("--new-tokens", default=64, type=int)
    parser.add_argument("--small-gib", required=True, type=float)
    parser.add_argument("--tokens", default=256, type=int)
    parser.add_argument("--rounds", default=4, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    devices = min(runtime.cuda_visible_device_count(), 2)
    capacity = [runtime.cuda_device_capacity(ordinal) for ordinal in range(devices)]
    small = int(args.small_gib * GIB)
    weights = {"kind": args.kind, "path": str(args.checkpoint)}
    lines: list[dict[str, Any]] = []

    def record(line: dict[str, Any]) -> None:
        lines.append(line)
        print(json.dumps(line), flush=True)

    def chosen(budgets: list[int], strategy: str) -> Any:
        try:
            plan = runtime.text_encoder_ranks([weights], budgets, strategy=strategy)
            return {"method": plan.split, "devices": list(plan.devices), "reason": plan.reason}
        except RuntimeError as refused:
            return {"refused": str(refused)}

    record({
        "case": "plans",
        "device_capacity": capacity,
        "small": small,
        **{
            name: {strategy: chosen(budgets, strategy) for strategy in STRATEGIES}
            for name, budgets in (("at_capacity", capacity), ("at_small", [small] * devices))
        },
    })

    backends = [
        runtime.DinksterBackend(budget_gib=capacity[ordinal] / GIB, device_ordinal=ordinal)
        for ordinal in range(devices)
    ]
    qwen_image = args.kind == "qwen25_vl.text"
    ids = [1000 + (place * 37) % 20000 for place in range(args.tokens)]
    reference: list[np.ndarray] = []

    def generate(case: str, model: Any, grant: Any, loaded: float, more: dict[str, Any]) -> None:
        """`--rounds` greedy generations of `model`, under `grant` when it has one."""
        rounds, prompts, decodes = [], [], []
        tokens = np.zeros(0, "i")
        for _ in range(args.rounds):
            started = time.perf_counter()
            picked, metrics = model.generate(ids, max_new_tokens=args.new_tokens, grant=grant)
            rounds.append(round((time.perf_counter() - started) * 1e3, 1))
            prompts.append(round(metrics["prefill_ms"], 1))
            decodes.append(round(metrics["decode_ms"], 1))
            tokens = np.array(picked, dtype="i")
        line = {
            "case": case,
            **more,
            "load_seconds": round(loaded, 3),
            "generate_ms": rounds,
            "prompt_ms": prompts,
            "new_tokens_ms": decodes,
            "mapped_bytes_by_rank": model.mapped_bytes_by_rank(),
            "host_weight_bytes": runtime.host_weight_bytes_by_model([model])[0],
            "dispatch": model.dispatch,
        }
        if reference:
            same = tokens == reference[0]
            line["tokens_equal"] = bool(same.all())
            line["first_other_token"] = None if same.all() else int(np.argmin(same))
        else:
            reference.append(tokens)
        record(line)
        model.close()

    def run(case: str, method: str, granted: list[int]) -> None:
        declared = {**weights, "tp_ranks": len(granted)} if method == "tp" else weights
        with runtime.managed_grant([declared], ranks=len(granted)) as grant:
            used = backends[: len(granted)]
            for backend, nbytes in zip(used, granted, strict=True):
                grant.assign(backend, nbytes)
            where: Any = used[0] if method == "single" else used
            started = time.perf_counter()
            if args.kind == "qwen3_llm.generation":
                model = runtime.DinksterLlmEngine(
                    tuple(used), args.checkpoint, grant=grant, mode=method
                )
                loaded = time.perf_counter() - started
                grant.loaded(model)
                admitted = {
                    "method": method,
                    "granted": granted,
                    "host_required": grant.required,
                    "host_persistent": grant.persistent,
                }
                generate(case, model, grant, loaded, admitted)
                return
            if qwen_image:
                encoder = runtime.DinksterQwenImageTextEncoder(
                    where, args.checkpoint, grant=grant, method=method
                )
            else:
                encoder = runtime.DinksterQwen3VlEncoder(
                    where, args.checkpoint, grant=grant, method=method
                )
            loaded = time.perf_counter() - started
            grant.loaded(encoder)
            encodes = []
            states = np.zeros(0, "f")
            for _ in range(args.rounds):
                started = time.perf_counter()
                view = (
                    encoder.encode(PROMPT, grant=grant)
                    if qwen_image
                    else encoder.encode_buffer(ids, grant=grant)
                )
                encodes.append(round((time.perf_counter() - started) * 1e3, 1))
                states = np.array(view, dtype="f")
            line = {
                "case": case,
                "method": method,
                "granted": granted,
                "host_required": grant.required,
                "host_persistent": grant.persistent,
                "load_seconds": round(loaded, 3),
                "encode_ms": encodes,
                "mapped_bytes_by_rank": encoder.mapped_bytes_by_rank(),
                "host_weight_bytes": runtime.host_weight_bytes_by_model([encoder])[0],
                "dispatch": encoder.dispatch,
                "shape": list(states.shape),
            }
            if reference:
                want = reference[0].astype("d").ravel()
                got = states.astype("d").ravel()
                line["bit_equal"] = bool(np.array_equal(states, reference[0]))
                line["cosine"] = float(got @ want / np.sqrt((got @ got) * (want @ want)))
                line["max_abs_diff"] = float(np.abs(got - want).max())
            else:
                reference.append(states)
            record(line)
            encoder.close()

    if args.kind == "qwen3_llm.generation":
        # A backend serves loads without a grant or managed calls, never both.
        own = runtime.DinksterBackend(budget_gib=capacity[0] / GIB, device_ordinal=0)
        started = time.perf_counter()
        direct = runtime.DinksterLlmEngine(own, args.checkpoint)
        generate("direct", direct, None, time.perf_counter() - started, {"method": "single"})
        del direct, own
    run("resident", "single", capacity[:1])
    run("offload", "single", [small])
    if devices == 2:
        run("pp", "pp", [small, small])
        run("tp", "tp", [small, small])
    else:
        record({"case": "splits", "skipped": "one CUDA device is visible"})
    args.out.write_text(json.dumps(lines, indent=1) + "\n")


if __name__ == "__main__":
    main()
