"""Time the native text encoders for Flux.1 or MiniMax-H3 on one CUDA device.

The prompts go through the node packs' own handles, `NativeFluxClip` and the MiniMax
`NativeClip`: `tokenize`, then `encode_from_tokens_scheduled`, as the CLIP Text Encode
node calls them. With `--arm managed` every encode is a call a worker that manages
memory runs: the handle plans it, the device it reserved is granted its free room, and
the encode runs inside the grant. With `--arm direct` the same handle is called with no
worker, which loads and runs the encoder without grants.

One JSON document is written with

- the load: the time inside the runtime encoder's constructor, and the whole first call;
- what is resident afterwards (the encoder's mapped device bytes against the host
  layout of its weights, and the device pool's figures);
- for every case of `--prompts`, the time of each warm encode of changed text, split
  into planning the call (which also admits it and opens its grant), the runtime's
  encode (tokens to host floats: the forward and the copy of the result off the device,
  so it ends only when the device has finished), the rest of the node call (the
  conditioning it hands on) and closing the call;
- the number of runtime encodes and of encoder loads counted.

Each output is compared with stock ComfyUI's, saved by `stock.py` under `--reference`,
and written to `--save` when that is given, for `agreement.py`.

The script plays the worker with the engine's own `plan_for_invocation` and
`invocation_grants`. It starts no worker, so what a worker adds around a node call is
not in these times. Run it with the runtime's `python/`, the engine's packages and the
node packs on the path, and `DINKSTER_FFI_LIB` naming the built library.

    CUDA_VISIBLE_DEVICES=<uuid> python native.py --family flux --arm managed \
        --models ~/Models --prompts prompts.json --reference reference --out native.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

BEGAN = time.perf_counter()

import numpy as np  # noqa: E402

FILES = {
    "flux": ("text_encoders/clip_l.safetensors", "text_encoders/t5xxl_fp16.safetensors"),
    "minimax": ("text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",),
}
WEIGHT_KINDS = {"flux": ("clip.text", "t5.text"), "minimax": ("qwen3_vl.text",)}


def closeness(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return {
        "same_bytes": bool(np.array_equal(a, b)),
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
        "relative_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        "max_abs_diff": float(np.abs(x - y).max()),
    }


def row_cosines(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x, y = a.astype(np.float64), b.astype(np.float64)
    norms = np.linalg.norm(x, axis=-1) * np.linalg.norm(y, axis=-1)
    return (x * y).sum(-1) / np.where(norms == 0, 1, norms)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--family", required=True, choices=sorted(FILES))
    parser.add_argument("--arm", required=True, choices=("managed", "direct"))
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--save", type=Path, help="write each output here as float32")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    import dinkster_runtime as runtime
    import torch  # noqa: F401  (the Flux handle imports it with its first result; stock.py has it before its load too)
    from dinkster_api.v1 import InvocationView, LocalAssetRef
    from dinkster_memory.reservations import invocation_grants, plan_for_invocation
    from dinkster_pack_helpers import native_memory

    assert runtime.cuda_visible_device_count() == 1, "Expected one visible CUDA device"
    started = time.perf_counter()

    class Files:
        """Grants the script's own files, as the host grants a local model file."""

        def resolve_local(self, binding: str) -> tuple[Path, Any]:
            status = os.stat(binding)
            return Path(binding), (status.st_size, status.st_mtime_ns)

        def reconcile_local(self, binding: str) -> None:
            return None

    def asset(path: Path) -> Any:
        resolver = cast(Any, Files())
        return LocalAssetRef(str(path), path.name, path.stat().st_size, path.name, resolver=resolver)

    paths = [args.models / name for name in FILES[args.family]]
    if args.family == "flux":
        from dinkster_flux import native as pack

        clip: Any = pack.NativeFluxClip(*(asset(path) for path in paths))
        encoder_class, encode_name = runtime.DinksterFluxTextEncoder, "encode"
    else:
        from dinkster_minimax import native as pack

        clip = pack.NativeClip(asset(paths[0]), None)
        encoder_class, encode_name = runtime.DinksterQwen3VlEncoder, "encode_buffer"

    # Count and time what the handle asks of the runtime, without changing it.
    seen: dict[str, Any] = {"loads": 0, "load_seconds": 0.0, "encodes": 0, "spent": 0.0,
                            "encoder": None, "output": None}
    construct, encode = encoder_class.__init__, getattr(encoder_class, encode_name)

    def timed_construct(self: Any, *given: Any, **named: Any) -> None:
        began = time.perf_counter()
        construct(self, *given, **named)
        seen["load_seconds"] += time.perf_counter() - began
        seen["loads"] += 1
        seen["encoder"] = self

    def timed_encode(self: Any, *given: Any, **named: Any) -> Any:
        began = time.perf_counter()
        out = encode(self, *given, **named)
        seen["spent"] += time.perf_counter() - began
        seen["encodes"] += 1
        seen["output"] = out
        return out

    encoder_class.__init__ = timed_construct
    setattr(encoder_class, encode_name, timed_encode)

    invocation = SimpleNamespace(
        node_type="dinkster.conditioning.clip_text_encode",
        inputs={"clip": SimpleNamespace(meta={"reservationPlan": "native"}, resolve=lambda: clip)},
    )
    granted_last: dict[str, int] = {}
    marks: dict[str, float] = {}

    @contextmanager
    def worker_call() -> Iterator[None]:
        """One call as a worker that manages memory runs it: the handle plans it and the
        device it reserved is granted its free room."""
        with ExitStack() as holds, invocation_grants() as granted:
            requests = plan_for_invocation(
                native_memory.plan_reservations, cast(InvocationView, invocation), holds
            )
            for request in requests:
                if request.residency == "ram":
                    granted[request.residency] = request.nbytes
                    continue
                ordinal = int(request.residency.rsplit(":", 1)[1])
                held = request.reusable_bytes or 0
                granted[request.residency] = max(0, runtime.cuda_device_capacity(ordinal) - held)
            granted_last.clear()
            granted_last.update(granted)
            marks["planned"] = time.perf_counter()
            yield

    call = worker_call if args.arm == "managed" else nullcontext

    def encode_once(prompt: str) -> dict[str, float]:
        """One node call, with the time of each part of it."""
        began = time.perf_counter()
        tokens = clip.tokenize(prompt)
        tokenized = time.perf_counter()
        seen["spent"] = 0.0
        marks["planned"] = tokenized
        scope = call()
        scope.__enter__()
        entered = time.perf_counter()
        try:
            clip.encode_from_tokens_scheduled(tokens)
            encoded = time.perf_counter()
        finally:
            scope.__exit__(None, None, None)
        closed = time.perf_counter()
        return {
            "tokenize": tokenized - began,
            "plan_and_grant": entered - tokenized,
            "plan": marks["planned"] - tokenized,
            "open_grants": entered - marks["planned"],
            "runtime_encode": seen["spent"],
            "rest_of_node_call": encoded - entered - seen["spent"],
            "close_call": closed - encoded,
            "call": closed - tokenized,
        }

    def outputs() -> dict[str, np.ndarray]:
        out = seen["output"]
        if args.family == "flux":
            text, pooled = out
            return {"cond": np.asarray(text)[None], "pooled": np.asarray(pooled)[None]}
        return {"cond": np.asarray(out)[None]}

    cases = json.loads(args.prompts.read_text())[args.family]
    weights = [{"kind": kind, "path": str(path)}
               for kind, path in zip(WEIGHT_KINDS[args.family], paths, strict=True)]
    layout = runtime.host_demand(weights)
    record: dict[str, Any] = {
        "side": "native", "arm": args.arm, "family": args.family,
        "runtime": os.popen(f"git -C {Path(runtime.__file__).parent} rev-parse HEAD").read().strip(),
        "nodes": os.popen(f"git -C {Path(pack.__file__).parent} rev-parse HEAD").read().strip(),
        "engine": os.popen(
            f"git -C {Path(plan_for_invocation.__code__.co_filename).parent} rev-parse HEAD"
        ).read().strip(),
        "library": os.environ.get("DINKSTER_FFI_LIB"),
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_capacity": runtime.cuda_device_capacity(0),
        "import_and_setup_seconds": started - BEGAN,
        "files": [str(path) for path in paths],
        "host_layout_of_weights": layout,
    }
    first_case = next(iter(cases.values()))
    first = encode_once(first_case["prompts"][0])
    record["load"] = {
        "runtime_load_seconds": seen["load_seconds"],
        "first_call_seconds": first["call"],
        "first_call_parts": first,
    }
    encoder = seen["encoder"]
    backend = encoder.backend

    def residency() -> dict[str, Any]:
        return {
            "encoder_mapped_bytes": int(encoder.mapped_vmm_bytes),
            "backend_allocated_bytes": int(backend.allocated_vmm_bytes),
            "pool": backend.pool_stats(),
            "granted_last_call": dict(granted_last),
        }

    record["resident_after_load"] = residency()
    record["cases"] = {}
    for label, case in cases.items():
        prompts = case["prompts"]
        out: dict[str, Any] = {key: value for key, value in case.items()
                               if key not in ("prompts", "token_ids")}
        parts: list[dict[str, float]] = []
        agreement: list[dict[str, Any]] = []
        counted, mapped, digests = seen["encodes"], set(), set()
        for _ in range(args.rounds):
            for index, prompt in enumerate(prompts):
                if "token_ids" in case:
                    assert clip.tokenize(prompt) == case["token_ids"][index], "tokens differ from stock"
                parts.append(encode_once(prompt))
                mapped.add(int(encoder.mapped_vmm_bytes))
                produced = outputs()
                digests.add(hash(produced["cond"].tobytes()))
                out["output_shapes"] = {role: list(v.shape) for role, v in produced.items()}
                for role, values in produced.items():
                    assert np.isfinite(values).all()
                    if args.save:
                        args.save.mkdir(parents=True, exist_ok=True)
                        values.tofile(args.save / f"{args.family}-{label}-{index}-{role}.f32")
                    file = args.reference / f"{args.family}-{label}-{index}-{role}.f32"
                    kept = np.fromfile(file, "f").reshape(values.shape)
                    item = {"prompt": index, "role": role, **closeness(values, kept)}
                    if role == "cond":
                        rows = row_cosines(values[0], kept[0])
                        own = case.get("t5_own_tokens", len(rows))
                        item["cosine_own_tokens"] = closeness(values[0, :own], kept[0, :own])["cosine"]
                        item["least_row_cosine_own_tokens"] = float(rows[:own].min())
                        item["own_rows_under_0.99"] = int((rows[:own] < 0.99).sum())
                        item["own_rows"] = int(own)
                        item["least_row_cosine_all_rows"] = float(rows.min())
                    agreement.append(item)
        out["parts"] = parts
        out["runtime_encodes_per_call"] = (seen["encodes"] - counted) / len(parts)
        out["mapped_bytes_seen"] = sorted(mapped)
        out["distinct_outputs_of_prompts"] = [len(digests), len(prompts)]
        half = len(parts) // 2
        out["median_first_seen_seconds"] = statistics.median(
            part["call"] for part in (parts[:half] or parts))
        out["median_repeated_seconds"] = statistics.median(part["call"] for part in parts[half:])
        for key in ("call", "plan_and_grant", "plan", "open_grants", "runtime_encode",
                    "rest_of_node_call", "close_call", "tokenize"):
            out[f"median_{key}_seconds"] = statistics.median(part[key] for part in parts)
        out["against_stock"] = {
            role: {
                "least_cosine": min(i["cosine"] for i in agreement if i["role"] == role),
                "most_relative_l2": max(i["relative_l2"] for i in agreement if i["role"] == role),
            }
            for role in {item["role"] for item in agreement}
        }
        conds = [item for item in agreement if item["role"] == "cond"]
        out["against_stock"]["cond"]["least_row_cosine_own_tokens"] = min(
            item["least_row_cosine_own_tokens"] for item in conds)
        out["against_stock"]["cond"]["least_row_cosine_all_rows"] = min(
            item["least_row_cosine_all_rows"] for item in conds)
        out["against_stock"]["cond"]["least_cosine_own_tokens"] = min(
            item["cosine_own_tokens"] for item in conds)
        # Each prompt is compared once per round; count its rows once.
        once = conds[: len(prompts)]
        out["against_stock"]["cond"]["own_rows_under_0.99"] = [
            sum(item["own_rows_under_0.99"] for item in once),
            sum(item["own_rows"] for item in once),
        ]
        out["agreement"] = agreement
        worst = min(conds, key=lambda item: item["least_row_cosine_own_tokens"])
        out["against_stock"]["cond"]["worst_prompt"] = worst["prompt"]
        record["cases"][label] = out
    record["encoder_loads"] = seen["loads"]
    record["resident_at_end"] = residency()
    args.out.write_text(json.dumps(record, indent=1))
    brief = {label: {"median_call_ms": round(case["median_call_seconds"] * 1e3, 2),
                     "median_runtime_encode_ms": round(case["median_runtime_encode_seconds"] * 1e3, 2),
                     "median_plan_and_grant_ms": round(case["median_plan_and_grant_seconds"] * 1e3, 2),
                     "median_plan_ms": round(case["median_plan_seconds"] * 1e3, 2),
                     "median_rest_ms": round(case["median_rest_of_node_call_seconds"] * 1e3, 2),
                     "first_seen_ms": round(case["median_first_seen_seconds"] * 1e3, 2),
                     "repeated_ms": round(case["median_repeated_seconds"] * 1e3, 2),
                     "distinct": case["distinct_outputs_of_prompts"],
                     "mapped_bytes_seen": case["mapped_bytes_seen"],
                     "runtime_encodes_per_call": case["runtime_encodes_per_call"],
                     "against_stock": case["against_stock"]}
             for label, case in record["cases"].items()}
    print(json.dumps({"load": record["load"], "layout": layout,
                      "resident": record["resident_at_end"], "loads": seen["loads"],
                      "cases": brief}), flush=True)


if __name__ == "__main__":
    main()
