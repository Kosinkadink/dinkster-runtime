"""Time stock ComfyUI's text encoders for Flux.1 or MiniMax-H3 on one CUDA device.

ComfyUI is set up as its `main.py` sets it up with no arguments (dynamic VRAM through
comfy-aimdo), the encoders are loaded with `comfy.sd.load_clip`, and each prompt is
encoded the way the CLIP Text Encode node does it: `tokenize`, then
`encode_from_tokens_scheduled`. One JSON document is written with

- the load, split into building the model and the first encode that puts it on the
  device;
- what is resident afterwards (`loaded_size` of the model patcher against its
  `model_size`, and Torch's allocated bytes);
- for every case of `--prompts`, the time of each warm encode of changed text, first
  without instrumentation and then with hooks that time the transformers' forward
  between two device synchronizations and ComfyUI's check that the model is loaded,
  which runs before every encode; what follows the last forward is the copy of the
  result to the host;
- the number of transformer forwards counted, so an encode that did not run is seen.

Each output is written to `--save` as float32, or compared with the file already there.
`--activations bfloat16` is a control that is not stock: ComfyUI computes these encoders
in float32 whatever their weights are stored in, and the control hands its transformers
BF16 instead, the precision the native encoders compute in.

    CUDA_VISIBLE_DEVICES=<uuid> python stock.py --family flux --models ~/Models \
        --prompts prompts.json --save reference --out stock-flux-1.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

BEGAN = time.perf_counter()

import numpy as np  # noqa: E402

FILES = {
    "flux": ("text_encoders/clip_l.safetensors", "text_encoders/t5xxl_fp16.safetensors"),
    "minimax": ("text_encoders/research-data3/qwen3vl_32b_minimax_h3_int8_convrot.safetensors",),
}


def closeness(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    x, y = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return {
        "same_bytes": bool(np.array_equal(a, b)),
        "cosine": float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y))),
        "relative_l2": float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        "max_abs_diff": float(np.abs(x - y).max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--family", required=True, choices=sorted(FILES))
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--save", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"),
                        help="the text encoder precision; ComfyUI's own choice when omitted")
    parser.add_argument("--activations", choices=("bfloat16",),
                        help="a control that is not stock: hand the transformers their "
                             "embeddings in this precision instead of ComfyUI's float32")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()

    import comfy_aimdo.control as aimdo
    import torch
    from comfy.cli_args import args as comfy_args
    from comfy.cli_args import enables_dynamic_vram

    assert enables_dynamic_vram()
    aimdo.init(simple_vram_headroom=None, nvml_pressure=not comfy_args.disable_nvml_pressure)
    import comfy.memory_management
    import comfy.model_management as mm
    import comfy.model_patcher
    import comfy.sd
    import comfy_kitchen

    assert aimdo.init_devices(
        (device.index, int(comfy_args.vram_headroom * 1024**3))
        for device in mm.get_all_torch_devices()
    )
    aimdo.set_log_info()
    comfy.model_patcher.CoreModelPatcher = comfy.model_patcher.ModelPatcherDynamic
    comfy.memory_management.aimdo_enabled = True
    assert torch.cuda.device_count() == 1, "Expected one visible CUDA device"
    started = time.perf_counter()

    def synchronized() -> float:
        torch.cuda.synchronize()
        return time.perf_counter()

    cases = json.loads(args.prompts.read_text())[args.family]
    paths = [str(args.models / name) for name in FILES[args.family]]
    kind = comfy.sd.CLIPType.FLUX if args.family == "flux" else comfy.sd.CLIPType.MINIMAX
    options = {"dtype": getattr(torch, args.dtype)} if args.dtype else {}
    record: dict[str, Any] = {
        "side": "stock", "family": args.family, "requested_dtype": args.dtype,
        "forced_activations": args.activations,
        "comfyui": os.popen(f"git -C {Path(comfy.sd.__file__).parent.parent} rev-parse HEAD").read().strip(),
        "torch": torch.__version__,
        "comfy_kitchen": getattr(comfy_kitchen, "__version__", None),
        "comfy_kitchen_file": comfy_kitchen.__file__,
        "device": torch.cuda.get_device_name(0),
        "device_uuid": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "import_and_setup_seconds": started - BEGAN,
        "files": paths,
    }
    with torch.inference_mode():
        before = synchronized()
        clip = comfy.sd.load_clip(ckpt_paths=paths, clip_type=kind, model_options=options)
        built = synchronized()
        if args.activations:
            forced = getattr(torch, args.activations)
            for child in clip.cond_stage_model.children():
                if not hasattr(child, "transformer"):
                    continue

                def cast(module, given, named, forced=forced):
                    named = dict(named)
                    if named.get("embeds") is not None:
                        named["embeds"] = named["embeds"].to(forced)
                    if "dtype" in named:
                        named["dtype"] = forced
                    return given, named

                child.transformer.register_forward_pre_hook(cast, with_kwargs=True)
        first_case = next(iter(cases.values()))
        clip.encode_from_tokens_scheduled(clip.tokenize(first_case["prompts"][0]))
        first = synchronized()
        record["load"] = {
            "build_model_seconds": built - before,
            "first_encode_seconds": first - built,
            "total_seconds": first - before,
        }
        patcher = clip.patcher
        encoders = {
            name: child.transformer
            for name, child in clip.cond_stage_model.named_children()
            if hasattr(child, "transformer")
        }

        def weights_on_device() -> dict[str, dict[str, int]]:
            """Bytes of the weights dynamic VRAM placed on the device and of those it has
            not, by part of each model: a weight is placed when its module first runs."""
            parts: dict[str, dict[str, int]] = {}
            for name, transformer in encoders.items():
                for path, module in transformer.named_modules():
                    if not hasattr(module, "_v_signature"):
                        continue
                    own = sum(q.numel() * q.element_size() for q in module.parameters(recurse=False))
                    part = parts.setdefault(f"{name}.{path.split('.')[0]}", {"placed": 0, "not_placed": 0})
                    part["placed" if module._v_signature is not None else "not_placed"] += own
            return parts

        def residency() -> dict[str, Any]:
            return {
                "weights_on_device": weights_on_device(),
                "dynamic": bool(patcher.is_dynamic()),
                "load_device": str(patcher.load_device),
                "loaded_size": int(patcher.loaded_size()),
                "model_size": int(patcher.model_size()),
                "torch_allocated": int(torch.cuda.memory_allocated()),
                "torch_reserved": int(torch.cuda.memory_reserved()),
                "device_free_and_total": [int(n) for n in torch.cuda.mem_get_info()],
            }

        record["precision"] = {
            "cond_stage_dtypes": sorted(str(dtype) for dtype in clip.cond_stage_model.dtypes),
            "weights": {},
        }
        for name, transformer in encoders.items():
            sizes: dict[str, int] = {}
            for parameter in transformer.parameters():
                key = str(parameter.dtype)
                sizes[key] = sizes.get(key, 0) + parameter.numel() * parameter.element_size()
            record["precision"]["weights"][name] = sizes

        # The precision the transformers compute in: what their linear layers are handed.
        seen: dict[str, dict[str, int]] = {name: {} for name in encoders}
        hooks = []
        for name, transformer in encoders.items():
            def note(module, inputs, output, name=name):
                if inputs and torch.is_tensor(inputs[0]) and inputs[0].is_floating_point():
                    key = f"{type(module).__name__} in {inputs[0].dtype} out {output.dtype}"
                    seen[name][key] = seen[name].get(key, 0) + 1
            for module in transformer.modules():
                if "Linear" in type(module).__name__:
                    hooks.append(module.register_forward_hook(note))
        clip.encode_from_tokens_scheduled(clip.tokenize(first_case["prompts"][0]))
        for hook in hooks:
            hook.remove()
        record["precision"]["linear_activations"] = seen
        record["resident_after_load"] = residency()

        forwards = {name: 0 for name in encoders}
        spent = {name: 0.0 for name in encoders}
        timing: dict[str, Any] = {"on": False, "first": None, "last": None}
        for name, transformer in encoders.items():
            def enter(module, inputs, name=name):
                forwards[name] += 1
                if timing["on"]:
                    module._began = synchronized()
                    if timing["first"] is None:
                        timing["first"] = module._began

            def leave(module, inputs, output, name=name):
                if timing["on"]:
                    timing["last"] = synchronized()
                    spent[name] += timing["last"] - module._began

            transformer.register_forward_pre_hook(enter)
            transformer.register_forward_hook(leave)

        # ComfyUI checks that the model is loaded before every encode.
        check = mm.load_models_gpu

        def timed_check(*given: Any, **named: Any) -> Any:
            began = synchronized()
            try:
                return check(*given, **named)
            finally:
                if timing["on"]:
                    timing["check"] = timing.get("check", 0.0) + synchronized() - began

        mm.load_models_gpu = timed_check
        args.save.mkdir(parents=True, exist_ok=True)
        record["cases"] = {}
        for label, case in cases.items():
            prompts = case["prompts"]
            out: dict[str, Any] = {key: value for key, value in case.items()
                                   if key not in ("prompts", "token_ids")}
            calls, plain, tokenizing, agreement = 0, [], [], []
            digests, sizes = set(), set()
            counted = dict(forwards)
            for _ in range(args.rounds):
                for index, prompt in enumerate(prompts):
                    began = synchronized()
                    tokens = clip.tokenize(prompt)
                    tokenized = time.perf_counter()
                    ((cond, extra),) = clip.encode_from_tokens_scheduled(tokens)
                    ended = synchronized()
                    calls += 1
                    sizes.add(int(patcher.loaded_size()))
                    digests.add(hash(cond.float().numpy().tobytes()))
                    tokenizing.append(tokenized - began)
                    plain.append(ended - tokenized)
                    outputs = {"cond": cond}
                    if extra.get("pooled_output") is not None:
                        outputs["pooled"] = extra["pooled_output"]
                    for role, tensor in outputs.items():
                        assert tensor.device.type == "cpu", "the node hands on host tensors"
                        values = tensor.float().numpy()
                        assert np.isfinite(values).all()
                        file = args.save / f"{args.family}-{label}-{index}-{role}.f32"
                        if file.exists():
                            kept = np.fromfile(file, "f").reshape(values.shape)
                            agreement.append({"prompt": index, "role": role,
                                              **closeness(values, kept)})
                        else:
                            values.tofile(file)
                            (args.save / f"{file.name}.shape").write_text(
                                json.dumps(list(values.shape)))
                    out["output_shapes"] = {role: list(t.shape) for role, t in outputs.items()}
            out["encode_seconds"] = plain
            out["distinct_outputs_of_prompts"] = [len(digests), len(prompts)]
            out["loaded_size_seen"] = sorted(sizes)
            half = len(plain) // 2
            out["median_first_seen_seconds"] = statistics.median(plain[:half] or plain)
            out["median_repeated_seconds"] = statistics.median(plain[half:])
            out["tokenize_seconds"] = tokenizing
            out["forwards_per_encode"] = {
                name: (forwards[name] - counted[name]) / calls for name in encoders
            }
            # The same prompts again, with the transformers timed between synchronizations.
            timing["on"] = True
            split = []
            for prompt in prompts:
                tokens = clip.tokenize(prompt)
                for name in spent:
                    spent[name] = 0.0
                timing["first"] = timing["last"] = None
                timing["check"] = 0.0
                began = synchronized()
                clip.encode_from_tokens_scheduled(tokens)
                ended = synchronized()
                total = ended - began
                split.append({"total": total, "forward": dict(spent),
                              "before_first_forward": timing["first"] - began,
                              "load_check": timing["check"],
                              "after_last_forward": ended - timing["last"],
                              "remainder": total - sum(spent.values())})
            timing["on"] = False
            out["instrumented"] = split
            out["median_encode_seconds"] = statistics.median(plain)
            out["median_forward_seconds"] = statistics.median(
                sum(item["forward"].values()) for item in split)
            out["median_remainder_seconds"] = statistics.median(
                item["remainder"] for item in split)
            out["median_before_first_forward_seconds"] = statistics.median(
                item["before_first_forward"] for item in split)
            out["median_load_check_seconds"] = statistics.median(
                item["load_check"] for item in split)
            out["median_after_last_forward_seconds"] = statistics.median(
                item["after_last_forward"] for item in split)
            if agreement:
                out["against_saved"] = {
                    "all_same_bytes": all(item["same_bytes"] for item in agreement),
                    "least_cosine": min(item["cosine"] for item in agreement),
                    "most_relative_l2": max(item["relative_l2"] for item in agreement),
                }
            record["cases"][label] = out
        record["resident_at_end"] = residency()
    args.out.write_text(json.dumps(record, indent=1))
    brief = {label: {"median_encode_ms": round(case["median_encode_seconds"] * 1e3, 2),
                     "median_forward_ms": round(case["median_forward_seconds"] * 1e3, 2),
                     "median_before_ms": round(case["median_before_first_forward_seconds"] * 1e3, 2),
                     "median_load_check_ms": round(case["median_load_check_seconds"] * 1e3, 2),
                     "median_after_ms": round(case["median_after_last_forward_seconds"] * 1e3, 2),
                     "first_seen_ms": round(case["median_first_seen_seconds"] * 1e3, 2),
                     "repeated_ms": round(case["median_repeated_seconds"] * 1e3, 2),
                     "distinct": case["distinct_outputs_of_prompts"],
                     "loaded_size_seen": case["loaded_size_seen"],
                     "forwards_per_encode": case["forwards_per_encode"],
                     "against_saved": case.get("against_saved")}
             for label, case in record["cases"].items()}
    print(json.dumps({"load": record["load"], "precision": record["precision"],
                      "resident": record["resident_at_end"], "cases": brief}), flush=True)


if __name__ == "__main__":
    main()
