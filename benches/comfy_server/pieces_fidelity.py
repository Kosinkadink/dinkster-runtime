#!/usr/bin/env python3
"""Compares the MiniMax-H3 text encoder and VAE decoders run by dinkster-runtime with
ComfyUI's own, in the real ComfyUI server.

Every run routes the diffusion model through dinkster-runtime and samples one step, so the
sampler's latent is the same wherever the text encoder's output is the same. The first run
routes nothing else. Each further run routes one more piece, named by the workflow's
`text_encoder_loader`, `video_vae_loader` or `audio_vae_loader`, and its output is compared
with the first run's:

- the text encoder's conditioning,
- the frames the video VAE decodes,
- the waveform the audio VAE decodes.

The receipt has, for each piece, the cosine similarity with ComfyUI's output and the root
mean square error relative to the root mean square of ComfyUI's output, and the state of the
runtime's device memory pool after the run.

    pieces_fidelity.py --comfy-dir ~/ComfyUI --models-dir ~/Models --workflow workflows/minimax_h3.json \
        --conditioning-node cond --frames-node decode_video --audio-node decode_audio \
        --ffi-lib target/release/libdinkster_ffi.so --out results/comfy_server/minimax_h3_pieces_fidelity.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from client import routed  # noqa: E402
from fidelity import ancestors, run_side  # noqa: E402

# Workflow key that routes a piece, and the saved tensor that is the piece's output.
# The saved tensor that holds the latents of a workflow's keyframes, when it has any: the
# video VAE's encode, compared from the run that routes the video VAE.
KEYFRAME_LATENTS = 3
PIECES = {"text_encoder": ("text_encoder_loader", 0), "video_vae": ("video_vae_loader", 1), "audio_vae": ("audio_vae_loader", 2)}


def pieces_prompt(spec: dict, args: argparse.Namespace) -> dict:
    prompt = routed(spec)
    save = {
        "class_type": "DinksterSaveWorkflowTensors",
        "inputs": {
            "conditioning": [args.conditioning_node, 0],
            "images": [args.frames_node, 0],
            "audio": [args.audio_node, 0],
            "filename": "fidelity.safetensors",
        },
    }
    keep = set().union(*(ancestors(prompt, n) for n in (args.conditioning_node, args.frames_node, args.audio_node)))
    prompt = {k: v for k, v in prompt.items() if k in keep}
    prompt["fidelity_save"] = save
    return prompt


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--conditioning-node", required=True, help="node whose first output is the conditioning")
    ap.add_argument("--frames-node", required=True, help="the video VAE's decode node")
    ap.add_argument("--audio-node", required=True, help="the audio VAE's decode node")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--seed", type=int, default=1064)
    ap.add_argument("--left-gib", type=float, default=None, help="device memory to leave free; the whole card when omitted")
    ap.add_argument("--runtime-left-gib", type=float, action="append", default=[],
                    help="also run all routed pieces together at this GiB left and check value-for-value equality against the whole card")
    ap.add_argument("--reference-server-args", default="",
                    help="extra arguments passed to the reference ComfyUI server (for example --fp32-text-enc)")
    ap.add_argument("--runtime-python", default=str(HERE.parent.parent / "python"))
    ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE", help="override a workflow input, JSON value")
    ap.add_argument("--repeat-reference", action="store_true",
                    help="run ComfyUI's own pieces a second time and report how far its outputs are from the first run's: the difference a piece cannot be held under")
    ap.add_argument("--keep-tensors", help="directory to save each run's tensors in, as <run>.pt, for a closer look")
    args = ap.parse_args()
    args.pool_stats = True

    spec = json.loads(Path(args.workflow).read_text())
    for item in args.set:
        target, value = item.split("=", 1)
        node_id, input_name = target.split(".", 1)
        spec["prompt"][node_id]["inputs"][input_name] = json.loads(value)
    seed_node, seed_input = spec["seed"]
    spec["prompt"][seed_node]["inputs"][seed_input] = args.seed
    missing = [key for key, _ in PIECES.values() if key not in spec]
    if missing:
        raise SystemExit(f"the workflow does not name: {', '.join(missing)}")

    out = Path(args.out).resolve()
    log_dir = out.parent / (out.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    paths_yaml = log_dir / "extra_model_paths.yaml"
    paths_yaml.write_text(
        "bench:\n"
        f"  base_path: {Path(args.models_dir).resolve()}\n"
        "  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  loras: loras\n  checkpoints: checkpoints\n  latent_upscale_models: latent_upscale_models\n"
        "route:\n"
        f"  custom_nodes: {HERE / 'custom_nodes'}\n"
    )

    def run(name: str, route_keys: list[str], left_gib: float | None = args.left_gib, extra_server_args: str = "") -> tuple[list[torch.Tensor], dict | None]:
        side_spec = {k: v for k, v in spec.items() if k not in {key for key, _ in PIECES.values()} or k in route_keys}
        prompt = pieces_prompt(side_spec, args)
        tensors, pool = asyncio.run(run_side(args, prompt, paths_yaml, log_dir / f"{name}.server.log", "runtime", left_gib, extra_server_args))
        print(f"{name}: tensors of {[t.numel() for t in tensors]} values", flush=True)
        if args.keep_tensors:
            Path(args.keep_tensors).mkdir(parents=True, exist_ok=True)
            torch.save(tensors, Path(args.keep_tensors) / f"{name}.pt")
        return tensors, pool

    reference, _ = run("comfy_pieces", [], extra_server_args=args.reference_server_args)
    result = {}

    def compare(x: torch.Tensor, ref: torch.Tensor) -> dict:
        return {
            "cosine_similarity": float(torch.dot(x, ref) / (x.norm() * ref.norm())),
            "relative_rms_error": float((x - ref).norm() / ref.norm()),
        }

    def same_values(x: torch.Tensor, ref: torch.Tensor) -> dict:
        diff = (x - ref).abs()
        return {
            "equal": bool(torch.equal(x, ref)),
            "max_abs_difference": float(diff.max()),
            "relative_rms_error": float((x - ref).norm() / ref.norm()),
        }

    repeat = None
    if args.repeat_reference:
        again, _ = run("comfy_pieces_again", [], extra_server_args=args.reference_server_args)
        names = ["conditioning", "frames", "waveform", "keyframe_latents"]
        repeat = {names[i]: compare(again[i], reference[i]) for i in range(len(reference))}
        for name, r in repeat.items():
            print(f"ComfyUI against itself, {name}: cosine similarity {r['cosine_similarity']:.6f}, relative error {r['relative_rms_error']:.4f}", flush=True)
    pools = {}
    comparisons = [(name, key, index) for name, (key, index) in PIECES.items()]
    if len(reference) > KEYFRAME_LATENTS:
        comparisons.append(("video_vae_keyframes", PIECES["video_vae"][0], KEYFRAME_LATENTS))
    ran: dict[str, list[torch.Tensor]] = {}
    for name, key, index in comparisons:
        if key not in ran:
            ran[key], pools[name] = run(name, [key])
        x, ref = ran[key][index], reference[index]
        if x.numel() != ref.numel():
            raise SystemExit(f"{name}: {x.numel()} values against ComfyUI's {ref.numel()}")
        result[name] = compare(x, ref)
        print(f"{name}: cosine similarity {result[name]['cosine_similarity']:.6f}, relative error {result[name]['relative_rms_error']:.4f}", flush=True)

    all_keys = [key for key, _ in PIECES.values()]
    against_whole_card = {}
    if args.runtime_left_gib:
        whole_all, pools["all_pieces"] = run("all_pieces", all_keys, left_gib=None)
        tensor_names = ["conditioning", "frames", "waveform", "keyframe_latents"][:len(whole_all)]
        result["all_pieces"] = {
            tensor_names[i]: compare(whole_all[i], reference[i]) for i in range(len(whole_all))
        }
        for gib in args.runtime_left_gib:
            tag = f"all_pieces_{gib:g}gib_left"
            lvl_tensors, pools[tag] = run(tag, all_keys, left_gib=gib)
            result[tag] = {
                tensor_names[i]: compare(lvl_tensors[i], reference[i]) for i in range(len(lvl_tensors))
            }
            against_whole_card[tag] = {
                tensor_names[i]: same_values(lvl_tensors[i], whole_all[i]) for i in range(len(lvl_tensors))
            }
            for tname, eq in against_whole_card[tag].items():
                print(
                    f"{tag}, {tname}: equal={eq['equal']}, max_abs_diff={eq['max_abs_difference']:.6g}, rel_err={eq['relative_rms_error']:.4g}",
                    flush=True,
                )

    payload = {
        "workflow": spec.get("name"),
        "device_memory_left_gib": args.left_gib,
        "reference_server_args": args.reference_server_args or None,
        "compared_with": "ComfyUI's own text encoder and VAEs, with the diffusion model routed through dinkster-runtime in every run",
        "pieces": result,
        "comfyui_against_itself": repeat,
        "runtime_pool": pools,
    }
    if against_whole_card:
        payload["against_whole_card"] = against_whole_card
    out.write_text(json.dumps(payload, indent=1) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()
