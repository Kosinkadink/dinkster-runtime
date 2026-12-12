#!/usr/bin/env python3
"""Measures how close a quantized checkpoint's sampler output is to the full-precision
checkpoint's, in the real ComfyUI server, stock and routed through dinkster-runtime.

Three servers run one after the other: stock ComfyUI on the full-precision checkpoint (the
reference), stock ComfyUI on the workflow's checkpoint, and the workflow's checkpoint routed
through dinkster-runtime. Each runs the workflow up to its sampler with the same seed and
saves the sampler's latent. Give the workflow one step (`--set`) and the latent is the model's
prediction from one call. With `--lora`, every side loads the LoRA with ComfyUI's
`LoraLoaderModelOnly`, so the reference has it added to the full-precision weights.

The receipt has, for each side and each tensor of the latent (video and audio are separate
tensors), the cosine similarity with the reference and the root mean square error relative
to the reference's root mean square.

    fidelity.py --comfy-dir ~/ComfyUI --models-dir ~/Models --workflow workflows/minimax_h3.json \
        --reference minimax_h3_fl2va_bf16.safetensors --set sigmas.steps=1 \
        --ffi-lib target/release/libdinkster_ffi.so --out results/comfy_server/minimax_h3_fidelity.json
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import aiohttp
import torch
from safetensors.torch import load_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from client import routed  # noqa: E402


def ancestors(prompt: dict, node_id: str) -> set[str]:
    seen: set[str] = set()
    todo = [node_id]
    while todo:
        n = todo.pop()
        if n in seen:
            continue
        seen.add(n)
        todo += [v[0] for v in prompt[n]["inputs"].values() if isinstance(v, list) and len(v) == 2 and v[0] in prompt]
    return seen


def fidelity_prompt(spec: dict, side: str, lora: tuple[str, float] | None) -> dict:
    """The workflow up to its sampler, with the LoRA after the model and the latent saved."""
    prompt = routed(spec) if side == "runtime" else json.loads(json.dumps(spec["prompt"]))
    model = "dinkster_route" if side == "runtime" else spec["model_loader"]
    if lora is not None:
        for node in prompt.values():
            for name, value in node["inputs"].items():
                if isinstance(value, list) and value[:2] == [model, 0]:
                    node["inputs"][name] = ["fidelity_lora", 0]
        prompt["fidelity_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": [model, 0], "lora_name": lora[0], "strength_model": lora[1]},
        }
    keep = ancestors(prompt, spec["sampler_node"])
    prompt = {k: v for k, v in prompt.items() if k in keep}
    prompt["fidelity_save"] = {
        "class_type": "DinksterSaveLatentTensors",
        "inputs": {"samples": [spec["sampler_node"], 0], "filename": "fidelity.safetensors"},
    }
    return prompt


async def run_side(args, prompt: dict, paths_yaml: Path, log_path: Path, side: str) -> list[torch.Tensor]:
    env = dict(os.environ)
    if side == "runtime":
        env["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
        env["DINKSTER_RUNTIME_PYTHON"] = str((HERE.parent.parent / "python").resolve())
    out_dir = Path(tempfile.mkdtemp(prefix="comfy_fidelity_out_"))
    cmd = [args.python, "main.py", "--port", str(args.port), "--extra-model-paths-config", str(paths_yaml), "--output-directory", str(out_dir)]
    server = subprocess.Popen(cmd, cwd=str(Path(args.comfy_dir).resolve()), env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
            started = time.perf_counter()
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"the ComfyUI server exited during startup; see {log_path}")
                try:
                    async with session.get(f"{base}/system_stats"):
                        break
                except aiohttp.ClientError:
                    if time.perf_counter() - started > 300:
                        raise RuntimeError(f"the ComfyUI server did not answer in 300 s; see {log_path}")
                    await asyncio.sleep(0.25)
            client_id = uuid.uuid4().hex
            async with session.ws_connect(f"{base}/ws?clientId={client_id}") as ws:
                async with session.post(f"{base}/prompt", json={"prompt": prompt, "client_id": client_id}) as resp:
                    body = await resp.json()
                    if "prompt_id" not in body:
                        raise RuntimeError(f"the server refused the workflow: {json.dumps(body)[:3000]}")
                async for msg in ws:
                    if msg.type != aiohttp.WSMsgType.TEXT:
                        continue
                    event = json.loads(msg.data)
                    data = event.get("data", {})
                    if data.get("prompt_id") != body["prompt_id"]:
                        continue
                    if event["type"] == "execution_error":
                        raise RuntimeError(f"the workflow failed in the server: {json.dumps(data)[:3000]}")
                    if event["type"] == "executing" and data.get("node") is None:
                        break
                else:
                    raise RuntimeError("the server closed the websocket before the prompt ended")
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
    saved = load_file(out_dir / "fidelity.safetensors")
    return [saved[f"tensor_{i}"].double().flatten() for i in range(len(saved))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--reference", required=True, help="full-precision checkpoint, as the model loader names it")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--seed", type=int, default=1064)
    ap.add_argument("--lora", help="LoRA file; its directory is added to the server's LoRA folders")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE", help="override a workflow input, JSON value")
    args = ap.parse_args()

    spec = json.loads(Path(args.workflow).read_text())
    for item in args.set:
        target, value = item.split("=", 1)
        node_id, input_name = target.split(".", 1)
        spec["prompt"][node_id]["inputs"][input_name] = json.loads(value)
    seed_node, seed_input = spec["seed"]
    spec["prompt"][seed_node]["inputs"][seed_input] = args.seed
    file_input = spec.get("model_file", {"input": "unet_name"})["input"]
    lora = None
    lora_dirs = ""
    if args.lora:
        lora_path = Path(args.lora).resolve()
        lora = (lora_path.name, args.lora_strength)
        lora_dirs = f"lora:\n  loras: {lora_path.parent}\n"

    out = Path(args.out).resolve()
    log_dir = out.parent / (out.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    paths_yaml = log_dir / "extra_model_paths.yaml"
    paths_yaml.write_text(
        "bench:\n"
        f"  base_path: {Path(args.models_dir).resolve()}\n"
        "  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  loras: loras\n  checkpoints: checkpoints\n  latent_upscale_models: latent_upscale_models\n"
        "route:\n"
        f"  custom_nodes: {HERE / 'custom_nodes'}\n" + lora_dirs
    )

    latents = {}
    for side in ("reference", "comfy", "runtime"):
        side_spec = json.loads(json.dumps(spec))
        if side == "reference":
            side_spec["prompt"][spec["model_loader"]]["inputs"][file_input] = args.reference
        prompt = fidelity_prompt(side_spec, side, lora)
        latents[side] = asyncio.run(run_side(args, prompt, paths_yaml, log_dir / f"{side}.server.log", side))
        print(f"{side}: latent tensors of {[t.numel() for t in latents[side]]} values", flush=True)

    result = {}
    for side in ("comfy", "runtime"):
        result[side] = [
            {
                "cosine_similarity": float(torch.dot(x, ref) / (x.norm() * ref.norm())),
                "relative_rms_error": float((x - ref).norm() / ref.norm()),
            }
            for x, ref in zip(latents[side], latents["reference"])
        ]
        for i, r in enumerate(result[side]):
            print(f"{side}, latent tensor {i}: cosine similarity {r['cosine_similarity']:.5f}, relative error {r['relative_rms_error']:.4f}")
    receipt = {
        "workflow": spec["name"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "reference_checkpoint": args.reference,
        "checkpoint": spec["prompt"][spec["model_loader"]]["inputs"][file_input],
        "lora": {"file": lora[0], "strength": lora[1]} if lora else None,
        "seed": args.seed,
        "fidelity": result,
    }
    out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
