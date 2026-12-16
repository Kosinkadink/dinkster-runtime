#!/usr/bin/env python3
"""Measures how close a quantized checkpoint's sampler output is to the full-precision
checkpoint's, in the real ComfyUI server, stock and routed through dinkster-runtime.

Three servers run one after the other: stock ComfyUI on the full-precision checkpoint (the
reference), stock ComfyUI on the workflow's checkpoint, and the workflow's checkpoint routed
through dinkster-runtime. Each runs the workflow up to its sampler with the same seed and
saves the sampler's latent. Give the workflow one step (`--set`) and the latent is the model's
prediction from one call. With `--lora`, every side loads the LoRA with ComfyUI's
`LoraLoaderModelOnly`. Stock ComfyUI adds a LoRA to a weight in 16 bits and keeps the sum in
the weight's own type, so a reference on the 16-bit checkpoint keeps only what survives that
rounding; started with `--fp32-unet` (`--reference-server-args`), the reference adds the
LoRA to 32-bit weights, which is the LoRA reference the repository owner set.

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
import contextlib
import json
import os
import shlex
import shutil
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


def fidelity_prompt(spec: dict, side: str, lora: tuple[str, float] | None, windows: tuple[int, int] | None = None) -> dict:
    """The workflow up to its sampler, with the LoRA and then the context windows after the
    model, and the latent saved."""
    prompt = routed(spec) if side == "runtime" else json.loads(json.dumps(spec["prompt"]))
    model = "dinkster_route" if side == "runtime" else spec["model_loader"]
    if windows is not None:
        after = "fidelity_lora" if lora is not None else model
        for node in prompt.values():
            for name, value in node["inputs"].items():
                if isinstance(value, list) and value[:2] == [model, 0]:
                    node["inputs"][name] = ["fidelity_windows", 0]
        prompt["fidelity_windows"] = {
            "class_type": "ContextWindowsManual",
            "inputs": {
                "model": [after, 0], "context_length": windows[0], "context_overlap": windows[1],
                "context_schedule": "standard_static", "context_stride": 1, "closed_loop": False,
                "fuse_method": "pyramid", "dim": 2, "freenoise": False,
                "cond_retain_index_list": "", "split_conds_to_windows": False,
                "latent_retain_index_list": "", "causal_window_fix": True,
            },
        }
        if lora is not None:
            prompt["fidelity_lora"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": [model, 0], "lora_name": lora[0], "strength_model": lora[1]},
            }
            lora = None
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


async def run_prompt(session: aiohttp.ClientSession, base: str, prompt: dict) -> None:
    """Queues the prompt on the server at `base` and waits until it has ended."""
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


def saved_tensors(out_dir: Path) -> list[torch.Tensor]:
    saved = load_file(out_dir / "fidelity.safetensors")
    return [saved[f"tensor_{i}"].double().flatten() for i in range(len(saved))]


@contextlib.asynccontextmanager
async def serving(args, paths_yaml: Path, log_path: Path, side: str, left_gib: float | None = None, extra_server_args: str = ""):
    """Runs a fresh server for the side and yields `(session, base, out_dir)` once it
    answers; `out_dir` is where its workflows save, and is removed when the server stops, so
    read what a prompt saved before leaving the block. With `left_gib`, another process holds
    the rest of the card meanwhile."""
    env = dict(os.environ)
    if side == "runtime":
        env["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
        env["DINKSTER_RUNTIME_PYTHON"] = str(Path(args.runtime_python).resolve())
    ballast = None
    if left_gib is not None:
        ballast = subprocess.Popen(
            [args.python, str(HERE / "ballast.py"), str(int(left_gib * (1 << 30)))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if not ballast.stdout.readline().startswith("ready"):
            raise RuntimeError("the process that holds the rest of the card did not start")
    out_dir = Path(tempfile.mkdtemp(prefix="comfy_fidelity_out_"))
    cmd = [args.python, "main.py", "--port", str(args.port), "--extra-model-paths-config", str(paths_yaml), "--output-directory", str(out_dir)]
    if side == "reference":
        cmd += shlex.split(args.reference_server_args)
    if extra_server_args:
        cmd += shlex.split(extra_server_args)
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
            yield session, base, out_dir
    finally:
        if server.poll() is None:
            if os.name == "nt":
                subprocess.run(["taskkill", "/F", "/T", "/PID", str(server.pid)], capture_output=True)
                server.wait(timeout=30)
            else:
                os.killpg(server.pid, signal.SIGTERM)
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
        if ballast is not None:
            ballast.stdin.close()
            ballast.wait()
        # Each run saves a latent of about 0.7 GiB here.
        shutil.rmtree(out_dir, ignore_errors=True)


async def run_side(args, prompt: dict, paths_yaml: Path, log_path: Path, side: str, left_gib: float | None = None, extra_server_args: str = "") -> tuple[list[torch.Tensor], dict | None]:
    """Runs the prompt in a fresh server and returns the saved latent's tensors and, for the
    runtime side, the state of its device memory pool once the prompt has ended. With
    `left_gib`, another process holds the rest of the card meanwhile."""
    pool = None
    async with serving(args, paths_yaml, log_path, side, left_gib, extra_server_args) as (session, base, out_dir):
        await run_prompt(session, base, prompt)
        if side == "runtime" and args.pool_stats:
            async with session.get(f"{base}/dinkster_runtime/pool_stats") as resp:
                pool = await resp.json()
        tensors = saved_tensors(out_dir)
    return tensors, pool


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--reference", required=True, help="full-precision checkpoint, as the model loader names it")
    ap.add_argument("--reference-server-args", default="",
                    help="extra arguments for the reference's ComfyUI server, such as --fp32-unet so a LoRA is added to "
                         "32-bit weights and not rounded into the checkpoint's 16-bit ones, the reference for a LoRA")
    ap.add_argument("--ffi-lib", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--seed", type=int, default=1064)
    ap.add_argument("--lora", help="LoRA file; its directory is added to the server's LoRA folders")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--runtime-left-gib", type=float, action="append", default=[],
                    help="also run the runtime side with this much device memory left; may be given more than once")
    ap.add_argument("--runtime-only", action="store_true",
                    help="skip the reference and stock ComfyUI; only compare the runtime's levels with its whole-card output")
    ap.add_argument("--context-windows", metavar="LENGTH,OVERLAP",
                    help="every side samples in context windows over the latent's frames (ContextWindowsManual)")
    ap.add_argument("--runtime-python", default=str(HERE.parent.parent / "python"),
                    help="directory holding the dinkster_runtime package that goes with --ffi-lib")
    ap.add_argument("--no-pool-stats", dest="pool_stats", action="store_false",
                    help="for a library older than the device memory pool's statistics")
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

    windows = tuple(int(v) for v in args.context_windows.split(",")) if args.context_windows else None
    latents = {}
    pools = {}
    # (name in the receipt, side, device memory left)
    runs = [] if args.runtime_only else [("reference", "reference", None), ("comfy", "comfy", None)]
    runs.append(("runtime", "runtime", None))
    runs += [(f"runtime_{left:g}gib_left", "runtime", left) for left in args.runtime_left_gib]
    for name, side, left in runs:
        side_spec = json.loads(json.dumps(spec))
        if side == "reference":
            side_spec["prompt"][spec["model_loader"]]["inputs"][file_input] = args.reference
        prompt = fidelity_prompt(side_spec, side, lora, windows)
        latents[name], pools[name] = asyncio.run(run_side(args, prompt, paths_yaml, log_dir / f"{name}.server.log", side, left))
        print(f"{name}: latent tensors of {[t.numel() for t in latents[name]]} values", flush=True)

    result = {}
    for side in [name for name, _, _ in runs if name != "reference" and not args.runtime_only]:
        result[side] = [
            {
                "cosine_similarity": float(torch.dot(x, ref) / (x.norm() * ref.norm())),
                "relative_rms_error": float((x - ref).norm() / ref.norm()),
            }
            for x, ref in zip(latents[side], latents["reference"])
        ]
        for i, r in enumerate(result[side]):
            print(f"{side}, latent tensor {i}: cosine similarity {r['cosine_similarity']:.5f}, relative error {r['relative_rms_error']:.4f}")
    # How much device memory is left decides where weights are, never what is computed: each
    # level's output is compared with the whole card's value for value.
    against_whole_card = {}
    for side in [name for name, _, left in runs if left is not None]:
        against_whole_card[side] = [
            {
                "equal": bool(torch.equal(x, whole)),
                "max_abs_difference": float((x - whole).abs().max()),
                "relative_rms_error": float((x - whole).norm() / whole.norm()),
            }
            for x, whole in zip(latents[side], latents["runtime"])
        ]
        for i, r in enumerate(against_whole_card[side]):
            print(f"{side}, latent tensor {i}: {'equal to' if r['equal'] else 'DIFFERS from'} the whole card's, "
                  f"largest difference {r['max_abs_difference']:.3g}, relative error {r['relative_rms_error']:.3g}")
    receipt = {
        "workflow": spec["name"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "reference_checkpoint": args.reference,
        "reference_server_args": args.reference_server_args,
        "checkpoint": spec["prompt"][spec["model_loader"]]["inputs"][file_input],
        "lora": {"file": lora[0], "strength": lora[1]} if lora else None,
        "context_windows": {"length": windows[0], "overlap": windows[1], "dim": 2} if windows else None,
        "runtime_pool": {name: pool for name, pool in pools.items() if pool is not None},
        "seed": args.seed,
        "fidelity": result,
        "against_whole_card": against_whole_card,
    }
    out.write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
