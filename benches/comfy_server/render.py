#!/usr/bin/env python3
"""Runs a workflow once in a fresh ComfyUI server and keeps what it saves.

For looking at an output, where fidelity.py compares numbers: the whole workflow runs, on
stock ComfyUI or routed to the runtime (`--side runtime`), optionally with a LoRA loaded by
`LoraLoaderModelOnly` after the model, optionally with only `--left-gib` of device memory
left to it, and every file the server writes to its output
directory is copied to `--out-dir`.

usage: render.py --comfy-dir ComfyUI --models-dir Models --workflow workflows/minimax_h3.json \
        --side comfy|runtime --out-dir DIR [--ffi-lib LIB] [--lora FILE] [--server-args "--fp32-unet"] \
        [--left-gib N] \
        [--set node.input=json ...]
"""
import argparse
import asyncio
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

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from client import routed  # noqa: E402


async def run(args, prompt: dict, paths_yaml: Path, log_path: Path, server_out: Path) -> float:
    env = dict(os.environ)
    if args.side == "runtime":
        env["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
        env["DINKSTER_RUNTIME_PYTHON"] = str(Path(args.runtime_python).resolve())
    ballast = None
    if args.left_gib is not None:
        ballast = subprocess.Popen(
            [args.python, str(HERE / "ballast.py"), str(int(args.left_gib * (1 << 30)))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if not ballast.stdout.readline().startswith("ready"):
            raise RuntimeError("the process that holds the rest of the card did not start")
    cmd = [args.python, "main.py", "--port", str(args.port), "--extra-model-paths-config", str(paths_yaml),
           "--output-directory", str(server_out)] + shlex.split(args.server_args)
    server = subprocess.Popen(cmd, cwd=str(Path(args.comfy_dir).resolve()), env=env, stdout=open(log_path, "w"),
                              stderr=subprocess.STDOUT, start_new_session=True)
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
                began = time.perf_counter()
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
                        return time.perf_counter() - began
                raise RuntimeError("the server closed the websocket before the prompt ended")
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
        if ballast is not None:
            ballast.stdin.close()
            ballast.wait()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True)
    ap.add_argument("--models-dir", required=True)
    ap.add_argument("--workflow", required=True)
    ap.add_argument("--side", choices=("comfy", "runtime"), required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--ffi-lib")
    ap.add_argument("--runtime-python", default=str(HERE.parent.parent / "python"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--port", type=int, default=8299)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--lora", help="LoRA file; its directory is added to the server's LoRA folders")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    ap.add_argument("--server-args", default="", help="extra arguments for the ComfyUI server, such as --fp32-unet")
    ap.add_argument("--left-gib", type=float, help="device memory left to the server; another process holds the rest")
    ap.add_argument("--set", action="append", default=[], metavar="node.input=json")
    args = ap.parse_args()
    if args.side == "runtime" and not args.ffi_lib:
        ap.error("--side runtime needs --ffi-lib")

    spec = json.loads(Path(args.workflow).read_text())
    for item in args.set:
        target, value = item.split("=", 1)
        node_id, input_name = target.split(".", 1)
        spec["prompt"][node_id]["inputs"][input_name] = json.loads(value)
    seed_node, seed_input = spec["seed"]
    spec["prompt"][seed_node]["inputs"][seed_input] = args.seed
    prompt = routed(spec) if args.side == "runtime" else spec["prompt"]
    model = "dinkster_route" if args.side == "runtime" else spec["model_loader"]
    lora_dirs = ""
    if args.lora:
        lora_path = Path(args.lora).resolve()
        lora_dirs = f"lora:\n  loras: {lora_path.parent}\n"
        for node in prompt.values():
            for name, value in node["inputs"].items():
                if isinstance(value, list) and value[:2] == [model, 0]:
                    node["inputs"][name] = ["render_lora", 0]
        prompt["render_lora"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {"model": [model, 0], "lora_name": lora_path.name, "strength_model": args.lora_strength},
        }

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    paths_yaml = out_dir / "extra_model_paths.yaml"
    paths_yaml.write_text(
        "bench:\n"
        f"  base_path: {Path(args.models_dir).resolve()}\n"
        "  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  loras: loras\n  checkpoints: checkpoints\n  latent_upscale_models: latent_upscale_models\n"
        "route:\n"
        f"  custom_nodes: {HERE / 'custom_nodes'}\n" + lora_dirs
    )
    server_out = Path(tempfile.mkdtemp(prefix="comfy_render_out_"))
    seconds = asyncio.run(run(args, prompt, paths_yaml, out_dir / "server.log", server_out))
    saved = []
    for f in sorted(p for p in server_out.rglob("*") if p.is_file()):
        shutil.copy2(f, out_dir / f.name)
        saved.append(f.name)
    (out_dir / "render.json").write_text(json.dumps({
        "command": shlex.join(sys.argv), "side": args.side, "server_args": args.server_args,
        "lora": args.lora, "lora_strength": args.lora_strength, "seed": args.seed,
        "device_memory_left_gib": args.left_gib,
        "prompt_seconds": seconds, "saved": saved, "prompt": prompt,
    }, indent=2) + "\n")
    print(f"{args.side}: prompt took {seconds:.1f} s, saved {saved} in {out_dir}", flush=True)


if __name__ == "__main__":
    main()
