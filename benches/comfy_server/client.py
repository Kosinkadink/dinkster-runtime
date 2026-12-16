#!/usr/bin/env python3
"""Measures a workflow in the real ComfyUI server, stock and with the model routed through
dinkster-runtime, and writes one receipt.

Each measurement is a fresh `python main.py` with no flag that changes memory management,
precision or attention. The client submits the workflow over HTTP twice (the second time with
the next seed), stamps the server's own `progress` events as they arrive on its websocket,
and reads the server process's device memory from NVML every 100 ms. A separate process
holds the rest of the card when `--left-gib` is given. The two sides alternate A, B, B, A, ...
Before each server starts, the workflow's model files are dropped from the operating system's
file cache (`--file-cache cold`, the default) or read into it (`warm`).

The runtime side is the same workflow with one node added between the model loader and its
consumers (`dinkster_route`). Nothing is added to the stock side.

Run it under `tools/gpu-claim`, which sets `CUDA_VISIBLE_DEVICES` to the claimed card's UUID:

    client.py --comfy-dir ~/ComfyUI --models-dir ~/Models --workflow workflows/minimax_h3.json \
        --ffi-lib target/release/libdinkster_ffi.so --out results/comfy_server/minimax_h3.json
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shlex
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

import aiohttp

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nvml  # noqa: E402

GIB = 1 << 30
MIB = 1 << 20


def git_head(path: Path) -> str:
    return subprocess.run(["git", "-C", str(path), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()


def sha256_of(path: Path, cache_dir: Path) -> str:
    """SHA-256 of a checkpoint, remembered by path, size and modification time."""
    st = path.stat()
    key = hashlib.sha256(f"{path}:{st.st_size}:{st.st_mtime_ns}".encode()).hexdigest()[:24]
    cached = cache_dir / f"{key}.sha256"
    if cached.exists():
        return cached.read_text().strip()
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(64 * MIB):
            digest.update(chunk)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached.write_text(digest.hexdigest())
    return digest.hexdigest()


def routed(spec: dict) -> dict:
    """The workflow with a routing node between each routed loader and its consumers."""
    prompt = json.loads(json.dumps(spec["prompt"]))
    loader = spec["model_loader"]
    route_id = "dinkster_route"
    # The loader input that names the model file, and the model folder it is looked up in.
    file = spec.get("model_file", {"folder": "diffusion_models", "input": "unet_name"})
    prompt[route_id] = {
        "class_type": "DinksterRuntimeRoute",
        "inputs": {"model": [loader, 0], "folder": file["folder"], "name": prompt[loader]["inputs"][file["input"]]},
    }
    rewired = 0
    for node_id, node in prompt.items():
        if node_id == route_id:
            continue
        for name, value in node["inputs"].items():
            if isinstance(value, list) and value[:2] == [loader, 0]:
                node["inputs"][name] = [route_id, 0]
                rewired += 1
    if rewired == 0:
        raise SystemExit(f"no node takes its model from loader {loader}")
    # A workflow that names the loader of its text encoder or of a VAE has that routed too.
    # The video VAE's decode and its encode of a keyframe are the runtime's, so its route goes
    # to every node that takes it. Only decoding is the runtime's for the audio VAE, so that
    # route goes to the decode nodes alone.
    for key, class_type, kind, name_input, extra, consumers in (
        ("text_encoder_loader", "DinksterRuntimeRouteTextEncoder", "clip", "clip_name", {}, None),
        ("video_vae_loader", "DinksterRuntimeRouteVae", "vae", "vae_name", {"kind": "video"}, None),
        ("audio_vae_loader", "DinksterRuntimeRouteVae", "vae", "vae_name", {"kind": "audio"}, ("VAEDecodeAudio",)),
    ):
        other = spec.get(key)
        if other is None:
            continue
        other_route = f"dinkster_route_{key}"
        rewired = 0
        for node in prompt.values():
            if consumers is not None and node["class_type"] not in consumers:
                continue
            for name, value in node["inputs"].items():
                if isinstance(value, list) and value[:2] == [other, 0]:
                    node["inputs"][name] = [other_route, 0]
                    rewired += 1
        if rewired == 0:
            raise SystemExit(f"no node takes its input from loader {other}")
        prompt[other_route] = {
            "class_type": class_type,
            "inputs": {kind: [other, 0], name_input: prompt[other]["inputs"][name_input], **extra},
        }
    return prompt


def with_lora(prompt: dict, model: str, name: str, strength: float) -> None:
    """Puts ComfyUI's `LoraLoaderModelOnly` between `model` and every node that takes it."""
    for node in prompt.values():
        for input_name, value in node["inputs"].items():
            if isinstance(value, list) and value[:2] == [model, 0]:
                node["inputs"][input_name] = ["bench_lora", 0]
    prompt["bench_lora"] = {
        "class_type": "LoraLoaderModelOnly",
        "inputs": {"model": [model, 0], "lora_name": name, "strength_model": strength},
    }


class MemoryWatch(threading.Thread):
    """Peak device memory NVML attributes to a process, and the process's peak host memory
    that is not a mapped file, both sampled every 100 ms.

    The kernel's own peak (`VmHWM`) counts pages of mapped model files, which it can drop at
    any time; anonymous and shared memory, which holds page-locked buffers, it cannot."""

    def __init__(self, device: nvml.Device, pid: int) -> None:
        super().__init__(daemon=True)
        self.device, self.pid, self.peak, self._stop_event = device, pid, 0, threading.Event()
        self.peak_host_unevictable = 0

    def host_unevictable(self) -> int:
        try:
            fields = dict(line.split(":", 1) for line in Path(f"/proc/{self.pid}/status").read_text().splitlines())
        except OSError:
            return 0
        return sum(int(fields.get(k, "0 kB").split()[0]) for k in ("RssAnon", "RssShmem")) * 1024

    def run(self) -> None:
        while not self._stop_event.is_set():
            self.peak = max(self.peak, self.device.process_bytes(self.pid))
            self.peak_host_unevictable = max(self.peak_host_unevictable, self.host_unevictable())
            self._stop_event.wait(0.1)

    def stop(self) -> int:
        self._stop_event.set()
        self.join()
        return self.peak


def peak_host_rss(pid: int) -> int:
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        h = ctypes.windll.kernel32.OpenProcess(0x0410, False, pid)
        if not h:
            return 0
        try:
            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
            return 0
        finally:
            ctypes.windll.kernel32.CloseHandle(h)
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) * 1024
    except OSError:
        return 0
    return 0


async def run_prompt(session: aiohttp.ClientSession, base: str, prompt: dict, sampler_node: str, other_nodes: list[str], mid_sampler=None) -> dict:
    """Submits one prompt and returns its timings from the server's events. `mid_sampler`,
    when given, is awaited half way through the sampler's steps and again three quarters of the way
    through, and the results returned as `mid_sampler` and `late_sampler`."""
    mid_task = None
    late_task = None
    client_id = uuid.uuid4().hex
    async with session.ws_connect(f"{base}/ws?clientId={client_id}", max_msg_size=0) as ws:
        submitted = time.perf_counter()
        async with session.post(f"{base}/prompt", json={"prompt": prompt, "client_id": client_id}) as resp:
            body = await resp.json()
            if resp.status != 200:
                raise RuntimeError(f"the server refused the workflow: {json.dumps(body)[:2000]}")
        prompt_id = body["prompt_id"]
        # (arrival time, steps done). ComfyUI sends at most one progress event per 100 ms,
        # so an event can cover several steps.
        marks: list[tuple[float, int]] = []
        other_marks: dict[str, list[tuple[float, int]]] = {node: [] for node in other_nodes}
        sampler_started = None
        node_marks: list[tuple[str | None, float]] = []
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            now = time.perf_counter()
            event = json.loads(msg.data)
            data = event.get("data", {})
            if data.get("prompt_id") != prompt_id:
                continue
            kind = event["type"]
            if kind == "executing":
                node_marks.append((data.get("node"), now))
            if kind == "executing" and data.get("node") == sampler_node:
                sampler_started = now
            elif kind == "progress" and data.get("node") == sampler_node:
                marks.append((now, int(data["value"])))
                if mid_sampler is not None and mid_task is None and 2 * int(data["value"]) >= int(data["max"]):
                    mid_task = asyncio.ensure_future(mid_sampler())
                if mid_sampler is not None and late_task is None and mid_task is not None and 4 * int(data["value"]) >= 3 * int(data["max"]):
                    await mid_task
                    late_task = asyncio.ensure_future(mid_sampler())
            elif kind == "progress" and data.get("node") in other_marks:
                other_marks[data["node"]].append((now, int(data["value"])))
            elif kind == "execution_error":
                raise RuntimeError(f"the workflow failed in the server: {json.dumps(data)[:3000]}")
            elif kind == "executing" and data.get("node") is None:
                ended = now
                break
        else:
            raise RuntimeError("the server closed the websocket before the prompt ended")
    if sampler_started is None or len(marks) < 2:
        raise RuntimeError(f"expected progress events from sampler node {sampler_node}, got {len(marks)}")
    steps_ms = per_step_ms(marks)
    return {
        "total_s": ended - submitted,
        "submit_to_sampler_s": sampler_started - submitted,
        "sampler_start_to_first_step_s": marks[0][0] - sampler_started,
        "step_ms_after_first": steps_ms,
        "sampler_end_to_prompt_end_s": ended - marks[-1][0],
        "node_s": [
            {"node": node, "class_type": prompt[node]["class_type"], "seconds": after - at}
            for (node, at), (_, after) in zip(node_marks, node_marks[1:])
            if node in prompt
        ],
        "other_sampler_step_ms_after_first": {node: per_step_ms(m) for node, m in other_marks.items()},
        "mid_sampler": await mid_task if mid_task is not None else None,
        "late_sampler": await late_task if late_task is not None else None,
    }


def per_step_ms(marks: list[tuple[float, int]]) -> list[float]:
    """One entry per step after the first event: the time between two events spread evenly
    over the steps the later one covers."""
    out: list[float] = []
    for (at, done), (after, done_after) in zip(marks, marks[1:]):
        steps = max(done_after - done, 1)
        out += [(after - at) * 1e3 / steps] * steps
    return out


MODEL_FOLDERS = ("diffusion_models", "text_encoders", "vae", "loras", "checkpoints", "latent_upscale_models", "controlnet")


def model_files(spec: dict, models: Path) -> list[Path]:
    """Every model file the workflow names, wherever it sits under the model folders."""
    names = {
        value
        for node in spec["prompt"].values()
        for value in node.get("inputs", {}).values()
        if isinstance(value, str) and value.endswith((".safetensors", ".sft", ".gguf", ".pt", ".pth"))
    }
    found = {(models / folder / name).resolve() for name in names for folder in MODEL_FOLDERS if (models / folder / name).is_file()}
    return sorted(found)


def set_file_cache(files: list[Path], state: str) -> None:
    """Puts the model files in or out of the operating system's file cache.

    Stock ComfyUI drops parts of a model file from the cache as it loads, so a server that
    starts after a stock run reads from disk and one that starts after a runtime run does
    not. Each measurement starts from the same state instead.
    """
    for path in files:
        with open(path, "rb") as f:
            if state == "cold":
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            elif state == "warm":
                while f.read(64 << 20):
                    pass


async def measure_once(args, spec: dict, side: str, device: nvml.Device, paths_yaml: Path, log_dir: Path, tag: str) -> dict:
    set_file_cache(model_files(spec, Path(args.models_dir).resolve()), args.file_cache)
    ballast = None
    if args.left_gib is not None:
        ballast = subprocess.Popen(
            [args.python, str(HERE / "ballast.py"), str(int(args.left_gib * GIB))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        if not ballast.stdout.readline().startswith("ready"):
            raise RuntimeError("the process that holds the rest of the card did not start")
    free_before = device.free_bytes()
    env = dict(os.environ)
    # The server log is committed with the receipt, which must be ASCII; tqdm's default
    # progress bar draws with block characters.
    env["TQDM_ASCII"] = " #"
    if side == "runtime":
        env["DINKSTER_FFI_LIB"] = str(Path(args.ffi_lib).resolve())
        env["DINKSTER_RUNTIME_PYTHON"] = str((HERE.parent.parent / "python").resolve())
    out_dir = Path(tempfile.mkdtemp(prefix="comfy_server_out_"))
    cmd = [args.python, "main.py", "--port", str(args.port), "--extra-model-paths-config", str(paths_yaml), "--output-directory", str(out_dir)]
    log_path = log_dir / f"{tag}.server.log"
    server = subprocess.Popen(cmd, cwd=str(Path(args.comfy_dir).resolve()), env=env, stdout=open(log_path, "w"), stderr=subprocess.STDOUT, start_new_session=True)
    base = f"http://127.0.0.1:{args.port}"
    watch = MemoryWatch(device, server.pid)
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=None)) as session:
            started = time.perf_counter()
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"the ComfyUI server exited during startup; see {log_path}")
                try:
                    async with session.get(f"{base}/system_stats") as resp:
                        stats = await resp.json()
                        break
                except aiohttp.ClientError:
                    if time.perf_counter() - started > 300:
                        raise RuntimeError(f"the ComfyUI server did not answer in 300 s; see {log_path}")
                    await asyncio.sleep(0.25)
            watch.start()
            prompt = routed(spec) if side == "runtime" else json.loads(json.dumps(spec["prompt"]))
            if args.lora:
                with_lora(prompt, "dinkster_route" if side == "runtime" else spec["model_loader"], Path(args.lora).name, args.lora_strength)
            seed_node, seed_input = spec["seed"]
            prompts = []
            async def pool_stats():
                async with session.get(f"{base}/dinkster_runtime/pool_stats") as resp:
                    return await resp.json()

            for k in range(2):
                prompt[seed_node]["inputs"][seed_input] = args.seed + k
                prompts.append(await run_prompt(
                    session, base, prompt, spec["sampler_node"], spec.get("other_sampler_nodes", []),
                    mid_sampler=pool_stats if side == "runtime" else None,
                ))
            pool = await pool_stats() if side == "runtime" else None
    finally:
        peak_device = watch.stop() if watch.is_alive() else watch.peak
        host_rss = peak_host_rss(server.pid) if server.poll() is None else 0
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
        # What the workflow saved (a video or an image per prompt) is not read by any test.
        shutil.rmtree(out_dir, ignore_errors=True)
    return {
        "side": side,
        "device_memory_left_bytes": free_before,
        "peak_device_bytes": peak_device,
        "peak_host_rss_bytes": host_rss,
        "peak_host_unevictable_bytes": watch.peak_host_unevictable,
        "first_prompt": prompts[0],
        "second_prompt": prompts[1],
        # The runtime's device memory pool after both prompts; each prompt has its state half
        # way through the sampler as `mid_sampler`.
        "runtime_pool": pool,
        "server_command": shlex.join(cmd),
        "server_log": str(log_path),
        "pytorch_version": stats.get("system", {}).get("pytorch_version"),
        "comfyui_version": stats.get("system", {}).get("comfyui_version"),
    }


def summarize(runs: list[dict]) -> dict:
    steady = [ms for r in runs for p in ("first_prompt", "second_prompt") for ms in r[p]["step_ms_after_first"]]
    per_run = [statistics.median(r["first_prompt"]["step_ms_after_first"] + r["second_prompt"]["step_ms_after_first"]) for r in runs]
    others: dict[str, list[float]] = {}
    for r in runs:
        for p in ("first_prompt", "second_prompt"):
            for node, ms in r[p]["other_sampler_step_ms_after_first"].items():
                others.setdefault(node, []).extend(ms)
    return {
        "runs": len(runs),
        "other_sampler_step_ms_median": {node: statistics.median(ms) for node, ms in others.items() if ms},
        "timed_steps": len(steady),
        "steady_step_ms_median": statistics.median(steady),
        "steady_step_ms_min": min(steady),
        "steady_step_ms_max": max(steady),
        "steady_step_ms_median_per_run": per_run,
        "first_prompt_total_s_median": statistics.median(r["first_prompt"]["total_s"] for r in runs),
        "second_prompt_total_s_median": statistics.median(r["second_prompt"]["total_s"] for r in runs),
        "load_plus_first_step_s_median": statistics.median(
            r["first_prompt"]["submit_to_sampler_s"] + r["first_prompt"]["sampler_start_to_first_step_s"] for r in runs
        ),
        "peak_device_gib": max(r["peak_device_bytes"] for r in runs) / GIB,
        "peak_host_rss_gib": max(r["peak_host_rss_bytes"] for r in runs) / GIB,
        "peak_host_unevictable_gib": max(r.get("peak_host_unevictable_bytes", 0) for r in runs) / GIB,
        "device_memory_left_gib": [r["device_memory_left_bytes"] / GIB for r in runs],
    }


def tolerance_ms(comfy: dict, runtime: dict) -> float:
    """How far apart two steady-step medians may be and still be called equal. With several
    runs a side it is the larger min-to-max spread of the per-run medians. With one run a side
    there is no spread, and it is 1% of the larger median (repository owner's ruling of
    2026-12-12 for one run per level, comfy-vibe-station#2374)."""
    per_run = [s["steady_step_ms_median_per_run"] for s in (comfy, runtime)]
    if all(len(r) == 1 for r in per_run):
        return 0.01 * max(comfy["steady_step_ms_median"], runtime["steady_step_ms_median"])
    return max(max(r) - min(r) for r in per_run)


def verdict(comfy: dict, runtime: dict) -> str:
    """Faster or slower only when the medians differ by more than `tolerance_ms`; otherwise
    equal."""
    diff = runtime["steady_step_ms_median"] - comfy["steady_step_ms_median"]
    if abs(diff) <= tolerance_ms(comfy, runtime):
        return "equal"
    return "runtime faster" if diff < 0 else "runtime slower"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comfy-dir", required=True, help="ComfyUI checkout at the reference commit")
    ap.add_argument("--models-dir", required=True, help="directory with diffusion_models/, text_encoders/, vae/, loras/")
    ap.add_argument("--workflow", required=True, help="workflow specification, see workflows/")
    ap.add_argument("--ffi-lib", required=True, help="built libdinkster_ffi")
    ap.add_argument("--out", required=True, help="receipt to write")
    ap.add_argument("--python", default=sys.executable, help="interpreter that runs ComfyUI")
    ap.add_argument("--left-gib", type=float, default=None, help="device memory to leave free; the whole card when omitted")
    ap.add_argument("--runs", type=int, default=3, help="fresh servers per side")
    ap.add_argument("--comfy-runs", type=int, default=None,
                    help="fresh servers for stock ComfyUI when fewer than --runs: its step time does not depend on the runtime build")
    ap.add_argument("--sides", default="comfy,runtime")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--seed", type=int, default=1064)
    ap.add_argument("--file-cache", choices=("cold", "warm", "as-is"), default="cold",
                    help="state of the model files in the operating system's file cache before each server starts")
    ap.add_argument("--set", action="append", default=[], metavar="NODE.INPUT=VALUE", help="override a workflow input, JSON value")
    ap.add_argument("--lora", help="LoRA file each side loads with ComfyUI's LoraLoaderModelOnly; its directory is added to the server's LoRA folders")
    ap.add_argument("--lora-strength", type=float, default=1.0)
    args = ap.parse_args()

    gpu_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0]
    if not gpu_uuid.startswith("GPU-"):
        raise SystemExit("CUDA_VISIBLE_DEVICES must name one card by UUID (run under tools/gpu-claim)")
    device = nvml.Device(gpu_uuid)
    spec = json.loads(Path(args.workflow).read_text())
    for item in args.set:
        target, value = item.split("=", 1)
        node_id, input_name = target.split(".", 1)
        spec["prompt"][node_id]["inputs"][input_name] = json.loads(value)

    out = Path(args.out).resolve()
    log_dir = out.parent / (out.stem + "_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    paths_yaml = log_dir / "extra_model_paths.yaml"
    models = Path(args.models_dir).resolve()
    paths_yaml.write_text(
        "bench:\n"
        f"  base_path: {models.as_posix()}\n"
        "  diffusion_models: diffusion_models\n  text_encoders: text_encoders\n  vae: vae\n  loras: loras\n  checkpoints: checkpoints\n  latent_upscale_models: latent_upscale_models\n  controlnet: controlnet\n"
        "route:\n"
        f"  custom_nodes: {(HERE / 'custom_nodes').resolve().as_posix()}\n"
        + (f"lora:\n  loras: {Path(args.lora).resolve().parent.as_posix()}\n" if args.lora else "")
    )
    checkpoints = {}
    for folder, name in spec.get("checkpoints", {}).items():
        checkpoints[f"{folder}/{name}"] = sha256_of(models / folder / name, out.parent / ".sha256_cache")

    sides = args.sides.split(",")
    order = []
    for k in range(args.runs):
        now = [s for s in sides if s != "comfy" or args.comfy_runs is None or k < args.comfy_runs]
        order += now if k % 2 == 0 else now[::-1]
    runs: dict[str, list[dict]] = {s: [] for s in sides}
    for n, side in enumerate(order):
        result = asyncio.run(measure_once(args, spec, side, device, paths_yaml, log_dir, f"{n:02d}_{side}"))
        runs[side].append(result)
        s = result["first_prompt"]["step_ms_after_first"] + result["second_prompt"]["step_ms_after_first"]
        print(f"{side}: {result['device_memory_left_bytes'] / GIB:.2f} GiB left, steady step {statistics.median(s):.0f} ms, "
              f"first prompt {result['first_prompt']['total_s']:.1f} s, peak {result['peak_device_bytes'] / GIB:.2f} GiB", flush=True)

    summary = {side: summarize(r) for side, r in runs.items()}
    left = [x for s in summary.values() for x in s["device_memory_left_gib"]]
    receipt = {
        "workflow": spec["name"],
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "command": shlex.join(sys.argv),
        "gpu_uuid": gpu_uuid,
        "driver_version": device.driver_version(),
        "comfyui_commit": git_head(Path(args.comfy_dir)),
        "dinkster_runtime_commit": git_head(HERE),
        "ffi_lib_sha256": hashlib.sha256(Path(args.ffi_lib).read_bytes()).hexdigest(),
        "ffi_lib_links": [] if os.name == "nt" else sorted(
            line.split()[0]
            for line in subprocess.run(["ldd", args.ffi_lib], capture_output=True, text=True).stdout.splitlines()
            if "cublas" in line or "libcuda" in line
        ),
        "checkpoints_sha256": checkpoints,
        "lora": {"file": Path(args.lora).name, "sha256": sha256_of(Path(args.lora).resolve(), out.parent / ".sha256_cache"), "strength": args.lora_strength} if args.lora else None,
        "order": order,
        "file_cache": args.file_cache,
        "model_files": [str(p) for p in model_files(spec, models)],
        "device_memory_left_spread_mib": (max(left) - min(left)) * 1024,
        "summary": summary,
        "runs": runs,
    }
    if set(sides) == {"comfy", "runtime"}:
        receipt["verdict"] = verdict(summary["comfy"], summary["runtime"])
    out.write_text(json.dumps(receipt, indent=1) + "\n")
    for side, s in summary.items():
        print(f"{side}: steady step median {s['steady_step_ms_median']:.0f} ms (min {s['steady_step_ms_min']:.0f}, max {s['steady_step_ms_max']:.0f}) "
              f"over {s['timed_steps']} steps in {s['runs']} runs; peak device {s['peak_device_gib']:.2f} GiB")
    print("verdict:", receipt.get("verdict", "one side only"), "->", out)


if __name__ == "__main__":
    main()
