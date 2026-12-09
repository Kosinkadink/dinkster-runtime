"""Replays a captured sampling run on dinkster-runtime and scores the final latent.

The reference directory holds `ref.safetensors` (start state `x_init`, first-step conditioning
`pos_*` / `neg_*`, the sigma list and the reference `final_latent_model`) and `ref_meta.json`
(family, checkpoint, cfg). One `diffusion_sample` request with sampler `euler` replays it, so the
same directory run on two backends (for example Metal and CUDA) yields directly comparable
latents. The script starts `dinkster-cli serve` on 127.0.0.1 (ready file, log and PID file in the
output directory) unless --endpoint names a running daemon, writes dk_<stamp>.safetensors and
dk_metrics_<stamp>.json to --out-dir (default: the reference directory), and with --compare-to
also scores the result against another run's dk_*.safetensors. --first-step replays only the
first model evaluation (Euler from the first sigma straight to 0, which returns that step's
denoised prediction) and scores it against the reference `denoised_step0`; this isolates one
forward pass from the error growth of a multi-step trajectory.

By default the run holds an exclusive flock on ~/gpu-claims/gpu0.lock; pass --gpu-lock none when
an outer claim (such as tools/gpu-claim run) already holds the GPU. --ping-only starts the daemon,
pings it and shuts it down without touching the GPU. --repeat N sends the same request N more
times to the same daemon and records each run's exec_ms, which excludes the model load.
--perturb-seeds N adds N start latents perturbed by about one BF16 rounding step and reports each
seed's score and the mean (seed 0 is the captured latent); --compare-dir scores them seed by seed
against another run's outputs, such as the same backend with exact attention.
--memory records the daemon's allocation telemetry, the checkpoint's diffusion weight bytes, the
daemon's macOS physical footprint by category, and its live malloc bytes next to the freed large
blocks macOS keeps resident, after the runs.
"""
import argparse
import contextlib
import fcntl
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLI = os.path.join(REPO, "target", "release", "dinkster-cli")
GPU_LOCK = os.path.expanduser("~/gpu-claims/gpu0.lock")


def load_client_module():
    path = os.path.join(REPO, "python", "dinkster_runtime", "client.py")
    spec = importlib.util.spec_from_file_location("dk_client", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["dk_client"] = mod
    spec.loader.exec_module(mod)
    return mod


def metrics(ref, out):
    import numpy as np

    a = np.asarray(ref, dtype=np.float64).reshape(-1)
    b = np.asarray(out, dtype=np.float64).reshape(-1)
    d = np.abs(a - b)
    na, nb = float(a @ a), float(b @ b)
    err = float(d @ d)
    cos = float(a @ b) / math.sqrt(na * nb) if na > 0 and nb > 0 else 1.0
    return {
        "cosine_sim": cos,
        "sqnr_db": 10.0 * math.log10(na / err) if err > 0 and na > 0 else 999.0,
        "max_abs_diff": float(d.max()),
        "mean_abs_diff": float(d.mean()),
        "finite": bool(np.isfinite(b).all()),
    }


def weight_bytes(path):
    """Bytes of the diffusion model's tensors in a safetensors file (all tensors when the file
    holds the diffusion model alone, else those under `model.diffusion_model.`)."""
    import struct

    with open(path, "rb") as f:
        header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
    spans = {k: v["data_offsets"][1] - v["data_offsets"][0] for k, v in header.items() if k != "__metadata__"}
    prefixed = {k: n for k, n in spans.items() if k.startswith("model.diffusion_model.")}
    return sum((prefixed or spans).values())


def footprint(pid):
    """macOS `footprint` for one process: total physical footprint and dirty bytes per category."""
    out = subprocess.run(["footprint", "-p", str(pid), "-f", "bytes"], capture_output=True, text=True).stdout
    total, cats = None, {}
    for line in out.splitlines():
        if "Footprint:" in line:
            total = int(line.split("Footprint:")[1].split()[0])
            continue
        # "<dirty> B <clean> B <reclaimable> B <regions> <category>"
        parts = line.split()
        if len(parts) >= 8 and parts[0].isdigit() and parts[1] == "B" and parts[6].isdigit():
            if parts[7] != "TOTAL":
                cats[" ".join(parts[7:])] = int(parts[0])
    return total, cats


def heap(pid):
    """macOS `vmmap -summary` for one process: bytes the malloc zones hold live, and resident
    dirty bytes of freed large blocks that the allocator keeps cached ("Malloc Large (empty)")."""
    out = subprocess.run(["vmmap", "-summary", str(pid)], capture_output=True, text=True).stdout
    unit = {"B": 1, "K": 1 << 10, "M": 1 << 20, "G": 1 << 30}

    def size(tok):
        return int(round(float(tok[:-1]) * unit[tok[-1]])) if tok[-1] in unit else int(tok)

    live, freed_cached, in_zones = None, 0, False
    for line in out.splitlines():
        if line.startswith("MALLOC ZONE"):
            in_zones = True
        elif line.startswith("Malloc Large (empty)"):
            # VIRTUAL RESIDENT DIRTY ...
            freed_cached = size(line[len("Malloc Large (empty)"):].split()[2])
        elif in_zones and line.startswith("TOTAL"):
            # TOTAL VIRTUAL RESIDENT DIRTY SWAPPED COUNT ALLOCATED ...
            live = size(line.split()[6])
    return live, freed_cached


@contextlib.contextmanager
def gpu_claim(lock_path):
    if lock_path == "none":
        yield
        return
    with open(lock_path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


@contextlib.contextmanager
def daemon(args, run_dir, stamp):
    dkc = load_client_module()
    if args.endpoint:
        client = dkc.DinksterDaemonClient(args.endpoint)
        try:
            yield client
        finally:
            client.close()
        return
    ready = os.path.join(run_dir, f"dk_ready_{stamp}.json")
    log = open(os.path.join(run_dir, f"dk_serve_{stamp}.log"), "w")
    env = dict(os.environ)
    cmd = [args.cli, "serve", "--bind", "127.0.0.1:0", "--ready-file", ready, "--budget-gib", str(args.budget_gib)]
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    with open(os.path.join(run_dir, f"dk_serve_{stamp}.pid"), "w") as f:
        f.write(f"{proc.pid}\n")
    print(f"[dk] serve pid={proc.pid} cmd={' '.join(cmd)}", flush=True)
    client = None
    try:
        deadline = time.time() + 30
        while not os.path.exists(ready):
            if proc.poll() is not None:
                raise RuntimeError(f"dinkster-cli serve exited early with code {proc.returncode}; see {log.name}")
            if time.time() > deadline:
                raise TimeoutError("dinkster-cli serve did not write its ready file within 30 s")
            time.sleep(0.05)
        time.sleep(0.05)
        with open(ready) as f:
            endpoint = json.load(f)["endpoint"]
        client = dkc.DinksterDaemonClient(endpoint, timeout=None)
        yield client
    finally:
        if client is not None:
            try:
                client.shutdown()
            except Exception as e:  # report and fall through to wait/terminate our own child
                print(f"[dk] shutdown request failed: {e}", flush=True)
            client.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait(timeout=10)
        log.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ref-dir", required=True, help="directory holding ref.safetensors and ref_meta.json")
    p.add_argument("--cli", default=CLI)
    p.add_argument("--ckpt", default=None, help="checkpoint path on this machine (default: ref_meta.json dk_ckpt)")
    p.add_argument("--out-dir", default=None, help="where outputs go (default: the reference directory)")
    p.add_argument("--compare-to", default=None, help="another run's dk_*.safetensors to score against")
    p.add_argument("--gpu-lock", default=GPU_LOCK, help="flock file held for the run, or 'none'")
    p.add_argument("--first-step", action="store_true", help="replay only the first step and score denoised_step0")
    p.add_argument("--budget-gib", type=float, default=64.0)
    p.add_argument("--endpoint", default=None, help="use a running daemon (tcp://host:port or unix://path)")
    p.add_argument("--attention-policy", default=None, help="optional diffusion_sample attention_policy preset")
    p.add_argument("--ping-only", action="store_true")
    p.add_argument("--memory", action="store_true",
                   help="record the daemon's allocations and physical footprint after the runs")
    p.add_argument("--repeat", type=int, default=0,
                   help="send the request N more times to the same daemon and record each exec_ms (warm runs)")
    p.add_argument("--perturb-seeds", type=int, default=0,
                   help="also run N perturbed start latents, x_init * (1 + 2^-9 * N(0, 1)) from "
                        "numpy default_rng(seed) for seeds 1..N, and score each against the reference")
    p.add_argument("--compare-dir", default=None,
                   help="with --perturb-seeds: another run's out-dir; score each seed against its <tag>_seed<s> file")
    a = p.parse_args()

    stamp = time.strftime("%Y%m%dT%H%M%S")
    ref_dir = os.path.abspath(a.ref_dir)
    run_dir = os.path.abspath(a.out_dir or a.ref_dir)
    os.makedirs(run_dir, exist_ok=True)

    if a.ping_only:
        with daemon(a, run_dir, stamp) as client:
            print(json.dumps(client.ping(), indent=2))
        return

    import numpy as np
    from safetensors.numpy import load_file, save_file

    with open(os.path.join(ref_dir, "ref_meta.json")) as f:
        meta = json.load(f)
    ref = load_file(os.path.join(ref_dir, "ref.safetensors"))
    cfg = float(meta["cfg"])

    kw = {"sampler": "euler", "cfg": cfg}
    if "pos_y" in ref:
        kw["pooled"] = ref["pos_y"]
    if "pos_guidance" in ref:
        kw["guidance"] = float(ref["pos_guidance"].reshape(-1)[0])
    if cfg != 1.0:
        kw["neg_context"] = ref["neg_c_crossattn"]
        if "neg_y" in ref:
            kw["neg_pooled"] = ref["neg_y"]
    if a.attention_policy:
        kw["attention_policy"] = a.attention_policy
    ignored = sorted(k for k in ref if k.startswith(("pos_", "neg_")) and k.split("_", 1)[1] not in ("c_crossattn", "y", "guidance"))
    if ignored:
        print(f"[dk] reference conditioning not sent to dinkster: {ignored}", flush=True)

    sigmas = [float(s) for s in ref["sigmas"]]
    target = ref["final_latent_model"]
    tag = "dk"
    if a.first_step:
        sigmas = [sigmas[0], 0.0]
        target = ref["denoised_step0"]
        tag = "dk_first"
    with gpu_claim(a.gpu_lock), daemon(a, run_dir, stamp) as client:
        t0 = time.time()
        resp = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], ref["x_init"], ref["pos_c_crossattn"], sigmas, **kw)
        wall_s = time.time() - t0
        exec_ms_runs = []
        for _ in range(a.repeat):
            again = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], ref["x_init"], ref["pos_c_crossattn"], sigmas, **kw)
            exec_ms_runs.append(again.header["exec_ms"])
        seed_outs = []
        for seed in range(1, a.perturb_seeds + 1):
            x0 = ref["x_init"].astype(np.float64)
            noise = np.random.default_rng(seed).standard_normal(x0.shape)
            xs = (x0 * (1.0 + 2.0 ** -9 * noise)).astype(np.float32)
            r = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], xs, ref["pos_c_crossattn"], sigmas, **kw)
            seed_outs.append(r.tensors["latent"].to_numpy().reshape(target.shape))
        memory = None
        if a.memory:
            st = client.status()
            total, cats = footprint(st["pid"])
            heap_live, heap_freed_cached = heap(st["pid"])
            # The daemon reports one entry per device it has opened; these runs use device 0.
            dev = st["devices"][0]["status"]
            tel = dev["wddm_and_host_memory"]
            memory = {
                "checkpoint_weight_bytes": weight_bytes(a.ckpt or meta["dk_ckpt"]),
                "model_allocated_bytes": dev["model_allocated_vmm_bytes"],
                "allocated_bytes": dev["allocated_vmm_bytes"],
                "peak_allocated_bytes": dev["peak_vmm_bytes"],
                "budget_bytes": dev["budget_bytes"],
                "local_budget_bytes": tel["local_budget_bytes"],
                "nonlocal_spill_bytes": tel["nonlocal_spill_bytes"],
                "pinned_host_bytes": tel["pinned_host_bytes"],
                "is_integrated": tel["is_integrated"],
                "process_footprint_bytes": total,
                "footprint_dirty_bytes_by_category": cats,
                "malloc_live_bytes": heap_live,
                "malloc_freed_cached_dirty_bytes": heap_freed_cached,
            }
    out = resp.tensors["latent"].to_numpy().reshape(target.shape)
    save_file({"final_latent_model": np.ascontiguousarray(out, dtype=np.float32)},
              os.path.join(run_dir, f"{tag}_{stamp}.safetensors"))
    result = {
        "family": meta["family"],
        "ref_device": meta["device"],
        "ref_precision": meta["precision"],
        "dk_header": {k: v for k, v in resp.header.items() if k != "tensors"},
        "wall_s": wall_s,
        "exec_ms_runs": exec_ms_runs,
        "memory": memory,
        "ignored_reference_conds": ignored,
        "first_step_only": a.first_step,
        "final_latent_vs_ref": metrics(target, out),
    }
    if a.first_step:
        # The model's own output (noise for eps models, velocity for flow models): at a large first
        # sigma the denoised latent scales this output's error by sigma.
        xi = ref["x_init"].astype(np.float64).reshape(out.shape)
        result["model_output_vs_ref"] = metrics((xi - target.reshape(out.shape)) / sigmas[0], (xi - out) / sigmas[0])
    if a.perturb_seeds:
        # Seed 0 is the captured start latent; every seed is scored against the same reference.
        outs = [out] + seed_outs
        pert = {"seeds": list(range(len(outs))), "perturbation": "x_init * (1 + 2^-9 * default_rng(seed).standard_normal)"}
        for s_i, o in enumerate(outs):
            save_file({"final_latent_model": np.ascontiguousarray(o, dtype=np.float32)},
                      os.path.join(run_dir, f"{tag}_seed{s_i}.safetensors"))
        scores = {"vs_ref": [metrics(target, o)["cosine_sim"] for o in outs]}
        if a.compare_dir:
            scores["vs_compare_dir"] = [
                metrics(load_file(os.path.join(a.compare_dir, f"{tag}_seed{s_i}.safetensors"))["final_latent_model"]
                        .reshape(o.shape), o)["cosine_sim"] for s_i, o in enumerate(outs)]
            pert["compare_dir"] = os.path.abspath(a.compare_dir)
        for k, v in scores.items():
            pert[k] = v
            pert[k + "_mean"] = float(np.mean(v))
            pert[k + "_range"] = [float(min(v)), float(max(v))]
        result["perturbed_starts"] = pert
    if a.compare_to:
        other = load_file(a.compare_to)["final_latent_model"].reshape(out.shape)
        result["compare_to"] = os.path.basename(a.compare_to)
        result["final_latent_vs_compare_to"] = metrics(other, out)
        if a.first_step:
            result["model_output_vs_compare_to"] = metrics((xi - other) / sigmas[0], (xi - out) / sigmas[0])
    with open(os.path.join(run_dir, f"{tag}_metrics_{stamp}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
