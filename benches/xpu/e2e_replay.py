"""Replays a captured sampling run on dinkster-runtime and scores the final latent.

The reference directory holds `ref.safetensors` (start state `x_init`, first-step conditioning
`pos_*` / `neg_*`, the sigma list and the reference `final_latent_model`) and `ref_meta.json`
(family, checkpoint, cfg). One `diffusion_sample` request with sampler `euler` replays it, so the
same directory run on two backends (for example Intel XPU and CUDA) yields directly comparable
latents. The script starts `dinkster-cli serve` on 127.0.0.1 (ready file, log and PID file in the
output directory) unless --endpoint names a running daemon, writes dk_<stamp>.safetensors and
dk_metrics_<stamp>.json to --out-dir (default: the reference directory), and with --compare-to
also scores the result against another run's dk_*.safetensors. --first-step replays only the
first model evaluation (Euler from the first sigma straight to 0, which returns that step's
denoised prediction) and scores it against the reference `denoised_step0`; this isolates one
forward pass from the error growth of a multi-step trajectory.

--repeat N sends the captured request N more times to the same daemon and records each run's
`exec_ms` (the warm runs exclude the model load) as `exec_ms_runs`.

--starts N runs the full trajectory from N start latents in one daemon: start 0 is the captured
`x_init`, start s >= 1 is `x_init * (1 + 2^-9 * N(0, 1))` with the noise drawn in float32 from
numpy `default_rng(s)`, about one BF16 rounding step. Every start is scored against the same FP32
reference; the metrics file lists each start's cosine and their mean and range.

The script does not claim the GPU itself; run it under the host's GPU claim (for example
`tools/gpu-claim run --vendor intel -- python e2e_replay.py ...`). The default CLI is
$CARGO_TARGET_DIR/release/dinkster-cli, built with
`cargo build --release -p dinkster-cli --no-default-features --features xpu`. --ping-only starts
the daemon, pings it and shuts it down without touching the GPU.
"""
import argparse
import contextlib
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CLI = os.path.join(os.environ.get("CARGO_TARGET_DIR", os.path.join(REPO, "target")), "release", "dinkster-cli")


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
    p.add_argument("--first-step", action="store_true", help="replay only the first step and score denoised_step0")
    p.add_argument("--budget-gib", type=float, default=64.0)
    p.add_argument("--endpoint", default=None, help="use a running daemon (tcp://host:port or unix://path)")
    p.add_argument("--attention-policy", default=None, help="optional diffusion_sample attention_policy preset")
    p.add_argument("--repeat", type=int, default=0, help="send the captured request this many more times, timed")
    p.add_argument("--starts", type=int, default=1, help="run the trajectory from this many start latents")
    p.add_argument("--ping-only", action="store_true")
    a = p.parse_args()
    if a.starts > 1 and a.first_step:
        p.error("--starts scores the full trajectory; drop --first-step")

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
    with daemon(a, run_dir, stamp) as client:
        t0 = time.time()
        resp = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], ref["x_init"], ref["pos_c_crossattn"], sigmas, **kw)
        wall_s = time.time() - t0
        exec_ms_runs = []
        for _ in range(a.repeat):
            again = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], ref["x_init"], ref["pos_c_crossattn"], sigmas, **kw)
            exec_ms_runs.append(again.header["exec_ms"])
        start_outs = []
        for s in range(1, a.starts):
            x = ref["x_init"].astype(np.float32)
            noise = np.random.default_rng(s).standard_normal(x.shape).astype(np.float32)
            xs = x * (np.float32(1.0) + np.float32(2.0 ** -9) * noise)
            r = client.diffusion_sample(a.ckpt or meta["dk_ckpt"], xs, ref["pos_c_crossattn"], sigmas, **kw)
            start_outs.append(r.tensors["latent"].to_numpy().reshape(target.shape))
    out = resp.tensors["latent"].to_numpy().reshape(target.shape)
    save_file({"final_latent_model": np.ascontiguousarray(out, dtype=np.float32)},
              os.path.join(run_dir, f"{tag}_{stamp}.safetensors"))
    result = {
        "family": meta["family"],
        "ref_device": meta["device"],
        "ref_precision": meta["precision"],
        "dk_header": {k: v for k, v in resp.header.items() if k != "tensors"},
        "wall_s": wall_s,
        "ignored_reference_conds": ignored,
        "first_step_only": a.first_step,
        "exec_ms_runs": exec_ms_runs,
        "final_latent_vs_ref": metrics(target, out),
    }
    if a.first_step:
        # The model's own output (noise for eps models, velocity for flow models): at a large first
        # sigma the denoised latent scales this output's error by sigma.
        xi = ref["x_init"].astype(np.float64).reshape(out.shape)
        result["model_output_vs_ref"] = metrics((xi - target.reshape(out.shape)) / sigmas[0], (xi - out) / sigmas[0])
    if a.compare_to:
        other = load_file(a.compare_to)["final_latent_model"].reshape(out.shape)
        result["compare_to"] = os.path.basename(a.compare_to)
        result["final_latent_vs_compare_to"] = metrics(other, out)
        if a.first_step:
            result["model_output_vs_compare_to"] = metrics((xi - other) / sigmas[0], (xi - out) / sigmas[0])
    if start_outs:
        for s, o in enumerate(start_outs, 1):
            save_file({"final_latent_model": np.ascontiguousarray(o, dtype=np.float32)},
                      os.path.join(run_dir, f"{tag}_start{s}_{stamp}.safetensors"))
        cos = [metrics(target, o)["cosine_sim"] for o in [out] + start_outs]
        result["starts_vs_ref"] = {"cosine_sim": cos, "mean": float(np.mean(cos)), "min": min(cos), "max": max(cos)}
        # When the other run also ran these starts, its start s sits beside its start 0 as
        # dk_start<s>_<stamp>.safetensors; score start by start against it.
        head, name = os.path.split(a.compare_to or "")
        paths = [os.path.join(head, name.replace(f"{tag}_", f"{tag}_start{s}_", 1)) for s in range(1, a.starts)]
        if a.compare_to and all(os.path.exists(p) for p in paths):
            others = [other] + [load_file(p)["final_latent_model"] for p in paths]
            cos = [metrics(o2.reshape(out.shape), o)["cosine_sim"] for o2, o in zip(others, [out] + start_outs)]
            result["starts_vs_compare_to"] = {"cosine_sim": cos, "mean": float(np.mean(cos)), "min": min(cos),
                                              "max": max(cos)}
    with open(os.path.join(run_dir, f"{tag}_metrics_{stamp}.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
