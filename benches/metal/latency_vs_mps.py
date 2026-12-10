"""Warm 4-step sampling latency and peak memory: dinkster-runtime on Metal against ComfyUI on PyTorch MPS.

For each family, comfy_ref.py runs ComfyUI on MPS at its default dtype (--precision native), captures
that run and times --repeat more warm samples; e2e_replay.py then sends the same captured input to
`dinkster-cli serve` and times --repeat more warm requests. Both timings cover only the 4-step Euler
sampler (CFG included): no model load, text encoding or VAE decode. Sustained load heats a MacBook
and slows later runs, so each side starts after --cooldown idle seconds. Run it on an otherwise idle Mac;
each tool holds ~/gpu-claims/gpu0.lock for its run. DK_COMFYUI and DK_MODELS are read by comfy_ref.py.

Writes a JSON receipt (default benches/results/metal/latency_vs_mps.json) with every warm time and
the median ratio dinkster / MPS per family, plus each side's peak device memory while sampling.
"""
import argparse
import datetime
import glob
import json
import os
import platform
import statistics
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FAMILIES = ["sd15", "sdxl", "zimage", "flux", "wan"]


def run(cmd, log):
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
    if rc != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited with {rc}; see {log}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-dir", required=True, help="captures, replays and logs go here")
    p.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    p.add_argument("--repeat", type=int, default=3, help="warm runs timed on each side")
    p.add_argument("--cooldown", type=float, default=60.0, help="idle seconds before each side's run")
    p.add_argument("--receipt", default=os.path.join(REPO, "benches", "results", "metal", "latency_vs_mps.json"))
    a = p.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)

    families = {}
    meta = {}
    for fam in a.families:
        mps_dir = os.path.join(a.work_dir, f"{fam}_mps")
        dk_dir = os.path.join(a.work_dir, f"{fam}_dk")
        time.sleep(a.cooldown)
        run([sys.executable, os.path.join(HERE, "comfy_ref.py"), "--family", fam, "--device", "mps",
             "--precision", "native", "--repeat", str(a.repeat), "--out-dir", mps_dir],
            os.path.join(a.work_dir, f"{fam}_mps.log"))
        time.sleep(a.cooldown)
        run([sys.executable, os.path.join(HERE, "e2e_replay.py"), "--ref-dir", mps_dir, "--out-dir", dk_dir,
             "--repeat", str(a.repeat), "--memory"],
            os.path.join(a.work_dir, f"{fam}_dk.log"))
        meta = json.load(open(os.path.join(mps_dir, "ref_meta.json")))
        dk = json.load(open(sorted(glob.glob(os.path.join(dk_dir, "dk_metrics_*.json")))[-1]))
        mps_ms = [round(s * 1000.0, 1) for s in meta["sample_s_runs"]]
        dk_ms = [round(ms, 1) for ms in dk["exec_ms_runs"]]
        families[fam] = {
            "mps_dtype": meta["diffusion_dtype"].replace("torch.", ""),
            "size": [meta["width"], meta["height"]] + ([meta["frames"]] if meta.get("frames") else []),
            "cfg": meta["cfg"],
            "mps_warm_ms": mps_ms,
            "metal_warm_ms": dk_ms,
            "mps_median_ms": statistics.median(mps_ms),
            "metal_median_ms": statistics.median(dk_ms),
            "metal_over_mps": round(statistics.median(dk_ms) / statistics.median(mps_ms), 3),
            "mps_peak_driver_allocated_gib": round(meta["mps_peak_driver_allocated_bytes"] / 2**30, 2),
            "mps_peak_tensor_gib": round(meta["mps_peak_current_allocated_bytes"] / 2**30, 2),
            "metal_peak_allocated_gib": round(dk["memory"]["peak_allocated_bytes"] / 2**30, 2),
            "metal_over_mps_peak": round(dk["memory"]["peak_allocated_bytes"]
                                         / meta["mps_peak_driver_allocated_bytes"], 3),
        }
        print(fam, families[fam]["metal_median_ms"], families[fam]["mps_median_ms"], families[fam]["metal_over_mps"],
              families[fam]["metal_peak_allocated_gib"], families[fam]["mps_peak_driver_allocated_gib"], flush=True)

    sh = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=REPO).stdout.strip()
    receipt = {
        "device": f"{sh('sysctl', '-n', 'machdep.cpu.brand_string')} ({sh('sysctl', '-n', 'hw.model')}), "
                  f"macOS {platform.mac_ver()[0]}",
        "dinkster_runtime_commit": sh("git", "rev-parse", "HEAD"),
        "comfyui_commit": meta.get("comfyui_sha"),
        "torch": meta.get("torch"),
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "method": ("4-step Euler sampling of the same captured input (seed 42 start latent, conditioning and sigmas) "
                   f"after one untimed run on each side, each side starting after {a.cooldown:g} s idle; ComfyUI on PyTorch MPS at its default dtype, dinkster-runtime "
                   "on Metal in BF16. Times cover the sampler only. Peak memory: for MPS, the largest "
                   "torch.mps.driver_allocated_memory() (allocator blocks, cached ones included) and "
                   "current_allocated_memory() (live tensors) polled every 10 ms during the timed runs, with "
                   "only the diffusion model loaded; for Metal, the daemon's peak HAL allocation, whose "
                   "process serves only these diffusion requests."),
        "command": f"python benches/metal/latency_vs_mps.py --work-dir <dir> --repeat {a.repeat} --cooldown {a.cooldown:g}",
        "families": families,
    }
    with open(a.receipt, "w") as fh:
        json.dump(receipt, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
