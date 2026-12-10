"""Warm 4-step sampling latency: dinkster-runtime on Intel XPU against ComfyUI on PyTorch XPU.

For each family, comfy_ref.py runs ComfyUI on PyTorch XPU at its default dtypes (--precision native),
captures that run and times --repeat more warm samples; e2e_replay.py then sends the same captured
input to `dinkster-cli serve` and times --repeat more warm requests. Both timings cover only the
4-step Euler sampler (CFG included): no model load, text encoding or VAE decode. Each side runs
under its own claim of the Intel GPU (--claim, for example
`tools/gpu-claim run --vendor intel --`), so the two never share the device.

--torch-python is the interpreter with PyTorch XPU and ComfyUI's requirements; this script and
e2e_replay.py need only numpy and safetensors. DK_COMFYUI and DK_MODELS are read by comfy_ref.py.
Writes a JSON receipt (default benches/results/xpu/latency_vs_torch.json) with every warm time and
the median ratio dinkster / PyTorch per family.
"""
import argparse
import datetime
import glob
import json
import os
import shlex
import statistics
import subprocess
import sys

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
    p.add_argument("--torch-python", required=True, help="Python with PyTorch XPU and ComfyUI's requirements")
    p.add_argument("--claim", default="", help="command prefix that claims the Intel GPU for each side")
    p.add_argument("--budget-gib", type=float, default=9.0, help="dinkster-cli serve VRAM budget")
    p.add_argument("--cli", default=None, help="dinkster-cli (default: e2e_replay.py's default)")
    p.add_argument("--receipt", default=os.path.join(REPO, "benches", "results", "xpu", "latency_vs_torch.json"))
    a = p.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)
    claim = shlex.split(a.claim)

    families = {}
    meta = {}
    for fam in a.families:
        torch_dir = os.path.join(a.work_dir, f"{fam}_torch")
        dk_dir = os.path.join(a.work_dir, f"{fam}_dk")
        run(claim + [a.torch_python, os.path.join(HERE, "comfy_ref.py"), "--family", fam, "--device", "xpu",
                     "--precision", "native", "--repeat", str(a.repeat), "--out-dir", torch_dir],
            os.path.join(a.work_dir, f"{fam}_torch.log"))
        meta = json.load(open(os.path.join(torch_dir, "ref_meta.json")))
        cmd = [sys.executable, os.path.join(HERE, "e2e_replay.py"), "--ref-dir", torch_dir, "--out-dir", dk_dir,
               "--repeat", str(a.repeat), "--budget-gib", str(a.budget_gib)]
        if a.cli:
            cmd += ["--cli", a.cli]
        run(claim + cmd, os.path.join(a.work_dir, f"{fam}_dk.log"))
        dk = json.load(open(sorted(glob.glob(os.path.join(dk_dir, "dk_metrics_*.json")))[-1]))
        torch_ms = [round(s * 1000.0, 1) for s in meta["sample_s_runs"]]
        dk_ms = [round(ms, 1) for ms in dk["exec_ms_runs"]]
        families[fam] = {
            "torch_dtype": meta["diffusion_dtype"].replace("torch.", ""),
            "size": [meta["width"], meta["height"]] + ([meta["frames"]] if meta.get("frames") else []),
            "cfg": meta["cfg"],
            "torch_warm_ms": torch_ms,
            "xpu_warm_ms": dk_ms,
            "torch_median_ms": statistics.median(torch_ms),
            "xpu_median_ms": statistics.median(dk_ms),
            "xpu_over_torch": round(statistics.median(dk_ms) / statistics.median(torch_ms), 3),
            "xpu_vs_torch_final_latent_cosine": round(dk["final_latent_vs_ref"]["cosine_sim"], 5),
        }
        print(fam, families[fam]["xpu_median_ms"], families[fam]["torch_median_ms"], families[fam]["xpu_over_torch"])

    sh = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=REPO).stdout.strip()
    receipt = {
        "device": "Intel Arc B570 (Xe2 Battlemage, 10 GiB), Linux",
        "dinkster_runtime_commit": sh("git", "rev-parse", "HEAD"),
        "comfyui_commit": meta.get("comfyui_sha"),
        "torch": meta.get("torch"),
        "budget_gib": a.budget_gib,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "method": ("4-step Euler sampling of the same captured input (seed 42 start latent, conditioning and sigmas) "
                   "after one untimed run on each side; ComfyUI on PyTorch XPU at its default dtypes and memory "
                   "management, dinkster-runtime on Level Zero in BF16 under the stated VRAM budget. Times cover the "
                   "sampler only."),
        "command": (f"python benches/xpu/latency_vs_torch.py --work-dir <dir> --repeat {a.repeat} "
                    f"--torch-python <python> --claim 'tools/gpu-claim run --vendor intel --'"),
        "families": families,
    }
    os.makedirs(os.path.dirname(a.receipt), exist_ok=True)
    with open(a.receipt, "w") as fh:
        json.dump(receipt, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
