"""Warm 4-step sampling time and peak GPU memory: dinkster-runtime on ROCm against ComfyUI on PyTorch ROCm.

For each family, comfy_ref.py runs ComfyUI on PyTorch ROCm at its default dtypes (--precision native),
captures that run and times --repeat more warm samples; e2e_replay.py then sends the same captured
input to `dinkster-cli serve` and times --repeat more warm requests. Both timings cover only the
4-step Euler sampler (CFG included): no model load, text encoding or VAE decode. Each side runs
under its own claim of the AMD GPU (--claim, for example `tools/gpu-claim run --vendor amd --`), so
the two never share the device.

Memory is the GPU's used VRAM as the amdgpu driver reports it (sysfs mem_info_vram_used), sampled
every 10 ms while each side runs; a side's peak is the highest sample inside its warm runs, so
model weights, activations and allocator caching all count and loading text encoders does not.
PyTorch's own allocator peaks are kept beside it.

--torch-python is the interpreter with PyTorch ROCm and ComfyUI's requirements; this script and
e2e_replay.py need only numpy and safetensors. DK_COMFYUI and DK_MODELS are read by comfy_ref.py.
Writes a JSON receipt (default benches/results/rocm/latency_vs_torch.json) with every warm time,
the median ratio dinkster / PyTorch and the peak memory per family.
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
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
FAMILIES = ["sd15", "sdxl", "zimage", "flux", "wan"]
GIB = float(1 << 30)


def amd_vram_file(pci):
    """sysfs used-VRAM counter of the AMD GPU at PCI address `pci`, or of the first AMD GPU."""
    if pci:
        return f"/sys/bus/pci/devices/{pci}/mem_info_vram_used"
    for dev in sorted(glob.glob("/sys/class/drm/card*/device")):
        try:
            if open(os.path.join(dev, "vendor")).read().strip() == "0x1002" and os.path.exists(
                    os.path.join(dev, "mem_info_vram_used")):
                return os.path.join(dev, "mem_info_vram_used")
        except OSError:
            continue
    raise RuntimeError("no AMD GPU with mem_info_vram_used in sysfs; pass --pci")


class VramSampler:
    """Reads the used-VRAM counter every 10 ms on a background thread while the `with` block runs."""

    def __init__(self, path):
        self.path = path
        self.samples = []
        self.stop = threading.Event()

    def read(self):
        with open(self.path) as fh:
            return int(fh.read())

    def __enter__(self):
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def loop(self):
        while not self.stop.is_set():
            self.samples.append((time.time(), self.read()))
            time.sleep(0.01)

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()

    def peak_in(self, windows):
        inside = [v for t, v in self.samples if any(t0 <= t <= t1 for t0, t1 in windows)]
        if not inside:
            raise RuntimeError("no VRAM sample fell inside the warm runs")
        return max(inside)


def run(cmd, log):
    with open(log, "w") as fh:
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
    if rc != 0:
        raise RuntimeError(f"{' '.join(cmd)} exited with {rc}; see {log}")


def gib(b):
    return None if b is None else round(b / GIB, 2)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--work-dir", required=True, help="captures, replays and logs go here")
    p.add_argument("--families", nargs="+", default=FAMILIES, choices=FAMILIES)
    p.add_argument("--repeat", type=int, default=3, help="warm runs timed on each side")
    p.add_argument("--torch-python", required=True, help="Python with PyTorch ROCm and ComfyUI's requirements")
    p.add_argument("--claim", default="", help="command prefix that claims the AMD GPU for each side")
    p.add_argument("--pci", default=None, help="PCI address of the AMD GPU (default: the first one in sysfs)")
    p.add_argument("--device-name", default="AMD GPU", help="device description for the receipt")
    p.add_argument("--budget-gib", type=float, default=14.0, help="dinkster-cli serve VRAM budget")
    p.add_argument("--cli", default=None, help="dinkster-cli (default: e2e_replay.py's default)")
    p.add_argument("--receipt", default=os.path.join(REPO, "benches", "results", "rocm", "latency_vs_torch.json"))
    a = p.parse_args()
    os.makedirs(a.work_dir, exist_ok=True)
    claim = shlex.split(a.claim)
    vram = amd_vram_file(a.pci)

    families = {}
    meta = {}
    for fam in a.families:
        torch_dir = os.path.join(a.work_dir, f"{fam}_torch")
        dk_dir = os.path.join(a.work_dir, f"{fam}_dk")
        with VramSampler(vram) as torch_mem:
            run(claim + [a.torch_python, os.path.join(HERE, "comfy_ref.py"), "--family", fam, "--device", "cuda",
                         "--precision", "native", "--repeat", str(a.repeat), "--out-dir", torch_dir],
                os.path.join(a.work_dir, f"{fam}_torch.log"))
        meta = json.load(open(os.path.join(torch_dir, "ref_meta.json")))
        cmd = [sys.executable, os.path.join(HERE, "e2e_replay.py"), "--ref-dir", torch_dir, "--out-dir", dk_dir,
               "--repeat", str(a.repeat), "--budget-gib", str(a.budget_gib)]
        if a.cli:
            cmd += ["--cli", a.cli]
        with VramSampler(vram) as dk_mem:
            run(claim + cmd, os.path.join(a.work_dir, f"{fam}_dk.log"))
        dk = json.load(open(sorted(glob.glob(os.path.join(dk_dir, "dk_metrics_*.json")))[-1]))
        torch_ms = [round(s * 1000.0, 1) for s in meta["sample_s_runs"]]
        dk_ms = [round(ms, 1) for ms in dk["exec_ms_runs"]]
        torch_peak = torch_mem.peak_in(meta["sample_windows"])
        dk_peak = dk_mem.peak_in(dk["exec_windows"])
        families[fam] = {
            "torch_dtype": meta["diffusion_dtype"].replace("torch.", ""),
            "size": [meta["width"], meta["height"]] + ([meta["frames"]] if meta.get("frames") else []),
            "cfg": meta["cfg"],
            "torch_warm_ms": torch_ms,
            "rocm_warm_ms": dk_ms,
            "torch_median_ms": statistics.median(torch_ms),
            "rocm_median_ms": statistics.median(dk_ms),
            "rocm_over_torch": round(statistics.median(dk_ms) / statistics.median(torch_ms), 3),
            "torch_peak_vram_gib": gib(torch_peak),
            "rocm_peak_vram_gib": gib(dk_peak),
            "rocm_over_torch_peak_vram": round(dk_peak / torch_peak, 3),
            "torch_allocator_peak_allocated_gib": gib(meta.get("torch_peak_allocated_bytes")),
            "torch_allocator_peak_reserved_gib": gib(meta.get("torch_peak_reserved_bytes")),
            "rocm_vs_torch_final_latent_cosine": round(dk["final_latent_vs_ref"]["cosine_sim"], 5),
        }
        f = families[fam]
        print(fam, f["rocm_median_ms"], f["torch_median_ms"], f["rocm_over_torch"],
              f["rocm_peak_vram_gib"], f["torch_peak_vram_gib"], flush=True)

    sh = lambda *c: subprocess.run(c, capture_output=True, text=True, cwd=REPO).stdout.strip()
    receipt = {
        "device": a.device_name,
        "dinkster_runtime_commit": sh("git", "rev-parse", "HEAD"),
        "comfyui_commit": meta.get("comfyui_sha"),
        "torch": meta.get("torch"),
        "budget_gib": a.budget_gib,
        "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%MZ"),
        "method": ("4-step Euler sampling of the same captured input (seed 42 start latent, conditioning and sigmas) "
                   "after one untimed run on each side; ComfyUI on PyTorch ROCm at its default dtypes and memory "
                   "management, dinkster-runtime on HIP in BF16 under the stated VRAM budget. Times cover the "
                   "sampler only. Peak VRAM is the driver's used-VRAM counter sampled every 10 ms during the "
                   "warm runs."),
        "command": (f"python benches/rocm/latency_vs_torch.py --work-dir <dir> --repeat {a.repeat} "
                    f"--torch-python <python> --claim 'tools/gpu-claim run --vendor amd --'"),
        "families": families,
    }
    os.makedirs(os.path.dirname(a.receipt), exist_ok=True)
    with open(a.receipt, "w") as fh:
        json.dump(receipt, fh, indent=1)
        fh.write("\n")


if __name__ == "__main__":
    main()
