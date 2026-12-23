"""CPU-only check of the stock step trace against the pinned ComfyUI solver.

usage: python -B test_step_trace.py COMFYUI_ROOT
COMFYUI_ROOT is a ComfyUI checkout at the commit the trace is used with; run the test in
an interpreter that can import that checkout's requirements.
Runs ComfyUI's own res_multistep on a toy model three times in fresh interpreters: without
the trace, with the trace and a keyword callback (how sample_res_multistep calls it), and
with the trace and a positional callback. The traced results must equal the untraced one
bit for bit, the original callback must see the same values, and the files must hold the
entry state, every step's state and prediction, and the returned state. No device, no
model file.
"""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COMFY = Path(sys.argv[1]).resolve()
CHILD = r"""
import os, sys, json
sys.argv = ["x", "--cpu"]
tap, comfy_root, out, mode = os.environ["T_TAP"], os.environ["T_COMFY"], os.environ["T_OUT"], os.environ["T_MODE"]
sys.path.insert(0, comfy_root)
import comfy.options
comfy.options.enable_args_parsing()  # so that --cpu is read and no device is touched
if os.environ.get("LANE_H3_TRACE_DIR"):
    sys.path.insert(0, tap)
    import lane_h3_step_trace  # what the .pth line does
import torch
import numpy as np
import comfy.k_diffusion.sampling as s

class Sampling: pass
class Patcher:
    def get_model_object(self, name): return Sampling()
class Inner:
    model_patcher = Patcher()
class Toy:
    inner_model = Inner()
    def __call__(self, x, sigma, **extra):
        return torch.tanh(x * 0.7) * (1.0 - sigma.view(-1, 1, 1)) + 0.1 * x

torch.manual_seed(7)
x = torch.randn(1, 1, 257)
sigmas = torch.tensor([1.0, 0.8, 0.55, 0.3, 0.1, 0.0])
seen = []
def callback(values):
    seen.append([int(values["i"]), float(values["sigma"]), values["x"].clone().numpy().tobytes().hex()[:32],
                 values["denoised"].clone().numpy().tobytes().hex()[:32]])
if mode == "positional":
    result = s.res_multistep(Toy(), x, sigmas, {}, callback, True, 1.0, None, 0.0, False)
else:
    result = s.sample_res_multistep(Toy(), x, sigmas, extra_args={}, callback=callback, disable=True)
np.save(out + ".npy", result.numpy())
json.dump({"seen": seen, "marked": bool(getattr(s.res_multistep, "__lane_step_trace__", False))}, open(out + ".json", "w"))
"""


def child(work: Path, name: str, mode: str, trace: Path | None) -> tuple[np.ndarray, dict]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("LANE_H3_")}
    env.update(CUDA_VISIBLE_DEVICES="", T_TAP=str(HERE), T_COMFY=str(COMFY), T_OUT=str(work / name), T_MODE=mode)
    if trace is not None:
        env["LANE_H3_TRACE_DIR"] = str(trace)
    done = subprocess.run([sys.executable, "-B", "-c", CHILD], env=env, capture_output=True, text=True, cwd=work)
    assert done.returncode == 0, done.stderr[-2000:]
    return np.load(work / (name + ".npy")), json.load(open(work / (name + ".json")))


with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR")) as temp:
    work = Path(temp)
    plain, plain_note = child(work, "plain", "keyword", None)
    assert plain_note["marked"] is False and len(plain_note["seen"]) == 5
    results = {}
    for mode in ("keyword", "positional"):
        trace = work / f"trace-{mode}"
        trace.mkdir()
        got, note = child(work, mode, mode, trace)
        assert note["marked"] is True, mode
        assert got.tobytes() == plain.tobytes(), mode
        assert note["seen"] == plain_note["seen"], mode
        assert not list(trace.glob("error*")), [p.read_text() for p in trace.glob("error*")]
        assert len(list(trace.glob("installed-*.json"))) == 1
        lines = [json.loads(line) for line in open(trace / "steps.jsonl")]
        names = [line["name"] for line in lines]
        expected = ["sigmas", "x_enter"] + [f"{kind}-{i:02d}" for i in range(5) for kind in ("x", "denoised")] + ["x_return"]
        assert names == expected, names
        for line in lines:
            data = (trace / line["file"]).read_bytes()
            assert hashlib.sha256(data).hexdigest() == line["sha256"], line["file"]
            assert len(data) == 4 * int(np.prod(line["shape"])), line["file"]
        read = lambda name: np.fromfile(trace / f"c0.{name}.f32", dtype="<f4")
        assert read("x_return").tobytes() == plain.astype("<f4").tobytes()
        assert read("x_enter").tobytes() == read("x-00").tobytes()
        assert read("sigmas").tolist() == [np.float32(v) for v in (1.0, 0.8, 0.55, 0.3, 0.1, 0.0)]
        # The first update is an Euler step from the recorded state and prediction.
        x0, d0 = read("x-00").astype(np.float64), read("denoised-00").astype(np.float64)
        s0, s1 = float(np.float32(1.0)), float(np.float32(0.8))
        euler = (x0 + (x0 - d0) / s0 * (s1 - s0)).astype(np.float32)
        assert np.abs(euler - read("x-01")).max() < 1e-6
        assert [line["step"] for line in lines if line["name"].startswith("denoised")] == list(range(5))
        results[mode] = {"lines": len(lines), "result_sha256": hashlib.sha256(got.tobytes()).hexdigest()}
    print(json.dumps({"ok": True, "untraced_sha256": hashlib.sha256(plain.tobytes()).hexdigest(), **results}))
