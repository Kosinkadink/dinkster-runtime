"""Ideogram 4 through the block graph against PyTorch: step time and closeness to full-precision math.

usage: ideogram4_fidelity.py <checkpoint.safetensors> <dinkster-inference checkout> [latent side, default 64]

Four model calls at sigma 1.0, 0.75, 0.5 and 0.25 on the same inputs, median of 7 each:
- `dinkster_inference` with the fp8 weights widened to bfloat16, which rounds no activation to fp8.
  Its output is the reference the cosines are taken against.
- `dinkster_inference` as it loads the checkpoint.
- the block graph following the checkpoint, and the block graph at full activation precision,
  each inside the same `apply_model` call as the PyTorch model.
Needs about 45 GiB of device memory. Set DINKSTER_FFI_LIB to the built library.
"""
import sys, time
from pathlib import Path

ckpt, inference = sys.argv[1], sys.argv[2]
side = int(sys.argv[3]) if len(sys.argv) > 3 else 64
sys.argv = [sys.argv[0]]
sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python"), inference, str(Path(__file__).parent)]
import torch, safetensors.torch
import dinkster_inference.sd as sd, dinkster_inference.model_management as mm
from dinkster_runtime.patcher import DinksterBackend
from ideogram4 import Ideogram4

dev = mm.get_torch_device()
g = torch.Generator().manual_seed(11)
x = torch.randn((1, 128, side, side), generator=g).to(dev)
ctx = (torch.randn((1, 256, 53248), generator=g) * 0.25).to(dev)

raw = safetensors.torch.load_file(ckpt)
wide = {}
for k, v in raw.items():
    if k.endswith(".comfy_quant") or k.endswith(".weight_scale"):
        continue
    if v.dtype == torch.float8_e4m3fn:
        v = (v.float() * raw[k + "_scale"].float()).to(torch.bfloat16)
    wide[k] = v
del raw
reference_model = sd.load_diffusion_model_state_dict(wide)
shipped_model = sd.load_diffusion_model(ckpt)
mm.load_models_gpu([reference_model, shipped_model])
backend = DinksterBackend(budget_gib=torch.cuda.get_device_properties(dev).total_memory / 2**30)
reserve = (1, 256, side, side)
graphs = (
    ("block graph", Ideogram4(backend, ckpt, reserve=reserve)),
    ("block graph, full precision", Ideogram4(backend, ckpt, full_precision_activations=True, reserve=reserve)),
)


def timed(fn, n=7):
    ms = []
    for _ in range(n):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode():
            out = fn()
        torch.cuda.synchronize(); ms.append((time.perf_counter() - t0) * 1e3)
    return out.float(), sorted(ms)[n // 2]


def cosine(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


dm = shipped_model.model.diffusion_model
pytorch_forward = dm.forward
print(f"latent {side}x{side}: cosine against full-precision math and median ms of 7")
for sigma in (1.0, 0.75, 0.5, 0.25):
    t = torch.tensor([sigma], device=dev)
    reference, ref_ms = timed(lambda: reference_model.model.apply_model(x, t, c_crossattn=ctx))
    shipped, ms = timed(lambda: shipped_model.model.apply_model(x, t, c_crossattn=ctx))
    row = [f"PyTorch bf16 weights {ref_ms:.1f} ms", f"PyTorch as loaded {cosine(shipped, reference):.6f} {ms:.1f} ms"]
    for name, model in graphs:
        dm.forward = model.forward
        out, ms = timed(lambda: shipped_model.model.apply_model(x, t, c_crossattn=ctx))
        dm.forward = pytorch_forward
        row.append(f"{name} {cosine(out, reference):.6f} {ms:.1f} ms")
    print(f"sigma {sigma}: " + " | ".join(row))
