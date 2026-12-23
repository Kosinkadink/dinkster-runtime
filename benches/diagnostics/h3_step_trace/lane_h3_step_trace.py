"""Lane-only per-step trace of one stock ComfyUI H3 sampling run. Not product code.

Loaded by lane_h3_step_trace.pth from the lane's server interpreter. It does nothing
unless LANE_H3_TRACE_DIR names a directory. When it does, it wraps
comfy.k_diffusion.sampling.res_multistep and observes, changing no value:

- the sigmas and the packed state the solver is entered with;
- at every step, through the solver's own callback hook, the step index, sigma, the
  packed state before the update and the model's denoised output;
- the packed state the solver returns.

Each tensor is copied to the CPU as float32 and written raw (little-endian) with one
line in steps.jsonl naming its shape, source dtype and sha256. The original callback
is called with the same dictionary afterwards. A failure inside the trace is written as
an error file and never reaches the caller.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import time
import traceback

OUT = os.environ.get("LANE_H3_TRACE_DIR", "")
TARGET = "comfy.k_diffusion.sampling"
MARK = "__lane_step_trace__"
_LOCK = threading.Lock()
_CALLS = [0]


def _failure(where: str) -> None:
    try:
        name = f"error-{os.getpid()}-{time.time_ns()}.txt"
        with open(os.path.join(OUT, name), "w") as stream:
            stream.write(where + "\n" + traceback.format_exc())
    except Exception:
        pass


def _write(call: int, name: str, tensor, extra: dict | None = None) -> None:
    import torch

    array = tensor.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    data = array.tobytes()
    file = f"c{call}.{name}.f32"
    with open(os.path.join(OUT, file + ".part"), "wb") as stream:
        stream.write(data)
    os.replace(os.path.join(OUT, file + ".part"), os.path.join(OUT, file))
    line = {"call": call, "name": name, "file": file, "shape": list(array.shape),
            "source_dtype": str(tensor.dtype), "source_device": str(tensor.device),
            "sha256": hashlib.sha256(data).hexdigest(), "epoch_ns": time.time_ns(), **(extra or {})}
    with _LOCK, open(os.path.join(OUT, "steps.jsonl"), "a") as stream:
        stream.write(json.dumps(line) + "\n")


def _trace(function):
    @functools.wraps(function)
    def traced(*args, **kwargs):
        with _LOCK:
            call = _CALLS[0]
            _CALLS[0] += 1
        try:
            x = args[1] if len(args) > 1 else kwargs.get("x")
            sigmas = args[2] if len(args) > 2 else kwargs.get("sigmas")
            _write(call, "sigmas", sigmas, {"pid": os.getpid(),
                   "options": {k: v for k, v in kwargs.items() if isinstance(v, (bool, int, float, str))}})
            _write(call, "x_enter", x)
        except Exception:
            _failure("enter")
        # The callback is the fifth parameter; it is replaced where the caller put it.
        positional = len(args) > 4
        original = args[4] if positional else kwargs.get("callback")

        def callback(values):
            try:
                step = int(values["i"])
                sigma = float(values["sigma"])
                _write(call, f"x-{step:02d}", values["x"], {"step": step, "sigma": sigma})
                _write(call, f"denoised-{step:02d}", values["denoised"], {"step": step, "sigma": sigma})
            except Exception:
                _failure("step")
            if original is not None:
                return original(values)
            return None

        if positional:
            args = (*args[:4], callback, *args[5:])
        else:
            kwargs["callback"] = callback
        result = function(*args, **kwargs)
        try:
            _write(call, "x_return", result)
        except Exception:
            _failure("return")
        return result

    setattr(traced, MARK, True)
    return traced


def _patch(module) -> None:
    current = module.res_multistep
    if not getattr(current, MARK, False):
        module.res_multistep = _trace(current)
    with open(os.path.join(OUT, f"installed-{os.getpid()}.json"), "w") as stream:
        json.dump({"module": module.__name__, "file": getattr(module, "__file__", ""),
                   "traced": ["res_multistep"], "epoch_ns": time.time_ns(), "pid": os.getpid()}, stream, indent=1)


class _Loader(importlib.abc.Loader):
    def __init__(self, inner) -> None:
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module) -> None:
        self.inner.exec_module(module)
        try:
            module.__loader__ = self.inner
            module.__spec__.loader = self.inner
            _patch(module)
        except Exception:
            _failure("patch " + module.__name__)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self) -> None:
        self.busy = threading.local()

    def find_spec(self, name, path=None, target=None):
        if name != TARGET or getattr(self.busy, "on", False):
            return None
        self.busy.on = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.on = False
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader)
        return spec


if OUT and os.path.isdir(OUT):
    sys.meta_path.insert(0, _Finder())
