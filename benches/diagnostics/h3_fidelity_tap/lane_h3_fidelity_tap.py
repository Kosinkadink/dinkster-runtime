"""Lane-only diagnostic taps for one stock ComfyUI H3 fidelity capture. Not product code.

Loaded by lane_h3_fidelity_tap.pth from the lane's server interpreter. It does nothing
unless LANE_H3_TAP_DIR names a directory. When it does, it observes values at return
boundaries stock ComfyUI already has and changes none of them:

- comfy.sd.CLIP.tokenize: the token structure;
- comfy.sd.CLIP.encode_from_tokens_scheduled: the conditioning tensors;
- comfy.samplers.CFGGuider.sample: the sampler's output latents (video, audio);
- comfy.sd.VAE.decode: the first decoded frames, or the whole waveform.

Each value is copied to the CPU and written as a .npy file with a .json note. A failure
inside a tap is written as an error file and never reaches the caller.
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

OUT = os.environ.get("LANE_H3_TAP_DIR", "")
_LOCK = threading.Lock()
_COUNT: dict[str, int] = {}
OPENING_FRAMES = 16
WAVEFORM_LIMIT = 4_000_000
MARK = "__lane_fidelity_tap__"


def _failure(where: str) -> None:
    try:
        name = f"error-{os.getpid()}-{time.time_ns()}.txt"
        with open(os.path.join(OUT, name), "w") as stream:
            stream.write(where + "\n" + traceback.format_exc())
    except Exception:
        pass


def _index(name: str) -> int:
    with _LOCK:
        index = _COUNT.get(name, 0)
        _COUNT[name] = index + 1
    return index


def _write_json(stem: str, facts: dict) -> None:
    with open(stem + ".json.part", "w") as stream:
        json.dump(facts, stream, indent=1)
    os.replace(stem + ".json.part", stem + ".json")


def _save(name: str, tensor, note: dict | None = None) -> None:
    import numpy as np
    import torch

    array = tensor.detach().to(device="cpu", dtype=torch.float32).numpy().copy()
    index = _index(name)
    stem = os.path.join(OUT, f"{name}-{index}")
    with open(stem + ".npy.part", "wb") as stream:
        np.save(stream, array)
    os.replace(stem + ".npy.part", stem + ".npy")
    _write_json(
        stem,
        {
            "name": name,
            "index": index,
            "shape": list(array.shape),
            "dtype": str(array.dtype),
            "source_dtype": str(tensor.dtype),
            "source_device": str(tensor.device),
            "sha256_of_values": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
            "epoch_ns": time.time_ns(),
            "pid": os.getpid(),
            "note": note or {},
        },
    )


def _plain(value, depth: int = 0):
    """A JSON form of a nested token or option structure; tensors become their shape."""
    if depth > 8:
        return "..."
    if isinstance(value, (bool, int, float, str)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(key): _plain(item, depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item, depth + 1) for item in value]
    shape = getattr(value, "shape", None)
    if shape is not None:
        return {"tensor_shape": [int(n) for n in shape], "dtype": str(getattr(value, "dtype", ""))}
    return type(value).__name__


def _parts(value) -> tuple:
    return tuple(value.unbind()) if getattr(value, "is_nested", False) else (value,)


def _tokens(result, args, kwargs) -> None:
    text = args[1] if len(args) > 1 else kwargs.get("text", "")
    index = _index("tokens")
    _write_json(
        os.path.join(OUT, f"tokens-{index}"),
        {
            "name": "tokens",
            "index": index,
            "prompt_chars": len(str(text)),
            "prompt_sha256": hashlib.sha256(str(text).encode()).hexdigest(),
            "keyword_names": sorted(kwargs),
            "tokens": _plain(result),
            "epoch_ns": time.time_ns(),
            "pid": os.getpid(),
        },
    )


def _conditioning(result, args, kwargs) -> None:
    for row, entry in enumerate(result):
        note = {"row": row, "rows": len(result), "options": _plain(entry[1]) if len(entry) > 1 else {}}
        _save("conditioning", entry[0], note)


def _sample(result, args, kwargs) -> None:
    parts = _parts(result)
    roles = ("video", "audio") if len(parts) == 2 else tuple(str(n) for n in range(len(parts)))
    note = {"nested": bool(getattr(result, "is_nested", False)), "parts": len(parts)}
    for role, part in zip(roles, parts):
        _save(f"sampler_output_{role}", part, note)


def _decode(result, args, kwargs) -> None:
    for part in _parts(result):
        shape = [int(n) for n in part.shape]
        note = {"source_shape": shape}
        if part.ndim == 5 and shape[-1] == 3:
            _save("decoded_opening", part[0, :OPENING_FRAMES], {**note, "frames_kept": OPENING_FRAMES})
        elif part.ndim == 4 and shape[-1] == 3:
            _save("decoded_opening", part[:OPENING_FRAMES], {**note, "frames_kept": OPENING_FRAMES})
        elif part.numel() <= WAVEFORM_LIMIT:
            _save("decoded_audio", part, note)
        else:
            _save("decoded_other_head", part.reshape(-1)[:WAVEFORM_LIMIT], note)


def _tap(function, record):
    @functools.wraps(function)
    def tapped(*args, **kwargs):
        result = function(*args, **kwargs)
        try:
            record(result, args, kwargs)
        except Exception:
            _failure(getattr(function, "__qualname__", "tap"))
        return result

    setattr(tapped, MARK, True)
    return tapped


TARGETS = {
    "comfy.sd": (
        ("CLIP", "tokenize", _tokens),
        ("CLIP", "encode_from_tokens_scheduled", _conditioning),
        ("VAE", "decode", _decode),
    ),
    "comfy.samplers": (("CFGGuider", "sample", _sample),),
}


def _patch(module) -> None:
    done = []
    for owner, method, record in TARGETS[module.__name__]:
        kind = getattr(module, owner)
        current = getattr(kind, method)
        if not getattr(current, MARK, False):
            setattr(kind, method, _tap(current, record))
        done.append(f"{owner}.{method}")
    _write_json(
        os.path.join(OUT, f"installed-{module.__name__}-{os.getpid()}"),
        {"module": module.__name__, "file": getattr(module, "__file__", ""), "tapped": done,
         "epoch_ns": time.time_ns(), "pid": os.getpid()},
    )


class _Loader(importlib.abc.Loader):
    def __init__(self, inner) -> None:
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module) -> None:
        self.inner.exec_module(module)
        # The module keeps its ordinary loader; this wrapper is only the moment to tap.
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
        if name not in TARGETS or getattr(self.busy, "on", False):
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
