"""Lane-only diagnostic taps for one H3 fidelity capture. Not product code.

Installed by the lane's managed MiniMax pack wrapper (managed_catalog.py). It observes
values at return boundaries the pack already has and changes none of them:

- NativeClip.tokenize: the token ids;
- the text encoder's encode_buffer: the conditioning rows;
- the sampler's sample_av: the video and audio latents, before the node wraps them;
- the video decoder's decode_buffer: the first decoded frames;
- the audio decoder's decode_buffer: the waveform before the node scales it.

Each value is copied and written as a .npy file with a .json note under
TEMP/lane-h3-tap, where TEMP is the worker's own temporary directory. A failure inside
a tap is written there as an error file and never reaches the caller.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import tempfile
import threading
import time
import traceback

_LOCK = threading.Lock()
_COUNT: dict[str, int] = {}
OPENING_FRAMES = 16
MARK = "__lane_fidelity_tap__"


def _directory() -> str:
    path = os.path.join(tempfile.gettempdir(), "lane-h3-tap")
    os.makedirs(path, exist_ok=True)
    return path


def _failure(where: str) -> None:
    try:
        name = f"error-{os.getpid()}-{time.time_ns()}.txt"
        with open(os.path.join(_directory(), name), "w") as stream:
            stream.write(where + "\n" + traceback.format_exc())
    except Exception:
        pass


def _save(name: str, value: object, note: dict | None = None) -> None:
    import numpy as np

    array = np.array(value, copy=True)
    with _LOCK:
        index = _COUNT.get(name, 0)
        _COUNT[name] = index + 1
    stem = os.path.join(_directory(), f"{name}-{index}")
    with open(stem + ".npy.part", "wb") as stream:
        np.save(stream, array)
    os.replace(stem + ".npy.part", stem + ".npy")
    facts = {
        "name": name,
        "index": index,
        "shape": list(array.shape),
        "dtype": str(array.dtype),
        "sha256_of_values": hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest(),
        "epoch_ns": time.time_ns(),
        "pid": os.getpid(),
        "note": note or {},
    }
    with open(stem + ".json.part", "w") as stream:
        json.dump(facts, stream, indent=1)
    os.replace(stem + ".json.part", stem + ".json")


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


def _scalars(kwargs: dict, names: tuple[str, ...]) -> dict:
    return {
        name: kwargs[name]
        for name in names
        if name in kwargs and isinstance(kwargs[name], (int, float, str, bool, type(None)))
    }


def _tokens(result, args, kwargs) -> None:
    import numpy as np

    prompt = args[1] if len(args) > 1 else kwargs.get("prompt", "")
    _save(
        "tokens",
        np.asarray(result, dtype=np.int64),
        {
            "prompt_chars": len(prompt),
            "prompt_sha256": hashlib.sha256(str(prompt).encode()).hexdigest(),
        },
    )


def _conditioning(result, args, kwargs) -> None:
    tokens = args[1] if len(args) > 1 else ()
    _save("conditioning", result, {"token_count": len(tokens)})


def _sample(result, args, kwargs) -> None:
    note = _scalars(
        kwargs,
        ("frames", "height", "width", "audio_frames", "seed", "steps", "cfg", "sampler",
         "attention", "strategy", "granted_devices", "positive_prune_ratio"),
    )
    note["outputs"] = len(result)
    for role, view in zip(("video", "audio"), result):
        _save(f"sample_av_{role}", view, note)


def _video(result, args, kwargs) -> None:
    import numpy as np

    frames = np.asarray(result)
    _save(
        "decoded_opening",
        frames[0, :OPENING_FRAMES],
        {"source_shape": list(frames.shape), "frames_kept": OPENING_FRAMES},
    )


def _audio(result, args, kwargs) -> None:
    _save("decoded_audio", result)


_ENGINE_TAPS = {
    "encoder": ("encode_buffer", _conditioning),
    "diffusion": ("sample_av", _sample),
    "video": ("decode_buffer", _video),
    "audio": ("decode_buffer", _audio),
}


def _wrap_engine(kind: type, purpose: object) -> None:
    entry = _ENGINE_TAPS.get(purpose) if isinstance(purpose, str) else None
    if entry is None:
        return
    method, record = entry
    with _LOCK:
        current = getattr(kind, method)
        if not getattr(current, MARK, False):
            setattr(kind, method, _tap(current, record))


def install() -> None:
    from . import native

    if getattr(native, MARK, False):
        return
    native.NativeClip.tokenize = _tap(native.NativeClip.tokenize, _tokens)
    original = native._engine

    @functools.wraps(original)
    def engine(*args, **kwargs):
        value = original(*args, **kwargs)
        try:
            # Since the packs run under grants, `_engine` returns the engine and its grant.
            model = value[0] if isinstance(value, tuple) else value
            _wrap_engine(type(model), args[1] if len(args) > 1 else kwargs.get("purpose"))
        except Exception:
            _failure("engine")
        return value

    native._engine = engine
    setattr(native, MARK, True)
